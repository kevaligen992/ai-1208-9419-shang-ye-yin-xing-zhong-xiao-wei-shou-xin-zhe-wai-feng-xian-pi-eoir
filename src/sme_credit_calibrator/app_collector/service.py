from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import replace
from typing import Any, Mapping

from sme_credit_calibrator.app_collector.contracts import (
    ApplicationRecord,
    CollectorErrorCode,
    CollectorSnapshot,
    CurrencyUnit,
    FinancialState,
    FoldBoundary,
    IntakeResult,
    PerformanceRestatement,
)


class ApplicationCollector:
    """Bounded out-of-order SME application collector with temporal OOF isolation."""

    def __init__(
        self,
        max_buffer_size: int = 4096,
        watermark_lag_seconds: int = 86400,
        dedup_window_size: int = 16384,
    ) -> None:
        if max_buffer_size < 1:
            raise ValueError("max_buffer_size must be >= 1")
        if watermark_lag_seconds < 0:
            raise ValueError("watermark_lag_seconds must be >= 0")
        if dedup_window_size < max_buffer_size:
            dedup_window_size = max_buffer_size
        self._max_buffer_size = max_buffer_size
        self._watermark_lag_seconds = watermark_lag_seconds
        self._dedup_window_size = dedup_window_size

        self._buffer: OrderedDict[str, ApplicationRecord] = OrderedDict()
        self._seen_order: deque[str] = deque()
        self._seen_ids: set[str] = set()
        self._fold_boundaries: dict[int, FoldBoundary] = {}
        self._watermark_ts: int = 0

        self._accepted_count: int = 0
        self._duplicate_count: int = 0
        self._late_dropped_count: int = 0
        self._leakage_quarantined_count: int = 0
        self._evicted_count: int = 0
        self._tri_state_counts: dict[str, int] = {state.value: 0 for state in FinancialState}

    @property
    def watermark_ts(self) -> int:
        return self._watermark_ts

    def parse_payload(self, payload: Mapping[str, Any] | ApplicationRecord) -> ApplicationRecord:
        if isinstance(payload, ApplicationRecord):
            record = payload
        else:
            currency_raw = str(payload.get("currency_unit", CurrencyUnit.CNY_YUAN.value))
            state_raw = str(payload.get("financial_state", FinancialState.OBSERVED.value))
            try:
                currency_unit = CurrencyUnit(currency_raw)
            except ValueError as exc:
                raise ValueError(f"unsupported currency_unit: {currency_raw}") from exc
            try:
                financial_state = FinancialState(state_raw)
            except ValueError as exc:
                raise ValueError(f"unsupported financial_state: {state_raw}") from exc

            revenue_raw = payload.get("revenue_amount")
            debt_raw = payload.get("debt_amount")
            revenue_val = None if revenue_raw is None else float(revenue_raw)
            debt_val = None if debt_raw is None else float(debt_raw)

            outcome_ts_raw = payload.get("outcome_ts")
            outcome_ts = None if outcome_ts_raw is None else int(outcome_ts_raw)
            defaulted_raw = payload.get("defaulted")
            defaulted = None if defaulted_raw is None else bool(defaulted_raw)

            record = ApplicationRecord(
                application_id=str(payload["application_id"]),
                cohort_id=str(payload["cohort_id"]),
                industry=str(payload["industry"]),
                origination_ts=int(payload["origination_ts"]),
                fold_id=int(payload["fold_id"]),
                raw_logit=float(payload["raw_logit"]),
                revenue_amount=revenue_val,
                debt_amount=debt_val,
                currency_unit=currency_unit,
                financial_state=financial_state,
                approval_propensity=float(payload.get("approval_propensity", 0.5)),
                thin_file=bool(payload.get("thin_file", False)),
                outcome_ts=outcome_ts,
                defaulted=defaulted,
            )
        return self._enforce_tri_state(record)

    def _enforce_tri_state(self, record: ApplicationRecord) -> ApplicationRecord:
        """Preserve strict semantic distinction between missing, zero debt, and write-off."""
        state = record.financial_state
        revenue = record.revenue_amount
        debt = record.debt_amount

        if state == FinancialState.MISSING_FINANCIAL:
            # Missing financial statements must never be silently zero-filled.
            if revenue is not None or debt is not None:
                record = replace(record, revenue_amount=None, debt_amount=None)
        elif state == FinancialState.ZERO_LIABILITY:
            if revenue is None or revenue < 0.0:
                raise ValueError("ZERO_LIABILITY requires non-negative observed revenue")
            if debt is not None and abs(debt) > 1e-12:
                raise ValueError("ZERO_LIABILITY conflicts with non-zero debt_amount")
            record = replace(record, debt_amount=0.0)
        elif state == FinancialState.WRITEOFF_ANOMALY:
            if revenue is not None and revenue < 0.0:
                raise ValueError("revenue_amount cannot be negative")
        elif state == FinancialState.OBSERVED:
            if revenue is None or debt is None:
                raise ValueError("OBSERVED financial_state requires both revenue_amount and debt_amount")
            if revenue < 0.0 or debt < 0.0:
                raise ValueError("OBSERVED revenue_amount and debt_amount must be non-negative")

        record.validate()
        return record

    def _remember_id(self, application_id: str) -> None:
        self._seen_ids.add(application_id)
        self._seen_order.append(application_id)
        while len(self._seen_order) > self._dedup_window_size:
            expired = self._seen_order.popleft()
            if expired not in self._buffer:
                self._seen_ids.discard(expired)

    def ingest(
        self,
        payload: Mapping[str, Any] | ApplicationRecord,
        *,
        enforce_watermark: bool = True,
    ) -> IntakeResult:
        try:
            record = self.parse_payload(payload)
        except (KeyError, TypeError, ValueError) as exc:
            msg = str(exc)
            if "outcome_ts cannot precede origination_ts" in msg:
                self._leakage_quarantined_count += 1
                return IntakeResult(
                    accepted=False,
                    record=None,
                    error_code=CollectorErrorCode.TEMPORAL_LEAKAGE,
                    detail=msg,
                )
            if "financial_state" in msg or "ZERO_LIABILITY" in msg or "OBSERVED" in msg:
                return IntakeResult(
                    accepted=False,
                    record=None,
                    error_code=CollectorErrorCode.INVALID_FINANCIAL_STATE,
                    detail=msg,
                )
            return IntakeResult(
                accepted=False,
                record=None,
                error_code=CollectorErrorCode.INVALID_PAYLOAD,
                detail=msg,
            )

        if record.application_id in self._seen_ids:
            self._duplicate_count += 1
            existing = self._buffer.get(record.application_id)
            return IntakeResult(
                accepted=False,
                record=existing,
                error_code=CollectorErrorCode.DUPLICATE_APPLICATION,
                detail=f"duplicate application_id={record.application_id}",
            )

        if (
            enforce_watermark
            and self._watermark_ts > 0
            and record.origination_ts < self._watermark_ts - self._watermark_lag_seconds
        ):
            self._late_dropped_count += 1
            return IntakeResult(
                accepted=False,
                record=None,
                error_code=CollectorErrorCode.LATE_WATERMARK_DROP,
                detail=(
                    f"origination_ts={record.origination_ts} behind watermark "
                    f"{self._watermark_ts - self._watermark_lag_seconds}"
                ),
            )

        quarantined_outcome = False
        if record.outcome_ts is not None and record.defaulted is None:
            record = replace(record, outcome_ts=None)
            quarantined_outcome = True
        elif record.outcome_ts is None and record.defaulted is not None:
            # An outcome label without a verifiable observation timestamp cannot be safely placed in time.
            record = replace(record, defaulted=None)
            quarantined_outcome = True
            self._leakage_quarantined_count += 1

        if record.origination_ts > self._watermark_ts:
            self._watermark_ts = record.origination_ts

        self._buffer[record.application_id] = record
        self._remember_id(record.application_id)
        self._accepted_count += 1
        self._tri_state_counts[record.financial_state.value] = (
            self._tri_state_counts.get(record.financial_state.value, 0) + 1
        )
        self._update_fold_boundary(record)

        evicted: list[str] = []
        while len(self._buffer) > self._max_buffer_size:
            evicted_id, _ = self._buffer.popitem(last=False)
            evicted.append(evicted_id)
            self._evicted_count += 1

        return IntakeResult(
            accepted=True,
            record=record,
            error_code=None,
            evicted_ids=tuple(evicted),
            quarantined_outcome=quarantined_outcome,
            detail="accepted",
        )

    def _update_fold_boundary(self, record: ApplicationRecord) -> None:
        boundary = self._fold_boundaries.get(record.fold_id)
        if boundary is None:
            self._fold_boundaries[record.fold_id] = FoldBoundary(
                fold_id=record.fold_id,
                min_origination_ts=record.origination_ts,
                max_origination_ts=record.origination_ts,
                sample_count=1,
            )
            return
        boundary.min_origination_ts = min(boundary.min_origination_ts, record.origination_ts)
        boundary.max_origination_ts = max(boundary.max_origination_ts, record.origination_ts)
        boundary.sample_count += 1

    def seal_fold(self, fold_id: int) -> FoldBoundary | None:
        boundary = self._fold_boundaries.get(fold_id)
        if boundary is not None:
            boundary.sealed = True
        return boundary

    def apply_performance_restatement(self, restatement: PerformanceRestatement) -> IntakeResult:
        existing = self._buffer.get(restatement.application_id)
        if existing is None:
            return IntakeResult(
                accepted=False,
                record=None,
                error_code=CollectorErrorCode.UNKNOWN_APPLICATION,
                detail=f"application_id={restatement.application_id} not found in active buffer",
            )
        if restatement.outcome_ts < existing.origination_ts:
            self._leakage_quarantined_count += 1
            return IntakeResult(
                accepted=False,
                record=existing,
                error_code=CollectorErrorCode.TEMPORAL_LEAKAGE,
                detail="restatement outcome_ts precedes origination_ts",
            )
        new_state = (
            FinancialState.WRITEOFF_ANOMALY
            if restatement.is_writeoff_restatement
            else existing.financial_state
        )
        updated = replace(
            existing,
            outcome_ts=restatement.outcome_ts,
            defaulted=restatement.defaulted,
            financial_state=new_state,
        )
        self._buffer[existing.application_id] = updated
        if new_state != existing.financial_state:
            self._tri_state_counts[new_state.value] = (
                self._tri_state_counts.get(new_state.value, 0) + 1
            )
        return IntakeResult(
            accepted=True,
            record=updated,
            error_code=None,
            detail="restated",
        )

    def extract_oof_training_slice(
        self,
        cohort_id: str,
        target_fold_id: int,
        as_of_ts: int,
        *,
        require_labeled: bool = True,
    ) -> list[ApplicationRecord]:
        """Return strictly leak-free out-of-fold records observable on or before as_of_ts."""
        results: list[ApplicationRecord] = []
        for record in self._buffer.values():
            if record.cohort_id != cohort_id:
                continue
            if record.fold_id == target_fold_id:
                continue
            if record.origination_ts > as_of_ts:
                continue
            if record.outcome_ts is not None and record.outcome_ts > as_of_ts:
                # Outcome occurred after the fold cutoff; strip future label to prevent leakage.
                if require_labeled:
                    continue
                results.append(replace(record, outcome_ts=None, defaulted=None))
                continue
            if require_labeled and (record.outcome_ts is None or record.defaulted is None):
                continue
            results.append(record)
        results.sort(key=lambda r: (r.origination_ts, r.application_id))
        return results

    def list_cohort_records(self, cohort_id: str) -> list[ApplicationRecord]:
        records = [rec for rec in self._buffer.values() if rec.cohort_id == cohort_id]
        records.sort(key=lambda r: (r.origination_ts, r.application_id))
        return records

    def get_record(self, application_id: str) -> ApplicationRecord | None:
        return self._buffer.get(application_id)

    def snapshot(self) -> CollectorSnapshot:
        return CollectorSnapshot(
            buffer_size=len(self._buffer),
            max_buffer_size=self._max_buffer_size,
            watermark_ts=self._watermark_ts,
            accepted_count=self._accepted_count,
            duplicate_count=self._duplicate_count,
            late_dropped_count=self._late_dropped_count,
            leakage_quarantined_count=self._leakage_quarantined_count,
            evicted_count=self._evicted_count,
            tri_state_counts=dict(self._tri_state_counts),
        )
