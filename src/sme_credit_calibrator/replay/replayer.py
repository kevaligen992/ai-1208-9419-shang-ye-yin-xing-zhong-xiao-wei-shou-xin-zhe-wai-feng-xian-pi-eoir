"""Streaming credit replay with per-period out-of-fold calibration.

The replayer is a deterministic, single-pass-at-a-time recomputation of the
scorecard calibration pipeline over the same application batch that originally
went through intake.  Each run:

1. pins an immutable :class:`ReplayBasis` (correction facts as of one ledger
   generation) - every period in the result shares that basis;
2. groups applications into periods (``fold_id`` by default, or time buckets);
3. replays the alignment -> IPW industry debiasing -> calibrated PD pipeline
   with fresh streaming accumulators in chronological period order;
4. scores per-period calibration: labeled count, observed default rate, mean
   predicted PD, Brier score and binned ECE under the as-of cutoff.

The replayer never mutates the live engine modules and never writes the sealed
registry, which is what makes concurrent correction + replay safe and keeps
time/memory close to the original intake baseline.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from sme_credit_calibrator.app_collector.contracts import (
    ApplicationRecord,
    CurrencyUnit,
    FinancialState,
)
from sme_credit_calibrator.app_collector.service import ApplicationCollector
from sme_credit_calibrator.feature_aligner import FeatureAligner, UnitScaleTable
from sme_credit_calibrator.ipw_debiaser import DebiasConfig, IpwDebiaser
from sme_credit_calibrator.pd_calibrator import CalibrationParams, PdCalibrator
from sme_credit_calibrator.replay.contracts import PeriodCalibration, ReplayBasis

_INF_TS = 2**62


@dataclass
class _PeriodAcc:
    period_id: str
    cutoff_ts: int
    cutoff_source: str
    n_applications: int = 0
    n_labeled: int = 0
    default_count: int = 0
    pd_sum: float = 0.0
    brier_sum: float = 0.0
    bin_counts: list[int] = field(default_factory=lambda: [0] * 10)
    bin_pd_sums: list[float] = field(default_factory=lambda: [0.0] * 10)
    bin_default_sums: list[float] = field(default_factory=lambda: [0.0] * 10)
    industries: dict[str, list[float]] = field(default_factory=dict)  # [labeled, defaults]

    def add_label(self, pd_value: float, defaulted: bool, bins: int) -> None:
        y = 1.0 if defaulted else 0.0
        self.n_labeled += 1
        self.default_count += int(defaulted)
        self.pd_sum += pd_value
        self.brier_sum += (pd_value - y) ** 2
        idx = min(bins - 1, max(0, int(pd_value * bins)))
        self.bin_counts[idx] += 1
        self.bin_pd_sums[idx] += pd_value
        self.bin_default_sums[idx] += y

    def add_industry_label(self, industry: str, defaulted: bool) -> None:
        cell = self.industries.setdefault(industry, [0.0, 0.0])
        cell[0] += 1
        cell[1] += int(defaulted)

    def finalize(self, basis_generation: int, status: str) -> PeriodCalibration:
        rate = self.default_count / self.n_labeled if self.n_labeled else 0.0
        mean_pd = self.pd_sum / self.n_labeled if self.n_labeled else 0.0
        brier = self.brier_sum / self.n_labeled if self.n_labeled else 0.0
        ece = 0.0
        n_bins = len(self.bin_counts)
        for idx in range(n_bins):
            cnt = self.bin_counts[idx]
            if cnt == 0:
                continue
            avg_p = self.bin_pd_sums[idx] / cnt
            avg_y = self.bin_default_sums[idx] / cnt
            ece += (cnt / self.n_labeled) * abs(avg_p - avg_y) if self.n_labeled else 0.0
        industry_breakdown: dict[str, dict[str, float]] = {}
        for industry, (labeled, defaults) in sorted(self.industries.items()):
            industry_breakdown[industry] = {
                "labeled_count": int(labeled),
                "default_count": int(defaults),
                "default_rate": (defaults / labeled if labeled else 0.0),
            }
        return PeriodCalibration(
            period_id=self.period_id,
            cutoff_ts=self.cutoff_ts,
            status=status,
            basis_generation=basis_generation,
            n_applications=self.n_applications,
            n_labeled=self.n_labeled,
            default_count=self.default_count,
            observed_default_rate=rate,
            mean_predicted_pd=mean_pd,
            brier_score=brier,
            ece=ece,
            cutoff_source=self.cutoff_source,
            industry_breakdown=industry_breakdown,
        )


class CreditReplayer:
    """Replay application batches into per-period OOF calibration reports."""

    def __init__(
        self,
        scorecard: Any | None = None,
        *,
        calibration_bins: int = 10,
    ) -> None:
        self._scorecard = scorecard
        self._bins = calibration_bins
        self._parser = ApplicationCollector()

    def bind_scorecard(self, scorecard: Any) -> None:
        self._scorecard = scorecard

    # ----------------------------------------------------------- construction

    def _scorecard_fields(self) -> dict[str, Any]:
        sc = self._scorecard
        if sc is None:
            return {
                "version_id": "sc_2026_q4_v1",
                "revision": 1,
                "slope": 0.92,
                "intercept": -0.35,
                "ood_z_threshold": 4.2,
                "fx": dict(
                    {
                        CurrencyUnit.CNY_YUAN.value: 1.0,
                        CurrencyUnit.CNY_WAN.value: 10000.0,
                        CurrencyUnit.CNY_MILLION.value: 1_000_000.0,
                        CurrencyUnit.USD_K.value: 7200.0,
                        CurrencyUnit.HKD_WAN.value: 9200.0,
                    }
                ),
                "propensity_floor": 0.08,
                "propensity_ceiling": 0.98,
                "industry_prior_weight": 12.0,
            }
        return {
            "version_id": str(getattr(sc, "version_id")),
            "revision": int(getattr(sc, "revision", 1)),
            "slope": float(getattr(sc, "calibration_slope", 0.92)),
            "intercept": float(getattr(sc, "calibration_intercept", -0.35)),
            "ood_z_threshold": float(getattr(sc, "ood_z_threshold", 4.2)),
            "fx": dict(getattr(sc, "fx_to_cny_yuan", {}) or {}),
            "propensity_floor": float(getattr(sc, "propensity_floor", 0.08)),
            "propensity_ceiling": float(getattr(sc, "propensity_ceiling", 0.98)),
            "industry_prior_weight": float(getattr(sc, "industry_prior_weight", 12.0)),
        }

    def _build_pipeline(self) -> tuple[FeatureAligner, IpwDebiaser, PdCalibrator]:
        fields = self._scorecard_fields()
        aligner = FeatureAligner(
            UnitScaleTable(
                version_id=fields["version_id"],
                revision=fields["revision"],
                fx_to_cny_yuan=fields["fx"],
            )
        )
        debiaser = IpwDebiaser(
            DebiasConfig(
                propensity_floor=fields["propensity_floor"],
                propensity_ceiling=fields["propensity_ceiling"],
                industry_prior_weight=fields["industry_prior_weight"],
            ),
            scorecard_version=fields["version_id"],
            scorecard_revision=fields["revision"],
        )
        calibrator = PdCalibrator(
            CalibrationParams(
                version_id=fields["version_id"],
                revision=fields["revision"],
                slope=fields["slope"],
                intercept=fields["intercept"],
                ood_z_threshold=fields["ood_z_threshold"],
                calibration_bins=self._bins,
            )
        )
        return aligner, debiaser, calibrator

    def parse_record(self, item: Any) -> ApplicationRecord:
        if isinstance(item, ApplicationRecord):
            return item
        return self._parser.parse_payload(item)

    # ------------------------------------------------------------------ replay

    def replay(
        self,
        cohort_id: str,
        applications: Sequence[Any],
        basis: ReplayBasis,
        *,
        cutoffs: Mapping[str, int] | None = None,
        period_key: str = "fold_id",
        period_seconds: int | None = None,
        period_resolver: Callable[[ApplicationRecord], str] | None = None,
        on_period: Callable[[PeriodCalibration], None] | None = None,
        status_for_period: Callable[[str], str] | None = None,
    ) -> list[PeriodCalibration]:
        """Compute one consistent per-period calibration pass."""
        if period_key == "origination_bucket" and not period_seconds:
            raise ValueError("period_seconds is required for origination_bucket periods")
        cutoffs = dict(cutoffs or {})

        # Group raw inputs by period without copying payload data.
        grouped: dict[str, list[Any]] = {}
        period_min_ts: dict[str, int] = {}
        for raw in applications:
            # Resolve period from a lightweight parse of identifiers only when
            # the resolver/key needs fields; parse fully inside the period loop
            # to keep the grouping cheap for mapping inputs.
            pid = self._period_id_raw(raw, period_key, period_seconds, period_resolver)
            grouped.setdefault(pid, []).append(raw)
            ts = self._orig_ts_raw(raw)
            period_min_ts[pid] = min(period_min_ts.get(pid, ts), ts)

        ordered_periods = sorted(grouped, key=lambda pid: (period_min_ts[pid], pid))
        aligner, debiaser, calibrator = self._build_pipeline()
        results: list[PeriodCalibration] = []

        for pid in ordered_periods:
            raw_items = grouped[pid]
            records = [self.parse_record(item) for item in raw_items]
            records.sort(key=lambda r: (r.origination_ts, r.application_id))

            explicit_cutoff = cutoffs.get(pid)
            cutoff_source = "explicit" if explicit_cutoff is not None else "inferred_max_outcome"
            if explicit_cutoff is None:
                observable = [
                    r.outcome_ts
                    for r in records
                    if r.outcome_ts is not None and r.defaulted is not None
                ]
                cutoff = max(observable) if observable else _INF_TS
            else:
                cutoff = int(explicit_cutoff)

            acc = _PeriodAcc(
                period_id=pid,
                cutoff_ts=cutoff,
                cutoff_source=cutoff_source,
                bin_counts=[0] * self._bins,
                bin_pd_sums=[0.0] * self._bins,
                bin_default_sums=[0.0] * self._bins,
            )
            for record in records:
                acc.n_applications += 1
                record = self._apply_basis_overlay(record, basis)
                aligned = aligner.align(record, update_stats=True)
                debiaser.observe(record, aligned=aligned)
                calibrated = calibrator.calibrate(
                    aligned, debiaser=debiaser, observed_default=None
                )
                if (
                    record.defaulted is not None
                    and record.outcome_ts is not None
                    and record.outcome_ts <= cutoff
                ):
                    acc.add_label(calibrated.calibrated_pd, bool(record.defaulted), self._bins)
                    acc.add_industry_label(record.industry, bool(record.defaulted))

            status = status_for_period(pid) if status_for_period else "OPEN"
            period_report = acc.finalize(basis.generation, status)
            results.append(period_report)
            if on_period is not None:
                on_period(period_report)
        return results

    @staticmethod
    def _apply_basis_overlay(record: ApplicationRecord, basis: ReplayBasis) -> ApplicationRecord:
        event = basis.facts.get(record.application_id)
        if event is None:
            return record
        from dataclasses import replace

        state = (
            FinancialState.WRITEOFF_ANOMALY
            if event.is_writeoff
            else record.financial_state
        )
        return replace(
            record,
            outcome_ts=event.outcome_ts,
            defaulted=event.defaulted,
            financial_state=state,
        )

    @staticmethod
    def _orig_ts_raw(raw: Any) -> int:
        if isinstance(raw, ApplicationRecord):
            return raw.origination_ts
        return int(raw.get("origination_ts", 0))

    @staticmethod
    def _period_id_raw(
        raw: Any,
        period_key: str,
        period_seconds: int | None,
        resolver: Callable[[ApplicationRecord], str] | None,
    ) -> str:
        if resolver is not None:
            # Resolver expects a parsed record; callers using a custom resolver
            # opt into parse cost here.
            return resolver(CreditReplayer._parse_static(raw))
        if isinstance(raw, ApplicationRecord):
            if period_key == "fold_id":
                return f"fold-{raw.fold_id}"
            return f"p-{raw.origination_ts // int(period_seconds)}"
        if period_key == "fold_id":
            return f"fold-{int(raw.get('fold_id', 0))}"
        return f"p-{int(raw.get('origination_ts', 0)) // int(period_seconds)}"

    @staticmethod
    def _parse_static(raw: Any) -> ApplicationRecord:
        return ApplicationCollector().parse_payload(raw)


def measure_replay(
    replayer: CreditReplayer,
    cohort_id: str,
    applications: Sequence[Any],
    basis: ReplayBasis,
    **kwargs: Any,
) -> tuple[list[PeriodCalibration], float]:
    started = time.perf_counter()
    periods = replayer.replay(cohort_id, applications, basis, **kwargs)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return periods, elapsed_ms
