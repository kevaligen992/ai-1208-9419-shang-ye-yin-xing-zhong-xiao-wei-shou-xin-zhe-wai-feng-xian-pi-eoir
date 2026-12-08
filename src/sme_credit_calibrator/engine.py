from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import tempfile
import threading
import time
import tracemalloc
from typing import Any, Mapping, Sequence

from sme_credit_calibrator.app_collector import (
    ApplicationCollector,
    ApplicationRecord,
    CurrencyUnit,
    FinancialState,
    IntakeResult,
    PerformanceRestatement,
)
from sme_credit_calibrator.cohort_psi import CohortDriftReport, CohortPsiMonitor, PsiConfig
from sme_credit_calibrator.credit_gate import (
    CreditGateArbiter,
    GatePolicyConfig,
    UnderwritingDecision,
)
from sme_credit_calibrator.feature_aligner import (
    DEFAULT_FX_TO_CNY_YUAN,
    FeatureAligner,
    UnitScaleTable,
)
from sme_credit_calibrator.ipw_debiaser import DebiasConfig, IpwDebiaser
from sme_credit_calibrator.online_covar import OnlineCovarianceEngine, OnlineUnivariateStats
from sme_credit_calibrator.pd_calibrator import (
    CalibrationParams,
    PdCalibrator,
    stable_sigmoid,
)
from sme_credit_calibrator.underwrite_db import (
    RevisionConflictError,
    RollbackResult,
    ScorecardVersion,
    UnderwriteStore,
)
from sme_credit_calibrator.replay import (
    BatchInterruptedError,
    RestatementService,
)


def default_data_dir() -> Path:
    env_dir = os.environ.get("APP_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(tempfile.gettempdir()) / "sme_credit_calibrator_data"


def load_profile_config(config_path: Path | None = None) -> dict[str, Any]:
    candidates: list[Path] = []
    if config_path is not None:
        candidates.append(config_path)
    repo_root = Path(__file__).resolve().parents[2]
    candidates.append(repo_root / "configs" / "profile.json")
    for path in candidates:
        if path.is_file():
            return dict(json.loads(path.read_text(encoding="utf-8")))
    return {
        "service_name": "sme_credit_calibrator",
        "default_scorecard": {
            "version_id": "sc_2026_q4_v1",
            "revision": 1,
            "calibration_slope": 0.92,
            "calibration_intercept": -0.35,
            "approve_pd_cutoff": 0.045,
            "manual_review_pd_cutoff": 0.11,
            "thin_file_pd_cutoff": 0.058,
            "drift_warn_psi": 0.12,
            "drift_hold_psi": 0.25,
            "ood_z_threshold": 4.2,
            "propensity_floor": 0.08,
            "propensity_ceiling": 0.98,
            "industry_prior_weight": 12.0,
            "fx_to_cny_yuan": dict(DEFAULT_FX_TO_CNY_YUAN),
        },
        "collector": {
            "max_buffer_size": 4096,
            "watermark_lag_seconds": 86400,
        },
        "cohort_psi": {
            "num_bins": 10,
            "window_size": 500,
            "min_baseline_samples": 20,
            "smoothing_alpha": 0.5,
        },
    }


def _scorecard_from_mapping(data: Mapping[str, Any]) -> ScorecardVersion:
    fx_raw = data.get("fx_to_cny_yuan") or DEFAULT_FX_TO_CNY_YUAN
    fx = {str(k): float(v) for k, v in fx_raw.items()}
    return ScorecardVersion(
        version_id=str(data["version_id"]),
        revision=int(data.get("revision", 1)),
        calibration_slope=float(data.get("calibration_slope", 0.92)),
        calibration_intercept=float(data.get("calibration_intercept", -0.35)),
        approve_pd_cutoff=float(data.get("approve_pd_cutoff", 0.045)),
        manual_review_pd_cutoff=float(data.get("manual_review_pd_cutoff", 0.11)),
        thin_file_pd_cutoff=float(data.get("thin_file_pd_cutoff", 0.058)),
        drift_warn_psi=float(data.get("drift_warn_psi", 0.12)),
        drift_hold_psi=float(data.get("drift_hold_psi", 0.25)),
        ood_z_threshold=float(data.get("ood_z_threshold", 4.2)),
        propensity_floor=float(data.get("propensity_floor", 0.08)),
        propensity_ceiling=float(data.get("propensity_ceiling", 0.98)),
        industry_prior_weight=float(data.get("industry_prior_weight", 12.0)),
        fx_to_cny_yuan=fx,
        is_active=True,
        created_ts=int(data.get("created_ts", 0)),
        notes=str(data.get("notes", "")),
    )


class CreditCalibrationEngine:
    """Coordinates the eight SME credit calibration modules with version propagation."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        *,
        config_path: Path | None = None,
        db_filename: str = "underwrite.db",
    ) -> None:
        self._profile = load_profile_config(config_path)
        self._data_dir = Path(data_dir) if data_dir is not None else default_data_dir()
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

        collector_cfg = self._profile.get("collector", {})
        psi_cfg_raw = self._profile.get("cohort_psi", {})

        self.store = UnderwriteStore(self._data_dir / db_filename)
        default_sc = _scorecard_from_mapping(self._profile["default_scorecard"])
        active_sc = self.store.ensure_default_scorecard(default_sc)

        self.collector = ApplicationCollector(
            max_buffer_size=int(collector_cfg.get("max_buffer_size", 4096)),
            watermark_lag_seconds=int(collector_cfg.get("watermark_lag_seconds", 86400)),
        )
        self.aligner = FeatureAligner()
        self.debiaser = IpwDebiaser()
        self.calibrator = PdCalibrator()
        self.psi_monitor = CohortPsiMonitor(
            PsiConfig(
                num_bins=int(psi_cfg_raw.get("num_bins", 10)),
                window_size=int(psi_cfg_raw.get("window_size", 500)),
                min_baseline_samples=int(psi_cfg_raw.get("min_baseline_samples", 20)),
                smoothing_alpha=float(psi_cfg_raw.get("smoothing_alpha", 0.5)),
                warn_threshold=active_sc.drift_warn_psi,
                hold_threshold=active_sc.drift_hold_psi,
            )
        )
        self.gate = CreditGateArbiter()
        self._propagate_version(active_sc, reset_recent_drift=False)

        # Durable correction lifecycle + arbitrated per-period credit replay.
        self.corrections = RestatementService(
            self._data_dir / "corrections.db",
            collector=self.collector,
            store=self.store,
            debiaser=self.debiaser,
            scorecard_provider=self.store.get_active_scorecard,
            decision_pd_provider=self.store.get_latest_decision_pd,
        )

    def _propagate_version(
        self,
        scorecard: ScorecardVersion,
        *,
        reset_recent_drift: bool = False,
    ) -> None:
        """Bind all scoring, debiasing, drift, and policy modules to one scorecard version."""
        self.aligner.bind_version(
            UnitScaleTable(
                version_id=scorecard.version_id,
                revision=scorecard.revision,
                fx_to_cny_yuan=dict(scorecard.fx_to_cny_yuan),
            )
        )
        self.debiaser.bind_version(
            scorecard.version_id,
            scorecard.revision,
            config=DebiasConfig(
                propensity_floor=scorecard.propensity_floor,
                propensity_ceiling=scorecard.propensity_ceiling,
                industry_prior_weight=scorecard.industry_prior_weight,
            ),
        )
        self.calibrator.bind_version(
            CalibrationParams(
                version_id=scorecard.version_id,
                revision=scorecard.revision,
                slope=scorecard.calibration_slope,
                intercept=scorecard.calibration_intercept,
                ood_z_threshold=scorecard.ood_z_threshold,
            )
        )
        self.psi_monitor.bind_version(
            scorecard.version_id,
            scorecard.revision,
            warn_threshold=scorecard.drift_warn_psi,
            hold_threshold=scorecard.drift_hold_psi,
            reset_recent=reset_recent_drift,
        )
        self.gate.bind_version(
            GatePolicyConfig(
                version_id=scorecard.version_id,
                revision=scorecard.revision,
                approve_pd_cutoff=scorecard.approve_pd_cutoff,
                manual_review_pd_cutoff=scorecard.manual_review_pd_cutoff,
                thin_file_pd_cutoff=scorecard.thin_file_pd_cutoff,
            )
        )

    def active_scorecard(self) -> ScorecardVersion:
        with self._lock:
            return self.store.get_active_scorecard()

    def publish_scorecard(
        self,
        payload: Mapping[str, Any],
        *,
        expected_revision: int,
    ) -> ScorecardVersion:
        with self._lock:
            active = self.store.get_active_scorecard()
            merged = active.to_dict()
            merged.update(dict(payload))
            sc = _scorecard_from_mapping(merged)
            published = self.store.publish_scorecard(sc, expected_revision=expected_revision)
            self._propagate_version(published, reset_recent_drift=False)
            return published

    def rollback_scorecard(
        self,
        target_version_id: str,
        *,
        expected_revision: int,
        reason: str = "operational_rollback",
    ) -> RollbackResult:
        with self._lock:
            result = self.store.rollback_to_version(
                target_version_id,
                expected_revision=expected_revision,
                reason=reason,
            )
            active = self.store.get_active_scorecard()
            self._propagate_version(active, reset_recent_drift=False)
            return result

    def restate_chargeoffs(
        self,
        cohort_id: str,
        restatements: Sequence[PerformanceRestatement],
        *,
        reason: str = "chargeoff_restatement",
        batch_id: str | None = None,
        interrupt_after: int | None = None,
    ) -> dict[str, Any]:
        """Apply a write-off restatement batch.

        The batch is durable and idempotent: retrying the same ``batch_id``
        after an interruption (or after success) applies each correction at
        most once.  Corrections update the collector record when it is still in
        the bounded buffer, quarantine affected persisted decisions, and always
        revise the current-period industry calibration and cohort default rate
        via the durable correction board - even when the application has been
        evicted from the intake buffer.  Late corrections targeting sealed
        periods never mutate the frozen backtests.
        """
        with self._lock:
            result = self.corrections.apply_batch(
                list(restatements),
                cohort_id=cohort_id,
                batch_id=batch_id,
                reason=reason,
                interrupt_after=interrupt_after,
            )
        return result.legacy_restatement_dict()

    def apply_correction_batch(
        self,
        items: Sequence[Any],
        *,
        cohort_id: str = "",
        batch_id: str | None = None,
        reason: str = "chargeoff_restatement",
        interrupt_after: int | None = None,
    ) -> dict[str, Any]:
        """Apply a correction batch from mappings / ``CorrectionItem`` objects."""
        with self._lock:
            result = self.corrections.apply_batch(
                items,
                cohort_id=cohort_id,
                batch_id=batch_id,
                reason=reason,
                interrupt_after=interrupt_after,
            )
        return result.to_dict()

    def seal_replay_period(
        self,
        cohort_id: str,
        period_id: str,
        cutoff_ts: int | None = None,
        *,
        applications: Sequence[Mapping[str, Any] | ApplicationRecord] | None = None,
        basis_generation: int | None = None,
        period_key: str = "fold_id",
        period_seconds: int | None = None,
    ) -> dict[str, Any]:
        """Seal one period's out-of-fold calibration as an immutable backtest."""
        with self._lock:
            return self.corrections.seal_period(
                cohort_id,
                period_id,
                cutoff_ts,
                applications=list(applications) if applications is not None else None,
                basis_generation=basis_generation,
                period_key=period_key,
                period_seconds=period_seconds,
            )

    def run_credit_replay(
        self,
        cohort_id: str,
        applications: Sequence[Mapping[str, Any] | ApplicationRecord] | None = None,
        *,
        cutoffs: Mapping[str, int] | None = None,
        period_key: str = "fold_id",
        period_seconds: int | None = None,
        basis_generation: int | None = None,
        run_id: str | None = None,
        on_period: Any | None = None,
        withdraw_on_basis_advanced: bool = False,
    ) -> dict[str, Any]:
        """Replay the credit pipeline and reconcile per-period OOF calibration.

        Every returned period shares one pinned correction basis; the arbiter
        decision in ``arbitration`` states whether the in-flight result is
        deliverable (and under which basis).
        """
        report = self.corrections.run_replay(
            cohort_id,
            list(applications) if applications is not None else None,
            cutoffs=cutoffs,
            period_key=period_key,
            period_seconds=period_seconds,
            basis_generation=basis_generation,
            run_id=run_id,
            on_period=on_period,
            withdraw_on_basis_advanced=withdraw_on_basis_advanced,
        )
        return report.to_dict()

    def replay_credit(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Alias for :meth:`run_credit_replay`."""
        return self.run_credit_replay(*args, **kwargs)

    def current_cohort_default_rate(self, cohort_id: str) -> float | None:
        return self.corrections.cohort_default_rate(cohort_id)

    def current_industry_calibration(self, industry: str) -> dict[str, Any] | None:
        return self.corrections.industry_calibration(industry)

    def correction_calibration_snapshot(self) -> dict[str, Any]:
        return self.corrections.board_snapshot()

    def sealed_periods(self, cohort_id: str) -> list[dict[str, Any]]:
        return self.corrections.sealed_periods(cohort_id)

    def evaluate_application(
        self,
        payload: Mapping[str, Any] | ApplicationRecord,
        *,
        enforce_watermark: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            intake: IntakeResult = self.collector.ingest(
                payload, enforce_watermark=enforce_watermark
            )
            if not intake.accepted or intake.record is None:
                return {
                    "accepted": False,
                    "error_code": intake.error_code.value if intake.error_code else "REJECTED",
                    "detail": intake.detail,
                    "decision": None,
                }

            record = intake.record
            # Durable application fact: write-off corrections must resolve the
            # industry/cohort even after this record leaves the bounded buffer.
            self.corrections.remember_application(record)
            aligned = self.aligner.align(record, update_stats=True)
            self.debiaser.observe(record, aligned=aligned)
            calibrated = self.calibrator.calibrate(
                aligned,
                debiaser=self.debiaser,
                observed_default=record.defaulted,
            )
            self.psi_monitor.observe(
                record.cohort_id,
                calibrated.adjusted_logit,
                defaulted=record.defaulted,
            )
            drift_report = self.psi_monitor.evaluate(record.cohort_id)
            decision = self.gate.evaluate(record, calibrated, drift_report)
            persisted, created = self.store.save_decision_idempotent(decision)
            self.corrections.bind_decision_pd(record.application_id, persisted.calibrated_pd)
            return {
                "accepted": True,
                "created": created,
                "quarantined_outcome": intake.quarantined_outcome,
                "evicted_count": len(intake.evicted_ids),
                "decision": persisted.to_dict(),
                "calibrated_pd": round(calibrated.calibrated_pd, 6),
                "ood_tags": [t.value for t in calibrated.ood_tags],
                "drift_severity": drift_report.severity.value,
                "psi_value": round(drift_report.psi_value, 6),
            }

    def evaluate_batch(
        self,
        cohort_id: str,
        items: Sequence[Mapping[str, Any]],
        *,
        enforce_watermark: bool = True,
    ) -> dict[str, Any]:
        results: list[dict[str, Any]] = []
        accepted = 0
        rejected = 0
        for raw in items:
            enriched = dict(raw)
            enriched.setdefault("cohort_id", cohort_id)
            res = self.evaluate_application(enriched, enforce_watermark=enforce_watermark)
            results.append(res)
            if res["accepted"]:
                accepted += 1
            else:
                rejected += 1
        return {
            "cohort_id": cohort_id,
            "scorecard_version": self.active_scorecard().version_id,
            "scorecard_revision": self.active_scorecard().revision,
            "accepted": accepted,
            "rejected": rejected,
            "results": results,
        }

    def get_cohort_psi(self, cohort_id: str) -> CohortDriftReport:
        with self._lock:
            return self.psi_monitor.evaluate(cohort_id)

    def get_cohort_decisions(
        self,
        cohort_id: str,
        *,
        include_stale: bool = True,
        limit: int = 200,
    ) -> list[UnderwritingDecision]:
        with self._lock:
            return self.store.list_decisions(
                cohort_id, include_stale=include_stale, limit=limit
            )

    def health_summary(self) -> dict[str, Any]:
        with self._lock:
            active = self.store.get_active_scorecard()
            snap = self.collector.snapshot()
            metrics = self.calibrator.metrics()
            return {
                "status": "ok",
                "service": "sme_credit_calibrator",
                "journal_mode": self.store.journal_mode(),
                "active_scorecard_version": active.version_id,
                "active_scorecard_revision": active.revision,
                "collector_buffer_size": snap.buffer_size,
                "scored_count": metrics.scored_count,
                "brier_score": round(metrics.brier_score, 6),
                "ece": round(metrics.ece, 6),
                "correction_generation": self.corrections.generation,
                "correction_facts": self.corrections.board.fact_count,
            }

    def close(self) -> None:
        with self._lock:
            self.corrections.close()
            self.store.close()


def _synthetic_application(
    idx: int,
    cohort_id: str,
    rng: random.Random,
    *,
    base_ts: int = 1730419200,
    logit_shift: float = 0.0,
) -> dict[str, Any]:
    industries = (
        "precision_mfg",
        "wholesale_trade",
        "logistics",
        "catering_micro",
        "crossborder_ecom",
    )
    units = (
        CurrencyUnit.CNY_YUAN,
        CurrencyUnit.CNY_WAN,
        CurrencyUnit.CNY_MILLION,
        CurrencyUnit.USD_K,
        CurrencyUnit.HKD_WAN,
    )
    industry = industries[idx % len(industries)]
    unit = units[idx % len(units)]
    fx = DEFAULT_FX_TO_CNY_YUAN[unit.value]

    raw_logit = rng.gauss(-3.0 + logit_shift, 0.85)
    rev_cny = max(200_000.0, rng.gauss(5_500_000.0, 1_800_000.0))
    debt_cny = rev_cny * rng.uniform(0.05, 0.55)

    state = FinancialState.OBSERVED
    rev_amt: float | None = rev_cny / fx
    debt_amt: float | None = debt_cny / fx
    if idx % 17 == 0:
        state = FinancialState.MISSING_FINANCIAL
        rev_amt = None
        debt_amt = None
    elif idx % 13 == 0:
        state = FinancialState.ZERO_LIABILITY
        debt_amt = 0.0
    elif idx % 41 == 0:
        state = FinancialState.WRITEOFF_ANOMALY

    prop = max(0.03, min(0.95, 0.72 - 0.12 * max(0.0, raw_logit + 2.5)))
    thin_file = idx % 4 == 0
    orig_ts = base_ts + idx * 120
    has_label = idx % 3 != 0
    true_pd = stable_sigmoid(0.92 * raw_logit - 0.35)
    defaulted = (rng.random() < true_pd) if has_label else None
    outcome_ts = (orig_ts + 86400 * 30) if has_label else None

    return {
        "application_id": f"{cohort_id}-APP-{idx:06d}",
        "cohort_id": cohort_id,
        "industry": industry,
        "origination_ts": orig_ts,
        "fold_id": idx % 5,
        "raw_logit": round(raw_logit, 6),
        "revenue_amount": None if rev_amt is None else round(rev_amt, 6),
        "debt_amount": None if debt_amt is None else round(debt_amt, 6),
        "currency_unit": unit.value,
        "financial_state": state.value,
        "approval_propensity": round(prop, 6),
        "thin_file": thin_file,
        "outcome_ts": outcome_ts,
        "defaulted": defaulted,
    }


def run_demo(data_dir: str | Path | None = None) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        work_dir = Path(data_dir) if data_dir is not None else Path(tmp)
        engine = CreditCalibrationEngine(work_dir)
        try:
            cohort_id = "mfg_east_2026"
            rng = random.Random(202611)
            # 1) Establish baseline cohort distribution
            baseline_items = [_synthetic_application(i, cohort_id, rng) for i in range(30)]
            base_res = engine.evaluate_batch(cohort_id, baseline_items)

            # 2) Publish scorecard v2 and evaluate shifted cohort batch
            active = engine.active_scorecard()
            v2 = engine.publish_scorecard(
                {
                    "version_id": "sc_2026_q4_v2",
                    "calibration_slope": 0.95,
                    "calibration_intercept": -0.25,
                    "notes": "Q4 recalibration release",
                },
                expected_revision=active.revision,
            )
            drifted_items = [
                _synthetic_application(30 + i, cohort_id, rng, logit_shift=2.6)
                for i in range(25)
            ]
            drift_res = engine.evaluate_batch(cohort_id, drifted_items)
            psi_report = engine.get_cohort_psi(cohort_id)

            # 3) Roll back to v1 and isolate stale v2 decisions
            rollback = engine.rollback_scorecard(
                active.version_id,
                expected_revision=v2.revision,
                reason="drift_guard_rollback",
            )
            decisions = engine.get_cohort_decisions(cohort_id, include_stale=True, limit=100)
            stale_count = sum(1 for d in decisions if d.status.value == "SUPERSEDED_STALE")
            return {
                "cohort_id": cohort_id,
                "baseline_accepted": base_res["accepted"],
                "drifted_accepted": drift_res["accepted"],
                "psi_report": psi_report.to_dict(),
                "rollback": rollback.to_dict(),
                "stale_decisions_isolated": stale_count,
                "active_scorecard": engine.active_scorecard().version_id,
                "journal_mode": engine.store.journal_mode(),
                "calibration_metrics": {
                    "brier_score": round(engine.calibrator.metrics().brier_score, 6),
                    "ece": round(engine.calibrator.metrics().ece, 6),
                    "ood_count": engine.calibrator.metrics().ood_count,
                },
            }
        finally:
            engine.close()


def run_bench(items: int = 1500) -> dict[str, Any]:
    if items < 50:
        raise ValueError("items must be >= 50")
    rng = random.Random(9419)
    cohort_id = "bench_cohort"
    workload = [_synthetic_application(i, cohort_id, rng) for i in range(items)]

    with tempfile.TemporaryDirectory() as tmp:
        engine = CreditCalibrationEngine(tmp)
        try:
            latencies_ms: list[float] = []
            tracemalloc.start()
            t_start = time.perf_counter()
            for item in workload:
                t0 = time.perf_counter()
                engine.evaluate_application(item, enforce_watermark=False)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            elapsed_s = time.perf_counter() - t_start
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            latencies_ms.sort()
            p50 = latencies_ms[int(0.50 * (len(latencies_ms) - 1))]
            p95 = latencies_ms[int(0.95 * (len(latencies_ms) - 1))]
            throughput = items / max(elapsed_s, 1e-9)
            snap = engine.collector.snapshot()
            psi = engine.get_cohort_psi(cohort_id)
            return {
                "items": items,
                "elapsed_ms": round(elapsed_s * 1000.0, 3),
                "throughput_per_sec": round(throughput, 2),
                "p50_latency_ms": round(p50, 4),
                "p95_latency_ms": round(p95, 4),
                "peak_memory_bytes": int(peak_bytes),
                "buffer_size": snap.buffer_size,
                "evicted_count": snap.evicted_count,
                "psi_value": round(psi.psi_value, 6),
                "journal_mode": engine.store.journal_mode(),
            }
        finally:
            engine.close()


def run_fuzz(seed: int = 202611, trials: int = 60) -> dict[str, Any]:
    rng = random.Random(seed)

    # 1) Order & partition merge invariance with massive constant offset
    base_offset = 1e11
    deltas = [rng.gauss(0.0, 25.0) for _ in range(200)]
    values = [base_offset + d for d in deltas]
    seq_stats = OnlineUnivariateStats()
    seq_stats.update_batch(values)
    seq_snap = seq_stats.summary(ddof=0)

    max_order_err = 0.0
    for _ in range(trials):
        shuffled = list(values)
        rng.shuffle(shuffled)
        cut = rng.randint(1, len(shuffled) - 1)
        left = OnlineUnivariateStats()
        right = OnlineUnivariateStats()
        left.update_batch(shuffled[:cut])
        right.update_batch(shuffled[cut:])
        merged = left.merge(right).summary(ddof=0)
        max_order_err = max(
            max_order_err,
            abs(merged.mean - seq_snap.mean),
            abs(merged.variance - seq_snap.variance),
        )

    # 2) Affine scale & translation invariance check
    raw_series = [rng.uniform(100.0, 5000.0) for _ in range(120)]
    z_orig = FeatureAligner.standardize_series(raw_series)
    max_affine_err = 0.0
    for scale, shift in ((10000.0, 0.0), (1e6, 1e9), (0.001, -5e7)):
        transformed = [scale * x + shift for x in raw_series]
        z_trans = FeatureAligner.standardize_series(transformed)
        for a, b in zip(z_orig, z_trans):
            max_affine_err = max(max_affine_err, abs(a - b))

    # 3) Extreme logit overflow/underflow safety
    extreme_logits = [-1e6, -1000.0, -750.0, -50.0, 0.0, 50.0, 750.0, 1000.0, 1e6]
    extreme_pds = [stable_sigmoid(z) for z in extreme_logits]
    extreme_all_finite = all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in extreme_pds)

    # 4) Empty-bin & all-non-default PSI safety
    psi_mon = CohortPsiMonitor(PsiConfig(num_bins=10, min_baseline_samples=20))
    psi_mon.establish_baseline("sparse_cohort", [rng.gauss(-2.0, 1.0) for _ in range(40)])
    for _ in range(25):
        psi_mon.observe("sparse_cohort", 9.5, defaulted=False)
    sparse_report = psi_mon.evaluate("sparse_cohort")

    # 5) Optimistic revision conflict & temporal leakage quarantine
    quarantine_codes: list[str] = []
    conflict_caught = False
    with tempfile.TemporaryDirectory() as tmp:
        engine = CreditCalibrationEngine(tmp)
        try:
            bad_temporal = _synthetic_application(1, "fuzz_c", rng)
            bad_temporal["outcome_ts"] = bad_temporal["origination_ts"] - 3600
            bad_temporal["defaulted"] = True
            res = engine.evaluate_application(bad_temporal)
            if not res["accepted"] and res["error_code"]:
                quarantine_codes.append(str(res["error_code"]))

            try:
                engine.publish_scorecard(
                    {"version_id": "stale_v99"},
                    expected_revision=999,
                )
            except RevisionConflictError as exc:
                conflict_caught = exc.error_code.value == "REVISION_CONFLICT"
                quarantine_codes.append(exc.error_code.value)
        finally:
            engine.close()

    # 6) Bivariate zero-variance degeneracy check
    cov_eng = OnlineCovarianceEngine()
    for i in range(30):
        cov_eng.update(500.0, float(i))
    cov_snap = cov_eng.summary()

    passed = (
        max_order_err < 1e-6
        and max_affine_err < 1e-7
        and extreme_all_finite
        and math.isfinite(sparse_report.psi_value)
        and sparse_report.all_non_default_window
        and conflict_caught
        and cov_snap.degenerate
    )
    return {
        "passed": passed,
        "trials": trials,
        "max_order_merge_error": max_order_err,
        "max_affine_invariance_error": max_affine_err,
        "extreme_logit_finite": extreme_all_finite,
        "sparse_psi_value": round(sparse_report.psi_value, 6),
        "sparse_empty_bins": sparse_report.empty_bin_count,
        "all_non_default_window": sparse_report.all_non_default_window,
        "zero_var_degenerate_handled": cov_snap.degenerate,
        "optimistic_lock_conflict_caught": conflict_caught,
        "quarantine_error_codes": quarantine_codes,
    }


def __getattr__(name: str):
    # Lazy re-export keeps the fault scenario module (which imports the engine)
    # out of the engine's import cycle while supporting
    # ``from sme_credit_calibrator.engine import run_fault_replay``.
    if name == "run_fault_replay":
        from sme_credit_calibrator.replay.fault import run_fault_replay

        return run_fault_replay
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
