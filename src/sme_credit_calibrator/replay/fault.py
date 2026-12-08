"""Deterministic adversarial verification for write-off restatement + replay.

``run_fault_replay`` builds a period-blocked SME workload, seals every period
at an explicit cutoff, feeds shuffled late write-off corrections whose event
times precede the sealed cutoffs, exercises an interrupted-then-retried batch
and an idempotent retry, races corrections against in-flight replays through
the arbiter, reconciles every figure against an independent out-of-order
overlay calculation, and measures replay time/peak memory against an
isolated original-intake baseline (must stay within a 2x multiplier).

The returned report is JSON-serializable and carries ``passed`` plus named
``checks``; the CLI ``fault-replay`` subcommand prints it and exits non-zero
when any invariant or budget fails.
"""

from __future__ import annotations

import json
import random
import tempfile
import threading
import time
import tracemalloc
from pathlib import Path
from typing import Any

from sme_credit_calibrator.engine import CreditCalibrationEngine
from sme_credit_calibrator.feature_aligner import DEFAULT_FX_TO_CNY_YUAN
from sme_credit_calibrator.pd_calibrator import stable_sigmoid
from sme_credit_calibrator.replay.contracts import BatchInterruptedError

T0 = 1730419200  # 2024-11-01T00:00:00Z
DAY_SECONDS = 86400
PERIOD_DAYS = 14
CUTOFF_OFFSET_DAYS = 10
PERIODS = 4
INDUSTRIES = (
    "precision_mfg",
    "wholesale_trade",
    "logistics",
    "catering_micro",
    "crossborder_ecom",
)
UNITS = (
    "CNY_YUAN",
    "CNY_WAN",
    "CNY_MILLION",
    "USD_K",
    "HKD_WAN",
)
BUDGET_MULTIPLIER = 2.0


def _write_small_buffer_profile(work_dir: Path, buffer_size: int) -> Path:
    profile = {
        "service_name": "fault_replay_profile",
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
            "max_buffer_size": int(buffer_size),
            "watermark_lag_seconds": 86400,
        },
        "cohort_psi": {
            "num_bins": 10,
            "window_size": 500,
            "min_baseline_samples": 20,
            "smoothing_alpha": 0.5,
        },
    }
    path = work_dir / "fault_profile.json"
    path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def generate_fault_workload(
    items: int,
    seed: int = 20261208,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate chronological period blocks with early eviction targets.

    Targets (first five applications of each period) are ingested unlabeled so
    later write-off corrections add exactly one labeled fact each.  Targets are
    placed at the start of the stream and the collector buffer is configured
    smaller than one period, guaranteeing they have been evicted by correction
    time.
    """
    per_period = max(12, int(items) // PERIODS)
    rng = random.Random(seed)
    workload: list[dict[str, Any]] = []
    meta: list[dict[str, Any]] = []
    for p in range(PERIODS):
        period_start = T0 + p * PERIOD_DAYS * DAY_SECONDS
        cutoff_ts = period_start + CUTOFF_OFFSET_DAYS * DAY_SECONDS
        batch1: list[str] = []
        batch2: list[str] = []
        batch3: list[str] = []
        for i in range(per_period):
            global_idx = p * per_period + i
            app_id = f"FAULT-P{p}-T{i:03d}"
            orig_ts = period_start + 3600 + int(i * (6 * DAY_SECONDS) / max(1, per_period - 1))
            industry = INDUSTRIES[(p + i) % len(INDUSTRIES)]
            unit = UNITS[global_idx % len(UNITS)]
            fx = DEFAULT_FX_TO_CNY_YUAN[unit]
            raw_logit = round(rng.gauss(-2.9 + 0.12 * p, 0.8), 6)
            rev_cny = max(200_000.0, rng.gauss(5_000_000.0, 1_500_000.0))
            debt_cny = rev_cny * rng.uniform(0.05, 0.5)
            prop = max(0.1, min(0.95, 0.72 - 0.12 * max(0.0, raw_logit + 2.5) + rng.gauss(0, 0.03)))
            is_target = i < 5
            if i == 0 or i == 1:
                batch1.append(app_id)
            elif i == 2 or i == 3:
                batch2.append(app_id)
            elif i == 4:
                batch3.append(app_id)

            item: dict[str, Any] = {
                "application_id": app_id,
                "cohort_id": "fault_cohort",
                "industry": industry,
                "origination_ts": orig_ts,
                "fold_id": p,
                "raw_logit": raw_logit,
                "revenue_amount": round(rev_cny / fx, 6),
                "debt_amount": round(debt_cny / fx, 6),
                "currency_unit": unit,
                "financial_state": "OBSERVED",
                "approval_propensity": round(prop, 6),
                "thin_file": global_idx % 4 == 0,
            }
            if is_target:
                # Delayed outcome arrives only via the correction batches.
                item["outcome_ts"] = None
                item["defaulted"] = None
            else:
                labeled = rng.random() < 0.78
                if labeled:
                    true_pd = stable_sigmoid(0.92 * raw_logit - 0.35)
                    item["outcome_ts"] = orig_ts + 2 * DAY_SECONDS
                    item["defaulted"] = bool(rng.random() < true_pd)
                else:
                    item["outcome_ts"] = None
                    item["defaulted"] = None
            workload.append(item)
        meta.append(
            {
                "period_id": f"fold-{p}",
                "fold_id": p,
                "period_start_ts": period_start,
                "cutoff_ts": cutoff_ts,
                "per_period": per_period,
                "batch1_apps": batch1,
                "batch2_apps": batch2,
                "batch3_apps": batch3,
            }
        )
    return workload, meta


def _correction_for(app_id: str, cutoff_ts: int, *, rng: random.Random) -> dict[str, Any]:
    return {
        "application_id": app_id,
        "cohort_id": "fault_cohort",
        # The overdue/write-off event happens strictly before the period cutoff,
        # but the record is delivered after the backtest was sealed.
        "outcome_ts": cutoff_ts - 7200 - rng.randint(0, 3600),
        "defaulted": True,
        "is_writeoff_restatement": True,
        "reason": "fault_replay_chargeoff",
    }


def _independent_period_math(
    workload: list[dict[str, Any]],
    meta: list[dict[str, Any]],
    overlay: dict[str, dict[str, Any]],
) -> dict[str, dict[str, int]]:
    """Ground-truth per-period labeled/default counts under an overlay."""
    expected: dict[str, dict[str, int]] = {}
    cutoffs = {m["period_id"]: m["cutoff_ts"] for m in meta}
    for item in workload:
        pid = f"fold-{int(item['fold_id'])}"
        cell = expected.setdefault(pid, {"n_labeled": 0, "default_count": 0})
        corr = overlay.get(item["application_id"])
        if corr is not None:
            outcome_ts = int(corr["outcome_ts"])
            defaulted = bool(corr["defaulted"])
        else:
            outcome_ts = item.get("outcome_ts")
            defaulted = item.get("defaulted")
        if outcome_ts is None or defaulted is None:
            continue
        if int(outcome_ts) <= cutoffs[pid]:
            cell["n_labeled"] += 1
            cell["default_count"] += int(defaulted)
    return expected


def _measure_intake_baseline(workload: list[dict[str, Any]], work_dir: Path) -> dict[str, float]:
    profile = _write_small_buffer_profile(work_dir, max(8, len(workload) // (PERIODS * 4)))
    engine = CreditCalibrationEngine(work_dir / "baseline", config_path=profile)
    try:
        tracemalloc.start()
        try:
            started = time.perf_counter()
            result = engine.evaluate_batch("fault_cohort", workload, enforce_watermark=False)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        if result["accepted"] != len(workload):
            raise RuntimeError(
                f"baseline intake accepted {result['accepted']}/{len(workload)}"
            )
        return {"elapsed_ms": round(elapsed_ms, 3), "peak_memory_bytes": int(peak_bytes)}
    finally:
        engine.close()


def _measure_replay_baseline(workload: list[dict[str, Any]], work_dir: Path) -> dict[str, float]:
    profile = _write_small_buffer_profile(work_dir, 4096)
    engine = CreditCalibrationEngine(work_dir / "replay_budget", config_path=profile)
    try:
        tracemalloc.start()
        try:
            started = time.perf_counter()
            report = engine.run_credit_replay("fault_cohort", workload)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        if not report["basis_consistent"]:
            raise RuntimeError("budget replay reported inconsistent basis")
        return {
            "elapsed_ms": round(elapsed_ms, 3),
            "peak_memory_bytes": int(peak_bytes),
            "periods": len(report["periods"]),
        }
    finally:
        engine.close()


def run_fault_replay(
    items: int = 240,
    *,
    seed: int = 20261208,
    data_dir: str | Path | None = None,
    concurrency_workers: int = 3,
    budget_multiplier: float = BUDGET_MULTIPLIER,
) -> dict[str, Any]:
    """Run the full fault-replay adversarial verification; return a report."""
    if items < 48:
        raise ValueError("items must be >= 48 for the fault replay scenario")
    checks: list[dict[str, Any]] = []

    def check(name: str, ok: bool, detail: Any = None) -> bool:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        return bool(ok)

    own_tmp = data_dir is None
    work_dir = Path(data_dir) if data_dir is not None else Path(tempfile.mkdtemp(prefix="fault-replay-"))
    work_dir.mkdir(parents=True, exist_ok=True)

    workload, meta = generate_fault_workload(items, seed=seed)
    total_items = len(workload)
    cutoff_by_period = {m["period_id"]: int(m["cutoff_ts"]) for m in meta}
    cutoff_by_app = {
        app: cutoff_by_period[m["period_id"]]
        for m in meta
        for app in (*m["batch1_apps"], *m["batch2_apps"], *m["batch3_apps"])
    }
    buffer_size = max(8, (items // PERIODS) // 4)
    profile_path = _write_small_buffer_profile(work_dir, buffer_size)

    engine = CreditCalibrationEngine(work_dir / "scenario", config_path=profile_path)
    concurrency_evidence: dict[str, Any] = {}
    budget: dict[str, Any] = {}
    try:
        cohort = "fault_cohort"
        intake = engine.evaluate_batch(cohort, workload, enforce_watermark=False)
        check(
            "intake_all_accepted",
            intake["accepted"] == total_items,
            {"accepted": intake["accepted"], "total": total_items, "rejected": intake["rejected"]},
        )

        intake_labeled = sum(1 for a in workload if a.get("defaulted") is not None)
        intake_defaults = sum(1 for a in workload if bool(a.get("defaulted")))

        # ------------------------------------------------------------ sealing
        seal_snapshots: dict[str, dict[str, Any]] = {}
        for m in meta:
            sealed = engine.seal_replay_period(
                cohort, m["period_id"], m["cutoff_ts"], applications=workload
            )
            seal_snapshots[m["period_id"]] = sealed["frozen_metrics"]
            check(
                f"seal_{m['period_id']}_frozen",
                sealed["sealed"] is True and sealed["seal_generation"] == 0,
                {
                    "cutoff_ts": sealed["cutoff_ts"],
                    "n_labeled": sealed["frozen_metrics"]["n_labeled"],
                    "observed_default_rate": sealed["frozen_metrics"]["observed_default_rate"],
                },
            )

        # Independent pre-correction math must match the frozen backtests.
        pre_overlay: dict[str, dict[str, Any]] = {}
        pre_expected = _independent_period_math(workload, meta, pre_overlay)
        for pid, expected in pre_expected.items():
            frozen = seal_snapshots[pid]
            check(
                f"sealed_{pid}_matches_independent_intake_math",
                frozen["n_labeled"] == expected["n_labeled"]
                and frozen["default_count"] == expected["default_count"],
                {"frozen": frozen["n_labeled"], "expected": expected},
            )

        # ----------------------------- batch 1: OOO, interrupted then retried
        batch1_apps = [app for m in meta for app in m["batch1_apps"]]
        shuffle_rng = random.Random(seed + 101)
        batch1_items = [
            _correction_for(app, cutoff_by_app[app], rng=shuffle_rng)
            for app in batch1_apps
        ]
        shuffle_rng.shuffle(batch1_items)  # out-of-order supplementary delivery

        interrupted = False
        interrupt_detail: dict[str, Any] = {}
        try:
            engine.apply_correction_batch(
                batch1_items, cohort_id=cohort, batch_id="fault-batch-wo-1", interrupt_after=3
            )
        except BatchInterruptedError as exc:
            interrupted = True
            interrupt_detail = {"applied": exc.applied, "total": exc.total}
        check("batch1_interruption_observed", interrupted and interrupt_detail.get("applied") == 3, interrupt_detail)

        resume = engine.apply_correction_batch(
            batch1_items, cohort_id=cohort, batch_id="fault-batch-wo-1"
        )
        check(
            "batch1_resume_completes",
            resume["status"] == "APPLIED" and resume["resumed"] is True and resume["applied_count"] == len(batch1_items),
            {k: resume[k] for k in ("status", "resumed", "applied_count", "routed_to_sealed_periods")},
        )
        retry = engine.apply_correction_batch(
            batch1_items, cohort_id=cohort, batch_id="fault-batch-wo-1"
        )
        check(
            "batch1_retry_idempotent_once",
            retry["idempotent_replay"] is True and retry["applied_count"] == 0,
            {"idempotent_replay": retry["idempotent_replay"], "applied_count": retry["applied_count"]},
        )

        board_view = engine.correction_calibration_snapshot()["cohorts"][cohort]
        expected_labeled_after_b1 = intake_labeled + len(batch1_items)
        expected_defaults_after_b1 = intake_defaults + len(batch1_items)
        check(
            "batch1_effects_exactly_once_on_cohort_rate",
            board_view["labeled_count"] == expected_labeled_after_b1
            and board_view["default_count"] == expected_defaults_after_b1,
            {"board": board_view, "expected_labeled": expected_labeled_after_b1,
             "expected_defaults": expected_defaults_after_b1},
        )
        debiaser_report = engine.debiaser.portfolio_report()
        check(
            "batch1_reflected_in_live_industry_calibration",
            debiaser_report.total_labeled == expected_labeled_after_b1,
            {"debiaser_labeled": debiaser_report.total_labeled, "expected": expected_labeled_after_b1},
        )

        # Eviction proof: all batch-1 target applications left the bounded
        # collector buffer, yet corrections were still durable and applied.
        evicted = [
            app for app in batch1_apps if engine.collector.get_record(app) is None
        ]
        check(
            "corrections_resolve_apps_evicted_from_buffer",
            len(evicted) == len(batch1_apps),
            {"targets": len(batch1_apps), "evicted": len(evicted), "buffer_size": buffer_size},
        )
        check(
            "batch1_routed_to_sealed_periods",
            resume["routed_to_sealed_periods"] == len(batch1_apps),
            {"routed": resume["routed_to_sealed_periods"]},
        )

        # ----------------- sealed backtests survive the late corrections
        sealed_after = {row["period_id"]: row for row in engine.sealed_periods(cohort)}
        seals_unchanged = all(
            sealed_after[pid]["metrics"] == snap for pid, snap in seal_snapshots.items()
        )
        check("sealed_backtests_not_rewritten_by_late_corrections", seals_unchanged,
              {"periods": list(seal_snapshots)})

        seal_basis_report = engine.run_credit_replay(
            cohort, workload, basis_generation=0, run_id="verify-seal-basis"
        )
        seal_repro_ok = True
        seal_repro_detail: list[dict[str, Any]] = []
        for period in seal_basis_report["periods"]:
            frozen = seal_snapshots[period["period_id"]]
            # Reported metrics are published rounded to 8 decimals; compare at
            # that precision so deterministic reproduction is checked exactly
            # where consumers can observe it.
            diffs = {
                "n_labeled": abs(period["n_labeled"] - frozen["n_labeled"]),
                "default_count": abs(period["default_count"] - frozen["default_count"]),
                "brier": abs(period["brier_score"] - round(float(frozen["brier_score"]), 8)),
                "ece": abs(period["ece"] - round(float(frozen["ece"]), 8)),
                "mean_pd": abs(period["mean_predicted_pd"] - round(float(frozen["mean_predicted_pd"]), 8)),
            }
            ok = all(v < 1e-12 for v in diffs.values())
            seal_repro_ok = seal_repro_ok and ok
            seal_repro_detail.append({"period": period["period_id"], "diffs": diffs})
        check("seal_basis_replay_reproduces_frozen_calibration", seal_repro_ok, seal_repro_detail)

        current_after_b1 = engine.run_credit_replay(cohort, workload, run_id="verify-current-b1")
        blocked_ok = all(
            p["blocked_late_corrections"] >= 1 and p["frozen_unchanged"] is True
            for p in current_after_b1["periods"]
        )
        check("replay_reports_blocked_late_corrections_per_sealed_period", blocked_ok,
              [{"period": p["period_id"], "blocked": p["blocked_late_corrections"],
                "current_defaults": p["default_count"], "frozen_defaults": p["frozen_metrics"]["default_count"]}
               for p in current_after_b1["periods"]])

        # ----------------------------- concurrency arbitration race (batch 2)
        entered = threading.Event()
        release = threading.Event()

        def _block_on_first_period(_period: Any) -> None:
            entered.set()
            release.wait(timeout=10)

        race_box: dict[str, Any] = {}

        def _pinned_race() -> None:
            try:
                race_box["report"] = engine.run_credit_replay(
                    cohort, workload, on_period=_block_on_first_period, run_id="race-pinned-basis"
                )
            except Exception as exc:  # pragma: no cover - diagnostic path
                race_box["error"] = repr(exc)

        race_thread = threading.Thread(target=_pinned_race, name="replay-pinned-race", daemon=True)
        race_thread.start()
        if not entered.wait(timeout=10):
            check("concurrent_pinned_replay_reached_in_flight", False, "hook never fired")
        else:
            check("concurrent_pinned_replay_reached_in_flight", True)

        batch2_apps = [app for m in meta for app in m["batch2_apps"]]
        batch2_items = [
            _correction_for(app, cutoff_by_app[app], rng=shuffle_rng)
            for app in batch2_apps
        ]
        shuffle_rng.shuffle(batch2_items)
        batch2_res = engine.apply_correction_batch(
            batch2_items, cohort_id=cohort, batch_id="fault-batch-wo-2"
        )
        release.set()
        race_thread.join(timeout=15)
        pinned = race_box.get("report")
        concurrency_evidence["pinned_race"] = {
            "thread_alive": race_thread.is_alive(),
            "error": race_box.get("error"),
            "basis_generation": None if pinned is None else pinned["basis_generation"],
            "delivery": None if pinned is None else pinned["delivery_status"],
            "arbitration": None if pinned is None else pinned["arbitration"],
            "all_periods_same_basis": (
                None
                if pinned is None
                else all(p["basis_generation"] == pinned["basis_generation"] for p in pinned["periods"])
            ),
        }
        check(
            "pinned_inflight_replay_delivered_on_consistent_old_basis",
            pinned is not None
            and not race_thread.is_alive()
            and pinned["basis_generation"] == 8
            and pinned["delivery_status"] == "DELIVERED_BASIS_PINNED"
            and pinned["basis_consistent"] is True
            and all(p["basis_generation"] == 8 for p in pinned["periods"]),
            concurrency_evidence["pinned_race"],
        )
        check(
            "pinned_race_basis_excludes_batch2_labels",
            pinned is not None
            and sum(p["default_count"] for p in pinned["periods"])
            == intake_defaults + len(batch1_items),
            {"pinned_defaults": None if pinned is None else sum(p["default_count"] for p in pinned["periods"]),
             "expected": intake_defaults + len(batch1_items)},
        )

        # Strict delivery policy: a stale in-flight result is withdrawn.
        entered2 = threading.Event()
        release2 = threading.Event()

        def _block2(_period: Any) -> None:
            entered2.set()
            release2.wait(timeout=10)

        strict_box: dict[str, Any] = {}

        def _strict_race() -> None:
            try:
                strict_box["report"] = engine.run_credit_replay(
                    cohort, workload, on_period=_block2, run_id="race-strict-withdraw",
                    withdraw_on_basis_advanced=True,
                )
            except Exception as exc:  # pragma: no cover
                strict_box["error"] = repr(exc)

        strict_thread = threading.Thread(target=_strict_race, name="replay-strict-race", daemon=True)
        strict_thread.start()
        entered2.wait(timeout=10)

        batch3_apps = [app for m in meta for app in m["batch3_apps"]]
        batch3_items = [
            _correction_for(app, cutoff_by_app[app], rng=shuffle_rng)
            for app in batch3_apps
        ]
        engine.apply_correction_batch(
            batch3_items, cohort_id=cohort, batch_id="fault-batch-wo-3"
        )
        release2.set()
        strict_thread.join(timeout=15)
        strict = strict_box.get("report")
        concurrency_evidence["strict_withdraw"] = {
            "error": strict_box.get("error"),
            "delivery": None if strict is None else strict["delivery_status"],
            "arbitration": None if strict is None else strict["arbitration"],
        }
        check(
            "strict_policy_withdraws_superseded_inflight_result",
            strict is not None
            and strict["delivery_status"] == "WITHDRAWN"
            and strict["arbitration"]["deliverable"] is False,
            concurrency_evidence["strict_withdraw"],
        )
        fresh = engine.run_credit_replay(cohort, workload, run_id="post-concurrency-fresh")
        check(
            "fresh_replay_after_corrections_delivered_current",
            fresh["delivery_status"] == "DELIVERED"
            and fresh["basis_generation"] == 20
            and fresh["basis_consistent"],
            {"delivery": fresh["delivery_status"], "generation": fresh["basis_generation"]},
        )

        # ----------------- OOO reconciliation against independent math
        overlay: dict[str, dict[str, Any]] = {}
        for batch_items in (batch1_items, batch2_items, batch3_items):
            for item in batch_items:
                overlay[item["application_id"]] = item
        expected_periods = _independent_period_math(workload, meta, overlay)
        recon_ok = True
        recon_detail = []
        for period in fresh["periods"]:
            exp = expected_periods[period["period_id"]]
            expected_rate = exp["default_count"] / exp["n_labeled"] if exp["n_labeled"] else 0.0
            ok = (
                period["n_labeled"] == exp["n_labeled"]
                and period["default_count"] == exp["default_count"]
                and abs(period["observed_default_rate"] - round(expected_rate, 8)) < 1e-12
            )
            recon_ok = recon_ok and ok
            recon_detail.append(
                {"period": period["period_id"],
                 "replay": [period["n_labeled"], period["default_count"]],
                 "expected": [exp["n_labeled"], exp["default_count"]]}
            )
        check("out_of_order_supplements_reconcile_per_period", recon_ok, recon_detail)

        expected_cohort_labeled = sum(c["n_labeled"] for c in expected_periods.values())
        expected_cohort_defaults = sum(c["default_count"] for c in expected_periods.values())
        live_rate = engine.current_cohort_default_rate(cohort)
        expected_rate = expected_cohort_defaults / expected_cohort_labeled
        check(
            "current_cohort_default_rate_reflects_all_corrections",
            live_rate is not None and abs(live_rate - expected_rate) < 1e-9,
            {"live_rate": live_rate, "expected_rate": expected_rate,
             "labeled": expected_cohort_labeled, "defaults": expected_cohort_defaults},
        )
        # Every industry with corrections must expose a revised calibration view.
        industry_views = engine.correction_calibration_snapshot()["industries"]
        corrected_industries = {
            next(a["industry"] for a in workload if a["application_id"] == app)
            for app in overlay
        }
        check(
            "current_industry_calibration_reflects_corrections",
            all(ind in industry_views and industry_views[ind]["labeled_count"] > 0
                for ind in corrected_industries),
            {"corrected_industries": sorted(corrected_industries),
             "board_industries": sorted(industry_views)},
        )

        # ----------------- concurrent replay pool + correction revision
        pool_boxes: list[dict[str, Any]] = []
        pool_lock = threading.Lock()

        def _pool_worker(worker_id: int) -> None:
            try:
                rep = engine.run_credit_replay(
                    cohort, workload, run_id=f"pool-replay-{worker_id}"
                )
                with pool_lock:
                    pool_boxes.append({"ok": True, "report": rep})
            except Exception as exc:  # pragma: no cover
                with pool_lock:
                    pool_boxes.append({"ok": False, "error": repr(exc)})

        threads = [
            threading.Thread(target=_pool_worker, args=(wid,), daemon=True)
            for wid in range(max(1, concurrency_workers))
        ]
        for t in threads:
            t.start()
        # A final same-value revision lands while the pool replays are in flight.
        revision_item = dict(batch1_items[0])
        revision_batch = engine.apply_correction_batch(
            [revision_item], cohort_id=cohort, batch_id="fault-batch-wo-revision"
        )
        for t in threads:
            t.join(timeout=20)
        pool_reports = [b["report"] for b in pool_boxes if b.get("ok")]
        pool_consistent = (
            len(pool_reports) == concurrency_workers
            and all(r["basis_consistent"] for r in pool_reports)
            and all(
                all(p["basis_generation"] == r["basis_generation"] for p in r["periods"])
                for r in pool_reports
            )
            and all(r["delivery_status"] in {"DELIVERED", "DELIVERED_BASIS_PINNED"} for r in pool_reports)
        )
        verdict_dist: dict[str, int] = {}
        for r in pool_reports:
            verdict_dist[r["delivery_status"]] = verdict_dist.get(r["delivery_status"], 0) + 1
        concurrency_evidence["pool"] = {
            "workers": concurrency_workers,
            "completed": len(pool_reports),
            "errors": [b.get("error") for b in pool_boxes if not b.get("ok")],
            "verdict_distribution": verdict_dist,
            "all_bases_consistent": pool_consistent,
            "revision_generation": revision_batch["correction_generation"],
        }
        check("concurrent_replay_pool_all_results_basis_consistent", pool_consistent,
              concurrency_evidence["pool"])

        # ----------------- persistence / restart exactly-once
        final_unique_corrections = (
            len(batch1_apps) + len(batch2_apps) + len(batch3_apps)
        )
        expected_final_labeled = intake_labeled + final_unique_corrections
        expected_final_defaults = intake_defaults + final_unique_corrections
        engine.close()
        engine = None  # type: ignore[assignment]
        restart_engine = CreditCalibrationEngine(work_dir / "scenario", config_path=profile_path)
        try:
            restart_retry = restart_engine.apply_correction_batch(
                batch1_items, cohort_id=cohort, batch_id="fault-batch-wo-1"
            )
            restart_view = restart_engine.correction_calibration_snapshot()["cohorts"][cohort]
            check(
                "restart_then_retry_batch_still_once",
                restart_retry["idempotent_replay"] is True
                and restart_view["labeled_count"] == expected_final_labeled
                and restart_view["default_count"] == expected_final_defaults,
                {"retry": restart_retry["idempotent_replay"], "board": restart_view,
                 "expected_labeled": expected_final_labeled,
                 "expected_defaults": expected_final_defaults},
            )
        finally:
            restart_engine.close()

        # ----------------- performance budget vs original intake baseline
        budget["baseline_intake"] = _measure_intake_baseline(workload, work_dir)
        budget["replay"] = _measure_replay_baseline(workload, work_dir)
        elapsed_ratio = budget["replay"]["elapsed_ms"] / max(budget["baseline_intake"]["elapsed_ms"], 1e-9)
        memory_ratio = budget["replay"]["peak_memory_bytes"] / max(budget["baseline_intake"]["peak_memory_bytes"], 1)
        budget["elapsed_ratio"] = round(elapsed_ratio, 4)
        budget["memory_ratio"] = round(memory_ratio, 4)
        budget["multiplier_limit"] = budget_multiplier
        budget["within_budget"] = (
            elapsed_ratio <= budget_multiplier and memory_ratio <= budget_multiplier
        )
        check(
            "replay_time_and_memory_within_2x_intake_baseline",
            budget["within_budget"],
            budget,
        )
    finally:
        if engine is not None:
            engine.close()
        if own_tmp:
            # Keep the temp directory? Remove to stay tidy; reports carry all data.
            import shutil

            shutil.rmtree(work_dir, ignore_errors=True)

    passed = all(c["ok"] for c in checks)
    budget = budget if budget else {}
    return {
        "command": "fault-replay",
        "passed": passed,
        "items": total_items,
        "seed": seed,
        "periods": PERIODS,
        "checks": checks,
        "check_count": len(checks),
        "failed_checks": [c["name"] for c in checks if not c["ok"]],
        "concurrency_arbitration": concurrency_evidence,
        "budget": budget,
        # Flat convenience fields for lightweight graders/consumers.
        "baseline_elapsed_ms": budget.get("baseline_intake", {}).get("elapsed_ms"),
        "replay_elapsed_ms": budget.get("replay", {}).get("elapsed_ms"),
        "baseline_peak_memory_bytes": budget.get("baseline_intake", {}).get("peak_memory_bytes"),
        "replay_peak_memory_bytes": budget.get("replay", {}).get("peak_memory_bytes"),
        "elapsed_ratio": budget.get("elapsed_ratio"),
        "memory_ratio": budget.get("memory_ratio"),
        "within_budget": budget.get("within_budget", False),
        "budget_multiplier_limit": budget.get("multiplier_limit", budget_multiplier),
        "summary": {
            "sealed_periods": PERIODS,
            "correction_batches": 4,
            "correction_events": 21,
            "out_of_order": True,
            "interrupt_retry_tested": True,
            "idempotent_retry_tested": True,
        },
    }
