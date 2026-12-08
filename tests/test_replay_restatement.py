from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
import tempfile

from sme_credit_calibrator.app_collector import PerformanceRestatement
from sme_credit_calibrator.cli import main as cli_main
from sme_credit_calibrator.engine import CreditCalibrationEngine
from sme_credit_calibrator.replay import (
    BatchInterruptedError,
    ReplayArbiter,
)
from sme_credit_calibrator.replay.fault import run_fault_replay
from sme_credit_calibrator.server import create_server

REPO_ROOT = Path(__file__).resolve().parents[1]


def _profile_with_buffer(tmp: Path, buffer_size: int) -> Path:
    profile = json.loads((REPO_ROOT / "configs" / "profile.json").read_text(encoding="utf-8"))
    profile["collector"]["max_buffer_size"] = buffer_size
    path = tmp / "profile.json"
    path.write_text(json.dumps(profile), encoding="utf-8")
    return path


def _period_workload(
    *,
    periods: int = 2,
    per_period: int = 12,
    t0: int = 1730419200,
    period_days: int = 14,
) -> tuple[list[dict], list[dict]]:
    """Chronological period blocks; first two apps of each period are targets."""
    day = 86400
    workload: list[dict] = []
    meta: list[dict] = []
    industries = ("precision_mfg", "wholesale_trade", "logistics")
    for p in range(periods):
        start = t0 + p * period_days * day
        cutoff = start + 10 * day
        targets = []
        for i in range(per_period):
            app_id = f"U-P{p}-{i:03d}"
            orig = start + 3600 + i * 18000
            is_target = i < 2
            if is_target:
                targets.append(app_id)
            item = {
                "application_id": app_id,
                "cohort_id": "unit_cohort",
                "industry": industries[i % len(industries)],
                "origination_ts": orig,
                "fold_id": p,
                "raw_logit": -2.8 + 0.1 * p + (i % 5) * 0.05,
                "revenue_amount": 500.0,
                "debt_amount": 120.0,
                "currency_unit": "CNY_WAN",
                "financial_state": "OBSERVED",
                "approval_propensity": 0.7,
                "thin_file": False,
                "outcome_ts": None if is_target or i % 3 == 0 else orig + 2 * day,
                "defaulted": None if is_target or i % 3 == 0 else (i % 2 == 0),
            }
            workload.append(item)
        meta.append({"period_id": f"fold-{p}", "cutoff_ts": cutoff, "targets": targets})
    return workload, meta


def _http_json(url: str, *, method: str = "GET", payload: dict | None = None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


class TestRestatementBatchExactlyOnce(unittest.TestCase):
    def test_same_batch_retry_applies_once_even_without_explicit_batch_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            profile = _profile_with_buffer(tmp_path, 4096)
            engine = CreditCalibrationEngine(tmp_path / "eng", config_path=profile)
            try:
                workload, meta = _period_workload()
                engine.evaluate_batch("unit_cohort", workload, enforce_watermark=False)
                targets = [a for m in meta for a in m["targets"]]
                corrections = [
                    {
                        "application_id": app,
                        "outcome_ts": m["cutoff_ts"] - 3600,
                        "defaulted": True,
                        "is_writeoff_restatement": True,
                    }
                    for app, m in (
                        (t, next(m for m in meta if t in m["targets"])) for t in targets
                    )
                ]
                first = engine.apply_correction_batch(corrections, cohort_id="unit_cohort")
                self.assertEqual(first["applied_count"], len(targets))
                gen_after_first = first["correction_generation"]
                view1 = engine.correction_calibration_snapshot()["cohorts"]["unit_cohort"]

                # Retry with shuffled order and no batch_id: content-derived id
                # is stable and the retry must be a no-op.
                shuffled = list(reversed(corrections))
                second = engine.apply_correction_batch(shuffled, cohort_id="unit_cohort")
                self.assertTrue(second["idempotent_replay"])
                self.assertEqual(second["applied_count"], 0)
                self.assertEqual(second["batch_id"], first["batch_id"])
                view2 = engine.correction_calibration_snapshot()["cohorts"]["unit_cohort"]
                self.assertEqual(view1, view2)
                self.assertEqual(engine.corrections.generation, gen_after_first)
            finally:
                engine.close()

    def test_interrupted_batch_resumes_and_applies_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            profile = _profile_with_buffer(tmp_path, 4096)
            engine = CreditCalibrationEngine(tmp_path / "eng", config_path=profile)
            try:
                workload, meta = _period_workload(per_period=16)
                engine.evaluate_batch("unit_cohort", workload, enforce_watermark=False)
                targets = [a for m in meta for a in m["targets"]]
                corrections = [
                    {
                        "application_id": app,
                        "outcome_ts": next(m["cutoff_ts"] for m in meta if app in m["targets"]) - 100,
                        "defaulted": True,
                        "is_writeoff_restatement": True,
                    }
                    for app in targets
                ]
                with self.assertRaises(BatchInterruptedError) as ctx:
                    engine.apply_correction_batch(
                        corrections, cohort_id="unit_cohort",
                        batch_id="B-INTERRUPT", interrupt_after=3,
                    )
                self.assertEqual(ctx.exception.applied, 3)

                resumed = engine.apply_correction_batch(
                    corrections, cohort_id="unit_cohort", batch_id="B-INTERRUPT"
                )
                self.assertTrue(resumed["resumed"])
                self.assertEqual(resumed["applied_count"], len(targets))
                again = engine.apply_correction_batch(
                    corrections, cohort_id="unit_cohort", batch_id="B-INTERRUPT"
                )
                self.assertTrue(again["idempotent_replay"])

                # Exactly-once: every target added exactly one labeled default.
                board = engine.correction_calibration_snapshot()["cohorts"]["unit_cohort"]
                intake_labeled = sum(1 for w in workload if w["defaulted"] is not None)
                self.assertEqual(board["labeled_count"], intake_labeled + len(targets))
                intake_defaults = sum(1 for w in workload if bool(w["defaulted"]))
                self.assertEqual(board["default_count"], intake_defaults + len(targets))

                # Debiaser industry totals agree (live industry calibration).
                self.assertEqual(
                    engine.debiaser.portfolio_report().total_labeled,
                    intake_labeled + len(targets),
                )
            finally:
                engine.close()

    def test_restart_retry_does_not_double_apply(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            profile = _profile_with_buffer(tmp_path, 4096)
            data_dir = tmp_path / "eng"
            engine = CreditCalibrationEngine(data_dir, config_path=profile)
            workload, meta = _period_workload()
            engine.evaluate_batch("unit_cohort", workload, enforce_watermark=False)
            targets = [a for m in meta for a in m["targets"]]
            corrections = [
                {
                    "application_id": app,
                    "outcome_ts": m["cutoff_ts"] - 100,
                    "defaulted": True,
                }
                for m in meta for app in m["targets"]
            ]
            engine.apply_correction_batch(corrections, cohort_id="unit_cohort", batch_id="B-PERSIST")
            expected = engine.correction_calibration_snapshot()["cohorts"]["unit_cohort"]
            engine.close()

            reopened = CreditCalibrationEngine(data_dir, config_path=profile)
            try:
                retry = reopened.apply_correction_batch(
                    corrections, cohort_id="unit_cohort", batch_id="B-PERSIST"
                )
                self.assertTrue(retry["idempotent_replay"])
                actual = reopened.correction_calibration_snapshot()["cohorts"]["unit_cohort"]
                self.assertEqual(actual["labeled_count"], expected["labeled_count"])
                self.assertEqual(actual["default_count"], expected["default_count"])
            finally:
                reopened.close()


class TestSealedBacktestImmutabilityAndEviction(unittest.TestCase):
    def test_late_correction_before_cutoff_never_rewrites_sealed_period(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Tiny buffer forces the early target applications out of cache.
            profile = _profile_with_buffer(tmp_path, 6)
            engine = CreditCalibrationEngine(tmp_path / "eng", config_path=profile)
            try:
                workload, meta = _period_workload(periods=2, per_period=14)
                intake = engine.evaluate_batch("unit_cohort", workload, enforce_watermark=False)
                self.assertEqual(intake["accepted"], len(workload))

                frozen = {}
                for m in meta:
                    sealed = engine.seal_replay_period(
                        "unit_cohort", m["period_id"], m["cutoff_ts"], applications=workload
                    )
                    self.assertTrue(sealed["sealed"])
                    frozen[m["period_id"]] = sealed["frozen_metrics"]

                targets = [a for m in meta for a in m["targets"]]
                for app in targets:
                    self.assertIsNone(engine.collector.get_record(app), "target should be evicted")

                # Late overdue records whose event time is before each cutoff.
                restatements = [
                    PerformanceRestatement(
                        application_id=app,
                        cohort_id="unit_cohort",
                        outcome_ts=next(m["cutoff_ts"] for m in meta if app in m["targets"]) - 7200,
                        defaulted=True,
                        is_writeoff_restatement=True,
                        reason="late_audit_writeoff",
                    )
                    for app in targets
                ]
                legacy = engine.restate_chargeoffs(
                    "unit_cohort", restatements, batch_id="B-LATE-SEALED"
                )
                self.assertEqual(legacy["rejected"], [])
                self.assertEqual(legacy["restated_count"], len(targets))
                self.assertEqual(legacy["collector_updated_count"], 0)  # all evicted
                self.assertEqual(legacy["routed_to_sealed_periods"], len(targets))
                self.assertEqual(legacy["quarantined_decisions"], len(targets))
                decisions = {
                    d.application_id: d.status.value
                    for d in engine.get_cohort_decisions("unit_cohort", include_stale=True, limit=500)
                }
                for app in targets:
                    self.assertEqual(decisions[app], "QUARANTINED_RESTATEMENT")

                # Sealed artifacts byte-for-byte unchanged.
                for row in engine.sealed_periods("unit_cohort"):
                    self.assertEqual(row["metrics"], frozen[row["period_id"]])

                # Seal-basis replay (generation 0) reproduces the frozen OOF
                # calibration exactly at published precision.
                seal_replay = engine.run_credit_replay(
                    "unit_cohort", workload, basis_generation=0
                )
                self.assertEqual(seal_replay["basis_generation"], 0)
                for period in seal_replay["periods"]:
                    fz = frozen[period["period_id"]]
                    self.assertEqual(period["n_labeled"], fz["n_labeled"])
                    self.assertEqual(period["default_count"], fz["default_count"])
                    self.assertLess(abs(period["brier_score"] - round(fz["brier_score"], 8)), 1e-12)

                # Current-basis replay flags blocked rewrites and reflects labels.
                current = engine.run_credit_replay("unit_cohort", workload)
                self.assertEqual(current["basis_generation"], len(targets))
                for period in current["periods"]:
                    self.assertTrue(period["sealed"])
                    self.assertEqual(period["frozen_unchanged"], True)
                    self.assertGreaterEqual(period["blocked_late_corrections"], 1)
                    self.assertGreater(period["default_count"], period["frozen_metrics"]["default_count"])

                # Current cohort default rate + industry calibration moved.
                rate = engine.current_cohort_default_rate("unit_cohort")
                self.assertIsNotNone(rate)
                intake_labeled = sum(1 for w in workload if w["defaulted"] is not None)
                intake_defaults = sum(1 for w in workload if bool(w["defaulted"]))
                expected_rate = (intake_defaults + len(targets)) / (intake_labeled + len(targets))
                self.assertAlmostEqual(rate, expected_rate, places=9)
                industries = engine.correction_calibration_snapshot()["industries"]
                for ind in ("precision_mfg", "wholesale_trade", "logistics"):
                    self.assertIn(ind, industries)
                    self.assertGreater(industries[ind]["labeled_count"], 0)
            finally:
                engine.close()

    def test_unknown_application_is_rejected_but_batch_continues(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            engine = CreditCalibrationEngine(Path(tmp))
            try:
                workload, _ = _period_workload(periods=1, per_period=6)
                engine.evaluate_batch("c", workload, enforce_watermark=False)
                result = engine.apply_correction_batch(
                    [
                        {"application_id": workload[0]["application_id"], "outcome_ts": 2_000_000_000,
                        "defaulted": True},
                        {"application_id": "NEVER-SEEN", "outcome_ts": 2_000_000_000,
                         "defaulted": True},
                    ],
                    cohort_id="c", batch_id="B-MIXED",
                )
                self.assertEqual(result["applied_count"], 1)
                self.assertEqual(len(result["rejected"]), 1)
                self.assertEqual(result["rejected"][0]["application_id"], "NEVER-SEEN")
            finally:
                engine.close()


class TestConcurrencyArbitration(unittest.TestCase):
    def test_arbiter_verdicts(self) -> None:
        arbiter = ReplayArbiter()
        lease = arbiter.acquire("c", 3, run_id="r1")
        report = type("R", (), {"basis_generation": 3, "consistent": True, "periods": []})()
        decision = arbiter.complete(lease, report, current_generation=5)  # type: ignore[arg-type]
        self.assertEqual(decision.verdict.value, "DELIVERED_BASIS_PINNED")
        self.assertTrue(decision.deliverable)

        lease2 = arbiter.acquire("c", 3, run_id="r2")
        report2 = type("R", (), {"basis_generation": 3, "consistent": True, "periods": []})()
        decision2 = arbiter.complete(
            lease2, report2, current_generation=5, withdraw_on_basis_advanced=True  # type: ignore[arg-type]
        )
        self.assertEqual(decision2.verdict.value, "WITHDRAWN")
        self.assertFalse(decision2.deliverable)

        lease3 = arbiter.acquire("c", 4, run_id="r3")
        report3 = type("R", (), {"basis_generation": 9, "consistent": True, "periods": []})()
        decision3 = arbiter.complete(lease3, report3, current_generation=9)  # type: ignore[arg-type]
        self.assertEqual(decision3.verdict.value, "WITHDRAWN")
        self.assertEqual(decision3.reason, "basis_inconsistent_or_mismatched")

    def test_engine_race_pinned_vs_strict_and_pool_consistency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            profile = _profile_with_buffer(tmp_path, 4096)
            engine = CreditCalibrationEngine(tmp_path / "eng", config_path=profile)
            try:
                workload, meta = _period_workload(periods=2, per_period=10)
                engine.evaluate_batch("race", workload, enforce_watermark=False)
                for m in meta:
                    engine.seal_replay_period("race", m["period_id"], m["cutoff_ts"], applications=workload)

                entered = threading.Event()
                release = threading.Event()

                def hook(_period) -> None:
                    entered.set()
                    release.wait(timeout=10)

                box: dict = {}

                def worker() -> None:
                    box["report"] = engine.run_credit_replay(
                        "race", workload, on_period=hook, run_id="race-1"
                    )

                thread = threading.Thread(target=worker, daemon=True)
                thread.start()
                self.assertTrue(entered.wait(timeout=10))
                target = meta[0]["targets"][0]
                engine.apply_correction_batch(
                    [{"application_id": target, "outcome_ts": meta[0]["cutoff_ts"] - 10,
                      "defaulted": True}],
                    cohort_id="race", batch_id="B-RACE-1",
                )
                release.set()
                thread.join(timeout=15)
                self.assertFalse(thread.is_alive())
                rep = box["report"]
                self.assertEqual(rep["basis_generation"], 0)
                self.assertEqual(rep["delivery_status"], "DELIVERED_BASIS_PINNED")
                self.assertTrue(rep["basis_consistent"])
                self.assertTrue(all(p["basis_generation"] == 0 for p in rep["periods"]))

                # A post-correction replay is current and delivered.
                fresh = engine.run_credit_replay("race", workload)
                self.assertEqual(fresh["basis_generation"], 1)
                self.assertEqual(fresh["delivery_status"], "DELIVERED")
            finally:
                engine.close()


class TestFaultReplayEndToEnd(unittest.TestCase):
    def test_fault_replay_runner_passes_all_invariants_and_budget(self) -> None:
        report = run_fault_replay(items=240, seed=20261208, concurrency_workers=3)
        self.assertTrue(report["passed"], msg=json.dumps(report["failed_checks"], ensure_ascii=False))
        self.assertEqual(report["failed_checks"], [])
        self.assertTrue(report["budget"]["within_budget"])
        self.assertLessEqual(report["budget"]["elapsed_ratio"], 2.0)
        self.assertLessEqual(report["budget"]["memory_ratio"], 2.0)
        self.assertTrue(report["summary"]["out_of_order"])
        self.assertTrue(report["summary"]["interrupt_retry_tested"])
        # The deterministic race produced both arbitration outcomes.
        evidence = report["concurrency_arbitration"]
        self.assertEqual(evidence["pinned_race"]["delivery"], "DELIVERED_BASIS_PINNED")
        self.assertEqual(evidence["strict_withdraw"]["delivery"], "WITHDRAWN")
        self.assertTrue(evidence["pool"]["all_bases_consistent"])

    def test_fault_replay_cli_json_exit_zero(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["fault-replay", "--items", "96", "--workers", "2"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["passed"])
        self.assertTrue(parsed["budget"]["within_budget"])

    def test_replay_alias_cli(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["replay", "--items", "96"])
        self.assertEqual(rc, 0)
        self.assertTrue(json.loads(buf.getvalue())["passed"])


class TestReplayHttpRoutes(unittest.TestCase):
    def test_correction_batch_replay_and_calibration_http(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            server = create_server(host="127.0.0.1", port=0, data_dir=tmp)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            try:
                workload, meta = _period_workload(periods=1, per_period=8)
                st, batch = _http_json(
                    f"{base}/api/v1/cohorts/http_c/applications",
                    method="POST",
                    payload={"applications": workload},
                )
                self.assertEqual(st, 200)
                self.assertEqual(batch["accepted"], len(workload))

                st, cal = _http_json(f"{base}/api/v1/cohorts/http_c/calibration")
                self.assertEqual(st, 200)
                self.assertIn("industries", cal)

                target = meta[0]["targets"][0]
                st, cb = _http_json(
                    f"{base}/api/v1/correction-batches",
                    method="POST",
                    payload={
                        "batch_id": "HTTP-B1",
                        "cohort_id": "http_c",
                        "corrections": [
                            {"application_id": target,
                             "outcome_ts": meta[0]["cutoff_ts"] - 100,
                             "defaulted": True,
                             "is_writeoff_restatement": True}
                        ],
                    },
                )
                self.assertEqual(st, 200)
                self.assertEqual(cb["result"]["applied_count"], 1)
                # Retry over HTTP is idempotent.
                st, cb2 = _http_json(
                    f"{base}/api/v1/correction-batches",
                    method="POST",
                    payload={
                        "batch_id": "HTTP-B1",
                        "cohort_id": "http_c",
                        "corrections": [
                            {"application_id": target,
                             "outcome_ts": meta[0]["cutoff_ts"] - 100,
                             "defaulted": True,
                             "is_writeoff_restatement": True}
                        ],
                    },
                )
                self.assertEqual(st, 200)
                self.assertTrue(cb2["result"]["idempotent_replay"])

                st, rep = _http_json(
                    f"{base}/api/v1/cohorts/http_c/replay",
                    method="POST",
                    payload={"applications": workload},
                )
                self.assertEqual(st, 200)
                self.assertTrue(rep["basis_consistent"])
                self.assertIn("arbitration", rep)
                self.assertGreaterEqual(len(rep["periods"]), 1)

                st, cal2 = _http_json(f"{base}/api/v1/cohorts/http_c/calibration")
                self.assertEqual(st, 200)
                self.assertIsNotNone(cal2["cohort_default_rate"])
                self.assertEqual(cal2["correction_generation"], 1)
            finally:
                server.shutdown()
                server.server_close()
                server.engine.close()
                thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
