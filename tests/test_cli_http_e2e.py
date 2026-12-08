from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from sme_credit_calibrator.cli import main as cli_main
from sme_credit_calibrator.engine import CreditCalibrationEngine
from sme_credit_calibrator.server import create_server


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, object] | None = None,
) -> tuple[int, dict[str, object]]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestCliHttpE2E(unittest.TestCase):
    def test_cli_demo_emits_valid_json(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["demo"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["journal_mode"], "wal")
        self.assertGreater(parsed["stale_decisions_isolated"], 0)
        self.assertEqual(parsed["active_scorecard"], "sc_2026_q4_v1")

    def test_cli_bench_reports_latency_and_tracemalloc_memory(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["bench", "--items", "200"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["items"], 200)
        self.assertGreater(parsed["throughput_per_sec"], 0.0)
        self.assertGreater(parsed["peak_memory_bytes"], 0)
        self.assertGreaterEqual(parsed["p95_latency_ms"], 0.0)

    def test_cli_fuzz_passes_all_invariants(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["fuzz", "--trials", "25"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["passed"])
        self.assertLess(parsed["max_order_merge_error"], 1e-6)
        self.assertLess(parsed["max_affine_invariance_error"], 1e-7)
        self.assertTrue(parsed["extreme_logit_finite"])
        self.assertTrue(parsed["optimistic_lock_conflict_caught"])

    def test_cross_module_version_propagation_and_restatement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            engine = CreditCalibrationEngine(tmp)
            try:
                active = engine.active_scorecard()
                v2 = engine.publish_scorecard(
                    {"version_id": "sc_v2_prop", "calibration_slope": 0.98},
                    expected_revision=active.revision,
                )
                self.assertEqual(engine.aligner.version_id, v2.version_id)
                self.assertEqual(engine.debiaser.scorecard_version, v2.version_id)
                self.assertEqual(engine.calibrator.params.version_id, v2.version_id)
                self.assertEqual(engine.psi_monitor.scorecard_version, v2.version_id)
                self.assertEqual(engine.gate.policy.version_id, v2.version_id)

                res = engine.evaluate_application(
                    {
                        "application_id": "PROP-1",
                        "cohort_id": "c_prop",
                        "industry": "precision_mfg",
                        "origination_ts": 1730419200,
                        "fold_id": 1,
                        "raw_logit": -3.2,
                        "revenue_amount": 600.0,
                        "debt_amount": 100.0,
                        "currency_unit": "CNY_WAN",
                        "financial_state": "OBSERVED",
                        "approval_propensity": 0.7,
                        "thin_file": False,
                    }
                )
                self.assertTrue(res["accepted"])
                self.assertEqual(res["decision"]["scorecard_version"], "sc_v2_prop")
            finally:
                engine.close()

    def test_http_server_healthz_routes_and_cohort_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            server = create_server(host="127.0.0.1", port=0, data_dir=tmp)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            try:
                st, health = _http_json(f"{base}/healthz")
                self.assertEqual(st, 200)
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["journal_mode"], "wal")

                st_r, routes = _http_json(f"{base}/routes")
                self.assertEqual(st_r, 200)
                self.assertGreaterEqual(len(routes["routes"]), 6)

                fixture_path = Path(__file__).resolve().parents[1] / "fixtures" / "sample_workload.json"
                fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
                st_post, batch_res = _http_json(
                    f"{base}/api/v1/cohorts/mfg_east_2026/applications",
                    method="POST",
                    payload={"applications": fixture["applications"]},
                )
                self.assertEqual(st_post, 200)
                self.assertEqual(batch_res["accepted"], len(fixture["applications"]))

                st_dec, dec_res = _http_json(f"{base}/api/v1/cohorts/mfg_east_2026/decisions")
                self.assertEqual(st_dec, 200)
                self.assertEqual(dec_res["count"], len(fixture["applications"]))

                st_psi, psi_res = _http_json(f"{base}/api/v1/cohorts/mfg_east_2026/psi")
                self.assertEqual(st_psi, 200)
                self.assertEqual(psi_res["cohort_id"], "mfg_east_2026")
            finally:
                server.shutdown()
                server.server_close()
                server.engine.close()
                thread.join(timeout=3)

    def test_http_scorecard_publish_conflict_rollback_and_restatement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            server = create_server(host="127.0.0.1", port=0, data_dir=tmp)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            try:
                st_pub, pub_res = _http_json(
                    f"{base}/api/v1/scorecards",
                    method="POST",
                    payload={
                        "action": "publish",
                        "version_id": "sc_api_v2",
                        "expected_revision": 1,
                        "calibration_slope": 0.96,
                    },
                )
                self.assertEqual(st_pub, 201)
                self.assertEqual(pub_res["scorecard"]["revision"], 2)

                # Optimistic lock conflict on stale revision
                st_conf, conf_res = _http_json(
                    f"{base}/api/v1/scorecards",
                    method="POST",
                    payload={
                        "action": "publish",
                        "version_id": "sc_api_stale",
                        "expected_revision": 1,
                    },
                )
                self.assertEqual(st_conf, 409)
                self.assertEqual(conf_res["error"], "REVISION_CONFLICT")

                # Score one application under sc_api_v2 then roll back
                st_app, _ = _http_json(
                    f"{base}/api/v1/cohorts/c_api/applications",
                    method="POST",
                    payload={
                        "application_id": "API-APP-1",
                        "industry": "logistics",
                        "origination_ts": 1730419200,
                        "fold_id": 1,
                        "raw_logit": -3.1,
                        "revenue_amount": 400.0,
                        "debt_amount": 80.0,
                        "currency_unit": "CNY_WAN",
                        "financial_state": "OBSERVED",
                        "approval_propensity": 0.65,
                        "thin_file": False,
                    },
                )
                self.assertEqual(st_app, 200)

                st_rb, rb_res = _http_json(
                    f"{base}/api/v1/scorecards",
                    method="POST",
                    payload={
                        "action": "rollback",
                        "target_version_id": "sc_2026_q4_v1",
                        "expected_revision": 2,
                        "reason": "test_rollback",
                    },
                )
                self.assertEqual(st_rb, 200)
                self.assertEqual(rb_res["result"]["superseded_count"], 1)

                st_decs, decs = _http_json(f"{base}/api/v1/cohorts/c_api/decisions?include_stale=true")
                self.assertEqual(st_decs, 200)
                self.assertEqual(decs["decisions"][0]["status"], "SUPERSEDED_STALE")
            finally:
                server.shutdown()
                server.server_close()
                server.engine.close()
                thread.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
