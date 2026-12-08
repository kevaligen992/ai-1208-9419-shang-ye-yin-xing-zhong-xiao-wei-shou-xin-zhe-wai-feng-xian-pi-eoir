from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from sme_credit_calibrator.app_collector import PerformanceRestatement
from sme_credit_calibrator.engine import CreditCalibrationEngine
from sme_credit_calibrator.underwrite_db import RevisionConflictError

ROUTE_DIRECTORY = [
    {"method": "GET", "path": "/healthz", "description": "Service health and active scorecard status"},
    {"method": "GET", "path": "/routes", "description": "Available API routes"},
    {
        "method": "POST",
        "path": "/api/v1/cohorts/{cohort_id}/applications",
        "description": "Ingest and score SME loan application(s) for a cohort",
    },
    {
        "method": "GET",
        "path": "/api/v1/cohorts/{cohort_id}/decisions",
        "description": "List underwriting decisions for a cohort",
    },
    {
        "method": "GET",
        "path": "/api/v1/cohorts/{cohort_id}/psi",
        "description": "Retrieve sliding-window PSI drift diagnostics for a cohort",
    },
    {
        "method": "GET",
        "path": "/api/v1/cohorts/{cohort_id}/calibration",
        "description": "Current correction-aware cohort default rate and industry calibration",
    },
    {
        "method": "POST",
        "path": "/api/v1/cohorts/{cohort_id}/replay",
        "description": "Run basis-pinned per-period out-of-fold credit replay with arbitration",
    },
    {
        "method": "POST",
        "path": "/api/v1/correction-batches",
        "description": "Submit an idempotent durable write-off correction batch (retry applies once)",
    },
    {
        "method": "POST",
        "path": "/api/v1/scorecards",
        "description": "Publish a new scorecard version, rollback, or record restatement",
    },
]


class CreditCalibratorHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        engine: CreditCalibrationEngine,
    ) -> None:
        self.engine = engine
        super().__init__(server_address, CreditCalibratorRequestHandler)


class CreditCalibratorRequestHandler(BaseHTTPRequestHandler):
    server: CreditCalibratorHTTPServer

    def log_message(self, format: str, *args: object) -> None:
        return

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length_raw = self.headers.get("Content-Length", "0")
        length = int(length_raw) if length_raw.isdigit() else 0
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)

        if path == "/healthz":
            self._send_json(HTTPStatus.OK, self.server.engine.health_summary())
            return
        if path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": ROUTE_DIRECTORY})
            return

        parts = [unquote(p) for p in path.strip("/").split("/")]
        if len(parts) == 5 and parts[0] == "api" and parts[1] == "v1" and parts[2] == "cohorts":
            cohort_id = parts[3]
            resource = parts[4]
            if resource == "decisions":
                include_stale = query.get("include_stale", ["true"])[0].lower() != "false"
                limit_raw = query.get("limit", ["200"])[0]
                limit = max(1, min(1000, int(limit_raw))) if limit_raw.isdigit() else 200
                decisions = self.server.engine.get_cohort_decisions(
                    cohort_id, include_stale=include_stale, limit=limit
                )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "cohort_id": cohort_id,
                        "count": len(decisions),
                        "decisions": [d.to_dict() for d in decisions],
                    },
                )
                return
            if resource == "psi":
                report = self.server.engine.get_cohort_psi(cohort_id)
                self._send_json(HTTPStatus.OK, report.to_dict())
                return
            if resource == "calibration":
                snapshot = self.server.engine.correction_calibration_snapshot()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "cohort_id": cohort_id,
                        "cohort_view": snapshot["cohorts"].get(cohort_id),
                        "cohort_default_rate": self.server.engine.current_cohort_default_rate(
                            cohort_id
                        ),
                        "industries": snapshot["industries"],
                        "correction_generation": self.server.engine.corrections.generation,
                    },
                )
                return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": path})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "INVALID_JSON", "detail": str(exc)})
            return

        parts = [unquote(p) for p in path.strip("/").split("/")]
        if (
            len(parts) == 5
            and parts[0] == "api"
            and parts[1] == "v1"
            and parts[2] == "cohorts"
            and parts[4] == "applications"
        ):
            cohort_id = parts[3]
            enforce_wm = bool(body.get("enforce_watermark", True))
            if "applications" in body and isinstance(body["applications"], list):
                result = self.server.engine.evaluate_batch(
                    cohort_id, body["applications"], enforce_watermark=enforce_wm
                )
                self._send_json(HTTPStatus.OK, result)
                return
            item = dict(body)
            item.setdefault("cohort_id", cohort_id)
            single = self.server.engine.evaluate_application(item, enforce_watermark=enforce_wm)
            status = HTTPStatus.OK if single["accepted"] else HTTPStatus.UNPROCESSABLE_ENTITY
            self._send_json(status, single)
            return

        if (
            len(parts) == 5
            and parts[0] == "api"
            and parts[1] == "v1"
            and parts[2] == "cohorts"
            and parts[4] == "replay"
        ):
            cohort_id = parts[3]
            applications = body.get("applications")
            cutoffs = body.get("cutoffs")
            try:
                report = self.server.engine.run_credit_replay(
                    cohort_id,
                    applications if isinstance(applications, list) else None,
                    cutoffs=cutoffs if isinstance(cutoffs, dict) else None,
                    period_key=str(body.get("period_key", "fold_id")),
                    period_seconds=body.get("period_seconds"),
                    basis_generation=body.get("basis_generation"),
                    run_id=body.get("run_id"),
                    withdraw_on_basis_advanced=bool(body.get("withdraw_on_basis_advanced", False)),
                )
                self._send_json(HTTPStatus.OK, report)
            except (KeyError, ValueError, LookupError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "INVALID_REPLAY", "detail": str(exc)})
            return

        if path == "/api/v1/correction-batches":
            self._handle_correction_batch_post(body)
            return

        if path == "/api/v1/scorecards":
            self._handle_scorecards_post(body)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": path})

    def _handle_correction_batch_post(self, body: dict[str, Any]) -> None:
        cohort_id = str(body.get("cohort_id", ""))
        batch_id = body.get("batch_id")
        raw_items = body.get("corrections", body.get("restatements", []))
        if not isinstance(raw_items, list) or not raw_items:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "INVALID_REQUEST", "detail": "corrections/restatements list is required"},
            )
            return
        try:
            result = self.server.engine.apply_correction_batch(
                raw_items,
                cohort_id=cohort_id,
                batch_id=str(batch_id) if batch_id else None,
                reason=str(body.get("reason", "api_correction_batch")),
            )
            self._send_json(HTTPStatus.OK, {"action": "correction_batch", "result": result})
        except (KeyError, ValueError, LookupError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "INVALID_REQUEST", "detail": str(exc)})

    def _handle_scorecards_post(self, body: dict[str, Any]) -> None:
        action = str(body.get("action", "publish")).lower()
        try:
            if action == "publish":
                expected_rev = int(body["expected_revision"])
                published = self.server.engine.publish_scorecard(
                    body, expected_revision=expected_rev
                )
                self._send_json(HTTPStatus.CREATED, {"action": "publish", "scorecard": published.to_dict()})
                return
            if action == "rollback":
                expected_rev = int(body["expected_revision"])
                target = str(body["target_version_id"])
                reason = str(body.get("reason", "api_rollback"))
                res = self.server.engine.rollback_scorecard(
                    target, expected_revision=expected_rev, reason=reason
                )
                self._send_json(HTTPStatus.OK, {"action": "rollback", "result": res.to_dict()})
                return
            if action == "restatement":
                cohort_id = str(body["cohort_id"])
                raw_items = body.get("restatements", [])
                restatements = [
                    PerformanceRestatement(
                        application_id=str(it["application_id"]),
                        cohort_id=cohort_id,
                        outcome_ts=int(it["outcome_ts"]),
                        defaulted=bool(it["defaulted"]),
                        is_writeoff_restatement=bool(it.get("is_writeoff_restatement", False)),
                        reason=str(it.get("reason", "")),
                    )
                    for it in raw_items
                ]
                res = self.server.engine.restate_chargeoffs(
                    cohort_id,
                    restatements,
                    reason=str(body.get("reason", "api_restatement")),
                    batch_id=str(body["batch_id"]) if body.get("batch_id") else None,
                )
                self._send_json(HTTPStatus.OK, {"action": "restatement", "result": res})
                return
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "UNSUPPORTED_ACTION", "action": action})
        except RevisionConflictError as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {
                    "error": exc.error_code.value,
                    "expected_revision": exc.expected_revision,
                    "actual_revision": exc.actual_revision,
                    "detail": str(exc),
                },
            )
        except (KeyError, ValueError, LookupError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "INVALID_REQUEST", "detail": str(exc)})


def create_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    *,
    data_dir: str | Path | None = None,
) -> CreditCalibratorHTTPServer:
    engine = CreditCalibrationEngine(data_dir=data_dir)
    return CreditCalibratorHTTPServer((host, port), engine)


def serve_forever(
    host: str = "0.0.0.0",
    port: int = 8000,
    *,
    data_dir: str | Path | None = None,
) -> None:
    server = create_server(host=host, port=port, data_dir=data_dir)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        server.engine.close()
