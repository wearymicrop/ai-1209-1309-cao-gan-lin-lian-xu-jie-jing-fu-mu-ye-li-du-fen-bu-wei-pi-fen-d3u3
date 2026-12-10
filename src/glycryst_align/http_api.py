from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import urlparse

from glycryst_align.batch_vault.contracts import VaultLockConflict
from glycryst_align.granule_accum.contracts import PolicyEpochError
from glycryst_align.mother_intake.contracts import TimeBounds
from glycryst_align.pipeline import CrystallizerCoordinator


class GlyCrystApi:
    """In-process JSON dispatcher and stdlib ThreadingHTTPServer factory for glycryst_align."""

    ROUTES = (
        ("GET", "/healthz"),
        ("GET", "/routes"),
        ("GET", "/cryst/v1/policy"),
        ("GET", "/cryst/v1/policy/gate"),
        ("GET", "/cryst/v1/quarantine"),
        ("POST", "/cryst/v1/policy/rollback"),
        ("POST", "/cryst/v1/policy/rescale"),
        ("POST", "/cryst/v1/kettles/fold"),
        ("POST", "/cryst/v1/kettles/verify"),
        ("POST", "/cryst/v1/kettles/retract"),
    )

    def __init__(self, coordinator: CrystallizerCoordinator) -> None:
        self.coordinator = coordinator

    def dispatch(
        self,
        method: str,
        path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        clean = urlparse(path).path.rstrip("/") or "/"
        verb = method.upper()
        body: dict[str, Any] = {}
        if body_bytes:
            try:
                decoded = json.loads(body_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return int(HTTPStatus.BAD_REQUEST), {"error": f"bad json: {exc}", "code": "JSON_DECODE"}
            if not isinstance(decoded, dict):
                return int(HTTPStatus.BAD_REQUEST), {"error": "body must be JSON object", "code": "BODY_TYPE"}
            body = decoded

        try:
            match (verb, clean):
                case ("GET", "/healthz"):
                    return int(HTTPStatus.OK), self.coordinator.readiness()
                case ("GET", "/routes"):
                    return int(HTTPStatus.OK), {
                        "routes": [{"method": m, "path": p} for m, p in self.ROUTES]
                    }
                case ("GET", "/cryst/v1/policy"):
                    return int(HTTPStatus.OK), self.coordinator.vault.current_policy().to_json_obj()
                case ("GET", "/cryst/v1/policy/gate"):
                    pid = body.get("policy_id")
                    return int(HTTPStatus.OK), self.coordinator.publish_gate_status(
                        str(pid) if pid is not None else None
                    )
                case ("GET", "/cryst/v1/quarantine"):
                    recs = self.coordinator.vault.read_quarantine(limit=50)
                    return int(HTTPStatus.OK), {
                        "count": len(recs),
                        "records": [r.to_json_obj() for r in recs],
                    }
                case ("POST", "/cryst/v1/policy/rollback"):
                    ans = self.coordinator.rollback_policy(
                        policy_id=str(body["policy_id"]),
                        note=str(body.get("note", "api_rollback")),
                    )
                    return int(HTTPStatus.OK), ans
                case ("POST", "/cryst/v1/policy/rescale"):
                    ans = self.coordinator.rescale_current_policy(
                        scale_widths=body["scale_widths"],
                        centers=body.get("centers"),
                        note=str(body.get("note", "api_rescale")),
                        min_calib_batches=int(body.get("min_calib_batches", 2)),
                    )
                    return int(HTTPStatus.OK), ans
                case ("POST", "/cryst/v1/kettles/fold"):
                    bounds = TimeBounds(int(body["window_floor_ts"]), int(body["window_ceil_ts"]))
                    snaps = self.coordinator.intake.parse_snapshots(body["snapshots"])
                    pid = body.get("policy_id")
                    ans = self.coordinator.fold_and_seal(
                        dedup_key=str(body["dedup_key"]),
                        snapshots=snaps,
                        bounds=bounds,
                        stride=int(body.get("stride", 4)),
                        policy_id=str(pid) if pid is not None else None,
                    )
                    return int(HTTPStatus.OK), ans
                case ("POST", "/cryst/v1/kettles/verify"):
                    bounds = TimeBounds(int(body["window_floor_ts"]), int(body["window_ceil_ts"]))
                    snaps = self.coordinator.intake.parse_snapshots(body["snapshots"])
                    pid = body.get("policy_id")
                    rep = self.coordinator.checker.verify_batch(
                        snapshots=snaps,
                        bounds=bounds,
                        policy_id=str(pid) if pid is not None else None,
                    )
                    return int(HTTPStatus.OK), rep.to_json_obj()
                case ("POST", "/cryst/v1/kettles/retract"):
                    ans = self.coordinator.retract_campaign(
                        campaign_lot=str(body["campaign_lot"]),
                        note=str(body.get("note", "api_retract")),
                    )
                    return int(HTTPStatus.OK), ans
                case _:
                    return int(HTTPStatus.NOT_FOUND), {
                        "error": f"unregistered route: {verb} {clean}",
                        "code": "NOT_FOUND",
                    }
        except (KeyError, TypeError, ValueError, PolicyEpochError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": str(exc), "code": "BAD_REQUEST"}
        except VaultLockConflict as exc:
            return int(HTTPStatus.CONFLICT), {"error": str(exc), "code": "VAULT_CONFLICT"}
        except LookupError as exc:
            return int(HTTPStatus.NOT_FOUND), {"error": str(exc), "code": "MISSING"}


def make_glycryst_httpd(
    api: GlyCrystApi,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    class GlyCrystHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self._serve("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._serve("POST")

        def _serve(self, verb: str) -> None:
            raw_len = int(self.headers.get("Content-Length", "0") or "0")
            raw_body = self.rfile.read(raw_len) if raw_len > 0 else b""
            status_code, payload = api.dispatch(verb, self.path, raw_body)
            wire = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(wire)))
            self.end_headers()
            self.wfile.write(wire)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((host, port), GlyCrystHandler)
