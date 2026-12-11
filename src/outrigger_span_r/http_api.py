"""Standard-library ThreadingHTTPServer API for fire outrigger span ranking."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .pipeline import OutriggerRankingPipeline
from .span_scorer import RuleVersionMismatchError
from .terrain_intake import SurveyWindow
from .truck_journal import BoardUnavailableError, RevisionConflictError

ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service liveness and SQLite WAL status"},
    {"method": "GET", "path": "/routes", "description": "Registered HTTP API endpoint directory"},
    {
        "method": "POST",
        "path": "/ladder/outriggers/rank",
        "description": "Ingest terrain candidates, accumulate micro-batch gradients, and return ranked spans",
    },
    {
        "method": "GET",
        "path": "/ladder/journal",
        "description": "Inspect safety rules, idempotent batch receipts, and weight checkpoints",
    },
    {
        "method": "POST",
        "path": "/ladder/shards/retract",
        "description": "Retract a late brigade shard and roll back weights deterministically",
    },
    {
        "method": "POST",
        "path": "/ladder/rules",
        "description": "Register or update a safety rule generation with optimistic revision lock",
    },
)


class OutriggerHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying a shared OutriggerRankingPipeline instance."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        pipeline: OutriggerRankingPipeline,
    ) -> None:
        self.pipeline = pipeline
        super().__init__(server_address, OutriggerRequestHandler)


class OutriggerRequestHandler(BaseHTTPRequestHandler):
    """JSON HTTP handler exposing domain-specific outrigger ranking routes."""

    server: OutriggerHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any], retry_after: int | None = None) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        if retry_after is not None:
            self.send_header("Retry-After", str(retry_after))
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON request body must be an object")
        return data

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/healthz":
            summary = self.server.pipeline.journal.summary()
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "service": "outrigger_span_r",
                    "journal_mode": summary.journal_mode,
                    "active_rule_version": self.server.pipeline.scorer.state.rule_version,
                    "active_revision": self.server.pipeline.scorer.state.revision,
                },
            )
            return
        if path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": list(ROUTE_CATALOG)})
            return
        if path == "/ladder/journal":
            qs = parse_qs(parsed.query)
            limit = int(qs.get("limit", ["20"])[0])
            snapshot = self.server.pipeline.get_journal_snapshot(limit=max(1, min(limit, 200)))
            self._send_json(HTTPStatus.OK, snapshot)
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            payload = self._read_json_body()
            if path == "/ladder/outriggers/rank":
                self._handle_rank(payload)
                return
            if path == "/ladder/shards/retract":
                self._handle_retract(payload)
                return
            if path == "/ladder/rules":
                self._handle_rules(payload)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
        except RevisionConflictError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": str(exc), "code": "revision_conflict"})
        except BoardUnavailableError as exc:
            self._send_json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {"error": str(exc), "code": "board_unavailable"},
                retry_after=1,
            )
        except RuleVersionMismatchError as exc:
            self._send_json(
                HTTPStatus.UNPROCESSABLE_ENTITY,
                {"error": str(exc), "code": "rule_version_mismatch"},
            )
        except KeyError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc), "code": "not_found"})
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc), "code": "invalid_request"})

    def _handle_rank(self, payload: dict[str, Any]) -> None:
        candidates = payload.get("candidates")
        if not isinstance(candidates, list):
            raise ValueError("Field 'candidates' must be a JSON array")
        window = None
        raw_win = payload.get("window")
        if isinstance(raw_win, dict):
            window = SurveyWindow(
                start_ms=int(raw_win["start_ms"]),
                end_ms=int(raw_win["end_ms"]),
            )
        result = self.server.pipeline.submit_ranking_batch(
            candidates,
            rule_version=str(payload.get("rule_version", "fire-span-v2")),
            batch_id=payload.get("batch_id"),
            idempotency_key=payload.get("idempotency_key"),
            micro_batch_size=int(payload.get("micro_batch_size", 4)),
            window=window,
            expected_revision=payload.get("expected_revision"),
        )
        self._send_json(HTTPStatus.OK, result)

    def _handle_retract(self, payload: dict[str, Any]) -> None:
        shard_id = payload.get("shard_id")
        if not shard_id:
            raise ValueError("Field 'shard_id' is required")
        reason = str(payload.get("reason", "brigade_retraction"))
        result = self.server.pipeline.retract_brigade_shard(str(shard_id), reason=reason)
        self._send_json(HTTPStatus.OK, result)

    def _handle_rules(self, payload: dict[str, Any]) -> None:
        rule_version = payload.get("rule_version")
        weights = payload.get("weights")
        if not rule_version or not isinstance(weights, list):
            raise ValueError("Fields 'rule_version' and 'weights' array are required")
        result = self.server.pipeline.register_or_update_rule(
            rule_version=str(rule_version),
            weights=[float(w) for w in weights],
            learning_rate=float(payload.get("learning_rate", 0.065)),
            l2_penalty=float(payload.get("l2_penalty", 0.0025)),
            grad_clip_norm=float(payload.get("grad_clip_norm", 3.5)),
            expected_revision=payload.get("expected_revision"),
            baselines=payload.get("baselines"),
            scales=payload.get("scales"),
        )
        self._send_json(HTTPStatus.OK, result)


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    db_path: str = ":memory:",
) -> OutriggerHTTPServer:
    """Create a configured OutriggerHTTPServer ready to serve requests."""
    pipeline = OutriggerRankingPipeline(db_path=db_path)
    return OutriggerHTTPServer((host, port), pipeline)
