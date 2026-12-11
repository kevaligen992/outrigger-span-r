"""Integration tests for CLI commands and stdlib ThreadingHTTPServer endpoints."""

from __future__ import annotations

import io
import json
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from typing import Any

from outrigger_span_r.cli import run_cli
from outrigger_span_r.http_api import create_http_server


def _http_json(
    url: str,
    method: str = "GET",
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.server = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(
            target=lambda: self.server.serve_forever(poll_interval=0.01),
            daemon=True,
        )
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server.pipeline.close()
        self.thread.join(timeout=2)

    def _sample_rank_payload(self, idem_key: str = "http-idem-1") -> dict[str, Any]:
        return {
            "rule_version": "fire-span-v2",
            "idempotency_key": idem_key,
            "micro_batch_size": 2,
            "candidates": [
                {
                    "incident_id": "INC-API-1",
                    "truck_unit": "LADDER-01",
                    "brigade_id": "brigade-north",
                    "pad_config_id": "CFG-SAFE",
                    "survey_ts_ms": 1710000001000,
                    "rule_version": "fire-span-v2",
                    "shard_id": "shard-north",
                    "slope_deg": 1.2,
                    "wind_moment_knm": 38.0,
                    "nominal_span_m": 5.2,
                    "jack_slots": [
                        {"slot_id": "FL", "active": True, "bearing_kpa": 280.0, "extension_m": 2.5},
                        {"slot_id": "FR", "active": True, "bearing_kpa": 275.0, "extension_m": 2.5},
                        {"slot_id": "PAD", "active": False, "bearing_kpa": -999.0, "extension_m": 0.0, "is_padding": True},
                    ],
                },
                {
                    "incident_id": "INC-API-1",
                    "truck_unit": "LADDER-02",
                    "brigade_id": "brigade-south",
                    "pad_config_id": "CFG-CAVITY",
                    "survey_ts_ms": 1710000002000,
                    "rule_version": "fire-span-v2",
                    "shard_id": "shard-south",
                    "slope_deg": 11.5,
                    "wind_moment_knm": 45.0,
                    "nominal_span_m": 5.2,
                    "jack_slots": [
                        {"slot_id": "FL", "active": True, "bearing_kpa": 14.0, "extension_m": 2.0},
                    ],
                },
            ],
        }

    def test_healthz_and_routes_endpoints(self) -> None:
        code_h, health = _http_json(f"{self.base_url}/healthz")
        code_r, routes = _http_json(f"{self.base_url}/routes")
        self.assertEqual(code_h, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(code_r, 200)
        paths = {r["path"] for r in routes["routes"]}
        self.assertIn("/ladder/outriggers/rank", paths)
        self.assertIn("/ladder/shards/retract", paths)

    def test_rank_idempotency_and_journal_inspection(self) -> None:
        payload = self._sample_rank_payload("http-idem-dup")
        c1, r1 = _http_json(f"{self.base_url}/ladder/outriggers/rank", "POST", payload)
        c2, r2 = _http_json(f"{self.base_url}/ladder/outriggers/rank", "POST", payload)
        self.assertEqual(c1, 200)
        self.assertEqual(c2, 200)
        self.assertFalse(r1["idempotent_replay"])
        self.assertTrue(r2["idempotent_replay"])
        self.assertEqual(r1["updated_weights"], r2["updated_weights"])
        self.assertEqual(r1["vetoed_count"], 1)

        cj, journal = _http_json(f"{self.base_url}/ladder/journal?limit=5")
        self.assertEqual(cj, 200)
        self.assertEqual(journal["summary"]["receipt_count"], 1)

    def test_shard_retract_and_rule_optimistic_lock_conflict(self) -> None:
        c1, _ = _http_json(
            f"{self.base_url}/ladder/outriggers/rank",
            "POST",
            self._sample_rank_payload("http-idem-ret"),
        )
        self.assertEqual(c1, 200)

        cr, ret = _http_json(
            f"{self.base_url}/ladder/shards/retract",
            "POST",
            {"shard_id": "shard-north", "reason": "false_reading"},
        )
        self.assertEqual(cr, 200)
        self.assertEqual(ret["retracted_shard_id"], "shard-north")

        # Stale expected_revision=1 must fail with HTTP 409 Conflict
        cc, conflict = _http_json(
            f"{self.base_url}/ladder/rules",
            "POST",
            {
                "rule_version": "fire-span-v2",
                "weights": [0.5, -0.5, -0.3, 0.5, 0.3],
                "expected_revision": 1,
            },
        )
        self.assertEqual(cc, 409)
        self.assertEqual(conflict["code"], "revision_conflict")

    def test_cli_demo_outputs_passing_five_mode_parity_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = run_cli(["demo"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["five_mode_parity"]["passed"])
        self.assertEqual(parsed["five_mode_parity"]["max_weight_diff"], 0.0)

    def test_cli_bench_outputs_throughput_p95_and_peak_kb(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = run_cli(["bench", "--sites", "100", "--batch-size", "25"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertGreater(parsed["throughput"], 0.0)
        self.assertIn("p95_ms", parsed)
        self.assertIn("peak_kb", parsed)

    def test_cli_fault_replay_confirms_exact_rollback_match(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = run_cli(["fault-replay"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["exact_rollback_match"])
        self.assertEqual(parsed["max_rollback_weight_diff"], 0.0)


if __name__ == "__main__":
    unittest.main()
