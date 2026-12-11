"""HTTP-level tests for retraction availability gating and corrected board retries."""

from __future__ import annotations

import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from typing import Any

from outrigger_span_r.chassis_audit import generate_synthetic_candidates
from outrigger_span_r.http_api import create_http_server
from outrigger_span_r.terrain_intake import candidate_from_dict
from outrigger_span_r.pipeline import _candidate_to_payload


def _http_json(url: str, method: str = "GET", body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any], dict[str, Any]]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, dict(resp.headers), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), json.loads(err.read().decode("utf-8"))


def _switch_version(candidate: Any, rule_version: str) -> dict[str, Any]:
    payload = _candidate_to_payload(candidate)
    payload["rule_version"] = rule_version
    return payload


class TestRetractionHttpAvailability(unittest.TestCase):
    def setUp(self) -> None:
        self.server = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(
            target=lambda: self.server.serve_forever(poll_interval=0.01), daemon=True
        )
        self.thread.start()

        self.bad_shard = "shard-brigade-harbor"
        raw_v2 = list(generate_synthetic_candidates(20, rule_version="fire-span-v2", seed=47))
        self.cands_v2 = [_candidate_to_payload(c) for c in raw_v2]
        self.cands_v1 = [_switch_version(c, "fire-span-v1") for c in raw_v2]

        code, _, _ = _http_json(
            f"{self.base_url}/ladder/outriggers/rank",
            "POST",
            {
                "rule_version": "fire-span-v2",
                "batch_id": "B-v2",
                "idempotency_key": "idem-http-v2",
                "micro_batch_size": 3,
                "candidates": self.cands_v2,
            },
        )
        self.assertEqual(code, 200)
        code, _, _ = _http_json(
            f"{self.base_url}/ladder/outriggers/rank",
            "POST",
            {
                "rule_version": "fire-span-v1",
                "batch_id": "B-v1",
                "idempotency_key": "idem-http-v1",
                "micro_batch_size": 4,
                "candidates": self.cands_v1,
            },
        )
        self.assertEqual(code, 200)

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server.pipeline.close()
        self.thread.join(timeout=2)

    def _retry_v2(self) -> tuple[int, dict[str, Any], dict[str, Any]]:
        return _http_json(
            f"{self.base_url}/ladder/outriggers/rank",
            "POST",
            {
                "rule_version": "fire-span-v2",
                "batch_id": "B-v2",
                "idempotency_key": "idem-http-v2",
                "micro_batch_size": 3,
                "candidates": self.cands_v2,
            },
        )

    def test_concurrent_retry_gets_503_during_retraction_then_corrected_board(self) -> None:
        statuses: list[int] = []
        prepared = threading.Event()

        def slow_replay() -> None:
            prepared.set()
            time.sleep(0.4)

        def hammering_truck() -> None:
            self.assertTrue(prepared.wait(timeout=5))
            deadline = time.time() + 0.3
            while time.time() < deadline:
                code, _, _ = self._retry_v2()
                statuses.append(code)
                time.sleep(0.005)

        reader = threading.Thread(target=hammering_truck)
        reader.start()
        self.server.pipeline.retract_brigade_shard(
            self.bad_shard, reason="false_positive", on_prepared=slow_replay
        )
        reader.join(timeout=2)

        self.assertIn(503, statuses)
        self.assertNotIn(500, statuses)
        code, headers, board = self._retry_v2()
        self.assertEqual(code, 200)
        self.assertNotIn("Retry-After", headers)
        self.assertTrue(board["idempotent_replay"])
        self.assertTrue(board["retraction_corrected"])
        self.assertFalse(
            any(item["shard_id"] == self.bad_shard for item in board["ranked_candidates"])
        )

    def test_503_payload_uses_board_unavailable_code_with_retry_after(self) -> None:
        prepared = threading.Event()

        def slow_replay() -> None:
            prepared.set()
            time.sleep(0.3)

        def retract() -> None:
            self.server.pipeline.retract_brigade_shard(
                self.bad_shard, reason="fp", on_prepared=slow_replay
            )

        worker = threading.Thread(target=retract)
        worker.start()
        self.assertTrue(prepared.wait(timeout=5))
        codes: list[tuple[int, str, str | None]] = []
        deadline = time.time() + 2
        while time.time() < deadline:
            code, headers, payload = self._retry_v2()
            codes.append((code, payload.get("code", ""), headers.get("Retry-After")))
            if code == 503:
                break
            time.sleep(0.005)
        worker.join(timeout=2)

        gated = [item for item in codes if item[0] == 503]
        self.assertTrue(gated)
        self.assertEqual(gated[0][1], "board_unavailable")
        self.assertEqual(gated[0][2], "1")

    def test_retraction_restores_both_generations_over_http(self) -> None:
        code, _, retraction = _http_json(
            f"{self.base_url}/ladder/shards/retract",
            "POST",
            {"shard_id": self.bad_shard, "reason": "sensor_recalibration"},
        )
        self.assertEqual(code, 200)
        versions = {item["rule_version"] for item in retraction["rule_versions"]}
        self.assertEqual(versions, {"fire-span-v1", "fire-span-v2"})

        _, _, journal = _http_json(f"{self.base_url}/ladder/journal?limit=20")
        for receipt in journal["recent_receipts"]:
            self.assertTrue(receipt["board_usable"])
            self.assertEqual(receipt["status"], "retraction_corrected")

        code, _, v2_board = self._retry_v2()
        self.assertEqual(code, 200)
        self.assertFalse(
            any(item["shard_id"] == self.bad_shard for item in v2_board["ranked_candidates"])
        )
        code, _, v1_board = _http_json(
            f"{self.base_url}/ladder/outriggers/rank",
            "POST",
            {
                "rule_version": "fire-span-v1",
                "batch_id": "B-v1",
                "idempotency_key": "idem-http-v1",
                "micro_batch_size": 4,
                "candidates": self.cands_v1,
            },
        )
        self.assertEqual(code, 200)
        self.assertFalse(
            any(item["shard_id"] == self.bad_shard for item in v1_board["ranked_candidates"])
        )


if __name__ == "__main__":
    unittest.main()
