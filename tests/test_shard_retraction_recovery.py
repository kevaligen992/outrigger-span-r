"""Tests for multi-generation shard retraction, corrected boards, and availability gating."""

from __future__ import annotations

import threading
import time
import unittest
from typing import Any

from outrigger_span_r.chassis_audit import generate_synthetic_candidates
from outrigger_span_r.pipeline import OutriggerRankingPipeline
from outrigger_span_r.terrain_intake import OutriggerCandidate, candidate_from_dict
from outrigger_span_r.truck_journal import (
    BoardUnavailableError,
    TruckJournalService,
)
from outrigger_span_r.span_scorer import ScoringProfile

BAD_SHARD = "shard-brigade-harbor"


def _switch_rule_version(candidate: OutriggerCandidate, rule_version: str) -> OutriggerCandidate:
    payload = {**candidate.__dict__, "jack_slots": [s.__dict__ for s in candidate.jack_slots]}
    payload["rule_version"] = rule_version
    return candidate_from_dict(payload)


def _ranking_signature(board: dict[str, Any]) -> list[tuple[Any, ...]]:
    return [
        (
            item["pad_config_id"],
            item["rank"],
            item["vetoed"],
            item["safety_probability"],
            item["shard_id"],
        )
        for item in board["ranked_candidates"]
    ]


class TestMultiGenerationRetraction(unittest.TestCase):
    def setUp(self) -> None:
        self.pipe = OutriggerRankingPipeline(db_path=":memory:")
        self.cands_v2 = list(generate_synthetic_candidates(24, rule_version="fire-span-v2", seed=31))
        self.cands_v1 = [_switch_rule_version(c, "fire-span-v1") for c in self.cands_v2]

    def tearDown(self) -> None:
        self.pipe.close()

    def _submit_multi_batch_history(self) -> None:
        for index, start in enumerate(range(0, len(self.cands_v2), 8)):
            self.pipe.submit_ranking_batch(
                self.cands_v2[start : start + 8],
                rule_version="fire-span-v2",
                batch_id=f"v2-batch-{index}",
                idempotency_key=f"idem-v2-{index}",
                micro_batch_size=3,
            )
        self.pipe.submit_ranking_batch(
            self.cands_v1,
            rule_version="fire-span-v1",
            batch_id="v1-batch-0",
            idempotency_key="idem-v1-0",
            micro_batch_size=4,
        )

    def _clean_reference(self) -> tuple[dict[str, list[Any]], dict[str, Any]]:
        ref = OutriggerRankingPipeline(db_path=":memory:")
        try:
            v2_boards: dict[str, list[Any]] = {}
            for index, start in enumerate(range(0, len(self.cands_v2), 8)):
                clean = [c for c in self.cands_v2[start : start + 8] if c.shard_id != BAD_SHARD]
                board = ref.submit_ranking_batch(
                    clean,
                    rule_version="fire-span-v2",
                    idempotency_key=f"clean-v2-{index}",
                    micro_batch_size=3,
                )
                v2_boards[f"v2-batch-{index}"] = _ranking_signature(board)
            v1_board = ref.submit_ranking_batch(
                [c for c in self.cands_v1 if c.shard_id != BAD_SHARD],
                rule_version="fire-span-v1",
                idempotency_key="clean-v1",
                micro_batch_size=4,
            )
            return v2_boards, v1_board
        finally:
            ref.close()

    def test_retraction_restores_weights_for_every_rule_generation(self) -> None:
        self._submit_multi_batch_history()
        v2_boards, v1_clean = self._clean_reference()

        result = self.pipe.retract_brigade_shard(BAD_SHARD, reason="false_positive_sensor")

        rule_v2 = self.pipe.journal.get_rule("fire-span-v2")
        rule_v1 = self.pipe.journal.get_rule("fire-span-v1")
        self.assertIsNotNone(rule_v1)
        self.assertIsNotNone(rule_v2)
        self.assertEqual([round(w, 10) for w in rule_v1.weights], v1_clean["updated_weights"])
        self.assertEqual(
            [round(w, 10) for w in rule_v2.weights],
            [round(w, 10) for w in self.pipe.journal.get_receipt("v2-batch-2").weights],
        )
        restored = {item["rule_version"]: item["restored_weights"] for item in result["rule_versions"]}
        self.assertEqual(set(restored), {"fire-span-v1", "fire-span-v2"})

    def test_corrected_boards_match_clean_run_for_every_batch(self) -> None:
        self._submit_multi_batch_history()
        v2_clean_boards, v1_clean = self._clean_reference()
        self.pipe.retract_brigade_shard(BAD_SHARD, reason="false_positive_sensor")

        for index in range(3):
            batch_id = f"v2-batch-{index}"
            retried = self.pipe.submit_ranking_batch(
                self.cands_v2[index * 8 : index * 8 + 8],
                rule_version="fire-span-v2",
                batch_id=batch_id,
                idempotency_key=f"idem-v2-{index}",
                micro_batch_size=3,
            )
            self.assertTrue(retried["idempotent_replay"])
            self.assertTrue(retried["retraction_corrected"])
            self.assertEqual(_ranking_signature(retried), v2_clean_boards[batch_id])
            self.assertFalse(
                any(item["shard_id"] == BAD_SHARD for item in retried["ranked_candidates"])
            )

        retried_v1 = self.pipe.submit_ranking_batch(
            self.cands_v1,
            rule_version="fire-span-v1",
            batch_id="v1-batch-0",
            idempotency_key="idem-v1-0",
            micro_batch_size=4,
        )
        self.assertEqual(_ranking_signature(retried_v1), _ranking_signature(v1_clean))

    def test_affected_batch_retries_do_not_retrain(self) -> None:
        self._submit_multi_batch_history()
        self.pipe.retract_brigade_shard(BAD_SHARD, reason="false_positive_sensor")
        revisions_before = {
            version: self.pipe.journal.get_rule(version).revision
            for version in ("fire-span-v1", "fire-span-v2")
        }

        for index in range(3):
            self.pipe.submit_ranking_batch(
                self.cands_v2[index * 8 : index * 8 + 8],
                rule_version="fire-span-v2",
                batch_id=f"v2-batch-{index}",
                idempotency_key=f"idem-v2-{index}",
                micro_batch_size=3,
            )
        self.pipe.submit_ranking_batch(
            self.cands_v1,
            rule_version="fire-span-v1",
            batch_id="v1-batch-0",
            idempotency_key="idem-v1-0",
            micro_batch_size=4,
        )

        revisions_after = {
            version: self.pipe.journal.get_rule(version).revision
            for version in ("fire-span-v1", "fire-span-v2")
        }
        self.assertEqual(revisions_before, revisions_after)

    def test_fully_retracted_batch_serves_corrected_empty_board(self) -> None:
        only_bad = [c for c in self.cands_v2 if c.shard_id == BAD_SHARD]
        mixed = [c for c in self.cands_v2 if c.shard_id != BAD_SHARD][:8]
        self.pipe.submit_ranking_batch(
            only_bad, rule_version="fire-span-v2",
            batch_id="all-bad", idempotency_key="idem-all-bad", micro_batch_size=3,
        )
        self.pipe.submit_ranking_batch(
            mixed, rule_version="fire-span-v2",
            batch_id="mixed", idempotency_key="idem-mixed", micro_batch_size=3,
        )
        self.pipe.retract_brigade_shard(BAD_SHARD, reason="fp")

        retried = self.pipe.submit_ranking_batch(
            only_bad, rule_version="fire-span-v2",
            batch_id="all-bad", idempotency_key="idem-all-bad", micro_batch_size=3,
        )
        self.assertEqual(retried["ranked_candidates"], [])
        self.assertTrue(retried["retraction_corrected"])
        receipt = self.pipe.journal.get_receipt("all-bad")
        self.assertTrue(receipt.board_usable)
        self.assertEqual(receipt.status, "retraction_corrected")

    def test_gated_board_raises_board_unavailable_during_replay(self) -> None:
        self._submit_multi_batch_history()
        observed = {"gated": 0, "stale": 0}
        prepared = threading.Event()

        def during_replay() -> None:
            prepared.set()
            time.sleep(0.4)

        def retry_reader() -> None:
            # Wait until boards are actually gated, then hammer inside the replay window.
            self.assertTrue(prepared.wait(timeout=5))
            deadline = time.time() + 0.3
            while time.time() < deadline:
                try:
                    board = self.pipe.submit_ranking_batch(
                        self.cands_v2[:8],
                        rule_version="fire-span-v2",
                        batch_id="v2-batch-0",
                        idempotency_key="idem-v2-0",
                        micro_batch_size=3,
                    )
                    if any(item["shard_id"] == BAD_SHARD for item in board["ranked_candidates"]):
                        observed["stale"] += 1
                except BoardUnavailableError:
                    observed["gated"] += 1
                time.sleep(0.005)

        reader = threading.Thread(target=retry_reader)
        reader.start()
        self.pipe.retract_brigade_shard(
            BAD_SHARD, reason="fp", on_prepared=during_replay
        )
        reader.join(timeout=2)

        self.assertGreater(observed["gated"], 0)
        self.assertEqual(observed["stale"], 0)

    def test_unaffected_boards_remain_usable_while_others_are_gated(self) -> None:
        keep_shard_candidates = [c for c in self.cands_v2 if c.shard_id == "shard-brigade-east"]
        self.pipe.submit_ranking_batch(
            keep_shard_candidates,
            rule_version="fire-span-v2",
            batch_id="unaffected",
            idempotency_key="idem-unaffected",
            micro_batch_size=3,
        )
        self._submit_multi_batch_history()

        seen_during_window: list[bool] = []
        prepared = threading.Event()

        def during_replay() -> None:
            prepared.set()
            time.sleep(0.4)

        def unaffected_reader() -> None:
            self.assertTrue(prepared.wait(timeout=5))
            deadline = time.time() + 0.3
            while time.time() < deadline:
                board = self.pipe.submit_ranking_batch(
                    keep_shard_candidates,
                    rule_version="fire-span-v2",
                    batch_id="unaffected",
                    idempotency_key="idem-unaffected",
                    micro_batch_size=3,
                )
                seen_during_window.append(bool(board["ranked_candidates"]))
                time.sleep(0.005)

        reader = threading.Thread(target=unaffected_reader)
        reader.start()
        self.pipe.retract_brigade_shard(
            BAD_SHARD, reason="fp", on_prepared=during_replay
        )
        reader.join(timeout=2)

        self.assertTrue(seen_during_window)
        self.assertTrue(all(seen_during_window))

    def test_journal_prepare_gates_boards_in_prepare_transaction(self) -> None:
        journal = TruckJournalService(db_path=":memory:")
        profile = ScoringProfile(
            "fire-span-v2", 0.065, 0.0025, 3.5, (0.42, -0.48, -0.30, 0.50, 0.26)
        )
        journal.ensure_profile(profile)
        journal.commit_batch(
            batch_id="B-gate",
            idempotency_key="idem-gate",
            rule_version="fire-span-v2",
            expected_revision=1,
            updated_weights=(0.43, -0.47, -0.29, 0.51, 0.27),
            sample_count=3,
            active_count=3,
            rational_digest="dig",
            response_payload={"batch_id": "B-gate", "ranked_candidates": []},
            shard_payloads=[{"shard_id": BAD_SHARD, "pad_config_id": "X"}],
        )
        journal.prepare_shard_retraction_plans(BAD_SHARD, reason="fp")

        receipt = journal.get_receipt("B-gate")
        self.assertFalse(receipt.board_usable)
        self.assertEqual(receipt.status, "partially_retracted")
        with self.assertRaises(BoardUnavailableError):
            journal.get_usable_receipt_by_idempotency("idem-gate")
        journal.close()


if __name__ == "__main__":
    unittest.main()
