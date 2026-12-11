"""Unit tests for SQLite WAL journaling, idempotency, optimistic locks, and shard rollback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from outrigger_span_r.pipeline import OutriggerRankingPipeline
from outrigger_span_r.span_scorer import ScoringProfile
from outrigger_span_r.chassis_audit import generate_synthetic_candidates
from outrigger_span_r.truck_journal import RevisionConflictError, TruckJournalService


class TestTruckJournal(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "journal.db"
        self.journal = TruckJournalService(db_path=self.db_path)
        self.profile = ScoringProfile(
            rule_version="fire-span-v2",
            learning_rate=0.065,
            l2_penalty=0.0025,
            grad_clip_norm=3.5,
            initial_weights=(0.42, -0.48, -0.30, 0.50, 0.26),
        )
        self.journal.ensure_profile(self.profile)

    def tearDown(self) -> None:
        self.journal.close()
        self.tmp.cleanup()

    def test_wal_journal_mode_enabled_for_file_backed_db(self) -> None:
        self.assertEqual(self.journal.journal_mode, "wal")
        summary = self.journal.summary()
        self.assertEqual(summary.journal_mode, "wal")
        self.assertEqual(summary.rule_count, 1)
        self.assertEqual(summary.checkpoint_count, 1)

    def test_idempotent_batch_commit_deduplicates_retries(self) -> None:
        first, replayed_1 = self.journal.commit_batch(
            batch_id="B-001",
            idempotency_key="idem-key-001",
            rule_version="fire-span-v2",
            expected_revision=1,
            updated_weights=(0.45, -0.45, -0.28, 0.52, 0.28),
            sample_count=4,
            active_count=4,
            rational_digest="abc12345",
            response_payload={"batch_id": "B-001", "ok": True},
            shard_payloads=[{"shard_id": "shard-a", "pad_config_id": "CFG-1"}],
        )
        second, replayed_2 = self.journal.commit_batch(
            batch_id="B-001-RETRY",
            idempotency_key="idem-key-001",
            rule_version="fire-span-v2",
            expected_revision=1,
            updated_weights=(0.99, 0.99, 0.99, 0.99, 0.99),
            sample_count=4,
            active_count=4,
            rational_digest="different",
            response_payload={"batch_id": "B-001-RETRY", "ok": False},
            shard_payloads=[{"shard_id": "shard-a", "pad_config_id": "CFG-1"}],
        )
        self.assertFalse(replayed_1)
        self.assertTrue(replayed_2)
        self.assertEqual(first.batch_id, second.batch_id)
        self.assertEqual(first.weights, second.weights)
        rule = self.journal.get_rule("fire-span-v2")
        assert rule is not None
        self.assertEqual(rule.revision, 2)

    def test_optimistic_lock_rejects_stale_revision_commit(self) -> None:
        self.journal.commit_batch(
            batch_id="B-010",
            idempotency_key="idem-010",
            rule_version="fire-span-v2",
            expected_revision=1,
            updated_weights=(0.43, -0.47, -0.29, 0.51, 0.27),
            sample_count=2,
            active_count=2,
            rational_digest="dig-10",
            response_payload={"batch_id": "B-010"},
            shard_payloads=[],
        )
        with self.assertRaises(RevisionConflictError):
            self.journal.commit_batch(
                batch_id="B-011",
                idempotency_key="idem-011",
                rule_version="fire-span-v2",
                expected_revision=1,
                updated_weights=(0.50, -0.50, -0.20, 0.55, 0.30),
                sample_count=2,
                active_count=2,
                rational_digest="dig-11",
                response_payload={"batch_id": "B-011"},
                shard_payloads=[],
            )

    def test_rule_upsert_optimistic_lock_enforced(self) -> None:
        updated_profile = ScoringProfile(
            rule_version="fire-span-v2",
            learning_rate=0.05,
            l2_penalty=0.003,
            grad_clip_norm=3.0,
            initial_weights=(0.5, -0.5, -0.2, 0.6, 0.2),
        )
        rec = self.journal.upsert_rule_with_lock(updated_profile, expected_revision=1)
        self.assertEqual(rec.revision, 2)
        with self.assertRaises(RevisionConflictError):
            self.journal.upsert_rule_with_lock(updated_profile, expected_revision=1)

    def test_prepare_shard_retraction_returns_anchor_and_surviving_payloads(self) -> None:
        self.journal.commit_batch(
            batch_id="B-200",
            idempotency_key="idem-200",
            rule_version="fire-span-v2",
            expected_revision=1,
            updated_weights=(0.44, -0.46, -0.29, 0.51, 0.27),
            sample_count=2,
            active_count=2,
            rational_digest="dig-200",
            response_payload={"batch_id": "B-200"},
            shard_payloads=[
                {"shard_id": "shard-keep", "pad_config_id": "CFG-KEEP"},
                {"shard_id": "shard-bad", "pad_config_id": "CFG-BAD"},
            ],
        )
        plan = self.journal.prepare_shard_retraction("shard-bad", reason="false_alarm")
        self.assertEqual(plan.anchor_revision, 1)
        self.assertEqual(plan.anchor_weights, self.profile.initial_weights)
        self.assertEqual(len(plan.remaining_shard_payloads), 1)
        self.assertEqual(plan.remaining_shard_payloads[0]["shard_id"], "shard-keep")

    def test_prepare_shard_retraction_plans_cover_every_rule_generation(self) -> None:
        for version, initial in (
            ("fire-span-v1", (0.35, -0.40, -0.25, 0.45, 0.20)),
            ("fire-span-v2", (0.42, -0.48, -0.30, 0.50, 0.26)),
        ):
            profile = ScoringProfile(version, 0.07, 0.002, 4.0, initial)
            self.journal.ensure_profile(profile)
            self.journal.commit_batch(
                batch_id=f"B-{version}",
                idempotency_key=f"idem-{version}",
                rule_version=version,
                expected_revision=1,
                updated_weights=tuple(w + 0.01 for w in initial),
                sample_count=2,
                active_count=2,
                rational_digest=f"dig-{version}",
                response_payload={"batch_id": f"B-{version}"},
                shard_payloads=[
                    {"shard_id": "shard-keep", "pad_config_id": "K"},
                    {"shard_id": "shard-bad", "pad_config_id": "X"},
                ],
            )
        plans = self.journal.prepare_shard_retraction_plans("shard-bad", reason="fp")
        self.assertEqual({p.rule_version for p in plans}, {"fire-span-v1", "fire-span-v2"})
        for plan in plans:
            self.assertEqual(len(plan.remaining_shard_payloads), 1)
            self.assertEqual(plan.surviving_entries[0].payload["shard_id"], "shard-keep")
            receipt = self.journal.get_receipt(f"B-{plan.rule_version}")
            self.assertFalse(receipt.board_usable)

    def test_end_to_end_shard_retraction_matches_clean_run_weights(self) -> None:
        cands = generate_synthetic_candidates(site_count=12, rule_version="fire-span-v2", seed=55)
        target_shard = "shard-brigade-west"
        clean_cands = [c for c in cands if c.shard_id != target_shard]

        pipe_main = OutriggerRankingPipeline(db_path=self.db_path)
        pipe_ref = OutriggerRankingPipeline(db_path=":memory:")
        try:
            pipe_main.submit_ranking_batch(cands, idempotency_key="retract-main-1")
            retracted = pipe_main.retract_brigade_shard(target_shard, reason="late_sensor_drift")
            ref_res = pipe_ref.submit_ranking_batch(clean_cands, idempotency_key="retract-ref-1")
            self.assertEqual(retracted["restored_weights"], ref_res["updated_weights"])
        finally:
            pipe_main.close()
            pipe_ref.close()

    def test_retract_unknown_shard_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            self.journal.prepare_shard_retraction("shard-nonexistent", reason="missing")


if __name__ == "__main__":
    unittest.main()
