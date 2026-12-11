"""Unit tests for rule-locked outrigger span scoring, buffer flush, clipping, and ranking."""

from __future__ import annotations

import math
import unittest

from outrigger_span_r.load_normal import NormalizedSample
from outrigger_span_r.span_scorer import (
    RuleVersionMismatchError,
    ScoringProfile,
    SpanScorerService,
    stable_sigmoid,
)
from outrigger_span_r.tilt_veto import VetoDecision


def _make_norm(
    pad_config_id: str,
    features: tuple[float, ...],
    rule_version: str = "fire-span-v2",
    target: float = 0.85,
) -> NormalizedSample:
    return NormalizedSample(
        canonical_key=("INC-20", "LADDER-01", pad_config_id, 3000),
        incident_id="INC-20",
        truck_unit="LADDER-01",
        brigade_id="brigade-west",
        pad_config_id=pad_config_id,
        shard_id="shard-west",
        rule_version=rule_version,
        features=features,
        missing_flags=(False, False, False, False, False),
        extreme_clamped=False,
        raw_bearing_kpa=250.0,
        raw_min_bearing_kpa=240.0,
        raw_slope_deg=1.5,
        raw_wind_moment_knm=40.0,
        lane_profile="avenue",
        asymmetric_allowed=False,
        counter_moment_ratio=1.7,
        target_safety_rank=target,
    )


def _decision_for(sample: NormalizedSample, weight: float = 1.0, status: str = "accepted") -> VetoDecision:
    return VetoDecision(
        canonical_key=sample.canonical_key,
        incident_id=sample.incident_id,
        truck_unit=sample.truck_unit,
        pad_config_id=sample.pad_config_id,
        shard_id=sample.shard_id,
        status=status,
        effective_weight=weight,
        overturn_risk_score=0.2 if weight > 0 else 0.98,
        reason="test",
    )


class TestSpanScorer(unittest.TestCase):
    def setUp(self) -> None:
        self.scorer = SpanScorerService(initial_rule_version="fire-span-v2")

    def test_rule_version_mismatch_rejected_during_accumulation(self) -> None:
        stale_v1 = _make_norm("CFG-V1", (0.5, -0.2, 0.1, 0.3, 0.2), rule_version="fire-span-v1")
        with self.assertRaises(RuleVersionMismatchError):
            self.scorer.accumulate_micro_batch((stale_v1,), (_decision_for(stale_v1),))

    def test_switch_rule_version_forcibly_flushes_pending_gradient_buffer(self) -> None:
        s_v2 = _make_norm("CFG-PENDING", (1.2, -0.8, -0.4, 0.9, 0.5), rule_version="fire-span-v2")
        self.scorer.accumulate_micro_batch((s_v2,), (_decision_for(s_v2),))
        self.assertEqual(self.scorer.state.pending_accumulator.sample_count, 1)

        self.scorer.switch_rule_version("fire-span-v1")
        self.assertEqual(self.scorer.state.rule_version, "fire-span-v1")
        self.assertEqual(self.scorer.state.pending_accumulator.sample_count, 0)
        self.assertEqual(self.scorer.flushed_on_switch, 1)

        # Stepping right after switch must be a no-op with zero bleed from prior v2 buffer.
        outcome = self.scorer.apply_accumulated_step()
        self.assertEqual(outcome.updated_weights, outcome.previous_weights)
        self.assertEqual(outcome.reduction_report.active_count, 0)

    def test_gradient_norm_clipping_bounds_step_update(self) -> None:
        tight_profile = ScoringProfile(
            rule_version="fire-span-tight",
            learning_rate=0.1,
            l2_penalty=0.0,
            grad_clip_norm=0.25,
            initial_weights=(0.1, 0.1, 0.1, 0.1, 0.1),
        )
        scorer = SpanScorerService({"fire-span-tight": tight_profile}, "fire-span-tight")
        huge = _make_norm("CFG-BIG-GRAD", (10.0, 10.0, 10.0, 10.0, 10.0), "fire-span-tight", target=0.0)
        scorer.accumulate_micro_batch((huge,), (_decision_for(huge),))
        outcome = scorer.apply_accumulated_step()
        self.assertTrue(outcome.was_clipped)
        self.assertAlmostEqual(outcome.clipped_grad_norm, 0.25, places=10)
        self.assertGreater(outcome.raw_grad_norm, 0.25)

    def test_stable_sigmoid_handles_extreme_logits_without_overflow(self) -> None:
        self.assertEqual(stable_sigmoid(10_000.0), 1.0)
        self.assertTrue(math.isfinite(stable_sigmoid(-10_000.0)))
        self.assertGreaterEqual(stable_sigmoid(-10_000.0), 0.0)
        self.assertAlmostEqual(stable_sigmoid(0.0), 0.5, places=12)

    def test_vetoed_candidates_always_rank_below_active_candidates(self) -> None:
        good = _make_norm("CFG-GOOD", (0.2, 0.0, 0.0, 0.2, 0.1))
        vetoed_high_logit = _make_norm("CFG-VETO-HIGH", (8.0, -8.0, -8.0, 8.0, 8.0))
        ranked = self.scorer.rank_candidates(
            (vetoed_high_logit, good),
            (_decision_for(vetoed_high_logit, weight=0.0, status="quarantined_veto"), _decision_for(good)),
        )
        self.assertEqual(ranked[0].pad_config_id, "CFG-GOOD")
        self.assertFalse(ranked[0].vetoed)
        self.assertEqual(ranked[1].pad_config_id, "CFG-VETO-HIGH")
        self.assertTrue(ranked[1].vetoed)
        self.assertEqual(ranked[1].safety_probability, 0.0)

    def test_deterministic_tie_breaking_by_canonical_key(self) -> None:
        c_b = _make_norm("CFG-B", (0.5, 0.0, 0.0, 0.5, 0.0))
        c_a = _make_norm("CFG-A", (0.5, 0.0, 0.0, 0.5, 0.0))
        ranked_1 = self.scorer.rank_candidates((c_b, c_a), (_decision_for(c_b), _decision_for(c_a)))
        ranked_2 = self.scorer.rank_candidates((c_a, c_b), (_decision_for(c_a), _decision_for(c_b)))
        self.assertEqual([r.pad_config_id for r in ranked_1], ["CFG-A", "CFG-B"])
        self.assertEqual([r.pad_config_id for r in ranked_2], ["CFG-A", "CFG-B"])

    def test_micro_batch_accumulation_matches_single_full_batch_step(self) -> None:
        s1 = _make_norm("CFG-1", (0.9, -0.4, -0.2, 0.7, 0.3), target=0.92)
        s2 = _make_norm("CFG-2", (-0.5, 0.6, 0.4, -0.3, 0.1), target=0.35)
        s3 = _make_norm("CFG-3", (0.4, -0.1, 0.2, 0.5, -0.2), target=0.80)
        decs = (_decision_for(s1), _decision_for(s2), _decision_for(s3))

        full_scorer = SpanScorerService(initial_rule_version="fire-span-v2")
        full_scorer.accumulate_micro_batch((s1, s2, s3), decs)
        out_full = full_scorer.apply_accumulated_step()

        micro_scorer = SpanScorerService(initial_rule_version="fire-span-v2")
        for s, d in zip((s1, s2, s3), decs):
            micro_scorer.accumulate_micro_batch((s,), (d,))
        out_micro = micro_scorer.apply_accumulated_step()

        self.assertEqual(out_full.updated_weights, out_micro.updated_weights)
        self.assertEqual(out_full.reduction_report.rational_digest, out_micro.reduction_report.rational_digest)


if __name__ == "__main__":
    unittest.main()
