"""Unit tests for exact rational multi-brigade shard reduction and moment alignment."""

from __future__ import annotations

import random
import unittest

from outrigger_span_r.jack_combiner import (
    GradContribution,
    JackCombinerService,
    ShardAccumulator,
    accumulate_contributions,
    finalize_accumulator,
    merge_accumulators,
)


def _make_contribs(count: int = 12) -> list[GradContribution]:
    rng = random.Random(2026)
    items: list[GradContribution] = []
    shards = ("shard-a", "shard-b", "shard-c")
    for idx in range(count):
        feats = tuple(rng.uniform(-2.5, 2.5) for _ in range(5))
        grads = tuple(rng.uniform(-0.8, 0.8) for _ in range(5))
        items.append(
            GradContribution(
                canonical_key=("INC-1", f"LADDER-{idx % 3}", f"CFG-{idx:02d}", 1000 + idx),
                shard_id=shards[idx % 3],
                rule_version="fire-span-v2",
                weight=round(rng.uniform(0.3, 1.0), 4),
                features=feats,
                gradient=grads,
                loss_value=rng.uniform(0.1, 0.9),
            )
        )
    return items


class TestJackCombiner(unittest.TestCase):
    def test_five_topology_reduction_bit_exact_equivalence(self) -> None:
        contribs = _make_contribs(15)

        # 1. Full batch
        full_rep = finalize_accumulator(accumulate_contributions(contribs, "fire-span-v2"))

        # 2. Single-item sequential merge
        acc_single = ShardAccumulator.empty("fire-span-v2", 5)
        for item in contribs:
            acc_single = merge_accumulators(
                acc_single, accumulate_contributions([item], "fire-span-v2")
            )
        single_rep = finalize_accumulator(acc_single)

        # 3. Micro-batch chunks of size 4
        svc = JackCombinerService()
        chunks = [contribs[i : i + 4] for i in range(0, len(contribs), 4)]
        _, micro_rep = svc.reduce_shards(chunks, "fire-span-v2")

        # 4. Shuffled arrival order
        shuffled = list(contribs)
        random.Random(77).shuffle(shuffled)
        shuf_rep = finalize_accumulator(accumulate_contributions(shuffled, "fire-span-v2"))

        # 5. Multi-brigade shard split merged in reversed shard order
        by_shard: dict[str, list[GradContribution]] = {}
        for item in contribs:
            by_shard.setdefault(item.shard_id, []).append(item)
        shard_groups = [by_shard[sid] for sid in reversed(sorted(by_shard))]
        _, shard_rep = svc.reduce_shards(shard_groups, "fire-span-v2")

        for rep in (single_rep, micro_rep, shuf_rep, shard_rep):
            self.assertEqual(rep.rational_digest, full_rep.rational_digest)
            self.assertEqual(rep.mean_gradient, full_rep.mean_gradient)
            self.assertEqual(rep.feature_means, full_rep.feature_means)
            self.assertEqual(rep.feature_variances, full_rep.feature_variances)
            self.assertEqual(rep.mean_loss, full_rep.mean_loss)

    def test_large_offset_1e9_plus_delta_avoids_catastrophic_cancellation(self) -> None:
        base = 1_000_000_000.0
        deltas = (1.0, 2.0, 3.0, 4.0)
        contribs = [
            GradContribution(
                canonical_key=("INC-BIG", "L1", f"CFG-{i}", 100 + i),
                shard_id="shard-a" if i < 2 else "shard-b",
                rule_version="fire-span-v2",
                weight=1.0,
                features=(base + d, base - d, base + 2.0 * d, 0.5, 0.5),
                gradient=(0.1, -0.1, 0.2, 0.0, 0.0),
                loss_value=0.25,
            )
            for i, d in enumerate(deltas)
        ]
        # Exact variance of (1, 2, 3, 4) is 1.25; of (2, 4, 6, 8) is 5.0.
        left = accumulate_contributions(contribs[:2], "fire-span-v2")
        right = accumulate_contributions(contribs[2:], "fire-span-v2")
        merged = finalize_accumulator(merge_accumulators(right, left))
        self.assertAlmostEqual(merged.feature_variances[0], 1.25, places=12)
        self.assertAlmostEqual(merged.feature_variances[1], 1.25, places=12)
        self.assertAlmostEqual(merged.feature_variances[2], 5.0, places=12)
        self.assertAlmostEqual(merged.feature_means[0], base + 2.5, places=6)

    def test_zero_weight_vetoed_contributions_excluded_from_moments(self) -> None:
        contribs = _make_contribs(4)
        vetoed = GradContribution(
            canonical_key=("INC-1", "LADDER-9", "CFG-VETO", 9999),
            shard_id="shard-bad",
            rule_version="fire-span-v2",
            weight=0.0,
            features=(999.0, 999.0, 999.0, 999.0, 999.0),
            gradient=(500.0, 500.0, 500.0, 500.0, 500.0),
            loss_value=100.0,
        )
        rep_clean = finalize_accumulator(accumulate_contributions(contribs, "fire-span-v2"))
        rep_with_veto = finalize_accumulator(
            accumulate_contributions(contribs + [vetoed], "fire-span-v2")
        )
        self.assertEqual(rep_clean.rational_digest, rep_with_veto.rational_digest)
        self.assertEqual(rep_with_veto.sample_count, 5)
        self.assertEqual(rep_with_veto.active_count, 4)

    def test_empty_accumulator_finalizes_to_zero_vectors(self) -> None:
        empty = ShardAccumulator.empty("fire-span-v2", 5)
        rep = finalize_accumulator(empty)
        self.assertEqual(rep.active_count, 0)
        self.assertEqual(rep.mean_gradient, (0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(rep.feature_variances, (0.0, 0.0, 0.0, 0.0, 0.0))

    def test_rule_version_mismatch_rejected_on_merge(self) -> None:
        c_v1 = accumulate_contributions([], "fire-span-v1")
        c_v2 = accumulate_contributions([], "fire-span-v2")
        with self.assertRaises(ValueError):
            merge_accumulators(c_v1, c_v2)

    def test_non_finite_gradient_or_negative_weight_rejected(self) -> None:
        bad_weight = GradContribution(
            canonical_key=("INC", "L1", "C1", 1),
            shard_id="s1",
            rule_version="fire-span-v2",
            weight=-0.5,
            features=(0.1, 0.1, 0.1, 0.1, 0.1),
            gradient=(0.1, 0.1, 0.1, 0.1, 0.1),
        )
        with self.assertRaises(ValueError):
            accumulate_contributions([bad_weight], "fire-span-v2")

        bad_nan = GradContribution(
            canonical_key=("INC", "L1", "C2", 2),
            shard_id="s1",
            rule_version="fire-span-v2",
            weight=1.0,
            features=(float("nan"), 0.1, 0.1, 0.1, 0.1),
            gradient=(0.1, 0.1, 0.1, 0.1, 0.1),
        )
        with self.assertRaises(ValueError):
            accumulate_contributions([bad_nan], "fire-span-v2")

    def test_merge_with_empty_side_preserves_exact_anchor(self) -> None:
        contribs = _make_contribs(3)
        acc = accumulate_contributions(contribs, "fire-span-v2")
        empty = ShardAccumulator.empty("fire-span-v2", 5)
        m1 = merge_accumulators(empty, acc)
        m2 = merge_accumulators(acc, empty)
        self.assertEqual(finalize_accumulator(m1).rational_digest, finalize_accumulator(m2).rational_digest)


if __name__ == "__main__":
    unittest.main()
