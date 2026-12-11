"""Exact shifted-anchor rational reduction for order- and split-invariant aggregation."""

from __future__ import annotations

import hashlib
import math
from fractions import Fraction
from typing import Iterable, Sequence

from outrigger_span_r.load_normal.contracts import FEATURE_NAMES, NormalizedSample

from .contracts import CombinedShardReport, GradContribution, ShardAccumulator


def _to_exact(value: float) -> Fraction:
    if not math.isfinite(value):
        raise ValueError(f"Non-finite value rejected by exact reducer: {value}")
    return Fraction(float(value))


def _shift_moments(
    weight_total: Fraction,
    old_anchor: tuple[Fraction, ...],
    new_anchor: tuple[Fraction, ...],
    shifted_first: tuple[Fraction, ...],
    shifted_second: tuple[Fraction, ...],
) -> tuple[tuple[Fraction, ...], tuple[Fraction, ...]]:
    """Re-anchor first and second weighted moments with zero division."""
    new_first: list[Fraction] = []
    new_second: list[Fraction] = []
    for a_old, a_new, d1, q2 in zip(old_anchor, new_anchor, shifted_first, shifted_second):
        delta = a_old - a_new
        if delta == 0:
            new_first.append(d1)
            new_second.append(q2)
        else:
            new_first.append(d1 + weight_total * delta)
            new_second.append(q2 + Fraction(2) * delta * d1 + weight_total * delta * delta)
    return tuple(new_first), tuple(new_second)


def accumulate_contributions(
    contributions: Iterable[GradContribution],
    rule_version: str,
    feature_dim: int = len(FEATURE_NAMES),
) -> ShardAccumulator:
    """Reduce a sequence of gradient/feature contributions into an exact ShardAccumulator."""
    ordered = sorted(contributions, key=lambda item: item.canonical_key)
    if not ordered:
        return ShardAccumulator.empty(rule_version=rule_version, feature_dim=feature_dim)

    weight_total = Fraction(0)
    loss_total = Fraction(0)
    grad_totals = [Fraction(0) for _ in range(feature_dim)]
    shifted_first = [Fraction(0) for _ in range(feature_dim)]
    shifted_second = [Fraction(0) for _ in range(feature_dim)]
    anchor_key: tuple[str, str, str, int] | None = None
    anchor_features: tuple[Fraction, ...] | None = None
    active_count = 0
    shards: set[str] = set()

    for item in ordered:
        if item.rule_version != rule_version:
            raise ValueError(f"Rule version conflict in reducer: {item.rule_version} != {rule_version}")
        if len(item.features) != feature_dim or len(item.gradient) != feature_dim:
            raise ValueError("Contribution vector length does not match feature_dim")
        shards.add(item.shard_id)
        w = _to_exact(item.weight)
        if w < 0:
            raise ValueError("Contribution weight must be non-negative")
        if w == 0:
            continue

        active_count += 1
        feats = tuple(_to_exact(x) for x in item.features)
        grads = tuple(_to_exact(g) for g in item.gradient)
        if anchor_features is None:
            anchor_key, anchor_features = item.canonical_key, feats

        weight_total += w
        loss_total += w * _to_exact(item.loss_value)
        for idx in range(feature_dim):
            grad_totals[idx] += w * grads[idx]
            diff = feats[idx] - anchor_features[idx]
            shifted_first[idx] += w * diff
            shifted_second[idx] += w * diff * diff

    return ShardAccumulator(
        rule_version, feature_dim, len(ordered), active_count, weight_total, loss_total,
        tuple(grad_totals), anchor_key, anchor_features, tuple(shifted_first),
        tuple(shifted_second), tuple(sorted(shards)),
    )


def merge_accumulators(left: ShardAccumulator, right: ShardAccumulator) -> ShardAccumulator:
    """Associatively merge two ShardAccumulators with exact anchor alignment."""
    if left.rule_version != right.rule_version:
        raise ValueError(f"Rule version mismatch during merge: {left.rule_version} vs {right.rule_version}")
    if left.feature_dim != right.feature_dim:
        raise ValueError("Feature dimension mismatch during shard merge")

    merged_shards = tuple(sorted(set(left.shard_ids) | set(right.shard_ids)))
    total_samples = left.sample_count + right.sample_count
    if left.anchor_features is None:
        return ShardAccumulator(
            right.rule_version, right.feature_dim, total_samples, right.active_count,
            right.weight_total, right.loss_total, right.grad_totals, right.anchor_key,
            right.anchor_features, right.shifted_first, right.shifted_second, merged_shards,
        )
    if right.anchor_features is None:
        return ShardAccumulator(
            left.rule_version, left.feature_dim, total_samples, left.active_count,
            left.weight_total, left.loss_total, left.grad_totals, left.anchor_key,
            left.anchor_features, left.shifted_first, left.shifted_second, merged_shards,
        )

    assert left.anchor_key is not None and right.anchor_key is not None
    if left.anchor_key <= right.anchor_key:
        chosen_key, chosen_anchor = left.anchor_key, left.anchor_features
        l_first, l_second = left.shifted_first, left.shifted_second
        r_first, r_second = _shift_moments(
            right.weight_total, right.anchor_features, chosen_anchor, right.shifted_first, right.shifted_second
        )
    else:
        chosen_key, chosen_anchor = right.anchor_key, right.anchor_features
        r_first, r_second = right.shifted_first, right.shifted_second
        l_first, l_second = _shift_moments(
            left.weight_total, left.anchor_features, chosen_anchor, left.shifted_first, left.shifted_second
        )

    return ShardAccumulator(
        left.rule_version,
        left.feature_dim,
        total_samples,
        left.active_count + right.active_count,
        left.weight_total + right.weight_total,
        left.loss_total + right.loss_total,
        tuple(a + b for a, b in zip(left.grad_totals, right.grad_totals)),
        chosen_key,
        chosen_anchor,
        tuple(a + b for a, b in zip(l_first, r_first)),
        tuple(a + b for a, b in zip(l_second, r_second)),
        merged_shards,
    )


def finalize_accumulator(acc: ShardAccumulator) -> CombinedShardReport:
    """Convert exact rational accumulator state into final float means, variances, and digest."""
    if acc.weight_total == 0 or acc.anchor_features is None:
        zeros = tuple(0.0 for _ in range(acc.feature_dim))
        digest = hashlib.sha256(f"{acc.rule_version}|empty".encode("utf-8")).hexdigest()[:16]
        return CombinedShardReport(
            acc.rule_version, acc.sample_count, 0, 0.0, 0.0, zeros, zeros, zeros, acc.shard_ids, digest
        )

    w = acc.weight_total
    mean_grads_q = tuple(g / w for g in acc.grad_totals)
    mean_loss_q = acc.loss_total / w
    means_q = tuple(anchor + (d1 / w) for anchor, d1 in zip(acc.anchor_features, acc.shifted_first))
    vars_q = tuple(
        Fraction(0) if (q2 * w - d1 * d1) <= 0 else (q2 * w - d1 * d1) / (w * w)
        for d1, q2 in zip(acc.shifted_first, acc.shifted_second)
    )
    digest_parts = [acc.rule_version, str(w), str(mean_loss_q), *(str(v) for v in (*mean_grads_q, *means_q, *vars_q))]
    digest = hashlib.sha256("|".join(digest_parts).encode("utf-8")).hexdigest()[:16]
    return CombinedShardReport(
        acc.rule_version,
        acc.sample_count,
        acc.active_count,
        float(w),
        float(mean_loss_q),
        tuple(float(v) for v in mean_grads_q),
        tuple(float(v) for v in means_q),
        tuple(float(v) for v in vars_q),
        acc.shard_ids,
        digest,
    )


class JackCombinerService:
    """High-level coordinator for exact hierarchical brigade shard reduction."""

    def reduce_shards(
        self,
        shard_chunks: Sequence[Sequence[GradContribution]],
        rule_version: str,
        feature_dim: int = len(FEATURE_NAMES),
    ) -> tuple[ShardAccumulator, CombinedShardReport]:
        merged = ShardAccumulator.empty(rule_version=rule_version, feature_dim=feature_dim)
        for chunk in shard_chunks:
            merged = merge_accumulators(merged, accumulate_contributions(chunk, rule_version, feature_dim))
        return merged, finalize_accumulator(merged)

    def summarize_normalized_moments(
        self, samples: Sequence[NormalizedSample], rule_version: str
    ) -> CombinedShardReport:
        """Compute exact feature moments directly over NormalizedSample records."""
        zero_grad = tuple(0.0 for _ in range(len(FEATURE_NAMES)))
        contribs = [
            GradContribution(s.canonical_key, s.shard_id, rule_version, 1.0, s.features, zero_grad, 0.0)
            for s in samples
        ]
        return finalize_accumulator(accumulate_contributions(contribs, rule_version=rule_version))
