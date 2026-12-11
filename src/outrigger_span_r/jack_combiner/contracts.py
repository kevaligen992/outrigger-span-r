"""Data contracts for deterministic multi-brigade gradient and moment reduction."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class GradContribution:
    """Weighted per-candidate feature and ranking gradient contribution."""

    canonical_key: tuple[str, str, str, int]
    shard_id: str
    rule_version: str
    weight: float
    features: tuple[float, ...]
    gradient: tuple[float, ...]
    loss_value: float = 0.0


@dataclass(frozen=True)
class ShardAccumulator:
    """Exact rational shifted-anchor state for associative shard reduction."""

    rule_version: str
    feature_dim: int
    sample_count: int
    active_count: int
    weight_total: Fraction
    loss_total: Fraction
    grad_totals: tuple[Fraction, ...]
    anchor_key: tuple[str, str, str, int] | None
    anchor_features: tuple[Fraction, ...] | None
    shifted_first: tuple[Fraction, ...]
    shifted_second: tuple[Fraction, ...]
    shard_ids: tuple[str, ...]

    @classmethod
    def empty(cls, rule_version: str, feature_dim: int) -> "ShardAccumulator":
        zeros = tuple(Fraction(0) for _ in range(feature_dim))
        return cls(
            rule_version=rule_version,
            feature_dim=feature_dim,
            sample_count=0,
            active_count=0,
            weight_total=Fraction(0),
            loss_total=Fraction(0),
            grad_totals=zeros,
            anchor_key=None,
            anchor_features=None,
            shifted_first=zeros,
            shifted_second=zeros,
            shard_ids=(),
        )


@dataclass(frozen=True)
class CombinedShardReport:
    """Finalized floating-point reduction output with exact rational checksum."""

    rule_version: str
    sample_count: int
    active_count: int
    weight_total: float
    mean_loss: float
    mean_gradient: tuple[float, ...]
    feature_means: tuple[float, ...]
    feature_variances: tuple[float, ...]
    shard_ids: tuple[str, ...]
    rational_digest: str
