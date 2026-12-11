"""Data contracts for rule-locked outrigger span ranking and micro-batch stepping."""

from __future__ import annotations

from dataclasses import dataclass

from outrigger_span_r.jack_combiner.contracts import CombinedShardReport, ShardAccumulator


class RuleVersionMismatchError(ValueError):
    """Raised when micro-batch gradients arrive under an incompatible safety rule version."""


@dataclass(frozen=True)
class ScoringProfile:
    """Hyperparameters and initial ranking weights bound to a safety rule generation."""

    rule_version: str
    learning_rate: float
    l2_penalty: float
    grad_clip_norm: float
    initial_weights: tuple[float, ...]

    def __post_init__(self) -> None:
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.l2_penalty < 0.0:
            raise ValueError("l2_penalty must be non-negative")
        if self.grad_clip_norm <= 0.0:
            raise ValueError("grad_clip_norm must be positive")
        if not self.initial_weights:
            raise ValueError("initial_weights cannot be empty")


@dataclass(frozen=True)
class SpanModelState:
    """Immutable snapshot of active rule version, weights, revision, and pending buffer."""

    rule_version: str
    revision: int
    step_count: int
    weights: tuple[float, ...]
    pending_accumulator: ShardAccumulator


@dataclass(frozen=True)
class RankedSpanCandidate:
    """Deterministic scored and ranked outrigger deployment candidate."""

    rank_position: int
    canonical_key: tuple[str, str, str, int]
    incident_id: str
    truck_unit: str
    pad_config_id: str
    shard_id: str
    rule_version: str
    raw_logit: float
    safety_probability: float
    effective_weight: float
    veto_status: str
    vetoed: bool
    narrow_alley_preserved: bool


@dataclass(frozen=True)
class StepOutcome:
    """Result of committing an accumulated micro-batch gradient step."""

    rule_version: str
    previous_revision: int
    new_revision: int
    previous_weights: tuple[float, ...]
    updated_weights: tuple[float, ...]
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    reduction_report: CombinedShardReport
