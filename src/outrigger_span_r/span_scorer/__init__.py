"""Rule-version-locked outrigger span ranking model and micro-batch gradient stepper."""

from .contracts import (
    RankedSpanCandidate,
    RuleVersionMismatchError,
    ScoringProfile,
    SpanModelState,
    StepOutcome,
)
from .service import SpanScorerService, load_scoring_profiles, stable_sigmoid

__all__ = [
    "RankedSpanCandidate", "RuleVersionMismatchError", "ScoringProfile",
    "SpanModelState", "StepOutcome", "SpanScorerService",
    "load_scoring_profiles", "stable_sigmoid",
]
