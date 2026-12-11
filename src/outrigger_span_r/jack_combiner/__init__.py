"""Deterministic multi-brigade shard reduction with exact rational moment alignment."""

from .contracts import (
    CombinedShardReport,
    GradContribution,
    ShardAccumulator,
)
from .service import (
    JackCombinerService,
    accumulate_contributions,
    finalize_accumulator,
    merge_accumulators,
)

__all__ = [
    "CombinedShardReport",
    "GradContribution",
    "ShardAccumulator",
    "JackCombinerService",
    "accumulate_contributions",
    "finalize_accumulator",
    "merge_accumulators",
]
