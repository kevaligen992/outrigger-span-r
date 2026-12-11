"""Data contracts for pre/post ranking reconciliation, parity checks, and benchmarks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ReconciliationReport:
    """Pre-step vs post-step candidate ranking consistency and residual summary."""

    candidate_count: int
    top1_before: str | None
    top1_after: str | None
    top1_changed: bool
    max_prob_residual: float
    mean_prob_residual: float
    max_rank_shift: int
    pairwise_concordance: float
    veto_boundary_intact: bool


@dataclass(frozen=True)
class ModeSnapshot:
    """Captured output of a single execution topology in the five-mode parity check."""

    mode_name: str
    rational_digest: str
    updated_weights: tuple[float, ...]
    mean_gradient: tuple[float, ...]
    feature_variances: tuple[float, ...]
    ranked_keys: tuple[str, ...]


@dataclass(frozen=True)
class FiveModeParityReport:
    """Cross-topology numerical equivalence report across five execution modes."""

    rule_version: str
    sample_count: int
    modes: tuple[ModeSnapshot, ...]
    max_weight_diff: float
    max_grad_diff: float
    max_var_diff: float
    all_digests_match: bool
    all_rankings_match: bool

    @property
    def passed(self) -> bool:
        return (
            self.all_digests_match
            and self.all_rankings_match
            and self.max_weight_diff == 0.0
            and self.max_grad_diff == 0.0
            and self.max_var_diff == 0.0
        )


@dataclass(frozen=True)
class BenchmarkReport:
    """Throughput, latency percentile, and tracemalloc memory footprint report."""

    site_count: int
    batch_size: int
    batch_count: int
    total_ms: float
    p50_ms: float
    p95_ms: float
    throughput_sites_per_sec: float
    peak_kb: float
    vetoed_count: int
    narrow_alley_preserved_count: int
