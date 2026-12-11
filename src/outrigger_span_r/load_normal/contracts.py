"""Data contracts for versioned terrain and hydraulic load normalization."""

from __future__ import annotations

from dataclasses import dataclass

FEATURE_NAMES: tuple[str, ...] = (
    "bearing_kpa",
    "slope_deg",
    "wind_moment_knm",
    "span_ratio",
    "pad_utilization",
)


@dataclass(frozen=True)
class NormalizationSpec:
    """Rule-versioned baseline, scale, and numerical safeguard bounds."""

    rule_version: str
    baselines: tuple[float, ...]
    scales: tuple[float, ...]
    sentinel_values: frozenset[float] = frozenset((-999.0, -9999.0, -99999.0))
    min_scale_floor: float = 1e-6
    extreme_abs_ceiling: float = 1e12
    z_clip_bound: float = 12.0

    def __post_init__(self) -> None:
        if len(self.baselines) != len(FEATURE_NAMES) or len(self.scales) != len(FEATURE_NAMES):
            raise ValueError("NormalizationSpec requires exactly 5 baselines and 5 scales")
        if self.min_scale_floor <= 0.0:
            raise ValueError("min_scale_floor must be strictly positive")


@dataclass(frozen=True)
class NormalizedSample:
    """Scaled feature representation with explicit missingness and safety metadata."""

    canonical_key: tuple[str, str, str, int]
    incident_id: str
    truck_unit: str
    brigade_id: str
    pad_config_id: str
    shard_id: str
    rule_version: str
    features: tuple[float, ...]
    missing_flags: tuple[bool, ...]
    extreme_clamped: bool
    raw_bearing_kpa: float | None
    raw_min_bearing_kpa: float | None
    raw_slope_deg: float | None
    raw_wind_moment_knm: float | None
    lane_profile: str
    asymmetric_allowed: bool
    counter_moment_ratio: float
    target_safety_rank: float

    @property
    def missing_count(self) -> int:
        return sum(1 for flag in self.missing_flags if flag)


@dataclass(frozen=True)
class NormalizedBatch:
    """Batch of normalized samples aligned to a specific safety rule version."""

    rule_version: str
    samples: tuple[NormalizedSample, ...]
    sentinel_replacements: int
    extreme_clamped_count: int
    zero_variance_guarded: tuple[str, ...]
