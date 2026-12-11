"""Data contracts for hydraulic outrigger tilt veto and anomaly quarantine."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class VetoPolicy:
    """Safety envelope thresholds and long-tail narrow-alley protection bounds."""

    cavity_bearing_kpa: float = 22.0
    critical_tilt_deg: float = 8.5
    hard_tilt_veto_deg: float = 11.0
    max_wind_moment_knm: float = 260.0
    sensor_spike_zscore: float = 6.5
    min_solid_bearing_kpa: float = 120.0
    max_allowed_slope_deg: float = 4.2
    min_counter_moment_ratio: float = 1.35
    protected_weight_floor: float = 0.45
    missing_channel_decay: float = 0.78

    def __post_init__(self) -> None:
        if self.cavity_bearing_kpa <= 0.0:
            raise ValueError("cavity_bearing_kpa must be positive")
        if self.hard_tilt_veto_deg <= self.critical_tilt_deg:
            raise ValueError("hard_tilt_veto_deg must exceed critical_tilt_deg")
        if not (0.0 < self.protected_weight_floor <= 1.0):
            raise ValueError("protected_weight_floor must lie in (0, 1]")


@dataclass(frozen=True)
class VetoDecision:
    """Deterministic safety adjudication for a single normalized outrigger sample."""

    canonical_key: tuple[str, str, str, int]
    incident_id: str
    truck_unit: str
    pad_config_id: str
    shard_id: str
    status: str
    effective_weight: float
    overturn_risk_score: float
    reason: str
    narrow_alley_preserved: bool = False

    @property
    def is_vetoed(self) -> bool:
        return self.effective_weight <= 0.0


@dataclass(frozen=True)
class VetoBatchResult:
    """Aggregated safety veto results and shard-level anomaly quarantine report."""

    decisions: tuple[VetoDecision, ...]
    vetoed_count: int
    downweighted_count: int
    protected_narrow_alley_count: int
    quarantined_shards: tuple[str, ...] = field(default_factory=tuple)
    shard_veto_rates: tuple[tuple[str, float], ...] = field(default_factory=tuple)
