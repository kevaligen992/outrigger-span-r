"""Data contracts for fire ladder truck terrain reconnaissance intake."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class JackPadReading:
    """Single hydraulic outrigger jack pad telemetry reading."""

    slot_id: str
    active: bool
    bearing_kpa: float | None
    extension_m: float
    pad_area_m2: float = 0.36
    is_padding: bool = False

    def is_usable(self) -> bool:
        return self.active and not self.is_padding


@dataclass(frozen=True)
class SurveyWindow:
    """Half-open dispatch reconnaissance window [start_ms, end_ms)."""

    start_ms: int
    end_ms: int

    def __post_init__(self) -> None:
        if self.end_ms <= self.start_ms:
            raise ValueError("SurveyWindow requires end_ms > start_ms")

    def contains(self, timestamp_ms: int) -> bool:
        return self.start_ms <= timestamp_ms < self.end_ms


@dataclass(frozen=True)
class OutriggerCandidate:
    """Raw candidate outrigger span configuration from field reconnaissance."""

    incident_id: str
    truck_unit: str
    brigade_id: str
    pad_config_id: str
    survey_ts_ms: int
    rule_version: str
    jack_slots: tuple[JackPadReading, ...]
    slope_deg: float | None
    wind_moment_knm: float | None
    nominal_span_m: float
    lane_profile: str = "avenue"
    asymmetric_allowed: bool = False
    counter_moment_ratio: float = 1.6
    target_safety_rank: float = 0.75
    shard_id: str = "shard-default"


@dataclass(frozen=True)
class MaskedOutriggerSample:
    """Canonicalized outrigger candidate with padded jack slots masked out."""

    canonical_key: tuple[str, str, str, int]
    incident_id: str
    truck_unit: str
    brigade_id: str
    pad_config_id: str
    shard_id: str
    survey_ts_ms: int
    rule_version: str
    jack_mask: tuple[bool, ...]
    active_jack_count: int
    padded_slot_count: int
    effective_bearing_kpa: float | None
    min_active_bearing_kpa: float | None
    slope_deg: float | None
    wind_moment_knm: float | None
    effective_span_ratio: float | None
    pad_utilization: float | None
    lane_profile: str
    asymmetric_allowed: bool
    counter_moment_ratio: float
    target_safety_rank: float


@dataclass(frozen=True)
class IntakeBatch:
    """Filtered, masked, and canonically ordered batch of reconnaissance samples."""

    samples: tuple[MaskedOutriggerSample, ...]
    window: SurveyWindow | None
    dropped_before_window: int = 0
    dropped_at_or_after_window: int = 0
    dropped_no_active_jacks: int = 0
    total_padded_slots_masked: int = 0
    brigades_seen: tuple[str, ...] = field(default_factory=tuple)

    @property
    def accepted_count(self) -> int:
        return len(self.samples)

    @property
    def dropped_total(self) -> int:
        return (
            self.dropped_before_window
            + self.dropped_at_or_after_window
            + self.dropped_no_active_jacks
        )
