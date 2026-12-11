"""Service implementation for terrain reconnaissance windowing, masking, and slicing."""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

from .contracts import (
    IntakeBatch,
    JackPadReading,
    MaskedOutriggerSample,
    OutriggerCandidate,
    SurveyWindow,
)

DEFAULT_SENTINELS = frozenset((-999.0, -9999.0, -99999.0))


def canonical_sample_key(candidate: OutriggerCandidate) -> tuple[str, str, str, int]:
    """Build deterministic ordering key independent of arrival sequence."""
    return (candidate.incident_id, candidate.truck_unit, candidate.pad_config_id, int(candidate.survey_ts_ms))


def _is_valid_bearing(value: float | None) -> bool:
    return value is not None and math.isfinite(value) and value not in DEFAULT_SENTINELS


def candidate_from_dict(payload: dict[str, Any]) -> OutriggerCandidate:
    """Parse a JSON dictionary into a validated OutriggerCandidate."""
    slots: list[JackPadReading] = []
    for idx, item in enumerate(payload.get("jack_slots") or []):
        if item is None:
            slots.append(JackPadReading(f"pad-empty-{idx}", False, None, 0.0, 0.0, True))
            continue
        bearing_raw = item.get("bearing_kpa")
        slots.append(
            JackPadReading(
                slot_id=str(item.get("slot_id", f"J{idx + 1}")),
                active=bool(item.get("active", True)),
                bearing_kpa=None if bearing_raw is None else float(bearing_raw),
                extension_m=float(item.get("extension_m", 0.0)),
                pad_area_m2=float(item.get("pad_area_m2", 0.36)),
                is_padding=bool(item.get("is_padding", False)),
            )
        )
    slope_raw = payload.get("slope_deg")
    wind_raw = payload.get("wind_moment_knm")
    return OutriggerCandidate(
        incident_id=str(payload["incident_id"]),
        truck_unit=str(payload["truck_unit"]),
        brigade_id=str(payload.get("brigade_id", "brigade-01")),
        pad_config_id=str(payload["pad_config_id"]),
        survey_ts_ms=int(payload["survey_ts_ms"]),
        rule_version=str(payload.get("rule_version", "fire-span-v2")),
        jack_slots=tuple(slots),
        slope_deg=None if slope_raw is None else float(slope_raw),
        wind_moment_knm=None if wind_raw is None else float(wind_raw),
        nominal_span_m=float(payload.get("nominal_span_m", 5.2)),
        lane_profile=str(payload.get("lane_profile", "avenue")),
        asymmetric_allowed=bool(payload.get("asymmetric_allowed", False)),
        counter_moment_ratio=float(payload.get("counter_moment_ratio", 1.6)),
        target_safety_rank=float(payload.get("target_safety_rank", 0.75)),
        shard_id=str(payload.get("shard_id", "shard-default")),
    )


def slice_micro_batches(
    samples: Sequence[MaskedOutriggerSample], batch_size: int
) -> tuple[tuple[MaskedOutriggerSample, ...], ...]:
    """Partition canonically ordered samples into deterministic micro-batches."""
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    ordered = sorted(samples, key=lambda item: item.canonical_key)
    return tuple(tuple(ordered[i : i + batch_size]) for i in range(0, len(ordered), batch_size))


class TerrainIntakeService:
    """Applies half-open survey window clipping, jack-slot masking, and canonical ordering."""

    def __init__(self, reference_pad_area_m2: float = 0.40) -> None:
        if reference_pad_area_m2 <= 0.0:
            raise ValueError("reference_pad_area_m2 must be positive")
        self._reference_pad_area_m2 = reference_pad_area_m2

    def mask_candidate(self, candidate: OutriggerCandidate) -> MaskedOutriggerSample | None:
        """Strip padded/inactive jack slots and compute active hydraulic geometry metrics."""
        mask = tuple(slot.is_usable() for slot in candidate.jack_slots)
        active_sorted = sorted((s for s, keep in zip(candidate.jack_slots, mask) if keep), key=lambda s: s.slot_id)
        if not active_sorted:
            return None

        valid_bearings = [float(s.bearing_kpa) for s in active_sorted if _is_valid_bearing(s.bearing_kpa)]
        if valid_bearings:
            eff_bearing: float | None = math.fsum(valid_bearings) / len(valid_bearings)
            min_bearing: float | None = min(valid_bearings)
        else:
            raw_bearings = [s.bearing_kpa for s in active_sorted if s.bearing_kpa is not None]
            eff_bearing = raw_bearings[0] if raw_bearings else None
            min_bearing = eff_bearing

        active_ext = [max(0.0, s.extension_m) for s in active_sorted]
        if candidate.nominal_span_m > 0.0 and math.isfinite(candidate.nominal_span_m):
            span_ratio: float | None = (2.0 * math.fsum(active_ext) / len(active_ext)) / candidate.nominal_span_m
        else:
            span_ratio = None

        usable_areas = [min(max(s.pad_area_m2, 0.0) / self._reference_pad_area_m2, 2.0) for s in active_sorted]
        pad_util = math.fsum(usable_areas) / len(usable_areas)

        return MaskedOutriggerSample(
            canonical_key=canonical_sample_key(candidate),
            incident_id=candidate.incident_id,
            truck_unit=candidate.truck_unit,
            brigade_id=candidate.brigade_id,
            pad_config_id=candidate.pad_config_id,
            shard_id=candidate.shard_id,
            survey_ts_ms=candidate.survey_ts_ms,
            rule_version=candidate.rule_version,
            jack_mask=mask,
            active_jack_count=len(active_sorted),
            padded_slot_count=len(candidate.jack_slots) - len(active_sorted),
            effective_bearing_kpa=eff_bearing,
            min_active_bearing_kpa=min_bearing,
            slope_deg=candidate.slope_deg,
            wind_moment_knm=candidate.wind_moment_knm,
            effective_span_ratio=span_ratio,
            pad_utilization=pad_util,
            lane_profile=candidate.lane_profile,
            asymmetric_allowed=candidate.asymmetric_allowed,
            counter_moment_ratio=candidate.counter_moment_ratio,
            target_safety_rank=candidate.target_safety_rank,
        )

    def ingest(
        self, candidates: Iterable[OutriggerCandidate], window: SurveyWindow | None = None
    ) -> IntakeBatch:
        """Filter candidates by strict half-open window, mask padded slots, and sort canonically."""
        accepted: list[MaskedOutriggerSample] = []
        dropped_before = dropped_after = dropped_empty = padded_total = 0
        brigades: set[str] = set()

        for candidate in candidates:
            if window is not None:
                if candidate.survey_ts_ms < window.start_ms:
                    dropped_before += 1
                    continue
                if candidate.survey_ts_ms >= window.end_ms:
                    dropped_after += 1
                    continue
            masked = self.mask_candidate(candidate)
            if masked is None:
                dropped_empty += 1
                continue
            accepted.append(masked)
            padded_total += masked.padded_slot_count
            brigades.add(masked.brigade_id)

        accepted.sort(key=lambda item: item.canonical_key)
        return IntakeBatch(
            samples=tuple(accepted),
            window=window,
            dropped_before_window=dropped_before,
            dropped_at_or_after_window=dropped_after,
            dropped_no_active_jacks=dropped_empty,
            total_padded_slots_masked=padded_total,
            brigades_seen=tuple(sorted(brigades)),
        )
