"""Service implementation for versioned load normalization and sentinel isolation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Mapping

from outrigger_span_r.terrain_intake.contracts import MaskedOutriggerSample

from .contracts import FEATURE_NAMES, NormalizationSpec, NormalizedBatch, NormalizedSample

DEFAULT_SPECS: dict[str, NormalizationSpec] = {
    "fire-span-v1": NormalizationSpec("fire-span-v1", (220.0, 2.4, 48.0, 0.85, 0.78), (90.0, 2.2, 32.0, 0.22, 0.18)),
    "fire-span-v2": NormalizationSpec("fire-span-v2", (240.0, 2.0, 55.0, 0.88, 0.82), (95.0, 2.0, 35.0, 0.20, 0.16)),
}


def load_normalization_specs(
    profiles_path: Path, limits_path: Path | None = None
) -> dict[str, NormalizationSpec]:
    """Load rule-versioned normalization specs from repository config JSON files."""
    profiles_raw = json.loads(profiles_path.read_text(encoding="utf-8"))
    sentinels = frozenset((-999.0, -9999.0, -99999.0))
    min_floor, extreme_ceiling = 1e-6, 1e12
    if limits_path is not None and limits_path.is_file():
        limits_raw = json.loads(limits_path.read_text(encoding="utf-8"))
        sentinels = frozenset(float(v) for v in limits_raw.get("sentinel_values", sentinels))
        min_floor = float(limits_raw.get("min_scale_floor", min_floor))
        extreme_ceiling = float(limits_raw.get("extreme_abs_ceiling", extreme_ceiling))

    specs: dict[str, NormalizationSpec] = {}
    for version, entry in (profiles_raw.get("profiles") or {}).items():
        base_map, scale_map = entry["feature_baselines"], entry["feature_scales"]
        specs[version] = NormalizationSpec(
            rule_version=version,
            baselines=tuple(float(base_map[name]) for name in FEATURE_NAMES),
            scales=tuple(float(scale_map[name]) for name in FEATURE_NAMES),
            sentinel_values=sentinels,
            min_scale_floor=min_floor,
            extreme_abs_ceiling=extreme_ceiling,
        )
    return specs


class LoadNormalService:
    """Transforms masked terrain samples into bounded, sentinel-free feature vectors."""

    def __init__(self, specs: Mapping[str, NormalizationSpec] | None = None) -> None:
        self._specs: dict[str, NormalizationSpec] = dict(specs or DEFAULT_SPECS)

    def register_spec(self, spec: NormalizationSpec) -> None:
        self._specs[spec.rule_version] = spec

    def get_spec(self, rule_version: str) -> NormalizationSpec:
        if rule_version not in self._specs:
            raise KeyError(f"Unknown normalization rule_version: {rule_version}")
        return self._specs[rule_version]

    def _is_missing_or_sentinel(self, value: float | None, spec: NormalizationSpec) -> bool:
        return value is None or not math.isfinite(value) or value in spec.sentinel_values

    def _scale_channel(
        self, raw_value: float | None, baseline: float, raw_scale: float, spec: NormalizationSpec
    ) -> tuple[float, bool, bool, bool]:
        """Return (scaled_value, was_missing, was_extreme_clamped, was_zero_var_guarded)."""
        if self._is_missing_or_sentinel(raw_value, spec):
            return 0.0, True, False, False

        assert raw_value is not None
        safe_scale = abs(raw_scale)
        zero_guarded = not math.isfinite(safe_scale) or safe_scale < spec.min_scale_floor
        if zero_guarded:
            safe_scale = spec.min_scale_floor

        abs_val = abs(raw_value)
        if abs_val > spec.extreme_abs_ceiling:
            compressed_z = math.copysign(min(spec.z_clip_bound, 4.0 + 0.06 * math.log10(abs_val)), raw_value)
            return compressed_z, False, True, zero_guarded

        clamped = 0.0 < abs_val < 1e-30
        scaled = (raw_value - baseline) / safe_scale
        if not math.isfinite(scaled):
            scaled, clamped = math.copysign(spec.z_clip_bound, raw_value - baseline), True
        elif abs(scaled) > spec.z_clip_bound:
            scaled, clamped = math.copysign(spec.z_clip_bound, scaled), True
        return float(scaled), False, clamped, zero_guarded

    def normalize_sample(
        self, sample: MaskedOutriggerSample, rule_version: str | None = None
    ) -> tuple[NormalizedSample, int, tuple[str, ...]]:
        """Normalize a single masked sample under its locked safety rule version."""
        version = rule_version or sample.rule_version
        spec = self.get_spec(version)
        raw_vector = (
            sample.effective_bearing_kpa,
            sample.slope_deg,
            sample.wind_moment_knm,
            sample.effective_span_ratio,
            sample.pad_utilization,
        )

        scaled_vals: list[float] = []
        missing_flags: list[bool] = []
        any_clamped = False
        zero_guarded_names: list[str] = []
        for idx, raw_val in enumerate(raw_vector):
            val, is_miss, is_clamp, is_zv = self._scale_channel(
                raw_val, spec.baselines[idx], spec.scales[idx], spec
            )
            scaled_vals.append(val)
            missing_flags.append(is_miss)
            any_clamped = any_clamped or is_clamp
            if is_zv:
                zero_guarded_names.append(FEATURE_NAMES[idx])

        def _clean(v: float | None) -> float | None:
            return None if self._is_missing_or_sentinel(v, spec) else v

        normalized = NormalizedSample(
            canonical_key=sample.canonical_key,
            incident_id=sample.incident_id,
            truck_unit=sample.truck_unit,
            brigade_id=sample.brigade_id,
            pad_config_id=sample.pad_config_id,
            shard_id=sample.shard_id,
            rule_version=version,
            features=tuple(scaled_vals),
            missing_flags=tuple(missing_flags),
            extreme_clamped=any_clamped,
            raw_bearing_kpa=_clean(sample.effective_bearing_kpa),
            raw_min_bearing_kpa=_clean(sample.min_active_bearing_kpa),
            raw_slope_deg=_clean(sample.slope_deg),
            raw_wind_moment_knm=_clean(sample.wind_moment_knm),
            lane_profile=sample.lane_profile,
            asymmetric_allowed=sample.asymmetric_allowed,
            counter_moment_ratio=sample.counter_moment_ratio,
            target_safety_rank=sample.target_safety_rank,
        )
        return normalized, sum(1 for m in missing_flags if m), tuple(zero_guarded_names)

    def normalize_batch(
        self,
        samples: Iterable[MaskedOutriggerSample],
        rule_version: str,
        require_matching_version: bool = False,
    ) -> NormalizedBatch:
        """Normalize a batch of masked samples with zero-variance protection."""
        self.get_spec(rule_version)
        output: list[NormalizedSample] = []
        sentinels_total = clamped_total = 0
        guarded_set: set[str] = set()

        for sample in sorted(samples, key=lambda item: item.canonical_key):
            if require_matching_version and sample.rule_version != rule_version:
                raise ValueError(f"Rule version mismatch: {sample.rule_version} != {rule_version}")
            norm, miss_cnt, guarded = self.normalize_sample(sample, rule_version=rule_version)
            output.append(norm)
            sentinels_total += miss_cnt
            clamped_total += 1 if norm.extreme_clamped else 0
            guarded_set.update(guarded)

        return NormalizedBatch(
            rule_version=rule_version,
            samples=tuple(output),
            sentinel_replacements=sentinels_total,
            extreme_clamped_count=clamped_total,
            zero_variance_guarded=tuple(sorted(guarded_set)),
        )
