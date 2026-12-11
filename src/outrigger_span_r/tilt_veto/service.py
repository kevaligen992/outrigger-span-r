"""Service implementation for cavity/tilt spike veto and narrow-alley preservation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

from outrigger_span_r.load_normal.contracts import NormalizedSample

from .contracts import VetoBatchResult, VetoDecision, VetoPolicy


def load_veto_policy(limits_path: Path) -> VetoPolicy:
    """Load safety veto policy thresholds from bearing_limits.json."""
    raw = json.loads(limits_path.read_text(encoding="utf-8"))
    overturn = raw.get("overturn_thresholds") or {}
    alley = raw.get("narrow_alley_protection") or {}
    return VetoPolicy(
        cavity_bearing_kpa=float(overturn.get("cavity_bearing_kpa", 22.0)),
        critical_tilt_deg=float(overturn.get("critical_tilt_deg", 8.5)),
        hard_tilt_veto_deg=float(overturn.get("hard_tilt_veto_deg", 11.0)),
        max_wind_moment_knm=float(overturn.get("max_wind_moment_knm", 260.0)),
        sensor_spike_zscore=float(overturn.get("sensor_spike_zscore", 6.5)),
        min_solid_bearing_kpa=float(alley.get("min_solid_bearing_kpa", 120.0)),
        max_allowed_slope_deg=float(alley.get("max_allowed_slope_deg", 4.2)),
        min_counter_moment_ratio=float(alley.get("min_counter_moment_ratio", 1.35)),
        protected_weight_floor=float(alley.get("protected_weight_floor", 0.45)),
    )


class TiltVetoService:
    """Adjudicates overturn hazards, down-weights telemetry spikes, and protects narrow-alley rescues."""

    def __init__(self, policy: VetoPolicy | None = None, shard_quarantine_rate: float = 0.5) -> None:
        self._policy = policy or VetoPolicy()
        self._shard_quarantine_rate = shard_quarantine_rate

    @property
    def policy(self) -> VetoPolicy:
        return self._policy

    def _is_verified_narrow_alley(self, sample: NormalizedSample) -> bool:
        p = self._policy
        if sample.lane_profile != "narrow_alley" or not sample.asymmetric_allowed:
            return False
        if sample.raw_min_bearing_kpa is None or sample.raw_min_bearing_kpa < p.min_solid_bearing_kpa:
            return False
        slope = abs(sample.raw_slope_deg) if sample.raw_slope_deg is not None else 0.0
        return slope <= p.max_allowed_slope_deg and sample.counter_moment_ratio >= p.min_counter_moment_ratio

    def _compute_overturn_risk(self, sample: NormalizedSample) -> float:
        p = self._policy
        slope_term = min(abs(sample.raw_slope_deg) / p.hard_tilt_veto_deg, 1.5) if sample.raw_slope_deg is not None else 0.25
        bearing_term = (
            max(0.0, 1.0 - sample.raw_min_bearing_kpa / max(p.min_solid_bearing_kpa, 1.0))
            if sample.raw_min_bearing_kpa is not None
            else 0.35
        )
        wind_term = (
            min(max(sample.raw_wind_moment_knm, 0.0) / p.max_wind_moment_knm, 1.5)
            if sample.raw_wind_moment_knm is not None
            else 0.20
        )
        return round(min(max(0.45 * slope_term + 0.35 * bearing_term + 0.20 * wind_term, 0.0), 1.0), 6)

    def _build_decision(
        self,
        sample: NormalizedSample,
        status: str,
        weight: float,
        risk: float,
        reason: str,
        preserved: bool = False,
    ) -> VetoDecision:
        return VetoDecision(
            sample.canonical_key, sample.incident_id, sample.truck_unit, sample.pad_config_id,
            sample.shard_id, status, weight, risk, reason, preserved,
        )

    def evaluate_sample(self, sample: NormalizedSample) -> VetoDecision:
        """Purely sample-local safety decision preserving batch/split invariance."""
        p = self._policy
        risk = self._compute_overturn_risk(sample)
        min_bearing = sample.raw_min_bearing_kpa
        slope = abs(sample.raw_slope_deg) if sample.raw_slope_deg is not None else None
        wind = sample.raw_wind_moment_knm

        if min_bearing is not None and min_bearing < p.cavity_bearing_kpa:
            return self._build_decision(sample, "quarantined_veto", 0.0, max(risk, 0.95), "subsurface_cavity_bearing_collapse")
        if slope is not None and slope >= p.hard_tilt_veto_deg:
            return self._build_decision(sample, "quarantined_veto", 0.0, max(risk, 0.96), "hard_tilt_overturn_limit")
        if min_bearing is not None and slope is not None and min_bearing < 48.0 and slope >= p.critical_tilt_deg:
            return self._build_decision(sample, "quarantined_veto", 0.0, max(risk, 0.92), "coupled_cavity_tilt_spike")
        if wind is not None and wind > p.max_wind_moment_knm:
            return self._build_decision(sample, "quarantined_veto", 0.0, max(risk, 0.90), "excessive_wind_overturn_moment")

        max_abs_z = max((abs(val) for val in sample.features), default=0.0)
        missing_factor = p.missing_channel_decay ** sample.missing_count

        if self._is_verified_narrow_alley(sample):
            base_weight = min(1.0, missing_factor)
            if max_abs_z > p.sensor_spike_zscore:
                excess = max_abs_z - p.sensor_spike_zscore
                protected = max(p.protected_weight_floor, base_weight / (1.0 + 0.15 * excess * excess))
            else:
                protected = max(p.protected_weight_floor, base_weight)
            return self._build_decision(
                sample, "protected_narrow_alley", round(protected, 8), risk,
                "asymmetric_narrow_alley_rescue_preserved", preserved=True,
            )

        if max_abs_z > p.sensor_spike_zscore or sample.extreme_clamped:
            excess = max(0.0, max_abs_z - p.sensor_spike_zscore) + (2.0 if sample.extreme_clamped else 0.0)
            attenuated = max(0.02, min(missing_factor / (1.0 + 1.5 * excess * excess), 0.40))
            return self._build_decision(
                sample, "downweighted_spike", round(attenuated, 8), max(risk, 0.65), "telemetry_spike_attenuated"
            )

        if slope is not None and slope >= p.critical_tilt_deg:
            margin = max(0.0, (p.hard_tilt_veto_deg - slope) / max(p.hard_tilt_veto_deg - p.critical_tilt_deg, 1e-6))
            weight = max(0.15, missing_factor * (0.25 + 0.55 * margin))
            return self._build_decision(sample, "downweighted_tilt", round(weight, 8), risk, "elevated_slope_caution")

        weight = round(min(1.0, max(0.25, missing_factor)), 8)
        status = "accepted_partial_telemetry" if sample.missing_count > 0 else "accepted"
        reason = "missing_channel_imputation_penalty" if sample.missing_count > 0 else "within_safe_envelope"
        return self._build_decision(sample, status, weight, risk, reason)

    def evaluate_batch(self, samples: Iterable[NormalizedSample]) -> VetoBatchResult:
        """Evaluate all samples deterministically and flag high-anomaly shards."""
        ordered = sorted(samples, key=lambda item: item.canonical_key)
        decisions = tuple(self.evaluate_sample(sample) for sample in ordered)
        shard_totals: dict[str, int] = {}
        shard_bad: dict[str, int] = {}
        vetoed = downweighted = protected = 0

        for dec in decisions:
            shard_totals[dec.shard_id] = shard_totals.get(dec.shard_id, 0) + 1
            if dec.is_vetoed:
                vetoed += 1
                shard_bad[dec.shard_id] = shard_bad.get(dec.shard_id, 0) + 1
            elif dec.narrow_alley_preserved:
                protected += 1
            elif dec.status.startswith("downweighted"):
                downweighted += 1
                if dec.effective_weight <= 0.15:
                    shard_bad[dec.shard_id] = shard_bad.get(dec.shard_id, 0) + 1

        rates: list[tuple[str, float]] = []
        quarantined: list[str] = []
        for shard_id in sorted(shard_totals):
            rate = shard_bad.get(shard_id, 0) / shard_totals[shard_id]
            rates.append((shard_id, round(rate, 6)))
            if math.isfinite(rate) and rate >= self._shard_quarantine_rate:
                quarantined.append(shard_id)

        return VetoBatchResult(
            decisions=decisions,
            vetoed_count=vetoed,
            downweighted_count=downweighted,
            protected_narrow_alley_count=protected,
            quarantined_shards=tuple(quarantined),
            shard_veto_rates=tuple(rates),
        )
