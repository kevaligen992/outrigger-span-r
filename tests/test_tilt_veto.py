"""Unit tests for overturn veto, anomaly shard isolation, and narrow-alley preservation."""

from __future__ import annotations

import unittest
from pathlib import Path

from outrigger_span_r.load_normal import NormalizedSample
from outrigger_span_r.tilt_veto import TiltVetoService, VetoPolicy, load_veto_policy


def _norm_sample(
    pad_config_id: str,
    *,
    shard_id: str = "shard-1",
    features: tuple[float, ...] = (0.3, -0.2, 0.1, 0.4, 0.2),
    missing_flags: tuple[bool, ...] = (False, False, False, False, False),
    extreme_clamped: bool = False,
    raw_bearing: float | None = 240.0,
    raw_min_bearing: float | None = 220.0,
    raw_slope: float | None = 1.5,
    raw_wind: float | None = 45.0,
    lane_profile: str = "avenue",
    asymmetric_allowed: bool = False,
    counter_moment_ratio: float = 1.8,
) -> NormalizedSample:
    return NormalizedSample(
        canonical_key=("INC-9", "LADDER-02", pad_config_id, 2000),
        incident_id="INC-9",
        truck_unit="LADDER-02",
        brigade_id="brigade-oldtown",
        pad_config_id=pad_config_id,
        shard_id=shard_id,
        rule_version="fire-span-v2",
        features=features,
        missing_flags=missing_flags,
        extreme_clamped=extreme_clamped,
        raw_bearing_kpa=raw_bearing,
        raw_min_bearing_kpa=raw_min_bearing,
        raw_slope_deg=raw_slope,
        raw_wind_moment_knm=raw_wind,
        lane_profile=lane_profile,
        asymmetric_allowed=asymmetric_allowed,
        counter_moment_ratio=counter_moment_ratio,
        target_safety_rank=0.8,
    )


class TestTiltVeto(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = TiltVetoService(VetoPolicy())

    def test_subsurface_cavity_bearing_collapse_is_hard_vetoed(self) -> None:
        cavity = _norm_sample("CFG-CAVITY", raw_bearing=15.0, raw_min_bearing=12.0, raw_slope=2.0)
        dec = self.svc.evaluate_sample(cavity)
        self.assertTrue(dec.is_vetoed)
        self.assertEqual(dec.effective_weight, 0.0)
        self.assertEqual(dec.reason, "subsurface_cavity_bearing_collapse")

    def test_hard_tilt_and_coupled_collapse_spike_vetoed(self) -> None:
        steep = _norm_sample("CFG-STEEP", raw_slope=11.8)
        coupled = _norm_sample("CFG-COUPLED", raw_min_bearing=38.0, raw_slope=9.0)
        d_steep = self.svc.evaluate_sample(steep)
        d_coupled = self.svc.evaluate_sample(coupled)
        self.assertTrue(d_steep.is_vetoed)
        self.assertEqual(d_steep.reason, "hard_tilt_overturn_limit")
        self.assertTrue(d_coupled.is_vetoed)
        self.assertEqual(d_coupled.reason, "coupled_cavity_tilt_spike")

    def test_narrow_alley_asymmetric_rescue_preserved_despite_outlier_span_zscore(self) -> None:
        alley = _norm_sample(
            "CFG-ALLEY",
            features=(0.5, 0.8, 0.1, -7.8, -6.9),
            raw_bearing=210.0,
            raw_min_bearing=185.0,
            raw_slope=2.8,
            lane_profile="narrow_alley",
            asymmetric_allowed=True,
            counter_moment_ratio=1.55,
        )
        dec = self.svc.evaluate_sample(alley)
        self.assertFalse(dec.is_vetoed)
        self.assertTrue(dec.narrow_alley_preserved)
        self.assertEqual(dec.status, "protected_narrow_alley")
        self.assertGreaterEqual(dec.effective_weight, self.svc.policy.protected_weight_floor)

    def test_unapproved_narrow_alley_or_weak_bearing_not_protected(self) -> None:
        weak_alley = _norm_sample(
            "CFG-ALLEY-WEAK",
            features=(0.0, 0.0, 0.0, -8.5, 0.0),
            raw_min_bearing=85.0,
            lane_profile="narrow_alley",
            asymmetric_allowed=True,
            counter_moment_ratio=1.5,
        )
        dec = self.svc.evaluate_sample(weak_alley)
        self.assertFalse(dec.narrow_alley_preserved)
        self.assertEqual(dec.status, "downweighted_spike")
        self.assertLess(dec.effective_weight, 0.25)

    def test_telemetry_spike_attenuated_and_corrupted_shard_quarantined(self) -> None:
        samples = [
            _norm_sample("CFG-BAD-1", shard_id="shard-poison", raw_min_bearing=10.0),
            _norm_sample("CFG-BAD-2", shard_id="shard-poison", raw_slope=12.5),
            _norm_sample("CFG-OK-1", shard_id="shard-clean", raw_min_bearing=260.0),
            _norm_sample("CFG-OK-2", shard_id="shard-clean", raw_min_bearing=250.0),
        ]
        res = self.svc.evaluate_batch(samples)
        self.assertEqual(res.vetoed_count, 2)
        self.assertEqual(res.quarantined_shards, ("shard-poison",))

    def test_excessive_wind_moment_vetoed(self) -> None:
        gale = _norm_sample("CFG-WIND", raw_wind=295.0)
        dec = self.svc.evaluate_sample(gale)
        self.assertTrue(dec.is_vetoed)
        self.assertEqual(dec.reason, "excessive_wind_overturn_moment")

    def test_load_veto_policy_from_config(self) -> None:
        limits_path = Path(__file__).resolve().parents[1] / "config" / "bearing_limits.json"
        policy = load_veto_policy(limits_path)
        self.assertEqual(policy.cavity_bearing_kpa, 22.0)
        self.assertEqual(policy.protected_weight_floor, 0.45)


if __name__ == "__main__":
    unittest.main()
