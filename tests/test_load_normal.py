"""Unit tests for versioned load normalization, sentinel isolation, and extreme scales."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

from outrigger_span_r.load_normal import (
    LoadNormalService,
    NormalizationSpec,
    load_normalization_specs,
)
from outrigger_span_r.terrain_intake import MaskedOutriggerSample


def _sample(
    pad_config_id: str = "CFG-1",
    rule_version: str = "fire-span-v2",
    bearing: float | None = 240.0,
    slope: float | None = 2.0,
    wind: float | None = 55.0,
    span_ratio: float | None = 0.88,
    pad_util: float | None = 0.82,
) -> MaskedOutriggerSample:
    return MaskedOutriggerSample(
        canonical_key=("INC-1", "LADDER-01", pad_config_id, 1000),
        incident_id="INC-1",
        truck_unit="LADDER-01",
        brigade_id="brigade-east",
        pad_config_id=pad_config_id,
        shard_id="shard-east",
        survey_ts_ms=1000,
        rule_version=rule_version,
        jack_mask=(True, True, True, True),
        active_jack_count=4,
        padded_slot_count=0,
        effective_bearing_kpa=bearing,
        min_active_bearing_kpa=bearing,
        slope_deg=slope,
        wind_moment_knm=wind,
        effective_span_ratio=span_ratio,
        pad_utilization=pad_util,
        lane_profile="avenue",
        asymmetric_allowed=False,
        counter_moment_ratio=1.8,
        target_safety_rank=0.8,
    )


class TestLoadNormal(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = LoadNormalService()

    def test_sentinel_values_and_nan_isolated_before_scaling(self) -> None:
        s = _sample(bearing=-999.0, slope=-9999.0, wind=float("nan"), span_ratio=None)
        norm, miss_count, _ = self.svc.normalize_sample(s)
        self.assertEqual(miss_count, 4)
        self.assertEqual(norm.missing_flags, (True, True, True, True, False))
        self.assertEqual(norm.features[:4], (0.0, 0.0, 0.0, 0.0))
        self.assertIsNone(norm.raw_bearing_kpa)
        self.assertIsNone(norm.raw_slope_deg)
        self.assertIsNone(norm.raw_wind_moment_knm)

    def test_extreme_large_and_tiny_scales_remain_finite(self) -> None:
        s_huge = _sample(bearing=1e120, slope=-1e120, wind=1e-120, span_ratio=1e-120)
        norm, miss_count, _ = self.svc.normalize_sample(s_huge)
        self.assertEqual(miss_count, 0)
        self.assertTrue(norm.extreme_clamped)
        for val in norm.features:
            self.assertTrue(math.isfinite(val))
            self.assertLessEqual(abs(val), 12.0)
        self.assertGreater(norm.features[0], 0.0)
        self.assertLess(norm.features[1], 0.0)

    def test_zero_variance_scale_protection_prevents_division_by_zero(self) -> None:
        zv_spec = NormalizationSpec(
            rule_version="zv-test",
            baselines=(200.0, 2.0, 50.0, 0.8, 0.8),
            scales=(0.0, 0.0, 1e-12, 0.2, 0.1),
        )
        self.svc.register_spec(zv_spec)
        batch = self.svc.normalize_batch(
            [_sample(rule_version="zv-test", bearing=200.0, slope=2.0, wind=50.0)],
            rule_version="zv-test",
        )
        self.assertEqual(batch.samples[0].features[:3], (0.0, 0.0, 0.0))
        self.assertEqual(
            batch.zero_variance_guarded,
            ("bearing_kpa", "slope_deg", "wind_moment_knm"),
        )

    def test_versioned_profiles_produce_distinct_standardized_values(self) -> None:
        s = _sample(bearing=220.0, slope=2.4, wind=48.0, span_ratio=0.85, pad_util=0.78)
        n_v1, _, _ = self.svc.normalize_sample(s, rule_version="fire-span-v1")
        n_v2, _, _ = self.svc.normalize_sample(s, rule_version="fire-span-v2")
        self.assertEqual(n_v1.features, (0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertNotEqual(n_v1.features, n_v2.features)

    def test_strict_version_mismatch_rejection_in_batch(self) -> None:
        mixed = [_sample("CFG-1", rule_version="fire-span-v1")]
        with self.assertRaises(ValueError):
            self.svc.normalize_batch(mixed, rule_version="fire-span-v2", require_matching_version=True)

    def test_unknown_rule_version_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            self.svc.get_spec("fire-span-unknown")

    def test_load_specs_from_repository_config_json(self) -> None:
        cfg_dir = Path(__file__).resolve().parents[1] / "config"
        specs = load_normalization_specs(
            cfg_dir / "span_profiles.json",
            cfg_dir / "bearing_limits.json",
        )
        self.assertIn("fire-span-v1", specs)
        self.assertIn("fire-span-v2", specs)
        self.assertIn(-9999.0, specs["fire-span-v2"].sentinel_values)


if __name__ == "__main__":
    unittest.main()
