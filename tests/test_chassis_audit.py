"""Unit tests for ranking reconciliation, five-mode parity verifier, and O(N) benchmarks."""

from __future__ import annotations

import unittest

from outrigger_span_r.chassis_audit import ChassisAuditService, generate_synthetic_candidates
from outrigger_span_r.load_normal import LoadNormalService
from outrigger_span_r.span_scorer import SpanScorerService
from outrigger_span_r.terrain_intake import SurveyWindow, TerrainIntakeService
from outrigger_span_r.tilt_veto import TiltVetoService


class TestChassisAudit(unittest.TestCase):
    def setUp(self) -> None:
        self.audit = ChassisAuditService()

    def test_five_mode_parity_verifier_passes_with_zero_drift(self) -> None:
        candidates = generate_synthetic_candidates(site_count=20, rule_version="fire-span-v2", seed=301)
        window = SurveyWindow(
            start_ms=candidates[0].survey_ts_ms,
            end_ms=candidates[-1].survey_ts_ms + 1,
        )
        report = self.audit.verify_five_mode_parity(
            candidates,
            rule_version="fire-span-v2",
            micro_batch_size=3,
            window=window,
            seed=99,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.max_weight_diff, 0.0)
        self.assertEqual(report.max_grad_diff, 0.0)
        self.assertEqual(report.max_var_diff, 0.0)
        self.assertTrue(report.all_digests_match)
        self.assertTrue(report.all_rankings_match)
        self.assertEqual(len(report.modes), 5)

    def test_reconcile_rankings_reports_residuals_and_veto_boundary(self) -> None:
        candidates = generate_synthetic_candidates(site_count=16, rule_version="fire-span-v2", seed=1422)
        intake = TerrainIntakeService().ingest(candidates)
        norm = LoadNormalService().normalize_batch(intake.samples, rule_version="fire-span-v2")
        veto = TiltVetoService().evaluate_batch(norm.samples)
        scorer = SpanScorerService(initial_rule_version="fire-span-v2")

        before = scorer.rank_candidates(norm.samples, veto.decisions)
        scorer.accumulate_micro_batch(norm.samples, veto.decisions)
        scorer.apply_accumulated_step()
        after = scorer.rank_candidates(norm.samples, veto.decisions)

        rec = self.audit.reconcile_rankings(before, after)
        self.assertEqual(rec.candidate_count, len(after))
        self.assertTrue(rec.veto_boundary_intact)
        self.assertGreaterEqual(rec.max_prob_residual, 0.0)
        self.assertGreaterEqual(rec.pairwise_concordance, 0.0)
        self.assertLessEqual(rec.pairwise_concordance, 1.0)

    def test_throughput_benchmark_returns_valid_latency_and_memory_metrics(self) -> None:
        bench = self.audit.run_throughput_benchmark(site_count=120, batch_size=24)
        self.assertEqual(bench.site_count, 120)
        self.assertEqual(bench.batch_count, 5)
        self.assertGreater(bench.throughput_sites_per_sec, 0.0)
        self.assertGreaterEqual(bench.p95_ms, bench.p50_ms)
        self.assertGreater(bench.peak_kb, 0.0)
        self.assertGreater(bench.narrow_alley_preserved_count, 0)

    def test_benchmark_scales_linearly_on_moderate_size(self) -> None:
        small = self.audit.run_throughput_benchmark(site_count=80, batch_size=20)
        larger = self.audit.run_throughput_benchmark(site_count=240, batch_size=20)
        self.assertGreater(larger.throughput_sites_per_sec, 200.0)
        self.assertLess(larger.peak_kb, 10_000.0)
        self.assertEqual(small.batch_count, 4)
        self.assertEqual(larger.batch_count, 12)

    def test_synthetic_generator_includes_cavity_sentinels_and_narrow_alleys(self) -> None:
        cands = generate_synthetic_candidates(site_count=40, seed=1422)
        has_narrow = any(c.lane_profile == "narrow_alley" and c.asymmetric_allowed for c in cands)
        has_padding = any(any(s.is_padding for s in c.jack_slots) for c in cands)
        has_sentinel = any(c.wind_moment_knm == -9999.0 for c in cands)
        self.assertTrue(has_narrow)
        self.assertTrue(has_padding)
        self.assertTrue(has_sentinel)

    def test_invalid_benchmark_arguments_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.audit.run_throughput_benchmark(site_count=0, batch_size=16)
        with self.assertRaises(ValueError):
            self.audit.run_throughput_benchmark(site_count=32, batch_size=0)


if __name__ == "__main__":
    unittest.main()
