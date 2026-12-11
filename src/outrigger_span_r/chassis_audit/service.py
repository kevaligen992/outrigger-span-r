"""Service implementation for ranking reconciliation, five-mode parity, and benchmarks."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Mapping, Sequence

from outrigger_span_r.jack_combiner.service import accumulate_contributions
from outrigger_span_r.load_normal.contracts import NormalizationSpec
from outrigger_span_r.load_normal.service import LoadNormalService
from outrigger_span_r.span_scorer.contracts import RankedSpanCandidate, ScoringProfile
from outrigger_span_r.span_scorer.service import SpanScorerService
from outrigger_span_r.terrain_intake.contracts import JackPadReading, OutriggerCandidate, SurveyWindow
from outrigger_span_r.terrain_intake.service import TerrainIntakeService, slice_micro_batches
from outrigger_span_r.tilt_veto.contracts import VetoPolicy
from outrigger_span_r.tilt_veto.service import TiltVetoService

from .contracts import BenchmarkReport, FiveModeParityReport, ModeSnapshot, ReconciliationReport


def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    return sorted_values[min(len(sorted_values) - 1, max(0, int(math.ceil(fraction * len(sorted_values))) - 1))]


def generate_synthetic_candidates(
    site_count: int, rule_version: str = "fire-span-v2", seed: int = 1422, base_ts_ms: int = 1_710_000_000_000
) -> tuple[OutriggerCandidate, ...]:
    """Generate deterministic firefighting aerial-ladder terrain survey candidates."""
    rng = random.Random(seed)
    brigades = ("brigade-east", "brigade-west", "brigade-harbor", "brigade-oldtown")
    lanes = ("avenue", "courtyard", "narrow_alley", "bridge_deck")
    items: list[OutriggerCandidate] = []
    for idx in range(site_count):
        brigade, lane = brigades[idx % len(brigades)], lanes[idx % len(lanes)]
        is_cavity, is_narrow = (idx % 29 == 7), (lane == "narrow_alley" and idx % 29 != 7)
        base_b = 14.0 if is_cavity else rng.uniform(135.0, 340.0)
        slope = rng.uniform(9.2, 12.4) if is_cavity else rng.uniform(0.3, 3.6)
        ext_l = rng.uniform(2.1, 2.75)
        ext_r = rng.uniform(1.15, 1.45) if is_narrow else rng.uniform(2.1, 2.75)
        slots = [
            JackPadReading("FL", True, base_b + rng.uniform(-6.0, 6.0), ext_l, 0.40),
            JackPadReading("FR", True, base_b + rng.uniform(-6.0, 6.0), ext_r, 0.40),
            JackPadReading("RL", True, base_b + rng.uniform(-6.0, 6.0), ext_l, 0.42),
            JackPadReading("RR", True, base_b + rng.uniform(-6.0, 6.0), ext_r, 0.42),
        ]
        if idx % 5 == 0:
            slots.append(JackPadReading("PAD-EMPTY", False, -999.0, 0.0, 0.0, is_padding=True))
        items.append(
            OutriggerCandidate(
                f"INC-{idx // 4:04d}", f"LADDER-{(idx % 6) + 1:02d}", brigade, f"CFG-{idx:05d}",
                base_ts_ms + idx * 250, rule_version, tuple(slots), slope,
                -9999.0 if idx % 17 == 3 else rng.uniform(18.0, 95.0), 5.4, lane, is_narrow,
                1.55 if is_narrow else 1.80,
                0.05 if is_cavity else (0.78 if is_narrow else rng.uniform(0.55, 0.96)),
                f"shard-{brigade}",
            )
        )
    return tuple(items)


class ChassisAuditService:
    """Performs ranking reconciliation, five-mode numerical parity checks, and benchmarks."""

    def __init__(
        self, norm_specs: Mapping[str, NormalizationSpec] | None = None,
        scoring_profiles: Mapping[str, ScoringProfile] | None = None,
        veto_policy: VetoPolicy | None = None,
    ) -> None:
        self._norm_specs, self._scoring_profiles, self._veto_policy = norm_specs, scoring_profiles, veto_policy

    def reconcile_rankings(self, before: Sequence[RankedSpanCandidate], after: Sequence[RankedSpanCandidate]) -> ReconciliationReport:
        """Compare pre-step and post-step rankings for residual drift and veto integrity."""
        b_map, a_map = {it.pad_config_id: it for it in before}, {it.pad_config_id: it for it in after}
        common = sorted(set(b_map) & set(a_map))
        residuals = [abs(a_map[c].safety_probability - b_map[c].safety_probability) for c in common]
        shifts = [abs(a_map[c].rank_position - b_map[c].rank_position) for c in common]
        concordant = sum(
            1 for i, a in enumerate(common) for b in common[i + 1 :]
            if (b_map[a].rank_position < b_map[b].rank_position) == (a_map[a].rank_position < a_map[b].rank_position)
        )
        total_pairs = len(common) * (len(common) - 1) // 2
        seen_vetoed, veto_ok = False, True
        for item in after:
            if item.vetoed:
                seen_vetoed = True
            elif seen_vetoed:
                veto_ok = False
                break
        top_b, top_a = (before[0].pad_config_id if before else None), (after[0].pad_config_id if after else None)
        return ReconciliationReport(
            len(common), top_b, top_a, top_b != top_a, max(residuals, default=0.0),
            math.fsum(residuals) / len(residuals) if residuals else 0.0, max(shifts, default=0),
            round(concordant / total_pairs if total_pairs > 0 else 1.0, 6), veto_ok,
        )

    def _run_mode(
        self, mode_name: str, candidates: Sequence[OutriggerCandidate], rule_version: str,
        micro_batch_size: int, window: SurveyWindow | None = None, seed: int = 42,
    ) -> ModeSnapshot:
        intake, normalizer = TerrainIntakeService(), LoadNormalService(self._norm_specs)
        veto, scorer = TiltVetoService(self._veto_policy), SpanScorerService(self._scoring_profiles, rule_version)
        working = list(candidates)
        if mode_name == "shuffled":
            random.Random(seed).shuffle(working)

        intake_b = intake.ingest(working, window=window)
        norm_b = normalizer.normalize_batch(intake_b.samples, rule_version=rule_version)
        veto_r = veto.evaluate_batch(norm_b.samples)
        d_map = {d.canonical_key: d for d in veto_r.decisions}

        if mode_name == "single":
            for s in norm_b.samples:
                scorer.accumulate_micro_batch((s,), (d_map[s.canonical_key],))
        elif mode_name == "micro_batch":
            n_map = {s.canonical_key: s for s in norm_b.samples}
            for chunk in slice_micro_batches(intake_b.samples, micro_batch_size):
                scorer.accumulate_micro_batch(tuple(n_map[m.canonical_key] for m in chunk), tuple(d_map[m.canonical_key] for m in chunk))
        elif mode_name == "sharded_merge":
            by_shard: dict[str, list] = {}
            for s in norm_b.samples:
                by_shard.setdefault(s.shard_id, []).append(s)
            for sid in reversed(sorted(by_shard)):
                s_list = tuple(by_shard[sid])
                contribs = scorer.build_contributions(s_list, tuple(d_map[s.canonical_key] for s in s_list))
                scorer.merge_external_accumulator(accumulate_contributions(contribs, rule_version, len(scorer.state.weights)))
        else:
            scorer.accumulate_micro_batch(norm_b.samples, veto_r.decisions)

        outcome = scorer.apply_accumulated_step()
        ranked = scorer.rank_candidates(norm_b.samples, veto_r.decisions)
        return ModeSnapshot(
            mode_name, outcome.reduction_report.rational_digest, outcome.updated_weights,
            outcome.reduction_report.mean_gradient, outcome.reduction_report.feature_variances,
            tuple(it.pad_config_id for it in ranked),
        )

    def verify_five_mode_parity(
        self, candidates: Sequence[OutriggerCandidate], rule_version: str = "fire-span-v2",
        micro_batch_size: int = 3, window: SurveyWindow | None = None, seed: int = 42,
    ) -> FiveModeParityReport:
        """Verify bit-exact equivalence across single, micro-batch, full, shuffled, and sharded runs."""
        snaps = tuple(
            self._run_mode(name, candidates, rule_version, micro_batch_size, window, seed)
            for name in ("single", "micro_batch", "full_batch", "shuffled", "sharded_merge")
        )
        base = snaps[0]
        max_w = max((abs(a - b) for s in snaps[1:] for a, b in zip(s.updated_weights, base.updated_weights)), default=0.0)
        max_g = max((abs(a - b) for s in snaps[1:] for a, b in zip(s.mean_gradient, base.mean_gradient)), default=0.0)
        max_v = max((abs(a - b) for s in snaps[1:] for a, b in zip(s.feature_variances, base.feature_variances)), default=0.0)
        return FiveModeParityReport(
            rule_version, len(base.ranked_keys), snaps, max_w, max_g, max_v,
            all(s.rational_digest == base.rational_digest for s in snaps[1:]),
            all(s.ranked_keys == base.ranked_keys for s in snaps[1:]),
        )

    def run_throughput_benchmark(
        self, site_count: int = 600, batch_size: int = 32, rule_version: str = "fire-span-v2", seed: int = 1422
    ) -> BenchmarkReport:
        """Measure O(N) end-to-end throughput, P50/P95 latency, and peak tracemalloc KB."""
        if site_count <= 0 or batch_size <= 0:
            raise ValueError("site_count and batch_size must be positive")
        cands = generate_synthetic_candidates(site_count, rule_version=rule_version, seed=seed)
        intake, norm = TerrainIntakeService(), LoadNormalService(self._norm_specs)
        veto, scorer = TiltVetoService(self._veto_policy), SpanScorerService(self._scoring_profiles, rule_version)
        latencies: list[float] = []
        vetoed_n = alley_n = 0
        was_tracing = tracemalloc.is_tracing()
        tracemalloc.reset_peak() if was_tracing else tracemalloc.start()

        t0 = time.perf_counter()
        for start in range(0, len(cands), batch_size):
            b0 = time.perf_counter()
            ib = intake.ingest(cands[start : start + batch_size])
            nb = norm.normalize_batch(ib.samples, rule_version=rule_version)
            vr = veto.evaluate_batch(nb.samples)
            scorer.accumulate_micro_batch(nb.samples, vr.decisions)
            scorer.apply_accumulated_step()
            scorer.rank_candidates(nb.samples, vr.decisions)
            latencies.append((time.perf_counter() - b0) * 1000.0)
            vetoed_n += vr.vetoed_count
            alley_n += vr.protected_narrow_alley_count

        total_ms = max((time.perf_counter() - t0) * 1000.0, 1e-6)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        latencies.sort()
        return BenchmarkReport(
            site_count, batch_size, len(latencies), round(total_ms, 3),
            round(_percentile(latencies, 0.50), 3), round(_percentile(latencies, 0.95), 3),
            round(site_count / (total_ms / 1000.0), 2), round(peak_bytes / 1024.0, 2), vetoed_n, alley_n,
        )
