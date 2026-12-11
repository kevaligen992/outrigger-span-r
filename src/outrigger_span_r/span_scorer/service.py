"""Service implementation for rule-locked gradient accumulation, clipping, and ranking."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Mapping, Sequence

from outrigger_span_r.jack_combiner.contracts import GradContribution, ShardAccumulator
from outrigger_span_r.jack_combiner.service import accumulate_contributions, finalize_accumulator, merge_accumulators
from outrigger_span_r.load_normal.contracts import NormalizedSample
from outrigger_span_r.tilt_veto.contracts import VetoDecision

from .contracts import RankedSpanCandidate, RuleVersionMismatchError, ScoringProfile, SpanModelState, StepOutcome

DEFAULT_SCORING_PROFILES: dict[str, ScoringProfile] = {
    "fire-span-v1": ScoringProfile("fire-span-v1", 0.08, 0.002, 4.0, (0.35, -0.40, -0.25, 0.45, 0.20)),
    "fire-span-v2": ScoringProfile("fire-span-v2", 0.065, 0.0025, 3.5, (0.42, -0.48, -0.30, 0.50, 0.26)),
}


def load_scoring_profiles(profiles_path: Path) -> dict[str, ScoringProfile]:
    """Load safety rule scoring profiles from span_profiles.json."""
    raw = json.loads(profiles_path.read_text(encoding="utf-8"))
    return {
        ver: ScoringProfile(
            ver, float(e["learning_rate"]), float(e["l2_penalty"]), float(e["grad_clip_norm"]),
            tuple(float(w) for w in e["initial_weights"]),
        )
        for ver, e in (raw.get("profiles") or {}).items()
    }


def stable_sigmoid(logit: float) -> float:
    """Overflow-safe logistic probability across arbitrarily large positive or negative logits."""
    if not math.isfinite(logit):
        return 1.0 if logit > 0 else 0.0
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(logit, 700.0)))
    z = math.exp(max(logit, -700.0))
    return z / (1.0 + z)


def _stable_binary_loss(logit: float, target: float) -> float:
    t = min(max(target, 0.0), 1.0)
    if logit >= 0.0:
        return logit - logit * t + math.log1p(math.exp(-min(logit, 700.0)))
    return -logit * t + math.log1p(math.exp(max(logit, -700.0)))


def _dot(weights: Sequence[float], features: Sequence[float]) -> float:
    return math.fsum(w * x for w, x in zip(weights, features))


def _l2_norm(vector: Sequence[float]) -> float:
    max_abs = max((abs(v) for v in vector), default=0.0)
    return 0.0 if max_abs == 0.0 else max_abs * math.sqrt(math.fsum((v / max_abs) ** 2 for v in vector))


class SpanScorerService:
    """Rule-generation-locked micro-batch ranker with exact gradient accumulation."""

    def __init__(self, profiles: Mapping[str, ScoringProfile] | None = None, initial_rule_version: str = "fire-span-v2") -> None:
        self._profiles = dict(profiles or DEFAULT_SCORING_PROFILES)
        if initial_rule_version not in self._profiles:
            raise KeyError(f"Unknown initial_rule_version: {initial_rule_version}")
        p = self._profiles[initial_rule_version]
        self._state = SpanModelState(initial_rule_version, 1, 0, p.initial_weights, ShardAccumulator.empty(initial_rule_version, len(p.initial_weights)))
        self._flushed_on_switch = 0

    @property
    def state(self) -> SpanModelState:
        return self._state

    @property
    def flushed_on_switch(self) -> int:
        return self._flushed_on_switch

    def register_profile(self, profile: ScoringProfile) -> None:
        self._profiles[profile.rule_version] = profile

    @property
    def profiles(self) -> dict[str, ScoringProfile]:
        """Immutable copy of the registered safety-rule scoring profiles."""
        return dict(self._profiles)

    def active_profile(self) -> ScoringProfile:
        return self._profiles[self._state.rule_version]

    def restore_state(self, rule_version: str, weights: Sequence[float], revision: int, step_count: int = 0) -> SpanModelState:
        """Restore checkpoint weights and zero out any stale pending gradients."""
        if rule_version not in self._profiles:
            raise KeyError(f"Unknown rule_version: {rule_version}")
        p = self._profiles[rule_version]
        if len(weights) != len(p.initial_weights):
            raise ValueError("Restored weight vector length mismatch")
        self._state = SpanModelState(rule_version, int(revision), int(step_count), tuple(float(w) for w in weights), ShardAccumulator.empty(rule_version, len(p.initial_weights)))
        return self._state

    def switch_rule_version(self, new_rule_version: str, weights: Sequence[float] | None = None, revision: int | None = None) -> SpanModelState:
        """Switch safety rule generation and forcibly zero pending micro-batch buffers."""
        if new_rule_version not in self._profiles:
            raise KeyError(f"Unknown rule_version: {new_rule_version}")
        self._flushed_on_switch += self._state.pending_accumulator.sample_count
        p = self._profiles[new_rule_version]
        next_w = tuple(float(w) for w in weights) if weights is not None else p.initial_weights
        next_rev = int(revision) if revision is not None else self._state.revision + 1
        self._state = SpanModelState(new_rule_version, next_rev, 0, next_w, ShardAccumulator.empty(new_rule_version, len(next_w)))
        return self._state

    def build_contributions(self, samples: Sequence[NormalizedSample], decisions: Sequence[VetoDecision]) -> tuple[GradContribution, ...]:
        """Compute deterministic per-sample ranking gradients against frozen step weights."""
        d_map = {d.canonical_key: d for d in decisions}
        ver, weights = self._state.rule_version, self._state.weights
        contribs: list[GradContribution] = []
        for s in sorted(samples, key=lambda item: item.canonical_key):
            if s.rule_version != ver:
                raise RuleVersionMismatchError(f"Sample rule_version {s.rule_version} != active {ver}")
            eff_w = d_map[s.canonical_key].effective_weight if s.canonical_key in d_map else 1.0
            logit = _dot(weights, s.features)
            target = min(max(s.target_safety_rank, 0.0), 1.0)
            err = stable_sigmoid(logit) - target
            contribs.append(GradContribution(s.canonical_key, s.shard_id, ver, eff_w, s.features, tuple(err * f for f in s.features), _stable_binary_loss(logit, target)))
        return tuple(contribs)

    def accumulate_micro_batch(self, samples: Sequence[NormalizedSample], decisions: Sequence[VetoDecision]) -> ShardAccumulator:
        """Accumulate a micro-batch into the rule-locked exact rational buffer."""
        part = accumulate_contributions(self.build_contributions(samples, decisions), self._state.rule_version, len(self._state.weights))
        merged = merge_accumulators(self._state.pending_accumulator, part)
        self._state = SpanModelState(self._state.rule_version, self._state.revision, self._state.step_count, self._state.weights, merged)
        return merged

    def merge_external_accumulator(self, shard_acc: ShardAccumulator) -> ShardAccumulator:
        """Merge a pre-reduced brigade shard accumulator after verifying rule lock."""
        if shard_acc.rule_version != self._state.rule_version:
            raise RuleVersionMismatchError(f"Shard accumulator version {shard_acc.rule_version} != active {self._state.rule_version}")
        merged = merge_accumulators(self._state.pending_accumulator, shard_acc)
        self._state = SpanModelState(self._state.rule_version, self._state.revision, self._state.step_count, self._state.weights, merged)
        return merged

    def apply_accumulated_step(self) -> StepOutcome:
        """Finalize accumulated gradients, apply L2 penalty and norm clip, and step weights."""
        p = self.active_profile()
        report = finalize_accumulator(self._state.pending_accumulator)
        prev_w, prev_rev = self._state.weights, self._state.revision
        cleared = ShardAccumulator.empty(self._state.rule_version, len(prev_w))
        if report.active_count == 0 or report.weight_total <= 0.0:
            self._state = SpanModelState(self._state.rule_version, prev_rev, self._state.step_count, prev_w, cleared)
            return StepOutcome(self._state.rule_version, prev_rev, prev_rev, prev_w, prev_w, 0.0, 0.0, False, report)

        reg_g = tuple(g + p.l2_penalty * w for g, w in zip(report.mean_gradient, prev_w))
        raw_norm = _l2_norm(reg_g)
        clipped = raw_norm > p.grad_clip_norm
        scale = (p.grad_clip_norm / raw_norm) if (clipped and raw_norm > 0.0) else 1.0
        step_g = tuple(g * scale for g in reg_g)
        updated = tuple(w - p.learning_rate * g for w, g in zip(prev_w, step_g))
        self._state = SpanModelState(self._state.rule_version, prev_rev + 1, self._state.step_count + 1, updated, cleared)
        return StepOutcome(self._state.rule_version, prev_rev, prev_rev + 1, prev_w, updated, raw_norm, p.grad_clip_norm if clipped else raw_norm, clipped, report)

    def rank_candidates(
        self, samples: Sequence[NormalizedSample], decisions: Sequence[VetoDecision], weights: Sequence[float] | None = None
    ) -> tuple[RankedSpanCandidate, ...]:
        """Score and deterministically rank outrigger span candidates."""
        active_w = tuple(weights) if weights is not None else self._state.weights
        d_map = {d.canonical_key: d for d in decisions}
        scored: list[RankedSpanCandidate] = []
        for s in samples:
            d = d_map.get(s.canonical_key)
            vetoed = d.is_vetoed if d is not None else False
            logit = _dot(active_w, s.features)
            scored.append(
                RankedSpanCandidate(
                    0, s.canonical_key, s.incident_id, s.truck_unit, s.pad_config_id, s.shard_id, s.rule_version,
                    logit, 0.0 if vetoed else stable_sigmoid(logit), d.effective_weight if d is not None else 1.0,
                    d.status if d is not None else "accepted", vetoed, d.narrow_alley_preserved if d is not None else False,
                )
            )
        scored.sort(key=lambda it: (1 if it.vetoed else 0, -it.safety_probability, -it.raw_logit, it.canonical_key))
        return tuple(
            RankedSpanCandidate(
                idx + 1, it.canonical_key, it.incident_id, it.truck_unit, it.pad_config_id, it.shard_id,
                it.rule_version, it.raw_logit, it.safety_probability, it.effective_weight, it.veto_status,
                it.vetoed, it.narrow_alley_preserved,
            )
            for idx, it in enumerate(scored)
        )
