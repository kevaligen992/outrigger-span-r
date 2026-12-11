"""End-to-end orchestration across all seven outrigger span ranking subsystems."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from .chassis_audit import ChassisAuditService, generate_synthetic_candidates
from .load_normal import LoadNormalService, NormalizationSpec, load_normalization_specs
from .span_scorer import ScoringProfile, SpanScorerService, load_scoring_profiles
from .terrain_intake import (
    OutriggerCandidate,
    SurveyWindow,
    TerrainIntakeService,
    candidate_from_dict,
    slice_micro_batches,
)
from .tilt_veto import TiltVetoService, VetoPolicy, load_veto_policy
from .truck_journal import RevisionConflictError, RuleRecord, TruckJournalService


def _default_config_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "config"


def _candidate_to_payload(c: OutriggerCandidate) -> dict[str, Any]:
    return {
        "incident_id": c.incident_id,
        "truck_unit": c.truck_unit,
        "brigade_id": c.brigade_id,
        "pad_config_id": c.pad_config_id,
        "survey_ts_ms": c.survey_ts_ms,
        "rule_version": c.rule_version,
        "jack_slots": [asdict(s) for s in c.jack_slots],
        "slope_deg": c.slope_deg,
        "wind_moment_knm": c.wind_moment_knm,
        "nominal_span_m": c.nominal_span_m,
        "lane_profile": c.lane_profile,
        "asymmetric_allowed": c.asymmetric_allowed,
        "counter_moment_ratio": c.counter_moment_ratio,
        "target_safety_rank": c.target_safety_rank,
        "shard_id": c.shard_id,
    }


class OutriggerRankingPipeline:
    """Coordinates intake, normalization, veto, exact reduction, scoring, journaling, and audit."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        config_dir: Path | None = None,
        default_rule_version: str = "fire-span-v2",
    ) -> None:
        cfg_dir = config_dir or _default_config_dir()
        profiles_file, limits_file = cfg_dir / "span_profiles.json", cfg_dir / "bearing_limits.json"
        self._norm_specs = load_normalization_specs(profiles_file, limits_file) if profiles_file.is_file() else {}
        self._scoring_profiles = load_scoring_profiles(profiles_file) if profiles_file.is_file() else {}
        self._veto_policy = load_veto_policy(limits_file) if limits_file.is_file() else VetoPolicy()

        self.intake = TerrainIntakeService()
        self.normalizer = LoadNormalService(self._norm_specs or None)
        self.veto = TiltVetoService(self._veto_policy)
        self.scorer = SpanScorerService(self._scoring_profiles or None, initial_rule_version=default_rule_version)
        self.journal = TruckJournalService(db_path=db_path)
        self.audit = ChassisAuditService(self._norm_specs or None, self._scoring_profiles or None, self._veto_policy)

        profiles = list(self._scoring_profiles.values()) or [self.scorer.active_profile()]
        for profile in profiles:
            self.journal.ensure_profile(profile)
        self._sync_scorer_from_journal(default_rule_version)

    def close(self) -> None:
        self.journal.close()

    def _sync_scorer_from_journal(self, rule_version: str) -> RuleRecord:
        record = self.journal.get_rule(rule_version)
        if record is None:
            raise KeyError(f"Unknown safety rule_version: {rule_version}")
        if self.scorer.state.rule_version != rule_version:
            self.scorer.switch_rule_version(rule_version, weights=record.weights, revision=record.revision)
        else:
            self.scorer.restore_state(rule_version, record.weights, record.revision, self.scorer.state.step_count)
        return record

    def register_or_update_rule(
        self,
        *,
        rule_version: str,
        weights: Sequence[float],
        learning_rate: float = 0.065,
        l2_penalty: float = 0.0025,
        grad_clip_norm: float = 3.5,
        expected_revision: int | None = None,
        baselines: Sequence[float] | None = None,
        scales: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Register a new safety rule generation or update weights under optimistic lock."""
        profile = ScoringProfile(rule_version, learning_rate, l2_penalty, grad_clip_norm, tuple(float(w) for w in weights))
        record = self.journal.upsert_rule_with_lock(profile, expected_revision=expected_revision)
        self.scorer.register_profile(profile)
        if baselines is not None and scales is not None:
            self.normalizer.register_spec(NormalizationSpec(rule_version, tuple(float(b) for b in baselines), tuple(float(s) for s in scales)))
        elif rule_version not in self._norm_specs:
            base = self.normalizer.get_spec("fire-span-v2")
            self.normalizer.register_spec(NormalizationSpec(rule_version, base.baselines, base.scales))
        self.scorer.switch_rule_version(rule_version, weights=record.weights, revision=record.revision)
        return asdict(record)

    def submit_ranking_batch(
        self,
        candidates: Sequence[OutriggerCandidate | Mapping[str, Any]],
        *,
        rule_version: str = "fire-span-v2",
        batch_id: str | None = None,
        idempotency_key: str | None = None,
        micro_batch_size: int = 4,
        window: SurveyWindow | None = None,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        """Run full deterministic ranking and micro-batch gradient step with WAL receipt."""
        parsed = [c if isinstance(c, OutriggerCandidate) else candidate_from_dict(dict(c)) for c in candidates]
        canonical_payloads = [_candidate_to_payload(c) for c in parsed]

        if idempotency_key is None:
            raw_sig = json.dumps({"rule": rule_version, "items": canonical_payloads}, sort_keys=True, ensure_ascii=False)
            idempotency_key = "idem-" + hashlib.sha256(raw_sig.encode("utf-8")).hexdigest()[:16]
        if batch_id is None:
            batch_id = "batch-" + hashlib.sha256(idempotency_key.encode("utf-8")).hexdigest()[:12]

        cached = self.journal.get_receipt_by_idempotency(idempotency_key)
        if cached is not None:
            return {**cached.response_payload, "idempotent_replay": True}

        rule_rec = self._sync_scorer_from_journal(rule_version)
        lock_rev = rule_rec.revision if expected_revision is None else int(expected_revision)
        if lock_rev != rule_rec.revision:
            raise RevisionConflictError(f"Expected revision {lock_rev} != current {rule_rec.revision}")

        intake_batch = self.intake.ingest(parsed, window=window)
        norm_batch = self.normalizer.normalize_batch(intake_batch.samples, rule_version, require_matching_version=True)
        veto_res = self.veto.evaluate_batch(norm_batch.samples)
        before_ranked = self.scorer.rank_candidates(norm_batch.samples, veto_res.decisions)

        dec_map = {d.canonical_key: d for d in veto_res.decisions}
        norm_map = {s.canonical_key: s for s in norm_batch.samples}
        for chunk in slice_micro_batches(intake_batch.samples, max(1, micro_batch_size)):
            self.scorer.accumulate_micro_batch(
                tuple(norm_map[m.canonical_key] for m in chunk),
                tuple(dec_map[m.canonical_key] for m in chunk),
            )

        step = self.scorer.apply_accumulated_step()
        after_ranked = self.scorer.rank_candidates(norm_batch.samples, veto_res.decisions)
        reconcile = self.audit.reconcile_rankings(before_ranked, after_ranked)

        response_body: dict[str, Any] = {
            "batch_id": batch_id,
            "idempotency_key": idempotency_key,
            "idempotent_replay": False,
            "rule_version": rule_version,
            "base_revision": lock_rev,
            "new_revision": step.new_revision,
            "accepted_count": intake_batch.accepted_count,
            "dropped_window_count": intake_batch.dropped_before_window + intake_batch.dropped_at_or_after_window,
            "padded_slots_masked": intake_batch.total_padded_slots_masked,
            "sentinel_replacements": norm_batch.sentinel_replacements,
            "vetoed_count": veto_res.vetoed_count,
            "protected_narrow_alley_count": veto_res.protected_narrow_alley_count,
            "quarantined_shards": list(veto_res.quarantined_shards),
            "rational_digest": step.reduction_report.rational_digest,
            "updated_weights": [round(w, 10) for w in step.updated_weights],
            "was_grad_clipped": step.was_clipped,
            "reconciliation": asdict(reconcile),
            "ranked_candidates": [
                {
                    "rank": it.rank_position, "incident_id": it.incident_id, "truck_unit": it.truck_unit,
                    "pad_config_id": it.pad_config_id, "shard_id": it.shard_id,
                    "safety_probability": round(it.safety_probability, 8), "effective_weight": it.effective_weight,
                    "veto_status": it.veto_status, "vetoed": it.vetoed, "narrow_alley_preserved": it.narrow_alley_preserved,
                }
                for it in after_ranked
            ],
        }

        accepted_keys = {s.canonical_key for s in intake_batch.samples}
        accepted_payloads = [
            payload for cand, payload in zip(parsed, canonical_payloads)
            if (cand.incident_id, cand.truck_unit, cand.pad_config_id, cand.survey_ts_ms) in accepted_keys
        ]
        receipt, replayed = self.journal.commit_batch(
            batch_id=batch_id, idempotency_key=idempotency_key, rule_version=rule_version,
            expected_revision=lock_rev, updated_weights=step.updated_weights,
            sample_count=intake_batch.accepted_count, active_count=step.reduction_report.active_count,
            rational_digest=step.reduction_report.rational_digest, response_payload=response_body,
            shard_payloads=accepted_payloads,
        )
        return {**receipt.response_payload, "idempotent_replay": True} if replayed else response_body

    def retract_brigade_shard(self, shard_id: str, reason: str = "late_survey_retraction") -> dict[str, Any]:
        """Retract a committed brigade shard and replay surviving shards from anchor checkpoint."""
        plan = self.journal.prepare_shard_retraction(shard_id=shard_id, reason=reason)
        self.scorer.restore_state(plan.rule_version, plan.anchor_weights, plan.anchor_revision)
        replayed_count = 0
        if plan.remaining_shard_payloads:
            surviving = [candidate_from_dict(item) for item in plan.remaining_shard_payloads]
            intake_batch = self.intake.ingest(surviving)
            norm_batch = self.normalizer.normalize_batch(intake_batch.samples, plan.rule_version)
            veto_res = self.veto.evaluate_batch(norm_batch.samples)
            self.scorer.accumulate_micro_batch(norm_batch.samples, veto_res.decisions)
            replayed_weights = self.scorer.apply_accumulated_step().updated_weights
            replayed_count = intake_batch.accepted_count
        else:
            replayed_weights = plan.anchor_weights

        updated_rule = self.journal.record_rollback_weights(plan.rule_version, replayed_weights, f"retract:{shard_id}")
        self.scorer.restore_state(updated_rule.rule_version, updated_rule.weights, updated_rule.revision)
        return {
            "retracted_shard_id": shard_id, "reason": reason, "rule_version": updated_rule.rule_version,
            "retracted_batches": list(plan.retracted_batches), "anchor_revision": plan.anchor_revision,
            "surviving_replayed_count": replayed_count, "new_revision": updated_rule.revision,
            "restored_weights": [round(w, 10) for w in updated_rule.weights],
        }

    def get_journal_snapshot(self, limit: int = 20) -> dict[str, Any]:
        """Return current rules, recent receipts, checkpoints, and WAL summary."""
        return {
            "summary": asdict(self.journal.summary()),
            "rules": [asdict(r) for r in self.journal.list_rules()],
            "recent_receipts": [
                {
                    "batch_id": r.batch_id, "idempotency_key": r.idempotency_key, "rule_version": r.rule_version,
                    "base_revision": r.base_revision, "new_revision": r.new_revision, "sample_count": r.sample_count,
                    "active_count": r.active_count, "rational_digest": r.rational_digest, "status": r.status,
                    "created_at": r.created_at,
                }
                for r in self.journal.list_receipts(limit=limit)
            ],
            "checkpoints": [asdict(c) for c in self.journal.list_checkpoints()[-limit:]],
        }

    def run_demo(self) -> dict[str, Any]:
        """Execute an end-to-end demonstration including ranking, five-mode parity, and rollback."""
        candidates = generate_synthetic_candidates(16, rule_version="fire-span-v2", seed=1422)
        window = SurveyWindow(candidates[0].survey_ts_ms, candidates[-1].survey_ts_ms + 1)
        batch_res = self.submit_ranking_batch(
            candidates, rule_version="fire-span-v2", batch_id="demo-batch-01",
            idempotency_key="demo-idem-01", micro_batch_size=3, window=window,
        )
        parity = self.audit.verify_five_mode_parity(candidates, "fire-span-v2", 3, window)
        return {
            "demo_batch": batch_res,
            "five_mode_parity": {
                "passed": parity.passed, "all_digests_match": parity.all_digests_match,
                "all_rankings_match": parity.all_rankings_match, "max_weight_diff": parity.max_weight_diff,
                "max_grad_diff": parity.max_grad_diff, "max_var_diff": parity.max_var_diff,
                "modes": [m.mode_name for m in parity.modes],
            },
            "journal": self.get_journal_snapshot(limit=5)["summary"],
        }

    def run_fault_replay(self) -> dict[str, Any]:
        """Replay cavity collapse, sentinel dropout, narrow alley rescue, and shard retraction."""
        candidates = generate_synthetic_candidates(12, rule_version="fire-span-v2", seed=99)
        target_shard = "shard-brigade-harbor"
        clean_only = [c for c in candidates if c.shard_id != target_shard]
        first = self.submit_ranking_batch(candidates, batch_id="fault-replay-full", idempotency_key="fault-replay-idem-1")
        retracted = self.retract_brigade_shard(target_shard, reason="false_positive_hydrant_sensor")

        ref = OutriggerRankingPipeline(db_path=":memory:")
        try:
            ref_res = ref.submit_ranking_batch(clean_only, batch_id="fault-replay-clean", idempotency_key="fault-replay-clean-idem")
        finally:
            ref.close()

        max_diff = max(abs(a - b) for a, b in zip(retracted["restored_weights"], ref_res["updated_weights"]))
        return {
            "initial_vetoed": first["vetoed_count"],
            "initial_narrow_alley_preserved": first["protected_narrow_alley_count"],
            "retracted_shard": target_shard,
            "rollback_weights": retracted["restored_weights"],
            "clean_reference_weights": ref_res["updated_weights"],
            "max_rollback_weight_diff": max_diff,
            "exact_rollback_match": max_diff == 0.0,
        }
