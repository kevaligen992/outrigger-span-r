"""Data contracts for SQLite WAL safety-rule journal and checkpoint rollback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class RevisionConflictError(RuntimeError):
    """Raised on optimistic-concurrency revision mismatch during rule weight updates."""


@dataclass(frozen=True)
class RuleRecord:
    """Persisted safety rule generation and active ranking weight vector."""

    rule_version: str
    revision: int
    weights: tuple[float, ...]
    learning_rate: float
    l2_penalty: float
    grad_clip_norm: float
    updated_at: str


@dataclass(frozen=True)
class BatchReceipt:
    """Idempotent commit receipt for a processed micro-batch or brigade upload."""

    batch_id: str
    idempotency_key: str
    rule_version: str
    base_revision: int
    new_revision: int
    sample_count: int
    active_count: int
    rational_digest: str
    weights: tuple[float, ...]
    response_payload: dict[str, Any]
    status: str
    created_at: str


@dataclass(frozen=True)
class WeightCheckpoint:
    """Historical weight snapshot used for audit inspection and shard retraction rollback."""

    checkpoint_id: int
    rule_version: str
    revision: int
    batch_id: str | None
    weights: tuple[float, ...]
    created_at: str


@dataclass(frozen=True)
class RetractionPlan:
    """Anchor checkpoint and remaining active shard payloads needed for deterministic replay."""

    shard_id: str
    rule_version: str
    retracted_batches: tuple[str, ...]
    anchor_revision: int
    anchor_weights: tuple[float, ...]
    remaining_shard_payloads: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class JournalSummary:
    """Operational summary of persisted rules, receipts, checkpoints, and retractions."""

    journal_mode: str
    rule_count: int
    receipt_count: int
    checkpoint_count: int
    active_shard_entries: int
    retracted_shard_entries: int
