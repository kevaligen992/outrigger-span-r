"""Data contracts for SQLite WAL safety-rule journal and checkpoint rollback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class RevisionConflictError(RuntimeError):
    """Raised on optimistic-concurrency revision mismatch during rule weight updates."""


class BoardUnavailableError(RuntimeError):
    """Raised when a ranking board (batch receipt) is unusable while a retraction replay is pending."""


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
    board_usable: bool = True
    corrected_response_payload: dict[str, Any] | None = None

    def active_response_payload(self) -> dict[str, Any]:
        """Return the corrected post-retraction board when available, otherwise the stored payload."""
        return (
            self.corrected_response_payload
            if self.board_usable and self.corrected_response_payload is not None
            else self.response_payload
        )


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
    surviving_entries: tuple["SurvivingShardEntry", ...] = ()


@dataclass(frozen=True)
class SurvivingShardEntry:
    """A non-retracted shard entry participating in replay, carrying its original batch identity."""

    batch_id: str
    payload: dict[str, Any]


@dataclass(frozen=True)
class ReplayBatchCorrection:
    """Deterministically replayed response and weights for one batch affected by a retraction."""

    batch_id: str
    rule_version: str
    corrected_weights: tuple[float, ...]
    corrected_response_payload: dict[str, Any]


@dataclass(frozen=True)
class RuleRetractionResult:
    """Final restored state of one safety rule generation after a shard retraction replay."""

    rule_version: str
    anchor_revision: int
    restored_weights: tuple[float, ...]
    new_revision: int
    corrections: tuple[ReplayBatchCorrection, ...]


@dataclass(frozen=True)
class JournalSummary:
    """Operational summary of persisted rules, receipts, checkpoints, and retractions."""

    journal_mode: str
    rule_count: int
    receipt_count: int
    checkpoint_count: int
    active_shard_entries: int
    retracted_shard_entries: int
