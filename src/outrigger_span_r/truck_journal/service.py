"""SQLite WAL journal service with idempotent commits, optimistic locks, and shard rollback."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from outrigger_span_r.span_scorer.contracts import ScoringProfile

from .contracts import (
    BatchReceipt,
    BoardUnavailableError,
    JournalSummary,
    ReplayBatchCorrection,
    RetractionPlan,
    RevisionConflictError,
    RuleRecord,
    RuleRetractionResult,
    SurvivingShardEntry,
    WeightCheckpoint,
)

SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS safety_rules ("
    "rule_version TEXT PRIMARY KEY, revision INTEGER NOT NULL, weights_json TEXT NOT NULL, "
    "learning_rate REAL NOT NULL, l2_penalty REAL NOT NULL, grad_clip_norm REAL NOT NULL, updated_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS batch_receipts ("
    "batch_id TEXT PRIMARY KEY, idempotency_key TEXT UNIQUE NOT NULL, rule_version TEXT NOT NULL, "
    "base_revision INTEGER NOT NULL, new_revision INTEGER NOT NULL, sample_count INTEGER NOT NULL, "
    "active_count INTEGER NOT NULL, rational_digest TEXT NOT NULL, weights_json TEXT NOT NULL, "
    "response_json TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS weight_checkpoints ("
    "checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, rule_version TEXT NOT NULL, revision INTEGER NOT NULL, "
    "batch_id TEXT, weights_json TEXT NOT NULL, created_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS shard_entries ("
    "entry_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT NOT NULL, shard_id TEXT NOT NULL, "
    "rule_version TEXT NOT NULL, base_revision INTEGER NOT NULL, payload_json TEXT NOT NULL, "
    "retracted INTEGER NOT NULL DEFAULT 0, retract_reason TEXT);"
)

# Columns introduced for shard-retraction availability gating and deterministic board correction.
_RECEIPT_MIGRATIONS = (
    "ALTER TABLE batch_receipts ADD COLUMN board_usable INTEGER NOT NULL DEFAULT 1",
    "ALTER TABLE batch_receipts ADD COLUMN corrected_response_json TEXT",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class TruckJournalService:
    """Manages safety rules, idempotent batch commits, checkpoints, and shard retractions."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = self._init_schema()

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> str:
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            row = self._conn.execute("PRAGMA journal_mode = WAL").fetchone()
            self._conn.execute("PRAGMA synchronous = NORMAL")
            self._conn.executescript(SCHEMA_SQL)
            existing_cols = {row_col[1] for row_col in self._conn.execute("PRAGMA table_info(batch_receipts)").fetchall()}
            for ddl in _RECEIPT_MIGRATIONS:
                column = ddl.split("ADD COLUMN", 1)[1].split()[0]
                if column not in existing_cols:
                    self._conn.execute(ddl)
            self._conn.commit()
            return str(row[0]).lower() if row is not None else "memory"

    def _row_to_rule(self, r: sqlite3.Row) -> RuleRecord:
        return RuleRecord(
            r["rule_version"], int(r["revision"]), tuple(float(v) for v in json.loads(r["weights_json"])),
            float(r["learning_rate"]), float(r["l2_penalty"]), float(r["grad_clip_norm"]), r["updated_at"],
        )

    def _row_to_receipt(self, r: sqlite3.Row) -> BatchReceipt:
        corrected_raw = r.keys().count("corrected_response_json") and r["corrected_response_json"]
        return BatchReceipt(
            r["batch_id"], r["idempotency_key"], r["rule_version"], int(r["base_revision"]),
            int(r["new_revision"]), int(r["sample_count"]), int(r["active_count"]), r["rational_digest"],
            tuple(float(v) for v in json.loads(r["weights_json"])), json.loads(r["response_json"]),
            r["status"], r["created_at"],
            bool(r["board_usable"]) if r.keys().count("board_usable") else True,
            json.loads(corrected_raw) if corrected_raw else None,
        )

    def _insert_checkpoint(self, rule_version: str, revision: int, batch_id: str | None, w_json: str, now: str) -> None:
        self._conn.execute(
            "INSERT INTO weight_checkpoints (rule_version, revision, batch_id, weights_json, created_at) VALUES (?, ?, ?, ?, ?)",
            (rule_version, revision, batch_id, w_json, now),
        )

    def ensure_profile(self, profile: ScoringProfile) -> RuleRecord:
        """Insert a safety rule generation if absent and seed its initial checkpoint."""
        with self._lock:
            existing = self.get_rule(profile.rule_version)
            if existing is not None:
                return existing
            now, w_json = _utc_now(), json.dumps(list(profile.initial_weights))
            self._conn.execute(
                "INSERT INTO safety_rules VALUES (?, 1, ?, ?, ?, ?, ?)",
                (profile.rule_version, w_json, profile.learning_rate, profile.l2_penalty, profile.grad_clip_norm, now),
            )
            self._insert_checkpoint(profile.rule_version, 1, None, w_json, now)
            self._conn.commit()
            return RuleRecord(profile.rule_version, 1, profile.initial_weights, profile.learning_rate, profile.l2_penalty, profile.grad_clip_norm, now)

    def get_rule(self, rule_version: str) -> RuleRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM safety_rules WHERE rule_version=?", (rule_version,)).fetchone()
            return None if row is None else self._row_to_rule(row)

    def list_rules(self) -> tuple[RuleRecord, ...]:
        with self._lock:
            return tuple(self._row_to_rule(r) for r in self._conn.execute("SELECT * FROM safety_rules ORDER BY rule_version ASC").fetchall())

    def upsert_rule_with_lock(self, profile: ScoringProfile, expected_revision: int | None = None) -> RuleRecord:
        """Create a new rule or update an existing rule under optimistic revision lock."""
        with self._lock:
            current = self.get_rule(profile.rule_version)
            if current is None:
                if expected_revision not in (None, 0):
                    raise RevisionConflictError(f"Rule {profile.rule_version} does not exist (expected {expected_revision})")
                return self.ensure_profile(profile)
            if expected_revision is None or current.revision != expected_revision:
                raise RevisionConflictError(f"Optimistic lock conflict on {profile.rule_version}: expected {expected_revision}, actual {current.revision}")
            now, next_rev, w_json = _utc_now(), current.revision + 1, json.dumps(list(profile.initial_weights))
            self._conn.execute(
                "UPDATE safety_rules SET revision=?, weights_json=?, learning_rate=?, l2_penalty=?, grad_clip_norm=?, updated_at=? WHERE rule_version=? AND revision=?",
                (next_rev, w_json, profile.learning_rate, profile.l2_penalty, profile.grad_clip_norm, now, profile.rule_version, expected_revision),
            )
            self._insert_checkpoint(profile.rule_version, next_rev, "rule-upsert", w_json, now)
            self._conn.commit()
            return RuleRecord(profile.rule_version, next_rev, profile.initial_weights, profile.learning_rate, profile.l2_penalty, profile.grad_clip_norm, now)

    def get_receipt_by_idempotency(self, idempotency_key: str) -> BatchReceipt | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM batch_receipts WHERE idempotency_key=?", (idempotency_key,)).fetchone()
            return None if row is None else self._row_to_receipt(row)

    def get_receipt(self, batch_id: str) -> BatchReceipt | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM batch_receipts WHERE batch_id=?", (batch_id,)).fetchone()
            return None if row is None else self._row_to_receipt(row)

    def get_usable_receipt_by_idempotency(self, idempotency_key: str) -> BatchReceipt | None:
        """Return a cached receipt whose ranking board is currently safe to serve.

        Receipts whose boards are being rebuilt after a shard retraction raise
        BoardUnavailableError instead of returning a half-restored or contaminated board.
        """
        receipt = self.get_receipt_by_idempotency(idempotency_key)
        if receipt is not None and not receipt.board_usable:
            raise BoardUnavailableError(
                f"Ranking board for batch {receipt.batch_id} is unavailable while shard retraction replay is in progress"
            )
        return receipt

    def commit_batch(
        self, *, batch_id: str, idempotency_key: str, rule_version: str, expected_revision: int,
        updated_weights: Sequence[float], sample_count: int, active_count: int, rational_digest: str,
        response_payload: Mapping[str, Any], shard_payloads: Sequence[Mapping[str, Any]],
    ) -> tuple[BatchReceipt, bool]:
        """Atomically persist batch receipt, shard payloads, and weight checkpoint."""
        with self._lock:
            existing = self.get_receipt_by_idempotency(idempotency_key)
            if existing is not None:
                return existing, True
            rule = self.get_rule(rule_version)
            if rule is None:
                raise KeyError(f"Rule version not registered in journal: {rule_version}")
            if rule.revision != expected_revision:
                raise RevisionConflictError(f"Stale revision for {rule_version}: expected {expected_revision}, actual {rule.revision}")

            now = _utc_now()
            next_rev = expected_revision + 1 if active_count > 0 else expected_revision
            w_json = json.dumps([float(v) for v in updated_weights])
            resp_copy = {**response_payload, "new_revision": next_rev}
            cur = self._conn.execute(
                "UPDATE safety_rules SET revision=?, weights_json=?, updated_at=? WHERE rule_version=? AND revision=?",
                (next_rev, w_json, now, rule_version, expected_revision),
            )
            if cur.rowcount != 1:
                self._conn.rollback()
                raise RevisionConflictError(f"Concurrent revision update on {rule_version}")
            self._insert_checkpoint(rule_version, next_rev, batch_id, w_json, now)
            self._conn.execute(
                "INSERT INTO batch_receipts "
                "(batch_id, idempotency_key, rule_version, base_revision, new_revision, sample_count, "
                "active_count, rational_digest, weights_json, response_json, status, created_at, "
                "board_usable, corrected_response_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'committed', ?, 1, NULL)",
                (batch_id, idempotency_key, rule_version, expected_revision, next_rev, sample_count, active_count, rational_digest, w_json, json.dumps(resp_copy, ensure_ascii=False), now),
            )
            for item in shard_payloads:
                self._conn.execute(
                    "INSERT INTO shard_entries (batch_id, shard_id, rule_version, base_revision, payload_json, retracted) VALUES (?, ?, ?, ?, ?, 0)",
                    (batch_id, str(item.get("shard_id", "shard-default")), rule_version, expected_revision, json.dumps(dict(item), ensure_ascii=False)),
                )
            self._conn.commit()
            receipt = self.get_receipt_by_idempotency(idempotency_key)
            assert receipt is not None
            return receipt, False

    def prepare_shard_retraction(self, shard_id: str, reason: str) -> RetractionPlan:
        """Backward-compatible single-generation view of prepare_shard_retraction_plans."""
        plans = self.prepare_shard_retraction_plans(shard_id, reason)
        return plans[0]

    def prepare_shard_retraction_plans(self, shard_id: str, reason: str) -> tuple[RetractionPlan, ...]:
        """Mark every generation's entries for a shard retracted and gate the affected boards.

        Boards belonging to affected batches are flipped to board_usable=0 inside the
        same transaction as the shard-entry retraction, so concurrent readers can only
        observe a board that is either fully valid or explicitly unavailable -- never a
        half-restored state. One anchor checkpoint and surviving payload set are returned
        per safety rule generation so every generation can be replayed deterministically.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT entry_id, batch_id, shard_id, rule_version, base_revision, payload_json "
                "FROM shard_entries WHERE shard_id=? AND retracted=0 ORDER BY entry_id ASC",
                (shard_id,),
            ).fetchall()
            if not rows:
                raise KeyError(f"No active shard entries found for shard_id={shard_id}")

            rule_versions = tuple(dict.fromkeys(str(r["rule_version"]) for r in rows))
            retracted_batches = tuple(sorted({str(r["batch_id"]) for r in rows}))
            self._conn.execute(
                "UPDATE shard_entries SET retracted=1, retract_reason=? WHERE shard_id=? AND retracted=0",
                (reason, shard_id),
            )
            for b_id in retracted_batches:
                self._conn.execute(
                    "UPDATE batch_receipts SET status='partially_retracted', board_usable=0 WHERE batch_id=?",
                    (b_id,),
                )
            self._conn.commit()

            plans: list[RetractionPlan] = []
            for rule_ver in rule_versions:
                rule_rows = [r for r in rows if str(r["rule_version"]) == rule_ver]
                earliest_base = min(int(r["base_revision"]) for r in rule_rows)
                anchor = self._conn.execute(
                    "SELECT revision, weights_json FROM weight_checkpoints "
                    "WHERE rule_version=? AND revision<=? ORDER BY revision DESC, checkpoint_id DESC LIMIT 1",
                    (rule_ver, earliest_base),
                ).fetchone()
                if anchor is None:
                    raise RuntimeError(f"Missing anchor checkpoint for {rule_ver} rev<={earliest_base}")
                surviving = self._conn.execute(
                    "SELECT batch_id, payload_json FROM shard_entries "
                    "WHERE rule_version=? AND base_revision>=? AND retracted=0 ORDER BY entry_id ASC",
                    (rule_ver, int(anchor["revision"])),
                ).fetchall()
                entries = tuple(
                    SurvivingShardEntry(str(s["batch_id"]), json.loads(s["payload_json"])) for s in surviving
                )
                plans.append(
                    RetractionPlan(
                        shard_id, rule_ver,
                        tuple(sorted({str(r["batch_id"]) for r in rule_rows})),
                        int(anchor["revision"]),
                        tuple(float(v) for v in json.loads(anchor["weights_json"])),
                        tuple(e.payload for e in entries),
                        entries,
                    )
                )
            return tuple(plans)

    def finalize_shard_retraction(
        self,
        shard_id: str,
        results: Sequence[RuleRetractionResult],
        retracted_batches: Sequence[str],
    ) -> tuple[RuleRecord, ...]:
        """Atomically persist replayed weights and corrected boards for every generation."""
        with self._lock:
            now = _utc_now()
            corrected_batch_ids = {c.batch_id for result in results for c in result.corrections}
            for result in results:
                w_json = json.dumps([float(v) for v in result.restored_weights])
                self._conn.execute(
                    "UPDATE safety_rules SET revision=?, weights_json=?, updated_at=? WHERE rule_version=?",
                    (result.new_revision, w_json, now, result.rule_version),
                )
                self._insert_checkpoint(
                    result.rule_version, result.new_revision, f"retract:{shard_id}", w_json, now
                )
                for correction in result.corrections:
                    corrected_json = json.dumps(correction.corrected_response_payload, ensure_ascii=False)
                    self._conn.execute(
                        "UPDATE batch_receipts SET status='retraction_corrected', board_usable=1, "
                        "weights_json=?, corrected_response_json=? WHERE batch_id=? AND rule_version=?",
                        (
                            json.dumps([float(v) for v in correction.corrected_weights]),
                            corrected_json, correction.batch_id, correction.rule_version,
                        ),
                    )
            # Boards whose entire payload belonged to the retracted shard have no surviving
            # entries and therefore no replay correction; mark them usable with an empty board.
            for batch_id in retracted_batches:
                if batch_id not in corrected_batch_ids:
                    self._conn.execute(
                        "UPDATE batch_receipts SET status='retraction_corrected', board_usable=1 "
                        "WHERE batch_id=? AND board_usable=0",
                        (batch_id,),
                    )
            # Defensive safety net: every affected board must be usable again before commit.
            still_gated = self._conn.execute(
                "SELECT COUNT(*) FROM batch_receipts WHERE board_usable=0"
            ).fetchone()[0]
            if still_gated:
                self._conn.rollback()
                raise RuntimeError("Retraction finalization left gated ranking boards")
            self._conn.commit()
            records = []
            for result in results:
                record = self.get_rule(result.rule_version)
                assert record is not None
                records.append(record)
            return tuple(records)

    def record_rollback_weights(self, rule_version: str, restored_weights: Sequence[float], batch_marker: str) -> RuleRecord:
        """Persist rolled-back / replayed weights after late shard retraction."""
        with self._lock:
            current = self.get_rule(rule_version)
            if current is None:
                raise KeyError(f"Unknown rule_version: {rule_version}")
            now, next_rev, w_json = _utc_now(), current.revision + 1, json.dumps([float(v) for v in restored_weights])
            self._conn.execute("UPDATE safety_rules SET revision=?, weights_json=?, updated_at=? WHERE rule_version=?", (next_rev, w_json, now, rule_version))
            self._insert_checkpoint(rule_version, next_rev, batch_marker, w_json, now)
            self._conn.commit()
            updated = self.get_rule(rule_version)
            assert updated is not None
            return updated

    def list_receipts(self, limit: int = 50) -> tuple[BatchReceipt, ...]:
        with self._lock:
            return tuple(self._row_to_receipt(r) for r in self._conn.execute("SELECT * FROM batch_receipts ORDER BY rowid DESC LIMIT ?", (int(limit),)).fetchall())

    def list_checkpoints(self, rule_version: str | None = None) -> tuple[WeightCheckpoint, ...]:
        with self._lock:
            sql = "SELECT * FROM weight_checkpoints" + (" WHERE rule_version=?" if rule_version else "") + " ORDER BY checkpoint_id ASC"
            params = (rule_version,) if rule_version else ()
            return tuple(
                WeightCheckpoint(int(r["checkpoint_id"]), r["rule_version"], int(r["revision"]), r["batch_id"], tuple(float(v) for v in json.loads(r["weights_json"])), r["created_at"])
                for r in self._conn.execute(sql, params).fetchall()
            )

    def summary(self) -> JournalSummary:
        with self._lock:
            queries = (
                "SELECT COUNT(*) FROM safety_rules", "SELECT COUNT(*) FROM batch_receipts",
                "SELECT COUNT(*) FROM weight_checkpoints", "SELECT COUNT(*) FROM shard_entries WHERE retracted=0",
                "SELECT COUNT(*) FROM shard_entries WHERE retracted=1",
            )
            return JournalSummary(self._journal_mode, *(int(self._conn.execute(q).fetchone()[0]) for q in queries))
