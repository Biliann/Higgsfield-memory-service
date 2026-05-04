from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from typing import Any, Iterator

from .models import MemoryCandidate, TurnRequest
from .utils import fts_query, safe_json_dumps, safe_json_loads, utc_now_iso


class Database:
    def __init__(self, path: str):
        self.path = path

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        directory = os.path.dirname(self.path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA busy_timeout = 5000")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS turns (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    user_id TEXT,
                    messages_json TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    metadata_json TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    user_id TEXT,
                    session_id TEXT NOT NULL,
                    source_turn TEXT NOT NULL,
                    type TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    active INTEGER NOT NULL DEFAULT 1,
                    supersedes TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    metadata_json TEXT,
                    FOREIGN KEY(source_turn) REFERENCES turns(id) ON DELETE CASCADE
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
                    memory_id UNINDEXED,
                    user_id UNINDEXED,
                    session_id UNINDEXED,
                    source_turn UNINDEXED,
                    content,
                    tokenize='porter unicode61'
                );

                CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id);
                CREATE INDEX IF NOT EXISTS idx_turns_user ON turns(user_id);
                CREATE INDEX IF NOT EXISTS idx_memories_user_key_active ON memories(user_id, key, active);
                CREATE INDEX IF NOT EXISTS idx_memories_session ON memories(session_id);
                CREATE INDEX IF NOT EXISTS idx_memories_source_turn ON memories(source_turn);
                """
            )

    def insert_turn(self, conn: sqlite3.Connection, turn_id: str, turn: TurnRequest, timestamp: str) -> None:
        conn.execute(
            """
            INSERT INTO turns (id, session_id, user_id, messages_json, timestamp, metadata_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                turn_id,
                turn.session_id,
                turn.user_id,
                safe_json_dumps([message.model_dump() for message in turn.messages]),
                timestamp,
                safe_json_dumps(turn.metadata),
                utc_now_iso(),
            ),
        )

    def insert_memory(
        self,
        conn: sqlite3.Connection,
        memory_id: str,
        turn_id: str,
        turn: TurnRequest,
        candidate: MemoryCandidate,
        user_id: str | None,
        supersedes: str | None,
        now: str,
    ) -> None:
        metadata = {"scope": candidate.scope, "mutable": candidate.mutable, "reason": candidate.reason}
        conn.execute(
            """
            INSERT INTO memories (
                id, user_id, session_id, source_turn, type, key, value, confidence,
                active, supersedes, created_at, updated_at, metadata_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?)
            """,
            (
                memory_id,
                user_id,
                turn.session_id,
                turn_id,
                candidate.type,
                candidate.key,
                candidate.value,
                candidate.confidence,
                supersedes,
                now,
                now,
                safe_json_dumps(metadata),
            ),
        )
        self._insert_fts(conn, memory_id, user_id, turn.session_id, turn_id, candidate)

    def _insert_fts(
        self,
        conn: sqlite3.Connection,
        memory_id: str,
        user_id: str | None,
        session_id: str,
        turn_id: str,
        candidate: MemoryCandidate,
    ) -> None:
        content = self.memory_text(candidate.type, candidate.key, candidate.value)
        conn.execute(
            """
            INSERT INTO memory_fts (memory_id, user_id, session_id, source_turn, content)
            VALUES (?, ?, ?, ?, ?)
            """,
            (memory_id, user_id, session_id, turn_id, content),
        )

    @staticmethod
    def memory_text(memory_type: str, key: str, value: str) -> str:
        return f"type: {memory_type}\nkey: {key}\nvalue: {value}"

    def find_active_memory_for_key(
        self,
        conn: sqlite3.Connection,
        *,
        user_id: str | None,
        session_id: str,
        key: str,
    ) -> sqlite3.Row | None:
        if user_id is not None:
            row = conn.execute(
                """
                SELECT * FROM memories
                WHERE user_id = ? AND key = ? AND active = 1
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (user_id, key),
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT * FROM memories
                WHERE user_id IS NULL AND session_id = ? AND key = ? AND active = 1
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (session_id, key),
            ).fetchone()
        return row

    def touch_memory(self, conn: sqlite3.Connection, memory_id: str, confidence: float, now: str) -> None:
        conn.execute(
            """
            UPDATE memories
            SET confidence = MAX(confidence, ?), updated_at = ?
            WHERE id = ?
            """,
            (confidence, now, memory_id),
        )

    def deactivate_memory(self, conn: sqlite3.Connection, memory_id: str, now: str) -> None:
        conn.execute(
            "UPDATE memories SET active = 0, updated_at = ? WHERE id = ?",
            (now, memory_id),
        )

    def get_memory(self, memory_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
            return dict(row) if row else None

    def get_user_memories(self, user_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    id, type, key, value, confidence, session_id AS source_session,
                    source_turn, created_at, updated_at, supersedes, active
                FROM memories
                WHERE user_id = ?
                ORDER BY active DESC, key ASC, updated_at DESC
                """,
                (user_id,),
            ).fetchall()
        return [dict(row) | {"active": bool(row["active"])} for row in rows]

    def get_active_memories_for_recall(self, user_id: str | None, session_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if user_id is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM memories
                    WHERE active = 1
                      AND (user_id = ? OR (user_id IS NULL AND session_id = ?))
                    ORDER BY updated_at DESC
                    LIMIT 200
                    """,
                    (user_id, session_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM memories
                    WHERE active = 1 AND user_id IS NULL AND session_id = ?
                    ORDER BY updated_at DESC
                    LIMIT 200
                    """,
                    (session_id,),
                ).fetchall()
        return [dict(row) for row in rows]

    def search_memories_for_recall(self, query: str, user_id: str | None, session_id: str, limit: int = 50) -> list[dict[str, Any]]:
        match = fts_query(query)
        if not match:
            return []
        with self.connect() as conn:
            if user_id is not None:
                rows = conn.execute(
                    """
                    SELECT m.*, bm25(memory_fts) AS rank
                    FROM memory_fts
                    JOIN memories m ON m.id = memory_fts.memory_id
                    WHERE memory_fts MATCH ?
                      AND m.active = 1
                      AND (m.user_id = ? OR (m.user_id IS NULL AND m.session_id = ?))
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (match, user_id, session_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT m.*, bm25(memory_fts) AS rank
                    FROM memory_fts
                    JOIN memories m ON m.id = memory_fts.memory_id
                    WHERE memory_fts MATCH ?
                      AND m.active = 1
                      AND m.user_id IS NULL
                      AND m.session_id = ?
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (match, session_id, limit),
                ).fetchall()
        return [dict(row) for row in rows]

    def search_memories(
        self,
        query: str,
        *,
        user_id: str | None,
        session_id: str | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        match = fts_query(query)
        if not match:
            return []

        filters = ["memory_fts MATCH ?", "m.active = 1"]
        params: list[Any] = [match]
        if user_id is not None:
            filters.append("m.user_id = ?")
            params.append(user_id)
        if session_id is not None:
            filters.append("m.session_id = ?")
            params.append(session_id)
        params.append(limit)

        sql = f"""
            SELECT m.*, t.timestamp, bm25(memory_fts) AS rank
            FROM memory_fts
            JOIN memories m ON m.id = memory_fts.memory_id
            JOIN turns t ON t.id = m.source_turn
            WHERE {' AND '.join(filters)}
            ORDER BY rank
            LIMIT ?
        """
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def get_recent_turns(self, session_id: str, limit: int = 5) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM turns
                WHERE session_id = ?
                ORDER BY timestamp DESC, created_at DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["messages"] = safe_json_loads(item.pop("messages_json"), [])
            item["metadata"] = safe_json_loads(item.pop("metadata_json"), {})
            result.append(item)
        return result

    def delete_session(self, session_id: str) -> None:
        with self.connect() as conn:
            memory_ids = [
                row["id"]
                for row in conn.execute("SELECT id FROM memories WHERE session_id = ?", (session_id,)).fetchall()
            ]
            if memory_ids:
                placeholders = ",".join("?" for _ in memory_ids)
                conn.execute(f"DELETE FROM memory_fts WHERE memory_id IN ({placeholders})", memory_ids)
            conn.execute("DELETE FROM memories WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM turns WHERE session_id = ?", (session_id,))

    def delete_user(self, user_id: str) -> None:
        with self.connect() as conn:
            turn_ids = [row["id"] for row in conn.execute("SELECT id FROM turns WHERE user_id = ?", (user_id,)).fetchall()]
            if turn_ids:
                placeholders = ",".join("?" for _ in turn_ids)
                rows = conn.execute(
                    f"SELECT id FROM memories WHERE user_id = ? OR source_turn IN ({placeholders})",
                    [user_id, *turn_ids],
                ).fetchall()
            else:
                rows = conn.execute("SELECT id FROM memories WHERE user_id = ?", (user_id,)).fetchall()
            memory_ids = [row["id"] for row in rows]
            if memory_ids:
                placeholders = ",".join("?" for _ in memory_ids)
                conn.execute(f"DELETE FROM memory_fts WHERE memory_id IN ({placeholders})", memory_ids)
            conn.execute("DELETE FROM memories WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM turns WHERE user_id = ?", (user_id,))
            if turn_ids:
                placeholders = ",".join("?" for _ in turn_ids)
                conn.execute(f"DELETE FROM memories WHERE source_turn IN ({placeholders})", turn_ids)
