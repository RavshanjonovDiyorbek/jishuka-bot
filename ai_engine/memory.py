"""SQLite persistence layer for user profiles, facts, conversation history, learned Q&A, and unknown logs."""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MemoryStore:
    """Manages SQLite storage for Jishuka's per-user memory and self-learning Q&A."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id INTEGER PRIMARY KEY,
                    tg_name TEXT,
                    custom_name TEXT,
                    affinity INTEGER DEFAULT 10,
                    mood TEXT DEFAULT 'playful',
                    pending_context TEXT,
                    message_count INTEGER DEFAULT 0,
                    updated_at TEXT
                );

                CREATE TABLE IF NOT EXISTS facts (
                    user_id INTEGER NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    PRIMARY KEY (user_id, key)
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    text TEXT NOT NULL,
                    intent TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS learned_qa (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    pattern TEXT NOT NULL,
                    response TEXT NOT NULL,
                    added_by INTEGER,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS unknown_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def close(self) -> None:
        """Close the SQLite connection cleanly."""
        self._conn.close()

    def get_or_create_user(self, user_id: int, tg_name: str) -> dict[str, Any]:
        """Fetch an existing user row or initialize a new one."""
        cur = self._conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,))
        row = cur.fetchone()
        if row is None:
            now = _utc_now()
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO users (user_id, tg_name, custom_name, affinity, mood, pending_context, message_count, updated_at)
                    VALUES (?, ?, NULL, 10, 'playful', NULL, 0, ?)
                    """,
                    (user_id, tg_name, now),
                )
            cur = self._conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,))
            row = cur.fetchone()
        elif tg_name and row["tg_name"] != tg_name:
            with self._conn:
                self._conn.execute(
                    "UPDATE users SET tg_name = ?, updated_at = ? WHERE user_id = ?",
                    (tg_name, _utc_now(), user_id),
                )
            cur = self._conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,))
            row = cur.fetchone()
        return dict(row)

    def update_user(self, user_id: int, **fields: Any) -> None:
        """Update allowed columns on the users table."""
        allowed = {"tg_name", "custom_name", "affinity", "mood", "pending_context", "message_count"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return
        updates["updated_at"] = _utc_now()
        assignments = ", ".join(f"{col} = ?" for col in updates)
        values = list(updates.values()) + [user_id]
        with self._conn:
            self._conn.execute(f"UPDATE users SET {assignments} WHERE user_id = ?", values)

    def set_fact(self, user_id: int, key: str, value: str) -> None:
        """Upsert a user fact."""
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO facts (user_id, key, value)
                VALUES (?, ?, ?)
                ON CONFLICT(user_id, key) DO UPDATE SET value = excluded.value
                """,
                (user_id, key, value),
            )

    def get_facts(self, user_id: int) -> dict[str, str]:
        """Return all stored facts for a user."""
        cur = self._conn.execute("SELECT key, value FROM facts WHERE user_id = ?", (user_id,))
        return {row["key"]: row["value"] for row in cur.fetchall()}

    def add_message(self, user_id: int, role: str, text: str, intent: str | None = None) -> None:
        """Append a message to conversation history."""
        with self._conn:
            self._conn.execute(
                "INSERT INTO messages (user_id, role, text, intent, created_at) VALUES (?, ?, ?, ?, ?)",
                (user_id, role, text, intent, _utc_now()),
            )

    def get_recent_messages(self, user_id: int, limit: int = 10) -> list[dict[str, Any]]:
        """Return the most recent messages in chronological order."""
        cur = self._conn.execute(
            "SELECT role, text, intent, created_at FROM messages WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (user_id, limit),
        )
        rows = [dict(r) for r in cur.fetchall()]
        rows.reverse()
        return rows

    def get_recent_bot_responses(self, user_id: int, limit: int = 5) -> list[str]:
        """Return the last N bot responses to avoid repetitive replies."""
        cur = self._conn.execute(
            "SELECT text FROM messages WHERE user_id = ? AND role = 'bot' ORDER BY id DESC LIMIT ?",
            (user_id, limit),
        )
        return [row["text"] for row in cur.fetchall()]

    def add_learned_qa(self, pattern: str, response: str, added_by: int) -> None:
        """Store a newly taught pattern-response pair."""
        with self._conn:
            self._conn.execute(
                "INSERT INTO learned_qa (pattern, response, added_by, created_at) VALUES (?, ?, ?, ?)",
                (pattern.strip(), response.strip(), added_by, _utc_now()),
            )

    def get_all_learned_qa(self) -> list[dict[str, Any]]:
        """Return all admin-taught Q&A entries."""
        cur = self._conn.execute("SELECT id, pattern, response, added_by, created_at FROM learned_qa ORDER BY id ASC")
        return [dict(r) for r in cur.fetchall()]

    def log_unknown(self, user_id: int, text: str) -> None:
        """Record an unmatched utterance for later review/teaching."""
        with self._conn:
            self._conn.execute(
                "INSERT INTO unknown_logs (user_id, text, created_at) VALUES (?, ?, ?)",
                (user_id, text, _utc_now()),
            )

    def get_recent_unknowns(self, limit: int = 10) -> list[dict[str, Any]]:
        """Return the most recent unmatched user messages."""
        cur = self._conn.execute(
            "SELECT id, user_id, text, created_at FROM unknown_logs ORDER BY id DESC LIMIT ?",
            (limit,),
        )
        return [dict(r) for r in cur.fetchall()]

    def reset_user(self, user_id: int) -> None:
        """Clear a user's facts, message history, and reset profile metrics."""
        with self._conn:
            self._conn.execute("DELETE FROM facts WHERE user_id = ?", (user_id,))
            self._conn.execute("DELETE FROM messages WHERE user_id = ?", (user_id,))
            self._conn.execute(
                """
                UPDATE users
                SET custom_name = NULL, affinity = 10, mood = 'playful', pending_context = NULL, message_count = 0, updated_at = ?
                WHERE user_id = ?
                """,
                (_utc_now(), user_id),
            )
