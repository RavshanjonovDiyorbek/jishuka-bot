"""Dual-backend (PostgreSQL via pg8000 or SQLite) persistence layer for Jishuka memory."""

from __future__ import annotations

import logging
import os
import sqlite3
import ssl
import threading
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

logger = logging.getLogger("jishuka-memory")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MemoryStore:
    """Manages SQLite or PostgreSQL storage for Jishuka's per-user memory and self-learning Q&A."""

    def __init__(self, db_path: str = "data/jishuka.db", database_url: str = "") -> None:
        self.db_path = db_path
        self.database_url = database_url.strip()
        self.is_postgres = self.database_url.startswith(("postgres://", "postgresql://"))
        self.db_backend = "PostgreSQL" if self.is_postgres else "SQLite"
        self._lock = threading.RLock()
        self._conn: Any = None
        self._connect()
        self._init_schema()

    def _connect(self) -> None:
        if self.is_postgres:
            import pg8000.dbapi  # type: ignore[import-untyped]

            parsed = urlparse(self.database_url)
            qs = parse_qs(parsed.query)
            ssl_mode = (qs.get("sslmode", [""])[0] or "").lower()
            ssl_context = None if ssl_mode == "disable" else ssl.create_default_context()
            conn = pg8000.dbapi.connect(
                user=unquote(parsed.username or ""),
                password=unquote(parsed.password or ""),
                host=parsed.hostname or "localhost",
                port=parsed.port or 5432,
                database=parsed.path.lstrip("/") or "postgres",
                ssl_context=ssl_context,
            )
            conn.autocommit = True
            self._conn = conn
        else:
            parent = os.path.dirname(os.path.abspath(self.db_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            conn = sqlite3.connect(self.db_path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            self._conn = conn

    def _reconnect_pg(self) -> None:
        try:
            if self._conn is not None:
                self._conn.close()
        except Exception:
            pass
        self._connect()

    def _prepare_sql(self, sql: str) -> str:
        return sql.replace("?", "%s") if self.is_postgres else sql

    def _exec(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        prepared = self._prepare_sql(sql)
        with self._lock:
            for attempt in range(2):
                try:
                    if self.is_postgres:
                        cur = self._conn.cursor()
                        try:
                            cur.execute(prepared, params)
                        finally:
                            cur.close()
                    else:
                        with self._conn:
                            self._conn.execute(prepared, params)
                    return
                except Exception as err:
                    if self.is_postgres and attempt == 0:
                        logger.warning("PostgreSQL exec error (%s), reconnecting...", err)
                        self._reconnect_pg()
                        continue
                    raise

    def _fetchone(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        prepared = self._prepare_sql(sql)
        with self._lock:
            for attempt in range(2):
                try:
                    cur = self._conn.cursor()
                    try:
                        cur.execute(prepared, params)
                        row = cur.fetchone()
                        if row is None:
                            return None
                        if self.is_postgres:
                            cols = [desc[0] for desc in cur.description]
                            return dict(zip(cols, row))
                        return dict(row)
                    finally:
                        cur.close()
                except Exception as err:
                    if self.is_postgres and attempt == 0:
                        logger.warning("PostgreSQL fetchone error (%s), reconnecting...", err)
                        self._reconnect_pg()
                        continue
                    raise
        return None

    def _fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        prepared = self._prepare_sql(sql)
        with self._lock:
            for attempt in range(2):
                try:
                    cur = self._conn.cursor()
                    try:
                        cur.execute(prepared, params)
                        rows = cur.fetchall()
                        if self.is_postgres:
                            cols = [desc[0] for desc in cur.description]
                            return [dict(zip(cols, r)) for r in rows]
                        return [dict(r) for r in rows]
                    finally:
                        cur.close()
                except Exception as err:
                    if self.is_postgres and attempt == 0:
                        logger.warning("PostgreSQL fetchall error (%s), reconnecting...", err)
                        self._reconnect_pg()
                        continue
                    raise
        return []

    def _init_schema(self) -> None:
        if self.is_postgres:
            stmts = [
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id BIGINT PRIMARY KEY,
                    tg_name TEXT,
                    custom_name TEXT,
                    affinity INTEGER DEFAULT 10,
                    mood TEXT DEFAULT 'playful',
                    pending_context TEXT,
                    message_count INTEGER DEFAULT 0,
                    updated_at TEXT
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS facts (
                    user_id BIGINT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    PRIMARY KEY (user_id, key)
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id SERIAL PRIMARY KEY,
                    user_id BIGINT NOT NULL,
                    role TEXT NOT NULL,
                    text TEXT NOT NULL,
                    intent TEXT,
                    created_at TEXT NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS learned_qa (
                    id SERIAL PRIMARY KEY,
                    pattern TEXT NOT NULL,
                    response TEXT NOT NULL,
                    added_by BIGINT,
                    created_at TEXT NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS unknown_logs (
                    id SERIAL PRIMARY KEY,
                    user_id BIGINT NOT NULL,
                    text TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS admins (
                    user_id BIGINT PRIMARY KEY,
                    added_by BIGINT,
                    created_at TEXT NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS bot_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """,
            ]
            for stmt in stmts:
                self._exec(stmt)
        else:
            with self._lock:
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

                        CREATE TABLE IF NOT EXISTS admins (
                            user_id INTEGER PRIMARY KEY,
                            added_by INTEGER,
                            created_at TEXT NOT NULL
                        );

                        CREATE TABLE IF NOT EXISTS bot_settings (
                            key TEXT PRIMARY KEY,
                            value TEXT NOT NULL
                        );
                        """
                    )

    def close(self) -> None:
        """Close the database connection cleanly."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def get_or_create_user(self, user_id: int, tg_name: str) -> dict[str, Any]:
        """Fetch an existing user row or initialize a new one."""
        row = self._fetchone("SELECT * FROM users WHERE user_id = ?", (user_id,))
        if row is None:
            now = _utc_now()
            self._exec(
                """
                INSERT INTO users (user_id, tg_name, custom_name, affinity, mood, pending_context, message_count, updated_at)
                VALUES (?, ?, NULL, 10, 'playful', NULL, 0, ?)
                """,
                (user_id, tg_name, now),
            )
            row = self._fetchone("SELECT * FROM users WHERE user_id = ?", (user_id,))
        elif tg_name and row["tg_name"] != tg_name:
            self._exec(
                "UPDATE users SET tg_name = ?, updated_at = ? WHERE user_id = ?",
                (tg_name, _utc_now(), user_id),
            )
            row = self._fetchone("SELECT * FROM users WHERE user_id = ?", (user_id,))
        assert row is not None
        return row

    def update_user(self, user_id: int, **fields: Any) -> None:
        """Update allowed columns on the users table."""
        allowed = {"tg_name", "custom_name", "affinity", "mood", "pending_context", "message_count"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return
        updates["updated_at"] = _utc_now()
        assignments = ", ".join(f"{col} = ?" for col in updates)
        values = tuple(list(updates.values()) + [user_id])
        self._exec(f"UPDATE users SET {assignments} WHERE user_id = ?", values)

    def set_fact(self, user_id: int, key: str, value: str) -> None:
        """Upsert a user fact."""
        self._exec(
            """
            INSERT INTO facts (user_id, key, value)
            VALUES (?, ?, ?)
            ON CONFLICT (user_id, key) DO UPDATE SET value = excluded.value
            """,
            (user_id, key, value),
        )

    def get_facts(self, user_id: int) -> dict[str, str]:
        """Return all stored facts for a user."""
        rows = self._fetchall("SELECT key, value FROM facts WHERE user_id = ?", (user_id,))
        return {str(row["key"]): str(row["value"]) for row in rows}

    def add_message(self, user_id: int, role: str, text: str, intent: str | None = None) -> None:
        """Append a message to conversation history."""
        self._exec(
            "INSERT INTO messages (user_id, role, text, intent, created_at) VALUES (?, ?, ?, ?, ?)",
            (user_id, role, text, intent, _utc_now()),
        )

    def get_recent_messages(self, user_id: int, limit: int = 10) -> list[dict[str, Any]]:
        """Return the most recent messages in chronological order."""
        rows = self._fetchall(
            "SELECT role, text, intent, created_at FROM messages WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (user_id, limit),
        )
        rows.reverse()
        return rows

    def get_recent_bot_responses(self, user_id: int, limit: int = 5) -> list[str]:
        """Return the last N bot responses to avoid repetitive replies."""
        rows = self._fetchall(
            "SELECT text FROM messages WHERE user_id = ? AND role = 'bot' ORDER BY id DESC LIMIT ?",
            (user_id, limit),
        )
        return [str(row["text"]) for row in rows]

    def add_learned_qa(self, pattern: str, response: str, added_by: int) -> None:
        """Store a newly taught pattern-response pair."""
        self._exec(
            "INSERT INTO learned_qa (pattern, response, added_by, created_at) VALUES (?, ?, ?, ?)",
            (pattern.strip(), response.strip(), added_by, _utc_now()),
        )

    def get_all_learned_qa(self) -> list[dict[str, Any]]:
        """Return all admin-taught Q&A entries."""
        return self._fetchall("SELECT id, pattern, response, added_by, created_at FROM learned_qa ORDER BY id ASC")

    def log_unknown(self, user_id: int, text: str) -> None:
        """Record an unmatched utterance for later review/teaching."""
        self._exec(
            "INSERT INTO unknown_logs (user_id, text, created_at) VALUES (?, ?, ?)",
            (user_id, text, _utc_now()),
        )

    def get_recent_unknowns(self, limit: int = 10) -> list[dict[str, Any]]:
        """Return the most recent unmatched user messages."""
        return self._fetchall(
            "SELECT id, user_id, text, created_at FROM unknown_logs ORDER BY id DESC LIMIT ?",
            (limit,),
        )

    def get_stats(self) -> dict[str, Any]:
        """Return aggregate bot usage metrics for the admin panel."""
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat(timespec="seconds")
        users_row = self._fetchone("SELECT COUNT(*) AS cnt FROM users")
        msgs_row = self._fetchone("SELECT COUNT(*) AS cnt FROM messages")
        msgs_24_row = self._fetchone("SELECT COUNT(*) AS cnt FROM messages WHERE created_at >= ?", (cutoff,))
        learned_row = self._fetchone("SELECT COUNT(*) AS cnt FROM learned_qa")
        return {
            "total_users": int(users_row["cnt"]) if users_row else 0,
            "total_messages": int(msgs_row["cnt"]) if msgs_row else 0,
            "messages_24h": int(msgs_24_row["cnt"]) if msgs_24_row else 0,
            "total_learned": int(learned_row["cnt"]) if learned_row else 0,
            "db_backend": self.db_backend,
        }

    def get_all_user_ids(self) -> list[int]:
        """Return all registered user IDs for admin broadcasts."""
        rows = self._fetchall("SELECT user_id FROM users ORDER BY updated_at DESC")
        return [int(r["user_id"]) for r in rows]

    def add_admin(self, user_id: int, added_by: int) -> None:
        """Persist a dynamically added admin ID."""
        self._exec(
            """
            INSERT INTO admins (user_id, added_by, created_at)
            VALUES (?, ?, ?)
            ON CONFLICT (user_id) DO NOTHING
            """,
            (user_id, added_by, _utc_now()),
        )

    def remove_admin(self, user_id: int) -> bool:
        """Remove a dynamically added admin ID, returning True if existed."""
        existing = self._fetchone("SELECT user_id FROM admins WHERE user_id = ?", (user_id,))
        if existing is None:
            return False
        self._exec("DELETE FROM admins WHERE user_id = ?", (user_id,))
        return True

    def get_db_admins(self) -> set[int]:
        """Return all dynamically added admin IDs from the database."""
        rows = self._fetchall("SELECT user_id FROM admins ORDER BY created_at ASC")
        return {int(r["user_id"]) for r in rows}

    def get_setting(self, key: str, default: str = "") -> str:
        """Fetch a persisted bot setting value."""
        row = self._fetchone("SELECT value FROM bot_settings WHERE key = ?", (key,))
        return str(row["value"]) if row else default

    def set_setting(self, key: str, value: str) -> None:
        """Upsert a persisted bot setting value."""
        self._exec(
            """
            INSERT INTO bot_settings (key, value)
            VALUES (?, ?)
            ON CONFLICT (key) DO UPDATE SET value = excluded.value
            """,
            (key, value),
        )

    def reset_user(self, user_id: int) -> None:
        """Clear a user's facts, message history, and reset profile metrics."""
        self._exec("DELETE FROM facts WHERE user_id = ?", (user_id,))
        self._exec("DELETE FROM messages WHERE user_id = ?", (user_id,))
        self._exec(
            """
            UPDATE users
            SET custom_name = NULL, affinity = 10, mood = 'playful', pending_context = NULL, message_count = 0, updated_at = ?
            WHERE user_id = ?
            """,
            (_utc_now(), user_id),
        )
