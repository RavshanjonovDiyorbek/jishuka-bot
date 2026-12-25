"""Dual-backend (PostgreSQL via pg8000 or SQLite) 3-layer persistence with write-through caching."""

from __future__ import annotations

import json
import logging
import math
import os
import random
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
    """Manages SQLite or PostgreSQL storage for Jishuka's 3-layer memory, caching, and settings."""

    def __init__(self, db_path: str = "data/jishuka.db", database_url: str = "") -> None:
        self.db_path = db_path
        self.database_url = database_url.strip()
        self.is_postgres = self.database_url.startswith(("postgres://", "postgresql://"))
        self.db_backend = "PostgreSQL" if self.is_postgres else "SQLite"
        self._lock = threading.RLock()
        self._conn: Any = None
        self._admins_cache: frozenset[int] = frozenset()
        self._settings_cache: dict[str, str] = {}
        self._connect()
        self._init_schema()
        self._preload_caches()

    def _preload_caches(self) -> None:
        """Warm lock-free caches for admins and settings during startup."""
        admin_rows = self._fetchall("SELECT user_id FROM admins ORDER BY created_at ASC")
        self._admins_cache = frozenset(int(r["user_id"]) for r in admin_rows)
        setting_rows = self._fetchall("SELECT key, value FROM bot_settings")
        self._settings_cache = {str(r["key"]): str(r["value"]) for r in setting_rows}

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
            for attempt in range(3):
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
                    if self.is_postgres and attempt < 2:
                        logger.warning("PostgreSQL exec error (%s), reconnecting (attempt %d)...", err, attempt + 1)
                        self._reconnect_pg()
                        continue
                    raise

    def _fetchone(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        prepared = self._prepare_sql(sql)
        with self._lock:
            for attempt in range(3):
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
                    if self.is_postgres and attempt < 2:
                        logger.warning("PostgreSQL fetchone error (%s), reconnecting (attempt %d)...", err, attempt + 1)
                        self._reconnect_pg()
                        continue
                    raise
        return None

    def _fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        prepared = self._prepare_sql(sql)
        with self._lock:
            for attempt in range(3):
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
                    if self.is_postgres and attempt < 2:
                        logger.warning("PostgreSQL fetchall error (%s), reconnecting (attempt %d)...", err, attempt + 1)
                        self._reconnect_pg()
                        continue
                    raise
        return []

    def _sqlite_columns(self, table: str) -> set[str]:
        rows = self._fetchall(f"PRAGMA table_info({table})")
        return {str(r["name"]) for r in rows}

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
                    valence DOUBLE PRECISION DEFAULT 0.3,
                    tension DOUBLE PRECISION DEFAULT 0.0,
                    pending_context TEXT,
                    message_count INTEGER DEFAULT 0,
                    summary TEXT,
                    last_user_msg_at TEXT,
                    last_proactive_at TEXT,
                    proactive_streak INTEGER DEFAULT 0,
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
                    chat_id BIGINT DEFAULT 0,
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
                """
                CREATE TABLE IF NOT EXISTS episodic_memories (
                    id SERIAL PRIMARY KEY,
                    user_id BIGINT NOT NULL,
                    event_text TEXT NOT NULL,
                    follow_up_at TEXT,
                    done INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS voice_cache (
                    hash TEXT PRIMARY KEY,
                    file_id TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS shared_lore (
                    id SERIAL PRIMARY KEY,
                    user_id BIGINT NOT NULL,
                    trigger_keywords TEXT NOT NULL,
                    lore_text TEXT NOT NULL,
                    last_used_at TEXT,
                    use_count INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS stickers (
                    tag TEXT NOT NULL,
                    file_id TEXT PRIMARY KEY,
                    media_type TEXT DEFAULT 'sticker',
                    set_name TEXT,
                    description TEXT,
                    added_by BIGINT,
                    created_at TEXT NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS reminders (
                    id SERIAL PRIMARY KEY,
                    user_id BIGINT NOT NULL,
                    chat_id BIGINT DEFAULT 0,
                    reminder_text TEXT NOT NULL,
                    remind_at TEXT NOT NULL,
                    done INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS managed_channels (
                    chat_id BIGINT PRIMARY KEY,
                    title TEXT,
                    username TEXT,
                    chat_type TEXT DEFAULT 'channel',
                    added_by BIGINT,
                    auto_comment INTEGER DEFAULT 1,
                    news_enabled INTEGER DEFAULT 1,
                    created_at TEXT NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS message_vectors (
                    message_id BIGINT PRIMARY KEY,
                    user_id BIGINT NOT NULL,
                    vector_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """,
                # Safe migrations for pre-existing tables
                "ALTER TABLE users ADD COLUMN IF NOT EXISTS summary TEXT",
                "ALTER TABLE users ADD COLUMN IF NOT EXISTS last_user_msg_at TEXT",
                "ALTER TABLE users ADD COLUMN IF NOT EXISTS last_proactive_at TEXT",
                "ALTER TABLE users ADD COLUMN IF NOT EXISTS proactive_streak INTEGER DEFAULT 0",
                "ALTER TABLE users ADD COLUMN IF NOT EXISTS valence DOUBLE PRECISION DEFAULT 0.3",
                "ALTER TABLE users ADD COLUMN IF NOT EXISTS tension DOUBLE PRECISION DEFAULT 0.0",
                "ALTER TABLE messages ADD COLUMN IF NOT EXISTS chat_id BIGINT DEFAULT 0",
                "ALTER TABLE stickers ADD COLUMN IF NOT EXISTS media_type TEXT DEFAULT 'sticker'",
                "ALTER TABLE stickers ADD COLUMN IF NOT EXISTS set_name TEXT",
                "ALTER TABLE stickers ADD COLUMN IF NOT EXISTS description TEXT",
                "CREATE INDEX IF NOT EXISTS idx_messages_user_chat_id ON messages (user_id, chat_id, id DESC)",
                "CREATE INDEX IF NOT EXISTS idx_reminders_due ON reminders (done, remind_at)",
                "CREATE INDEX IF NOT EXISTS idx_msg_vectors_user ON message_vectors (user_id, message_id DESC)",
            ]
            for stmt in stmts:
                self._exec(stmt)
            try:
                self._exec(
                    "CREATE INDEX IF NOT EXISTS idx_messages_text_fts ON messages USING GIN (to_tsvector('simple', text))"
                )
            except Exception as err:
                logger.warning("PostgreSQL FTS index creation skipped (%s)", err)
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
                            valence REAL DEFAULT 0.3,
                            tension REAL DEFAULT 0.0,
                            pending_context TEXT,
                            message_count INTEGER DEFAULT 0,
                            summary TEXT,
                            last_user_msg_at TEXT,
                            last_proactive_at TEXT,
                            proactive_streak INTEGER DEFAULT 0,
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
                            chat_id INTEGER DEFAULT 0,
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

                        CREATE TABLE IF NOT EXISTS episodic_memories (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            user_id INTEGER NOT NULL,
                            event_text TEXT NOT NULL,
                            follow_up_at TEXT,
                            done INTEGER DEFAULT 0,
                            created_at TEXT NOT NULL
                        );

                        CREATE TABLE IF NOT EXISTS voice_cache (
                            hash TEXT PRIMARY KEY,
                            file_id TEXT NOT NULL,
                            created_at TEXT NOT NULL
                        );

                        CREATE TABLE IF NOT EXISTS shared_lore (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            user_id INTEGER NOT NULL,
                            trigger_keywords TEXT NOT NULL,
                            lore_text TEXT NOT NULL,
                            last_used_at TEXT,
                            use_count INTEGER DEFAULT 0,
                            created_at TEXT NOT NULL
                        );

                        CREATE TABLE IF NOT EXISTS stickers (
                            tag TEXT NOT NULL,
                            file_id TEXT PRIMARY KEY,
                            media_type TEXT DEFAULT 'sticker',
                            set_name TEXT,
                            description TEXT,
                            added_by INTEGER,
                            created_at TEXT NOT NULL
                        );

                        CREATE TABLE IF NOT EXISTS reminders (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            user_id INTEGER NOT NULL,
                            chat_id INTEGER DEFAULT 0,
                            reminder_text TEXT NOT NULL,
                            remind_at TEXT NOT NULL,
                            done INTEGER DEFAULT 0,
                            created_at TEXT NOT NULL
                        );

                        CREATE TABLE IF NOT EXISTS managed_channels (
                            chat_id INTEGER PRIMARY KEY,
                            title TEXT,
                            username TEXT,
                            chat_type TEXT DEFAULT 'channel',
                            added_by INTEGER,
                            auto_comment INTEGER DEFAULT 1,
                            news_enabled INTEGER DEFAULT 1,
                            created_at TEXT NOT NULL
                        );

                        CREATE TABLE IF NOT EXISTS message_vectors (
                            message_id INTEGER PRIMARY KEY,
                            user_id INTEGER NOT NULL,
                            vector_json TEXT NOT NULL,
                            created_at TEXT NOT NULL
                        );
                        """
                    )

                user_cols = self._sqlite_columns("users")
                for col_name, col_def in (
                    ("summary", "TEXT"),
                    ("last_user_msg_at", "TEXT"),
                    ("last_proactive_at", "TEXT"),
                    ("proactive_streak", "INTEGER DEFAULT 0"),
                    ("valence", "REAL DEFAULT 0.3"),
                    ("tension", "REAL DEFAULT 0.0"),
                ):
                    if col_name not in user_cols:
                        self._exec(f"ALTER TABLE users ADD COLUMN {col_name} {col_def}")

                msg_cols = self._sqlite_columns("messages")
                if "chat_id" not in msg_cols:
                    self._exec("ALTER TABLE messages ADD COLUMN chat_id INTEGER DEFAULT 0")

                sticker_cols = self._sqlite_columns("stickers")
                if "media_type" not in sticker_cols:
                    self._exec("ALTER TABLE stickers ADD COLUMN media_type TEXT DEFAULT 'sticker'")
                if "set_name" not in sticker_cols:
                    self._exec("ALTER TABLE stickers ADD COLUMN set_name TEXT")
                if "description" not in sticker_cols:
                    self._exec("ALTER TABLE stickers ADD COLUMN description TEXT")

                self._exec(
                    "CREATE INDEX IF NOT EXISTS idx_messages_user_chat_id ON messages (user_id, chat_id, id DESC)"
                )
                self._exec(
                    "CREATE INDEX IF NOT EXISTS idx_reminders_due ON reminders (done, remind_at)"
                )
                self._exec(
                    "CREATE INDEX IF NOT EXISTS idx_msg_vectors_user ON message_vectors (user_id, message_id DESC)"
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
                INSERT INTO users (user_id, tg_name, custom_name, affinity, mood, pending_context, message_count, proactive_streak, updated_at)
                VALUES (?, ?, NULL, 10, 'playful', NULL, 0, 0, ?)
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
        allowed = {
            "tg_name",
            "custom_name",
            "affinity",
            "mood",
            "valence",
            "tension",
            "pending_context",
            "message_count",
            "summary",
            "last_user_msg_at",
            "last_proactive_at",
            "proactive_streak",
        }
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

    def add_message(
        self,
        user_id: int,
        role: str,
        text: str,
        intent: str | None = None,
        chat_id: int = 0,
    ) -> None:
        """Append a message to conversation history scoped by user_id and chat_id."""
        self._exec(
            "INSERT INTO messages (user_id, chat_id, role, text, intent, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (user_id, chat_id, role, text, intent, _utc_now()),
        )

    def get_recent_messages(
        self,
        user_id: int,
        limit: int = 12,
        chat_id: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return the most recent messages in chronological order (optionally scoped to chat_id)."""
        if chat_id is None:
            rows = self._fetchall(
                "SELECT role, text, intent, chat_id, created_at FROM messages WHERE user_id = ? ORDER BY id DESC LIMIT ?",
                (user_id, limit),
            )
        else:
            rows = self._fetchall(
                "SELECT role, text, intent, chat_id, created_at FROM messages WHERE user_id = ? AND COALESCE(chat_id, 0) = ? ORDER BY id DESC LIMIT ?",
                (user_id, chat_id, limit),
            )
        rows.reverse()
        return rows

    def get_recent_messages_with_ids(
        self,
        user_id: int,
        limit: int = 12,
        chat_id: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return recent messages including row IDs (used for vector indexing)."""
        if chat_id is None:
            rows = self._fetchall(
                "SELECT id, role, text, intent, chat_id, created_at FROM messages WHERE user_id = ? ORDER BY id DESC LIMIT ?",
                (user_id, limit),
            )
        else:
            rows = self._fetchall(
                "SELECT id, role, text, intent, chat_id, created_at FROM messages WHERE user_id = ? AND COALESCE(chat_id, 0) = ? ORDER BY id DESC LIMIT ?",
                (user_id, chat_id, limit),
            )
        rows.reverse()
        return rows

    def get_recent_group_messages(self, chat_id: int, limit: int = 12) -> list[dict[str, Any]]:
        """Return recent group/comment messages across ALL users with speaker names."""
        rows = self._fetchall(
            """
            SELECT m.user_id, m.role, m.text, m.intent, m.chat_id, m.created_at,
                   COALESCE(u.custom_name, u.tg_name, 'Ishtirokchi') AS speaker
            FROM messages m
            LEFT JOIN users u ON u.user_id = m.user_id
            WHERE COALESCE(m.chat_id, 0) = ?
              AND COALESCE(m.intent, '') != 'gemini_unavailable'
            ORDER BY m.id DESC
            LIMIT ?
            """,
            (chat_id, max(1, min(int(limit), 30))),
        )
        rows.reverse()
        return rows

    def upsert_message_vector(self, user_id: int, message_id: int, vector: list[float]) -> None:
        """Store a compact embedding vector JSON for semantic memory recall."""
        if not vector:
            return
        self._exec(
            """
            INSERT INTO message_vectors (message_id, user_id, vector_json, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT (message_id) DO UPDATE SET vector_json = excluded.vector_json
            """,
            (int(message_id), int(user_id), json.dumps(vector), _utc_now()),
        )

    def get_indexed_message_ids(self, user_id: int, message_ids: list[int]) -> set[int]:
        """Return subset of message_ids that already have stored embeddings."""
        if not message_ids:
            return set()
        placeholders = ", ".join("?" for _ in message_ids)
        rows = self._fetchall(
            f"SELECT message_id FROM message_vectors WHERE user_id = ? AND message_id IN ({placeholders})",
            tuple([int(user_id)] + [int(mid) for mid in message_ids]),
        )
        return {int(r["message_id"]) for r in rows}

    def semantic_search_messages(
        self,
        user_id: int,
        query_vector: list[float],
        limit: int = 4,
        min_score: float = 0.52,
    ) -> list[dict[str, Any]]:
        """Rank a user's embedded messages by cosine similarity."""
        if not query_vector:
            return []
        q_norm = math.sqrt(sum(v * v for v in query_vector))
        if q_norm <= 0.0:
            return []
        rows = self._fetchall(
            """
            SELECT m.id, m.user_id, m.chat_id, m.role, m.text, m.intent, m.created_at, mv.vector_json
            FROM message_vectors mv
            JOIN messages m ON m.id = mv.message_id
            WHERE mv.user_id = ?
            ORDER BY mv.message_id DESC
            LIMIT 80
            """,
            (int(user_id),),
        )
        scored: list[tuple[float, dict[str, Any]]] = []
        for row in rows:
            try:
                vec = json.loads(str(row.pop("vector_json", "[]")))
                if not isinstance(vec, list) or len(vec) != len(query_vector):
                    continue
                dot = sum(float(a) * float(b) for a, b in zip(query_vector, vec))
                v_norm = math.sqrt(sum(float(b) * float(b) for b in vec))
                if v_norm <= 0.0:
                    continue
                score = dot / (q_norm * v_norm)
                if score >= min_score:
                    row["score"] = round(score, 4)
                    scored.append((score, row))
            except Exception:
                continue
        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored[: max(1, min(int(limit), 20))]]

    def get_turn_context(
        self,
        user_id: int,
        tg_name: str,
        chat_id: int = 0,
        msg_limit: int = 12,
    ) -> dict[str, Any]:
        """Fetch user, facts, active episodic memories, and recent messages under one lock acquisition."""
        with self._lock:
            user = self.get_or_create_user(user_id, tg_name)
            facts = self.get_facts(user_id)
            episodic = self.get_active_episodic_memories(user_id, limit=6)
            messages = self.get_recent_messages(user_id, limit=msg_limit, chat_id=chat_id)
            return {
                "user": user,
                "facts": facts,
                "episodic": episodic,
                "messages": messages,
            }

    def get_recent_bot_responses(self, user_id: int, limit: int = 5) -> list[str]:
        """Return the last N bot responses to avoid repetitive replies."""
        rows = self._fetchall(
            "SELECT text FROM messages WHERE user_id = ? AND role = 'bot' ORDER BY id DESC LIMIT ?",
            (user_id, limit),
        )
        return [str(row["text"]) for row in rows]

    def add_episodic_memory(
        self,
        user_id: int,
        event_text: str,
        follow_up_at: str | None = None,
    ) -> None:
        """Store an episodic memory / upcoming event, avoiding exact duplicate active events."""
        cleaned = event_text.strip()
        if not cleaned:
            return
        existing = self._fetchone(
            "SELECT id FROM episodic_memories WHERE user_id = ? AND done = 0 AND event_text = ?",
            (user_id, cleaned),
        )
        if existing is not None:
            if follow_up_at:
                self._exec(
                    "UPDATE episodic_memories SET follow_up_at = ? WHERE id = ?",
                    (follow_up_at, existing["id"]),
                )
            return
        self._exec(
            "INSERT INTO episodic_memories (user_id, event_text, follow_up_at, done, created_at) VALUES (?, ?, ?, 0, ?)",
            (user_id, cleaned, follow_up_at, _utc_now()),
        )

    def get_active_episodic_memories(self, user_id: int, limit: int = 8) -> list[dict[str, Any]]:
        """Return active (not yet followed up / resolved) episodic memories."""
        return self._fetchall(
            "SELECT id, user_id, event_text, follow_up_at, created_at FROM episodic_memories WHERE user_id = ? AND done = 0 ORDER BY id DESC LIMIT ?",
            (user_id, limit),
        )

    def get_due_followups(self, now_iso: str, limit: int = 5) -> list[dict[str, Any]]:
        """Return episodic memories whose follow_up_at timestamp has arrived."""
        return self._fetchall(
            """
            SELECT em.id, em.user_id, em.event_text, em.follow_up_at
            FROM episodic_memories em
            JOIN users u ON u.user_id = em.user_id
            WHERE em.done = 0
              AND em.follow_up_at IS NOT NULL
              AND em.follow_up_at <= ?
              AND COALESCE(u.proactive_streak, 0) < 1
            ORDER BY em.follow_up_at ASC
            LIMIT ?
            """,
            (now_iso, limit),
        )

    def mark_episodic_done(self, memory_id: int) -> None:
        """Mark an episodic memory as followed-up."""
        self._exec("UPDATE episodic_memories SET done = 1 WHERE id = ?", (memory_id,))

    def add_reminder(
        self,
        user_id: int,
        chat_id: int,
        reminder_text: str,
        remind_at: str,
    ) -> None:
        """Schedule an exact-time explicit reminder."""
        cleaned = reminder_text.strip()
        if not cleaned or not remind_at:
            return
        self._exec(
            "INSERT INTO reminders (user_id, chat_id, reminder_text, remind_at, done, created_at) VALUES (?, ?, ?, ?, 0, ?)",
            (user_id, chat_id, cleaned[:240], remind_at, _utc_now()),
        )

    def get_due_reminders(self, now_iso: str, limit: int = 5) -> list[dict[str, Any]]:
        """Return due undelivered explicit reminders ordered by remind_at."""
        return self._fetchall(
            "SELECT id, user_id, chat_id, reminder_text, remind_at FROM reminders "
            "WHERE done = 0 AND remind_at <= ? ORDER BY remind_at ASC LIMIT ?",
            (now_iso, limit),
        )

    def mark_reminder_done(self, reminder_id: int) -> None:
        """Mark an explicit reminder as delivered."""
        self._exec("UPDATE reminders SET done = 1 WHERE id = ?", (reminder_id,))

    def get_proactive_candidates(self) -> list[dict[str, Any]]:
        """Return users eligible for proactive check-ins (proactive_streak == 0)."""
        return self._fetchall(
            """
            SELECT user_id, tg_name, custom_name, mood, last_user_msg_at, last_proactive_at, COALESCE(proactive_streak, 0) AS proactive_streak
            FROM users
            WHERE COALESCE(proactive_streak, 0) < 1
            """
        )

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
        """Persist a dynamically added admin ID and atomically swap lock-free cache."""
        self._exec(
            """
            INSERT INTO admins (user_id, added_by, created_at)
            VALUES (?, ?, ?)
            ON CONFLICT (user_id) DO NOTHING
            """,
            (user_id, added_by, _utc_now()),
        )
        with self._lock:
            self._admins_cache = self._admins_cache | {user_id}

    def remove_admin(self, user_id: int) -> bool:
        """Remove a dynamically added admin ID and atomically swap cache, returning True if existed."""
        existing = self._fetchone("SELECT user_id FROM admins WHERE user_id = ?", (user_id,))
        if existing is None:
            return False
        self._exec("DELETE FROM admins WHERE user_id = ?", (user_id,))
        with self._lock:
            self._admins_cache = self._admins_cache - {user_id}
        return True

    def get_db_admins(self) -> set[int]:
        """Return all dynamically added admin IDs from lock-free preloaded cache."""
        return set(self._admins_cache)

    def get_setting(self, key: str, default: str = "") -> str:
        """Fetch a persisted bot setting value from lock-free preloaded cache."""
        return self._settings_cache.get(key, default)

    def set_setting(self, key: str, value: str) -> None:
        """Upsert a persisted bot setting value and atomically swap lock-free cache."""
        self._exec(
            """
            INSERT INTO bot_settings (key, value)
            VALUES (?, ?)
            ON CONFLICT (key) DO UPDATE SET value = excluded.value
            """,
            (key, value),
        )
        with self._lock:
            updated = dict(self._settings_cache)
            updated[key] = value
            self._settings_cache = updated

    def get_cached_voice(self, voice_hash: str) -> str | None:
        """Look up a previously sent Telegram voice.file_id by synthesis hash."""
        row = self._fetchone("SELECT file_id FROM voice_cache WHERE hash = ?", (voice_hash,))
        return str(row["file_id"]) if row else None

    def set_cached_voice(self, voice_hash: str, file_id: str) -> None:
        """Store a Telegram voice.file_id for instant zero-CPU reuse."""
        self._exec(
            """
            INSERT INTO voice_cache (hash, file_id, created_at)
            VALUES (?, ?, ?)
            ON CONFLICT (hash) DO UPDATE SET file_id = excluded.file_id
            """,
            (voice_hash, file_id, _utc_now()),
        )

    def add_shared_lore(self, user_id: int, trigger_keywords: str, lore_text: str) -> None:
        """Persist an inside joke / shared lore item if not already stored."""
        cleaned_lore = lore_text.strip()
        cleaned_triggers = trigger_keywords.strip().lower()
        if not cleaned_lore or not cleaned_triggers:
            return
        existing = self._fetchone(
            "SELECT id FROM shared_lore WHERE user_id = ? AND lore_text = ?",
            (user_id, cleaned_lore),
        )
        if existing is not None:
            return
        self._exec(
            "INSERT INTO shared_lore (user_id, trigger_keywords, lore_text, use_count, created_at) VALUES (?, ?, ?, 0, ?)",
            (user_id, cleaned_triggers, cleaned_lore, _utc_now()),
        )

    def get_relevant_lore(self, user_id: int, text: str, limit: int = 2) -> list[dict[str, Any]]:
        """Return matching inside jokes for the user's message, respecting cooldown."""
        rows = self._fetchall(
            "SELECT id, trigger_keywords, lore_text, last_used_at, use_count FROM shared_lore WHERE user_id = ? ORDER BY id DESC LIMIT 30",
            (user_id,),
        )
        lowered = text.lower()
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=4)).isoformat(timespec="seconds")
        matches: list[dict[str, Any]] = []
        for row in rows:
            last_used = row.get("last_used_at")
            if last_used and str(last_used) > cutoff:
                continue
            keywords = [kw.strip() for kw in str(row["trigger_keywords"]).split(",") if kw.strip()]
            if any(kw in lowered for kw in keywords):
                matches.append(row)
                if len(matches) >= limit:
                    break
        return matches

    def touch_shared_lore(self, lore_id: int) -> None:
        """Mark a shared lore item as recently referenced."""
        self._exec(
            "UPDATE shared_lore SET last_used_at = ?, use_count = COALESCE(use_count, 0) + 1 WHERE id = ?",
            (_utc_now(), lore_id),
        )

    def add_sticker(
        self,
        tag: str,
        file_id: str,
        added_by: int,
        media_type: str = "sticker",
        set_name: str = "",
        description: str = "",
    ) -> None:
        """Save a sticker or GIF animation file_id under a mood tag, optional pack name, and visual description."""
        clean_tag = tag.strip().lower()
        clean_type = media_type.strip().lower() if media_type else "sticker"
        clean_set = (set_name or "").strip()[:120]
        clean_desc = (description or "").strip()[:140]
        if clean_type not in {"sticker", "animation"}:
            clean_type = "sticker"
        if not clean_tag or not file_id:
            return
        self._exec(
            """
            INSERT INTO stickers (tag, file_id, media_type, set_name, description, added_by, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (file_id) DO UPDATE SET
                tag = excluded.tag,
                media_type = excluded.media_type,
                set_name = COALESCE(NULLIF(excluded.set_name, ''), stickers.set_name),
                description = COALESCE(NULLIF(excluded.description, ''), stickers.description)
            """,
            (clean_tag, file_id, clean_type, clean_set, clean_desc, added_by, _utc_now()),
        )

    def batch_upsert_stickers(self, items: list[tuple[Any, ...]]) -> None:
        """Persist multiple sticker/GIF tag updates with fresh reconnect safety for Neon/PgBouncer."""
        if not items:
            return
        now = _utc_now()
        cleaned: list[tuple[str, str, str, str, str, int, str]] = []
        for entry in items:
            tag = str(entry[0] or "")
            file_id = str(entry[1] or "")
            added_by = int(entry[2])
            media_type = str(entry[3] or "sticker")
            set_name = str(entry[4] or "").strip()[:120] if len(entry) > 4 else ""
            desc = str(entry[5] or "").strip()[:140] if len(entry) > 5 else ""
            ct = tag.strip().lower()
            cm = media_type.strip().lower()
            if cm not in {"sticker", "animation"}:
                cm = "sticker"
            if ct and file_id:
                cleaned.append((ct, file_id, cm, set_name, desc, added_by, now))
        if not cleaned:
            return
        if self.is_postgres:
            # One multi-row upsert avoids dozens of sequential unnamed prepared statements on PgBouncer
            for start in range(0, len(cleaned), 25):
                chunk = cleaned[start : start + 25]
                placeholders = ", ".join("(%s, %s, %s, %s, %s, %s, %s)" for _ in chunk)
                params: list[Any] = []
                for row in chunk:
                    params.extend(row)
                sql = (
                    f"INSERT INTO stickers (tag, file_id, media_type, set_name, description, added_by, created_at) "
                    f"VALUES {placeholders} "
                    f"ON CONFLICT (file_id) DO UPDATE SET "
                    f"tag = EXCLUDED.tag, "
                    f"media_type = EXCLUDED.media_type, "
                    f"set_name = COALESCE(NULLIF(EXCLUDED.set_name, ''), stickers.set_name), "
                    f"description = COALESCE(NULLIF(EXCLUDED.description, ''), stickers.description)"
                )
                with self._lock:
                    for attempt in range(3):
                        try:
                            cur = self._conn.cursor()
                            try:
                                cur.execute(sql, tuple(params))
                            finally:
                                cur.close()
                            break
                        except Exception as err:
                            if attempt < 2:
                                logger.warning("PostgreSQL batch sticker error (%s), reconnecting...", err)
                                self._reconnect_pg()
                                continue
                            raise
            return
        with self._lock:
            with self._conn:
                self._conn.executemany(
                    """
                    INSERT INTO stickers (tag, file_id, media_type, set_name, description, added_by, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT (file_id) DO UPDATE SET
                        tag = excluded.tag,
                        media_type = excluded.media_type,
                        set_name = COALESCE(NULLIF(excluded.set_name, ''), stickers.set_name),
                        description = COALESCE(NULLIF(excluded.description, ''), stickers.description)
                    """,
                    cleaned,
                )

    def get_random_sticker_item(self, tag: str) -> dict[str, str] | None:
        """Pick a random saved sticker or GIF animation item matching tag."""
        rows = self._fetchall(
            "SELECT file_id, COALESCE(media_type, 'sticker') AS media_type, COALESCE(description, '') AS description "
            "FROM stickers WHERE tag = ?",
            (tag.strip().lower(),),
        )
        if not rows:
            return None
        chosen = random.choice(rows)
        mtype = str(chosen.get("media_type") or "sticker").strip().lower() or "sticker"
        item: dict[str, str] = {"file_id": str(chosen["file_id"]), "media_type": mtype}
        desc = str(chosen.get("description") or "").strip()
        if desc:
            item["description"] = desc
        return item

    def get_random_sticker(self, tag: str) -> str | None:
        """Pick a random sticker file_id matching tag."""
        item = self.get_random_sticker_item(tag)
        return item["file_id"] if item else None

    def get_sticker_by_file_id(self, file_id: str) -> dict[str, str] | None:
        """Look up saved sticker/GIF metadata (tag, media_type, set_name, description) by file_id."""
        if not file_id:
            return None
        row = self._fetchone(
            "SELECT tag, file_id, COALESCE(media_type, 'sticker') AS media_type, "
            "COALESCE(set_name, '') AS set_name, COALESCE(description, '') AS description "
            "FROM stickers WHERE file_id = ?",
            (file_id,),
        )
        if not row:
            return None
        return {
            "tag": str(row.get("tag") or ""),
            "file_id": str(row.get("file_id") or ""),
            "media_type": str(row.get("media_type") or "sticker"),
            "set_name": str(row.get("set_name") or ""),
            "description": str(row.get("description") or ""),
        }

    def update_sticker_description(self, file_id: str, description: str) -> None:
        """Persist a visual description for an existing saved sticker/GIF row."""
        clean_desc = (description or "").strip()[:140]
        if not file_id or not clean_desc:
            return
        self._exec(
            "UPDATE stickers SET description = ? WHERE file_id = ?",
            (clean_desc, file_id),
        )

    def delete_stickers_by_tag(self, tag: str) -> int:
        """Delete all saved stickers/GIFs under a tag and return count deleted."""
        clean_tag = tag.strip().lower()
        if not clean_tag:
            return 0
        with self._lock:
            row = self._fetchone("SELECT COUNT(*) AS cnt FROM stickers WHERE tag = ?", (clean_tag,))
            count = int(row["cnt"]) if row else 0
            if count > 0:
                self._exec("DELETE FROM stickers WHERE tag = ?", (clean_tag,))
            return count

    def delete_stickers_by_pack(self, set_name: str) -> int:
        """Delete all saved stickers belonging to a Telegram sticker pack name."""
        clean_set = (set_name or "").strip()
        if not clean_set:
            return 0
        with self._lock:
            row = self._fetchone(
                "SELECT COUNT(*) AS cnt FROM stickers WHERE LOWER(COALESCE(set_name, '')) = LOWER(?)",
                (clean_set,),
            )
            count = int(row["cnt"]) if row else 0
            if count > 0:
                self._exec(
                    "DELETE FROM stickers WHERE LOWER(COALESCE(set_name, '')) = LOWER(?)",
                    (clean_set,),
                )
            return count

    def delete_stickers_by_file_ids(self, file_ids: list[str]) -> int:
        """Delete saved stickers/GIFs matching any of the supplied Telegram file_ids."""
        cleaned = [fid for fid in dict.fromkeys(file_ids) if fid]
        if not cleaned:
            return 0
        deleted = 0
        with self._lock:
            for start in range(0, len(cleaned), 50):
                chunk = cleaned[start : start + 50]
                placeholders = ", ".join("?" for _ in chunk)
                row = self._fetchone(
                    f"SELECT COUNT(*) AS cnt FROM stickers WHERE file_id IN ({placeholders})",
                    tuple(chunk),
                )
                cnt = int(row["cnt"]) if row else 0
                if cnt > 0:
                    self._exec(
                        f"DELETE FROM stickers WHERE file_id IN ({placeholders})",
                        tuple(chunk),
                    )
                    deleted += cnt
        return deleted

    def delete_sticker_by_file_id(self, file_id: str) -> bool:
        """Delete a single saved sticker or GIF by file_id."""
        if not file_id:
            return False
        return self.delete_stickers_by_file_ids([file_id]) > 0

    def delete_all_stickers(self) -> int:
        """Delete ALL saved stickers and GIFs from the database and return count removed."""
        with self._lock:
            row = self._fetchone("SELECT COUNT(*) AS cnt FROM stickers")
            count = int(row["cnt"]) if row else 0
            if count > 0:
                self._exec("DELETE FROM stickers")
            return count

    def list_sticker_packs(self) -> list[dict[str, Any]]:
        """List saved sticker packs with counts (excluding unnamed single stickers/GIFs)."""
        rows = self._fetchall(
            """
            SELECT set_name, COUNT(*) AS cnt
            FROM stickers
            WHERE set_name IS NOT NULL AND TRIM(set_name) != ''
            GROUP BY set_name
            ORDER BY set_name ASC
            """
        )
        return [{"set_name": str(r["set_name"]), "count": int(r["cnt"])} for r in rows]

    def list_sticker_tags(self) -> dict[str, int]:
        """Return counts of saved stickers per tag."""
        rows = self._fetchall("SELECT tag, COUNT(*) AS cnt FROM stickers GROUP BY tag ORDER BY tag ASC")
        return {str(r["tag"]): int(r["cnt"]) for r in rows}

    def list_all_stickers(self) -> list[dict[str, str]]:
        """Return all saved stickers/GIFs for batch visual re-tagging."""
        rows = self._fetchall(
            "SELECT file_id, tag, COALESCE(media_type, 'sticker') AS media_type, "
            "COALESCE(set_name, '') AS set_name, COALESCE(description, '') AS description "
            "FROM stickers ORDER BY created_at ASC"
        )
        return [
            {
                "file_id": str(r["file_id"]),
                "tag": str(r["tag"]),
                "media_type": str(r.get("media_type") or "sticker"),
                "set_name": str(r.get("set_name") or ""),
                "description": str(r.get("description") or ""),
            }
            for r in rows
        ]

    def upsert_managed_channel(
        self,
        chat_id: int,
        title: str,
        username: str,
        chat_type: str,
        added_by: int,
        auto_comment: int = 1,
        news_enabled: int = 1,
    ) -> None:
        """Register or update an admin-owned Telegram channel or group."""
        clean_type = "channel" if str(chat_type).lower() == "channel" else "group"
        self._exec(
            """
            INSERT INTO managed_channels (chat_id, title, username, chat_type, added_by, auto_comment, news_enabled, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (chat_id) DO UPDATE SET
                title = excluded.title,
                username = excluded.username,
                chat_type = excluded.chat_type,
                added_by = excluded.added_by
            """,
            (
                int(chat_id),
                str(title or "")[:160],
                str(username or "").lstrip("@")[:80],
                clean_type,
                int(added_by),
                int(auto_comment),
                int(news_enabled),
                _utc_now(),
            ),
        )

    def remove_managed_channel(self, chat_id: int) -> bool:
        """Delete a managed channel/group row; return True if one existed."""
        with self._lock:
            existing = self._fetchone("SELECT chat_id FROM managed_channels WHERE chat_id = ?", (int(chat_id),))
            if existing is None:
                return False
            self._exec("DELETE FROM managed_channels WHERE chat_id = ?", (int(chat_id),))
            return True

    def get_managed_channel(self, chat_id: int) -> dict[str, Any] | None:
        """Return managed channel/group row or None."""
        return self._fetchone("SELECT * FROM managed_channels WHERE chat_id = ?", (int(chat_id),))

    def list_managed_channels(self, chat_type: str | None = None) -> list[dict[str, Any]]:
        """List registered admin channels/groups, optionally filtered by chat_type."""
        if chat_type:
            return self._fetchall(
                "SELECT * FROM managed_channels WHERE chat_type = ? ORDER BY created_at ASC",
                (chat_type,),
            )
        return self._fetchall("SELECT * FROM managed_channels ORDER BY chat_type ASC, created_at ASC")

    def is_managed_channel(self, chat_id: int, require_auto_comment: bool = True) -> bool:
        """Return True if chat_id is a registered admin channel (and auto_comment is enabled if required)."""
        row = self.get_managed_channel(chat_id)
        if row is None:
            return False
        if require_auto_comment:
            return int(row.get("auto_comment", 1)) == 1
        return True

    def update_managed_channel_flags(
        self,
        chat_id: int,
        auto_comment: int | None = None,
        news_enabled: int | None = None,
    ) -> None:
        """Toggle auto_comment and/or news_enabled flags for a managed channel."""
        row = self.get_managed_channel(chat_id)
        if row is None:
            return
        new_comment = int(row.get("auto_comment", 1)) if auto_comment is None else int(auto_comment)
        new_news = int(row.get("news_enabled", 1)) if news_enabled is None else int(news_enabled)
        self._exec(
            "UPDATE managed_channels SET auto_comment = ?, news_enabled = ? WHERE chat_id = ?",
            (new_comment, new_news, int(chat_id)),
        )

    def search_messages(
        self,
        query: str,
        user_id: int | None = None,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """Hybrid search: exact FTS/ILIKE/LIKE + Uzbek light-stem fallback for agglutinative matches."""
        cleaned = query.strip()
        if not cleaned:
            return []
        safe_limit = max(1, min(int(limit), 50))
        if self.is_postgres:
            if user_id is not None:
                rows = self._fetchall(
                    "SELECT id, user_id, chat_id, role, text, intent, created_at FROM messages "
                    "WHERE user_id = ? AND to_tsvector('simple', text) @@ plainto_tsquery('simple', ?) "
                    "ORDER BY id DESC LIMIT ?",
                    (user_id, cleaned, safe_limit),
                )
                if not rows:
                    rows = self._fetchall(
                        "SELECT id, user_id, chat_id, role, text, intent, created_at FROM messages "
                        "WHERE user_id = ? AND text ILIKE ? ORDER BY id DESC LIMIT ?",
                        (user_id, f"%{cleaned}%", safe_limit),
                    )
            else:
                rows = self._fetchall(
                    "SELECT id, user_id, chat_id, role, text, intent, created_at FROM messages "
                    "WHERE to_tsvector('simple', text) @@ plainto_tsquery('simple', ?) "
                    "ORDER BY id DESC LIMIT ?",
                    (cleaned, safe_limit),
                )
                if not rows:
                    rows = self._fetchall(
                        "SELECT id, user_id, chat_id, role, text, intent, created_at FROM messages "
                        "WHERE text ILIKE ? ORDER BY id DESC LIMIT ?",
                        (f"%{cleaned}%", safe_limit),
                    )
        elif user_id is not None:
            rows = self._fetchall(
                "SELECT id, user_id, chat_id, role, text, intent, created_at FROM messages "
                "WHERE user_id = ? AND LOWER(text) LIKE LOWER(?) ORDER BY id DESC LIMIT ?",
                (user_id, f"%{cleaned}%", safe_limit),
            )
        else:
            rows = self._fetchall(
                "SELECT id, user_id, chat_id, role, text, intent, created_at FROM messages "
                "WHERE LOWER(text) LIKE LOWER(?) ORDER BY id DESC LIMIT ?",
                (f"%{cleaned}%", safe_limit),
            )

        if len(rows) >= safe_limit:
            return rows

        # Uzbek multi-suffix stem fallback catches agglutinative inflections (e.g. kofe <-> kofemizni, kofega)
        from ai_engine.nlp import deep_stem_uz, tokenize

        q_stems = {deep_stem_uz(tok) for tok in tokenize(cleaned) if len(tok) >= 3}
        q_stems = {st for st in q_stems if len(st) >= 3}
        if not q_stems:
            return rows

        seen_ids = {int(r["id"]) for r in rows}
        if user_id is not None:
            pool = self._fetchall(
                "SELECT id, user_id, chat_id, role, text, intent, created_at FROM messages "
                "WHERE user_id = ? AND COALESCE(intent, '') != 'gemini_unavailable' "
                "ORDER BY id DESC LIMIT 250",
                (user_id,),
            )
        else:
            pool = self._fetchall(
                "SELECT id, user_id, chat_id, role, text, intent, created_at FROM messages "
                "WHERE COALESCE(intent, '') != 'gemini_unavailable' "
                "ORDER BY id DESC LIMIT 250",
            )

        stem_hits: list[tuple[int, int, dict[str, Any]]] = []
        for row in pool:
            rid = int(row["id"])
            if rid in seen_ids:
                continue
            tokens = tokenize(str(row.get("text") or ""))
            if not tokens:
                continue
            doc_stems = {deep_stem_uz(t) for t in tokens if len(t) >= 3}
            overlap = len(q_stems & doc_stems)
            if overlap > 0:
                stem_hits.append((overlap, rid, row))

        stem_hits.sort(key=lambda item: (item[0], item[1]), reverse=True)
        for _, _, row in stem_hits[: safe_limit - len(rows)]:
            rows.append(row)
        return rows

    def list_users_overview(self, limit: int = 30) -> list[dict[str, Any]]:
        """Return recent user profiles for the Web Admin Dashboard."""
        safe_limit = max(1, min(int(limit), 100))
        return self._fetchall(
            """
            SELECT user_id, tg_name, custom_name, affinity, mood,
                   COALESCE(valence, 0.3) AS valence,
                   COALESCE(tension, 0.0) AS tension,
                   COALESCE(message_count, 0) AS message_count,
                   summary, last_user_msg_at, updated_at
            FROM users
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (safe_limit,),
        )

    def get_user_detail(self, user_id: int) -> dict[str, Any]:
        """Return full user profile, facts, episodic memories, shared lore, and recent messages."""
        with self._lock:
            user = self._fetchone("SELECT * FROM users WHERE user_id = ?", (user_id,))
            facts = self.get_facts(user_id)
            episodic = self.get_active_episodic_memories(user_id, limit=15)
            lore = self._fetchall(
                "SELECT id, trigger_keywords, lore_text, last_used_at, use_count, created_at "
                "FROM shared_lore WHERE user_id = ? ORDER BY id DESC LIMIT 15",
                (user_id,),
            )
            messages = self.get_recent_messages(user_id, limit=30, chat_id=None)
            return {
                "user": user,
                "facts": facts,
                "episodic": episodic,
                "shared_lore": lore,
                "messages": messages,
            }

    def reset_user(self, user_id: int) -> None:
        """Clear a user's facts, episodic memories, shared lore, vectors, message history, and reset profile metrics."""
        self._exec("DELETE FROM facts WHERE user_id = ?", (user_id,))
        self._exec("DELETE FROM episodic_memories WHERE user_id = ?", (user_id,))
        self._exec("DELETE FROM shared_lore WHERE user_id = ?", (user_id,))
        self._exec("DELETE FROM message_vectors WHERE user_id = ?", (user_id,))
        self._exec("DELETE FROM messages WHERE user_id = ?", (user_id,))
        self._exec(
            """
            UPDATE users
            SET custom_name = NULL, affinity = 10, mood = 'playful', valence = 0.3, tension = 0.0,
                pending_context = NULL, message_count = 0, summary = NULL, proactive_streak = 0, updated_at = ?
            WHERE user_id = ?
            """,
            (_utc_now(), user_id),
        )
