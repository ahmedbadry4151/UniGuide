"""Persistent local storage for chat history and query caching (SQLite, stdlib only).

Two concerns live here:

* ``conversations`` / ``messages``: the saved chat history shown in the sidebar.
* ``query_cache``: normalized-question cache that stores retrieved chunks and the
  generated answer so a repeated question never calls Gemini (or ChromaDB) again.

The database is a single local file (``chat_history.db`` by default). A fresh
SQLite connection is opened per operation, which keeps the store safe to use
from FastAPI's thread-pool workers without sharing connection state.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TASHKEEL_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
PUNCT_RE = re.compile(r"[؟?،,؛;:\.!！«»\"'“”‘’()\[\]{}<>/\\|_\-]+")
NON_WORD_RE = re.compile(r"[^\w\u0600-\u06FF]+", re.UNICODE)
SPACE_RE = re.compile(r"\s+")

DEFAULT_CONVERSATION_TITLE = "محادثة جديدة"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize_question(question: str) -> str:
    """Normalize a question so equivalent phrasings share one cache entry."""
    text = (question or "").strip().lower()
    text = TASHKEEL_RE.sub("", text)
    text = PUNCT_RE.sub(" ", text)
    text = (
        text.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ة", "ه")
        .replace("ى", "ي")
    )
    text = NON_WORD_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()


def build_cache_key(
    question: str,
    top_k: int,
    min_similarity: float,
    university_type: str | None = None,
    student_type: str | None = None,
) -> str:
    payload = {
        "v": 4,
        "q": normalize_question(question),
        "k": int(top_k),
        "s": round(float(min_similarity), 4),
        "u": university_type or "",
        "t": student_type or "",
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def make_title(question: str, max_len: int = 80) -> str:
    title = SPACE_RE.sub(" ", (question or "").strip())
    if not title:
        return DEFAULT_CONVERSATION_TITLE
    return title[:max_len] + ("…" if len(title) > max_len else "")


def _loads(raw: str | None) -> Any:
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS conversations (
    id         TEXT PRIMARY KEY,
    title      TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL,
    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content         TEXT NOT NULL,
    mode            TEXT,
    sources         TEXT,
    language        TEXT,
    grounded        INTEGER,
    cached          INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_messages_conversation
    ON messages(conversation_id, id);

CREATE TABLE IF NOT EXISTS query_cache (
    cache_key    TEXT PRIMARY KEY,
    question     TEXT NOT NULL,
    chunks       TEXT NOT NULL DEFAULT '[]',
    ai_answer    TEXT,
    noai_answer  TEXT,
    ai_model     TEXT,
    hits         INTEGER NOT NULL DEFAULT 0,
    created_at   TEXT NOT NULL,
    last_used_at TEXT NOT NULL
);
"""

_SCHEMA_TABLES = ("conversations", "messages", "query_cache")


class ChatStore:
    """SQLite-backed chat history + query cache."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._ensure_schema()

    # ------------------------------------------------------------------ setup
    def _open(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        return conn

    @staticmethod
    def _schema_ok(conn: sqlite3.Connection) -> bool:
        placeholders = ",".join("?" for _ in _SCHEMA_TABLES)
        found = conn.execute(
            f"SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name IN ({placeholders})",
            _SCHEMA_TABLES,
        ).fetchone()[0]
        return int(found) == len(_SCHEMA_TABLES)

    def _ensure_schema(self) -> None:
        """Create the schema at startup (safe when the DB file already exists)."""
        with self._lock, closing(self._open()) as conn:
            if not self._schema_ok(conn):
                conn.executescript(_SCHEMA_SQL)

    def _connect(self) -> sqlite3.Connection:
        """Open a connection, self-healing the schema if the DB file was reset."""
        conn = self._open()
        try:
            if not self._schema_ok(conn):
                # Another process/thread may have deleted or replaced the DB file
                # while this one was running (which used to raise "no such table").
                with self._lock:
                    if not self._schema_ok(conn):
                        conn.executescript(_SCHEMA_SQL)
            return conn
        except Exception:
            conn.close()
            raise

    # ------------------------------------------------------------- history API
    def create_conversation(self, title: str | None = None) -> dict[str, Any]:
        conv_id = uuid.uuid4().hex
        now = utc_now()
        clean_title = (title or "").strip()[:120] or DEFAULT_CONVERSATION_TITLE
        with self._lock, closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (conv_id, clean_title, now, now),
            )
        return self.get_conversation_summary(conv_id) or {
            "id": conv_id,
            "title": clean_title,
            "created_at": now,
            "updated_at": now,
            "message_count": 0,
        }

    def get_conversation_summary(self, conversation_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count
                FROM conversations c WHERE c.id = ?
                """,
                (conversation_id,),
            ).fetchone()
        return dict(row) if row else None

    def list_conversations(self, limit: int = 100) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count,
                       (SELECT m.content FROM messages m
                         WHERE m.conversation_id = c.id AND m.role = 'user'
                         ORDER BY m.id LIMIT 1) AS preview
                FROM conversations c
                ORDER BY c.updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        summary = self.get_conversation_summary(conversation_id)
        if summary is None:
            return None
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id",
                (conversation_id,),
            ).fetchall()
        messages: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["sources"] = _loads(item.get("sources")) or []
            if item.get("grounded") is not None:
                item["grounded"] = bool(item["grounded"])
            item["cached"] = bool(item.get("cached"))
            messages.append(item)
        summary["messages"] = messages
        return summary

    def rename_conversation(self, conversation_id: str, title: str) -> bool:
        clean_title = title.strip()[:120]
        if not clean_title:
            return False
        with self._lock, closing(self._connect()) as conn, conn:
            cur = conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (clean_title, utc_now(), conversation_id),
            )
        return cur.rowcount > 0

    def delete_conversation(self, conversation_id: str) -> bool:
        with self._lock, closing(self._connect()) as conn, conn:
            cur = conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
        return cur.rowcount > 0

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        *,
        mode: str | None = None,
        sources: list[dict[str, Any]] | None = None,
        language: str | None = None,
        grounded: bool | None = None,
        cached: bool = False,
    ) -> dict[str, Any]:
        now = utc_now()
        sources_json = json.dumps(sources or [], ensure_ascii=False)
        with self._lock, closing(self._connect()) as conn, conn:
            cur = conn.execute(
                """
                INSERT INTO messages
                    (conversation_id, role, content, mode, sources, language, grounded, cached, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    role,
                    content,
                    mode,
                    sources_json,
                    language,
                    None if grounded is None else int(bool(grounded)),
                    int(bool(cached)),
                    now,
                ),
            )
            message_id = cur.lastrowid
            # Keep the sidebar preview fresh and auto-title the first question.
            row = conn.execute(
                "SELECT title FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            if row and role == "user" and row["title"] == DEFAULT_CONVERSATION_TITLE:
                conn.execute(
                    "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                    (make_title(content), now, conversation_id),
                )
            else:
                conn.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    (now, conversation_id),
                )
        return {
            "id": message_id,
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "mode": mode,
            "sources": sources or [],
            "language": language,
            "grounded": grounded,
            "cached": bool(cached),
            "created_at": now,
        }

    # --------------------------------------------------------------- cache API
    def get_cache(self, cache_key: str) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM query_cache WHERE cache_key = ?", (cache_key,)
            ).fetchone()
        if row is None:
            return None
        return {
            "cache_key": row["cache_key"],
            "question": row["question"],
            "chunks": _loads(row["chunks"]) or [],
            "ai_answer": _loads(row["ai_answer"]),
            "noai_answer": _loads(row["noai_answer"]),
            "ai_model": row["ai_model"],
            "hits": row["hits"],
            "created_at": row["created_at"],
            "last_used_at": row["last_used_at"],
        }

    def save_cache_chunks(
        self, cache_key: str, question: str, chunks: list[dict[str, Any]]
    ) -> None:
        now = utc_now()
        chunks_json = json.dumps(chunks, ensure_ascii=False)
        with self._lock, closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO query_cache (cache_key, question, chunks, created_at, last_used_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    question = excluded.question,
                    chunks = excluded.chunks
                """,
                (cache_key, question, chunks_json, now, now),
            )

    def save_cache_answer(
        self,
        cache_key: str,
        mode: str,
        answer: dict[str, Any],
        *,
        ai_model: str | None = None,
    ) -> None:
        now = utc_now()
        answer_json = json.dumps(answer, ensure_ascii=False)
        column = "ai_answer" if mode == "ai" else "noai_answer"
        with self._lock, closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO query_cache
                    (cache_key, question, chunks, %s, ai_model, created_at, last_used_at)
                VALUES (?, '', '[]', ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    %s = excluded.%s,
                    ai_model = COALESCE(excluded.ai_model, query_cache.ai_model),
                    last_used_at = excluded.last_used_at
                """
                % (column, column, column),
                (cache_key, answer_json, ai_model, now, now),
            )

    def mark_cache_hit(self, cache_key: str) -> None:
        with self._lock, closing(self._connect()) as conn, conn:
            conn.execute(
                "UPDATE query_cache SET hits = hits + 1, last_used_at = ? WHERE cache_key = ?",
                (utc_now(), cache_key),
            )

    def cache_stats(self) -> dict[str, Any]:
        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS entries,
                       COALESCE(SUM(hits), 0) AS total_hits,
                       COALESCE(SUM(CASE WHEN ai_answer IS NOT NULL THEN 1 ELSE 0 END), 0) AS ai_answers,
                       COALESCE(SUM(CASE WHEN noai_answer IS NOT NULL THEN 1 ELSE 0 END), 0) AS noai_answers
                FROM query_cache
                """
            ).fetchone()
        return dict(row) if row else {"entries": 0, "total_hits": 0, "ai_answers": 0, "noai_answers": 0}

    def clear_cache(self) -> int:
        with self._lock, closing(self._connect()) as conn, conn:
            cur = conn.execute("DELETE FROM query_cache")
        return cur.rowcount
