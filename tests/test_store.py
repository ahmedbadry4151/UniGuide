"""Tests for the persistent chat history + query cache store."""

from __future__ import annotations

import os
import sqlite3

from rag.store import DEFAULT_CONVERSATION_TITLE, build_cache_key, normalize_question


def test_normalize_question_collapses_arabic_variants() -> None:
    assert normalize_question("إزاي أقدّم؟") == normalize_question("ازاي اقدم")


def test_cache_key_depends_on_retrieval_options() -> None:
    base = build_cache_key("question", 6, 0.69)
    assert base == build_cache_key("question", 6, 0.69)
    assert base != build_cache_key("question", 3, 0.69)
    assert base != build_cache_key("question", 6, 0.5)
    assert base != build_cache_key("question", 6, 0.69, university_type="Public")
    assert base != build_cache_key("question", 6, 0.69, student_type="International")


def test_conversation_crud_and_auto_title(tmp_store) -> None:
    conversation = tmp_store.create_conversation()
    assert conversation["title"] == DEFAULT_CONVERSATION_TITLE

    tmp_store.add_message(conversation["id"], "user", "كيف أقدم في كلية الهندسة؟")
    summary = tmp_store.get_conversation_summary(conversation["id"])
    assert summary is not None
    assert summary["message_count"] == 1
    assert summary["title"].startswith("كيف أقدم")

    assert tmp_store.rename_conversation(conversation["id"], "عنوان جديد")
    assert tmp_store.list_conversations()[0]["title"] == "عنوان جديد"

    assert tmp_store.delete_conversation(conversation["id"])
    assert tmp_store.get_conversation(conversation["id"]) is None
    assert tmp_store.delete_conversation(conversation["id"]) is False


def test_delete_conversation_cascades_messages(tmp_store) -> None:
    conversation = tmp_store.create_conversation()
    tmp_store.add_message(conversation["id"], "user", "hello")
    tmp_store.delete_conversation(conversation["id"])

    with sqlite3.connect(tmp_store.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 0


def test_cache_roundtrip_and_stats(tmp_store) -> None:
    key = build_cache_key("Question", 6, 0.69)
    assert tmp_store.get_cache(key) is None

    chunks = [{"chunk_id": "c1", "text": "chunk", "similarity": 0.9, "metadata": {}}]
    tmp_store.save_cache_chunks(key, "Question", chunks)
    tmp_store.save_cache_answer(key, "noai", {"answer": "template answer"})
    tmp_store.save_cache_answer(key, "ai", {"answer": "ai answer"}, ai_model="model-a")

    entry = tmp_store.get_cache(key)
    assert entry is not None
    assert entry["chunks"] == chunks
    assert entry["noai_answer"]["answer"] == "template answer"
    assert entry["ai_answer"]["answer"] == "ai answer"
    assert entry["ai_model"] == "model-a"

    tmp_store.mark_cache_hit(key)
    stats = tmp_store.cache_stats()
    assert stats["entries"] == 1
    assert stats["total_hits"] == 1
    assert stats["ai_answers"] == 1
    assert stats["noai_answers"] == 1

    assert tmp_store.clear_cache() == 1
    assert tmp_store.get_cache(key) is None


def test_schema_self_heals_when_db_file_is_deleted(tmp_store) -> None:
    """Regression: deleting the DB while the process runs used to raise 'no such table'."""
    tmp_store.create_conversation("before delete")

    for suffix in ("", "-wal", "-shm"):
        try:
            os.remove(str(tmp_store.db_path) + suffix)
        except FileNotFoundError:
            pass

    # Any operation must recreate the schema instead of raising.
    assert tmp_store.cache_stats()["entries"] == 0
    healed = tmp_store.create_conversation("after heal")
    assert healed["title"] == "after heal"
    assert len(tmp_store.get_conversation(healed["id"])["messages"]) == 0
