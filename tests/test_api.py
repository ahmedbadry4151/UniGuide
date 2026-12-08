"""API contract tests with a fake RAG pipeline (no heavy models)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import api
from rag.stage5_retriever import RetrievedChunk
from rag.store import ChatStore


class FakeGenerator:
    def list_models(self, api_key_override=None):
        return [
            {"id": "model-b", "display_name": "Model B", "description": ""},
            {"id": "model-a", "display_name": "Model A", "description": ""},
        ]

    def is_api_key_configured(self, api_key_override=None) -> bool:
        return True


class FakeEmbedder:
    available = False
    loaded_from = "fake"


class FakeIndexer:
    def get_stats(self):
        return {"total_chunks": 3}


class FakePipeline:
    def __init__(self, db_path) -> None:
        self.store = ChatStore(db_path)
        self.settings = SimpleNamespace(gemini_model="model-a")
        self.generator = FakeGenerator()
        self.embedder = FakeEmbedder()
        self.indexer = FakeIndexer()
        self.last_ask: dict = {}

    def retrieve(self, query, top_k=None, min_similarity=None, university_type=None, student_type=None):
        return [
            RetrievedChunk(
                chunk_id="c1",
                text="retrieved chunk",
                similarity=0.9,
                metadata={"college": "Engineering"},
            )
        ]

    def ask(
        self,
        query,
        top_k=None,
        min_similarity=None,
        university_type=None,
        student_type=None,
        use_ai=True,
        api_key_override=None,
        model_name=None,
    ):
        self.last_ask = {
            "query": query,
            "use_ai": use_ai,
            "model_name": model_name,
            "top_k": top_k,
        }
        return {
            "question": query,
            "answer": "## Answer\n\n- point",
            "language": "en",
            "grounded": True,
            "reason": "answered_from_context",
            "mode": "ai" if use_ai else "no_ai",
            "use_ai": use_ai,
            "model": model_name if use_ai else None,
            "cached": False,
            "retrieval_cached": False,
            "sources": [],
        }


@pytest.fixture()
def api_client(tmp_path):
    old_pipeline = api._pipeline
    old_factory = api.SVURagPipeline
    fake = FakePipeline(tmp_path / "history.db")
    api._pipeline = fake
    api.SVURagPipeline = lambda settings=None: fake

    with TestClient(api.app) as client:
        yield client, fake

    api._pipeline = old_pipeline
    api.SVURagPipeline = old_factory


def test_root_info_endpoint(api_client) -> None:
    client, _ = api_client
    response = client.get("/api")
    assert response.status_code == 200
    assert response.json()["service"].startswith("SVU")


def test_health_and_models(api_client) -> None:
    client, _ = api_client

    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["gemini_model"] == "model-a"
    assert health["gemini_api_key_configured"] is True
    assert health["cache"]["entries"] == 0

    models = client.get("/models").json()
    assert models["default"] == "model-a"
    assert models["source"] == "api"
    assert [model["id"] for model in models["models"]] == ["model-a", "model-b"]


def test_ask_passes_options_and_saves_history(api_client) -> None:
    client, fake = api_client

    response = client.post(
        "/ask",
        json={"question": "How to apply?", "use_ai": False, "model": "model-b", "top_k": 2},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["conversation_id"]
    assert fake.last_ask == {
        "query": "How to apply?",
        "use_ai": False,
        "model_name": "model-b",
        "top_k": 2,
    }

    conversation = client.get(f"/history/{data['conversation_id']}").json()
    assert [message["role"] for message in conversation["messages"]] == ["user", "assistant"]
    assert conversation["messages"][1]["content"] == "## Answer\n\n- point"


def test_ask_unknown_conversation_returns_404(api_client) -> None:
    client, _ = api_client
    response = client.post("/ask", json={"question": "Q?", "conversation_id": "missing"})
    assert response.status_code == 404


def test_retrieve_endpoint(api_client) -> None:
    client, _ = api_client
    data = client.post("/retrieve", json={"question": "Q?"}).json()
    assert data["count"] == 1
    assert data["chunks"][0]["chunk_id"] == "c1"


def test_history_endpoints(api_client) -> None:
    client, _ = api_client

    created = client.post("/history", json={"title": "Test conversation"}).json()
    assert created["title"] == "Test conversation"
    assert client.get("/history").json()["conversations"][0]["id"] == created["id"]

    renamed = client.patch(f"/history/{created['id']}", json={"title": "Renamed"}).json()
    assert renamed["conversation"]["title"] == "Renamed"

    assert client.delete(f"/history/{created['id']}").json()["deleted"] is True
    assert client.get(f"/history/{created['id']}").status_code == 404


def test_cache_admin_endpoints(api_client) -> None:
    client, _ = api_client
    assert client.get("/cache/stats").json()["entries"] == 0
    assert client.delete("/cache").json()["deleted_entries"] == 0


def test_new_ui_is_served_at_root(api_client) -> None:
    client, _ = api_client

    index = client.get("/")
    assert index.status_code == 200
    assert "UniGuide" in index.text
    assert "model-picker" in index.text

    assert client.get("/app.js").status_code == 200
    assert client.get("/styles.css").status_code == 200
