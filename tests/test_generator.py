"""Tests for Gemini prompt construction and model listing (no network calls)."""

from __future__ import annotations

import rag.stage6_generator as generator_module
from rag.stage5_retriever import RetrievedChunk
from rag.stage6_generator import GeminiGenerator


class FakeResponse:
    text = "## Answer\n\n- point"


class FakeModels:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def generate_content(self, model, contents, config=None):
        self.calls.append({"model": model, "contents": contents, "config": config})
        return FakeResponse()

    def list(self):
        return [
            FakeModel("models/gemini-a", ["generateContent"], "Gemini A"),
            FakeModel("models/gemini-b", ["embedContent"], "Gemini B"),
        ]


class FakeModel:
    def __init__(self, name, supported_actions, display_name):
        self.name = name
        self.supported_actions = supported_actions
        self.display_name = display_name
        self.description = ""


class FakeClient:
    def __init__(self, api_key: str) -> None:
        self.api_key = api_key
        self.models = FakeModels()


def make_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="c1",
        text="Application steps: apply through Tansik.",
        similarity=0.9,
        metadata={"college": "Engineering", "university_type": "Public", "student_type": "Regular"},
    )


def test_generate_uses_selected_model_and_missing_facet_note(monkeypatch) -> None:
    client = FakeClient("key")
    monkeypatch.setattr(generator_module.genai, "Client", lambda api_key: client)

    generator = GeminiGenerator("key", model_name="default-model")
    result = generator.generate(
        "How do I apply as an international student?",
        [make_chunk()],
        model_name="chosen-model",
        missing_facets=["International"],
    )

    assert result["answer"] == "## Answer\n\n- point"
    call = client.models.calls[0]
    assert call["model"] == "chosen-model"
    assert "MISSING REQUESTED GROUPS" in call["contents"]
    assert "International students" in call["contents"]
    assert call["config"].system_instruction


def test_generate_without_missing_facets_has_no_warning(monkeypatch) -> None:
    client = FakeClient("key")
    monkeypatch.setattr(generator_module.genai, "Client", lambda api_key: client)

    generator = GeminiGenerator("key", model_name="default-model")
    generator.generate("How do I apply?", [make_chunk()])

    assert "MISSING REQUESTED GROUPS" not in client.models.calls[0]["contents"]
    assert client.models.calls[0]["model"] == "default-model"


def test_list_models_keeps_only_generate_content_models(monkeypatch) -> None:
    client = FakeClient("key")
    monkeypatch.setattr(generator_module.genai, "Client", lambda api_key: client)

    generator = GeminiGenerator("key")
    models = generator.list_models()

    assert [model["id"] for model in models] == ["gemini-a"]
    assert models[0]["display_name"] == "Gemini A"


def test_list_models_without_key_returns_empty() -> None:
    assert GeminiGenerator("").list_models() == []
