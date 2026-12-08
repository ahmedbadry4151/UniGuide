"""Pipeline tests for caching, the AI toggle, and model selection (no real models)."""

from __future__ import annotations

from types import SimpleNamespace

from rag.pipeline import SVURagPipeline
from rag.stage5_retriever import RetrievedChunk
from rag.store import ChatStore


def make_chunk(chunk_id: str = "c1") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text="Application steps: apply through Tansik then submit documents to the college.",
        similarity=0.9,
        metadata={
            "college": "Faculty of Engineering (SVU)",
            "university_type": "Public",
            "student_type": "Regular",
            "source_file": "part3_svu_public.json",
        },
    )


class FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks
        self.calls: list[dict] = []

    def retrieve(self, **kwargs) -> list[RetrievedChunk]:
        self.calls.append(kwargs)
        return list(self.chunks)


class FakeGenerator:
    def __init__(self) -> None:
        self.calls: list[str | None] = []
        self.missing_facets: list[list[str]] = []

    def generate(self, query, chunks, api_key_override=None, model_name=None, missing_facets=None):
        self.calls.append(model_name)
        self.missing_facets.append(list(missing_facets or []))
        return {
            "answer": f"AI answer from {model_name}",
            "language": "en",
            "grounded": True,
            "reason": "answered_from_context",
        }


def make_pipeline(tmp_path, chunks: list[RetrievedChunk] | None = None) -> SVURagPipeline:
    pipeline = SVURagPipeline.__new__(SVURagPipeline)
    pipeline.settings = SimpleNamespace(
        cache_enabled=True,
        top_k=6,
        min_similarity_score=0.69,
        gemini_model="default-model",
    )
    pipeline.store = ChatStore(tmp_path / "history.db")
    pipeline.retriever = FakeRetriever([make_chunk()] if chunks is None else chunks)
    pipeline.generator = FakeGenerator()
    pipeline.embedder = SimpleNamespace(available=False)
    return pipeline


def test_retrieve_caches_chunks(tmp_path) -> None:
    pipeline = make_pipeline(tmp_path)
    first = pipeline.retrieve("question")
    second = pipeline.retrieve("question")

    assert len(pipeline.retriever.calls) == 1
    assert first[0].chunk_id == second[0].chunk_id


def test_retrieve_cache_is_parameter_sensitive(tmp_path) -> None:
    pipeline = make_pipeline(tmp_path)
    pipeline.retrieve("question", top_k=2)
    pipeline.retrieve("question", top_k=3)
    assert len(pipeline.retriever.calls) == 2


def test_no_ai_mode_uses_template_without_calling_generator(tmp_path) -> None:
    pipeline = make_pipeline(tmp_path)
    result = pipeline.ask("How do I apply?", use_ai=False)

    assert result["mode"] == "no_ai"
    assert result["use_ai"] is False
    assert pipeline.generator.calls == []
    assert "### Extracted information" in result["answer"]
    assert result["sources"]


def test_ai_answer_is_cached_per_model(tmp_path) -> None:
    pipeline = make_pipeline(tmp_path)

    first = pipeline.ask("question", use_ai=True, model_name="model-a")
    second = pipeline.ask("question", use_ai=True, model_name="model-a")
    third = pipeline.ask("question", use_ai=True, model_name="model-b")

    assert pipeline.generator.calls == ["model-a", "model-b"]
    assert first["cached"] is False
    assert second["cached"] is True
    assert second["model"] == "model-a"
    assert third["cached"] is False
    assert third["model"] == "model-b"
    assert second["pipeline_stages"][-1] == "6_generate(cache_hit)"


def test_no_chunks_returns_fallback_without_generation(tmp_path) -> None:
    pipeline = make_pipeline(tmp_path, chunks=[])
    result = pipeline.ask("question", use_ai=True)

    assert result["grounded"] is False
    assert result["reason"] == "no_relevant_chunks"
    assert result["sources"] == []
    assert pipeline.generator.calls == []


def test_disabled_cache_always_retrieves(tmp_path) -> None:
    pipeline = make_pipeline(tmp_path)
    pipeline.settings.cache_enabled = False
    pipeline.retrieve("question")
    pipeline.retrieve("question")
    assert len(pipeline.retriever.calls) == 2

def test_missing_requested_facet_is_reported_to_the_generator(tmp_path) -> None:
    pipeline = make_pipeline(tmp_path)
    result = pipeline.ask("طب الوافدين", use_ai=True)

    assert result["requested_facets"] == ["International"]
    assert result["missing_facets"] == ["International"]
    assert pipeline.generator.missing_facets == [["International"]]


def test_missing_requested_facet_adds_a_warning_to_the_template(tmp_path) -> None:
    pipeline = make_pipeline(tmp_path)
    result = pipeline.ask("طب الوافدين", use_ai=False)

    assert result["missing_facets"] == ["International"]
    assert "لم أجد بيانات مطابقة لطلبك" in result["answer"]
