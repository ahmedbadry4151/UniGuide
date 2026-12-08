"""Tests for intent-aware smart retrieval (college + university/student facets)."""

from __future__ import annotations

from typing import Any

from rag.stage5_retriever import (
    Retriever,
    canonical_college_key,
    missing_facets,
    parse_query_intent,
)


class FakeEmbedder:
    available = False

    def embed_query(self, query: str) -> list[float]:  # pragma: no cover - not used
        raise AssertionError("vector path should not be used in these tests")


class FakeCollection:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def count(self) -> int:
        return len(self.rows)

    def get(self, where=None, include=None) -> dict[str, Any]:
        return {
            "ids": [row["id"] for row in self.rows],
            "documents": [row["text"] for row in self.rows],
            "metadatas": [row["metadata"] for row in self.rows],
        }

    def query(self, **kwargs):  # pragma: no cover - not used
        raise AssertionError("vector path should not be used in these tests")


class FakeIndexer:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.collection = FakeCollection(rows)

    def get_collection(self) -> FakeCollection:
        return self.collection


def row(
    row_id: str,
    text: str,
    college: str,
    university_type: str,
    student_type: str,
) -> dict[str, Any]:
    return {
        "id": row_id,
        "text": text,
        "metadata": {
            "college": college,
            "university_type": university_type,
            "student_type": student_type,
            "language": "ar",
            "source_file": "test.json",
        },
    }


def make_rows(*, medicine_international: bool = False) -> list[dict[str, Any]]:
    rows = [
        row(
            "med-public-regular",
            "كلية الطب بجامعة جنوب الوادي الحكومية: شروط التقديم والمستندات المطلوبة للطلاب المصريين.",
            "كلية الطب (جامعة جنوب الوادي الحكومية - SVU)",
            "حكومية",
            "مصري / انتظام",
        ),
        row(
            "med-national-regular",
            "كلية الطب بجامعة جنوب الوادي الأهلية: شروط التقديم للطلاب المصريين.",
            "كلية الطب (جامعة جنوب الوادي الأهلية - SVNU)",
            "أهلية",
            "مصري / انتظام",
        ),
        row(
            "eng-public-regular",
            "كلية الهندسة بجامعة جنوب الوادي الحكومية: شروط التقديم للطلاب المصريين.",
            "كلية الهندسة (جامعة جنوب الوادي الحكومية - SVU)",
            "حكومية",
            "مصري / انتظام",
        ),
        row(
            "eng-public-international",
            "كلية الهندسة بجامعة جنوب الوادي الحكومية: إجراءات التقديم للطلاب الوافدين والأجانب.",
            "كلية الهندسة (جامعة جنوب الوادي الحكومية - SVU)",
            "حكومية",
            "وافد / أجنبي",
        ),
    ]
    if medicine_international:
        rows.append(
            row(
                "med-national-international",
                "كلية الطب بجامعة جنوب الوادي الأهلية: إجراءات القبول للطلاب الوافدين.",
                "كلية الطب (جامعة جنوب الوادي الأهلية - SVNU)",
                "أهلية",
                "وافد / أجنبي",
            )
        )
    return rows


def make_retriever(rows: list[dict[str, Any]]) -> Retriever:
    return Retriever(
        embedder=FakeEmbedder(),
        indexer=FakeIndexer(rows),
        default_top_k=10,
        min_similarity=0.69,
    )


def test_parse_query_intent_facets() -> None:
    broad = parse_query_intent("كلية الطب")
    assert broad.college_targets
    assert broad.requested_facets == ()

    assert parse_query_intent("طب الأهلية").university == "National"
    assert parse_query_intent("طب الحكومي").university == "Public"
    assert parse_query_intent("الوافدين").student == "International"
    assert parse_query_intent("الطلاب المصريين").student == "Regular"

    both = parse_query_intent("طب الأهلية للوافدين")
    assert both.university == "National"
    assert both.student == "International"


def test_dental_query_matches_dental_college_not_medicine() -> None:
    intent = parse_query_intent("طب الأسنان")
    assert any("dental" in target.lower() or "أسنان" in target for target in intent.college_targets)


def test_broad_college_query_returns_all_available_groups() -> None:
    retriever = make_retriever(make_rows(medicine_international=True))
    chunks = retriever.retrieve("كلية الطب", top_k=10)

    assert chunks
    assert all("الطب" in chunk.metadata["college"] for chunk in chunks)
    groups = {(c.metadata["university_type"], c.metadata["student_type"]) for c in chunks}
    assert len(groups) == 3


def test_broad_college_query_diversifies_top_k() -> None:
    retriever = make_retriever(make_rows(medicine_international=True))
    chunks = retriever.retrieve("كلية الطب", top_k=3)
    groups = {(c.metadata["university_type"], c.metadata["student_type"]) for c in chunks}
    assert len(groups) == 3


def test_national_facet_restricts_results() -> None:
    retriever = make_retriever(make_rows())
    chunks = retriever.retrieve("طب الأهلية", top_k=10)
    assert chunks
    assert all(chunk.metadata["university_type"] == "أهلية" for chunk in chunks)


def test_public_facet_restricts_results() -> None:
    retriever = make_retriever(make_rows())
    chunks = retriever.retrieve("طب الحكومي", top_k=10)
    assert chunks
    assert all(chunk.metadata["university_type"] == "حكومية" for chunk in chunks)


def test_international_facet_only() -> None:
    retriever = make_retriever(make_rows())
    chunks = retriever.retrieve("الوافدين", top_k=10)
    assert chunks
    assert all("وافد" in chunk.metadata["student_type"] for chunk in chunks)


def test_international_facet_for_medicine_returns_international_only() -> None:
    retriever = make_retriever(make_rows(medicine_international=True))
    chunks = retriever.retrieve("طب الوافدين", top_k=10)
    assert chunks
    assert all("وافد" in chunk.metadata["student_type"] for chunk in chunks)
    assert all("الطب" in chunk.metadata["college"] for chunk in chunks)


def test_missing_facet_falls_back_to_college_results() -> None:
    retriever = make_retriever(make_rows())
    intent = parse_query_intent("طب الوافدين")
    chunks = retriever.retrieve("طب الوافدين", top_k=10)

    assert chunks
    assert all("الطب" in chunk.metadata["college"] for chunk in chunks)
    assert missing_facets(chunks, intent) == ["International"]


def test_known_college_without_data_returns_nothing() -> None:
    retriever = make_retriever(make_rows())
    assert retriever.retrieve("كلية الصيدلة", top_k=10) == []


def test_near_duplicate_chunks_are_removed() -> None:
    base = (
        "كلية الطب بجامعة جنوب الوادي الأهلية: إجراءات القبول للطلاب الوافدين "
        "تشمل التقديم الإلكتروني والكشف الطبي."
    )
    rows = [
        row("dup-1", base, "كلية الطب (جامعة جنوب الوادي الأهلية - SVNU)", "أهلية", "وافد / أجنبي"),
        row("dup-2", base + " ويُسدد الرسم.", "كلية الطب (جامعة جنوب الوادي الأهلية - SVNU)", "أهلية", "وافد / أجنبي"),
        row(
            "distinct",
            "كلية الطب بجامعة جنوب الوادي الأهلية: المصروفات السنوية للوافدين وطرق السداد الإلكتروني.",
            "كلية الطب (جامعة جنوب الوادي الأهلية - SVNU)",
            "أهلية",
            "وافد / أجنبي",
        ),
    ]
    chunks = make_retriever(rows).retrieve("طب الوافدين", top_k=10)
    ids = {chunk.chunk_id for chunk in chunks}
    assert "dup-1" in ids
    assert "dup-2" not in ids
    assert "distinct" in ids


def test_canonical_college_key_distinguishes_vet_from_medicine() -> None:
    assert canonical_college_key("كلية الطب البيطري (SVU)") != canonical_college_key("كلية الطب (SVU)")
