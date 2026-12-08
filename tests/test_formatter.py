"""Tests for the no-AI Markdown template formatter."""

from __future__ import annotations

from rag.formatter import format_template_answer
from rag.stage5_retriever import RetrievedChunk


def make_chunk(
    text: str,
    *,
    chunk_id: str = "chunk-1",
    college: str = "كلية الهندسة (جامعة جنوب الوادي الحكومية - SVU)",
    university_type: str = "حكومية",
    student_type: str = "مصري / انتظام",
    source_file: str = "part3_svu_public_ar.json",
    similarity: float = 0.91,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        similarity=similarity,
        metadata={
            "college": college,
            "university_type": university_type,
            "student_type": student_type,
            "source_file": source_file,
        },
    )


def test_arabic_template_structure_and_metadata_filtering() -> None:
    chunk = make_chunk(
        "الكلية / المسار: كلية الهندسة\n"
        "نوع الطالب: مصري / انتظام\n"
        "أسلوب التقديم: يتم التقديم عبر مكتب التنسيق الإلكتروني ثم تقديم ملف القيد للكلية.\n"
        "المستندات المطلوبة: شهادة الثانوية العامة وشهادة الميلاد و6 صور شخصية.\n"
    )
    result = format_template_answer("كيف أقدم في كلية الهندسة؟", [chunk], "ar", "لا توجد بيانات")

    answer = result["answer"]
    assert result["language"] == "ar"
    assert result["grounded"] is True
    assert answer.startswith("## كيف أقدم في كلية الهندسة؟")
    assert "### المعلومات المستخرجة" in answer
    assert "### المصادر" in answer
    assert "chunk-1" in answer
    assert "الكلية / المسار:" not in answer
    assert "\n- نوع الطالب:" not in answer
    assert "أسلوب التقديم" in answer


def test_english_template_structure() -> None:
    chunk = make_chunk(
        "Application steps: apply through the electronic coordination portal, then submit the file.\n"
        "Required documents: high school certificate, birth certificate, and photos.\n",
        college="Faculty of Engineering (SVU)",
        university_type="Public",
        student_type="Regular",
        source_file="part3_svu_public.json",
    )
    result = format_template_answer("How do I apply?", [chunk], "en", "Not found")

    assert "### Extracted information" in result["answer"]
    assert "### Sources" in result["answer"]
    assert "Faculty of Engineering (SVU)" in result["answer"]


def test_no_chunks_returns_fallback() -> None:
    result = format_template_answer("anything", [], "ar", "أنا لا أجد ما أريد قوله لك")
    assert result["answer"] == "أنا لا أجد ما أريد قوله لك"
    assert result["grounded"] is False
    assert result["reason"] == "no_relevant_chunks"


def test_chunks_from_the_same_group_are_merged() -> None:
    first = make_chunk(
        "أسلوب التقديم: عبر بوابة التنسيق الإلكتروني ثم الكشف الطبي.",
        chunk_id="c1",
    )
    second = make_chunk(
        "المستندات المطلوبة: شهادة الثانوية العامة وشهادة الميلاد.",
        chunk_id="c2",
    )
    result = format_template_answer("كيف أقدم؟", [first, second], "ar", "لا يوجد")

    assert "#### 1." in result["answer"]
    assert "#### 2." not in result["answer"]
    assert "أسلوب التقديم" in result["answer"]
    assert "المستندات المطلوبة" in result["answer"]


def test_repeated_points_inside_a_group_appear_once() -> None:
    sentence = "أسلوب التقديم: عبر بوابة التنسيق الإلكتروني ثم الكشف الطبي."
    first = make_chunk(sentence, chunk_id="c1")
    second = make_chunk(sentence + " ويُسدد الرسم.", chunk_id="c2")
    result = format_template_answer("كيف أقدم؟", [first, second], "ar", "لا يوجد")
    assert result["answer"].count("أسلوب التقديم") == 1


def test_arabic_and_english_college_variants_are_one_section() -> None:
    first = make_chunk(
        "أسلوب التقديم: عبر بوابة التنسيق الإلكتروني.",
        chunk_id="c1",
        college="كلية الطب (جامعة جنوب الوادي الحكومية - SVU)",
    )
    second = make_chunk(
        "Application steps: apply through Tansik.",
        chunk_id="c2",
        college="Faculty of Medicine (SVU)",
    )
    result = format_template_answer("كيف أقدم في الطب؟", [first, second], "ar", "لا يوجد")
    answer = result["answer"]
    assert "#### 1." in answer
    assert "#### 2." not in answer
    assert "كلية الطب (جامعة جنوب الوادي الحكومية - SVU)" in answer


def test_arabic_answer_drops_english_variant_points() -> None:
    arabic = make_chunk(
        "أسلوب التقديم: عبر بوابة التنسيق الإلكتروني للجامعات الأهلية.",
        chunk_id="c1",
    )
    english = make_chunk(
        "Application Method: Apply online through the Electronic Coordination Portal.",
        chunk_id="c2",
    )
    result = format_template_answer("ازاي اقدم؟", [arabic, english], "ar", "لا يوجد")

    assert "أسلوب التقديم" in result["answer"]
    assert "Application Method" not in result["answer"]


def test_english_answer_drops_arabic_variant_points() -> None:
    arabic = make_chunk("أسلوب التقديم: عبر بوابة التنسيق الإلكتروني.", chunk_id="c1")
    english = make_chunk("Application Method: Apply online through the portal.", chunk_id="c2")
    result = format_template_answer("How do I apply?", [arabic, english], "en", "Not found")

    assert "Application Method" in result["answer"]
    assert "أسلوب التقديم" not in result["answer"]


def test_arabic_answer_keeps_english_when_no_arabic_points() -> None:
    english = make_chunk(
        "Application Method: Apply online through the portal.",
        chunk_id="c1",
    )
    result = format_template_answer("ازاي اقدم؟", [english], "ar", "لا يوجد")

    assert "Application Method" in result["answer"]
