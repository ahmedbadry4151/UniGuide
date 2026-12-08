"""Template-based answer formatting used when the AI toggle is off.

The template never calls Gemini: it takes the chunks retrieved by Stage 5 and
turns them into a readable Markdown answer (topic heading, extracted points,
and the source/section for every point group).
"""

from __future__ import annotations

import re
from typing import Any

from .stage5_retriever import (
    RetrievedChunk,
    canonical_college_key,
    canonical_facet_group,
    facet_label,
)

TASHKEEL_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
WORD_RE = re.compile(r"[\w\u0600-\u06FF]+", re.UNICODE)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?؟])\s+|\n+")
HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s*")
BULLET_RE = re.compile(r"^\s*(?:[-*•+]|\d+[.)])\s+")

METADATA_PREFIX_RE = re.compile(
    r"^(?:الكلية\s*/\s*المسار|نوع الجامعة|نوع الطالب|السؤال المرجعي|ملف المصدر|"
    r"college\s*/\s*track|university type|student type|reference question|source file)\s*:",
    re.IGNORECASE,
)

STOPWORDS = {
    "في", "من", "على", "الى", "إلى", "عن", "مع", "ما", "هي", "هو", "هم", "كيف", "ازاي", "هل", "كم",
    "و", "او", "أو", "ان", "أن", "إن", "هذا", "هذه", "ذلك", "التي", "الذي", "اللى", "اللي",
    "انا", "أنا", "لو", "عايز", "عايزة", "اريد", "أريد", "ممكن", "ايه", "إيه", "عشان",
    "the", "a", "an", "is", "are", "was", "were", "do", "does", "how", "what", "when", "where",
    "who", "to", "in", "on", "at", "for", "of", "as", "and", "or", "with", "i", "my", "can", "you",
}


ARABIC_LETTER_RE = re.compile(r"[\u0600-\u06FF]")
LATIN_LETTER_RE = re.compile(r"[A-Za-z]")


def _is_arabic_text(text: str) -> bool:
    arabic = len(ARABIC_LETTER_RE.findall(text or ""))
    latin = len(LATIN_LETTER_RE.findall(text or ""))
    return arabic >= latin


def _prefer_language(points: list[str], is_ar: bool) -> list[str]:
    """Keep points in the answer language; fall back when none exist."""
    if not points:
        return points
    preferred = [point for point in points if _is_arabic_text(point) == is_ar]
    return preferred or points


def _normalize(text: str) -> str:
    text = TASHKEEL_RE.sub("", (text or "").lower())
    text = (
        text.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ة", "ه")
        .replace("ى", "ي")
    )
    return text


def _tokens(text: str) -> set[str]:
    return {
        tok
        for tok in WORD_RE.findall(_normalize(text))
        if len(tok) >= 2 and tok not in STOPWORDS
    }


def _clean_line(line: str) -> str:
    line = HEADING_RE.sub("", line)
    line = BULLET_RE.sub("", line)
    line = line.replace("**", "").replace("__", "")
    return re.sub(r"\s+", " ", line).strip(" \t-|")


def _candidate_lines(text: str) -> list[str]:
    lines: list[str] = []
    for raw in (text or "").splitlines():
        cleaned = _clean_line(raw)
        if not cleaned or METADATA_PREFIX_RE.match(cleaned):
            continue
        # Long paragraphs are split into sentences so points stay short.
        if len(cleaned) > 260:
            pieces = [p.strip() for p in SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
        else:
            pieces = [cleaned]
        for piece in pieces:
            piece = _clean_line(piece)
            if 15 <= len(piece) <= 420:
                lines.append(piece)
    return lines


def _extract_points(text: str, query_tokens: set[str], limit: int = 3) -> list[str]:
    lines = _candidate_lines(text)
    if not lines:
        compact = re.sub(r"\s+", " ", _clean_line(text))
        return [compact[:320]] if compact else []

    scored: list[tuple[float, int, str]] = []
    seen: set[str] = set()
    for idx, line in enumerate(lines):
        key = _normalize(line)[:120]
        if key in seen:
            continue
        seen.add(key)
        overlap = len(query_tokens & _tokens(line))
        # Prefer lines that carry concrete details (numbers, links, fees, steps).
        detail_bonus = 0.2 if re.search(r"\d|https?://|@|جنيه|EGP|USD|درجة|%", line) else 0.0
        scored.append((overlap + detail_bonus, -idx, line))

    scored.sort(reverse=True)
    chosen = [line for _, _, line in scored[:limit]]
    # Restore the original document order for readability.
    order = {line: idx for idx, line in enumerate(lines)}
    chosen.sort(key=lambda line: order.get(line, 10**6))

    out: list[str] = []
    for line in chosen:
        out.append(line[:360] + ("…" if len(line) > 360 else ""))
    return out



def format_template_answer(
    query: str,
    chunks: list[RetrievedChunk],
    lang: str,
    not_found: str,
    missing_facets: list[str] | None = None,
) -> dict[str, Any]:
    """Build a structured Markdown answer from retrieved chunks without AI."""
    if not chunks:
        return {
            "answer": not_found,
            "language": lang,
            "grounded": False,
            "reason": "no_relevant_chunks",
        }

    query_tokens = _tokens(query)
    is_ar = lang == "ar"
    lines: list[str] = []

    if is_ar:
        lines.append(f"## {query.strip()}")
        lines.append("")
        lines.append(
            "> إجابة مبنية على بيانات الجامعة المسترجعة فقط، بنمط منسق بدون استخدام نموذج AI."
        )
        lines.append("")
        if missing_facets:
            labels = "، ".join(facet_label(facet, "ar") for facet in missing_facets)
            lines.append(f"> ⚠️ لم أجد بيانات مطابقة لطلبك: {labels}. فيما يلي المعلومات المتاحة ذات الصلة.")
            lines.append("")
        lines.append("### المعلومات المستخرجة")
    else:
        lines.append(f"## {query.strip()}")
        lines.append("")
        lines.append(
            "> Answer built only from the retrieved university data, using a formatted "
            "template without an AI model."
        )
        lines.append("")
        if missing_facets:
            labels = ", ".join(facet_label(facet, "en") for facet in missing_facets)
            lines.append(f"> ⚠️ No matching data was found for: {labels}. Here is the related available information.")
            lines.append("")
        lines.append("### Extracted information")

    groups: dict[tuple[str, str, str], list[RetrievedChunk]] = {}
    group_order: list[tuple[str, str, str]] = []
    for chunk in chunks:
        meta = chunk.metadata or {}
        university_key, student_key = canonical_facet_group(meta)
        key = (
            canonical_college_key(str(meta.get("college") or "")),
            university_key,
            student_key,
        )
        if key not in groups:
            groups[key] = []
            group_order.append(key)
        groups[key].append(chunk)

    for index, key in enumerate(group_order, start=1):
        _, univ, student = key
        labels = [
            str((chunk.metadata or {}).get("college") or "")
            for chunk in groups[key]
            if (chunk.metadata or {}).get("college")
        ]
        college = ""
        if is_ar:
            college = next((label for label in labels if re.search(r"[\u0600-\u06FF]", label)), "")
        else:
            college = next((label for label in labels if not re.search(r"[\u0600-\u06FF]", label)), "")
        college = college or (labels[0] if labels else ("معلومات عامة" if is_ar else "General"))
        lang_code = "ar" if is_ar else "en"
        univ = facet_label(univ, lang_code) if univ else "-"
        student = facet_label(student, lang_code) if student else "-"

        lines.append("")
        lines.append(f"#### {index}. {college}")
        if is_ar:
            lines.append(f"**الجامعة:** {univ} · **نوع الطالب:** {student}")
        else:
            lines.append(f"**University:** {univ} · **Student type:** {student}")

        merged: list[str] = []
        seen_points: list[str] = []
        for chunk in groups[key]:
            for point in _extract_points(chunk.text, query_tokens):
                marker = _normalize(point)
                if any(
                    marker.startswith(existing) or existing.startswith(marker)
                    for existing in seen_points
                ):
                    continue
                seen_points.append(marker)
                merged.append(point)

        merged = _prefer_language(merged, is_ar)
        if merged:
            lines.extend(f"- {point}" for point in merged[:5])
        else:
            lines.append("- (لا توجد تفاصيل قابلة للعرض)" if is_ar else "- (no displayable details)")

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("### المصادر" if is_ar else "### Sources")
    for index, chunk in enumerate(chunks, start=1):
        meta = chunk.metadata or {}
        college = str(meta.get("college") or "-")
        source_file = str(meta.get("source_file") or "-")
        univ = str(meta.get("university_type") or "-")
        student = str(meta.get("student_type") or "-")
        lines.append(
            f"- **#{index}** `{chunk.chunk_id}` · {college} · {univ} / {student} · "
            f"{source_file} · "
            + (f"تشابه {chunk.similarity:.2f}" if is_ar else f"similarity {chunk.similarity:.2f}")
        )

    return {
        "answer": "\n".join(lines).strip(),
        "language": lang,
        "grounded": True,
        "reason": "answered_from_context_template",
    }
