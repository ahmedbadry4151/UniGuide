"""Stage 2: Chunk — Split loaded documents into self-contained overlapping passages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .stage1_loader import RawDocument


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    doc_id: str
    text: str
    metadata: dict[str, Any]


def _split_text_with_overlap(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split text cleanly on sentence/word boundaries with character overlap."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text]

    parts: list[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + max_chars, length)
        if end < length:
            split_at = max(
                text.rfind(". ", start, end),
                text.rfind("؛ ", start, end),
                text.rfind("; ", start, end),
                text.rfind("\n", start, end),
            )
            if split_at > start + max_chars // 2:
                end = split_at + 1
            else:
                space_at = text.rfind(" ", start, end)
                if space_at > start + max_chars // 2:
                    end = space_at

        chunk_body = text[start:end].strip()
        if chunk_body:
            parts.append(chunk_body)

        if end >= length:
            break
        start = max(end - overlap_chars, start + 1)

    return parts


def chunk_documents(
    documents: list[RawDocument],
    chunk_size: int = 1100,
    chunk_overlap: int = 180,
) -> list[TextChunk]:
    """Convert RawDocuments into context-preserving TextChunks."""
    chunks: list[TextChunk] = []

    for doc in documents:
        if doc.language == "ar":
            header = (
                f"الكلية / المسار: {doc.college}\n"
                f"نوع الجامعة: {doc.university_type}\n"
                f"نوع الطالب: {doc.student_type}\n"
                f"السؤال المرجعي: {doc.question}"
            )
            body = (
                f"أسلوب التقديم: {doc.application_method}\n"
                f"شروط ومتطلبات التقديم: {doc.application_requirements}\n"
                f"ملف المصدر: {doc.source_file}"
            )
        else:
            header = (
                f"College: {doc.college}\n"
                f"University Type: {doc.university_type}\n"
                f"Student Type: {doc.student_type}\n"
                f"Reference Question: {doc.question}"
            )
            body = (
                f"Application Method: {doc.application_method}\n"
                f"Application Requirements: {doc.application_requirements}\n"
                f"Source File: {doc.source_file}"
            )

        full_text = f"{header}\n{body}"

        if len(full_text) <= chunk_size:
            passages = [full_text]
        else:
            available = max(chunk_size - len(header) - 2, 300)
            body_slices = _split_text_with_overlap(body, available, chunk_overlap)
            passages = [f"{header}\n{sl}" for sl in body_slices]

        total = len(passages)
        for chunk_idx, passage in enumerate(passages):
            meta = doc.to_metadata()
            meta["chunk_index"] = chunk_idx
            meta["total_chunks"] = total
            chunks.append(
                TextChunk(
                    chunk_id=f"{doc.doc_id}_c{chunk_idx:02d}",
                    doc_id=doc.doc_id,
                    text=passage,
                    metadata=meta,
                )
            )

    return chunks
