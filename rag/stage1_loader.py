"""Stage 1: Load Docs — Read English and Arabic JSON datasets from disk."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RawDocument:
    doc_id: str
    source_file: str
    language: str
    record_index: int
    college: str
    university_type: str
    student_type: str
    question: str
    application_method: str
    application_requirements: str

    def to_metadata(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "source_file": self.source_file,
            "language": self.language,
            "record_index": self.record_index,
            "college": self.college,
            "university_type": self.university_type,
            "student_type": self.student_type,
            "question": self.question,
        }


def load_documents(data_dir: Path) -> list[RawDocument]:
    """Load all JSON array files in `data_dir` into RawDocument objects."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    json_files = sorted(data_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No .json files found in {data_dir}")

    documents: list[RawDocument] = []
    for json_path in json_files:
        with json_path.open("r", encoding="utf-8") as fh:
            records = json.load(fh)
        if not isinstance(records, list):
            raise ValueError(f"Expected JSON array in {json_path.name}")

        lang = "ar" if json_path.stem.endswith("_ar") else "en"
        for idx, item in enumerate(records):
            doc_id = f"{json_path.stem}_{idx:03d}"
            documents.append(
                RawDocument(
                    doc_id=doc_id,
                    source_file=json_path.name,
                    language=lang,
                    record_index=idx,
                    college=str(item.get("college", "")).strip(),
                    university_type=str(item.get("university_type", "")).strip(),
                    student_type=str(item.get("student_type", "")).strip(),
                    question=str(item.get("question", "")).strip(),
                    application_method=str(item.get("application_method", "")).strip(),
                    application_requirements=str(item.get("application_requirements", "")).strip(),
                )
            )
    return documents
