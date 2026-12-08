"""Stage 4: Index — Persist and load chunk vectors in ChromaDB."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import chromadb
from chromadb.api.models.Collection import Collection

from .stage2_chunker import TextChunk


class ChromaIndexer:
    """Manages persistent ChromaDB storage for SVU/SVNU admission chunks."""

    def __init__(self, db_dir: Path, collection_name: str = "svu_admissions") -> None:
        self.db_dir = db_dir
        self.collection_name = collection_name
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.db_dir))

    def get_collection(self) -> Collection:
        return self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def build_index(
        self,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
        reset: bool = True,
    ) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings length mismatch.")

        if reset:
            try:
                self.client.delete_collection(name=self.collection_name)
            except Exception:
                pass

        collection = self.get_collection()
        collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[c.metadata for c in chunks],
            embeddings=embeddings,
        )
        return collection.count()

    def get_stats(self) -> dict[str, Any]:
        collection = self.get_collection()
        count = collection.count()
        if count == 0:
            return {
                "collection_name": self.collection_name,
                "total_chunks": 0,
                "colleges": [],
                "university_types": [],
                "student_types": [],
                "source_files": [],
            }

        data = collection.get(include=["metadatas"])
        metadatas = data.get("metadatas") or []
        colleges = sorted({m.get("college", "") for m in metadatas if m.get("college")})
        univ_types = sorted({m.get("university_type", "") for m in metadatas if m.get("university_type")})
        student_types = sorted({m.get("student_type", "") for m in metadatas if m.get("student_type")})
        sources = sorted({m.get("source_file", "") for m in metadatas if m.get("source_file")})

        return {
            "collection_name": self.collection_name,
            "total_chunks": count,
            "unique_colleges": len(colleges),
            "colleges": colleges,
            "university_types": univ_types,
            "student_types": student_types,
            "source_files": sources,
        }
