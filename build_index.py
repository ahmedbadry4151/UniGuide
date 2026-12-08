"""Build & persist the ChromaDB vector index and download/cache the embedding model."""

from __future__ import annotations

import json
from rag.config import get_settings
from rag.pipeline import SVURagPipeline


def main() -> None:
    settings = get_settings()
    print("=== SVU/SVNU RAG Index Builder (Stages 1 -> 4) ===")
    print(f"Data directory   : {settings.data_dir}")
    print(f"Embedding model  : {settings.embedding_model_name} -> {settings.embedding_model_dir}")
    print(f"ChromaDB path    : {settings.chroma_db_dir}")
    print(f"Collection name  : {settings.chroma_collection_name}")

    pipeline = SVURagPipeline(settings=settings)
    summary = pipeline.build_index(reset=True)
    stats = pipeline.indexer.get_stats()

    print("\n=== Indexing Complete ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\n=== Collection Summary ===")
    print(
        json.dumps(
            {
                "collection_name": stats["collection_name"],
                "total_chunks": stats["total_chunks"],
                "unique_colleges": stats["unique_colleges"],
                "university_types": stats["university_types"],
                "student_types": stats["student_types"],
                "source_files": stats["source_files"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
