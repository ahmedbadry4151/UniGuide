"""End-to-end 6-stage RAG orchestrator."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from .config import Settings, get_settings
from .formatter import format_template_answer
from .stage1_loader import load_documents
from .stage2_chunker import chunk_documents
from .stage3_embedder import Embedder
from .stage4_indexer import ChromaIndexer
from .stage5_retriever import RetrievedChunk, Retriever, missing_facets, parse_query_intent
from .stage6_generator import GeminiGenerator, detect_language, not_found_message
from .store import ChatStore, build_cache_key


class SVURagPipeline:
    """Connects Stages 1-6 (Load -> Chunk -> Embed -> Index -> Retrieve -> Generate)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.embedder = Embedder(
            model_name=self.settings.embedding_model_name,
            model_dir=self.settings.embedding_model_dir,
            allow_download=self.settings.allow_model_download,
        )
        self.indexer = ChromaIndexer(
            db_dir=self.settings.chroma_db_dir,
            collection_name=self.settings.chroma_collection_name,
        )
        self.retriever = Retriever(
            embedder=self.embedder,
            indexer=self.indexer,
            default_top_k=self.settings.top_k,
            min_similarity=self.settings.min_similarity_score,
        )
        self.generator = GeminiGenerator(
            default_api_key=self.settings.gemini_api_key,
            model_name=self.settings.gemini_model,
        )
        self.store = ChatStore(self.settings.history_db_path)

    # ------------------------------------------------------------------ helpers
    def _cache_key(
        self,
        query: str,
        top_k: int | None = None,
        min_similarity: float | None = None,
        university_type: str | None = None,
        student_type: str | None = None,
    ) -> str:
        return build_cache_key(
            query,
            top_k=top_k or self.settings.top_k,
            min_similarity=(
                self.settings.min_similarity_score if min_similarity is None else min_similarity
            ),
            university_type=university_type,
            student_type=student_type,
        )

    # ------------------------------------------------------------------ stages
    def build_index(self, reset: bool = True) -> dict[str, Any]:
        """Execute Stages 1 -> 2 -> 3 -> 4 and persist the ChromaDB index."""
        docs = load_documents(self.settings.data_dir)
        chunks = chunk_documents(
            docs,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        embeddings = self.embedder.embed_passages([c.text for c in chunks])
        indexed_count = self.indexer.build_index(chunks, embeddings, reset=reset)
        # Cached chunks would be stale after a rebuild.
        self.store.clear_cache()
        return {
            "documents_loaded": len(docs),
            "chunks_created": len(chunks),
            "chunks_indexed": indexed_count,
            "embedding_model": self.embedder.loaded_from,
            "chroma_db_dir": str(self.settings.chroma_db_dir),
        }

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        min_similarity: float | None = None,
        university_type: str | None = None,
        student_type: str | None = None,
    ) -> list[RetrievedChunk]:
        """Execute Stage 5: Retrieve top-k matching chunks (with a persistent cache)."""
        cache_key = self._cache_key(query, top_k, min_similarity, university_type, student_type)
        if self.settings.cache_enabled:
            entry = self.store.get_cache(cache_key)
            if entry is not None:
                self.store.mark_cache_hit(cache_key)
                return [RetrievedChunk(**chunk) for chunk in entry["chunks"]]

        chunks = self.retriever.retrieve(
            query=query,
            top_k=top_k,
            min_similarity=min_similarity,
            university_type=university_type,
            student_type=student_type,
        )
        if self.settings.cache_enabled:
            self.store.save_cache_chunks(cache_key, query, [asdict(c) for c in chunks])
        return chunks

    def ask(
        self,
        query: str,
        top_k: int | None = None,
        min_similarity: float | None = None,
        university_type: str | None = None,
        student_type: str | None = None,
        use_ai: bool = True,
        api_key_override: str | None = None,
        model_name: str | None = None,
    ) -> dict[str, Any]:
        """Execute Stages 5 -> 6, with cache, AI toggle, and template fallback."""
        lang = detect_language(query)
        effective_model = (model_name or self.settings.gemini_model).strip()
        cache_key = self._cache_key(query, top_k, min_similarity, university_type, student_type)
        intent = parse_query_intent(query, university_type, student_type)

        entry = self.store.get_cache(cache_key) if self.settings.cache_enabled else None
        retrieval_cached = entry is not None

        if entry is not None:
            chunks = [RetrievedChunk(**chunk) for chunk in entry["chunks"]]
            self.store.mark_cache_hit(cache_key)
        else:
            chunks = self.retriever.retrieve(
                query=query,
                top_k=top_k,
                min_similarity=min_similarity,
                university_type=university_type,
                student_type=student_type,
            )
            if self.settings.cache_enabled:
                self.store.save_cache_chunks(cache_key, query, [asdict(c) for c in chunks])
                entry = self.store.get_cache(cache_key)

        if not chunks:
            return {
                "question": query,
                "answer": not_found_message(lang),
                "requested_facets": list(intent.requested_facets),
                "missing_facets": list(intent.requested_facets),
                "language": lang,
                "grounded": False,
                "reason": "no_relevant_chunks",
                "mode": "ai" if use_ai else "no_ai",
                "use_ai": use_ai,
                "cached": False,
                "retrieval_cached": retrieval_cached,
                "cache_key": cache_key,
                "sources": [],
                "pipeline_stages": [
                    "1_load_docs(pre-loaded)",
                    "2_chunk(pre-chunked)",
                    "3_embed_query",
                    "4_index(chromadb_loaded)",
                    "5_retrieve(0_matches_above_threshold)",
                    "6_generate(fallback_no_match)",
                ],
            }

        requested_missing = missing_facets(chunks, intent)
        answer_cached = False
        if use_ai:
            cached_answer = entry.get("ai_answer") if entry else None
            same_model = bool(entry) and entry.get("ai_model") == effective_model
            if cached_answer and same_model:
                gen_result = dict(cached_answer)
                answer_cached = True
                self.store.mark_cache_hit(cache_key)
            else:
                gen_result = self.generator.generate(
                    query=query,
                    chunks=chunks,
                    api_key_override=api_key_override,
                    model_name=effective_model,
                    missing_facets=requested_missing,
                )
                if self.settings.cache_enabled:
                    self.store.save_cache_answer(
                        cache_key,
                        "ai",
                        dict(gen_result),
                        ai_model=effective_model,
                    )
            mode = "ai"
        else:
            cached_answer = entry.get("noai_answer") if entry else None
            if cached_answer:
                gen_result = dict(cached_answer)
                answer_cached = True
                self.store.mark_cache_hit(cache_key)
            else:
                gen_result = format_template_answer(
                    query,
                    chunks,
                    lang,
                    not_found_message(lang),
                    missing_facets=requested_missing,
                )
                if self.settings.cache_enabled:
                    self.store.save_cache_answer(cache_key, "noai", dict(gen_result))
            mode = "no_ai"

        sources = [
            {
                "chunk_id": c.chunk_id,
                "similarity": c.similarity,
                "college": c.metadata.get("college", ""),
                "university_type": c.metadata.get("university_type", ""),
                "student_type": c.metadata.get("student_type", ""),
                "source_file": c.metadata.get("source_file", ""),
                "text": c.text,
            }
            for c in chunks
        ]

        retrieve_stage = (
            f"5_retrieve({len(chunks)}_chunks_vector)"
            if self.embedder.available
            else f"5_retrieve({len(chunks)}_chunks_chromadb_modelfree)"
        )
        if answer_cached:
            generate_stage = "6_generate(cache_hit)"
        elif use_ai:
            generate_stage = f"6_generate({effective_model})"
        else:
            generate_stage = "6_generate(template_no_ai)"

        return {
            "question": query,
            "answer": gen_result["answer"],
            "language": gen_result.get("language", lang),
            "grounded": gen_result.get("grounded", True),
            "reason": gen_result.get("reason", "answered_from_context"),
            "mode": mode,
            "use_ai": use_ai,
            "model": effective_model if use_ai else None,
            "cached": answer_cached,
            "retrieval_cached": retrieval_cached,
            "requested_facets": list(intent.requested_facets),
            "missing_facets": requested_missing,
            "cache_key": cache_key,
            "sources": sources,
            "pipeline_stages": [
                "1_load_docs(pre-loaded)",
                "2_chunk(pre-chunked)",
                "3_embed_query" if self.embedder.available else "3_embed_query(skipped_model_free_mode)",
                "4_index(chromadb_loaded)",
                retrieve_stage,
                generate_stage,
            ],
        }
