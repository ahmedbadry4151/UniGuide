"""Stage 3: Embed — Optional local SentenceTransformer embedder (works without model when absent)."""

from __future__ import annotations

from pathlib import Path


class Embedder:
    """Loads a local SentenceTransformer when available; otherwise stays model-free."""

    def __init__(
        self,
        model_name: str,
        model_dir: Path | None = None,
        device: str | None = None,
        allow_download: bool = False,
    ) -> None:
        self.model_name = model_name
        self.model_dir = model_dir
        self._is_e5 = "e5" in model_name.lower()
        self.model = None
        self.available = False
        self.loaded_from = "none (using persisted ChromaDB chunks without local embedding model)"

        has_local = bool(model_dir and model_dir.exists() and any(model_dir.iterdir()))
        if not has_local and not allow_download:
            return

        from sentence_transformers import SentenceTransformer

        if has_local:
            self.model = SentenceTransformer(str(model_dir), device=device)
            self.loaded_from = str(model_dir)
            self.available = True
        else:
            self.model = SentenceTransformer(model_name, device=device)
            self.loaded_from = model_name
            self.available = True
            if model_dir:
                model_dir.mkdir(parents=True, exist_ok=True)
                self.model.save(str(model_dir))

    def embed_passages(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        if not self.available or self.model is None:
            raise RuntimeError(
                "Local embedding model is not present and ALLOW_MODEL_DOWNLOAD is false. "
                "Pre-built ChromaDB index is used for retrieval; set ALLOW_MODEL_DOWNLOAD=true to rebuild embeddings."
            )
        formatted = [f"passage: {t}" for t in texts] if self._is_e5 else texts
        vectors = self.model.encode(
            formatted,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_query(self, query: str) -> list[float]:
        if not self.available or self.model is None:
            raise RuntimeError("Local embedding model is not loaded.")
        formatted = f"query: {query.strip()}" if self._is_e5 else query.strip()
        vector = self.model.encode(
            formatted,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()
