"""Centralized configuration loaded from .env and environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=False)


def _resolve_path(raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (BASE_DIR / path).resolve()


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    base_dir: Path
    data_dir: Path
    chroma_db_dir: Path
    chroma_collection_name: str
    embedding_model_name: str
    embedding_model_dir: Path
    allow_model_download: bool
    chunk_size: int
    chunk_overlap: int
    top_k: int
    min_similarity_score: float
    gemini_api_key: str
    gemini_model: str
    history_db_path: Path
    cache_enabled: bool
    host: str
    port: int


def get_settings() -> Settings:
    api_key = (
        os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
        or ""
    ).strip()

    return Settings(
        base_dir=BASE_DIR,
        data_dir=_resolve_path(os.getenv("DATA_DIR", "./data")),
        chroma_db_dir=_resolve_path(os.getenv("CHROMA_DB_DIR", "./chroma_db")),
        chroma_collection_name=os.getenv("CHROMA_COLLECTION_NAME", "svu_admissions"),
        embedding_model_name=os.getenv("EMBEDDING_MODEL_NAME", "intfloat/multilingual-e5-base"),
        embedding_model_dir=_resolve_path(os.getenv("EMBEDDING_MODEL_DIR", "./models/multilingual-e5-base")),
        allow_model_download=_parse_bool(os.getenv("ALLOW_MODEL_DOWNLOAD"), default=False),
        chunk_size=int(os.getenv("CHUNK_SIZE", "1100")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "180")),
        top_k=int(os.getenv("TOP_K", "6")),
        min_similarity_score=float(os.getenv("MIN_SIMILARITY_SCORE", "0.69")),
        gemini_api_key=api_key,
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"),
        history_db_path=_resolve_path(os.getenv("HISTORY_DB_PATH", "./chat_history.db")),
        cache_enabled=_parse_bool(os.getenv("CACHE_ENABLED"), default=True),
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
    )
