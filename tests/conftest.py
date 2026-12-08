"""Shared pytest fixtures."""

from __future__ import annotations

import pytest

from rag.store import ChatStore


@pytest.fixture()
def tmp_store(tmp_path) -> ChatStore:
    return ChatStore(tmp_path / "history.db")
