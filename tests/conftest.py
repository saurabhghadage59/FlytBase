"""Shared pytest fixtures using isolated temporary SQLite databases."""

from __future__ import annotations

from pathlib import Path

import pytest

from sentinel.app.config import SentinelSettings, load_settings
from sentinel.app.storage import DatabaseManager


@pytest.fixture()
def settings() -> SentinelSettings:
    """Return default portable Sentinel settings."""
    return load_settings()


@pytest.fixture()
def temp_db(tmp_path: Path) -> DatabaseManager:
    """Provide an isolated initialized SQLite database per test."""
    db_path = tmp_path / "test_sentinel.db"
    manager = DatabaseManager(db_path)
    manager.initialize()
    return manager
