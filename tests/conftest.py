"""Shared pytest fixtures for SymWAL tests."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _default_git_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure git commit calls in isolated temp repos work on clean CI runners."""
    for key, val in (
        ("GIT_AUTHOR_NAME", "SymWAL Test"),
        ("GIT_AUTHOR_EMAIL", "symwal-test@example.invalid"),
        ("GIT_COMMITTER_NAME", "SymWAL Test"),
        ("GIT_COMMITTER_EMAIL", "symwal-test@example.invalid"),
    ):
        monkeypatch.setenv(key, val)
