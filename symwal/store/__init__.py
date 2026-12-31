from __future__ import annotations

import contextlib
import hashlib
import importlib
import os
import sqlite3
import urllib.parse
from pathlib import Path
from types import ModuleType
from typing import Any

from symwal.config import (
    DEFAULT_MODEL_PROFILES,
    discover_repo_root,
    get_active_model_profiles_and_aliases,
    normalize_model_id,
    resolve_store_dir,
    sanitize_model_slug,
    workspace_hash,
)
from symwal.db import (
    EXTRA_SKILL_PLAYBOOKS,
    _ensure_skill_cards_seeded,
    _has_fts5,
    open_db,
)
from symwal.graph import (
    _ensure_symwal_repo_indexed,
    compute_ppr_bridges,
    ensure_indexed,
    fast_literal_grep,
    query_compound_bundle,
    retrieve_skill_playbooks,
)
from symwal.graph.ast_cache import (
    _ACTIVE_REPO_CONN,
    _SWEEP_NORMALIZE_JIT_PATHS,
    _install_sw_core_ast_caches,
)
from symwal.graph.spans import _find_large_docstring_ranges, read_span
from symwal.store.audit_adapter import StoreAuditAdapterMixin
from symwal.store.editor import StoreEditorMixin
from symwal.store.guardrails import StoreGuardrailsMixin
from symwal.store.lifecycle import StoreLifecycleMixin
from symwal.store.retrieval import StoreRetrievalMixin
from symwal.text import (
    _hash_file_span,
    _strip_gutter_line_numbers,
    _unescape_llm_code_candidates,
)


class _LazyCoreFacade:
    """Lightweight proxy serving Layer 0/1/2 functions directly and deferring audit imports."""

    _DIRECT_ATTRS: dict[str, Any] = {
        "workspace_hash": workspace_hash,
        "discover_repo_root": discover_repo_root,
        "open_db": open_db,
        "_has_fts5": _has_fts5,
        "_ensure_skill_cards_seeded": _ensure_skill_cards_seeded,
        "_hash_file_span": _hash_file_span,
        "_strip_gutter_line_numbers": _strip_gutter_line_numbers,
        "_unescape_llm_code_candidates": _unescape_llm_code_candidates,
        "_find_large_docstring_ranges": _find_large_docstring_ranges,
        "read_span": read_span,
        "query_compound_bundle": query_compound_bundle,
        "retrieve_skill_playbooks": retrieve_skill_playbooks,
        "ensure_indexed": ensure_indexed,
        "compute_ppr_bridges": compute_ppr_bridges,
        "fast_literal_grep": fast_literal_grep,
    }

    def __init__(self) -> None:
        self.__dict__["_loaded_core"] = None
        self.__dict__.update(self._DIRECT_ATTRS)

    def _load_core(self) -> ModuleType:
        mod = self.__dict__.get("_loaded_core")
        if mod is None:
            mod = importlib.import_module("symwal.core.scripts.symwal")
            _install_sw_core_ast_caches(mod, _ensure_symwal_repo_indexed)
            self.__dict__["_loaded_core"] = mod
        return mod

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        mod = self._load_core()
        return getattr(mod, name)


sw_core = _LazyCoreFacade()


_PLACEHOLDER_MODELS = frozenset({"", "<nil>", "nil", "null", "none", "undefined", "default"})


def _peek_model_db_owner(db_path: Path) -> str | None:
    """Read-only lookup of `model_meta['model_id']` without creating or mutating the SQLite file."""
    if not db_path.is_file():
        return None
    uri = f"file:{urllib.parse.quote(str(db_path), safe='/')}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        with contextlib.closing(conn):
            row = conn.execute("SELECT value FROM model_meta WHERE key = 'model_id'").fetchone()
            return str(row[0]) if row and row[0] else None
    except (sqlite3.Error, OSError):
        return None


class SymWALStore(
    StoreLifecycleMixin,
    StoreGuardrailsMixin,
    StoreRetrievalMixin,
    StoreEditorMixin,
    StoreAuditAdapterMixin,
):
    """Unified multi-model SymWAL persistence store with shared warm repo AST graphs."""

    def __init__(
        self,
        store_dir: str | Path | None = None,
        *,
        default_repo: str | Path | None = None,
        default_model: str | None = None,
    ) -> None:
        self.store_dir = resolve_store_dir(store_dir)
        self.models_dir = self.store_dir / "models"
        self.repos_dir = self.store_dir / "repos"
        raw_repo = str(default_repo).strip() if default_repo is not None else ""
        raw_model = str(default_model).strip() if default_model is not None else ""
        self.default_repo: str | None = raw_repo or None
        self.default_model: str | None = raw_model or None

    def _sw_core(self) -> Any:
        return sw_core

    def resolve_repo_root(self, repo_path: str | Path | None = None) -> Path:
        raw = str(repo_path or self.default_repo or os.environ.get("SYMWAL_DEFAULT_REPO") or os.getcwd()).strip()
        p = Path(raw).expanduser().resolve()
        if not p.exists() or not p.is_dir():
            raise ValueError(f"Repository directory does not exist: {raw}")
        return p

    def model_db_path(self, model_id: str | None = None) -> tuple[str, Path]:
        cleaned = (model_id or "").strip()
        eff_model = self.default_model if cleaned.lower() in _PLACEHOLDER_MODELS else cleaned
        canonical = normalize_model_id(eff_model)
        slug = sanitize_model_slug(canonical)
        db_path = self.models_dir / f"{slug}.sqlite"
        existing_owner = _peek_model_db_owner(db_path)
        if existing_owner is not None and existing_owner != canonical:
            digest = hashlib.blake2b(canonical.encode("utf-8"), digest_size=4).hexdigest()
            db_path = self.models_dir / f"{db_path.stem[:64]}_{digest}.sqlite"
        return canonical, db_path

    def repo_db_path(self, repo_root: Path) -> tuple[str, Path]:
        ws_hash = sw_core.workspace_hash(repo_root)
        return ws_hash, self.repos_dir / f"repo_{ws_hash}.sqlite"

    def ensure_repo_indexed(
        self,
        repo_conn: sqlite3.Connection,
        repo_root: Path,
        *,
        force: bool = False,
    ) -> tuple[int, int, int]:
        return _ensure_symwal_repo_indexed(repo_conn, repo_root, force=force)


__all__ = [
    "DEFAULT_MODEL_PROFILES",
    "EXTRA_SKILL_PLAYBOOKS",
    "SymWALStore",
    "_ACTIVE_REPO_CONN",
    "_LazyCoreFacade",
    "_SWEEP_NORMALIZE_JIT_PATHS",
    "get_active_model_profiles_and_aliases",
    "normalize_model_id",
    "resolve_store_dir",
    "sanitize_model_slug",
    "sw_core",
]
