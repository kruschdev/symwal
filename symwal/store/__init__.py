from __future__ import annotations

import importlib
import os
import sqlite3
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


class SymWALStore(
    StoreLifecycleMixin,
    StoreGuardrailsMixin,
    StoreRetrievalMixin,
    StoreEditorMixin,
    StoreAuditAdapterMixin,
):
    """Unified multi-model SymWAL persistence store with shared warm repo AST graphs."""

    def __init__(self, store_dir: str | Path | None = None) -> None:
        self.store_dir = resolve_store_dir(store_dir)
        self.models_dir = self.store_dir / "models"
        self.repos_dir = self.store_dir / "repos"

    def _sw_core(self) -> Any:
        return sw_core

    def resolve_repo_root(self, repo_path: str | Path | None = None) -> Path:
        raw = str(repo_path or os.environ.get("SYMWAL_DEFAULT_REPO") or os.getcwd()).strip()
        p = Path(raw).expanduser().resolve()
        if not p.exists() or not p.is_dir():
            raise ValueError(f"Repository directory does not exist: {raw}")
        return p

    def model_db_path(self, model_id: str | None = None) -> tuple[str, Path]:
        canonical = normalize_model_id(model_id)
        slug = sanitize_model_slug(canonical)
        return canonical, self.models_dir / f"{slug}.sqlite"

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
