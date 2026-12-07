"""Persistent Per-Model SymWAL Store for AI Coding Agents.

Separates:
1. Shared Warm Repo Graph (`<store_dir>/repos/repo_<ws_hash>.sqlite`):
   Incremental mtime-tracked AST/symbol/FTS5/call-edge index across Python (`.py`) and JS/TS
   (`.js`, `.mjs`, `.cjs`, `.ts`, `.tsx`, `.jsx`) so coding agents get sub-100ms PageRank bridges
   and docstring-folded code bodies without cold-start indexing.
2. Per-Model Persistent Procedural Memory (`<store_dir>/models/<model_slug>.sqlite`):
   Dedicated SQLite WAL brain per model persisting model-specific failure guardrails,
   `ACTIVE -> SUPERSEDED` tombstone tickets, SHA-256 certified spans, attempt history,
   and context-window peek deduplication.
"""

from __future__ import annotations

import ast as _std_ast
import contextlib
import contextvars
import copy
import hashlib
import importlib.util
import json
import math
import os
import re
import sqlite3
import stat
import subprocess
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

_CORE_SCRIPT = Path(__file__).resolve().parent / "core" / "scripts" / "symwal.py"
_SPEC = importlib.util.spec_from_file_location("symwal_core", _CORE_SCRIPT)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError(f"Unable to load SymWAL core script at {_CORE_SCRIPT}")
sw_core = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(sw_core)

_SW_AST_CACHE_MAX = 512
_AST_PARSE_CACHE_MAX = 512
_AST_SUBTREE_WALK_CACHE_MAX = 2048
_DOCSTRING_RANGES_CACHE: OrderedDict[tuple[bytes, int], list[tuple[int, int, int]]] = OrderedDict()
_UNRESOLVED_GLOBALS_CACHE: OrderedDict[tuple[bytes, str], dict[str, tuple[str, int]]] = OrderedDict()
_JIT_PLAYBOOK_CACHE: OrderedDict[tuple[Any, ...], dict[str, object]] = OrderedDict()
_READ_SPAN_CACHE: OrderedDict[tuple[bytes, str, int, int, int, int], str] = OrderedDict()
_AST_PARSE_CACHE: OrderedDict[tuple[bytes, str], _std_ast.AST] = OrderedDict()
_AST_WALK_CACHE: OrderedDict[int, tuple[_std_ast.AST, tuple[_std_ast.AST, ...]]] = OrderedDict()
_AST_SUBTREE_WALK_CACHE: OrderedDict[int, tuple[_std_ast.AST, tuple[_std_ast.AST, ...]]] = OrderedDict()
_SWEEP_NORMALIZE_JIT_PATHS: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "symwal_sweep_normalize_jit_paths", default=False
)
_BYPASS_AST_PARSE_CACHE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "symwal_bypass_ast_parse_cache", default=False
)
_ACTIVE_REPO_CONN: contextvars.ContextVar[sqlite3.Connection | None] = contextvars.ContextVar(
    "symwal_active_repo_conn", default=None
)


def _repo_jit_cache_get(cache_key: str) -> Any | None:
    conn = _ACTIVE_REPO_CONN.get()
    if conn is None:
        return None
    try:
        row = conn.execute(
            "SELECT payload_json FROM repo_jit_cache WHERE cache_key = ?", (cache_key,)
        ).fetchone()
        if row and row[0]:
            return json.loads(row[0])
    except (sqlite3.Error, ValueError, TypeError):
        return None
    return None


def _run_git(args: list[str], cwd: Path, *, timeout: float = 5.0) -> tuple[bool, str]:
    """Run a bounded git subprocess safely without raising on missing binary or timeout."""
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError):
        return False, ""
    return proc.returncode == 0, proc.stdout


def _repo_jit_cache_put(cache_key: str, kind: str, payload: Any) -> None:
    conn = _ACTIVE_REPO_CONN.get()
    if conn is None:
        return
    was_in_tx = conn.in_transaction
    try:
        conn.execute(
            "INSERT OR REPLACE INTO repo_jit_cache(cache_key, kind, payload_json, updated_at) VALUES (?, ?, ?, ?)",
            (cache_key, kind, json.dumps(payload, separators=(",", ":")), time.time()),
        )
        if not was_in_tx:
            conn.commit()
    except (sqlite3.Error, TypeError, ValueError):
        if not was_in_tx and conn.in_transaction:
            with contextlib.suppress(sqlite3.Error):
                conn.rollback()


def _lru_put(cache: OrderedDict[Any, Any], key: Any, value: Any, max_size: int = _SW_AST_CACHE_MAX) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > max_size:
        cache.popitem(last=False)


def _mark_cached_scopes(tree: _std_ast.AST) -> None:
    """Tag `Module`, `FunctionDef`, `AsyncFunctionDef`, and `ClassDef` nodes inside cached ASTs via statement-list DFS."""
    tree._sw_cached = True  # type: ignore[attr-defined]
    scope_types = (_std_ast.FunctionDef, _std_ast.AsyncFunctionDef, _std_ast.ClassDef)
    stack: list[Any] = [tree]
    while stack:
        cur = stack.pop()
        for attr in ("body", "orelse", "handlers", "finalbody", "cases"):
            children = getattr(cur, attr, None)
            if not children:
                continue
            for child in children:
                if isinstance(child, scope_types):
                    child._sw_cached = True  # type: ignore[attr-defined]
                if (
                    hasattr(child, "body")
                    or hasattr(child, "orelse")
                    or hasattr(child, "handlers")
                    or hasattr(child, "finalbody")
                    or hasattr(child, "cases")
                ):
                    stack.append(child)


class _CachedAstProxy:
    """Read-only `ast` module proxy scoped strictly to `sw_core` to memoize `ast.parse` and `ast.walk`."""

    _symwal_cached = True

    def __init__(self) -> None:
        # Pre-populate standard `ast` attributes onto the instance dict so hot-path
        # `isinstance(node, ast.FunctionDef)` / `ast.Assign` checks avoid `__getattr__`.
        for attr, val in _std_ast.__dict__.items():
            if not attr.startswith("__") and attr not in ("parse", "walk"):
                setattr(self, attr, val)

    def parse(
        self,
        source: str | bytes | _std_ast.AST,
        filename: str | bytes | os.PathLike[Any] = "<unknown>",
        mode: str = "exec",
        *,
        type_comments: bool = False,
        feature_version: int | tuple[int, int] | None = None,
        **kwargs: Any,
    ) -> _std_ast.AST:
        if (
            not _BYPASS_AST_PARSE_CACHE.get()
            and isinstance(source, str)
            and mode == "exec"
            and not type_comments
            and feature_version is None
            and (not kwargs or kwargs == {"optimize": -1})
        ):
            fn_str = os.fspath(filename) if isinstance(filename, os.PathLike) else str(filename)
            digest = hashlib.blake2b(source.encode("utf-8", errors="replace"), digest_size=16).digest()
            key = (digest, fn_str)
            hit = _AST_PARSE_CACHE.get(key)
            if hit is not None:
                _AST_PARSE_CACHE.move_to_end(key)
                return hit
            tree = _std_ast.parse(source, filename=filename, mode=mode)
            _mark_cached_scopes(tree)
            _lru_put(_AST_PARSE_CACHE, key, tree, max_size=_AST_PARSE_CACHE_MAX)
            return tree
        return _std_ast.parse(
            source,
            filename=filename,
            mode=mode,
            type_comments=type_comments,
            feature_version=feature_version,
            **kwargs,
        )

    def walk(self, node: _std_ast.AST):
        if getattr(node, "_sw_cached", False):
            if isinstance(node, _std_ast.Module):
                nid = id(node)
                hit = _AST_WALK_CACHE.get(nid)
                if hit is not None and hit[0] is node:
                    _AST_WALK_CACHE.move_to_end(nid)
                    return iter(hit[1])
                nodes = tuple(_std_ast.walk(node))
                _lru_put(_AST_WALK_CACHE, nid, (node, nodes), max_size=_AST_PARSE_CACHE_MAX)
                return iter(nodes)
            if isinstance(node, (_std_ast.FunctionDef, _std_ast.AsyncFunctionDef, _std_ast.ClassDef)):
                nid = id(node)
                hit = _AST_SUBTREE_WALK_CACHE.get(nid)
                if hit is not None and hit[0] is node:
                    _AST_SUBTREE_WALK_CACHE.move_to_end(nid)
                    return iter(hit[1])
                nodes = tuple(_std_ast.walk(node))
                _lru_put(_AST_SUBTREE_WALK_CACHE, nid, (node, nodes), max_size=_AST_SUBTREE_WALK_CACHE_MAX)
                return iter(nodes)
        return _std_ast.walk(node)

    def __getattr__(self, name: str) -> Any:
        return getattr(_std_ast, name)


def _install_sw_core_ast_caches() -> None:
    """Memoize expensive pure Python AST scans inside `sw_core` without mutating `symwal/core/scripts/symwal.py`."""
    if not getattr(getattr(sw_core, "ast", None), "_symwal_cached", False):
        sw_core.ast = _CachedAstProxy()  # type: ignore[attr-defined]

    orig_doc = getattr(sw_core, "_find_large_docstring_ranges", None)
    if callable(orig_doc) and not getattr(orig_doc, "_symwal_cached", False):

        def _cached_find_large_docstring_ranges(raw_text: str, min_doc_lines: int = 12) -> list[tuple[int, int, int]]:
            digest = hashlib.blake2b(raw_text.encode("utf-8", errors="replace"), digest_size=16).digest()
            key = (digest, int(min_doc_lines))
            hit = _DOCSTRING_RANGES_CACHE.get(key)
            if hit is not None:
                _DOCSTRING_RANGES_CACHE.move_to_end(key)
                return list(hit)
            disk_key = f"doc:{digest.hex()}:{int(min_doc_lines)}"
            disk_hit = _repo_jit_cache_get(disk_key)
            if isinstance(disk_hit, list):
                res = [(int(r[0]), int(r[1]), int(r[2])) for r in disk_hit if isinstance(r, list) and len(r) == 3]
                _lru_put(_DOCSTRING_RANGES_CACHE, key, res)
                return list(res)
            res = list(orig_doc(raw_text, min_doc_lines))
            _lru_put(_DOCSTRING_RANGES_CACHE, key, res)
            _repo_jit_cache_put(disk_key, "doc", [[int(a), int(b), int(c)] for a, b, c in res])
            return list(res)

        _cached_find_large_docstring_ranges._symwal_cached = True  # type: ignore[attr-defined]
        sw_core._find_large_docstring_ranges = _cached_find_large_docstring_ranges  # type: ignore[attr-defined]

    orig_undef = getattr(sw_core, "_unresolved_globals_with_scope_lines", None)
    if callable(orig_undef) and not getattr(orig_undef, "_symwal_cached", False):

        def _cached_unresolved_globals(src: str, filename: str = "<module>") -> dict[str, tuple[str, int]]:
            digest = hashlib.blake2b(src.encode("utf-8", errors="replace"), digest_size=16).digest()
            key = (digest, str(filename))
            hit = _UNRESOLVED_GLOBALS_CACHE.get(key)
            if hit is not None:
                _UNRESOLVED_GLOBALS_CACHE.move_to_end(key)
                return dict(hit)
            disk_key = f"undef:{digest.hex()}:{filename}"
            disk_hit = _repo_jit_cache_get(disk_key)
            if isinstance(disk_hit, dict):
                res = {
                    str(k): (str(v[0]), int(v[1]))
                    for k, v in disk_hit.items()
                    if isinstance(v, list) and len(v) == 2
                }
                _lru_put(_UNRESOLVED_GLOBALS_CACHE, key, res)
                return dict(res)
            res = dict(orig_undef(src, filename))
            _lru_put(_UNRESOLVED_GLOBALS_CACHE, key, res)
            _repo_jit_cache_put(disk_key, "undef", {k: [v[0], int(v[1])] for k, v in res.items()})
            return dict(res)

        _cached_unresolved_globals._symwal_cached = True  # type: ignore[attr-defined]
        sw_core._unresolved_globals_with_scope_lines = _cached_unresolved_globals  # type: ignore[attr-defined]

    orig_jit = getattr(sw_core, "extract_jit_ast_playbook", None)
    if callable(orig_jit) and not getattr(orig_jit, "_symwal_cached", False):

        def _cached_extract_jit_ast_playbook(
            repo_root: Path, rel_paths: list[str], for_implementer: bool = False
        ) -> dict[str, object]:
            norm_paths = tuple(str(rp).strip() for rp in rel_paths)
            py_rels: list[str] = []
            for rp in norm_paths:
                rel = rp.partition(":")[0].strip()
                if rel.startswith("docs_src/"):
                    return orig_jit(repo_root, rel_paths, for_implementer=for_implementer)
                if rel.endswith(".py") and rel not in py_rels:
                    py_rels.append(rel)
            if not py_rels:
                return orig_jit(repo_root, rel_paths, for_implementer=for_implementer)
            sweep_mode = _SWEEP_NORMALIZE_JIT_PATHS.get()
            unique_py_rels = tuple(sorted(py_rels[:12])) if sweep_mode else tuple(py_rels[:12])
            root_resolved = repo_root.resolve()
            stat_sig: list[tuple[str, int, int]] = []
            for rel in unique_py_rels:
                p = (root_resolved / rel).resolve()
                try:
                    p.relative_to(root_resolved)
                    st = p.stat()
                    stat_sig.append((rel, int(st.st_mtime_ns), int(st.st_size)))
                except (ValueError, OSError):
                    stat_sig.append((rel, -1, -1))
            cache_paths = unique_py_rels if sweep_mode else norm_paths
            call_paths = list(unique_py_rels) if sweep_mode else rel_paths
            key = (str(root_resolved), cache_paths, bool(for_implementer), bool(sweep_mode), tuple(stat_sig))
            hit = _JIT_PLAYBOOK_CACHE.get(key)
            if hit is not None:
                _JIT_PLAYBOOK_CACHE.move_to_end(key)
                return copy.deepcopy(hit)
            disk_sig = hashlib.blake2b(
                json.dumps([list(cache_paths), bool(for_implementer), bool(sweep_mode), stat_sig], separators=(",", ":")).encode("utf-8"),
                digest_size=16,
            ).hexdigest()
            disk_key = f"jit:{disk_sig}"
            disk_hit = _repo_jit_cache_get(disk_key)
            if isinstance(disk_hit, dict):
                _lru_put(_JIT_PLAYBOOK_CACHE, key, copy.deepcopy(disk_hit))
                return disk_hit
            res = orig_jit(repo_root, call_paths, for_implementer=for_implementer)
            _lru_put(_JIT_PLAYBOOK_CACHE, key, copy.deepcopy(res))
            _repo_jit_cache_put(disk_key, "jit", res)
            return res

        _cached_extract_jit_ast_playbook._symwal_cached = True  # type: ignore[attr-defined]
        sw_core.extract_jit_ast_playbook = _cached_extract_jit_ast_playbook  # type: ignore[attr-defined]

    orig_read_span = getattr(sw_core, "read_span", None)
    if callable(orig_read_span) and not getattr(orig_read_span, "_symwal_cached", False):

        def _cached_read_span(
            repo_root: Path,
            rel_path: str,
            s_ln: int,
            e_ln: int,
            max_lines: int = 95,
            max_line_chars: int = 190,
            fold_docstrings: bool = True,
        ) -> str:
            rel_clean = str(rel_path or "").strip()
            if not fold_docstrings or not rel_clean.endswith(".py"):
                return orig_read_span(
                    repo_root,
                    rel_path,
                    s_ln,
                    e_ln,
                    max_lines=max_lines,
                    max_line_chars=max_line_chars,
                    fold_docstrings=fold_docstrings,
                )
            try:
                root_resolved = Path(repo_root).resolve()
                target = (root_resolved / rel_clean).resolve()
                target.relative_to(root_resolved)
            except ValueError:
                return ""
            try:
                if not target.is_file():
                    return ""
                raw_bytes = target.read_bytes()
            except OSError:
                return orig_read_span(
                    repo_root,
                    rel_path,
                    s_ln,
                    e_ln,
                    max_lines=max_lines,
                    max_line_chars=max_line_chars,
                    fold_docstrings=fold_docstrings,
                )
            digest = hashlib.blake2b(raw_bytes, digest_size=16).digest()
            s_i, e_i, ml_i, mc_i = int(s_ln), int(e_ln), int(max_lines), int(max_line_chars)
            key = (digest, rel_clean, s_i, e_i, ml_i, mc_i)
            hit = _READ_SPAN_CACHE.get(key)
            if hit is not None:
                _READ_SPAN_CACHE.move_to_end(key)
                return hit
            rel_hash = hashlib.blake2b(rel_clean.encode("utf-8"), digest_size=6).hexdigest()
            disk_key = f"span:{digest.hex()}:{rel_hash}:{s_i}:{e_i}:{ml_i}:{mc_i}"
            disk_hit = _repo_jit_cache_get(disk_key)
            if isinstance(disk_hit, str):
                _lru_put(_READ_SPAN_CACHE, key, disk_hit)
                return disk_hit
            res = str(
                orig_read_span(
                    repo_root,
                    rel_path,
                    s_i,
                    e_i,
                    max_lines=ml_i,
                    max_line_chars=mc_i,
                    fold_docstrings=True,
                )
            )
            _lru_put(_READ_SPAN_CACHE, key, res)
            _repo_jit_cache_put(disk_key, "span", res)
            return res

        _cached_read_span._symwal_cached = True  # type: ignore[attr-defined]
        sw_core.read_span = _cached_read_span  # type: ignore[attr-defined]

    orig_noop = getattr(sw_core, "_classify_runtime_noop_py_edit", None)
    if callable(orig_noop) and not getattr(orig_noop, "_symwal_cached", False):

        def _uncached_classify_runtime_noop_py_edit(*args: Any, **kwargs: Any) -> Any:
            # _erase_dataclass_field_annotations mutates ast.Module nodes in place;
            # bypass _AST_PARSE_CACHE so shared cached trees are never poisoned.
            tok = _BYPASS_AST_PARSE_CACHE.set(True)
            try:
                return orig_noop(*args, **kwargs)
            finally:
                _BYPASS_AST_PARSE_CACHE.reset(tok)

        _uncached_classify_runtime_noop_py_edit._symwal_cached = True  # type: ignore[attr-defined]
        sw_core._classify_runtime_noop_py_edit = _uncached_classify_runtime_noop_py_edit  # type: ignore[attr-defined]

    orig_ensure = getattr(sw_core, "ensure_indexed", None)
    if callable(orig_ensure) and not getattr(orig_ensure, "_symwal_cached", False):

        def _symwal_ensure_indexed(conn: sqlite3.Connection, repo_root: Path, force: bool = False) -> tuple[int, int]:
            try:
                is_v8 = conn.execute("SELECT value FROM main.meta WHERE key = 'schema_v8'").fetchone()
            except sqlite3.OperationalError:
                is_v8 = None
            if is_v8 is not None:
                n_syms, n_calls, _ = _ensure_symwal_repo_indexed(conn, repo_root, force=force)
                return n_syms, n_calls
            return orig_ensure(conn, repo_root, force=force)

        _symwal_ensure_indexed._symwal_cached = True  # type: ignore[attr-defined]
        sw_core.ensure_indexed = _symwal_ensure_indexed  # type: ignore[attr-defined]


_install_sw_core_ast_caches()

_EXTRA_SKIP_DIRS = frozenset({"vendor", "third_party", "site-packages", "coverage", "archive_scratch", "scratch"})
_SWEEP_SECONDARY_PREFIXES = ("benchmark/", "benchmarks/", "examples/", "fixtures/", "docs/")


def _is_secondary_sweep_entry(entry: str) -> bool:
    rel = str(entry or "").partition(":")[0].strip().lstrip("./")
    return rel.startswith(_SWEEP_SECONDARY_PREFIXES)


def _strip_span_key(entry: str) -> str:
    return str(entry or "").partition(" | ")[0].strip().split(" ", 1)[0]


def _is_test_filepath(rel: str) -> bool:
    rel_low = str(rel or "").replace("\\", "/").lstrip("./").lower()
    fname = Path(rel_low).name
    return (
        rel_low.startswith(("test/", "tests/", "__tests__/"))
        or "/test/" in rel_low
        or "/tests/" in rel_low
        or "/__tests__/" in rel_low
        or ".test." in fname
        or ".spec." in fname
        or fname.startswith(("test_", "test-"))
        or fname.endswith("_test.py")
        or fname in {"test.js", "test.mjs", "test.cjs", "test.ts", "conftest.py"}
    )


def _shadow_repo_meta_temp(
    repo_conn: sqlite3.Connection,
    *,
    extra_meta: dict[str, str] | None = None,
) -> None:
    """Shadow `main.meta` with a connection-local `temp.meta` so per-model/session keys never race across Chairs."""
    was_in_tx = repo_conn.in_transaction
    repo_conn.execute("CREATE TEMP TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
    repo_conn.execute("DELETE FROM temp.meta")
    repo_conn.execute(
        """
        INSERT INTO temp.meta(key, value)
        SELECT key, value FROM main.meta
        WHERE key IN ('fts5_enabled', 'schema_v7', 'schema_v8', 'repo_root')
           OR key LIKE 'last_good_py:%'
        """
    )
    if extra_meta:
        repo_conn.executemany(
            "INSERT OR REPLACE INTO temp.meta(key, value) VALUES (?, ?)",
            [(str(k), str(v)) for k, v in extra_meta.items()],
        )
    if not was_in_tx:
        repo_conn.commit()


def _prioritize_sweep_production_bundle(
    repo_conn: sqlite3.Connection, bundle: dict[str, Any], raw_items: list[str]
) -> None:
    """For sweep:* sessions, sort production source matches/bridges ahead of benchmark/doc noise without hiding explicit queries."""
    sec_clauses = " ".join("AND s.filepath NOT LIKE ?" for _ in _SWEEP_SECONDARY_PREFIXES)
    sec_params = [f"{pref}%" for pref in _SWEEP_SECONDARY_PREFIXES]
    call_counts_cache: dict[str, int] | None = None

    def _get_prod_candidates(limit_rows: int = 2000) -> tuple[list[tuple[Any, ...]], dict[str, int]]:
        nonlocal call_counts_cache
        if call_counts_cache is None:
            call_counts_cache = {
                str(r[0]): int(r[1])
                for r in repo_conn.execute("SELECT callee_name, COUNT(*) FROM calls GROUP BY callee_name").fetchall()
            }
        rows = repo_conn.execute(
            f"""
            SELECT s.filepath, s.start_line, s.code_start_line, s.end_line, s.qualname, s.signature, s.tokens, s.kind
            FROM symbols s
            WHERE s.is_test = 0
              AND s.kind IN ('function', 'method', 'class')
              {sec_clauses}
            ORDER BY s.id ASC
            LIMIT ?
            """,
            (*sec_params, limit_rows),
        ).fetchall()
        return rows, call_counts_cache

    src_matches = bundle.get("source_matches")
    if isinstance(src_matches, list):
        primary_src = [e for e in src_matches if not _is_secondary_sweep_entry(e)]
        secondary_src = [e for e in src_matches if _is_secondary_sweep_entry(e)]
        if (not src_matches or secondary_src) and len(primary_src) < 4:
            existing_keys = {_strip_span_key(e) for e in primary_src}
            low_toks = [t.lower().strip("`'\"(),.:;") for t in raw_items if len(t.strip("`'\"(),.:;")) >= 3]
            rows, call_counts = _get_prod_candidates(2000)
            scored: list[tuple[int, int, int, str]] = []
            for fp, sl, csl, el, qn, sig, toks, kind in rows:
                span_key = f"{fp}:{sl}-{el}"
                if span_key in existing_keys:
                    continue
                leaf = str(qn).rsplit(".", 1)[-1]
                in_deg = call_counts.get(leaf, 0)
                hay = f"{fp} {qn} {toks}".lower()
                tok_hits = sum(1 for t in low_toks if t in hay)
                kind_rank = 1 if kind in ("function", "method", "class") else 0
                label = sw_core._format_span_label(fp, int(sl), int(csl or sl), int(el), qn, sig)
                scored.append((tok_hits, in_deg, kind_rank, label))
            scored.sort(key=lambda item: (-item[0], -item[1], -item[2]))
            backfill = [item[3] for item in scored[: max(0, 4 - len(primary_src))]]
            primary_src.extend(backfill)
        bundle["source_matches"] = (primary_src + secondary_src)[: max(len(src_matches), 14)]

    ppr_bridges = bundle.get("ppr_bridge_symbols")
    if isinstance(ppr_bridges, list):
        primary_ppr = [e for e in ppr_bridges if not _is_secondary_sweep_entry(e)]
        secondary_ppr = [e for e in ppr_bridges if _is_secondary_sweep_entry(e)]
        if not ppr_bridges or secondary_ppr:
            if len(primary_ppr) < 3:
                existing_ppr = {_strip_span_key(e) for e in (*primary_ppr, *(bundle.get("source_matches") or []))}
                rows, call_counts = _get_prod_candidates(2000)
                scored_ppr: list[tuple[int, int, str, str]] = []
                for fp, sl, csl, el, qn, sig, _toks, kind in rows:
                    span_key = f"{fp}:{sl}-{el}"
                    if span_key in existing_ppr:
                        continue
                    leaf = str(qn).rsplit(".", 1)[-1]
                    in_deg = call_counts.get(leaf, 0)
                    kind_rank = 1 if kind in ("function", "method", "class") else 0
                    label = sw_core._format_span_label(fp, int(sl), int(csl or sl), int(el), qn, sig)
                    scored_ppr.append((in_deg, kind_rank, span_key, label))
                scored_ppr.sort(key=lambda item: (-item[0], -item[1]))
                for _in_deg, _kr, span_key, label in scored_ppr:
                    if span_key in existing_ppr:
                        continue
                    existing_ppr.add(span_key)
                    primary_ppr.append(label)
                    if len(primary_ppr) >= 4:
                        break
            if primary_ppr:
                bundle["ppr_bridge_symbols"] = primary_ppr[: max(len(ppr_bridges), 5)]


def _is_excluded_subdir(parent: Path, dirname: str) -> bool:
    """Skip standard caches, hidden dirs, vendored packages, and nested third-party git clones."""
    if dirname in sw_core.SKIP_DIRS or dirname in _EXTRA_SKIP_DIRS or dirname.startswith("."):
        return True
    try:
        return (parent / dirname / ".git").exists()
    except OSError:
        return True


def _adopt_store_file_owner(target_path: Path, store_dir: Path, *, is_dir: bool = False) -> None:
    """When Docker root creates SQLite files in a host-owned store, adopt store_dir's UID/GID so host compaction stays writable."""
    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        return
    try:
        st = store_dir.lstat()
    except OSError:
        return
    if stat.S_ISLNK(st.st_mode) or (st.st_uid == 0 and st.st_gid == 0):
        return
    candidates = [target_path] if is_dir else [target_path, Path(f"{target_path}-wal"), Path(f"{target_path}-shm")]
    mode = 0o700 if is_dir else 0o660
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    if is_dir:
        flags |= getattr(os, "O_DIRECTORY", 0)
    for p in candidates:
        with contextlib.suppress(OSError):
            fd = os.open(p, flags)
            try:
                fst = os.fstat(fd)
                if (is_dir and stat.S_ISDIR(fst.st_mode)) or (not is_dir and stat.S_ISREG(fst.st_mode)):
                    os.fchown(fd, st.st_uid, st.st_gid)
                    os.fchmod(fd, mode)
            finally:
                os.close(fd)

DEFAULT_MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "gemma4:e2b": {
        "node": "local",
        "context_tokens": 16384,
        "role": "Fast Edge Triage & Compact Context Coder",
        "seed_guardrails": [
            (
                "surgical_hunk_bound",
                "edit_truncation",
                "Keep every edit_file hunk <= 18 lines with 4-6 verbatim context lines.",
            ),
            (
                "avoid_duplicate_plan_commands",
                "phase_budget",
                "Never emit the same tool call twice inside one plan; issue distinct read, symbol, or search calls per slot.",
            ),
        ],
    },
    "gemma4:e4b": {
        "node": "local",
        "context_tokens": 16384,
        "role": "Fast Edge Executor & Bugfix Coder",
        "seed_guardrails": [
            (
                "docstring_edit_hazard",
                "docstring_hazard",
                "Never include triple-quoted docstrings or Annotated[..., Doc(...)] blocks inside edit_file old_string; start edits on executable body lines below closing quotes.",
            ),
            (
                "surgical_hunk_bound",
                "edit_truncation",
                "Keep every edit_file hunk <= 18 lines with 4-6 verbatim context lines so 16k output/tool arguments never truncate.",
            ),
            (
                "test_immutability",
                "test_mutation",
                "Do not weaken or rewrite existing assertions under tests/ to force green runs; repair implementation source files instead.",
            ),
            (
                "unbounded_read_file_guard",
                "edit_truncation",
                "Never call read_file without explicit start_line and end_line (<= 60 lines) on files > 300 lines; use docstring-folded peek first, and switch to replace_span after 1 edit_file error.",
            ),
        ],
    },
    "qwen2.5-coder:7b": {
        "node": "local",
        "context_tokens": 16384,
        "role": "Compact Local Coder",
        "seed_guardrails": [
            (
                "sibling_self_consumer_check",
                "sibling_consumer",
                "Before changing a class helper or signature, inspect sibling methods consuming self.<symbol> and inbound_callers so return shapes stay consistent.",
            ),
            (
                "explicit_import_verify",
                "missing_import",
                "Verify every newly referenced symbol or typing construct is imported at the top of the module via symwal_audit before finishing.",
            ),
        ],
    },
    "qwen3-coder:30b": {
        "node": "local",
        "context_tokens": 32768,
        "role": "Heavy Local Coder & Code Auditor",
        "seed_guardrails": [
            (
                "certified_span_lock",
                "certified_span_clobber",
                "Certify verified spans via symwal_ticket(action='certify') during multi-file repairs so follow-up passes do not regress earlier hunks.",
            ),
            (
                "counterfactual_head_gate",
                "baseline_regression",
                "Treat any test that passed at HEAD/baseline and fails after edits as a blocker caused by the current diff.",
            ),
            (
                "avoid_repeat_phase_commands",
                "phase_budget",
                "Never re-propose identical symbol, dependency, grep, or manifest read calls already executed in earlier phases or Deduplicated Spans; target uninspected files or line spans.",
            ),
            (
                "phase1_dispatch_and_repro_integrity",
                "phase_budget",
                "Cap Phase-1 exploration to <= 4 calls (batching multi-pattern greps via pat1|pat2), and never delete a failing reproduction check without superseding the active ticket and repairing the implementation.",
            ),
        ],
    },
}

_MODEL_ALIASES: dict[str, str] = {
    "e2b": "gemma4:e2b",
    "gemma4-e2b": "gemma4:e2b",
    "gemma-4-e2b": "gemma4:e2b",
    "e4b": "gemma4:e4b",
    "gemma4": "gemma4:e4b",
    "gemma4-e4b": "gemma4:e4b",
    "gemma-4-e4b": "gemma4:e4b",
    "7b": "qwen2.5-coder:7b",
    "qwen7b": "qwen2.5-coder:7b",
    "qwen2.5-coder": "qwen2.5-coder:7b",
    "30b": "qwen3-coder:30b",
    "qwen30b": "qwen3-coder:30b",
    "qwen3-coder-30b": "qwen3-coder:30b",
}

_JS_EXTS = (".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx")
_POLYGLOT_TEXT_EXTS = (
    ".py",
    ".js",
    ".mjs",
    ".cjs",
    ".ts",
    ".tsx",
    ".jsx",
    ".md",
    ".yml",
    ".yaml",
    ".toml",
    ".json",
)
_JS_DECL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("class", re.compile(r"^\s*(?:export\s+(?:default\s+)?)?(?:abstract\s+)?class\s+([A-Za-z_$][A-Za-z0-9_$]*)(?:<[^>]*>)?(?:\s+extends\s+([A-Za-z0-9_$.]+))?")),
    ("function", re.compile(r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s*\*?\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?:<[^>]*>)?\s*\(([^)]*)\)")),
    ("function", re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)(?:\s*:\s*(?:[^=]|=>)+?)?\s*=\s*(?:async\s*)?(?:function\s*)?(?:<[^>]*>)?\s*\(([^)]*)\)(?:\s*:\s*[^={]+)?\s*(?:=>|\{)")),
    ("function", re.compile(r"^\s*(?:module\.)?exports\.([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s*)?(?:function\s*[A-Za-z0-9_$]*\s*)?\(([^)]*)\)")),
    ("method", re.compile(r"^[ \t]{2,8}(?:(?:public|private|protected|override|readonly)\s+)*(?:static\s+)?(?:async\s+)?(?!(?:if|for|while|switch|catch|return|function|constructor|get|set)\b)([A-Za-z_$][A-Za-z0-9_$]{2,})\s*(?:<[^>]*>)?\s*\(([^)]*)\)(?:\s*:\s*[^{]+)?\s*\{")),
]
_JS_CALL_RE = re.compile(r"\b([A-Za-z_$][A-Za-z0-9_$]{2,})\s*\(")
_JS_KEYWORDS = {
    "if",
    "for",
    "while",
    "switch",
    "catch",
    "return",
    "typeof",
    "await",
    "function",
    "constructor",
    "super",
    "import",
    "require",
}


_PLACEHOLDER_MODEL_TOKENS = {"", "<nil>", "nil", "null", "none", "undefined", "default"}
_PROFILES_FILE_CACHE: tuple[tuple[str, int, int] | None, dict[str, dict[str, Any]], dict[str, str]] = (
    None,
    DEFAULT_MODEL_PROFILES,
    _MODEL_ALIASES,
)


def get_active_model_profiles_and_aliases() -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Return `DEFAULT_MODEL_PROFILES` and `_MODEL_ALIASES` merged with optional `$SYMWAL_PROFILES_FILE` JSON."""
    global _PROFILES_FILE_CACHE
    raw_env = (os.environ.get("SYMWAL_PROFILES_FILE") or "").strip()
    if not raw_env:
        return DEFAULT_MODEL_PROFILES, _MODEL_ALIASES
    p = Path(raw_env).expanduser()
    try:
        st = p.lstat()
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or st.st_size > 524_288:
            return DEFAULT_MODEL_PROFILES, _MODEL_ALIASES
        sig = (str(p.resolve()), int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return DEFAULT_MODEL_PROFILES, _MODEL_ALIASES

    if _PROFILES_FILE_CACHE[0] == sig:
        return _PROFILES_FILE_CACHE[1], _PROFILES_FILE_CACHE[2]

    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return DEFAULT_MODEL_PROFILES, _MODEL_ALIASES
    if not isinstance(payload, dict):
        return DEFAULT_MODEL_PROFILES, _MODEL_ALIASES

    merged_profiles: dict[str, dict[str, Any]] = {
        k: {**v, "seed_guardrails": list(v.get("seed_guardrails", ()))}
        for k, v in DEFAULT_MODEL_PROFILES.items()
    }
    raw_models = payload.get("models")
    if isinstance(raw_models, dict):
        for mod_id, spec in raw_models.items():
            key = str(mod_id or "").strip()
            if not key or not isinstance(spec, dict):
                continue
            base = merged_profiles.get(key, {})
            existing_seeds: list[tuple[str, str, str]] = list(base.get("seed_guardrails", ()))
            seen_pks = {pk for pk, _, _ in existing_seeds}
            raw_seeds = spec.get("seed_guardrails")
            if isinstance(raw_seeds, list):
                for item in raw_seeds:
                    if isinstance(item, (list, tuple)) and len(item) == 3:
                        pk, cat, rule = str(item[0]).strip(), str(item[1]).strip(), str(item[2]).strip()
                        if pk and rule:
                            if pk in seen_pks:
                                existing_seeds = [
                                    (pk, cat or "custom", rule) if epk == pk else (epk, ecat, erule)
                                    for epk, ecat, erule in existing_seeds
                                ]
                            else:
                                existing_seeds.append((pk, cat or "custom", rule))
                                seen_pks.add(pk)
            ctx_tok = spec.get("context_tokens", base.get("context_tokens", 16384))
            ctx_int = int(ctx_tok) if isinstance(ctx_tok, int) and not isinstance(ctx_tok, bool) and ctx_tok > 0 else 16384
            merged_profiles[key] = {
                "node": str(spec.get("node") or base.get("node") or "local"),
                "context_tokens": ctx_int,
                "role": str(spec.get("role") or base.get("role") or "Custom Local Coder"),
                "seed_guardrails": existing_seeds,
            }

    merged_aliases = dict(_MODEL_ALIASES)
    raw_aliases = payload.get("aliases")
    if isinstance(raw_aliases, dict):
        for al, target in raw_aliases.items():
            al_k = str(al or "").strip().lower()
            tgt_v = str(target or "").strip()
            if al_k and tgt_v:
                merged_aliases[al_k] = tgt_v

    _PROFILES_FILE_CACHE = (sig, merged_profiles, merged_aliases)
    return merged_profiles, merged_aliases


def normalize_model_id(model_id: str | None = None) -> str:
    profiles, aliases = get_active_model_profiles_and_aliases()
    cleaned = (model_id or "").strip()
    if cleaned.lower() in _PLACEHOLDER_MODEL_TOKENS:
        cleaned = ""
    raw = (cleaned or os.environ.get("SYMWAL_DEFAULT_MODEL") or "gemma4:e4b").strip()
    if not raw or raw.lower() in _PLACEHOLDER_MODEL_TOKENS:
        return "gemma4:e4b"
    low = raw.lower()
    if low in aliases:
        return aliases[low]
    if low in profiles:
        return low
    return raw


def sanitize_model_slug(model_id: str) -> str:
    profiles, _ = get_active_model_profiles_and_aliases()
    canonical = normalize_model_id(model_id)
    if canonical in profiles:
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", canonical.replace(":", "_").replace("/", "_")).strip("._-")
        return slug[:80] or "default_model"
    low_slug = re.sub(r"[^a-z0-9._-]+", "_", canonical.lower().replace(":", "_").replace("/", "_")).strip("._-") or "model"
    suffix = hashlib.blake2b(canonical.encode("utf-8"), digest_size=4).hexdigest()
    return f"{low_slug[:64]}_{suffix}"


_FORBIDDEN_STORE_PREFIXES: tuple[str, ...] = (
    "/etc",
    "/private/etc",
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/boot",
    "/proc",
    "/sys",
    "/root",
    "/run",
    "/var/run",
    "/private/var/run",
)


def _validate_store_dir_override(raw_dir: str | Path, source_label: str) -> Path:
    """Validate explicit/env store-dir overrides for path safety and writability (`SEC-01`)."""
    raw_str = str(raw_dir).strip()
    if not raw_str or "\x00" in raw_str:
        raise ValueError(f"Invalid {source_label}: path must be a non-empty string without null bytes")
    expanded = Path(raw_str).expanduser()
    if expanded.is_symlink():
        raise ValueError(f"Invalid {source_label} '{expanded}': refusing symlink store directory")
    unresolved_posix = Path(os.path.abspath(str(expanded))).as_posix()
    target = expanded.resolve()
    posix_target = target.as_posix()
    for candidate_posix in (unresolved_posix, posix_target):
        if candidate_posix == "/" or len(Path(candidate_posix).parts) <= 1:
            raise ValueError(f"Invalid {source_label} '{candidate_posix}': refusing filesystem root")
        if candidate_posix == "/dev" or (
            candidate_posix.startswith("/dev/") and not candidate_posix.startswith("/dev/shm/")
        ):
            raise ValueError(f"Invalid {source_label} '{candidate_posix}': refusing device path outside /dev/shm")
        for bad_prefix in _FORBIDDEN_STORE_PREFIXES:
            if candidate_posix == bad_prefix or candidate_posix.startswith(bad_prefix + "/"):
                raise ValueError(
                    f"Invalid {source_label} '{candidate_posix}': protected system directory '{bad_prefix}' is forbidden"
                )
    if target.exists() and not target.is_dir():
        raise ValueError(f"Invalid {source_label} '{posix_target}': target exists and is not a directory")
    probe = target
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    if not os.access(probe, os.W_OK | os.X_OK):
        raise ValueError(f"Invalid {source_label} '{posix_target}': nearest existing directory '{probe}' is not writable")
    return target


def resolve_store_dir(explicit_dir: str | Path | None = None) -> Path:
    """Resolve persistent storage directory (`explicit_dir` -> `$SYMWAL_STORE_DIR` -> `$XDG_DATA_HOME/symwal` -> `~/.local/share/symwal`)."""
    if explicit_dir is not None and str(explicit_dir).strip() != "":
        target = _validate_store_dir_override(explicit_dir, "explicit_dir")
    elif os.environ.get("SYMWAL_STORE_DIR", "").strip():
        target = _validate_store_dir_override(os.environ["SYMWAL_STORE_DIR"], "SYMWAL_STORE_DIR")
    elif os.environ.get("XDG_DATA_HOME", "").strip():
        target = _validate_store_dir_override(Path(os.environ["XDG_DATA_HOME"]) / "symwal", "XDG_DATA_HOME")
    else:
        target = Path.home() / ".local" / "share" / "symwal"

    if target.is_symlink():
        raise ValueError(f"Invalid store_dir '{target}': refusing symlink directory")
    target.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(target, 0o700)
    for sub in ("models", "repos"):
        sd = target / sub
        if sd.is_symlink():
            raise ValueError(f"Invalid store_dir subdirectory '{sd}': refusing symlink directory")
        sd.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(sd, 0o700)
        _adopt_store_file_owner(sd, target, is_dir=True)
    return target


def _parse_js_ts_index_rows(
    fpath: Path, rel: str
) -> tuple[list[tuple[str, int, int, str, str, str, int, int, int, str]], list[tuple[str, str, int, str]]]:
    """Lightweight deterministic declaration + call-edge scanner for JS/TS modules."""
    sym_rows: list[tuple[str, int, int, str, str, str, int, int, int, str]] = []
    call_rows: list[tuple[str, str, int, str]] = []
    try:
        lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return sym_rows, call_rows

    is_test = int(_is_test_filepath(rel))

    decls: list[tuple[int, str, str, str]] = []
    for idx, line in enumerate(lines, 1):
        for kind, pat in _JS_DECL_PATTERNS:
            m = pat.match(line)
            if m:
                name = m.group(1)
                detail = (m.group(2) or "").strip()
                if kind == "class":
                    sig = f"class {name}" + (f" extends {detail}" if detail else "")
                elif kind == "method":
                    sig = f"method {name}({detail[:75]})"
                else:
                    sig = f"function {name}({detail[:75]})"
                decls.append((idx, kind, name, sig[:110]))
                break

    total_lines = max(1, len(lines))
    for i, (s_ln, kind, name, sig) in enumerate(decls):
        next_start = decls[i + 1][0] - 1 if i + 1 < len(decls) else total_lines
        e_ln = max(s_ln, min(total_lines, next_start, s_ln + 160))
        toks = sw_core.split_identifier_tokens(f"{rel} {name}")
        sym_rows.append((rel, is_test, 0, kind, name, toks, s_ln, s_ln, e_ln, sig))
        if not is_test:
            seen_calls: set[tuple[int, str]] = set()
            for lno in range(s_ln, e_ln + 1):
                raw_ln = lines[lno - 1]
                if raw_ln.lstrip().startswith(("//", "*", "/*")):
                    continue
                for cm in _JS_CALL_RE.finditer(raw_ln):
                    callee = cm.group(1)
                    if callee not in _JS_KEYWORDS and callee != name and (lno, callee) not in seen_calls:
                        seen_calls.add((lno, callee))
                        call_rows.append((rel, name, lno, callee))

    return sym_rows, call_rows


def _ensure_symwal_repo_indexed(
    repo_conn: sqlite3.Connection, repo_root: Path, force: bool = False
) -> tuple[int, int, int]:
    """Incrementally index both `.py` (full AST) and `.js/.ts` (declarations + call edges) by `(mtime_ns, size)`."""
    existing = {
        r[0]: (int(r[1]), int(r[2]))
        for r in repo_conn.execute("SELECT filepath, mtime_ns, size FROM files").fetchall()
    }
    root_resolved = repo_root.resolve()
    disk_files: dict[str, tuple[int, int, Path]] = {}
    for root_str, dirs, files in os.walk(root_resolved):
        root_path = Path(root_str)
        dirs[:] = sorted(d for d in dirs if not _is_excluded_subdir(root_path, d))
        for fn in sorted(files):
            if fn.endswith((".py", *_JS_EXTS)):
                fpath = Path(root_str) / fn
                try:
                    fpath_resolved = fpath.resolve()
                    if not fpath_resolved.is_relative_to(root_resolved):
                        continue
                    st = fpath_resolved.stat()
                except (OSError, ValueError):
                    continue
                if not stat.S_ISREG(st.st_mode) or st.st_size > 1_200_000:
                    continue
                rel = fpath.relative_to(root_resolved).as_posix()
                disk_files[rel] = (st.st_mtime_ns, st.st_size, fpath_resolved)

    removed = set(existing) - set(disk_files)
    changed = [
        rel
        for rel, (m_ns, sz, _p) in disk_files.items()
        if force or existing.get(rel) != (m_ns, sz)
    ]

    has_fts = sw_core._has_fts5(repo_conn)
    if removed or changed:
        dirty_all = list(removed) + changed
        for rel in dirty_all:
            if has_fts:
                repo_conn.execute("DELETE FROM symbols_fts WHERE filepath = ?", (rel,))
            repo_conn.execute("DELETE FROM symbols WHERE filepath = ?", (rel,))
            repo_conn.execute("DELETE FROM calls WHERE caller_file = ?", (rel,))
            if rel in removed:
                repo_conn.execute("DELETE FROM files WHERE filepath = ?", (rel,))

        new_syms: list[tuple[str, int, int, str, str, str, int, int, int, str]] = []
        new_calls: list[tuple[str, str, int, str]] = []
        new_files: list[tuple[str, int, int]] = []
        for rel in changed:
            m_ns, sz, fpath = disk_files[rel]
            if rel.endswith(".py"):
                sym_rows, call_rows = sw_core._parse_file_index_rows(fpath, rel)
            else:
                sym_rows, call_rows = _parse_js_ts_index_rows(fpath, rel)
            new_syms.extend(sym_rows)
            new_calls.extend(call_rows)
            new_files.append((rel, m_ns, sz))

        if new_syms:
            repo_conn.executemany(
                """
                INSERT INTO symbols(filepath, is_test, is_overload, kind, qualname, tokens, start_line, code_start_line, end_line, signature)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                new_syms,
            )
        if new_calls:
            repo_conn.executemany(
                "INSERT INTO calls(caller_file, caller_qual, caller_line, callee_name) VALUES (?, ?, ?, ?)",
                new_calls,
            )
        if new_files:
            repo_conn.executemany(
                "INSERT OR REPLACE INTO files(filepath, mtime_ns, size) VALUES (?, ?, ?)",
                new_files,
            )
        if has_fts and changed:
            for i in range(0, len(changed), 500):
                chunk = changed[i : i + 500]
                ph = ",".join("?" for _ in chunk)
                inserted = repo_conn.execute(
                    f"SELECT id, filepath, qualname, tokens, signature FROM symbols WHERE filepath IN ({ph})",
                    chunk,
                ).fetchall()
                if inserted:
                    repo_conn.executemany(
                        "INSERT INTO symbols_fts(sym_id, filepath, qualname, tokens, signature) VALUES (?, ?, ?, ?, ?)",
                        [(str(r[0]), r[1], r[2], r[3], r[4]) for r in inserted],
                    )
        repo_conn.commit()

    n_syms = int(repo_conn.execute("SELECT COUNT(*) FROM symbols").fetchone()[0])
    n_calls = int(repo_conn.execute("SELECT COUNT(*) FROM calls").fetchone()[0])
    return n_syms, n_calls, len(changed)


def _polyglot_literal_grep(
    repo_root: Path,
    patterns: list[str],
    path_prefix: str = "",
    limit: int = 16,
    *,
    max_files: int = 600,
    deadline_s: float = 0.5,
) -> list[str]:
    expanded_pats: list[str] = []
    for raw_p in patterns:
        p = raw_p.strip()
        if not p:
            continue
        if "|" in p:
            for alt in p.split("|"):
                a = alt.strip()
                if len(a) >= 3 and a not in expanded_pats:
                    expanded_pats.append(a)
        elif len(p) >= 3 and p not in expanded_pats:
            expanded_pats.append(p)
    if not expanded_pats:
        return []
    low_pats = [p.lower() for p in expanded_pats[:16]]
    root_resolved = repo_root.resolve()
    pref = path_prefix.strip().strip("/")
    start_dir = (root_resolved / pref).resolve() if pref else root_resolved
    if not start_dir.is_relative_to(root_resolved) or not start_dir.exists():
        return []

    file_cap = max(1, int(max_files))
    walk_cap = max(file_cap * 4, 2000)
    deadline = time.monotonic() + max(0.05, float(deadline_s))
    code_exts = (".py", *_JS_EXTS)
    primary_code_files: list[Path] = []
    secondary_code_files: list[Path] = []
    doc_files: list[Path] = []
    _primary_dirs = frozenset({"src", "lib", "pkg", "app", "core", "skills"})
    _secondary_dirs = frozenset({"benchmark", "benchmarks", "examples", "fixtures", "docs", "test", "tests", "__tests__"})

    def _dir_sort_key(dirname: str) -> tuple[int, str]:
        low = dirname.lower()
        if low in _primary_dirs:
            return (0, dirname)
        if low in _secondary_dirs:
            return (2, dirname)
        return (1, dirname)

    if start_dir.is_file():
        if start_dir.name.endswith(_POLYGLOT_TEXT_EXTS):
            primary_code_files.append(start_dir)
    elif start_dir.is_dir():
        for walked_dirs, (root_str, dirs, files) in enumerate(os.walk(start_dir), 1):
            if walked_dirs % 16 == 0 and time.monotonic() >= deadline:
                break
            root_path = Path(root_str)
            dirs[:] = sorted((d for d in dirs if not _is_excluded_subdir(root_path, d)), key=_dir_sort_key)
            for fn in sorted(files):
                fpath = Path(root_str) / fn
                if fn.endswith(code_exts):
                    try:
                        rel_cand = fpath.relative_to(root_resolved).as_posix()
                    except ValueError:
                        rel_cand = fn
                    if _is_secondary_sweep_entry(rel_cand) or _is_test_filepath(rel_cand):
                        secondary_code_files.append(fpath)
                    else:
                        primary_code_files.append(fpath)
                elif fn.endswith(_POLYGLOT_TEXT_EXTS):
                    doc_files.append(fpath)
                if len(primary_code_files) + len(secondary_code_files) + len(doc_files) >= walk_cap:
                    break
            if len(primary_code_files) + len(secondary_code_files) + len(doc_files) >= walk_cap:
                break

    files_to_scan = primary_code_files + secondary_code_files + doc_files
    buckets: tuple[list[str], list[str]] = ([], [])

    for idx, fpath in enumerate(files_to_scan):
        if idx >= file_cap or (idx > 0 and idx % 24 == 0 and time.monotonic() >= deadline):
            break
        try:
            fpath_resolved = fpath.resolve()
            if not fpath_resolved.is_relative_to(root_resolved):
                continue
            if fpath_resolved.stat().st_size > 1_200_000:
                continue
            rel = fpath_resolved.relative_to(root_resolved).as_posix()
            text = fpath_resolved.read_text(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            continue
        t_low = text.lower()
        if not any(lp in t_low for lp in low_pats):
            continue
        is_test_file = int(_is_test_filepath(rel))
        for lno, raw_ln in enumerate(text.splitlines(), 1):
            if any(lp in raw_ln.lower() for lp in low_pats):
                snippet = raw_ln.strip()
                if len(snippet) > 150:
                    snippet = snippet[:147] + "..."
                if is_test_file == 0 or len(buckets[1]) < limit:
                    buckets[is_test_file].append(f"{rel}:{lno}: {snippet}")
                if len(buckets[0]) >= limit:
                    return buckets[0][:limit]
    return (buckets[0] + buckets[1])[:limit]


class SymWALStore:
    """Manages shared incremental repo AST/PPR indexes + isolated per-model persistent SQLite brains."""

    def __init__(self, store_dir: str | Path | None = None) -> None:
        self.store_dir = resolve_store_dir(store_dir)
        self.models_dir = self.store_dir / "models"
        self.repos_dir = self.store_dir / "repos"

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

    def _open_repo_db(self, repo_root: Path) -> tuple[sqlite3.Connection, str, Path]:
        ws_hash, db_path = self.repo_db_path(repo_root)
        conn = sqlite3.connect(str(db_path), timeout=15.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=10000")
            already_v8 = False
            try:
                v8_row = conn.execute("SELECT value FROM meta WHERE key = 'schema_v8'").fetchone()
                root_row = conn.execute("SELECT value FROM meta WHERE key = 'repo_root'").fetchone()
                already_v8 = bool(v8_row and v8_row[0] == "1" and root_row and root_row[0] == str(repo_root))
            except sqlite3.OperationalError:
                already_v8 = False
            if not already_v8:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
                    CREATE TABLE IF NOT EXISTS files (
                        filepath TEXT PRIMARY KEY,
                        mtime_ns INTEGER NOT NULL,
                        size INTEGER NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS symbols (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        filepath TEXT NOT NULL,
                        is_test INTEGER NOT NULL,
                        is_overload INTEGER NOT NULL DEFAULT 0,
                        kind TEXT NOT NULL,
                        qualname TEXT NOT NULL,
                        tokens TEXT NOT NULL,
                        start_line INTEGER NOT NULL,
                        code_start_line INTEGER NOT NULL DEFAULT 1,
                        end_line INTEGER NOT NULL,
                        signature TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_sym_file ON symbols(filepath);
                    CREATE INDEX IF NOT EXISTS idx_sym_qual ON symbols(qualname);
                    CREATE TABLE IF NOT EXISTS calls (
                        caller_file TEXT NOT NULL,
                        caller_qual TEXT NOT NULL,
                        caller_line INTEGER NOT NULL,
                        callee_name TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_calls_file ON calls(caller_file);
                    CREATE INDEX IF NOT EXISTS idx_calls_callee ON calls(callee_name);
                    CREATE TABLE IF NOT EXISTS repo_seen_peeks (
                        session_id TEXT NOT NULL,
                        span_key TEXT NOT NULL,
                        created_at REAL NOT NULL,
                        PRIMARY KEY (session_id, span_key)
                    );
                    CREATE TABLE IF NOT EXISTS repo_sweep_spec (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL,
                        updated_at REAL NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS repo_sweep_tickets (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        repo_root TEXT NOT NULL,
                        owner_model TEXT NOT NULL DEFAULT '',
                        status TEXT NOT NULL,
                        supersedes_id INTEGER,
                        spec_text TEXT NOT NULL,
                        superseded_reason TEXT NOT NULL DEFAULT '',
                        git_diff_stat TEXT NOT NULL DEFAULT '',
                        created_at REAL NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_repo_sweep_tickets_status ON repo_sweep_tickets(status);
                    CREATE TABLE IF NOT EXISTS repo_sweep_certified_spans (
                        filepath TEXT NOT NULL,
                        start_line INTEGER NOT NULL,
                        end_line INTEGER NOT NULL,
                        span_hash TEXT NOT NULL,
                        note TEXT NOT NULL DEFAULT '',
                        owner_model TEXT NOT NULL DEFAULT '',
                        created_at REAL NOT NULL,
                        PRIMARY KEY (filepath, start_line, end_line)
                    );
                    CREATE TABLE IF NOT EXISTS repo_jit_cache (
                        cache_key TEXT PRIMARY KEY,
                        kind TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        updated_at REAL NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_repo_jit_cache_updated ON repo_jit_cache(updated_at);
                    """
                )
                try:
                    conn.execute(
                        "CREATE VIRTUAL TABLE IF NOT EXISTS symbols_fts USING fts5(sym_id UNINDEXED, filepath, qualname, tokens, signature)"
                    )
                    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('fts5_enabled', '1')")
                except sqlite3.OperationalError:
                    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('fts5_enabled', '0')")
                if hasattr(sw_core, "_ensure_skill_cards_seeded"):
                    sw_core._ensure_skill_cards_seeded(conn)
                    _ensure_extra_skill_cards_seeded(conn)
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_v7', '1')")
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_v8', '1')")
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('repo_root', ?)", (str(repo_root),))
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('updated_at', ?)", (str(time.time()),))
                conn.commit()
                _adopt_store_file_owner(db_path, self.store_dir)
            return conn, ws_hash, db_path
        except BaseException:
            conn.close()
            raise

    def _open_model_db(self, model_id: str | None = None) -> tuple[sqlite3.Connection, str, Path]:
        canonical, db_path = self.model_db_path(model_id)
        conn = sqlite3.connect(str(db_path), timeout=15.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=10000")
            profiles, _ = get_active_model_profiles_and_aliases()
            profile = profiles.get(canonical, {})
            expected_meta: dict[str, str] = {"schema_ready": "1", "model_id": canonical}
            if profile:
                expected_meta["node"] = str(profile["node"])
                expected_meta["role"] = str(profile["role"])
                expected_meta["context_tokens"] = str(profile["context_tokens"])
            expected_seeds = [
                (str(p_key), str(cat), str(rule))
                for p_key, cat, rule in profile.get("seed_guardrails", ())
            ]

            needs_schema = True
            existing_meta: dict[str, str] = {}
            existing_seeds: dict[str, tuple[str, str, str]] = {}
            try:
                existing_meta = {
                    str(r[0]): str(r[1])
                    for r in conn.execute("SELECT key, value FROM model_meta").fetchall()
                }
                if existing_meta.get("schema_ready") == "1":
                    needs_schema = False
                    if expected_seeds:
                        existing_seeds = {
                            str(r[0]): (str(r[1]), str(r[2]), str(r[3]))
                            for r in conn.execute(
                                "SELECT pattern_key, category, rule_text, source FROM model_guardrails WHERE ws_scope = '*'"
                            ).fetchall()
                        }
            except sqlite3.OperationalError:
                needs_schema = True

            needs_meta_write = (
                "created_at" not in existing_meta
                or any(existing_meta.get(k) != v for k, v in expected_meta.items())
            )
            needs_seed_write = any(
                existing_seeds.get(p_key) != (cat, rule, "fleet_seed")
                for p_key, cat, rule in expected_seeds
            )
            if not needs_schema and not needs_meta_write and not needs_seed_write:
                return conn, canonical, db_path

            if needs_schema:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS model_meta (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS model_guardrails (
                        pattern_key TEXT NOT NULL,
                        ws_scope TEXT NOT NULL DEFAULT '*',
                        category TEXT NOT NULL,
                        rule_text TEXT NOT NULL,
                        hit_count INTEGER NOT NULL DEFAULT 1,
                        fixed_count INTEGER NOT NULL DEFAULT 0,
                        source TEXT NOT NULL DEFAULT 'seed',
                        updated_at REAL NOT NULL,
                        PRIMARY KEY (pattern_key, ws_scope)
                    );
                    CREATE TABLE IF NOT EXISTS ws_spec_state (
                        ws_hash TEXT NOT NULL,
                        key TEXT NOT NULL,
                        value TEXT NOT NULL,
                        updated_at REAL NOT NULL,
                        PRIMARY KEY (ws_hash, key)
                    );
                    CREATE TABLE IF NOT EXISTS ws_tickets (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ws_hash TEXT NOT NULL,
                        repo_root TEXT NOT NULL,
                        status TEXT NOT NULL,
                        supersedes_id INTEGER,
                        spec_text TEXT NOT NULL,
                        superseded_reason TEXT NOT NULL DEFAULT '',
                        git_diff_stat TEXT NOT NULL DEFAULT '',
                        created_at REAL NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_ws_tickets_lookup ON ws_tickets(ws_hash, status);
                    CREATE TABLE IF NOT EXISTS ws_certified_spans (
                        ws_hash TEXT NOT NULL,
                        filepath TEXT NOT NULL,
                        start_line INTEGER NOT NULL,
                        end_line INTEGER NOT NULL,
                        span_hash TEXT NOT NULL,
                        note TEXT NOT NULL DEFAULT '',
                        created_at REAL NOT NULL,
                        PRIMARY KEY (ws_hash, filepath, start_line, end_line)
                    );
                    CREATE TABLE IF NOT EXISTS ws_attempts (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ws_hash TEXT NOT NULL,
                        target TEXT NOT NULL,
                        outcome TEXT NOT NULL,
                        note TEXT NOT NULL,
                        created_at REAL NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_ws_attempts_ws ON ws_attempts(ws_hash, id);
                    CREATE TABLE IF NOT EXISTS ws_seen_peeks (
                        ws_hash TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        span_key TEXT NOT NULL,
                        created_at REAL NOT NULL,
                        PRIMARY KEY (ws_hash, session_id, span_key)
                    );
                    CREATE TABLE IF NOT EXISTS ws_session_hud (
                        ws_hash TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        sw_turn_seq INTEGER NOT NULL DEFAULT 0,
                        started_at REAL NOT NULL,
                        saved_goal TEXT NOT NULL DEFAULT '',
                        explore_calls INTEGER NOT NULL DEFAULT 0,
                        staged_edits INTEGER NOT NULL DEFAULT 0,
                        pending_audit INTEGER NOT NULL DEFAULT 0,
                        has_undef INTEGER NOT NULL DEFAULT 0,
                        last_audit_ok INTEGER,
                        last_action TEXT NOT NULL DEFAULT '',
                        dirty_files_json TEXT NOT NULL DEFAULT '[]',
                        updated_at REAL NOT NULL,
                        PRIMARY KEY (ws_hash, session_id)
                    );
                    CREATE TABLE IF NOT EXISTS ws_audit_meta (
                        ws_hash TEXT NOT NULL,
                        key TEXT NOT NULL,
                        value TEXT NOT NULL,
                        PRIMARY KEY (ws_hash, key)
                    );
                    """
                )
            now = time.time()
            if needs_schema or needs_meta_write:
                conn.execute("INSERT OR IGNORE INTO model_meta(key, value) VALUES ('created_at', ?)", (str(now),))
                for meta_k, meta_v in expected_meta.items():
                    conn.execute(
                        """
                        INSERT INTO model_meta(key, value) VALUES (?, ?)
                        ON CONFLICT(key) DO UPDATE SET value = excluded.value
                        WHERE model_meta.value <> excluded.value
                        """,
                        (meta_k, meta_v),
                    )
            if needs_schema or needs_seed_write:
                for p_key, cat, rule in expected_seeds:
                    conn.execute(
                        """
                        INSERT INTO model_guardrails(pattern_key, ws_scope, category, rule_text, hit_count, fixed_count, source, updated_at)
                        VALUES (?, '*', ?, ?, 1, 0, 'fleet_seed', ?)
                        ON CONFLICT(pattern_key, ws_scope) DO UPDATE SET
                            source = 'fleet_seed',
                            category = excluded.category,
                            rule_text = excluded.rule_text
                        WHERE model_guardrails.source <> 'fleet_seed'
                           OR model_guardrails.category <> excluded.category
                           OR model_guardrails.rule_text <> excluded.rule_text
                        """,
                        (p_key, cat, rule, now),
                    )
            conn.commit()
            _adopt_store_file_owner(db_path, self.store_dir)
            return conn, canonical, db_path
        except BaseException:
            conn.close()
            raise

    def seed_fleet_models(self) -> list[dict[str, Any]]:
        """Initialize persistent SQLite brains for all active local model profiles."""
        profiles, _ = get_active_model_profiles_and_aliases()
        seeded: list[dict[str, Any]] = []
        for model_id in profiles:
            conn, canonical, db_path = self._open_model_db(model_id)
            with contextlib.closing(conn):
                cnt = conn.execute("SELECT COUNT(*) FROM model_guardrails").fetchone()[0]
                seeded.append(
                    {
                        "model_id": canonical,
                        "db_path": str(db_path),
                        "guardrails_count": int(cnt),
                        "node": profiles[canonical]["node"],
                        "context_tokens": profiles[canonical]["context_tokens"],
                    }
                )
        return seeded

    def ensure_repo_indexed(self, repo_conn: sqlite3.Connection, repo_root: Path, force: bool = False) -> tuple[int, int, int]:
        """Incrementally index both `.py` (full AST) and `.js/.ts` (declarations + call edges) by `(mtime_ns, size)`."""
        return _ensure_symwal_repo_indexed(repo_conn, repo_root, force=force)

    def get_model_guardrails(
        self, model_conn: sqlite3.Connection, ws_hash: str, limit: int = 6
    ) -> list[dict[str, Any]]:
        rows = model_conn.execute(
            """
            SELECT pattern_key, ws_scope, category, rule_text, hit_count, fixed_count, source
            FROM model_guardrails
            WHERE ws_scope IN ('*', ?)
            ORDER BY (CASE WHEN ws_scope = ? THEN 2 ELSE 0 END + hit_count) DESC, updated_at DESC
            LIMIT ?
            """,
            (ws_hash, ws_hash, limit),
        ).fetchall()
        return [
            {
                "pattern_key": r[0],
                "scope": "repo" if r[1] != "*" else "global",
                "category": r[2],
                "rule": r[3],
                "hits": int(r[4]),
                "fixes": int(r[5]),
                "source": r[6],
            }
            for r in rows
        ]

    def remember_guardrail(
        self,
        model_id: str | None,
        pattern_key: str,
        rule_text: str,
        *,
        category: str = "custom",
        repo_path: str | Path | None = None,
        global_scope: bool = True,
    ) -> dict[str, Any]:
        clean_key = re.sub(r"[^a-zA-Z0-9_.:-]+", "_", pattern_key.strip())[:64].strip("_.:-")
        if not clean_key or not rule_text.strip():
            raise ValueError("pattern_key and rule_text must be non-empty")
        ws_scope = "*"
        if not global_scope:
            ws_scope = sw_core.workspace_hash(self.resolve_repo_root(repo_path))

        model_conn, canonical, db_path = self._open_model_db(model_id)
        with contextlib.closing(model_conn):
            self._upsert_guardrail(
                model_conn,
                pattern_key=clean_key,
                ws_scope=ws_scope,
                category=category,
                rule_text=rule_text.strip()[:360],
                source="learned",
            )
            model_conn.commit()
        return {
            "model_id": canonical,
            "model_db": str(db_path),
            "pattern_key": clean_key,
            "scope": "global" if ws_scope == "*" else ws_scope,
        }

    def _upsert_guardrail(
        self,
        model_conn: sqlite3.Connection,
        *,
        pattern_key: str,
        ws_scope: str,
        category: str,
        rule_text: str,
        source: str = "audit_auto",
    ) -> None:
        now = time.time()
        model_conn.execute(
            """
            INSERT INTO model_guardrails(pattern_key, ws_scope, category, rule_text, hit_count, fixed_count, source, updated_at)
            VALUES (?, ?, ?, ?, 1, 0, ?, ?)
            ON CONFLICT(pattern_key, ws_scope) DO UPDATE SET
                hit_count = hit_count + 1,
                category = excluded.category,
                rule_text = excluded.rule_text,
                updated_at = excluded.updated_at
            """,
            (pattern_key, ws_scope, category, rule_text[:360], source, now),
        )

    def get_workspace_lineage(self, model_conn: sqlite3.Connection, ws_hash: str) -> dict[str, Any]:
        spec = dict(
            model_conn.execute(
                "SELECT key, value FROM ws_spec_state WHERE ws_hash = ? ORDER BY key", (ws_hash,)
            ).fetchall()
        )
        act = model_conn.execute(
            "SELECT id, supersedes_id, spec_text FROM ws_tickets WHERE ws_hash = ? AND status = 'ACTIVE' ORDER BY id DESC LIMIT 1",
            (ws_hash,),
        ).fetchone()
        active_ticket = (
            {"ticket_id": int(act[0]), "supersedes_id": act[1], "spec": act[2]} if act is not None else None
        )
        superseded = [
            {
                "ticket_id": int(r[0]),
                "why_superseded_DO_NOT_REPEAT": r[1][:200],
                "prior_spec": r[2][:220],
            }
            for r in model_conn.execute(
                """
                SELECT id, superseded_reason, spec_text
                FROM ws_tickets
                WHERE ws_hash = ?
                  AND (status = 'SUPERSEDED' OR (status = 'RESOLVED' AND LOWER(superseded_reason) LIKE 'refuted%'))
                ORDER BY id DESC LIMIT 4
                """,
                (ws_hash,),
            ).fetchall()
        ]
        certified = [
            f"{r[0]}:{r[1]}-{r[2]}" + (f" ({r[3]})" if r[3] else "")
            for r in model_conn.execute(
                "SELECT filepath, start_line, end_line, note FROM ws_certified_spans WHERE ws_hash = ? ORDER BY filepath, start_line",
                (ws_hash,),
            ).fetchall()
        ]
        attempts = [
            {"target": r[0], "outcome": r[1], "note": r[2]}
            for r in model_conn.execute(
                "SELECT target, outcome, note FROM ws_attempts WHERE ws_hash = ? ORDER BY id DESC LIMIT 5",
                (ws_hash,),
            ).fetchall()
        ]
        return {
            "saved_spec": spec,
            "active_ticket": active_ticket,
            "superseded_tombstones": superseded,
            "certified_spans": certified,
            "recent_attempts": attempts,
        }

    def get_shared_sweep_lineage(
        self, repo_conn: sqlite3.Connection, model_conn: sqlite3.Connection, ws_hash: str
    ) -> dict[str, Any]:
        base = self.get_workspace_lineage(model_conn, ws_hash)
        shared_spec = dict(
            repo_conn.execute("SELECT key, value FROM repo_sweep_spec ORDER BY key").fetchall()
        )
        has_shared_tickets = (
            repo_conn.execute("SELECT 1 FROM repo_sweep_tickets LIMIT 1").fetchone() is not None
        )
        act = repo_conn.execute(
            "SELECT id, supersedes_id, spec_text, owner_model FROM repo_sweep_tickets WHERE status = 'ACTIVE' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        active_ticket = (
            {
                "ticket_id": int(act[0]),
                "supersedes_id": act[1],
                "spec": act[2],
                "owner_model": act[3] or None,
            }
            if act is not None
            else (None if has_shared_tickets else base["active_ticket"])
        )
        sup_rows = repo_conn.execute(
            """
            SELECT id, superseded_reason, spec_text
            FROM repo_sweep_tickets
            WHERE status = 'SUPERSEDED' OR (status = 'RESOLVED' AND LOWER(superseded_reason) LIKE 'refuted%')
            ORDER BY id DESC LIMIT 4
            """
        ).fetchall()
        superseded = (
            [
                {
                    "ticket_id": int(r[0]),
                    "why_superseded_DO_NOT_REPEAT": r[1][:200],
                    "prior_spec": r[2][:220],
                }
                for r in sup_rows
            ]
            if (sup_rows or has_shared_tickets)
            else base["superseded_tombstones"]
        )
        cert_seen: set[tuple[str, int, int]] = set()
        certified: list[str] = []
        for r in repo_conn.execute(
            "SELECT filepath, start_line, end_line, note FROM repo_sweep_certified_spans ORDER BY filepath, start_line"
        ).fetchall():
            ck = (str(r[0]), int(r[1]), int(r[2]))
            cert_seen.add(ck)
            certified.append(f"{r[0]}:{r[1]}-{r[2]}" + (f" ({r[3]})" if r[3] else ""))
        for r in model_conn.execute(
            "SELECT filepath, start_line, end_line, note FROM ws_certified_spans WHERE ws_hash = ? ORDER BY filepath, start_line",
            (ws_hash,),
        ).fetchall():
            ck = (str(r[0]), int(r[1]), int(r[2]))
            if ck not in cert_seen:
                cert_seen.add(ck)
                certified.append(f"{r[0]}:{r[1]}-{r[2]}" + (f" ({r[3]})" if r[3] else ""))
        return {
            "saved_spec": shared_spec or base["saved_spec"],
            "active_ticket": active_ticket,
            "superseded_tombstones": superseded,
            "certified_spans": certified,
            "recent_attempts": base["recent_attempts"],
        }

    def _arbitrate_session_hud(
        self,
        model_conn: sqlite3.Connection,
        repo_root: Path,
        ws_hash: str,
        session_id: str,
        *,
        post_action: str = "",
        goal: str = "",
        dirty_files_override: list[str] | None = None,
        audit_ok: bool | None = None,
        has_undef: bool = False,
    ) -> dict[str, Any]:
        """PyBot 3-phase `observe -> propose -> arbiter.choose` + `not_this` turn-scope controller (`ARCH-SW-189`).

        Persists per-(ws_hash, session_id) state inside SQLite so context compaction never causes phase amnesia
        or premature unverified submission.
        """
        if session_id.startswith("sweep:"):
            goal_snip = goal.strip()[:70] if goal and goal.strip() else ""
            return {
                "turn_hud": f"session={session_id} | phase=READ_ONLY_SWEEP"
                + (f" | goal={goal_snip}" if goal_snip else ""),
                "arbitrated_phase": "READ_ONLY_SWEEP",
                "turn_scope": "READ_ONLY_SWEEP: Inspect unvisited spans/symbols via AST/PPR and verify findings without mutating tracked files.",
                "not_this": [],
                "pending_audit": False,
            }
        now = time.time()
        row = model_conn.execute(
            """
            SELECT sw_turn_seq, started_at, saved_goal, explore_calls, staged_edits,
                   pending_audit, has_undef, last_audit_ok, last_action, dirty_files_json
            FROM ws_session_hud
            WHERE ws_hash = ? AND session_id = ?
            """,
            (ws_hash, session_id),
        ).fetchone()
        if row is not None:
            sw_turn_seq = int(row[0]) + 1
            started_at = float(row[1])
            saved_goal = str(row[2] or "")
            exp_n = int(row[3])
            staged_n = int(row[4])
            pending_audit = int(row[5])
            cur_undef = int(row[6])
            last_audit_ok: int | None = int(row[7]) if row[7] is not None else None
            last_action = str(row[8] or "")
            try:
                parsed_dirty = json.loads(str(row[9] or "[]"))
                stored_dirty = [str(x) for x in parsed_dirty] if isinstance(parsed_dirty, list) else []
            except (json.JSONDecodeError, TypeError, ValueError):
                stored_dirty = []
        else:
            sw_turn_seq = 1
            started_at = now
            saved_goal = ""
            exp_n = 0
            staged_n = 0
            pending_audit = 0
            cur_undef = 0
            last_audit_ok = None
            last_action = ""
            stored_dirty = []

        if goal and goal.strip() and not saved_goal:
            saved_goal = goal.strip()[:160]

        act_norm = (post_action or "").strip().lower()
        if act_norm in ("peek", "grep", "search", "read_file"):
            exp_n += 1
        elif act_norm in ("replace_span", "write_file", "edit_file", "stage_diff"):
            staged_n += 1
            pending_audit = 1
            cur_undef = 1 if has_undef else 0
            last_audit_ok = None
        elif act_norm in ("audit", "verify"):
            if audit_ok is True:
                pending_audit = 0
                cur_undef = 0
                last_audit_ok = 1
            elif audit_ok is False:
                pending_audit = 1
                cur_undef = 1 if has_undef else 0
                last_audit_ok = 0

        if dirty_files_override is not None:
            dirty_files = [str(f).strip() for f in dirty_files_override if str(f).strip()]
        else:
            ok_git, dirty_raw = _run_git(["status", "--porcelain", "-uno"], repo_root)
            if ok_git:
                disk_dirty = [ln[3:].strip() for ln in dirty_raw.splitlines() if len(ln) > 3]
                dirty_files = disk_dirty if (disk_dirty or act_norm != "stage_diff") else stored_dirty
            else:
                dirty_files = stored_dirty

        eff_action = act_norm or last_action
        model_conn.execute(
            """
            INSERT OR REPLACE INTO ws_session_hud(
                ws_hash, session_id, sw_turn_seq, started_at, saved_goal,
                explore_calls, staged_edits, pending_audit, has_undef,
                last_audit_ok, last_action, dirty_files_json, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ws_hash,
                session_id,
                sw_turn_seq,
                started_at,
                saved_goal,
                exp_n,
                staged_n,
                pending_audit,
                cur_undef,
                last_audit_ok,
                eff_action,
                json.dumps(dirty_files[:12]),
                now,
            ),
        )
        model_conn.commit()

        el_s = round(max(0.0, now - started_at), 1)
        not_this_rows = [
            f"{r[0]}({r[2][:80]})"
            for r in model_conn.execute(
                "SELECT target, outcome, note FROM ws_attempts WHERE ws_hash = ? AND outcome != 'PASS' ORDER BY id DESC LIMIT 3",
                (ws_hash,),
            ).fetchall()
        ]
        for (sup_r,) in model_conn.execute(
            "SELECT superseded_reason FROM ws_tickets WHERE ws_hash = ? AND status = 'SUPERSEDED' ORDER BY id DESC LIMIT 2",
            (ws_hash,),
        ).fetchall():
            if sup_r:
                entry = f"ticket_tombstone({str(sup_r)[:80]})"
                if entry not in not_this_rows:
                    not_this_rows.append(entry)
        not_this_rows = not_this_rows[:4]

        candidates: list[tuple[int, str, str]] = []
        if el_s >= 170.0 and (dirty_files or pending_audit):
            candidates.append(
                (
                    100,
                    "EMERGENCY_VERIFY_AND_SUBMIT",
                    f"Time {el_s:.0f}s with edits in {(dirty_files or ['staged_diff'])[:3]}: run verification/audit ONCE if unverified, then finish immediately!",
                )
            )
        elif el_s >= 145.0 and not dirty_files and not pending_audit:
            candidates.append(
                (
                    98,
                    "EMERGENCY_EDIT_NOW",
                    f"Time {el_s:.0f}s with 0 edits staged: apply minimal surgical fix via edit_file or replace_span NOW!",
                )
            )
        if last_audit_ok == 1 and not pending_audit:
            candidates.append(
                (
                    95,
                    "PHASE_4_SUBMIT_NOW",
                    "Patch verified READY_TO_SUBMIT: finish immediately and output a concise summary.",
                )
            )
        elif act_norm in ("replace_span", "write_file", "edit_file", "stage_diff") or (pending_audit and cur_undef):
            if cur_undef:
                candidates.append(
                    (
                        92,
                        "PHASE_3_FIX_MISSING_IMPORT",
                        "Edit wrote an undefined symbol or static AST defect! Fix the missing import/attribute first, then run audit/verification (NEVER finish unverified!).",
                    )
                )
            else:
                candidates.append(
                    (
                        90,
                        "PHASE_3_MANDATORY_AUDIT",
                        "EDIT_APPLIED_MUST_RUN_AUDIT_NEXT: Edit applied (UNVERIFIED) — run verification/audit next BEFORE finishing or submitting!",
                    )
                )
        elif last_audit_ok == 0:
            nt_sfx = f" Ruled-out prior attempts (do not repeat): {not_this_rows}." if not_this_rows else ""
            candidates.append(
                (
                    85,
                    "PHASE_3_REPAIR_DEFECT",
                    f"Verification/audit found a defect: fix the reported AST/test failure via surgical edit_file or replace_span, then re-run verification.{nt_sfx}",
                )
            )
        elif not dirty_files and not pending_audit and (exp_n >= 4 or el_s >= 85.0):
            candidates.append(
                (
                    75,
                    "PHASE_2_EDIT_NOW",
                    f"Turn {sw_turn_seq} ({exp_n} explore calls, 0 edits): STOP reading/grepping and apply your minimal surgical source edit NOW via edit_file or replace_span!",
                )
            )
        elif (dirty_files or pending_audit) and act_norm in ("peek", "grep", "init", "search"):
            candidates.append(
                (
                    72,
                    "PHASE_2_APPLY_REMAINING_EDIT",
                    f"Target spans inspected (prior hunk already in {(dirty_files or ['staged_diff'])[:3]}): apply your remaining surgical edit via edit_file or replace_span, then run verification/audit!",
                )
            )
        elif dirty_files or pending_audit:
            candidates.append(
                (
                    70,
                    "PHASE_3_AUDIT_PENDING",
                    f"Modified {(dirty_files or ['staged_diff'])[:3]}: run verification/audit to confirm AST & unit tests pass before finishing.",
                )
            )
        else:
            candidates.append(
                (
                    50,
                    "PHASE_1_LOCATE_AND_EDIT",
                    "PHASE 1 (LOCATE COMPLETE): Batch any missing code reads via peek_spans (up to 4 file:start-end spans in 1 call), apply your surgical fix via edit_file or replace_span, then run verification/audit!",
                )
            )

        candidates.sort(key=lambda item: -item[0])
        _, chosen_phase, chosen_instr = candidates[0]
        verdict_gate: str | None = None
        if act_norm in ("replace_span", "write_file", "edit_file", "stage_diff"):
            verdict_gate = "ACTION_REQUIRED_FIX_UNDEFINED_SYMBOL" if cur_undef else "EDIT_APPLIED_MUST_RUN_AUDIT_NEXT"

        return {
            "turn_hud": f"sw_call={sw_turn_seq} | elapsed={el_s:.0f}s | phase={chosen_phase}"
            + (f" | goal={saved_goal[:70]}" if saved_goal else ""),
            "arbitrated_phase": chosen_phase,
            "turn_scope": chosen_instr,
            "not_this": not_this_rows,
            "pending_audit": bool(pending_audit),
            **({"verdict_gate": verdict_gate} if verdict_gate else {}),
        }

    def arbitrate_turn_scope(
        self,
        *,
        repo_path: str | Path | None,
        model_id: str | None = None,
        session_id: str = "default",
        post_action: str = "",
        goal: str = "",
        dirty_files: list[str] | None = None,
        audit_ok: bool | None = None,
        has_undef: bool = False,
    ) -> dict[str, Any]:
        repo_root = self.resolve_repo_root(repo_path)
        ws_hash = sw_core.workspace_hash(repo_root)
        model_conn, canonical_model, _ = self._open_model_db(model_id)
        with contextlib.closing(model_conn):
            hud = self._arbitrate_session_hud(
                model_conn,
                repo_root,
                ws_hash,
                session_id,
                post_action=post_action,
                goal=goal,
                dirty_files_override=dirty_files,
                audit_ok=audit_ok,
                has_undef=has_undef,
            )
            return {"model_id": canonical_model, "session_id": session_id, **hud}

    def retrieve_playbooks(
        self,
        *,
        repo_path: str | Path | None,
        query: str,
        context_paths: list[str] | None = None,
        limit: int = 3,
    ) -> dict[str, Any]:
        repo_root = self.resolve_repo_root(repo_path)
        repo_conn, ws_hash, _ = self._open_repo_db(repo_root)
        with contextlib.closing(repo_conn):
            cards = sw_core.retrieve_skill_playbooks(
                repo_conn,
                repo_root,
                query,
                context_paths=context_paths,
                limit=max(1, min(int(limit or 3), 6)),
            )
            return {
                "repo_root": str(repo_root),
                "workspace_hash": ws_hash,
                "query": query,
                "matched_skill_playbooks": cards,
            }

    def query_bundle(
        self,
        *,
        repo_path: str | Path | None,
        query: str,
        model_id: str | None = None,
        session_id: str = "default",
        max_peek_chars: int = 3800,
    ) -> dict[str, Any]:
        repo_root = self.resolve_repo_root(repo_path)
        repo_conn, ws_hash, repo_db = self._open_repo_db(repo_root)
        model_conn, canonical_model, model_db = self._open_model_db(model_id)

        with contextlib.closing(repo_conn), contextlib.closing(model_conn):
            n_syms, n_calls, reindexed_files = self.ensure_repo_indexed(repo_conn, repo_root, force=False)

            is_shared_sweep = session_id.startswith("sweep:")
            seen_peeks = [
                r[0]
                for r in model_conn.execute(
                    "SELECT span_key FROM ws_seen_peeks WHERE ws_hash = ? AND session_id = ?",
                    (ws_hash, session_id),
                ).fetchall()
            ]
            model_seen_set = set(seen_peeks)
            repo_seen_set: set[str] = set()
            if is_shared_sweep:
                seen_set = set(model_seen_set)
                for (rk,) in repo_conn.execute(
                    "SELECT span_key FROM repo_seen_peeks WHERE session_id = ?",
                    (session_id,),
                ).fetchall():
                    repo_seen_set.add(rk)
                    if rk not in seen_set:
                        seen_set.add(rk)
                        seen_peeks.append(rk)
            _shadow_repo_meta_temp(repo_conn, extra_meta={"seen_auto_peeks": json.dumps(seen_peeks)})

            raw_items = [tok for tok in query.split() if tok.strip()]
            sweep_tok = _SWEEP_NORMALIZE_JIT_PATHS.set(is_shared_sweep)
            repo_tok = _ACTIVE_REPO_CONN.set(repo_conn)
            try:
                bundle = sw_core.query_compound_bundle(
                    repo_conn,
                    repo_root,
                    query,
                    raw_items=raw_items,
                    max_peek_chars=max_peek_chars,
                )
                if repo_conn.in_transaction:
                    repo_conn.commit()
            except BaseException:
                if repo_conn.in_transaction:
                    repo_conn.rollback()
                raise
            finally:
                _ACTIVE_REPO_CONN.reset(repo_tok)
                _SWEEP_NORMALIZE_JIT_PATHS.reset(sweep_tok)
            if is_shared_sweep:
                _prioritize_sweep_production_bundle(repo_conn, bundle, raw_items)
            if not bundle.get("literal_grep_matches") and raw_items:
                clean_grep_items = [tok.strip("`'\"(),.:;") for tok in raw_items[:3]]
                clean_grep_items = [tok for tok in clean_grep_items if len(tok) >= 3]
                if clean_grep_items:
                    bundle["literal_grep_matches"] = _polyglot_literal_grep(
                        repo_root,
                        clean_grep_items,
                        limit=8,
                        max_files=200 if is_shared_sweep else 600,
                        deadline_s=0.15 if is_shared_sweep else 0.5,
                    )

            updated_seen_row = repo_conn.execute("SELECT value FROM temp.meta WHERE key='seen_auto_peeks'").fetchone()
            updated_seen: list[str] = json.loads(updated_seen_row[0]) if updated_seen_row else []
            if is_shared_sweep and (max_peek_chars is None or max_peek_chars > 0) and not bundle.get("auto_peek"):
                seen_all = set(seen_peeks) | set(updated_seen)
                seen_ranges: dict[str, list[tuple[int, int]]] = {}
                for sp in seen_all:
                    s_rel, s_sep, s_span = sp.partition(":")
                    if not s_sep:
                        continue
                    s_sl_s, _, s_el_s = s_span.partition("-")
                    if s_sl_s.isdigit():
                        s_sl = int(s_sl_s)
                        s_el = max(s_sl, int(s_el_s)) if s_el_s.isdigit() else s_sl
                        seen_ranges.setdefault(s_rel, []).append((s_sl, s_el))
                backfill_candidates = [
                    *(bundle.get("source_matches") or []),
                    *(bundle.get("ppr_bridge_symbols") or []),
                ]
                backfill_repo_tok = _ACTIVE_REPO_CONN.set(repo_conn)
                try:
                    for entry in backfill_candidates:
                        if _is_secondary_sweep_entry(entry):
                            continue
                        span_key = _strip_span_key(entry)
                        rel, sep, span_part = span_key.partition(":")
                        if not sep or not rel or _is_test_filepath(rel):
                            continue
                        sl_str, _, el_str = span_part.partition("-")
                        if not sl_str.isdigit():
                            continue
                        sl = max(1, int(sl_str))
                        el = max(sl, int(el_str)) if el_str.isdigit() else sl + 80
                        el_capped = min(el, sl + 119)
                        norm_key = f"{rel}:{sl}-{el_capped}"
                        if (
                            norm_key in seen_all
                            or span_key in seen_all
                            or any(
                                s_sl == sl
                                or (el_str.isdigit() and s_sl <= sl and el_capped <= s_el)
                                or (not el_str.isdigit() and s_sl <= sl <= s_el)
                                for s_sl, s_el in seen_ranges.get(rel, ())
                            )
                        ):
                            continue
                        snip = sw_core.read_span(
                            repo_root,
                            rel,
                            sl,
                            el_capped,
                            max_lines=120,
                            max_line_chars=190,
                            fold_docstrings=True,
                        )
                        if snip:
                            auto_peek_map = bundle.get("auto_peek")
                            if not isinstance(auto_peek_map, dict):
                                auto_peek_map = {}
                                bundle["auto_peek"] = auto_peek_map
                            auto_peek_map[norm_key] = snip[:max_peek_chars]
                            updated_seen.append(norm_key)
                            break
                    if repo_conn.in_transaction:
                        repo_conn.commit()
                except BaseException:
                    if repo_conn.in_transaction:
                        repo_conn.rollback()
                    raise
                finally:
                    _ACTIVE_REPO_CONN.reset(backfill_repo_tok)
            new_for_model = [sp for sp in updated_seen if sp not in model_seen_set]
            new_for_repo = [sp for sp in updated_seen if sp not in repo_seen_set] if is_shared_sweep else []
            if new_for_model or new_for_repo:
                now = time.time()
                if new_for_model:
                    model_conn.executemany(
                        "INSERT OR IGNORE INTO ws_seen_peeks(ws_hash, session_id, span_key, created_at) VALUES (?, ?, ?, ?)",
                        [(ws_hash, session_id, sp, now) for sp in new_for_model],
                    )
                    model_conn.commit()
                if new_for_repo:
                    repo_conn.executemany(
                        "INSERT OR IGNORE INTO repo_seen_peeks(session_id, span_key, created_at) VALUES (?, ?, ?)",
                        [(session_id, sp, now) for sp in new_for_repo],
                    )
                    repo_conn.commit()

            lineage = (
                self.get_shared_sweep_lineage(repo_conn, model_conn, ws_hash)
                if is_shared_sweep
                else self.get_workspace_lineage(model_conn, ws_hash)
            )
            guardrails = self.get_model_guardrails(model_conn, ws_hash, limit=6)
            hud = self._arbitrate_session_hud(
                model_conn,
                repo_root,
                ws_hash,
                session_id,
                post_action="init",
                goal=query,
            )

            return {
                "model_id": canonical_model,
                "model_db": str(model_db),
                "repo_root": str(repo_root),
                "repo_db": str(repo_db),
                "workspace_hash": ws_hash,
                "session_id": session_id,
                "indexed_symbols": n_syms,
                "indexed_call_edges": n_calls,
                "incrementally_reindexed_files": reindexed_files,
                "persistent_model_guardrails": guardrails,
                "active_ticket": lineage["active_ticket"],
                "superseded_tombstones": lineage["superseded_tombstones"],
                "certified_spans": lineage["certified_spans"],
                **hud,
                **bundle,
            }

    def peek_spans(
        self,
        *,
        repo_path: str | Path | None,
        targets: list[str],
        model_id: str | None = None,
        session_id: str = "default",
    ) -> dict[str, Any]:
        repo_root = self.resolve_repo_root(repo_path)
        repo_conn, ws_hash, _ = self._open_repo_db(repo_root)
        model_conn, canonical_model, _ = self._open_model_db(model_id)

        peeks: dict[str, str] = {}
        used = 0
        now = time.time()
        with contextlib.closing(repo_conn), contextlib.closing(model_conn):
            repo_tok = _ACTIVE_REPO_CONN.set(repo_conn)
            try:
                for pk in targets[:4]:
                    rel, _, span = pk.strip().partition(":")
                    parts = span.split("-", 1) if span else ["1", "120"]
                    sl = int(parts[0]) if parts[0].isdigit() else 1
                    el = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else sl + 119
                    snip = sw_core.read_span(
                        repo_root, rel, sl, el, max_lines=120, max_line_chars=190, fold_docstrings=True
                    )
                    if snip and (used + len(snip) <= 6000 or not peeks):
                        key = f"{rel.strip()}:{sl}-{el}"
                        peeks[key] = snip[:6000]
                        used += len(snip)
                        model_conn.execute(
                            "INSERT OR IGNORE INTO ws_seen_peeks(ws_hash, session_id, span_key, created_at) VALUES (?, ?, ?, ?)",
                            (ws_hash, session_id, key, now),
                        )
                model_conn.commit()
                if peeks and session_id.startswith("sweep:"):
                    for key in peeks:
                        repo_conn.execute(
                            "INSERT OR IGNORE INTO repo_seen_peeks(session_id, span_key, created_at) VALUES (?, ?, ?)",
                            (session_id, key, now),
                        )
                    repo_conn.commit()
                sweep_tok = _SWEEP_NORMALIZE_JIT_PATHS.set(session_id.startswith("sweep:"))
                try:
                    jit_pb = sw_core.extract_jit_ast_playbook(repo_root, list(peeks.keys()))
                finally:
                    _SWEEP_NORMALIZE_JIT_PATHS.reset(sweep_tok)
            finally:
                _ACTIVE_REPO_CONN.reset(repo_tok)
                if repo_conn.in_transaction:
                    repo_conn.commit()
            matched_playbooks = sw_core.retrieve_skill_playbooks(
                repo_conn,
                repo_root,
                " ".join(targets[:4]),
                context_paths=list(peeks.keys()),
                limit=2,
            )
            guardrails = self.get_model_guardrails(model_conn, ws_hash, limit=4)
            hud = self._arbitrate_session_hud(
                model_conn,
                repo_root,
                ws_hash,
                session_id,
                post_action="peek",
            )

        return {
            "model_id": canonical_model,
            "repo_root": str(repo_root),
            **hud,
            "peeks": peeks,
            "persistent_model_guardrails": guardrails,
            **({"matched_skill_playbooks": matched_playbooks} if matched_playbooks else {}),
            **jit_pb,
        }

    def replace_span(
        self,
        *,
        repo_path: str | Path | None,
        target_span: str,
        new_code: str,
        model_id: str | None = None,
        session_id: str = "default",
    ) -> dict[str, Any]:
        """Syntax-checked, gutter-stripped line-span replacement with `EDIT_APPLIED_MUST_RUN_AUDIT_NEXT` gate (`p62/p63`)."""
        import ast as _ast

        repo_root = self.resolve_repo_root(repo_path)
        root_resolved = repo_root.resolve()
        rel_p, _, rng = target_span.strip().partition(":")
        rel_p = rel_p.strip().lstrip("/")
        if rel_p.startswith("workspace/") and not (root_resolved / rel_p).exists():
            rel_p = rel_p.removeprefix("workspace/")
        if not rel_p or not rng:
            raise ValueError(f"Forbidden or malformed target_span: {target_span}")

        raw_abs = root_resolved / rel_p
        cur = raw_abs
        while cur != root_resolved and cur != cur.parent:
            if cur.is_symlink():
                raise ValueError(f"Forbidden symlink target_span: {target_span}")
            cur = cur.parent
        f_abs = raw_abs.resolve()
        if not f_abs.is_relative_to(root_resolved) or not f_abs.is_file():
            raise ValueError(f"File not found inside workspace: {rel_p}")
        rel_p = f_abs.relative_to(root_resolved).as_posix()
        fname_low = f_abs.name.lower()
        protected_files = {
            "conftest.py",
            "license",
            "license.md",
            "license.txt",
            "pyproject.toml",
            "pytest.ini",
            "setup.cfg",
            "tox.ini",
        }
        if _is_test_filepath(rel_p) or fname_low in protected_files:
            raise ValueError(f"Forbidden or malformed target_span: {target_span}")

        orig_text = f_abs.read_text(encoding="utf-8", errors="replace")
        orig_lines = orig_text.splitlines()
        parts_r = [p.strip() for p in rng.split("-", 1)]
        if not parts_r[0].isascii() or not parts_r[0].isdigit():
            raise ValueError(f"Malformed line range in target_span: {target_span}")
        s_ln = int(parts_r[0])
        if len(parts_r) > 1:
            if not parts_r[1].isascii() or not parts_r[1].isdigit():
                raise ValueError(f"Malformed line range in target_span: {target_span}")
            e_ln = int(parts_r[1])
        else:
            e_ln = s_ln
        if s_ln < 1 or e_ln < s_ln or s_ln > len(orig_lines):
            raise ValueError(f"Invalid line range {s_ln}-{e_ln} (file has {len(orig_lines)} lines)")
        e_ln = min(e_ln, len(orig_lines))

        cleaned_code = sw_core._strip_gutter_line_numbers(new_code, target_start_line=s_ln)
        cands = sw_core._unescape_llm_code_candidates(cleaned_code)
        best_candidate: str | None = None
        best_block = ""
        last_syn = ""
        for cand_blk in cands:
            merged_lines = orig_lines[: s_ln - 1] + (cand_blk.splitlines() if cand_blk else []) + orig_lines[e_ln:]
            candidate_txt = "\n".join(merged_lines) + ("\n" if orig_text.endswith("\n") or merged_lines else "")
            if not rel_p.endswith(".py"):
                best_candidate = candidate_txt
                best_block = cand_blk
                break
            try:
                compile(candidate_txt, rel_p, "exec")
                best_candidate = candidate_txt
                best_block = cand_blk
                break
            except SyntaxError as exc:
                if not last_syn:
                    last_syn = f"Line {exc.lineno}: {exc.msg}"

        if best_candidate is None:
            raise ValueError(f"SyntaxError prevented disk write: {last_syn}")

        if len(orig_lines) >= 100 and len(best_candidate.splitlines()) < len(orig_lines) * 0.5:
            raise ValueError(
                f"WipedModuleError: Replacement would truncate {len(orig_lines)}-line {rel_p} below 50%; target only the surgical hunk!"
            )

        repo_conn, ws_hash, _ = self._open_repo_db(repo_root)
        model_conn, canonical_model, _ = self._open_model_db(model_id)
        with contextlib.closing(repo_conn), contextlib.closing(model_conn):
            if rel_p.endswith(".py") and len(orig_text) <= 300_000:
                repo_conn.execute(
                    "INSERT OR IGNORE INTO meta(key, value) VALUES (?, ?)",
                    (f"last_good_py:{rel_p}", orig_text),
                )
                repo_conn.commit()
            f_abs.write_text(best_candidate, encoding="utf-8")
            undef_warns = (
                sw_core.check_newly_introduced_undefined_names(repo_root, rel_p) if rel_p.endswith(".py") else []
            )
            if rel_p.endswith(".py") and not undef_warns and len(best_candidate) <= 300_000:
                repo_conn.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                    (f"last_good_py:{rel_p}", best_candidate),
                )
                repo_conn.commit()

            hud = self._arbitrate_session_hud(
                model_conn,
                repo_root,
                ws_hash,
                session_id,
                post_action="replace_span",
                has_undef=bool(undef_warns),
            )
            _, diff_raw = _run_git(["diff", "--", rel_p], repo_root)
            diff_out = diff_raw[:3000]
            resp: dict[str, Any] = {
                "model_id": canonical_model,
                "verdict": "ACTION_REQUIRED_FIX_UNDEFINED_SYMBOL"
                if undef_warns
                else "EDIT_APPLIED_MUST_RUN_AUDIT_NEXT",
                **hud,
                "filepath": rel_p,
                "replaced_lines": f"{s_ln}-{e_ln}",
                **({"URGENT_UNDEFINED_SYMBOL_WARNING": undef_warns[:4]} if undef_warns else {}),
            }
            if rel_p.endswith(".py"):
                line_delta = len(best_candidate.splitlines()) - len(orig_lines)
                if line_delta != 0:
                    resp["line_shift_delta"] = line_delta
                    with contextlib.suppress(SyntaxError):
                        new_tree = _ast.parse(best_candidate, filename=rel_p)
                        downstream_spans: dict[str, str] = {}
                        new_end_ln = s_ln + len(best_block.splitlines()) - 1
                        for top_n in new_tree.body:
                            if isinstance(top_n, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
                                if int(top_n.lineno) > new_end_ln and len(downstream_spans) < 12:
                                    downstream_spans[top_n.name] = f"{top_n.lineno}-{getattr(top_n, 'end_lineno', top_n.lineno)}"
                            elif isinstance(top_n, _ast.ClassDef):
                                if int(top_n.lineno) > new_end_ln and len(downstream_spans) < 12:
                                    downstream_spans[top_n.name] = f"{top_n.lineno}-{getattr(top_n, 'end_lineno', top_n.lineno)}"
                                for sub_n in top_n.body:
                                    if (
                                        isinstance(sub_n, (_ast.FunctionDef, _ast.AsyncFunctionDef))
                                        and int(sub_n.lineno) > new_end_ln
                                        and len(downstream_spans) < 12
                                    ):
                                        downstream_spans[f"{top_n.name}.{sub_n.name}"] = (
                                            f"{sub_n.lineno}-{getattr(sub_n, 'end_lineno', sub_n.lineno)}"
                                        )
                        if downstream_spans:
                            resp["updated_downstream_symbol_spans"] = downstream_spans
            resp["git_diff"] = diff_out
            resp["next_step"] = hud["turn_scope"]
            return resp

    def manage_ticket(
        self,
        *,
        repo_path: str | Path | None,
        action: str = "read",
        model_id: str | None = None,
        session_id: str = "default",
        root_cause: str = "",
        work_items: str = "",
        invariants: str = "",
        repro_cmd: str = "",
        reason: str = "",
        target_span: str = "",
        note: str = "",
    ) -> dict[str, Any]:
        action = str(action or "read").strip()
        if action not in {"read", "write", "resolve", "certify"}:
            raise ValueError(f"Unsupported manage_ticket action: {action!r}")
        repo_root = self.resolve_repo_root(repo_path)
        ws_hash = sw_core.workspace_hash(repo_root)
        model_conn, canonical_model, model_db = self._open_model_db(model_id)
        is_shared_sweep = session_id.startswith("sweep:")

        with contextlib.closing(model_conn):
            now = time.time()
            if action == "certify":
                root_resolved = repo_root.resolve()
                rel, _, span = target_span.strip().partition(":")
                rel = rel.strip().lstrip("/")
                if rel.startswith("workspace/") and not (root_resolved / rel).exists():
                    rel = rel.removeprefix("workspace/")
                if not rel:
                    raise ValueError(f"Malformed target_span: {target_span}")
                raw_p = root_resolved / rel
                cur = raw_p
                while cur != root_resolved and cur != cur.parent:
                    if cur.is_symlink():
                        raise ValueError(f"Refusing symlink target_span: {target_span}")
                    cur = cur.parent
                p = raw_p.resolve()
                try:
                    rel = p.relative_to(root_resolved).as_posix()
                except ValueError as exc:
                    raise ValueError(f"Path outside workspace: {rel}") from exc
                if not p.is_file():
                    raise ValueError(f"File not found: {rel}")
                total_lines = max(1, len(p.read_text(encoding="utf-8", errors="replace").splitlines()))
                if span:
                    parts = [part.strip() for part in span.split("-", 1)]
                    if not parts[0].isascii() or not parts[0].isdigit():
                        raise ValueError(f"Malformed line range in target_span: {target_span}")
                    s_ln = int(parts[0])
                    if len(parts) > 1:
                        if not parts[1].isascii() or not parts[1].isdigit():
                            raise ValueError(f"Malformed line range in target_span: {target_span}")
                        e_ln = int(parts[1])
                    else:
                        e_ln = s_ln
                    if s_ln < 1 or e_ln < s_ln or s_ln > total_lines:
                        raise ValueError(
                            f"Invalid line range {s_ln}-{e_ln} for {rel} (file has {total_lines} lines)"
                        )
                    e_ln = min(e_ln, total_lines)
                else:
                    s_ln, e_ln = 1, total_lines
                h = sw_core._hash_file_span(repo_root, rel, s_ln, e_ln)
                model_conn.execute(
                    """
                    INSERT OR REPLACE INTO ws_certified_spans(ws_hash, filepath, start_line, end_line, span_hash, note, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (ws_hash, rel, s_ln, e_ln, h, note[:160], now),
                )
                model_conn.commit()
                if is_shared_sweep:
                    repo_conn, _, _ = self._open_repo_db(repo_root)
                    with contextlib.closing(repo_conn):
                        repo_conn.execute(
                            """
                            INSERT OR REPLACE INTO repo_sweep_certified_spans(filepath, start_line, end_line, span_hash, note, owner_model, created_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            (rel, s_ln, e_ln, h, note[:160], canonical_model, now),
                        )
                        repo_conn.commit()
                        lineage = self.get_shared_sweep_lineage(repo_conn, model_conn, ws_hash)
                    return {
                        "model_id": canonical_model,
                        "certified": f"{rel}:{s_ln}-{e_ln}",
                        "span_hash": h,
                        **lineage,
                    }
                return {
                    "model_id": canonical_model,
                    "certified": f"{rel}:{s_ln}-{e_ln}",
                    "span_hash": h,
                    **self.get_workspace_lineage(model_conn, ws_hash),
                }

            if action == "resolve":
                cur_act = model_conn.execute(
                    "SELECT id FROM ws_tickets WHERE ws_hash = ? AND status = 'ACTIVE' ORDER BY id DESC LIMIT 1",
                    (ws_hash,),
                ).fetchone()
                resolved_id: int | None = int(cur_act[0]) if cur_act is not None else None
                base_ref = sw_core._baseline_ref(repo_root)
                safe_base_ref = base_ref if base_ref and not base_ref.startswith("-") else "HEAD"
                _, diff_raw = _run_git(["diff", "--stat", safe_base_ref, "--"], repo_root)
                diff_stat = diff_raw.strip()[:160]
                res_reason = (reason.strip() or note.strip() or "Resolved on CLEAN_PASS")[:200]
                if resolved_id is not None:
                    model_conn.execute(
                        "UPDATE ws_tickets SET status = 'RESOLVED', superseded_reason = ?, git_diff_stat = ? WHERE ws_hash = ? AND status = 'ACTIVE'",
                        (res_reason, diff_stat, ws_hash),
                    )
                model_conn.execute("DELETE FROM ws_spec_state WHERE ws_hash = ?", (ws_hash,))
                model_conn.commit()
                if is_shared_sweep:
                    repo_conn, _, _ = self._open_repo_db(repo_root)
                    with contextlib.closing(repo_conn):
                        shared_act = repo_conn.execute(
                            "SELECT id FROM repo_sweep_tickets WHERE status = 'ACTIVE' ORDER BY id DESC LIMIT 1"
                        ).fetchone()
                        if shared_act is not None:
                            if resolved_id is None:
                                resolved_id = int(shared_act[0])
                            repo_conn.execute(
                                "UPDATE repo_sweep_tickets SET status = 'RESOLVED', superseded_reason = ?, git_diff_stat = ? WHERE status = 'ACTIVE'",
                                (res_reason, diff_stat),
                            )
                        repo_conn.execute("DELETE FROM repo_sweep_spec")
                        repo_conn.commit()
                        for peer_db in sorted(self.models_dir.glob("*.sqlite")):
                            if peer_db == model_db:
                                continue
                            try:
                                p_conn = sqlite3.connect(str(peer_db), timeout=5.0)
                                with contextlib.closing(p_conn):
                                    p_act = p_conn.execute(
                                        "SELECT id FROM ws_tickets WHERE ws_hash = ? AND status = 'ACTIVE' ORDER BY id DESC LIMIT 1",
                                        (ws_hash,),
                                    ).fetchone()
                                    if p_act is not None:
                                        if resolved_id is None:
                                            resolved_id = int(p_act[0])
                                        p_conn.execute(
                                            "UPDATE ws_tickets SET status = 'RESOLVED', superseded_reason = ?, git_diff_stat = ? WHERE ws_hash = ? AND status = 'ACTIVE'",
                                            (res_reason, diff_stat, ws_hash),
                                        )
                                        p_conn.execute("DELETE FROM ws_spec_state WHERE ws_hash = ?", (ws_hash,))
                                        p_conn.commit()
                            except sqlite3.Error:
                                continue
                        lineage = self.get_shared_sweep_lineage(repo_conn, model_conn, ws_hash)
                    return {
                        "model_id": canonical_model,
                        "model_db": str(model_db),
                        "workspace_hash": ws_hash,
                        "resolved_ticket_id": resolved_id,
                        **lineage,
                    }
                return {
                    "model_id": canonical_model,
                    "model_db": str(model_db),
                    "workspace_hash": ws_hash,
                    "resolved_ticket_id": resolved_id,
                    **self.get_workspace_lineage(model_conn, ws_hash),
                }

            if action == "write":
                fields = {
                    k: v.strip()
                    for k, v in {
                        "root_cause": root_cause,
                        "work_items": work_items,
                        "invariants": invariants,
                        "repro_cmd": repro_cmd,
                    }.items()
                    if v and v.strip()
                }
                for k, val in fields.items():
                    model_conn.execute(
                        "INSERT OR REPLACE INTO ws_spec_state(ws_hash, key, value, updated_at) VALUES (?, ?, ?, ?)",
                        (ws_hash, k, val[:1200], now),
                    )
                merged = dict(
                    model_conn.execute(
                        "SELECT key, value FROM ws_spec_state WHERE ws_hash = ? ORDER BY key", (ws_hash,)
                    ).fetchall()
                )
                canonical_spec = (" | ".join(f"{k}: {v}" for k, v in merged.items() if v))[:1600]
                if canonical_spec:
                    cur_act = model_conn.execute(
                        "SELECT id, spec_text FROM ws_tickets WHERE ws_hash = ? AND status = 'ACTIVE' ORDER BY id DESC LIMIT 1",
                        (ws_hash,),
                    ).fetchone()
                    base_ref = sw_core._baseline_ref(repo_root)
                    safe_base_ref = base_ref if base_ref and not base_ref.startswith("-") else "HEAD"
                    _, diff_raw = _run_git(["diff", "--stat", safe_base_ref, "--"], repo_root)
                    diff_stat = diff_raw.strip()[:160]
                    prev_id: int | None = None
                    if cur_act is not None:
                        prev_id = int(cur_act[0])
                        if cur_act[1] != canonical_spec:
                            auto_reason = reason.strip() or note.strip() or "Superseded by updated hypothesis"
                            model_conn.execute(
                                "UPDATE ws_tickets SET status = 'SUPERSEDED', superseded_reason = ?, git_diff_stat = ? WHERE ws_hash = ? AND status = 'ACTIVE'",
                                (auto_reason[:200], diff_stat, ws_hash),
                            )
                            model_conn.execute(
                                "INSERT INTO ws_tickets(ws_hash, repo_root, status, supersedes_id, spec_text, superseded_reason, git_diff_stat, created_at) VALUES (?, ?, 'ACTIVE', ?, ?, '', ?, ?)",
                                (ws_hash, str(repo_root), prev_id, canonical_spec, diff_stat, now),
                            )
                    else:
                        model_conn.execute(
                            "INSERT INTO ws_tickets(ws_hash, repo_root, status, supersedes_id, spec_text, superseded_reason, git_diff_stat, created_at) VALUES (?, ?, 'ACTIVE', NULL, ?, '', ?, ?)",
                            (ws_hash, str(repo_root), canonical_spec, diff_stat, now),
                        )
                    model_conn.commit()
                    if is_shared_sweep:
                        repo_conn, _, _ = self._open_repo_db(repo_root)
                        with contextlib.closing(repo_conn):
                            for k, val in fields.items():
                                repo_conn.execute(
                                    "INSERT OR REPLACE INTO repo_sweep_spec(key, value, updated_at) VALUES (?, ?, ?)",
                                    (k, val[:1200], now),
                                )
                            shared_merged = dict(
                                repo_conn.execute("SELECT key, value FROM repo_sweep_spec ORDER BY key").fetchall()
                            )
                            shared_spec = (" | ".join(f"{k}: {v}" for k, v in shared_merged.items() if v))[:1600]
                            s_act = repo_conn.execute(
                                "SELECT id, spec_text FROM repo_sweep_tickets WHERE status = 'ACTIVE' ORDER BY id DESC LIMIT 1"
                            ).fetchone()
                            if s_act is not None:
                                if s_act[1] != shared_spec:
                                    auto_reason = reason.strip() or note.strip() or "Superseded by updated hypothesis"
                                    repo_conn.execute(
                                        "UPDATE repo_sweep_tickets SET status = 'SUPERSEDED', superseded_reason = ?, git_diff_stat = ? WHERE status = 'ACTIVE'",
                                        (auto_reason[:200], diff_stat),
                                    )
                                    repo_conn.execute(
                                        "INSERT INTO repo_sweep_tickets(repo_root, owner_model, status, supersedes_id, spec_text, superseded_reason, git_diff_stat, created_at) VALUES (?, ?, 'ACTIVE', ?, ?, '', ?, ?)",
                                        (str(repo_root), canonical_model, int(s_act[0]), shared_spec, diff_stat, now),
                                    )
                            else:
                                repo_conn.execute(
                                    "INSERT INTO repo_sweep_tickets(repo_root, owner_model, status, supersedes_id, spec_text, superseded_reason, git_diff_stat, created_at) VALUES (?, ?, 'ACTIVE', NULL, ?, '', ?, ?)",
                                    (str(repo_root), canonical_model, shared_spec, diff_stat, now),
                                )
                            repo_conn.commit()

            if is_shared_sweep:
                repo_conn, _, _ = self._open_repo_db(repo_root)
                with contextlib.closing(repo_conn):
                    lineage = self.get_shared_sweep_lineage(repo_conn, model_conn, ws_hash)
                return {
                    "model_id": canonical_model,
                    "model_db": str(model_db),
                    "workspace_hash": ws_hash,
                    **lineage,
                }
            return {
                "model_id": canonical_model,
                "model_db": str(model_db),
                "workspace_hash": ws_hash,
                **self.get_workspace_lineage(model_conn, ws_hash),
            }

    def _run_read_only_audit(
        self,
        repo_root: Path,
        model_conn: sqlite3.Connection,
        ws_hash: str,
        note: str = "",
        repo_conn: sqlite3.Connection | None = None,
        shared_sweep: bool = False,
        prune_stale_sweep_certs: bool = False,
        model_db: Path | None = None,
    ) -> dict[str, Any]:
        """Non-mutating syntax + certified-span drift check for read-only daemon sweeps."""
        syntax_errors: dict[str, str] = {}
        scanned_py = 0
        root_resolved = repo_root.resolve()
        for root_str, dirs, files in os.walk(root_resolved):
            root_path = Path(root_str)
            dirs[:] = sorted(d for d in dirs if not _is_excluded_subdir(root_path, d))
            for fn in sorted(files):
                if not fn.endswith(".py"):
                    continue
                fpath = Path(root_str) / fn
                try:
                    lst = fpath.lstat()
                    if not stat.S_ISREG(lst.st_mode) or lst.st_size > 1_200_000:
                        continue
                    rel = fpath.relative_to(root_resolved).as_posix()
                    src = fpath.read_text(encoding="utf-8", errors="replace")
                    compile(src, rel, "exec")
                    scanned_py += 1
                except (SyntaxError, ValueError, RecursionError) as exc:
                    rel = fpath.relative_to(root_resolved).as_posix()
                    lineno = getattr(exc, "lineno", "?")
                    msg = getattr(exc, "msg", None) or str(exc)
                    syntax_errors[rel] = f"line {lineno}: {msg}"
                except OSError:
                    continue

        drifted_spans: list[str] = []
        stale_spans: list[str] = []
        pruned_keys: list[tuple[str, int, int]] = []
        cert_map: dict[tuple[str, int, int], tuple[str, float]] = {}
        for rel_fp, s_ln, e_ln, expected_hash, created_at in model_conn.execute(
            "SELECT filepath, start_line, end_line, span_hash, created_at FROM ws_certified_spans WHERE ws_hash = ?",
            (ws_hash,),
        ).fetchall():
            cert_map[(str(rel_fp), int(s_ln), int(e_ln))] = (str(expected_hash), float(created_at or 0.0))
        if shared_sweep and repo_conn is not None:
            for rel_fp, s_ln, e_ln, expected_hash, created_at in repo_conn.execute(
                "SELECT filepath, start_line, end_line, span_hash, created_at FROM repo_sweep_certified_spans"
            ).fetchall():
                ck = (str(rel_fp), int(s_ln), int(e_ln))
                ts = float(created_at or 0.0)
                prev = cert_map.get(ck)
                if prev is None or ts >= prev[1]:
                    cert_map[ck] = (str(expected_hash), ts)
        for (rel_fp, s_ln, e_ln), (expected_hash, _ts) in cert_map.items():
            cur_hash = sw_core._hash_file_span(repo_root, rel_fp, int(s_ln), int(e_ln))
            if cur_hash != expected_hash:
                span_label = f"{rel_fp}:{s_ln}-{e_ln}"
                if prune_stale_sweep_certs:
                    stale_spans.append(span_label)
                    pruned_keys.append((rel_fp, int(s_ln), int(e_ln)))
                else:
                    drifted_spans.append(span_label)

        if prune_stale_sweep_certs and pruned_keys:
            for rel_fp, s_ln, e_ln in pruned_keys:
                model_conn.execute(
                    "DELETE FROM ws_certified_spans WHERE ws_hash = ? AND filepath = ? AND start_line = ? AND end_line = ?",
                    (ws_hash, rel_fp, s_ln, e_ln),
                )
                if shared_sweep and repo_conn is not None:
                    repo_conn.execute(
                        "DELETE FROM repo_sweep_certified_spans WHERE filepath = ? AND start_line = ? AND end_line = ?",
                        (rel_fp, s_ln, e_ln),
                    )
            model_conn.commit()
            if shared_sweep and repo_conn is not None:
                repo_conn.commit()
                for peer_db in sorted(self.models_dir.glob("*.sqlite")):
                    if model_db is not None and peer_db == model_db:
                        continue
                    try:
                        p_conn = sqlite3.connect(str(peer_db), timeout=5.0)
                        with contextlib.closing(p_conn):
                            p_changed = 0
                            for rel_fp, s_ln, e_ln in pruned_keys:
                                cur = p_conn.execute(
                                    "DELETE FROM ws_certified_spans WHERE ws_hash = ? AND filepath = ? AND start_line = ? AND end_line = ?",
                                    (ws_hash, rel_fp, s_ln, e_ln),
                                )
                                p_changed += cur.rowcount
                            if p_changed > 0:
                                p_conn.commit()
                    except sqlite3.Error:
                        continue

        ok = not syntax_errors and not drifted_spans
        lineage = (
            self.get_shared_sweep_lineage(repo_conn, model_conn, ws_hash)
            if (shared_sweep and repo_conn is not None)
            else self.get_workspace_lineage(model_conn, ws_hash)
        )
        return {
            "ok": ok,
            "read_only": True,
            "verdict": "CLEAN_READ_ONLY" if ok else "ACTION_REQUIRED",
            "scanned_python_files": scanned_py,
            "modified_source_files": [],
            "syntax_errors": syntax_errors,
            "missing_import_warnings": {},
            "auto_reverted_test_edits": [],
            "certified_span_warnings": drifted_spans,
            "drifted_certified_spans": drifted_spans,
            "stale_certified_spans": stale_spans,
            "note": note,
            **lineage,
        }

    def audit_workspace(
        self,
        *,
        repo_path: str | Path | None,
        model_id: str | None = None,
        session_id: str = "default",
        pytest_targets: list[str] | None = None,
        clean_scratch: bool = False,
        read_only: bool = False,
        note: str = "",
    ) -> dict[str, Any]:
        """Run SymWAL's compound audit and persist newly caught failure modes into the model's SQLite brain."""
        repo_root = self.resolve_repo_root(repo_path)
        repo_conn, ws_hash, _ = self._open_repo_db(repo_root)
        model_conn, canonical_model, model_db = self._open_model_db(model_id)
        is_shared_sweep = session_id.startswith("sweep:") or note.startswith("sweep:")
        is_daemon_ro_sweep = read_only and session_id.startswith("sweep:")

        with contextlib.closing(repo_conn), contextlib.closing(model_conn):
            self.ensure_repo_indexed(repo_conn, repo_root, force=False)
            if read_only:
                report = self._run_read_only_audit(
                    repo_root,
                    model_conn,
                    ws_hash,
                    note=note,
                    repo_conn=repo_conn,
                    shared_sweep=is_shared_sweep,
                    prune_stale_sweep_certs=is_daemon_ro_sweep,
                    model_db=model_db,
                )
            else:
                # Connection-local TEMP tables keep per-model ticket/certified/meta state isolated in RAM while sharing warm repo AST
                model_audit_meta = dict(
                    model_conn.execute(
                        "SELECT key, value FROM ws_audit_meta WHERE ws_hash = ?",
                        (ws_hash,),
                    ).fetchall()
                )
                _shadow_repo_meta_temp(repo_conn, extra_meta=model_audit_meta)
                repo_conn.executescript(
                    """
                    CREATE TEMP TABLE IF NOT EXISTS spec_state (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL,
                        updated_at REAL NOT NULL
                    );
                    CREATE TEMP TABLE IF NOT EXISTS tickets (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        status TEXT NOT NULL,
                        supersedes_id INTEGER,
                        spec_text TEXT NOT NULL,
                        superseded_reason TEXT NOT NULL DEFAULT '',
                        git_diff_stat TEXT NOT NULL DEFAULT '',
                        created_at REAL NOT NULL
                    );
                    CREATE TEMP TABLE IF NOT EXISTS certified_spans (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        filepath TEXT NOT NULL,
                        start_line INTEGER NOT NULL,
                        end_line INTEGER NOT NULL,
                        span_hash TEXT NOT NULL,
                        note TEXT NOT NULL DEFAULT '',
                        created_at REAL NOT NULL,
                        UNIQUE(filepath, start_line, end_line)
                    );
                    CREATE TEMP TABLE IF NOT EXISTS attempts (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        target TEXT NOT NULL,
                        outcome TEXT NOT NULL,
                        note TEXT NOT NULL,
                        created_at REAL NOT NULL
                    );
                    DELETE FROM temp.spec_state;
                    DELETE FROM temp.tickets;
                    DELETE FROM temp.certified_spans;
                    DELETE FROM temp.attempts;
                    """
                )
                spec_map: dict[str, tuple[str, float]] = {}
                for k, v, u_at in model_conn.execute(
                    "SELECT key, value, updated_at FROM ws_spec_state WHERE ws_hash = ?",
                    (ws_hash,),
                ).fetchall():
                    spec_map[str(k)] = (str(v), float(u_at or 0.0))
                if is_shared_sweep:
                    for k, v, u_at in repo_conn.execute(
                        "SELECT key, value, updated_at FROM repo_sweep_spec"
                    ).fetchall():
                        ts = float(u_at or 0.0)
                        prev = spec_map.get(str(k))
                        if prev is None or ts >= prev[1]:
                            spec_map[str(k)] = (str(v), ts)
                if spec_map:
                    repo_conn.executemany(
                        "INSERT INTO temp.spec_state(key, value, updated_at) VALUES (?, ?, ?)",
                        [(k, v, ts) for k, (v, ts) in spec_map.items()],
                    )
                model_tkt_rows = model_conn.execute(
                    "SELECT id, status, supersedes_id, spec_text, superseded_reason, git_diff_stat, created_at FROM ws_tickets WHERE ws_hash = ?",
                    (ws_hash,),
                ).fetchall()
                repo_tkt_rows = (
                    repo_conn.execute(
                        "SELECT id, status, supersedes_id, spec_text, superseded_reason, git_diff_stat, created_at FROM repo_sweep_tickets"
                    ).fetchall()
                    if is_shared_sweep
                    else []
                )
                repo_latest = max((float(r[6] or 0.0) for r in repo_tkt_rows), default=-1.0)
                model_latest = max((float(r[6] or 0.0) for r in model_tkt_rows), default=-1.0)
                tkt_rows = repo_tkt_rows if (repo_tkt_rows and repo_latest >= model_latest) else model_tkt_rows
                if tkt_rows:
                    repo_conn.executemany(
                        "INSERT INTO temp.tickets(id, status, supersedes_id, spec_text, superseded_reason, git_diff_stat, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        tkt_rows,
                    )
                merged_certs: dict[tuple[str, int, int], tuple[str, str, float]] = {}
                for rel_fp, s_ln, e_ln, sp_hash, c_note, c_at in model_conn.execute(
                    "SELECT filepath, start_line, end_line, span_hash, note, created_at FROM ws_certified_spans WHERE ws_hash = ?",
                    (ws_hash,),
                ).fetchall():
                    merged_certs[(str(rel_fp), int(s_ln), int(e_ln))] = (
                        str(sp_hash),
                        str(c_note or ""),
                        float(c_at or 0.0),
                    )
                if is_shared_sweep:
                    for rel_fp, s_ln, e_ln, sp_hash, c_note, c_at in repo_conn.execute(
                        "SELECT filepath, start_line, end_line, span_hash, note, created_at FROM repo_sweep_certified_spans"
                    ).fetchall():
                        ck = (str(rel_fp), int(s_ln), int(e_ln))
                        ts = float(c_at or 0.0)
                        prev = merged_certs.get(ck)
                        if prev is None or ts >= prev[2]:
                            merged_certs[ck] = (str(sp_hash), str(c_note or ""), ts)
                if merged_certs:
                    repo_conn.executemany(
                        "INSERT OR REPLACE INTO temp.certified_spans(filepath, start_line, end_line, span_hash, note, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                        [
                            (fp, sl, el, sh, nt, ts)
                            for (fp, sl, el), (sh, nt, ts) in merged_certs.items()
                        ],
                    )
                attempt_rows = model_conn.execute(
                    "SELECT target, outcome, note, created_at FROM ws_attempts WHERE ws_hash = ? ORDER BY id ASC LIMIT 20",
                    (ws_hash,),
                ).fetchall()
                if attempt_rows:
                    repo_conn.executemany(
                        "INSERT INTO temp.attempts(target, outcome, note, created_at) VALUES (?, ?, ?, ?)",
                        attempt_rows,
                    )

                report = sw_core.run_compound_audit(
                    repo_conn,
                    repo_root,
                    note=note,
                    pytest_targets=pytest_targets or [],
                    clean_scratch=clean_scratch,
                )
                # Normalize drifted_certified_spans to bare file:start-end coordinates matching read_only=True
                report.setdefault(
                    "drifted_certified_spans",
                    [str(w).split(" ", 1)[0] for w in (report.get("certified_span_warnings") or [])],
                )
                # Sync updated last_good_py:* back to shared main.meta and per-model ack/meta keys to ws_audit_meta
                lg_rows = repo_conn.execute(
                    "SELECT key, value FROM temp.meta WHERE key LIKE 'last_good_py:%'"
                ).fetchall()
                if lg_rows:
                    repo_conn.executemany(
                        "INSERT OR REPLACE INTO main.meta(key, value) VALUES (?, ?)",
                        lg_rows,
                    )
                    repo_conn.commit()
                per_model_rows = repo_conn.execute(
                    """
                    SELECT key, value FROM temp.meta
                    WHERE key NOT IN ('fts5_enabled', 'schema_v7', 'schema_v8', 'repo_root')
                      AND key NOT LIKE 'last_good_py:%'
                    """
                ).fetchall()
                if per_model_rows:
                    model_conn.executemany(
                        "INSERT OR REPLACE INTO ws_audit_meta(ws_hash, key, value) VALUES (?, ?, ?)",
                        [(ws_hash, str(k), str(v)) for k, v in per_model_rows],
                    )

            learned_updates: list[str] = []
            now = time.time()
            prev_attempt_row = model_conn.execute(
                "SELECT outcome FROM ws_attempts WHERE ws_hash = ? ORDER BY id DESC LIMIT 1",
                (ws_hash,),
            ).fetchone()
            prev_attempt_failed = bool(prev_attempt_row is not None and str(prev_attempt_row[0]).upper() != "PASS")
            outcome = "PASS" if report.get("ok") else "ACTION_REQUIRED"
            summary_note = note or f"verdict={report.get('verdict')} files={','.join(report.get('modified_source_files', [])[:3])}"
            if not is_daemon_ro_sweep:
                model_conn.execute(
                    "INSERT INTO ws_attempts(ws_hash, target, outcome, note, created_at) VALUES (?, ?, ?, ?, ?)",
                    (ws_hash, str(repo_root.name), outcome, summary_note[:220], now),
                )

            syn_errs = report.get("syntax_errors")
            if syn_errs:
                syn_blob = json.dumps(syn_errs) if isinstance(syn_errs, (dict, list)) else str(syn_errs)
                if "AccidentalDeletionError" in syn_blob or "AUTO-RECOVERY" in syn_blob:
                    self._upsert_guardrail(
                        model_conn,
                        pattern_key="learned_anti_wipe_replace_span_guard",
                        ws_scope=ws_hash,
                        category="edit_truncation",
                        rule_text=f"Accidental module truncation/symbol deletion caught in {repo_root.name}: never overwrite existing modules with write_file; apply surgical hunks via edit_file or replace_span.",
                    )
                    learned_updates.append("learned_anti_wipe_replace_span_guard")
                else:
                    self._upsert_guardrail(
                        model_conn,
                        pattern_key="learned_syntax_compile_guard",
                        ws_scope=ws_hash,
                        category="syntax_error",
                        rule_text=f"Recent syntax error in {repo_root.name}: re-read +-10 lines around edit_file target to verify indentation and closing brackets.",
                    )
                    learned_updates.append("learned_syntax_compile_guard")

            mi_warns = report.get("missing_import_warnings")
            if mi_warns:
                flat_warns: list[str] = []
                if isinstance(mi_warns, dict):
                    for f_key, vals in mi_warns.items():
                        for v in vals if isinstance(vals, list) else [vals]:
                            flat_warns.append(f"{f_key}: {v}")
                elif isinstance(mi_warns, list):
                    flat_warns = [str(x) for x in mi_warns]
                else:
                    flat_warns = [str(mi_warns)]

                has_wo = any("WriteOnlyAttributeWarning" in w for w in flat_warns)
                has_dedup = any("SetDeduplicationOrderWarning" in w for w in flat_warns)
                has_sym = any(
                    "WriteOnlyAttributeWarning" not in w and "SetDeduplicationOrderWarning" not in w
                    for w in flat_warns
                )
                if has_wo:
                    self._upsert_guardrail(
                        model_conn,
                        pattern_key="learned_write_only_attr_guard",
                        ws_scope=ws_hash,
                        category="sibling_consumer",
                        rule_text="WriteOnlyAttributeWarning caught: when storing a new self.<attr> in __init__, read and branch on self.<attr> in the relevant behavioral methods so it is not a runtime no-op.",
                    )
                    learned_updates.append("learned_write_only_attr_guard")
                if has_dedup:
                    self._upsert_guardrail(
                        model_conn,
                        pattern_key="learned_order_preserving_dedup",
                        ws_scope=ws_hash,
                        category="invariant_preservation",
                        rule_text="SetDeduplicationOrderWarning caught: use list(dict.fromkeys(seq)) instead of list(set(seq)) so insertion order remains deterministic.",
                    )
                    learned_updates.append("learned_order_preserving_dedup")
                if has_sym:
                    first_warn = next(
                        (
                            w[:160]
                            for w in flat_warns
                            if "WriteOnlyAttributeWarning" not in w and "SetDeduplicationOrderWarning" not in w
                        ),
                        flat_warns[0][:160],
                    )
                    self._upsert_guardrail(
                        model_conn,
                        pattern_key="learned_symtable_undefined_symbol",
                        ws_scope=ws_hash,
                        category="missing_import",
                        rule_text=f"Caught undefined symbol via symtable ({first_warn}); always inspect lines 1-35 and add explicit imports when introducing helpers/types.",
                    )
                    learned_updates.append("learned_symtable_undefined_symbol")

            if report.get("auto_reverted_tests") or report.get("auto_reverted_test_edits"):
                self._upsert_guardrail(
                    model_conn,
                    pattern_key="learned_forbidden_test_edit",
                    ws_scope="*",
                    category="test_mutation",
                    rule_text="Attempted forbidden test/license mutation was auto-reverted; edit production source modules only unless explicitly asked to add tests.",
                )
                learned_updates.append("learned_forbidden_test_edit")

            if not is_daemon_ro_sweep and (report.get("drifted_certified_spans") or report.get("certified_span_warnings")):
                self._upsert_guardrail(
                    model_conn,
                    pattern_key="learned_certified_span_drift",
                    ws_scope=ws_hash,
                    category="certified_span_clobber",
                    rule_text="Mutated a previously CERTIFIED code span; check certified_spans before editing shared files.",
                )
                learned_updates.append("learned_certified_span_drift")

            promotion_candidate: dict[str, Any] | None = None
            if not is_daemon_ro_sweep and report.get("ok") and prev_attempt_failed:
                model_conn.execute(
                    "UPDATE model_guardrails SET fixed_count = fixed_count + 1 WHERE ws_scope IN ('*', ?)",
                    (ws_hash,),
                )
                lineage_for_promo = (
                    self.get_shared_sweep_lineage(repo_conn, model_conn, ws_hash)
                    if is_shared_sweep
                    else self.get_workspace_lineage(model_conn, ws_hash)
                )
                act = lineage_for_promo.get("active_ticket")
                if act and act.get("spec"):
                    promotion_candidate = {
                        "suggested_action": "record_memory",
                        "suggested_args": {
                            "category": "lesson",
                            "project": repo_root.name,
                            "content": f"[{canonical_model} verified repair in {repo_root.name}] {act['spec'][:280]}",
                        },
                    }

            hud_extra: dict[str, Any] = {}
            if not read_only:
                hud_extra = self._arbitrate_session_hud(
                    model_conn,
                    repo_root,
                    ws_hash,
                    session_id,
                    post_action="audit",
                    audit_ok=bool(report.get("ok")),
                    has_undef=bool(report.get("missing_import_warnings") or report.get("syntax_errors")),
                )

            model_conn.commit()
            return {
                "model_id": canonical_model,
                "model_db": str(model_db),
                **hud_extra,
                "learned_guardrail_updates": learned_updates,
                "tier1_promotion_candidate": promotion_candidate,
                **report,
            }

    def reset_session(self, *, model_id: str | None, repo_path: str | Path | None = None, session_id: str = "default") -> dict[str, Any]:
        model_conn, canonical_model, _ = self._open_model_db(model_id)
        with contextlib.closing(model_conn):
            if repo_path:
                repo_root = self.resolve_repo_root(repo_path)
                ws_hash = sw_core.workspace_hash(repo_root)
                cur = model_conn.execute(
                    "DELETE FROM ws_seen_peeks WHERE ws_hash = ? AND session_id = ?",
                    (ws_hash, session_id),
                )
                model_conn.execute(
                    "DELETE FROM ws_session_hud WHERE ws_hash = ? AND session_id = ?",
                    (ws_hash, session_id),
                )
                if session_id.startswith("sweep:"):
                    repo_conn, _, _ = self._open_repo_db(repo_root)
                    with contextlib.closing(repo_conn):
                        repo_conn.execute("DELETE FROM repo_seen_peeks WHERE session_id = ?", (session_id,))
                        repo_conn.commit()
            else:
                cur = model_conn.execute("DELETE FROM ws_seen_peeks WHERE session_id = ?", (session_id,))
                model_conn.execute("DELETE FROM ws_session_hud WHERE session_id = ?", (session_id,))
                if session_id.startswith("sweep:"):
                    for repo_db in sorted(self.repos_dir.glob("repo_*.sqlite")):
                        try:
                            r_conn = sqlite3.connect(str(repo_db), timeout=5.0)
                            with contextlib.closing(r_conn):
                                has_tbl = r_conn.execute(
                                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='repo_seen_peeks'"
                                ).fetchone()
                                if has_tbl:
                                    r_conn.execute("DELETE FROM repo_seen_peeks WHERE session_id = ?", (session_id,))
                                    r_conn.commit()
                        except sqlite3.Error:
                            continue
            model_conn.commit()
            return {"model_id": canonical_model, "session_id": session_id, "cleared_peeks": cur.rowcount}

    def status_summary(self) -> dict[str, Any]:
        model_summaries: list[dict[str, Any]] = []
        corrupt_dbs: list[str] = []
        for db_file in sorted(self.models_dir.glob("*.sqlite")):
            try:
                conn = sqlite3.connect(str(db_file), timeout=5.0)
                with contextlib.closing(conn):
                    meta = dict(conn.execute("SELECT key, value FROM model_meta").fetchall())
                    mod_id = meta.get("model_id", db_file.stem)
                    profiles, _ = get_active_model_profiles_and_aliases()
                    seed_keys = {
                        pk for pk, _, _ in profiles.get(mod_id, {}).get("seed_guardrails", ())
                    }
                    guard_keys = [r[0] for r in conn.execute("SELECT pattern_key FROM model_guardrails").fetchall()]
                    n_guards = len(guard_keys)
                    n_unpromoted = (
                        sum(1 for pk in guard_keys if pk not in seed_keys) if mod_id in profiles else 0
                    )
                    n_active = int(conn.execute("SELECT COUNT(*) FROM ws_tickets WHERE status = 'ACTIVE'").fetchone()[0])
                    n_tombstones = int(
                        conn.execute("SELECT COUNT(*) FROM ws_tickets WHERE status = 'SUPERSEDED'").fetchone()[0]
                    )
                    n_cert = int(conn.execute("SELECT COUNT(*) FROM ws_certified_spans").fetchone()[0])
                    n_attempts = int(conn.execute("SELECT COUNT(*) FROM ws_attempts").fetchone()[0])
                    model_summaries.append(
                        {
                            "model_id": mod_id,
                            "node": meta.get("node", "local"),
                            "context_tokens": int(meta["context_tokens"])
                            if str(meta.get("context_tokens", "")).isdigit()
                            else 16384,
                            "db_path": str(db_file),
                            "size_bytes": db_file.stat().st_size,
                            "guardrails": n_guards,
                            "unpromoted_learned_guardrails": n_unpromoted,
                            "active_tickets": n_active,
                            "superseded_tombstones": n_tombstones,
                            "certified_spans": n_cert,
                            "recorded_attempts": n_attempts,
                        }
                    )
            except (sqlite3.Error, OSError):
                corrupt_dbs.append(db_file.name)
                continue
        repo_caches: list[dict[str, Any]] = []
        for p in sorted(self.repos_dir.glob("repo_*.sqlite")):
            try:
                repo_caches.append({"db_path": str(p), "size_bytes": p.stat().st_size})
            except OSError:
                continue
        summary: dict[str, Any] = {
            "store_dir": str(self.store_dir),
            "models_count": len(model_summaries),
            "models": model_summaries,
            "warm_repo_caches_count": len(repo_caches),
            "warm_repo_caches": repo_caches,
        }
        if corrupt_dbs:
            summary["skipped_corrupt_databases"] = corrupt_dbs
        return summary

    def compact_stores(self, *, max_peek_age_hours: float = 168.0, dry_run: bool = False) -> dict[str, Any]:
        """Prune stale session auto_peek cursors and run WAL checkpoint + PRAGMA optimize across all SQLite stores."""
        age_hours = float(max_peek_age_hours)
        if not math.isfinite(age_hours) or age_hours <= 0:
            raise ValueError(f"max_peek_age_hours must be finite and > 0 (got {max_peek_age_hours!r})")
        if not dry_run:
            self.seed_fleet_models()
        clamped_hours = min(8760.0, max(1.0, age_hours))
        cutoff = time.time() - clamped_hours * 3600.0
        pruned_peeks = 0
        compacted_dbs: list[str] = []

        for db_file in sorted(self.models_dir.glob("*.sqlite")):
            try:
                conn = sqlite3.connect(str(db_file), timeout=10.0)
                with contextlib.closing(conn):
                    has_peeks_tbl = conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ws_seen_peeks'"
                    ).fetchone()
                    stale_cnt = (
                        int(
                            conn.execute("SELECT COUNT(*) FROM ws_seen_peeks WHERE created_at < ?", (cutoff,)).fetchone()[0]
                        )
                        if has_peeks_tbl
                        else 0
                    )
                    pruned_peeks += stale_cnt
                    has_hud_tbl = conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ws_session_hud'"
                    ).fetchone()
                    stale_hud = (
                        int(
                            conn.execute(
                                "SELECT COUNT(*) FROM ws_session_hud WHERE updated_at < ?", (cutoff,)
                            ).fetchone()[0]
                        )
                        if has_hud_tbl
                        else 0
                    )
                    if not dry_run:
                        if stale_cnt > 0:
                            conn.execute("DELETE FROM ws_seen_peeks WHERE created_at < ?", (cutoff,))
                        if stale_hud > 0:
                            conn.execute("DELETE FROM ws_session_hud WHERE updated_at < ?", (cutoff,))
                        if stale_cnt > 0 or stale_hud > 0:
                            conn.commit()
                        conn.execute("PRAGMA optimize")
                        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                        _adopt_store_file_owner(db_file, self.store_dir)
                    compacted_dbs.append(db_file.name)
            except (sqlite3.Error, OSError):
                continue

        pruned_repo_peeks = 0
        for repo_db in sorted(self.repos_dir.glob("repo_*.sqlite")):
            try:
                conn = sqlite3.connect(str(repo_db), timeout=10.0)
                with contextlib.closing(conn):
                    has_repo_peeks = conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='repo_seen_peeks'"
                    ).fetchone()
                    if has_repo_peeks:
                        repo_stale = int(
                            conn.execute("SELECT COUNT(*) FROM repo_seen_peeks WHERE created_at < ?", (cutoff,)).fetchone()[0]
                        )
                        pruned_repo_peeks += repo_stale
                        if not dry_run and repo_stale > 0:
                            conn.execute("DELETE FROM repo_seen_peeks WHERE created_at < ?", (cutoff,))
                            conn.commit()
                    has_jit_cache = conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='repo_jit_cache'"
                    ).fetchone()
                    if has_jit_cache and not dry_run:
                        conn.execute("DELETE FROM repo_jit_cache WHERE updated_at < ?", (cutoff,))
                        conn.commit()
                    if not dry_run:
                        conn.execute("PRAGMA optimize")
                        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                        _adopt_store_file_owner(repo_db, self.store_dir)
                compacted_dbs.append(repo_db.name)
            except (sqlite3.Error, OSError):
                continue

        pybot_dir = self.store_dir / "pybot"
        if pybot_dir.is_dir():
            for pybot_db in sorted(pybot_dir.glob("pybot_*.sqlite")):
                try:
                    if not dry_run:
                        conn = sqlite3.connect(str(pybot_db), timeout=10.0)
                        with contextlib.closing(conn):
                            conn.execute("PRAGMA optimize")
                            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                            _adopt_store_file_owner(pybot_db, self.store_dir)
                    compacted_dbs.append(pybot_db.name)
                except (sqlite3.Error, OSError):
                    continue

        return {
            "dry_run": dry_run,
            "store_dir": str(self.store_dir),
            "max_peek_age_hours": max_peek_age_hours,
            "pruned_stale_peeks": pruned_peeks,
            "pruned_repo_peeks": pruned_repo_peeks,
            "compacted_databases": compacted_dbs,
            **self.status_summary(),
        }

    def sync_sweep_lineage_from_models(self) -> dict[str, int]:
        """Idempotently backfill existing per-model ACTIVE/SUPERSEDED tickets and certified spans into shared repo_<ws_hash>.sqlite tables."""
        tickets_synced = 0
        spans_synced = 0
        ws_roots: dict[str, str] = {}
        for repo_db in sorted(self.repos_dir.glob("repo_*.sqlite")):
            try:
                r_conn = sqlite3.connect(str(repo_db), timeout=5.0)
                with contextlib.closing(r_conn):
                    row = r_conn.execute("SELECT value FROM meta WHERE key = 'repo_root'").fetchone()
                    if row and row[0]:
                        ws_hash = repo_db.stem.removeprefix("repo_")
                        ws_roots[ws_hash] = str(row[0])
            except sqlite3.Error:
                continue

        for db_file in sorted(self.models_dir.glob("*.sqlite")):
            try:
                m_conn = sqlite3.connect(str(db_file), timeout=5.0)
            except sqlite3.Error:
                continue
            with contextlib.closing(m_conn):
                try:
                    meta = dict(m_conn.execute("SELECT key, value FROM model_meta").fetchall())
                    mod_id = meta.get("model_id", db_file.stem)
                    tkt_items = m_conn.execute(
                        "SELECT ws_hash, repo_root, status, spec_text, superseded_reason, git_diff_stat, created_at FROM ws_tickets WHERE status IN ('ACTIVE', 'SUPERSEDED') ORDER BY created_at ASC, id ASC"
                    ).fetchall()
                    span_items = m_conn.execute(
                        "SELECT ws_hash, filepath, start_line, end_line, span_hash, note, created_at FROM ws_certified_spans"
                    ).fetchall()
                except sqlite3.Error:
                    continue

                for _ws_hash, repo_root_str, status, spec_txt, sup_reason, diff_stat, created_at in tkt_items:
                    r_path = Path(str(repo_root_str))
                    if not r_path.is_dir():
                        continue
                    try:
                        repo_conn, _, _ = self._open_repo_db(r_path)
                    except sqlite3.Error:
                        continue
                    with contextlib.closing(repo_conn):
                        try:
                            exists = repo_conn.execute(
                                "SELECT id, status, created_at FROM repo_sweep_tickets WHERE spec_text = ? ORDER BY id DESC LIMIT 1",
                                (spec_txt,),
                            ).fetchone()
                            if (
                                exists
                                and exists[1] == "ACTIVE"
                                and status == "SUPERSEDED"
                                and float(created_at or 0.0) >= float(exists[2] or 0.0)
                            ):
                                repo_conn.execute(
                                    "UPDATE repo_sweep_tickets SET status = 'SUPERSEDED', superseded_reason = ? WHERE id = ?",
                                    (str(sup_reason or "Superseded during sweep lineage sync"), exists[0]),
                                )
                                repo_conn.commit()
                                tickets_synced += 1
                            elif not exists or (
                                status == "ACTIVE"
                                and exists[1] != "ACTIVE"
                                and float(created_at or 0.0) > float(exists[2] or 0.0)
                            ):
                                eff_status = str(status)
                                eff_reason = str(sup_reason or "")
                                if eff_status == "ACTIVE":
                                    cur_act = repo_conn.execute(
                                        "SELECT id, created_at FROM repo_sweep_tickets WHERE status = 'ACTIVE' ORDER BY id DESC LIMIT 1"
                                    ).fetchone()
                                    if cur_act is not None:
                                        if float(created_at or 0.0) >= float(cur_act[1] or 0.0):
                                            repo_conn.execute(
                                                "UPDATE repo_sweep_tickets SET status = 'SUPERSEDED', superseded_reason = 'Superseded during sweep lineage sync' WHERE status = 'ACTIVE'"
                                            )
                                        else:
                                            eff_status = "SUPERSEDED"
                                            eff_reason = eff_reason or "Superseded during sweep lineage sync"
                                repo_conn.execute(
                                    "INSERT INTO repo_sweep_tickets(repo_root, owner_model, status, supersedes_id, spec_text, superseded_reason, git_diff_stat, created_at) VALUES (?, ?, ?, NULL, ?, ?, ?, ?)",
                                    (str(repo_root_str), mod_id, eff_status, spec_txt, eff_reason, diff_stat, created_at),
                                )
                                repo_conn.commit()
                                tickets_synced += 1
                        except sqlite3.Error:
                            continue

                for ws_hash, rel_fp, s_ln, e_ln, sp_hash, note, created_at in span_items:
                    root_str = ws_roots.get(str(ws_hash))
                    if not root_str or not Path(root_str).is_dir():
                        continue
                    try:
                        repo_conn, _, _ = self._open_repo_db(Path(root_str))
                    except sqlite3.Error:
                        continue
                    with contextlib.closing(repo_conn):
                        try:
                            cur = repo_conn.execute(
                                """
                                INSERT INTO repo_sweep_certified_spans(filepath, start_line, end_line, span_hash, note, owner_model, created_at)
                                VALUES (?, ?, ?, ?, ?, ?, ?)
                                ON CONFLICT(filepath, start_line, end_line) DO UPDATE SET
                                    span_hash = excluded.span_hash,
                                    note = excluded.note,
                                    owner_model = excluded.owner_model,
                                    created_at = excluded.created_at
                                WHERE excluded.created_at > repo_sweep_certified_spans.created_at
                                   OR (excluded.created_at = repo_sweep_certified_spans.created_at
                                       AND excluded.span_hash != repo_sweep_certified_spans.span_hash)
                                """,
                                (rel_fp, int(s_ln), int(e_ln), sp_hash, note, mod_id, created_at),
                            )
                            repo_conn.commit()
                            if cur.rowcount and cur.rowcount > 0:
                                spans_synced += cur.rowcount
                        except sqlite3.Error:
                            continue

        return {"tickets_synced": tickets_synced, "certified_spans_synced": spans_synced}


EXTRA_SKILL_PLAYBOOKS: tuple[dict[str, object], ...] = (
    {
        "id": "python-mcp-sqlite",
        "title": "Python MCP, SQLite WAL & Async FastAPI Playbook",
        "repo_markers": ["pyproject.toml", "requirements.txt"],
        "require_trigger": False,
        "triggers": "python mcp sqlite sqlalchemy fastapi pytest async fts5 exception path wal timeout",
        "guidance": "Python MCP/SQLite repo: keep SQLite WAL/FTS5 paths bounded with explicit timeouts and structured error logging (never silent except Exception: pass), validate workspace path containment via Path.resolve().is_relative_to(), and run narrow pytest targets.",
    },
    {
        "id": "agent-skills-workflows",
        "title": "Agent Skills, Rules & Automation Scripts Playbook",
        "repo_markers": ["rules"],
        "require_trigger": False,
        "triggers": "skill workflow agent rule script yaml markdown guard audit timeout fetch path",
        "guidance": "Agent skills & rules repo: enforce strict path containment (never raw startsWith prefix checks without path.sep), validate HTTP/CLI exit codes and bounded fetch timeouts (AbortSignal.timeout), and verify doc/rule anchors stay synchronized with tests.",
    },
)


def _ensure_extra_skill_cards_seeded(conn: sqlite3.Connection) -> None:
    """Idempotently upsert additional SQLite skill playbooks."""
    has_fts = sw_core._has_fts5(conn)
    for card in EXTRA_SKILL_PLAYBOOKS:
        cid = str(card["id"])
        existing = conn.execute("SELECT 1 FROM skill_cards WHERE card_id = ?", (cid,)).fetchone()
        if existing is not None:
            continue
        title = str(card["title"])
        markers = json.dumps(list(card["repo_markers"]))
        req_trig = 1 if card.get("require_trigger") else 0
        triggers = str(card["triggers"])
        guidance = str(card["guidance"])
        conn.execute(
            "INSERT OR REPLACE INTO skill_cards(card_id, title, repo_markers, require_trigger, triggers, guidance) VALUES (?, ?, ?, ?, ?, ?)",
            (cid, title, markers, req_trig, triggers, guidance),
        )
        if has_fts:
            with contextlib.suppress(sqlite3.Error):
                conn.execute(
                    "INSERT INTO skill_cards_fts(card_id, title, triggers, guidance) VALUES (?, ?, ?, ?)",
                    (cid, title, sw_core.split_identifier_tokens(triggers), guidance),
                )
