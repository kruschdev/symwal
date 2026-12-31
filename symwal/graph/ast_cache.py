from __future__ import annotations

import ast as _std_ast
import contextlib
import contextvars
import copy
import hashlib
import inspect
import json
import os
import re
import sqlite3
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from symwal.text import _SURR_PREFIX, decode_sqlite_safe_text, span_key_filepath

_AST_PARSE_CACHE_MAX = 512
_AST_WALK_CACHE_MAX = 512
_AST_SUBTREE_WALK_CACHE_MAX = 1024
_DOCSTRING_CACHE_MAX = 512
_WHOLE_SIG_CACHE_MAX = 512
_UNDEF_CACHE_MAX = 512
_JIT_PLAYBOOK_CACHE_MAX = 256
_JIT_FILE_CACHE_MAX = 512
_READ_SPAN_CACHE_MAX = 512
_SW_AST_CACHE_MAX = 512
_REPO_JIT_CACHE_SCHEMA_V = 1
_BROAD_EXCEPT_FALLBACK_RE = re.compile(
    r"\bexcept\*?\s*(?::|(?:Exception|BaseException)\b|\([^)]*\b(?:Exception|BaseException)\b[^)]*\))"
)
_WILDCARD_IMPORT_RE = re.compile(r"\bimport(?:\s|\\\r?\n)*\*")

_DOCSTRING_RANGES_CACHE: OrderedDict[tuple[bytes, int], list[tuple[int, int, int]]] = OrderedDict()
_WHOLE_SIG_CANDIDATES_CACHE: OrderedDict[bytes, list[tuple[int, int, str]]] = OrderedDict()
_UNDEF_GLOBALS_CACHE: OrderedDict[tuple[bytes, str], dict[str, tuple[str, int]]] = OrderedDict()
_UNRESOLVED_GLOBALS_CACHE = _UNDEF_GLOBALS_CACHE
_JIT_PLAYBOOK_CACHE: OrderedDict[tuple[Any, ...], dict[str, object]] = OrderedDict()
_JIT_FILE_SUMMARY_CACHE: OrderedDict[tuple[bytes, str], dict[str, Any]] = OrderedDict()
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
                _lru_put(_AST_WALK_CACHE, nid, (node, nodes), max_size=_AST_WALK_CACHE_MAX)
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


def _resolve_rel_in_root(root_resolved: Path, rel_path: str) -> tuple[str, Path] | None:
    rel_clean = str(rel_path or "").strip()
    if not rel_clean or "\x00" in rel_clean or Path(rel_clean).is_absolute():
        return None
    try:
        if rel_clean.startswith(_SURR_PREFIX):
            decoded = decode_sqlite_safe_text(rel_clean)
            if decoded != rel_clean:
                if not decoded or "\x00" in decoded or Path(decoded).is_absolute():
                    return None
                dec_target = (root_resolved / decoded).resolve()
                if not dec_target.is_relative_to(root_resolved):
                    return None
                if dec_target.exists():
                    return decoded, dec_target
        target = (root_resolved / rel_clean).resolve()
        if not target.is_relative_to(root_resolved):
            return None
        return rel_clean, target
    except (OSError, ValueError):
        return None


def _install_sw_core_ast_caches(sw_core_mod: Any, ensure_indexed_fn: Any = None) -> None:
    """Memoize expensive pure Python AST scans inside `sw_core` without mutating `symwal/core/scripts/symwal.py`."""
    if not getattr(getattr(sw_core_mod, "ast", None), "_symwal_cached", False):
        sw_core_mod.ast = _CachedAstProxy()

    orig_doc = getattr(sw_core_mod, "_find_large_docstring_ranges", None)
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
                _lru_put(_DOCSTRING_RANGES_CACHE, key, res, max_size=_DOCSTRING_CACHE_MAX)
                return list(res)
            res = list(orig_doc(raw_text, min_doc_lines))
            _lru_put(_DOCSTRING_RANGES_CACHE, key, res, max_size=_DOCSTRING_CACHE_MAX)
            _repo_jit_cache_put(disk_key, "doc", [[int(a), int(b), int(c)] for a, b, c in res])
            return list(res)

        _cached_find_large_docstring_ranges._symwal_cached = True  # type: ignore[attr-defined]
        sw_core_mod._find_large_docstring_ranges = _cached_find_large_docstring_ranges

    orig_undef = getattr(sw_core_mod, "_unresolved_globals_with_scope_lines", None)
    if callable(orig_undef) and not getattr(orig_undef, "_symwal_cached", False):
        _accepts_repo_root = False
        with contextlib.suppress(ValueError, TypeError):
            _sig = inspect.signature(orig_undef)
            _accepts_repo_root = "repo_root" in _sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in _sig.parameters.values()
            )

        def _cached_unresolved_globals(
            src: str, filename: str = "<module>", repo_root: Path | None = None
        ) -> dict[str, tuple[str, int]]:
            if _accepts_repo_root:
                return dict(orig_undef(src, filename, repo_root=repo_root))
            return dict(orig_undef(src, filename))

        _cached_unresolved_globals._symwal_cached = True  # type: ignore[attr-defined]
        sw_core_mod._unresolved_globals_with_scope_lines = _cached_unresolved_globals

    orig_jit = getattr(sw_core_mod, "extract_jit_ast_playbook", None)
    if callable(orig_jit) and not getattr(orig_jit, "_symwal_cached", False):

        def _cached_extract_jit_ast_playbook(
            repo_root: Path, rel_paths: list[str], for_implementer: bool = False
        ) -> dict[str, object]:
            norm_paths = tuple(str(rp).strip() for rp in rel_paths)
            py_rels: list[str] = []
            norm_py_entries: list[str] = []
            for rp in norm_paths:
                raw_rel = span_key_filepath(rp)
                if raw_rel != rp and rp.startswith(raw_rel + ":"):
                    sep, span = ":", rp[len(raw_rel) + 1 :]
                else:
                    sep, span = "", ""
                rel = raw_rel.strip().lstrip("/")
                if rel.startswith("docs_src/"):
                    return orig_jit(repo_root, rel_paths, for_implementer=for_implementer)
                if rel.endswith(".py"):
                    if rel not in py_rels:
                        py_rels.append(rel)
                    norm_entry = f"{rel}:{span.strip()}" if (sep and span.strip()) else rel
                    if norm_entry not in norm_py_entries:
                        norm_py_entries.append(norm_entry)
            if not py_rels:
                return orig_jit(repo_root, rel_paths, for_implementer=for_implementer)
            sweep_mode = _SWEEP_NORMALIZE_JIT_PATHS.get()
            if not sweep_mode and len(py_rels) > 48:
                return orig_jit(repo_root, rel_paths, for_implementer=for_implementer)
            unique_py_rels = tuple(sorted(py_rels[:12])) if sweep_mode else tuple(py_rels)
            sweep_entries = tuple(sorted(norm_py_entries[:12]))
            root_resolved = Path(repo_root).resolve()
            stat_sig: list[tuple[str, int, int]] = []
            resolved_paths: dict[str, tuple[str, Path]] = {}
            for rel in unique_py_rels:
                res_p = _resolve_rel_in_root(root_resolved, rel)
                if res_p is None:
                    stat_sig.append((rel, -1, -1))
                    continue
                fs_rel, p = res_p
                try:
                    st = p.stat()
                    stat_sig.append((rel, int(st.st_mtime_ns), int(st.st_size)))
                    resolved_paths[rel] = (fs_rel, p)
                except OSError:
                    stat_sig.append((rel, -1, -1))
            cache_paths = sweep_entries if sweep_mode else norm_paths
            call_paths = list(sweep_entries) if sweep_mode else rel_paths
            key = (str(root_resolved), cache_paths, bool(for_implementer), bool(sweep_mode), tuple(stat_sig))
            hit = _JIT_PLAYBOOK_CACHE.get(key)
            if hit is not None:
                _JIT_PLAYBOOK_CACHE.move_to_end(key)
                return copy.deepcopy(hit)
            res = orig_jit(repo_root, call_paths, for_implementer=for_implementer)
            skip_cache = False
            if isinstance(res, dict) and (
                "CRITICAL_SILENT_IMPORT_ROOT_CAUSE" in res or "_silent_submodule_targets" in res
            ):
                skip_cache = True
            else:
                for rel in unique_py_rels:
                    raw_bytes: bytes | None = None
                    file_digest: bytes | None = None
                    fs_rel = rel
                    res_p = resolved_paths.get(rel) or _resolve_rel_in_root(root_resolved, rel)
                    if res_p is not None:
                        fs_rel, p = res_p
                        with contextlib.suppress(OSError, ValueError):
                            if p.is_file():
                                raw_bytes = p.read_bytes()
                                file_digest = hashlib.blake2b(raw_bytes, digest_size=16).digest()
                    if raw_bytes is None or file_digest is None:
                        continue
                    txt = raw_bytes.decode("utf-8", errors="replace")
                    if _WILDCARD_IMPORT_RE.search(txt):
                        skip_cache = True
                        break
                    if len(Path(fs_rel).parts) >= 2:
                        matched_summary = next(
                            (
                                v
                                for (d, r), v in reversed(_JIT_FILE_SUMMARY_CACHE.items())
                                if d == file_digest
                                and (r in (rel, fs_rel) or r.endswith((f":{rel}", f":{fs_rel}")))
                            ),
                            None,
                        )
                        if isinstance(matched_summary, dict):
                            if matched_summary.get("has_broad_except"):
                                skip_cache = True
                                break
                        elif _BROAD_EXCEPT_FALLBACK_RE.search(txt):
                            skip_cache = True
                            break
            if not skip_cache:
                _lru_put(_JIT_PLAYBOOK_CACHE, key, copy.deepcopy(res), max_size=_JIT_PLAYBOOK_CACHE_MAX)
            return res

        _cached_extract_jit_ast_playbook._symwal_cached = True  # type: ignore[attr-defined]
        sw_core_mod.extract_jit_ast_playbook = _cached_extract_jit_ast_playbook

    orig_read_span = getattr(sw_core_mod, "read_span", None)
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
            orig_rel_clean = str(rel_path or "").strip()
            if not fold_docstrings or not orig_rel_clean.endswith(".py"):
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
                resolved = _resolve_rel_in_root(root_resolved, orig_rel_clean)
                if resolved is None:
                    return ""
                rel_clean, target = resolved
            except (OSError, ValueError):
                return ""
            try:
                if not target.is_file():
                    return ""
                raw_bytes = target.read_bytes()
            except OSError:
                return orig_read_span(
                    repo_root,
                    orig_rel_clean,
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
            rel_hash = hashlib.blake2b(os.fsencode(rel_clean), digest_size=6).hexdigest()
            disk_key = f"span:{digest.hex()}:{rel_hash}:{s_i}:{e_i}:{ml_i}:{mc_i}"
            disk_hit = _repo_jit_cache_get(disk_key)
            if isinstance(disk_hit, str):
                _lru_put(_READ_SPAN_CACHE, key, disk_hit, max_size=_READ_SPAN_CACHE_MAX)
                return disk_hit
            res = str(
                orig_read_span(
                    repo_root,
                    orig_rel_clean,
                    s_i,
                    e_i,
                    max_lines=ml_i,
                    max_line_chars=mc_i,
                    fold_docstrings=True,
                )
            )
            _lru_put(_READ_SPAN_CACHE, key, res, max_size=_READ_SPAN_CACHE_MAX)
            _repo_jit_cache_put(disk_key, "span", res)
            return res

        _cached_read_span._symwal_cached = True  # type: ignore[attr-defined]
        sw_core_mod.read_span = _cached_read_span

    orig_noop = getattr(sw_core_mod, "_classify_runtime_noop_py_edit", None)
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
        sw_core_mod._classify_runtime_noop_py_edit = _uncached_classify_runtime_noop_py_edit

    orig_ensure = getattr(sw_core_mod, "ensure_indexed", None)
    if callable(orig_ensure) and callable(ensure_indexed_fn) and not getattr(orig_ensure, "_symwal_cached", False):

        def _symwal_ensure_indexed(conn: sqlite3.Connection, repo_root: Path, force: bool = False) -> tuple[int, int]:
            try:
                is_v8 = conn.execute("SELECT value FROM main.meta WHERE key = 'schema_v8'").fetchone()
            except sqlite3.OperationalError:
                is_v8 = None
            if is_v8 is not None:
                res = ensure_indexed_fn(conn, repo_root, force=force)
                return int(res[0]), int(res[1])
            return orig_ensure(conn, repo_root, force=force)

        _symwal_ensure_indexed._symwal_cached = True  # type: ignore[attr-defined]
        sw_core_mod.ensure_indexed = _symwal_ensure_indexed
