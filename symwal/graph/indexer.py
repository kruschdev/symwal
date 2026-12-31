from __future__ import annotations

import ast
import contextlib
import json
import os
import re
import sqlite3
import stat
from collections.abc import Iterator
from pathlib import Path

from symwal.config import SKIP_DIRS, _is_excluded_subdir
from symwal.db import _has_fts5, _rebuild_symbols_fts_if_needed
from symwal.text import (
    _is_test_filepath,
    _split_physical_lines,
    span_key_filepath,
    split_identifier_tokens,
    sqlite_safe_text,
)

_INDEX_FORMAT_VERSION = "3"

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
    ("function", re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)(?:\s*:\s*(?:[^=\s]|=>)(?:[^=]|=>)*?)?\s*=\s*(?:async\s*)?(?:function\s*)?(?:<[^>]*>)?\s*\(([^)]*)\)(?:\s*:\s*(?:[^={}\n]|\{[^}\n]*\})+)?\s*(?:=>|\{)")),
    ("function", re.compile(r"^\s*(?:module\.)?exports\.([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s*)?(?:function\s*[A-Za-z0-9_$]*\s*)?\(([^)]*)\)")),
    ("method", re.compile(r"^[ \t]{2,8}(?:(?:public|private|protected|override|readonly)\s+)*(?:static\s+)?(?:async\s+)?(?!(?:if|for|while|switch|catch|return|function|constructor|get|set)\b)([A-Za-z_$][A-Za-z0-9_$]{2,})\s*(?:<[^>]*>)?\s*\(([^)]*)\)(?:\s*:\s*(?:[^{}\n]|\{[^}\n]*\})+)?\s*\{")),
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


def _iter_block_defs(stmts: list[ast.stmt]) -> Iterator[ast.stmt]:
    """Descend into top-level/class-level `if`, `try`, `with`, and `match` compatibility blocks (`BUG-SW-01`)."""
    TryStarCls = getattr(ast, "TryStar", ())
    MatchCls = getattr(ast, "Match", None)
    for node in stmts:
        if isinstance(node, ast.If):
            yield from _iter_block_defs(node.body)
            yield from _iter_block_defs(node.orelse)
        elif isinstance(node, (ast.Try, TryStarCls)):
            yield from _iter_block_defs(node.body)
            for handler in node.handlers:
                yield from _iter_block_defs(handler.body)
            yield from _iter_block_defs(node.orelse)
            yield from _iter_block_defs(node.finalbody)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            yield from _iter_block_defs(node.body)
        elif MatchCls is not None and isinstance(node, MatchCls):
            for case in node.cases:
                yield from _iter_block_defs(case.body)
        else:
            yield node


def _is_overload_decorated(node: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    for dec in node.decorator_list:
        if isinstance(dec, ast.Name) and dec.id == "overload":
            return 1
        if isinstance(dec, ast.Attribute) and dec.attr == "overload":
            return 1
    return 0


def _format_args_sig(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    names = [a.arg for a in node.args.posonlyargs + node.args.args]
    if node.args.vararg:
        names.append(f"*{node.args.vararg.arg}")
    if node.args.kwonlyargs:
        if not node.args.vararg:
            names.append("*")
        names.extend(a.arg for a in node.args.kwonlyargs)
    if node.args.kwarg:
        names.append(f"**{node.args.kwarg.arg}")
    joined = ", ".join(names)
    if len(joined) > 85:
        joined = joined[:82] + "..."
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    ov = "@overload " if _is_overload_decorated(node) else ""
    return f"{ov}{prefix} {node.name}({joined})"


def _collect_calls(scope_node: ast.AST, rel: str, qual: str, call_rows: list[tuple[str, str, int, str]]) -> None:
    seen: set[tuple[int, str]] = set()
    stack: list[ast.AST] = list(reversed(list(ast.iter_child_nodes(scope_node))))
    while stack:
        sub = stack.pop()
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
            enclosing_exprs: list[ast.AST] = [
                *sub.decorator_list,
                *sub.args.defaults,
                *(d for d in sub.args.kw_defaults if d is not None),
            ]
            if enclosing_exprs:
                stack.extend(reversed(enclosing_exprs))
            continue
        if isinstance(sub, ast.ClassDef):
            enclosing_exprs = [
                *sub.decorator_list,
                *sub.bases,
                *sub.keywords,
            ]
            if enclosing_exprs:
                stack.extend(reversed(enclosing_exprs))
            continue
        if isinstance(sub, ast.Lambda):
            enclosing_exprs = [
                *sub.args.defaults,
                *(d for d in sub.args.kw_defaults if d is not None),
            ]
            if enclosing_exprs:
                stack.extend(reversed(enclosing_exprs))
            continue
        if isinstance(sub, ast.Call):
            cname = ""
            if isinstance(sub.func, ast.Name):
                cname = sub.func.id
            elif isinstance(sub.func, ast.Attribute):
                cname = sub.func.attr
            if cname and len(cname) >= 3:
                ln = getattr(sub, "lineno", 0)
                if (ln, cname) not in seen:
                    seen.add((ln, cname))
                    call_rows.append((rel, qual, ln, cname))
        children = list(ast.iter_child_nodes(sub))
        if children:
            stack.extend(reversed(children))


def _code_start_line(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> int:
    """Return the first executable statement line (`ARCH-SW-21`), skipping both giant `Doc(...)` signature annotations and body docstrings."""
    if not node.body:
        return int(node.lineno)
    first = node.body[0]
    if (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    ):
        if len(node.body) >= 2:
            return int(getattr(node.body[1], "lineno", first.lineno))
        return int(getattr(first, "end_lineno", node.lineno))
    return int(getattr(first, "lineno", node.lineno))


def _format_span_label(filepath: str, s_line: int, code_s_line: int, e_line: int, qualname: str, sig: str) -> str:
    body_tag = f" (body:{code_s_line}-{e_line})" if (code_s_line - s_line) >= 18 and code_s_line <= e_line else ""
    return f"{filepath}:{s_line}-{e_line}{body_tag} | {qualname} -> {sig}"


def _safe_unparse_base(base_node: ast.expr, raw_bytes: bytes, src_cache: list[str | None]) -> str:
    if hasattr(ast, "unparse"):
        try:
            return ast.unparse(base_node)[:80]
        except RecursionError:
            pass
    if src_cache[0] is None:
        src_cache[0] = raw_bytes.decode("utf-8", errors="replace")
    with contextlib.suppress(Exception):
        seg = ast.get_source_segment(src_cache[0], base_node)
        if seg:
            return " ".join(seg.split())[:80]
    return "..."


def _parse_file_index_rows_checked(
    fpath: Path, rel: str, *, collect_calls: bool = True
) -> tuple[bool, list[tuple[str, int, int, str, str, str, int, int, int, str]], list[tuple[str, str, int, str]]]:
    sym_rows: list[tuple[str, int, int, str, str, str, int, int, int, str]] = []
    call_rows: list[tuple[str, str, int, str]] = []
    try:
        raw_bytes = fpath.read_bytes()
    except OSError:
        return False, sym_rows, call_rows

    src_cache: list[str | None] = [None]
    try:
        tree = ast.parse(raw_bytes, filename=rel)
    except (SyntaxError, ValueError, TypeError, RecursionError):
        try:
            src_text = raw_bytes.decode("utf-8", errors="replace")
            src_cache[0] = src_text
            tree = ast.parse(src_text.lstrip("\ufeff"), filename=rel)
        except Exception:
            return True, sym_rows, call_rows

    is_test = int(_is_test_filepath(rel))
    TypeAliasCls = getattr(ast, "TypeAlias", None)

    for node in _iter_block_defs(tree.body):
        if isinstance(node, ast.ClassDef):
            bases = ", ".join(_safe_unparse_base(b, raw_bytes, src_cache) for b in node.bases[:3])
            sig = f"class {node.name}({bases})" if bases else f"class {node.name}"
            toks = split_identifier_tokens(f"{rel} {node.name} {bases}")
            sym_rows.append(
                (rel, is_test, 0, "class", node.name, toks, node.lineno, _code_start_line(node), getattr(node, "end_lineno", node.lineno), sig[:110])
            )
            for item in _iter_block_defs(node.body):
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qname = f"{node.name}.{item.name}"
                    is_ov = _is_overload_decorated(item)
                    itoks = split_identifier_tokens(f"{rel} {qname}")
                    sym_rows.append(
                        (
                            rel,
                            is_test,
                            is_ov,
                            "method",
                            qname,
                            itoks,
                            item.lineno,
                            _code_start_line(item),
                            getattr(item, "end_lineno", item.lineno),
                            _format_args_sig(item),
                        )
                    )
                    if collect_calls and not is_test and not is_ov:
                        _collect_calls(item, rel, qname, call_rows)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            is_ov = _is_overload_decorated(node)
            ftoks = split_identifier_tokens(f"{rel} {node.name}")
            sym_rows.append(
                (
                    rel,
                    is_test,
                    is_ov,
                    "function",
                    node.name,
                    ftoks,
                    node.lineno,
                    _code_start_line(node),
                    getattr(node, "end_lineno", node.lineno),
                    _format_args_sig(node),
                )
            )
            if collect_calls and not is_test and not is_ov:
                _collect_calls(node, rel, node.name, call_rows)
        elif isinstance(node, ast.Assign) and not is_test:
            for t in node.targets:
                if isinstance(t, ast.Name) and len(t.id) >= 3 and not t.id.startswith("__"):
                    ctoks = split_identifier_tokens(f"{rel} {t.id}")
                    sym_rows.append((rel, 0, 0, "const", t.id, ctoks, node.lineno, node.lineno, getattr(node, "end_lineno", node.lineno), f"{t.id} = ..."))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and not is_test:
            tid = node.target.id
            if len(tid) >= 3:
                ctoks = split_identifier_tokens(f"{rel} {tid}")
                sym_rows.append((rel, 0, 0, "const", tid, ctoks, node.lineno, node.lineno, getattr(node, "end_lineno", node.lineno), f"{tid}: ..."))
        elif TypeAliasCls is not None and isinstance(node, TypeAliasCls) and not is_test:
            tname = getattr(node.name, "id", "")
            if tname:
                ttoks = split_identifier_tokens(f"{rel} {tname}")
                sym_rows.append((rel, 0, 0, "type", tname, ttoks, node.lineno, node.lineno, getattr(node, "end_lineno", node.lineno), f"type {tname}"))

    return True, sym_rows, call_rows


def _parse_file_index_rows(
    fpath: Path, rel: str, *, collect_calls: bool = True
) -> tuple[list[tuple[str, int, int, str, str, str, int, int, int, str]], list[tuple[str, str, int, str]]]:
    _ok, sym_rows, call_rows = _parse_file_index_rows_checked(fpath, rel, collect_calls=collect_calls)
    return sym_rows, call_rows


def _invalidate_stale_seen_peeks(conn: sqlite3.Connection, dirty_files: set[str]) -> None:
    """Remove cached auto-peek entries for changed/removed files so updated source is never hidden."""
    if not dirty_files:
        return
    with contextlib.suppress(sqlite3.Error, ValueError, TypeError):
        seen_row = conn.execute("SELECT value FROM meta WHERE key='seen_auto_peeks'").fetchone()
        if seen_row and seen_row[0]:
            raw_seen = json.loads(seen_row[0])
            if isinstance(raw_seen, list):
                kept_peeks = [k for k in raw_seen if span_key_filepath(str(k)) not in dirty_files]
                if len(kept_peeks) != len(raw_seen):
                    conn.execute(
                        "INSERT OR REPLACE INTO meta(key, value) VALUES ('seen_auto_peeks', ?)",
                        (json.dumps(kept_peeks),),
                    )
    for tbl in ("seen_peeks", "repo_seen_peeks"):
        with contextlib.suppress(sqlite3.Error):
            has_tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (tbl,)
            ).fetchone()
            if not has_tbl:
                continue
            cols = {str(r[1]) for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
            if "filepath" in cols:
                for rel in dirty_files:
                    conn.execute(f"DELETE FROM {tbl} WHERE filepath = ?", (rel,))
            elif "span_key" in cols:
                for rel in dirty_files:
                    conn.execute(
                        f"DELETE FROM {tbl} WHERE span_key = ? OR substr(span_key, 1, length(?) + 1) = ? || ':'",
                        (rel, rel, rel),
                    )


def ensure_indexed(conn: sqlite3.Connection, repo_root: Path, force: bool = False) -> tuple[int, int]:
    """Incrementally index new/modified `.py` files by `(mtime_ns, size)` and maintain FTS5 (`ARCH-SW-05`)."""
    fts_on = _has_fts5(conn)
    schema_ver = conn.execute("SELECT value FROM main.meta WHERE key='schema_v7'").fetchone()
    fmt_ver = conn.execute("SELECT value FROM main.meta WHERE key='index_format_v'").fetchone()
    needs_reset = bool(
        force or not schema_ver or not fmt_ver or str(fmt_ver[0]) != _INDEX_FORMAT_VERSION
    )

    existing = (
        {}
        if needs_reset
        else {
            r[0]: (int(r[1]), int(r[2]))
            for r in conn.execute("SELECT filepath, mtime_ns, size FROM files").fetchall()
        }
    )
    prev_deferred: list[str] = []
    if not needs_reset:
        with contextlib.suppress(sqlite3.Error, ValueError, TypeError):
            def_row = conn.execute("SELECT value FROM meta WHERE key='deferred_call_files'").fetchone()
            if def_row and def_row[0]:
                loaded_def = json.loads(def_row[0])
                if isinstance(loaded_def, list):
                    prev_deferred = [str(x) for x in loaded_def if isinstance(x, str)]

    root_resolved = Path(repo_root).resolve()
    disk_files: dict[str, tuple[Path, int, int]] = {}
    for root_str, dirs, files in os.walk(root_resolved):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        for fname in files:
            if not fname.endswith(".py"):
                continue
            fpath = Path(root_str) / fname
            try:
                fpath_res = fpath.resolve()
                if not fpath_res.is_relative_to(root_resolved) or not fpath_res.is_file():
                    continue
                st = fpath_res.stat()
                if st.st_size > 1_200_000:
                    continue
                rel = fpath_res.relative_to(root_resolved).as_posix()
                db_rel = sqlite_safe_text(rel)
                disk_files[db_rel] = (fpath_res, st.st_mtime_ns, st.st_size)
            except (OSError, ValueError):
                continue

    removed = [] if needs_reset else [rel for rel in existing if rel not in disk_files]
    changed = [
        rel
        for rel, (_fp, mtime_ns, sz) in disk_files.items()
        if needs_reset or existing.get(rel) != (mtime_ns, sz)
    ]

    is_mega_repo = len(changed) > 120
    changed_set = set(changed)
    if not is_mega_repo and prev_deferred:
        eligible_deferred = [r for r in prev_deferred if r in disk_files and r not in changed_set]
        deferred_batch = eligible_deferred[:20]
        remaining_deferred = eligible_deferred[20:]
    else:
        deferred_batch = []
        remaining_deferred = [] if needs_reset else [r for r in prev_deferred if r in disk_files and r not in changed_set]

    # Parse all changed and deferred files BEFORE opening any SQLite write lock
    new_syms: list[tuple[str, int, int, str, str, str, int, int, int, str]] = []
    new_calls: list[tuple[str, str, int, str]] = []
    new_files: list[tuple[str, int, int]] = []
    parsed_changed: list[str] = []
    newly_deferred: list[str] = []
    for rel in changed:
        fpath, mtime_ns, sz = disk_files[rel]
        do_calls = (not is_mega_repo) or (sz <= 80_000)
        ok_read, s_rows, c_rows = _parse_file_index_rows_checked(fpath, rel, collect_calls=do_calls)
        if not ok_read:
            continue
        parsed_changed.append(rel)
        new_syms.extend(s_rows)
        new_calls.extend(c_rows)
        new_files.append((rel, mtime_ns, sz))
        if not do_calls:
            newly_deferred.append(rel)

    deferred_calls_rows: list[tuple[str, str, int, str]] = []
    completed_deferred: list[str] = []
    for rel in deferred_batch:
        fpath, _mtime_ns, _sz = disk_files[rel]
        ok_read, _s_rows, c_rows = _parse_file_index_rows_checked(fpath, rel, collect_calls=True)
        if ok_read:
            completed_deferred.append(rel)
            deferred_calls_rows.extend(c_rows)
        else:
            remaining_deferred.append(rel)

    final_deferred = list(dict.fromkeys(remaining_deferred + newly_deferred))
    deferred_changed = final_deferred != prev_deferred
    dirty_db = bool(needs_reset or removed or parsed_changed or completed_deferred or deferred_changed)

    was_in_tx = conn.in_transaction
    sp_name = "symwal_ensure_indexed_sp"
    try:
        if was_in_tx:
            conn.execute(f"SAVEPOINT {sp_name}")
        if needs_reset:
            conn.execute("DELETE FROM files")
            conn.execute("DELETE FROM symbols")
            conn.execute("DELETE FROM calls")
            if fts_on:
                conn.execute("DELETE FROM symbols_fts")
            conn.execute("INSERT OR REPLACE INTO main.meta(key, value) VALUES ('schema_v7', '1')")
            conn.execute(
                "INSERT OR REPLACE INTO main.meta(key, value) VALUES ('index_format_v', ?)",
                (_INDEX_FORMAT_VERSION,),
            )
        if removed or parsed_changed:
            dirty_list = removed + parsed_changed
            _invalidate_stale_seen_peeks(conn, set(dirty_list))
            if not needs_reset:
                for rel in dirty_list:
                    conn.execute("DELETE FROM files WHERE filepath = ?", (rel,))
                    conn.execute("DELETE FROM symbols WHERE filepath = ?", (rel,))
                    conn.execute("DELETE FROM calls WHERE caller_file = ?", (rel,))
                    if fts_on:
                        conn.execute("DELETE FROM symbols_fts WHERE filepath = ?", (rel,))
        elif needs_reset:
            _invalidate_stale_seen_peeks(conn, set(disk_files.keys()))

        # Backfill any previously unindexed untouched symbols BEFORE inserting incremental dirty rows
        rebuilt_fts = False if needs_reset else _rebuild_symbols_fts_if_needed(conn)

        if new_files:
            conn.executemany("INSERT INTO files(filepath, mtime_ns, size) VALUES (?, ?, ?)", new_files)
        if new_syms:
            conn.executemany(
                "INSERT INTO symbols(filepath, is_test, is_overload, kind, qualname, tokens, start_line, code_start_line, end_line, signature) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                new_syms,
            )
        if new_calls:
            conn.executemany(
                "INSERT INTO calls(caller_file, caller_qual, caller_line, callee_name) VALUES (?, ?, ?, ?)",
                new_calls,
            )
        if completed_deferred:
            for rel in completed_deferred:
                conn.execute("DELETE FROM calls WHERE caller_file = ?", (rel,))
            if deferred_calls_rows:
                conn.executemany(
                    "INSERT INTO calls(caller_file, caller_qual, caller_line, callee_name) VALUES (?, ?, ?, ?)",
                    deferred_calls_rows,
                )
        if fts_on and parsed_changed:
            for ch_idx in range(0, len(parsed_changed), 500):
                ch_slice = parsed_changed[ch_idx : ch_idx + 500]
                ph = ",".join("?" for _ in ch_slice)
                inserted = conn.execute(
                    f"SELECT id, filepath, qualname, tokens, signature FROM symbols WHERE filepath IN ({ph})",
                    ch_slice,
                ).fetchall()
                if inserted:
                    conn.executemany(
                        "INSERT INTO symbols_fts(sym_id, filepath, qualname, tokens, signature) VALUES (?, ?, ?, ?, ?)",
                        [(str(r[0]), r[1], r[2], r[3], r[4]) for r in inserted],
                    )
        if needs_reset or deferred_changed:
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('deferred_call_files', ?)",
                (json.dumps(final_deferred),),
            )
        if was_in_tx:
            conn.execute(f"RELEASE SAVEPOINT {sp_name}")
        elif dirty_db or rebuilt_fts or conn.in_transaction:
            conn.commit()
    except BaseException:
        if was_in_tx:
            with contextlib.suppress(sqlite3.Error):
                conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
                conn.execute(f"RELEASE SAVEPOINT {sp_name}")
        elif conn.in_transaction:
            with contextlib.suppress(sqlite3.Error):
                conn.rollback()
        raise

    n_syms = int(conn.execute("SELECT COUNT(*) FROM symbols").fetchone()[0])
    n_calls = int(conn.execute("SELECT COUNT(*) FROM calls").fetchone()[0])
    return n_syms, n_calls


_JS_TYPE_EXPECT_PREV: frozenset[str] = frozenset({":", "|", "&", "<", ",", "(", "[", "=>", "?"})


def _find_js_body_end_line(lines: list[str], s_ln: int, max_end: int) -> int:
    """Find the closing line of a JS/TS declaration's balanced `{ ... }` body (params, TS types, strings & comments aware)."""
    in_block_comment = False
    in_str: str | None = None
    depth = 0
    saw_open = False
    paren_depth = 0
    type_brace_depth = 0
    angle_depth = 0
    bracket_depth = 0
    in_type_annot = False
    saw_arrow = False
    is_var_decl = bool(re.match(r"^\s*(?:export\s+)?(?:const|let|var)\s+", lines[s_ln - 1]))
    saw_assign = not is_var_decl
    prev_tok = ""
    for lno in range(s_ln, max_end + 1):
        line = lines[lno - 1]
        i = 0
        n = len(line)
        while i < n:
            ch = line[i]
            nxt = line[i + 1] if i + 1 < n else ""
            if in_block_comment:
                if ch == "*" and nxt == "/":
                    in_block_comment = False
                    i += 2
                    continue
                i += 1
                continue
            if in_str is not None:
                if ch == "\\":
                    i += 2
                    continue
                if ch == in_str:
                    in_str = None
                    if not saw_open:
                        prev_tok = ch
                i += 1
                continue
            if ch == "/" and nxt == "/":
                break
            if ch == "/" and nxt == "*":
                in_block_comment = True
                i += 2
                continue
            if ch in ("'", '"', "`"):
                in_str = ch
                i += 1
                continue

            if saw_open:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return lno
                i += 1
                continue

            # Pre-body scan: skip parameter lists `(...)`, generic `<...>`, and TS type annotations `: { ... }`
            if ch == "(":
                paren_depth += 1
                prev_tok = "("
                i += 1
                continue
            if ch == ")":
                paren_depth = max(0, paren_depth - 1)
                prev_tok = ")"
                i += 1
                continue
            if paren_depth > 0:
                i += 1
                continue

            if ch == "=" and nxt == ">":
                if type_brace_depth == 0 and angle_depth == 0 and bracket_depth == 0 and saw_assign:
                    in_type_annot = False
                    saw_arrow = True
                prev_tok = "=>"
                i += 2
                continue

            if not saw_arrow:
                if ch == "<":
                    angle_depth += 1
                    prev_tok = "<"
                    i += 1
                    continue
                if ch == ">" and angle_depth > 0:
                    angle_depth -= 1
                    prev_tok = ">"
                    i += 1
                    continue
                if ch == "[":
                    bracket_depth += 1
                    prev_tok = "["
                    i += 1
                    continue
                if ch == "]" and bracket_depth > 0:
                    bracket_depth -= 1
                    prev_tok = "]"
                    i += 1
                    continue
                if (
                    ch == "="
                    and nxt != "="
                    and prev_tok not in ("=", "!", "<", ">")
                    and type_brace_depth == 0
                    and angle_depth == 0
                    and bracket_depth == 0
                ):
                    saw_assign = True
                    in_type_annot = False
                    prev_tok = "="
                    i += 1
                    continue
                if ch == ":" and type_brace_depth == 0 and angle_depth == 0 and bracket_depth == 0:
                    in_type_annot = True
                    prev_tok = ":"
                    i += 1
                    continue

            if ch == "{":
                if (
                    type_brace_depth > 0
                    or angle_depth > 0
                    or bracket_depth > 0
                    or (in_type_annot and prev_tok in _JS_TYPE_EXPECT_PREV)
                ):
                    type_brace_depth += 1
                    prev_tok = "{"
                else:
                    in_type_annot = False
                    depth = 1
                    saw_open = True
                i += 1
                continue
            if ch == "}":
                if type_brace_depth > 0:
                    type_brace_depth -= 1
                    prev_tok = "}"
                i += 1
                continue
            if (
                ch == ";"
                and type_brace_depth == 0
                and angle_depth == 0
                and bracket_depth == 0
            ):
                return lno
            if not ch.isspace():
                prev_tok = ch
            i += 1
        # Reset single/double quoted strings at EOL (template literals may span lines)
        if in_str in ("'", '"'):
            in_str = None
        if (
            not saw_open
            and paren_depth == 0
            and type_brace_depth == 0
            and angle_depth == 0
            and bracket_depth == 0
            and saw_arrow
            and lno == s_ln
        ):
            stripped = line.rstrip()
            if "=>" in stripped and not stripped.endswith(("=>", "(", ",", "?", ":", "+", "&&", "||", "{")):
                return lno
    return max_end


def _parse_js_ts_index_rows_checked(
    fpath: Path, rel: str
) -> tuple[bool, list[tuple[str, int, int, str, str, str, int, int, int, str]], list[tuple[str, str, int, str]]]:
    """Lightweight deterministic declaration + call-edge scanner for JS/TS modules."""
    sym_rows: list[tuple[str, int, int, str, str, str, int, int, int, str]] = []
    call_rows: list[tuple[str, str, int, str]] = []
    try:
        lines = _split_physical_lines(fpath.read_bytes().decode("utf-8", errors="replace"))
    except OSError:
        return False, sym_rows, call_rows

    is_test = int(_is_test_filepath(rel))

    decls: list[tuple[int, str, str, str]] = []
    for idx, line in enumerate(lines, 1):
        if len(line) > 2000:
            continue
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
        max_bound = max(s_ln, min(total_lines, next_start, s_ln + 160))
        e_ln = _find_js_body_end_line(lines, s_ln, max_bound)
        toks = split_identifier_tokens(f"{rel} {name}")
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

    return True, sym_rows, call_rows


def _parse_js_ts_index_rows(
    fpath: Path, rel: str
) -> tuple[list[tuple[str, int, int, str, str, str, int, int, int, str]], list[tuple[str, str, int, str]]]:
    _ok, sym_rows, call_rows = _parse_js_ts_index_rows_checked(fpath, rel)
    return sym_rows, call_rows


def _ensure_symwal_repo_indexed(
    repo_conn: sqlite3.Connection, repo_root: Path, force: bool = False
) -> tuple[int, int, int]:
    """Incrementally index both `.py` (full AST) and `.js/.ts` (declarations + call edges) by `(mtime_ns, size)`."""
    fmt_ver = None
    with contextlib.suppress(sqlite3.Error):
        fmt_ver = repo_conn.execute("SELECT value FROM main.meta WHERE key='index_format_v'").fetchone()
    needs_reset = bool(force or not fmt_ver or str(fmt_ver[0]) != _INDEX_FORMAT_VERSION)
    existing = {
        r[0]: (int(r[1]), int(r[2]))
        for r in repo_conn.execute("SELECT filepath, mtime_ns, size FROM files").fetchall()
    }
    root_resolved = Path(repo_root).resolve()
    root_str = str(root_resolved)
    root_prefix = root_str + ("" if root_str.endswith(os.sep) else os.sep)
    index_exts = (".py", *_JS_EXTS)
    disk_files: dict[str, tuple[int, int, str]] = {}
    for cur_dir, dirs, files in os.walk(root_resolved, followlinks=False):
        root_path = Path(cur_dir)
        dirs[:] = sorted(d for d in dirs if not _is_excluded_subdir(root_path, d))
        rel_dir = "" if cur_dir == root_str else cur_dir[len(root_prefix):].replace(os.sep, "/")
        for fn in sorted(files):
            if fn.endswith(index_exts):
                fpath_str = os.path.join(cur_dir, fn)
                try:
                    lst = os.lstat(fpath_str)
                    if stat.S_ISLNK(lst.st_mode):
                        real_str = os.path.realpath(fpath_str)
                        if not (real_str == root_str or real_str.startswith(root_prefix)):
                            continue
                        st = os.stat(real_str)
                        target_str = real_str
                    else:
                        st = lst
                        target_str = fpath_str
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode) or st.st_size > 1_200_000:
                    continue
                rel = f"{rel_dir}/{fn}" if rel_dir else fn
                db_rel = sqlite_safe_text(rel)
                disk_files[db_rel] = (st.st_mtime_ns, st.st_size, target_str)

    removed = set(existing) - set(disk_files)
    changed = [
        rel
        for rel, (m_ns, sz, _p) in disk_files.items()
        if needs_reset or existing.get(rel) != (m_ns, sz)
    ]

    # Parse all changed files BEFORE opening any SQLite write lock
    new_syms: list[tuple[str, int, int, str, str, str, int, int, int, str]] = []
    new_calls: list[tuple[str, str, int, str]] = []
    new_files: list[tuple[str, int, int]] = []
    parsed_changed: list[str] = []
    for rel in changed:
        m_ns, sz, target_str = disk_files[rel]
        fpath = Path(target_str)
        if rel.endswith(".py"):
            ok_read, sym_rows, call_rows = _parse_file_index_rows_checked(fpath, rel)
        else:
            ok_read, sym_rows, call_rows = _parse_js_ts_index_rows_checked(fpath, rel)
        if not ok_read:
            continue
        parsed_changed.append(rel)
        new_syms.extend(sym_rows)
        new_calls.extend(call_rows)
        new_files.append((rel, m_ns, sz))

    has_fts = _has_fts5(repo_conn)
    dirty_db = bool(needs_reset or removed or parsed_changed)
    was_in_tx = repo_conn.in_transaction
    sp_name = "symwal_repo_idx_sp"
    try:
        if was_in_tx:
            repo_conn.execute(f"SAVEPOINT {sp_name}")
        if needs_reset:
            if has_fts:
                repo_conn.execute("DELETE FROM symbols_fts")
            repo_conn.execute("DELETE FROM symbols")
            repo_conn.execute("DELETE FROM calls")
            repo_conn.execute("DELETE FROM files")
            with contextlib.suppress(sqlite3.Error):
                repo_conn.execute(
                    "INSERT OR REPLACE INTO main.meta(key, value) VALUES ('index_format_v', ?)",
                    (_INDEX_FORMAT_VERSION,),
                )
            _invalidate_stale_seen_peeks(repo_conn, set(existing) | set(parsed_changed))
        elif removed or parsed_changed:
            dirty_all = list(removed) + parsed_changed
            _invalidate_stale_seen_peeks(repo_conn, set(dirty_all))
            for rel in dirty_all:
                if has_fts:
                    repo_conn.execute("DELETE FROM symbols_fts WHERE filepath = ?", (rel,))
                repo_conn.execute("DELETE FROM symbols WHERE filepath = ?", (rel,))
                repo_conn.execute("DELETE FROM calls WHERE caller_file = ?", (rel,))
                if rel in removed:
                    repo_conn.execute("DELETE FROM files WHERE filepath = ?", (rel,))

        # Backfill any previously unindexed untouched symbols BEFORE inserting incremental dirty rows
        rebuilt_fts = False if needs_reset else _rebuild_symbols_fts_if_needed(repo_conn)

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
        if has_fts and parsed_changed:
            for i in range(0, len(parsed_changed), 500):
                chunk = parsed_changed[i : i + 500]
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
        if was_in_tx:
            repo_conn.execute(f"RELEASE SAVEPOINT {sp_name}")
        elif dirty_db or rebuilt_fts or repo_conn.in_transaction:
            repo_conn.commit()
    except BaseException:
        if was_in_tx:
            with contextlib.suppress(sqlite3.Error):
                repo_conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
                repo_conn.execute(f"RELEASE SAVEPOINT {sp_name}")
        elif repo_conn.in_transaction:
            with contextlib.suppress(sqlite3.Error):
                repo_conn.rollback()
        raise

    n_syms = int(repo_conn.execute("SELECT COUNT(*) FROM symbols").fetchone()[0])
    n_calls = int(repo_conn.execute("SELECT COUNT(*) FROM calls").fetchone()[0])
    return n_syms, n_calls, len(parsed_changed)
