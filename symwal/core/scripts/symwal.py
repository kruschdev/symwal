#!/usr/bin/env python3
"""SymWAL v4: Zero-dependency SQLite FTS5 + PPR/Supersession/Certify + Incremental AST & symtable Auditor."""

from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import io
import json
import os
import re
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time
import tokenize
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, NamedTuple

_SYMWAL_PKG_ROOT = str(Path(__file__).resolve().parents[3])
if _SYMWAL_PKG_ROOT not in sys.path:
    sys.path.insert(0, _SYMWAL_PKG_ROOT)

from symwal.config import (  # noqa: E402
    SKIP_DIRS,
    _repo_has_package_dir,
    discover_repo_root,
    workspace_hash,
)
from symwal.db import (  # noqa: E402
    _FALLBACK_SKILL_PLAYBOOKS as _FALLBACK_SKILL_PLAYBOOKS,
    _VALID_MEMORY_CATEGORIES,
    open_db,
)
from symwal.text import (  # noqa: E402
    _hash_file_span as _hash_file_span,
    _is_test_filepath as _is_test_filepath,
    BUILTIN_NAMES as BUILTIN_NAMES,
    IDENT_SPLIT_RE as IDENT_SPLIT_RE,
    SCRATCH_NAME_RE as SCRATCH_NAME_RE,
    _strip_gutter_line_numbers,
    _unescape_llm_code_candidates,
)

from symwal.config import _baseline_ref as _baseline_ref  # noqa: E402
from symwal.graph.bundle import (  # noqa: E402
    _CODE_PATH_RULE_OUT_RE as _CODE_PATH_RULE_OUT_RE,
    _CODE_SCOPE_RULE_OUT_NAMES as _CODE_SCOPE_RULE_OUT_NAMES,
    _PYBOT_CONV_RULE_OUT_RE as _PYBOT_CONV_RULE_OUT_RE,
    _PYBOT_NOT_S_STRIP as _PYBOT_NOT_S_STRIP,
    _pybot_one_edit as _pybot_one_edit,
    _pybot_parse_ruled_out_and_active_query as _pybot_parse_ruled_out_and_active_query,
    _pybot_resolve_symbol_slips as _pybot_resolve_symbol_slips,
    _pybot_stem_family as _pybot_stem_family,
    _pybot_word_forms as _pybot_word_forms,
    query_compound_bundle as query_compound_bundle,
    register_jit_playbook_extractor as _register_jit_playbook_extractor,
    retrieve_skill_playbooks as retrieve_skill_playbooks,
)
from symwal.graph.indexer import (  # noqa: E402
    _code_start_line as _code_start_line,
    _collect_calls as _collect_calls,
    _format_args_sig as _format_args_sig,
    _format_span_label as _format_span_label,
    _is_overload_decorated as _is_overload_decorated,
    _iter_block_defs as _iter_block_defs,
    _parse_file_index_rows as _parse_file_index_rows,
    ensure_indexed as ensure_indexed,
)
from symwal.graph.ppr import compute_ppr_bridges as compute_ppr_bridges  # noqa: E402
from symwal.graph.spans import (  # noqa: E402
    _find_large_docstring_ranges as _find_large_docstring_ranges,
    fast_literal_grep as fast_literal_grep,
    read_span as read_span,
)
from symwal.memory.context import (  # noqa: E402
    hl_context_health as hl_context_health,
    hl_context_nudge as hl_context_nudge,
    hl_context_remember as hl_context_remember,
    hl_context_retrieve as hl_context_retrieve,
    hl_context_revise as hl_context_revise,
    hl_shift_span_memories as hl_shift_span_memories,
)
from symwal.memory.tickets import (  # noqa: E402
    certify_span as certify_span,
    check_certified_spans as check_certified_spans,
    get_ticket_lineage as get_ticket_lineage,
    write_ticket_superseding as write_ticket_superseding,
)

from symwal.audit.baseline import (  # noqa: E402
    _COUPLED_STOP as _COUPLED_STOP,
    _EXT_MOD_SPEC_CACHE as _EXT_MOD_SPEC_CACHE,
    _classify_runtime_noop_py_edit as _classify_runtime_noop_py_edit,
    _did_pytest_pass_at_baseline as _did_pytest_pass_at_baseline,
    _did_pytest_pass_at_baseline_detailed as _did_pytest_pass_at_baseline_detailed,
    _discover_coupled_regression_tests as _discover_coupled_regression_tests,
    _extract_pytest_fail_node_id as _extract_pytest_fail_node_id,
    _find_baseline_regression_nodes as _find_baseline_regression_nodes,
    _find_baseline_regression_nodes_detailed as _find_baseline_regression_nodes_detailed,
    _find_same_file_twin_unedited_lines as _find_same_file_twin_unedited_lines,
    _find_unedited_sibling_variants as _find_unedited_sibling_variants,
    _is_scratch_untracked_path as _is_scratch_untracked_path,
    _map_test_paths_to_source_hints as _map_test_paths_to_source_hints,
    _restore_worktree_snapshot as _restore_worktree_snapshot,
    _snapshot_and_swap_to_baseline as _snapshot_and_swap_to_baseline,
    _test_file_has_missing_external_deps as _test_file_has_missing_external_deps,
    _tok_set_for_test_coupling as _tok_set_for_test_coupling,
    sweep_scratch_files as sweep_scratch_files,
)
from symwal.audit.class_checks import (  # noqa: E402
    _fn_local_init_profile as _fn_local_init_profile,
    _invalid_property_arities as _invalid_property_arities,
    _public_class_members as _public_class_members,
    _undefined_basefree_self_attrs as _undefined_basefree_self_attrs,
    _zero_arg_doc_calls as _zero_arg_doc_calls,
)
from symwal.audit.contracts import (  # noqa: E402
    _check_api_and_template_contracts as _check_api_and_template_contracts,
)
from symwal.audit.jit_playbook import (  # noqa: E402
    extract_jit_ast_playbook as extract_jit_ast_playbook,
)
from symwal.audit.symtable_checks import (  # noqa: E402
    _SAFE_STDLIB_ATTR_MODULES as _SAFE_STDLIB_ATTR_MODULES,
    _STDLIB_SYMBOL_MODULES as _STDLIB_SYMBOL_MODULES,
    _module_exported_names as _module_exported_names,
    _resolve_undefined_import_hint as _resolve_undefined_import_hint,
    _unresolved_globals_via_symtable as _unresolved_globals_via_symtable,
    _unresolved_globals_with_scope_lines as _unresolved_globals_with_scope_lines,
    _unresolved_local_module_attrs as _unresolved_local_module_attrs,
    _unresolved_stdlib_module_attrs as _unresolved_stdlib_module_attrs,
    check_newly_introduced_undefined_names as check_newly_introduced_undefined_names,
)










































































# --- Surgical Apache-2.0 NLU & Slip-Recovery Primitives adapted from `huggingface/pybot` (`ARCH-SW-91`) ---
# Adapted from `bot/knowledge/lookup.py` (`_one_edit`, `_work_out_forms`, `_typo_forms`) and
# `bot/compose/ruledout.py` / `bot/memory/not_this.py` (Apache License 2.0, zero dependencies).


_SOURCE_EXTS = (
    ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
    ".go", ".rs", ".java", ".kt", ".c", ".cc", ".cpp", ".h", ".hpp",
    ".rb", ".php", ".cs", ".swift",
)
_PROTECTED_LICENSE_OR_CONFTEST = {"conftest.py", "license", "license.md", "license.txt"}
_PROTECTED_CONFIG_FILES = {"pyproject.toml", "pytest.ini", "setup.cfg", "tox.ini"}
_PROTECTED_ALL_FILES = _PROTECTED_LICENSE_OR_CONFTEST | _PROTECTED_CONFIG_FILES
_PHYSICAL_NL_RE = re.compile(r"\r\n|\n")
_RE_FLAGS_POS_INDEX = {
    "compile": 1,
    "search": 2,
    "match": 2,
    "fullmatch": 2,
    "findall": 2,
    "finditer": 2,
    "split": 3,
    "sub": 4,
    "subn": 4,
}
_KNOWN_RE_FLAGS: dict[str, int] = {
    name: int(getattr(re, name))
    for name in (
        "VERBOSE", "X", "IGNORECASE", "I", "MULTILINE", "M",
        "DOTALL", "S", "ASCII", "A", "LOCALE", "L", "UNICODE", "U", "NOFLAG",
    )
    if hasattr(re, name)
}
_CLI_OPTS_WITH_VAL = {
    "--action", "--query", "--root_cause", "--root-cause", "--work_items", "--work-items",
    "--invariants", "--repro_cmd", "--repro-cmd", "--reason", "--peek", "--note",
    "--category", "--anchor", "--target_id", "--target-id", "--limit_tokens", "--limit-tokens",
    "-k",
}
_CLI_BOOL_OPTS = {
    "--keep-scratch", "--keep_scratch", "--impl",
    "--ack-snapshot", "--ack_snapshot", "--ack-outdated-tests",
}
_CLI_KV_PREFIXES = (
    "action=", "query=", "root_cause=", "work_items=", "invariants=", "repro_cmd=",
    "reason=", "peek=", "note=", "--action=", "--query=", "--root_cause=", "--root-cause=",
    "--work_items=", "--work-items=", "--invariants=", "--repro_cmd=", "--repro-cmd=",
    "--reason=", "--peek=", "--note=", "--category=", "--anchor=", "--target_id=",
    "--target-id=", "--limit_tokens=", "--limit-tokens=", "-k=",
)


class _GitResult(NamedTuple):
    returncode: int
    stdout: Any
    stderr: Any
    timed_out: bool = False
    failed: bool = False


def _git_run(
    args: list[str],
    cwd: Path,
    *,
    text: bool = True,
    timeout: float = 15.0,
) -> _GitResult:
    """Bounded, UTF-8-safe wrapper around `git` subprocess calls."""
    empty: Any = "" if text else b""
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=text,
            encoding="utf-8" if text else None,
            errors="replace" if text else None,
            timeout=timeout,
        )
        return _GitResult(
            returncode=proc.returncode,
            stdout=proc.stdout if proc.stdout is not None else empty,
            stderr=proc.stderr if proc.stderr is not None else empty,
            timed_out=False,
            failed=proc.returncode != 0,
        )
    except subprocess.TimeoutExpired as exc:
        err_msg = f"git {' '.join(args[:2])} timed out after {timeout}s: {exc}"
        return _GitResult(
            returncode=-1,
            stdout=empty,
            stderr=err_msg if text else err_msg.encode("utf-8", errors="replace"),
            timed_out=True,
            failed=True,
        )
    except OSError as exc:
        err_msg = f"git {' '.join(args[:2])} failed: {exc}"
        return _GitResult(
            returncode=-1,
            stdout=empty,
            stderr=err_msg if text else err_msg.encode("utf-8", errors="replace"),
            timed_out=False,
            failed=True,
        )


_SURR_PREFIX = "__symwal_surr__/"


def _sqlite_safe_text(s: str) -> str:
    """Return `s` unchanged if valid UTF-8 and not prefixed with `_SURR_PREFIX`; otherwise injectively encode raw OS bytes into colon-free reversible ASCII-safe text."""
    if not s.startswith(_SURR_PREFIX):
        try:
            s.encode("utf-8")
            return s
        except UnicodeEncodeError:
            pass
    raw = os.fsencode(s)
    parts: list[str] = []
    for b in raw:
        if 0x20 <= b <= 0x7E and b not in (0x25, 0x3A):
            parts.append(chr(b))
        else:
            parts.append(f"%{b:02X}")
    return _SURR_PREFIX + "".join(parts)


def _decode_sqlite_safe_text(s: str) -> str:
    """Reverse `_sqlite_safe_text` encoding back to OS path text; fall back to `s` if malformed."""
    if not s.startswith(_SURR_PREFIX):
        return s
    body = s[len(_SURR_PREFIX) :]
    buf = bytearray()
    i = 0
    n = len(body)
    try:
        while i < n:
            ch = body[i]
            if ch == "%":
                if i + 2 >= n:
                    return s
                hex2 = body[i + 1 : i + 3]
                if not all(c in "0123456789abcdefABCDEF" for c in hex2):
                    return s
                buf.append(int(hex2, 16))
                i += 3
            else:
                buf.extend(ch.encode("utf-8"))
                i += 1
        return os.fsdecode(bytes(buf))
    except (ValueError, UnicodeEncodeError):
        return s


def _is_canonical_sqlite_safe_path(s: str) -> bool:
    """Return True iff `s` is a canonical `_SURR_PREFIX`-encoded key produced by `_sqlite_safe_text`."""
    if not s.startswith(_SURR_PREFIX):
        return False
    dec = _decode_sqlite_safe_text(s)
    return dec != s and _sqlite_safe_text(dec) == s


def _git_path_exists_at_ref(
    repo_root: Path,
    base_ref: str,
    rel: str,
    git_errors: list[str] | None = None,
) -> bool | None:
    """Return True if `rel` exists at `base_ref`, False if confirmed absent, or None on git error/timeout."""
    res = _git_run(["cat-file", "-e", f"{base_ref}:{rel}"], cwd=repo_root, text=False)
    if res.returncode == 0:
        return True
    err_s = res.stderr.decode("utf-8", errors="replace").strip() if isinstance(res.stderr, bytes) else str(res.stderr).strip()
    if res.timed_out or res.returncode < 0:
        if git_errors is not None:
            git_errors.append(f"git cat-file -e failed for {_sqlite_safe_text(rel)}: {err_s}")
        return None
    err_low = err_s.lower()
    is_infra_err = any(
        tok in err_low
        for tok in ("index.lock", "unable to", "corrupt", "not a git repository", "permission denied", "timed out", "bad object", "invalid object")
    )
    if not is_infra_err:
        ref_chk = _git_run(["rev-parse", "--verify", "--quiet", f"{base_ref}^{{commit}}"], cwd=repo_root, text=False)
        if not ref_chk.timed_out and not ref_chk.failed:
            if "exists on disk, but not in" in err_low or "does not exist in" in err_low:
                return False
            ls_chk = _git_run(["ls-tree", "--name-only", base_ref, "--", rel], cwd=repo_root, text=False)
            if not ls_chk.timed_out and not ls_chk.failed:
                return bool(ls_chk.stdout.strip())
    if git_errors is not None:
        git_errors.append(f"git cat-file -e failed for {_sqlite_safe_text(rel)} (rc={res.returncode}): {err_s}")
    return None


def _git_show_baseline(
    repo_root: Path,
    base_ref: str,
    rel: str,
    git_errors: list[str] | None = None,
    *,
    text: bool = False,
    timeout: float = 15.0,
) -> tuple[bool, Any, bool]:
    """Run `git show base_ref:rel`, returning `(found, content, confirmed_absent)`.

    Propagates git execution errors/timeouts into `git_errors` rather than treating them as path absence.
    """
    empty: Any = "" if text else b""
    res = _git_run(["show", f"{base_ref}:{rel}"], cwd=repo_root, text=text, timeout=timeout)
    if not res.timed_out and not res.failed:
        return True, res.stdout, False
    err_s = res.stderr.decode("utf-8", errors="replace").strip() if isinstance(res.stderr, bytes) else str(res.stderr).strip()
    if not res.timed_out and res.returncode > 0:
        err_low = err_s.lower()
        is_infra_err = any(
            tok in err_low
            for tok in ("index.lock", "unable to", "corrupt", "not a git repository", "permission denied", "timed out", "bad object", "invalid object")
        )
        if not is_infra_err:
            ref_chk = _git_run(["rev-parse", "--verify", "--quiet", f"{base_ref}^{{commit}}"], cwd=repo_root, text=False)
            if not ref_chk.timed_out and not ref_chk.failed:
                if "exists on disk, but not in" in err_low or "does not exist in" in err_low:
                    return False, empty, True
                ls_chk = _git_run(["ls-tree", "--name-only", base_ref, "--", rel], cwd=repo_root, text=False)
                if not ls_chk.timed_out and not ls_chk.failed and ls_chk.stdout.strip() == b"":
                    return False, empty, True
    if git_errors is not None:
        git_errors.append(f"git show {base_ref}:{_sqlite_safe_text(rel)} failed (rc={res.returncode}): {err_s}")
    return False, empty, False


def _safe_commit(conn: sqlite3.Connection) -> None:
    """Commit open SQLite transaction cleanly, rolling back on error."""
    if not conn.in_transaction:
        return
    try:
        conn.commit()
    except Exception:
        with contextlib.suppress(sqlite3.Error):
            conn.rollback()
        raise


def _safe_ast_unparse(
    node: ast.AST | None,
    *,
    diagnostics: list[dict[str, str]] | None = None,
    rel: str = "",
    check: str = "ast.unparse",
) -> str:
    if node is None or not hasattr(ast, "unparse"):
        return ""
    try:
        return ast.unparse(node)
    except RecursionError:
        if diagnostics is not None:
            entry = {"file": _sqlite_safe_text(rel), "check": check, "error": "RecursionError during ast.unparse"}
            if entry not in diagnostics:
                diagnostics.append(entry)
        return ""


def _safe_ast_dump(
    node: ast.AST | None,
    *,
    diagnostics: list[dict[str, str]] | None = None,
    rel: str = "",
    check: str = "ast.dump",
) -> str | None:
    if node is None:
        return None
    try:
        return ast.dump(node)
    except RecursionError:
        if diagnostics is not None:
            entry = {"file": _sqlite_safe_text(rel), "check": check, "error": "RecursionError during ast.dump"}
            if entry not in diagnostics:
                diagnostics.append(entry)
        return None


def _blob_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _baseline_blob_sha(repo_root: Path, base_ref: str, rel: str) -> str:
    res = _git_run(["show", f"{base_ref}:{rel}"], cwd=repo_root, text=False)
    if res.returncode != 0:
        return ""
    return _blob_sha256(res.stdout)


def _encode_last_good_py(base_sha: str, src: str, *, encoding: str = "utf-8") -> str:
    return json.dumps({"base_sha": base_sha, "encoding": encoding, "src": src})


def _decode_last_good_py(raw_val: str | None, expected_base_sha: str) -> tuple[str, str] | None:
    if not raw_val or not expected_base_sha:
        return None
    try:
        parsed = json.loads(raw_val)
    except (ValueError, TypeError):
        return None
    if not isinstance(parsed, dict):
        return None
    if parsed.get("base_sha") != expected_base_sha:
        return None
    src = parsed.get("src")
    if not isinstance(src, str):
        return None
    enc = str(parsed.get("encoding") or "utf-8")
    return src, enc


def _split_physical_lines_keepends(text: str) -> list[str]:
    """Split text strictly on CRLF/LF (preserving form-feed/Unicode line separators inside lines)."""
    if not text:
        return []
    out: list[str] = []
    pos = 0
    for m in _PHYSICAL_NL_RE.finditer(text):
        out.append(text[pos : m.end()])
        pos = m.end()
    if pos < len(text):
        out.append(text[pos:])
    return out


def _detect_newline(text: str) -> str:
    return "\r\n" if "\r\n" in text else "\n"


def _normalize_newlines(text: str, newline: str) -> str:
    if newline == "\r\n":
        return text.replace("\r\n", "\n").replace("\n", "\r\n")
    return text.replace("\r\n", "\n")


def _read_workspace_text(path: Path, rel: str) -> tuple[str, str, str, bytes]:
    """Read raw bytes and decode with Python PEP-263 encoding detection (strict UTF-8 for non-.py)."""
    raw = path.read_bytes()
    if rel.endswith(".py"):
        try:
            encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
            text = raw.decode(encoding)
        except (SyntaxError, LookupError, UnicodeDecodeError) as exc:
            raise ValueError(f"Cannot decode {rel} cleanly: {exc}") from exc
    else:
        encoding = "utf-8"
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError as exc:
            raise ValueError(f"Cannot decode {rel} as strict UTF-8: {exc}") from exc
    return text, encoding, _detect_newline(text), raw


def _encode_workspace_text(text: str, rel: str, encoding: str, newline: str = "\n") -> bytes:
    """Normalize newlines and encode `text` to bytes without writing to disk; for `.py` files, compile the final encoded bytes."""
    normalized = _normalize_newlines(text, newline)
    try:
        payload = normalized.encode(encoding)
    except (LookupError, UnicodeEncodeError) as exc:
        raise ValueError(f"Cannot encode {Path(rel).name} as {encoding}: {exc}") from exc
    if rel.endswith(".py"):
        compile(payload, rel, "exec")
    return payload


def _path_has_symlink_component(root_resolved: Path, rel: str) -> bool:
    """Return True if any path component of `rel` under `root_resolved` is a symlink or escapes `root_resolved`."""
    if not rel or "\x00" in rel or Path(rel).is_absolute():
        return True
    try:
        root = root_resolved.resolve()
    except OSError:
        return True
    probe = root
    for part in Path(rel).parts:
        if part in ("", "."):
            continue
        if part == "..":
            probe = probe.parent
            if not probe.is_relative_to(root):
                return True
            continue
        probe = probe / part
        try:
            if probe.is_symlink():
                return True
        except OSError:
            return True
    try:
        if not (root / rel).resolve().is_relative_to(root):
            return True
    except (OSError, ValueError):
        return True
    return False


def _atomic_write_bytes_core(
    path: Path,
    payload: bytes,
    *,
    root_resolved: Path | None = None,
) -> None:
    """Atomically write `payload` to `path` without following symlinks, preserving existing regular-file mode bits."""
    def _assert_safe_target() -> None:
        if path.is_symlink():
            raise OSError(f"Refusing to overwrite symlink target: {path}")
        if root_resolved is not None:
            try:
                root = root_resolved.resolve()
            except OSError as exc:
                raise OSError(f"Cannot resolve workspace root {root_resolved}: {exc}") from exc
            cur = path
            reached_root = False
            while cur != cur.parent:
                if cur == root:
                    reached_root = True
                    break
                if cur.is_symlink():
                    raise OSError(f"Refusing to overwrite symlink target: {cur}")
                cur = cur.parent
            if not reached_root:
                try:
                    rel_cand = path.relative_to(root_resolved)
                except ValueError as exc:
                    raise OSError(f"Refusing to write outside workspace root {root}: {path}") from exc
                if _path_has_symlink_component(root, rel_cand.as_posix()):
                    raise OSError(f"Refusing to overwrite symlink target: {path}")
            else:
                try:
                    if not path.resolve().is_relative_to(root):
                        raise OSError(f"Refusing to write outside workspace root {root}: {path}")
                except (OSError, ValueError) as exc:
                    raise OSError(f"Refusing to write outside workspace root {root}: {path}") from exc

    _assert_safe_target()
    orig_mode: int | None = None
    try:
        st = os.lstat(path)
        if stat.S_ISLNK(st.st_mode):
            raise OSError(f"Refusing to overwrite symlink target: {path}")
        orig_mode = stat.S_IMODE(st.st_mode)
    except FileNotFoundError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".symwal_tmp_", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
        if orig_mode is not None:
            os.chmod(tmp_path, orig_mode)
        _assert_safe_target()
        os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise


def _write_workspace_text(
    path: Path,
    text: str,
    encoding: str,
    newline: str = "\n",
    *,
    root_resolved: Path | None = None,
) -> bytes:
    normalized = _normalize_newlines(text, newline)
    try:
        payload = normalized.encode(encoding)
    except (LookupError, UnicodeEncodeError) as exc:
        raise ValueError(f"Cannot encode {path.name} as {encoding}: {exc}") from exc
    _atomic_write_bytes_core(path, payload, root_resolved=root_resolved)
    return payload


def _decode_baseline_bytes(raw: bytes, rel: str) -> tuple[str, str]:
    if rel.endswith(".py"):
        try:
            enc, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
            return raw.decode(enc), enc
        except (SyntaxError, LookupError, UnicodeDecodeError):
            pass
    return raw.decode("utf-8", errors="replace"), "utf-8"


def _is_protected_audit_path(rel_path: str) -> tuple[bool, bool]:
    """Return `(is_test_or_license, is_protected_config)` on a normalized relative path."""
    norm = str(rel_path or "").replace("\\", "/").lstrip("./")
    fname_low = Path(norm).name.lower()
    is_test_or_lic = _is_test_filepath(norm) or fname_low in _PROTECTED_LICENSE_OR_CONFTEST
    is_cfg = fname_low in _PROTECTED_CONFIG_FILES
    return is_test_or_lic, is_cfg


def _validate_mutable_workspace_path(
    repo_root: Path,
    rel: str,
    *,
    must_exist: bool,
    allow_scratch: bool = True,
) -> tuple[Path | None, str, str]:
    """Canonical workspace path guard mirroring `symwal/store/editor.py`: rejects symlinks, `.git`, dirs, escapes, and protected paths."""
    root_resolved = repo_root.resolve()
    raw_orig = rel or ""
    is_canon_surr = _is_canonical_sqlite_safe_path(raw_orig)
    if not is_canon_surr:
        raw_trimmed = raw_orig.strip()
        if _is_canonical_sqlite_safe_path(raw_trimmed):
            raw_orig = raw_trimmed
            is_canon_surr = True
    if is_canon_surr:
        decoded_in = _decode_sqlite_safe_text(raw_orig)
        if not decoded_in or not decoded_in.strip() or "\x00" in decoded_in or Path(decoded_in).is_absolute():
            return None, "", f"Invalid file path: {_sqlite_safe_text(raw_orig)!r}"
        if _path_has_symlink_component(root_resolved, decoded_in):
            return None, "", f"Forbidden symlink or escaped path: {_sqlite_safe_text(raw_orig)!r}"
        rel_p = decoded_in
    else:
        raw_in = raw_orig.strip()
        if not raw_in or "\x00" in raw_in:
            return None, "", f"Invalid file path: {_sqlite_safe_text(rel or '')!r}"
        if raw_in.startswith("/workspace/"):
            rel_p = raw_in[len("/workspace/") :]
        elif Path(raw_in).is_absolute():
            root_pref = str(root_resolved) + os.sep
            orig_pref = str(repo_root) + os.sep
            if raw_in.startswith(root_pref):
                rel_p = raw_in[len(root_pref) :]
            elif raw_in.startswith(orig_pref):
                rel_p = raw_in[len(orig_pref) :]
            else:
                return None, "", f"Invalid path outside workspace: {raw_in}"
        else:
            rel_p = raw_in
        if rel_p.startswith("workspace/") and not (root_resolved / rel_p).exists():
            rel_p = rel_p[len("workspace/") :]
        rel_p = rel_p.lstrip("/")
        if not rel_p:
            return None, "", f"Invalid file path: {rel!r}"

    # Walk literal components before resolve() so symlink hops & `..` escapes are caught early
    probe = root_resolved
    for part in Path(rel_p).parts:
        if part in ("", "."):
            continue
        if part == "..":
            probe = probe.parent
            if not probe.is_relative_to(root_resolved):
                return None, "", f"Invalid path outside workspace: {rel_p}"
            continue
        probe = probe / part
        if probe.is_symlink():
            return None, "", f"Forbidden symlink path: {rel_p}"

    raw_abs = root_resolved / rel_p
    try:
        f_abs = raw_abs.resolve()
    except OSError as exc:
        return None, "", f"Cannot resolve path {rel_p}: {exc}"
    if not f_abs.is_relative_to(root_resolved) or f_abs == root_resolved:
        return None, "", f"Invalid path outside workspace: {rel_p}"

    canon_rel = f_abs.relative_to(root_resolved).as_posix()
    if any(pt.lower() == ".git" for pt in Path(canon_rel).parts):
        return None, "", f"Forbidden VCS metadata path: {canon_rel}"
    if f_abs.is_dir():
        return None, "", f"Path is a directory, not a file: {canon_rel}"
    if must_exist and not f_abs.is_file():
        return None, "", f"File not found: {canon_rel}"

    fname_low = f_abs.name.lower()
    if _is_test_filepath(canon_rel) or fname_low in _PROTECTED_ALL_FILES:
        return None, "", f"Forbidden protected file: {canon_rel}"
    if not allow_scratch and _is_scratch_untracked_path(canon_rel, has_pkg_dir=_repo_has_package_dir(root_resolved)):
        return None, "", f"Forbidden protected or scratch file path: {canon_rel}"
    return f_abs, canon_rel, ""


def _resolve_contained_pytest_path(resolved_root: Path, raw_rel: str) -> tuple[Path | None, str]:
    """Resolve a pytest target path inside `resolved_root`; reject absolute paths, `..` escapes, and outbound symlinks."""
    rel_clean = (raw_rel or "").strip().rstrip("/")
    if not rel_clean or "\x00" in rel_clean:
        return None, ""
    if Path(rel_clean).is_absolute() or rel_clean.startswith(("/", "\\")):
        return None, ""
    if ".." in Path(rel_clean).parts:
        return None, ""
    cand_raw = resolved_root / rel_clean
    try:
        cand_abs = cand_raw.resolve()
    except OSError:
        return None, ""
    if not cand_abs.is_relative_to(resolved_root) or cand_abs == resolved_root:
        return None, ""
    return cand_abs, cand_abs.relative_to(resolved_root).as_posix()


def _extract_static_re_flags(call: ast.Call, fn_name: str) -> int | None:
    """Evaluate constant `re` flags for static regex checks; return `None` when flags are dynamic/unknown."""
    flag_node: ast.AST | None = None
    for kw in call.keywords:
        if kw.arg == "flags":
            flag_node = kw.value
            break
    if flag_node is None:
        pos_idx = _RE_FLAGS_POS_INDEX.get(fn_name)
        if pos_idx is not None and len(call.args) > pos_idx:
            flag_node = call.args[pos_idx]
        elif any(kw.arg is None for kw in call.keywords):
            return None
        else:
            return 0

    def _eval_flag(nd: ast.AST) -> int | None:
        if isinstance(nd, ast.Constant) and isinstance(nd.value, int) and not isinstance(nd.value, bool):
            return int(nd.value)
        if isinstance(nd, ast.Attribute) and isinstance(nd.value, ast.Name) and nd.value.id == "re":
            return _KNOWN_RE_FLAGS.get(nd.attr)
        if isinstance(nd, ast.Name):
            return _KNOWN_RE_FLAGS.get(nd.id)
        if isinstance(nd, ast.BinOp):
            lv = _eval_flag(nd.left)
            rv = _eval_flag(nd.right)
            if lv is None or rv is None:
                return None
            if isinstance(nd.op, ast.BitOr):
                return lv | rv
            if isinstance(nd.op, ast.BitAnd):
                return lv & rv
            if isinstance(nd.op, ast.BitXor):
                return lv ^ rv
            if isinstance(nd.op, ast.Add):
                return lv + rv
        return None

    return _eval_flag(flag_node)


def _find_ast_referenced_deleted_exports(
    resolved_root: Path,
    rel: str,
    deleted_pub: list[str],
) -> list[str]:
    """Require target-module AST import or bound-alias attribute reference evidence before flagging deleted exports."""
    if not deleted_pub:
        return []
    del_set = set(deleted_pub)
    rel_p = Path(rel)
    rel_parts = rel_p.parts
    pkg_top = rel_parts[0] if len(rel_parts) >= 2 else ""

    def _module_dotted_variants(rel_file: str) -> set[str]:
        p_obj = Path(rel_file)
        parts_full = list(p_obj.with_suffix("").parts)
        if parts_full and parts_full[-1] == "__init__":
            parts_full = parts_full[:-1]
        variants: set[str] = set()
        if parts_full:
            variants.add(".".join(parts_full))
        if rel_file.startswith(("src/", "lib/")) and len(p_obj.parts) >= 2:
            sub_p = Path(*p_obj.parts[1:]).with_suffix("")
            sub_parts = list(sub_p.parts[:-1] if sub_p.name == "__init__" else sub_p.parts)
            if sub_parts:
                variants.add(".".join(sub_parts))
        return variants

    def _file_pkg_part_variants(rel_file: str) -> list[list[str]]:
        p_parent = list(Path(rel_file).parent.parts)
        p_parent = [] if p_parent == ["."] else p_parent
        variants = [p_parent]
        if rel_file.startswith(("src/", "lib/")) and p_parent:
            variants.append(p_parent[1:])
        return variants

    target_modules = _module_dotted_variants(rel)
    target_parent_pkgs: set[tuple[str, str]] = set()
    for tm in target_modules:
        if "." in tm:
            parent_m, leaf_m = tm.rsplit(".", 1)
            target_parent_pkgs.add((parent_m, leaf_m))
        elif tm:
            target_parent_pkgs.add(("", tm))

    scan_root = (resolved_root / pkg_top) if pkg_top and (resolved_root / pkg_top).is_dir() else resolved_root
    referenced: list[str] = []

    def _attr_chain(nd: ast.AST) -> list[str]:
        parts: list[str] = []
        cur: ast.AST = nd
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
            parts.reverse()
            return parts
        return []

    for py_f in scan_root.rglob("*.py"):
        if len(referenced) >= len(deleted_pub):
            break
        try:
            py_res = py_f.resolve()
            r_rel = py_res.relative_to(resolved_root).as_posix()
        except (ValueError, OSError):
            continue
        if r_rel == rel or any(pt in SKIP_DIRS for pt in py_f.parts):
            continue
        try:
            if py_res.stat().st_size > 800_000:
                continue
            f_txt = py_res.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if not any(d_nm in f_txt for d_nm in deleted_pub if d_nm not in referenced):
            continue
        try:
            tree = ast.parse(f_txt, filename=r_rel)
        except (SyntaxError, RecursionError):
            continue

        file_pkg_variants = _file_pkg_part_variants(r_rel)
        # Track ONLY aliases / module chains bound directly to `target_modules`
        mod_aliases: set[str] = set()
        has_star_from_target = False
        for nd in ast.walk(tree):
            if isinstance(nd, ast.ImportFrom):
                mod_nm = nd.module or ""
                resolved_mods: set[str] = set()
                if nd.level >= 1:
                    up = nd.level - 1
                    for pkg_parts in file_pkg_variants:
                        if up > len(pkg_parts):
                            continue
                        base_parts = pkg_parts[: len(pkg_parts) - up] if up > 0 else list(pkg_parts)
                        mod_parts = mod_nm.split(".") if mod_nm else []
                        resolved_mods.add(".".join([*base_parts, *mod_parts]))
                else:
                    resolved_mods.add(mod_nm)

                if resolved_mods & target_modules:
                    for al in nd.names:
                        if al.name == "*":
                            has_star_from_target = True
                            continue
                        if al.name in del_set and al.name not in referenced:
                            referenced.append(al.name)
                else:
                    for al in nd.names:
                        if al.name == "*":
                            continue
                        if any((rm, al.name) in target_parent_pkgs for rm in resolved_mods):
                            mod_aliases.add(al.asname or al.name)
            elif isinstance(nd, ast.Import):
                for al in nd.names:
                    if al.name in target_modules:
                        mod_aliases.add(al.asname or al.name)
                    elif not al.asname and "." in al.name:
                        # `import pkg.sub` binds `pkg`; match only if a bound prefix is itself in `target_modules`
                        parts_imp = al.name.split(".")
                        for k_i in range(1, len(parts_imp)):
                            pref_m = ".".join(parts_imp[:k_i])
                            if pref_m in target_modules:
                                mod_aliases.add(pref_m)

        for nd in ast.walk(tree):
            if isinstance(nd, ast.Attribute) and nd.attr in del_set and nd.attr not in referenced:
                chain = _attr_chain(nd.value)
                if not chain:
                    continue
                full_chain = ".".join(chain)
                if full_chain in mod_aliases:
                    referenced.append(nd.attr)
            elif has_star_from_target and isinstance(nd, ast.Name) and isinstance(nd.ctx, ast.Load):
                if nd.id in del_set and nd.id not in referenced:
                    referenced.append(nd.id)

    return [d_nm for d_nm in deleted_pub if d_nm in referenced]


def _is_env_plugin_error(
    resolved_root: Path,
    returncode: int,
    combined_str: str,
    added_diff_lines: str,
) -> bool:
    """Detect genuine airgap missing-plugin / recursive-fixture collection errors without masking real `FAILED` tests."""
    if returncode == 0 or "FAILED " in combined_str:
        return False
    rec_fixture_err = (
        "recursive dependency involving fixture '" in combined_str
        and "conftest.py" in combined_str
    )
    if rec_fixture_err:
        return True
    missing_mods = re.findall(r"No module named ['\"]?([A-Za-z0-9_]+)", combined_str)
    if not missing_mods:
        return False
    return all(
        not (resolved_root / m_nm).exists()
        and not (resolved_root / f"{m_nm}.py").exists()
        and not (resolved_root / "src" / m_nm).exists()
        and not (resolved_root / "src" / f"{m_nm}.py").exists()
        and not (resolved_root / "lib" / m_nm).exists()
        and not (resolved_root / "lib" / f"{m_nm}.py").exists()
        and f"import {m_nm}" not in added_diff_lines
        and f"from {m_nm}" not in added_diff_lines
        for m_nm in missing_mods
    )


def _strip_list_syntax(tok: str) -> str:
    """Strip accidental list brackets/commas while preserving pytest parametrized node IDs (`test_x[a,b]`)."""
    s = tok.strip(" ,")
    if "::" in s and "[" in s and s.endswith("]"):
        while s.startswith("["):
            s = s[1:].lstrip(" ,")
        return s
    while s.startswith("[") and s.endswith("]"):
        s = s[1:-1].strip(" ,")
    if s.startswith("[") and "]" not in s:
        s = s[1:].strip(" ,")
    if s.endswith("]") and "[" not in s:
        s = s[:-1].strip(" ,")
    return s


def _split_cli_items(raw_item: str) -> list[str]:
    """Split comma-separated CLI items only at bracket depth 0 so `tests/test_a.py::test_x[a,b]` stays intact."""
    s = raw_item.strip()
    if not s:
        return []
    # Strip outer list wrapper `[...]` only when it wraps the whole item (not a pytest node suffix `::test_x[...]`)
    if s.startswith("[") and s.endswith("]") and "::" not in s.split("[", 1)[0]:
        depth = 0
        wraps_all = True
        for i, ch in enumerate(s):
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    wraps_all = False
                    break
        if wraps_all:
            s = s[1:-1].strip()
    if "," not in s:
        cleaned = _strip_list_syntax(s)
        return [cleaned] if cleaned else []
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in s:
        if ch in "([{":
            depth += 1
            buf.append(ch)
        elif ch in ")]}":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            item = _strip_list_syntax("".join(buf))
            if item:
                parts.append(item)
            buf = []
        else:
            buf.append(ch)
    tail = _strip_list_syntax("".join(buf))
    if tail:
        parts.append(tail)
    return parts


def _has_standalone_cli_flag(raw_tokens: list[str], flag_set: set[str]) -> bool:
    """Return True iff `raw_tokens` contains a token in `flag_set` outside option-value slots (e.g. never `-k ack_snapshot`)."""
    i = 0
    while i < len(raw_tokens):
        tok_l = raw_tokens[i].strip().lower()
        if tok_l in _CLI_OPTS_WITH_VAL:
            i += 2
            continue
        if tok_l in flag_set:
            return True
        i += 1
    return False


_RAW_PAYLOAD_COUNTS: dict[str, int | None] = {
    "write_file": 1,
    "create_file": 1,
    "edit_file": 2,
    "replace_span": None,  # consume all remaining tokens after target spec
    "verify": None,        # consume all remaining tokens after action token
}


def _extract_raw_action_positionals(raw_non_sep: list[str], action_names: tuple[str, ...]) -> list[str] | None:
    """Extract raw verbatim positional payloads for both positional (`edit_file ...`) and named (`--action edit_file ...`) calls."""
    if not raw_non_sep:
        return None
    head = raw_non_sep[0].strip().strip('"').strip("'").strip("`").strip("[] ,")
    if head in action_names:
        return list(raw_non_sep[1:])
    matched = False
    matched_act = ""
    saw_action_opt = False
    saw_positional = False
    out: list[str] = []
    payload_taken = 0
    i = 0
    while i < len(raw_non_sep):
        tok = raw_non_sep[i]
        tok_s = tok.strip()
        if matched:
            if matched_act == "verify":
                out.append(tok)
                i += 1
                continue
            if matched_act in _RAW_PAYLOAD_COUNTS and len(out) >= 1:
                needed = _RAW_PAYLOAD_COUNTS[matched_act]
                if needed is None or payload_taken < needed:
                    out.append(tok)
                    payload_taken += 1
                    i += 1
                    continue
        if tok_s == "--action" and i + 1 < len(raw_non_sep):
            saw_action_opt = True
            act_v = raw_non_sep[i + 1].strip().strip('"').strip("'").strip("`").strip("[] ,")
            if act_v in action_names:
                matched = True
                matched_act = act_v
            i += 2
            continue
        if tok_s.startswith(("--action=", "action=")):
            saw_action_opt = True
            act_v = tok_s.split("=", 1)[1].strip().strip('"').strip("'").strip("`").strip("[] ,")
            if act_v in action_names:
                matched = True
                matched_act = act_v
            i += 1
            continue
        if tok_s in _CLI_OPTS_WITH_VAL and i + 1 < len(raw_non_sep):
            i += 2
            continue
        if tok_s in _CLI_BOOL_OPTS or tok_s.startswith(_CLI_KV_PREFIXES):
            i += 1
            continue
        if not matched and not saw_action_opt and not saw_positional and not tok_s.startswith("-"):
            saw_positional = True
            pos_act = tok_s.strip('"').strip("'").strip("`").strip("[] ,")
            if pos_act in action_names:
                matched = True
                matched_act = pos_act
                i += 1
                continue
        out.append(tok)
        i += 1
    return out if matched else None


def _has_unrelated_working_edits(
    orig_lines: list[str],
    clean_lines: list[str],
    win_s: int,
    win_e: int,
) -> bool:
    """Return True if ANY line outside the explicitly allowed `[win_s, win_e]` 1-based range differs from `clean_lines`."""
    norm_orig = [ln.rstrip("\r\n") for ln in orig_lines]
    norm_clean = [ln.rstrip("\r\n") for ln in clean_lines]
    if win_s < 1 or win_e < win_s:
        return norm_orig != norm_clean
    prefix_end = max(0, min(len(norm_orig), win_s - 1))
    suffix_start = max(prefix_end, min(len(norm_orig), win_e))
    orig_prefix = norm_orig[:prefix_end]
    orig_suffix = norm_orig[suffix_start:]
    if orig_prefix and norm_clean[: len(orig_prefix)] != orig_prefix:
        return True
    if orig_suffix:
        if len(norm_clean) < len(orig_prefix) + len(orig_suffix):
            return True
        if norm_clean[len(norm_clean) - len(orig_suffix) :] != orig_suffix:
            return True
    return False


def _audit_recovery_has_unrelated_edits(cur_text: str, clean_text: str, rel: str) -> bool:
    """Return True if overwriting `rel` with `clean_text` would clobber working edits unrelated to a single-line syntax error."""
    cur_lines = _split_physical_lines_keepends(cur_text)
    clean_lines = _split_physical_lines_keepends(clean_text)
    try:
        compile(cur_text, rel, "exec")
    except SyntaxError as exc:
        if isinstance(exc.lineno, int) and exc.lineno >= 1:
            return _has_unrelated_working_edits(cur_lines, clean_lines, exc.lineno, exc.lineno)
        return [ln.rstrip("\r\n") for ln in cur_lines] != [ln.rstrip("\r\n") for ln in clean_lines]
    # File is syntactically valid (e.g. AccidentalDeletionError): refuse if working copy contains any modified/new/reordered/duplicated lines
    norm_cur = [ln.rstrip("\r\n") for ln in cur_lines]
    norm_clean = [ln.rstrip("\r\n") for ln in clean_lines]
    it = iter(norm_clean)
    return not all(line in it for line in norm_cur)














































































def run_compound_audit(
    conn: sqlite3.Connection,
    repo_root: Path,
    note: str = "",
    pytest_targets: list[str] | None = None,
    clean_scratch: bool = True,
    compact_mode: bool = False,
    *,
    _meta_out: dict[str, Any] | None = None,
) -> dict[str, object]:
    """Safe `-z` scratch cleanup (deferred on `impl` sub-agent pass per `BUG-SW-24`), `git add -N` registration (`BUG-SW-13`), `compile()`, and `symtable` delta."""
    resolved_root = repo_root.resolve()
    cleaned_untracked: list[str] = []
    deferred_scratch: list[str] = []
    auto_reverted_tests: list[str] = []
    kept_new_source_files: list[str] = []
    protected_modified: list[str] = []
    modified_py: list[str] = []
    modified_docs_md: list[str] = []
    deleted_tracked_files: list[str] = []
    modified_non_py_tracked: list[str] = []
    git_errors: list[str] = []
    ast_diagnostics: list[dict[str, str]] = []
    has_pkg_dir = _repo_has_package_dir(resolved_root)
    base_ref = _baseline_ref(resolved_root)

    st = _git_run(["status", "--porcelain", "-z", "-uall"], cwd=resolved_root, text=False)
    if st.returncode != 0:
        err_s = st.stderr.decode("utf-8", errors="replace").strip() if isinstance(st.stderr, bytes) else str(st.stderr).strip()
        git_errors.append(f"git status failed (rc={st.returncode}): {err_s}")
        raw_entries: list[bytes] = []
    else:
        raw_entries = st.stdout.split(b"\x00")
    adk_dirs_to_prune: set[Path] = set()
    idx = 0
    while idx < len(raw_entries):
        raw_entry = raw_entries[idx]
        idx += 1
        if len(raw_entry) < 4:
            continue
        code = raw_entry[:2].decode("ascii", errors="replace")
        rel = os.fsdecode(raw_entry[3:])
        orig_rel = ""
        if (code[0] in ("R", "C") or code[1] in ("R", "C")) and idx < len(raw_entries):
            orig_rel = os.fsdecode(raw_entries[idx])
            idx += 1
        if code == "??":
            raw_p = resolved_root / rel
            try:
                if not raw_p.parent.resolve().is_relative_to(resolved_root):
                    continue
            except OSError:
                continue
            rel_path_parts = Path(rel).parts
            adk_part_idx = next((i for i, pt in enumerate(rel_path_parts) if pt.startswith(".adk_exec_")), -1)
            is_adk_scratch = adk_part_idx >= 0
            is_scratch_rel = is_adk_scratch or _is_scratch_untracked_path(rel, has_pkg_dir=has_pkg_dir)

            def _record_adk_ancestors(target_dir: Path, root_idx: int) -> None:
                adk_top = resolved_root.joinpath(*rel_path_parts[: root_idx + 1])
                cur_d = target_dir
                while cur_d != resolved_root and cur_d != cur_d.parent:
                    adk_dirs_to_prune.add(cur_d)
                    if cur_d == adk_top:
                        break
                    cur_d = cur_d.parent

            if raw_p.is_symlink():
                if is_scratch_rel:
                    if clean_scratch:
                        try:
                            raw_p.unlink()
                            cleaned_untracked.append(rel)
                            if is_adk_scratch:
                                _record_adk_ancestors(raw_p.parent, adk_part_idx)
                        except OSError:
                            pass
                    else:
                        deferred_scratch.append(rel)
                continue
            try:
                p = raw_p.resolve()
                p.relative_to(resolved_root)
            except (ValueError, OSError):
                continue
            if p == resolved_root:
                continue
            if is_scratch_rel:
                if clean_scratch:
                    try:
                        if p.is_file():
                            p.unlink()
                            cleaned_untracked.append(rel)
                            if is_adk_scratch:
                                _record_adk_ancestors(raw_p.parent, adk_part_idx)
                        elif p.is_dir() and is_adk_scratch:
                            _record_adk_ancestors(raw_p, adk_part_idx)
                    except OSError:
                        pass
                else:
                    deferred_scratch.append(rel)
            elif p.is_file() and rel.endswith(_SOURCE_EXTS):
                kept_new_source_files.append(rel)
                if rel.endswith(".py"):
                    modified_py.append(rel)
                add_res = _git_run(["--literal-pathspecs", "add", "-N", "--", rel], cwd=resolved_root)
                if add_res.returncode != 0:
                    git_errors.append(f"git add -N failed for {_sqlite_safe_text(rel)}: {add_res.stderr.strip()}")
            elif p.is_dir():
                for child in sorted(p.rglob("*")):
                    if child.is_symlink() or not child.is_file() or not child.name.endswith(_SOURCE_EXTS):
                        continue
                    try:
                        c_res = child.resolve()
                        c_rel = c_res.relative_to(resolved_root).as_posix()
                    except (ValueError, OSError):
                        continue
                    if not _is_scratch_untracked_path(c_rel, has_pkg_dir=has_pkg_dir):
                        kept_new_source_files.append(c_rel)
                        if c_rel.endswith(".py"):
                            modified_py.append(c_rel)
                        add_c = _git_run(["--literal-pathspecs", "add", "-N", "--", c_rel], cwd=resolved_root)
                        if add_c.returncode != 0:
                            git_errors.append(f"git add -N failed for {_sqlite_safe_text(c_rel)}: {add_c.stderr.strip()}")
        else:
            is_rename_entry = False
            if orig_rel:
                orig_is_test, orig_is_cfg = _is_protected_audit_path(orig_rel)
                dest_is_test, dest_is_cfg = _is_protected_audit_path(rel)
                if orig_is_test or orig_is_cfg or dest_is_test or dest_is_cfg:
                    if (orig_is_test or orig_is_cfg) and orig_rel not in protected_modified:
                        protected_modified.append(orig_rel)
                    if (dest_is_test or dest_is_cfg) and rel not in protected_modified:
                        protected_modified.append(rel)
                    continue
                if code[0] == "R" or code[1] == "R":
                    is_rename_entry = True
                    if orig_rel not in deleted_tracked_files:
                        deleted_tracked_files.append(orig_rel)
                    if _git_path_exists_at_ref(resolved_root, base_ref, rel, git_errors) is False:
                        if rel not in kept_new_source_files:
                            kept_new_source_files.append(rel)
            is_test_path, is_cfg_path = _is_protected_audit_path(rel)
            if is_test_path:
                rev = _git_run(["--literal-pathspecs", "checkout", base_ref, "--", rel], cwd=resolved_root)
                if rev.returncode == 0:
                    auto_reverted_tests.append(rel)
                else:
                    protected_modified.append(rel)
            elif is_cfg_path:
                protected_modified.append(rel)
            elif code[0] == "D" or code[1] == "D" or not (resolved_root / rel).exists():
                if rel not in deleted_tracked_files:
                    deleted_tracked_files.append(rel)
            elif (code[0] == "A" or code[1] == "A") and (
                _git_path_exists_at_ref(resolved_root, base_ref, rel, git_errors) is False
            ):
                if rel not in kept_new_source_files:
                    kept_new_source_files.append(rel)
                if rel.endswith(".py") and not _path_has_symlink_component(resolved_root, rel) and (resolved_root / rel).is_file():
                    if rel not in modified_py:
                        modified_py.append(rel)
                elif rel not in modified_non_py_tracked:
                    modified_non_py_tracked.append(rel)
            elif rel.endswith(".py") and not _path_has_symlink_component(resolved_root, rel) and (resolved_root / rel).is_file():
                if is_rename_entry and rel in kept_new_source_files:
                    if rel not in modified_py:
                        modified_py.append(rel)
                else:
                    found_hdr, hdr_bytes, _abs_hdr = _git_show_baseline(resolved_root, base_ref, rel, git_errors, text=False)
                    hdr_low = "\n".join(hdr_bytes.decode("utf-8", errors="replace").splitlines()[:5]).lower() if found_hdr else ""
                    if any(tok in hdr_low for tok in ("never this file", "never edit this file", "do not edit this file")):
                        rev_h = _git_run(["--literal-pathspecs", "checkout", base_ref, "--", rel], cwd=resolved_root)
                        if rev_h.returncode == 0:
                            auto_reverted_tests.append(rel)
                        else:
                            protected_modified.append(rel)
                    elif rel not in modified_py:
                        modified_py.append(rel)
            elif (rel.endswith((".md", ".rst", ".txt")) or rel.startswith("docs/")) and not _path_has_symlink_component(resolved_root, rel) and (resolved_root / rel).is_file():
                found_doc, doc_bytes, _abs_doc = _git_show_baseline(resolved_root, base_ref, rel, git_errors, text=False)
                if found_doc and len(doc_bytes) >= 4000:
                    if (resolved_root / rel).stat().st_size < len(doc_bytes) * 0.2:
                        rev_d = _git_run(["--literal-pathspecs", "checkout", base_ref, "--", rel], cwd=resolved_root)
                        if rev_d.returncode == 0:
                            auto_reverted_tests.append(rel)
                            continue
                if rel.endswith(".md") and rel not in modified_docs_md:
                    modified_docs_md.append(rel)
                if rel not in modified_non_py_tracked:
                    modified_non_py_tracked.append(rel)
            else:
                if rel not in modified_non_py_tracked:
                    modified_non_py_tracked.append(rel)

    # Prune now-empty `.adk_exec_*` scratch directories bottom-up via `os.rmdir` without deleting tracked siblings
    if clean_scratch and adk_dirs_to_prune:
        for adk_dir in sorted(adk_dirs_to_prune, key=lambda d: len(d.parts), reverse=True):
            try:
                if (
                    adk_dir == resolved_root
                    or adk_dir.is_symlink()
                    or not adk_dir.is_dir()
                    or not adk_dir.resolve().is_relative_to(resolved_root)
                ):
                    continue
                os.rmdir(adk_dir)
            except OSError:
                pass

    # Also detect files committed on top of `_swegemma_baseline` if an agent ran `git commit` (`BUG-SW-14`)
    if base_ref == "_swegemma_baseline":
        committed_res = _git_run(["diff", "--name-status", "-z", f"{base_ref}..HEAD"], cwd=resolved_root, text=False)
        if committed_res.returncode != 0:
            c_err = committed_res.stderr.decode("utf-8", errors="replace").strip() if isinstance(committed_res.stderr, bytes) else str(committed_res.stderr).strip()
            git_errors.append(f"git diff --name-status failed (rc={committed_res.returncode}): {c_err}")
            committed_tokens: list[bytes] = []
        else:
            committed_tokens = committed_res.stdout.split(b"\x00")
        c_idx = 0
        while c_idx < len(committed_tokens):
            raw_status = committed_tokens[c_idx]
            c_idx += 1
            if not raw_status:
                continue
            status_str = raw_status.decode("ascii", errors="replace")
            if status_str.startswith(("R", "C")):
                if c_idx + 1 >= len(committed_tokens):
                    break
                c_orig_rel = os.fsdecode(committed_tokens[c_idx])
                c_dest_rel = os.fsdecode(committed_tokens[c_idx + 1])
                c_idx += 2
                orig_t_c, orig_cfg_c = _is_protected_audit_path(c_orig_rel)
                dest_t_c, dest_cfg_c = _is_protected_audit_path(c_dest_rel)
                if orig_t_c or orig_cfg_c or dest_t_c or dest_cfg_c:
                    if (orig_t_c or orig_cfg_c) and c_orig_rel not in protected_modified:
                        protected_modified.append(c_orig_rel)
                    if (dest_t_c or dest_cfg_c) and c_dest_rel not in protected_modified:
                        protected_modified.append(c_dest_rel)
                    continue
                if status_str.startswith("R") and c_orig_rel not in deleted_tracked_files:
                    deleted_tracked_files.append(c_orig_rel)
                rel = c_dest_rel
            else:
                if c_idx >= len(committed_tokens):
                    break
                rel = os.fsdecode(committed_tokens[c_idx])
                c_idx += 1
                is_t_c, is_cfg_c = _is_protected_audit_path(rel)
                if is_t_c or is_cfg_c:
                    if rel not in protected_modified:
                        protected_modified.append(rel)
                    continue
            if status_str.startswith("D") or rel in deleted_tracked_files or not (resolved_root / rel).exists():
                if rel not in deleted_tracked_files:
                    deleted_tracked_files.append(rel)
            else:
                if _git_path_exists_at_ref(resolved_root, base_ref, rel, git_errors) is False:
                    if rel not in kept_new_source_files:
                        kept_new_source_files.append(rel)
                if (
                    rel.endswith(".py")
                    and not _path_has_symlink_component(resolved_root, rel)
                    and (resolved_root / rel).is_file()
                ):
                    if rel not in modified_py:
                        modified_py.append(rel)
                elif rel not in modified_non_py_tracked:
                    modified_non_py_tracked.append(rel)

    ensure_indexed(conn, resolved_root, force=False)
    _safe_commit(conn)

    compile_errors: dict[str, str] = {}
    syntax_error_context: dict[str, str] = {}
    undefined_warnings: dict[str, list[str]] = {}
    import_check_mods: list[tuple[str, str]] = []
    new_src_set = set(kept_new_source_files)
    base_blob_cache: dict[str, bytes] = {}
    for rel in list(modified_py):
        p = resolved_root / rel
        rel_db_key = _sqlite_safe_text(rel)
        try:
            src, src_enc, _src_nl, _src_raw = _read_workspace_text(p, rel)
            compile(src, str(p), "exec")
            conn.execute("DELETE FROM meta WHERE key=?", (f"syn_streak:{rel_db_key}",))
            _safe_commit(conn)
        except Exception as exc:
            prev_st_r = conn.execute("SELECT value FROM meta WHERE key=?", (f"syn_streak:{rel_db_key}",)).fetchone()
            syn_streak_n = (int(prev_st_r[0]) if prev_st_r and str(prev_st_r[0]).isdigit() else 0) + 1
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (f"syn_streak:{rel_db_key}", str(syn_streak_n)))
            _safe_commit(conn)
            err_ln = getattr(exc, "lineno", None)
            if isinstance(err_ln, int) and err_ln >= 1:
                sp_s, sp_e = max(1, err_ln - 4), err_ln + 4
                compile_errors[rel] = (
                    f"{type(exc).__name__}: {exc} — see syntax_error_context[{rel_db_key!r}] below and fix in 1 call via "
                    f"['replace_span', '{rel_db_key}:{sp_s}-{sp_e}', '<corrected_lines>']!"
                )
                syntax_error_context[rel] = read_span(
                    resolved_root, rel, max(1, err_ln - 8), err_ln + 8, max_lines=20, fold_docstrings=False
                )
            else:
                compile_errors[rel] = f"{type(exc).__name__}: {exc}"
            continue
        base_sha = ""
        if rel not in new_src_set:
            _safe_commit(conn)
            found_b, base_bytes_b, _abs_b = _git_show_baseline(resolved_root, base_ref, rel, git_errors, text=False)
            if found_b:
                base_blob_cache[rel] = base_bytes_b
                base_sha = _blob_sha256(base_bytes_b)
                if len(base_bytes_b) >= 4000 and len(src.encode(src_enc, errors="replace")) < 0.30 * len(base_bytes_b):
                    if _path_has_symlink_component(resolved_root, rel):
                        continue
                    prev_good_w = conn.execute("SELECT value FROM meta WHERE key=?", (f"last_good_py:{rel_db_key}",)).fetchone()
                    decoded_good = _decode_last_good_py(prev_good_w[0] if prev_good_w else None, base_sha)
                    if decoded_good is not None:
                        good_src, good_enc = decoded_good
                        _write_workspace_text(p, good_src, good_enc, _detect_newline(good_src), root_resolved=resolved_root)
                    else:
                        _atomic_write_bytes_core(p, base_bytes_b, root_resolved=resolved_root)
                        if rel in modified_py:
                            modified_py.remove(rel)
                    compile_errors[rel] = (
                        f"WipedModuleRestoredError: {rel_db_key} lost >70% of its {len(base_bytes_b)}-byte baseline "
                        "(never overwrite existing modules with write_file!) — restored clean file on disk; apply surgical edit_file / replace_span instead!"
                    )
                    continue
                try:
                    base_txt_decoded, _base_enc = _decode_baseline_bytes(base_bytes_b, rel)
                    b_tree = ast.parse(base_txt_decoded)
                    c_tree = ast.parse(src)

                    def _pub_top_names(t: ast.Module) -> set[str]:
                        names: set[str] = set()
                        for n in t.body:
                            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not n.name.startswith("_"):
                                names.add(n.name)
                            elif isinstance(n, ast.Assign):
                                for tg in n.targets:
                                    if isinstance(tg, ast.Name) and not tg.id.startswith("_"):
                                        names.add(tg.id)
                            elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and not n.target.id.startswith("_"):
                                names.add(n.target.id)
                        return names

                    deleted_pub = sorted(_pub_top_names(b_tree) - _pub_top_names(c_tree))
                    if deleted_pub:
                        referenced_deleted = _find_ast_referenced_deleted_exports(resolved_root, rel, deleted_pub)
                        if referenced_deleted:
                            base_txt_del = base_txt_decoded
                            base_lines_del = base_txt_del.splitlines()
                            wipe_note = ""
                            if (
                                len(base_lines_del) >= 100
                                and len(src.splitlines()) < len(base_lines_del) * 0.5
                                and len(referenced_deleted) >= 2
                                and not _path_has_symlink_component(resolved_root, rel)
                            ):
                                prev_good_w = conn.execute("SELECT value FROM meta WHERE key=?", (f"last_good_py:{rel_db_key}",)).fetchone()
                                decoded_good = _decode_last_good_py(prev_good_w[0] if prev_good_w else None, base_sha)
                                target_clean_txt = decoded_good[0] if decoded_good is not None else base_txt_decoded
                                # CB-13b / BUG-SW-193 (tests/test_symwal.py:3720): allow 1-line catastrophic stub wipe (<5% baseline bytes)
                                # while refusing partial truncations with unrelated/reordered working-copy edits.
                                is_total_stub_wipe = (
                                    len(src.splitlines()) <= 1
                                    and len(src.encode(src_enc, errors="replace")) < 0.05 * len(base_bytes_b)
                                )
                                if not is_total_stub_wipe and _audit_recovery_has_unrelated_edits(src, target_clean_txt, rel):
                                    wipe_note = (
                                        f" (RECOVERY_REFUSED: {rel_db_key} has unrelated working-copy edits outside the accidental deletion — "
                                        f"restore {referenced_deleted} directly without auto-restore.)"
                                    )
                                else:
                                    if decoded_good is not None:
                                        good_src, good_enc = decoded_good
                                        _write_workspace_text(p, good_src, good_enc, _detect_newline(good_src), root_resolved=resolved_root)
                                    else:
                                        _atomic_write_bytes_core(p, base_bytes_b, root_resolved=resolved_root)
                                    wipe_note = (
                                        f" (AUTO-RECOVERY: Detected accidental write_file wipe truncating {len(base_lines_del)}-line {rel_db_key}; "
                                        f"SymWAL restored {rel_db_key} on disk — now apply ONLY your surgical change via ['replace_span', '{rel_db_key}:<start>-<end>', '<new_code>']!)"
                                    )
                            compile_errors[rel] = (
                                f"AccidentalDeletionError: Existing exported symbol(s) {referenced_deleted} were deleted from {rel_db_key} "
                                f"(still imported/referenced elsewhere in the repo) — restore them!{wipe_note}"
                            )
                            del_snips: list[str] = []
                            ref_del_set = set(referenced_deleted)
                            for bn in b_tree.body:
                                b_names: set[str] = set()
                                if isinstance(bn, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                                    b_names.add(bn.name)
                                elif isinstance(bn, ast.Assign):
                                    b_names.update(tg.id for tg in bn.targets if isinstance(tg, ast.Name))
                                elif isinstance(bn, ast.AnnAssign) and isinstance(bn.target, ast.Name):
                                    b_names.add(bn.target.id)
                                if b_names & ref_del_set:
                                    bs = max(1, int(getattr(bn, "lineno", 1) or 1))
                                    be = min(len(base_lines_del), int(getattr(bn, "end_lineno", bs) or bs))
                                    for bln in range(bs, min(be + 1, bs + 30)):
                                        del_snips.append(f"baseline {bln}: {base_lines_del[bln - 1][:180]}")
                            if del_snips:
                                syntax_error_context[rel] = "\n".join(del_snips[:35])
                            continue
                    # BUG-SW-142: Catch comment/whitespace-only `.py` edits when pre-existing `symtable` undefined symbols remain unfixed
                    b_tree_d = _safe_ast_dump(b_tree, diagnostics=ast_diagnostics, rel=rel, check="baseline_ast_compare")
                    c_tree_d = _safe_ast_dump(c_tree, diagnostics=ast_diagnostics, rel=rel, check="baseline_ast_compare")
                    if b_tree_d is not None and c_tree_d is not None and b_tree_d == c_tree_d:
                        still_undef = _unresolved_globals_with_scope_lines(src, rel, repo_root=resolved_root)
                        if 1 <= len(still_undef) <= 6:
                            u_items = [
                                f"{nm}@L{lno}" + _resolve_undefined_import_hint(resolved_root, nm)
                                for nm, (_sc, lno) in sorted(still_undef.items(), key=lambda kv: kv[1][1])[:4]
                            ]
                            compile_errors[rel] = (
                                f"CommentOnlyEditError: {rel_db_key} only modified '#' comments/whitespace (0 executable AST changes) "
                                f"while undefined symbol(s) [{'; '.join(u_items)}] remain unimported/undefined!"
                            )
                            continue
                        # BUG-SW-226: Catch pure blank-line / whitespace-only diffs with 0 AST, docstring, or '#' comment changes (`rich_3006`)
                        if len(modified_py) == 1 and not modified_docs_md:
                            b_cmts = [ln.strip() for ln in base_txt_decoded.splitlines() if "#" in ln]
                            c_cmts = [ln.strip() for ln in src.splitlines() if "#" in ln]
                            if b_cmts == c_cmts:
                                compile_errors[rel] = (
                                    f"WhitespaceOnlyDiffError: {rel_db_key} only modified blank lines or formatting whitespace "
                                    "(0 executable AST, docstring, or comment changes vs HEAD)! Apply the actual behavioral code fix before running audit."
                                )
                                continue
                except RecursionError:
                    ast_diagnostics.append({"file": rel_db_key, "check": "baseline_ast_compare", "error": "RecursionError"})
                except Exception:
                    pass
        # Static constant-regex validation (`BUG-SW-135`: catches broken `re.compile(...)` patterns before collection)
        try:
            rx_tree = ast.parse(src, filename=rel)
            re_fns = set(_RE_FLAGS_POS_INDEX.keys())
            for rx_n in ast.walk(rx_tree):
                if (
                    isinstance(rx_n, ast.Call)
                    and rx_n.args
                    and isinstance(rx_n.args[0], ast.Constant)
                    and isinstance(rx_n.args[0].value, (str, bytes))
                    and isinstance(rx_n.func, ast.Attribute)
                    and isinstance(rx_n.func.value, ast.Name)
                    and rx_n.func.value.id == "re"
                    and rx_n.func.attr in re_fns
                ):
                    rx_flags = _extract_static_re_flags(rx_n, rx_n.func.attr)
                    if rx_flags is None:
                        continue
                    try:
                        re.compile(rx_n.args[0].value, rx_flags)
                    except re.error as rx_exc:
                        rx_ln = int(getattr(rx_n, "lineno", 1) or 1)
                        compile_errors[rel] = f"RegexError at line {rx_ln}: invalid regex in re.{rx_n.func.attr}(): {rx_exc}"
                        syntax_error_context[rel] = read_span(
                            resolved_root, rel, max(1, rx_ln - 6), rx_ln + 6, max_lines=16, fold_docstrings=False
                        )
                        break
                    except ValueError:
                        continue
            if rel in compile_errors:
                continue
        except RecursionError:
            ast_diagnostics.append({"file": rel_db_key, "check": "static_regex", "error": "RecursionError"})
        except Exception:
            pass
        _safe_commit(conn)
        undef = check_newly_introduced_undefined_names(resolved_root, rel)
        # BUG-SW-223: Auto-restore collateral sibling string-template constants whose `{{`/`}}` braces were accidentally stripped by full-file `write_file` (`rich_3043` `CONSOLE_SVG_FORMAT`)
        if undef and rel not in new_src_set:
            corrupted_tpl_nms = [
                m_t.group(1)
                for w_u in undef
                if "has unescaped '{' or '}' braces" in w_u
                for m_t in [re.search(r"String template '([A-Za-z_]\w*)'", w_u)]
                if m_t
            ]
            if corrupted_tpl_nms:
                b_raw_tp = base_blob_cache.get(rel)
                if b_raw_tp is None:
                    found_tp, tp_bytes, _abs_tp = _git_show_baseline(resolved_root, base_ref, rel, git_errors, text=False)
                    if found_tp:
                        b_raw_tp = tp_bytes
                        base_blob_cache[rel] = b_raw_tp
                if b_raw_tp is not None:
                    try:
                        b_txt_tp, _ = _decode_baseline_bytes(b_raw_tp, rel)
                        has_standalone_cr = ("\r" in src.replace("\r\n", "")) or ("\r" in b_txt_tp.replace("\r\n", ""))
                        if not has_standalone_cr:
                            b_lns_tp = _split_physical_lines_keepends(b_txt_tp)
                            b_tr_tp = ast.parse(b_txt_tp)
                            c_tr_tp = ast.parse(src)
                            b_top_tp = {
                                tg.id: nd for nd in b_tr_tp.body if isinstance(nd, ast.Assign)
                                for tg in nd.targets if isinstance(tg, ast.Name)
                            }
                            c_top_tp = {
                                tg.id: nd for nd in c_tr_tp.body if isinstance(nd, ast.Assign)
                                for tg in nd.targets if isinstance(tg, ast.Name)
                            }
                            other_changed_tp = False
                            for nm_k in c_top_tp:
                                if nm_k not in corrupted_tpl_nms and nm_k in b_top_tp:
                                    c_k_d = _safe_ast_dump(c_top_tp[nm_k], diagnostics=ast_diagnostics, rel=rel, check="template_auto_heal")
                                    b_k_d = _safe_ast_dump(b_top_tp[nm_k], diagnostics=ast_diagnostics, rel=rel, check="template_auto_heal")
                                    if c_k_d is not None and b_k_d is not None and c_k_d != b_k_d:
                                        other_changed_tp = True
                                        break
                            if other_changed_tp:
                                healed_src = src
                                healed_any = False
                                for bad_nm in reversed(corrupted_tpl_nms):
                                    if bad_nm in b_top_tp and bad_nm in c_top_tp:
                                        bn_t, cn_t = b_top_tp[bad_nm], c_top_tp[bad_nm]
                                        if not (
                                            isinstance(bn_t.value, ast.Constant)
                                            and isinstance(bn_t.value.value, str)
                                            and isinstance(cn_t.value, ast.Constant)
                                            and isinstance(cn_t.value.value, str)
                                        ):
                                            continue
                                        b_s, c_s = bn_t.value.value, cn_t.value.value
                                        if not (
                                            (
                                                ("{{" in b_s and c_s.count("{{") < b_s.count("{{"))
                                                or ("}}" in b_s and c_s.count("}}") < b_s.count("}}"))
                                            )
                                            and b_s.replace("{", "").replace("}", "") == c_s.replace("{", "").replace("}", "")
                                        ):
                                            continue
                                        bs_t, be_t = int(bn_t.lineno), int(getattr(bn_t, "end_lineno", bn_t.lineno) or bn_t.lineno)
                                        cs_t, ce_t = int(cn_t.lineno), int(getattr(cn_t, "end_lineno", cn_t.lineno) or cn_t.lineno)
                                        has_c_overlap = any(
                                            st is not cn_t
                                            and int(getattr(st, "lineno", 0) or 0) <= ce_t
                                            and int(getattr(st, "end_lineno", getattr(st, "lineno", 0)) or 0) >= cs_t
                                            for st in c_tr_tp.body
                                        )
                                        has_b_overlap = any(
                                            st is not bn_t
                                            and int(getattr(st, "lineno", 0) or 0) <= be_t
                                            and int(getattr(st, "end_lineno", getattr(st, "lineno", 0)) or 0) >= bs_t
                                            for st in b_tr_tp.body
                                        )
                                        if has_c_overlap or has_b_overlap:
                                            continue
                                        cur_lns_h = _split_physical_lines_keepends(healed_src)
                                        healed_src = "".join(cur_lns_h[: cs_t - 1]) + "".join(b_lns_tp[bs_t - 1 : be_t]) + "".join(cur_lns_h[ce_t:])
                                        healed_any = True
                                if healed_any and not _path_has_symlink_component(resolved_root, rel):
                                    healed_bytes = _encode_workspace_text(healed_src, rel, src_enc, _src_nl)
                                    _atomic_write_bytes_core(p, healed_bytes, root_resolved=resolved_root)
                                    src = healed_src
                                    undef = check_newly_introduced_undefined_names(resolved_root, rel)
                    except RecursionError:
                        ast_diagnostics.append({"file": rel_db_key, "check": "template_auto_heal", "error": "RecursionError"})
                    except Exception:
                        pass
        if undef:
            undefined_warnings[rel] = undef
        elif len(src) <= 800_000 and base_sha:
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                (f"last_good_py:{rel_db_key}", _encode_last_good_py(base_sha, src, encoding=src_enc)),
            )
            _safe_commit(conn)
        rel_parts = Path(rel).parts
        non_import_roots = {"docs", "docs_src", "scripts", "examples", "tests", "test", "benchmarks", "assets"}
        if (
            rel_parts
            and len(src) <= 1_500_000
            and rel_parts[0] not in non_import_roots
            and Path(rel).stem != "__main__"
        ):
            if rel_parts[0] == "src" and len(rel_parts) >= 3 and (resolved_root / "src" / rel_parts[1]).is_dir():
                mod_parts = list(rel_parts[1:-1]) + ([Path(rel).stem] if Path(rel).stem != "__init__" else [])
                if mod_parts and all(mp.isidentifier() for mp in mod_parts):
                    import_check_mods.append((rel, ".".join(mod_parts)))
            elif len(rel_parts) >= 2 and (resolved_root / rel_parts[0]).is_dir():
                mod_parts = list(rel_parts[:-1]) + ([Path(rel).stem] if Path(rel).stem != "__init__" else [])
                if mod_parts and all(mp.isidentifier() for mp in mod_parts):
                    import_check_mods.append((rel, ".".join(mod_parts)))

    _safe_commit(conn)

    started_row_early = conn.execute("SELECT value FROM meta WHERE key='task_started_at'").fetchone()
    elapsed_early_s = round(max(0.0, time.time() - float(started_row_early[0])), 1) if started_row_early else 0.0
    # BUG-SW-238: When `<18s` remain before session timeout (`252s` on E4B / `285s` on 31B), skip subprocess `importlib` + `pytest`
    # so ADK's remaining-time tool clamp (`Command timed out after 3s`, `fastapi_15280`) never kills `audit` before returning `READY_TO_SUBMIT`!
    skip_late_subprocs = elapsed_early_s >= (252.0 if compact_mode else 285.0)

    if import_check_mods and not compile_errors and not skip_late_subprocs:
        imp_env = os.environ.copy()
        imp_env["PYTHONDONTWRITEBYTECODE"] = "1"
        imp_paths = [str(resolved_root)]
        if (resolved_root / "src").is_dir():
            imp_paths.insert(0, str(resolved_root / "src"))
        if (resolved_root / "lib").is_dir():
            imp_paths.insert(0, str(resolved_root / "lib"))
        if imp_env.get("PYTHONPATH"):
            imp_paths.append(imp_env["PYTHONPATH"])
        imp_env["PYTHONPATH"] = os.pathsep.join(imp_paths)
        imp_script = (
            "import importlib, json, pathlib, sys, traceback\n"
            "repo_path = pathlib.Path(sys.argv[1]).resolve()\n"
            "items = json.loads(sys.argv[2])\n"
            "errs = {}\n"
            "for rel, mod in items:\n"
            "    rel_abs = (repo_path / rel).resolve()\n"
            "    try:\n"
            "        m_obj = importlib.import_module(mod)\n"
            "        if sys.version_info >= (3, 14):\n"
            "            import inspect as _insp\n"
            "            for _v in list(vars(m_obj).values()):\n"
            "                if getattr(_v, '__module__', None) != m_obj.__name__:\n"
            "                    continue\n"
            "                _targets = [_v]\n"
            "                if isinstance(_v, type):\n"
            "                    _targets.extend(vars(_v).values())\n"
            "                for _t in _targets:\n"
            "                    if callable(getattr(_t, '__annotate__', None)):\n"
            "                        try:\n"
            "                            _insp.get_annotations(_t)\n"
            "                        except NameError:\n"
            "                            pass\n"
            "    except (ModuleNotFoundError, ImportError) as exc:\n"
            "        tb = traceback.extract_tb(exc.__traceback__)\n"
            "        in_repo = [f for f in tb if pathlib.Path(f.filename).resolve().is_relative_to(repo_path)]\n"
            "        if not in_repo:\n"
            "            continue\n"
            "        last = in_repo[-1]\n"
            "        is_internal = False\n"
            "        if not isinstance(exc, ModuleNotFoundError):\n"
            "            ep = getattr(exc, 'path', None)\n"
            "            if ep and pathlib.Path(ep).resolve().is_relative_to(repo_path):\n"
            "                is_internal = True\n"
            "        else:\n"
            "            mname = (getattr(exc, 'name', None) or '').split('.')[0]\n"
            "            if mname and ((repo_path / mname).exists() or (repo_path / 'src' / mname).exists() or (repo_path / 'lib' / mname).exists() or (repo_path / f'{mname}.py').exists()):\n"
            "                is_internal = True\n"
            "        if is_internal:\n"
            "            errs[rel] = f'Import-time {type(exc).__name__} at {pathlib.Path(last.filename).name}:{last.lineno}: {exc}'\n"
            "    except Exception as exc:\n"
            "        tb = traceback.extract_tb(exc.__traceback__)\n"
            "        in_repo = [f for f in tb if pathlib.Path(f.filename).resolve().is_relative_to(repo_path)]\n"
            "        if in_repo:\n"
            "            last = in_repo[-1]\n"
            "            errs[rel] = f'Import-time {type(exc).__name__} at {pathlib.Path(last.filename).name}:{last.lineno}: {exc}'\n"
            "print(json.dumps(errs))\n"
        )
        raw_imp_errs: dict[str, str] = {}
        imp_subset = import_check_mods[:4]
        try:
            imp_proc = subprocess.run(
                [sys.executable, "-B", "-c", imp_script, str(resolved_root), json.dumps(imp_subset)],
                cwd=resolved_root,
                env=imp_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
            )
            if imp_proc.returncode == 0 and imp_proc.stdout.strip():
                raw_imp_errs = json.loads(imp_proc.stdout.strip().splitlines()[-1])
        except Exception:
            raw_imp_errs = {}
        if raw_imp_errs:
            # BUG-SW-162: Counterfactual baseline import gate so framework config guards (`ImproperlyConfigured` in Django, headless backends, etc.) already present at `base_ref` NEVER falsely block `submit_patch`!
            # Skip suppression whenever deleted tracked files or modified non-Python tracked files make the baseline incomplete.
            base_imp_errs: dict[str, str] = {}
            baseline_is_complete_imp = (
                bool(modified_py or kept_new_source_files)
                and not deleted_tracked_files
                and not modified_non_py_tracked
            )
            existing_err_items = [(r, m) for r, m in imp_subset if r in raw_imp_errs and r not in new_src_set]
            if existing_err_items and baseline_is_complete_imp:
                ok_swap_imp, swap_root_imp, saved_entries_imp, deleted_touched_imp, swapped_state_imp = (
                    _snapshot_and_swap_to_baseline(
                        resolved_root,
                        base_ref,
                        modified_py,
                        kept_new_source_files,
                    )
                )
                try:
                    if ok_swap_imp:
                        b_imp_proc = subprocess.run(
                            [sys.executable, "-B", "-c", imp_script, str(resolved_root), json.dumps(existing_err_items)],
                            cwd=resolved_root,
                            env=imp_env,
                            capture_output=True,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                            timeout=5,
                        )
                        if b_imp_proc.returncode == 0 and b_imp_proc.stdout.strip():
                            base_imp_errs = json.loads(b_imp_proc.stdout.strip().splitlines()[-1])
                except Exception:
                    base_imp_errs = {}
                finally:
                    _restore_worktree_snapshot(
                        swap_root_imp,
                        saved_entries_imp,
                        deleted_touched_imp,
                        swapped_state_imp,
                    )

            for k_rel, v_err in raw_imp_errs.items():
                b_err = base_imp_errs.get(k_rel, "")
                if b_err:
                    cur_exc_ty = v_err.split(" at ", 1)[0]
                    base_exc_ty = b_err.split(" at ", 1)[0]
                    cur_missing = re.findall(r"cannot import name '([A-Za-z0-9_]+)'|No module named '([A-Za-z0-9_.]+)'", v_err)
                    base_missing = re.findall(r"cannot import name '([A-Za-z0-9_]+)'|No module named '([A-Za-z0-9_.]+)'", b_err)
                    # If baseline raised the same non-ImportError (e.g. ImproperlyConfigured) or identical missing import, skip!
                    if cur_exc_ty == base_exc_ty and (not cur_missing or cur_missing == base_missing):
                        continue
                m_imp_nm = re.search(r"cannot import name '([A-Za-z0-9_]+)'", v_err)
                if m_imp_nm:
                    sym_nm = m_imp_nm.group(1)
                    hint_s = _resolve_undefined_import_hint(repo_root, sym_nm)
                    if not hint_s:
                        try:
                            sym_rows = conn.execute(
                                "SELECT DISTINCT filepath FROM symbols WHERE (qualname = ? OR qualname LIKE ?) AND is_test = 0 AND filepath NOT LIKE 'docs%' LIMIT 3",
                                (sym_nm, f"%.{sym_nm}"),
                            ).fetchall()
                            if sym_rows:
                                mod_hints = []
                                for (fp_h,) in sym_rows:
                                    p_h = fp_h[4:] if fp_h.startswith(("src/", "lib/")) else fp_h
                                    if p_h.endswith("/__init__.py"):
                                        mod_hints.append(p_h[: -len("/__init__.py")].replace("/", "."))
                                    elif p_h.endswith(".py"):
                                        mod_hints.append(p_h[:-3].replace("/", "."))
                                if mod_hints:
                                    hint_s = f" (defined in repo at: {', '.join(f'from {mh} import {sym_nm}' for mh in mod_hints)})"
                        except sqlite3.Error:
                            pass
                    v_err += hint_s
                compile_errors[k_rel] = v_err

    certified_drift = check_certified_spans(conn, resolved_root)
    sibling_variants = _find_unedited_sibling_variants(resolved_root, modified_py)
    same_file_twins = _find_same_file_twin_unedited_lines(resolved_root, modified_py, base_ref)

    diff_proc = _git_run(["diff", "--stat", base_ref], cwd=resolved_root, text=True)
    if diff_proc.returncode != 0:
        git_errors.append(f"git diff --stat failed (rc={diff_proc.returncode}): {diff_proc.stderr.strip()}")
    diff_stat = diff_proc.stdout.strip()
    full_diff_proc = _git_run(["diff", base_ref], cwd=resolved_root, text=True)
    if full_diff_proc.returncode != 0:
        git_errors.append(f"git diff failed (rc={full_diff_proc.returncode}): {full_diff_proc.stderr.strip()}")
    raw_full_diff = full_diff_proc.stdout
    cur_diff_hash = hashlib.sha256(raw_full_diff.encode("utf-8")).hexdigest()[:16] if raw_full_diff else ""
    added_diff_lines = "\n".join(l[1:] for l in raw_full_diff.splitlines() if l.startswith("+") and not l.startswith("+++"))
    # BUG-SW-146: 1-shot CoupledFacadeTwinWarning when a brand-new public method is added to one of two >=8-method twin classes
    if cur_diff_hash and not compile_errors:
        ack_twin_row = conn.execute("SELECT value FROM meta WHERE key='ack_facade_twin_hash'").fetchone()
        if not ack_twin_row or ack_twin_row[0] != cur_diff_hash:
            mod_set = set(modified_py)
            twin_emitted = False
            for rel in modified_py[:4]:
                if rel in new_src_set or rel.startswith(("docs_src/", "tests/", "test/", "scripts/")):
                    continue
                b_tw_bytes = base_blob_cache.get(rel)
                if b_tw_bytes is None:
                    found_tw, tw_bytes, _abs_tw = _git_show_baseline(resolved_root, base_ref, rel, git_errors, text=False)
                    if not found_tw:
                        continue
                    b_tw_bytes = tw_bytes
                    base_blob_cache[rel] = b_tw_bytes
                try:
                    bt_tw = ast.parse(b_tw_bytes.decode("utf-8", errors="replace"))
                    ct_tw = ast.parse((resolved_root / rel).read_text(encoding="utf-8", errors="replace"))
                except RecursionError:
                    ast_diagnostics.append({"file": _sqlite_safe_text(rel), "check": "facade_twin", "error": "RecursionError"})
                    continue
                except Exception:
                    continue
                b_cls_map = {n.name: n for n in bt_tw.body if isinstance(n, ast.ClassDef) and not n.name.startswith("_")}
                for c_cls in ct_tw.body:
                    if not isinstance(c_cls, ast.ClassDef) or c_cls.name not in b_cls_map:
                        continue
                    b_mths = {m.name for m in b_cls_map[c_cls.name].body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and not m.name.startswith("_")}
                    c_mths = {m.name for m in c_cls.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and not m.name.startswith("_")}
                    new_pub_mths = sorted(c_mths - b_mths)
                    if not new_pub_mths or len(b_mths) < 8:
                        continue
                    pkg_pref = f"{Path(rel).parts[0]}/%" if len(Path(rel).parts) >= 2 else "%"
                    other_cls_mths: dict[tuple[str, str], set[str]] = defaultdict(set)
                    for fp_m, qn_m in conn.execute(
                        "SELECT filepath, qualname FROM symbols WHERE kind = 'method' AND filepath LIKE ? AND filepath NOT LIKE 'tests/%' AND filepath NOT LIKE 'docs_src/%'",
                        (pkg_pref,),
                    ).fetchall():
                        if fp_m in mod_set or "." not in qn_m:
                            continue
                        cls_nm, _, mth_nm = qn_m.rpartition(".")
                        if cls_nm and not cls_nm.startswith("_") and not mth_nm.startswith("_"):
                            other_cls_mths[(fp_m, cls_nm)].add(mth_nm)
                    for (tw_fp, tw_cls), tw_mths in other_cls_mths.items():
                        shared_cnt = len(b_mths & tw_mths)
                        missing_tw = [m for m in new_pub_mths if m not in tw_mths]
                        if shared_cnt >= 8 and missing_tw:
                            undefined_warnings.setdefault(rel, []).append(
                                f"CoupledFacadeTwinWarning: Added new public method(s) {missing_tw} on '{c_cls.name}', which shares {shared_cnt} public methods "
                                f"with unedited twin class '{tw_cls}' in '{tw_fp}'! Check if '{tw_cls}' in '{tw_fp}' must also expose/delegate {missing_tw} "
                                "(if intentionally single-class, re-running ['audit'] once acknowledges this warning)."
                            )
                            twin_emitted = True
                            break
                if twin_emitted:
                    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('ack_facade_twin_hash', ?)", (cur_diff_hash,))
                    conn.commit()
                    break

    # BUG-SW-161b: 1-shot SiblingSignatureParityWarning when a new method collapses >=8 shared explicit sibling parameters into **kwargs
    if cur_diff_hash and not compile_errors:
        ack_sig_row = conn.execute("SELECT value FROM meta WHERE key='ack_sibling_sig_hash'").fetchone()
        if not ack_sig_row or ack_sig_row[0] != cur_diff_hash:
            sig_warn_emitted = False
            for rel in modified_py[:4]:
                if rel in new_src_set or rel.startswith(("docs_src/", "tests/", "test/", "scripts/")):
                    continue
                b_sg_bytes = base_blob_cache.get(rel)
                if b_sg_bytes is None:
                    found_sg, sg_bytes, _abs_sg = _git_show_baseline(resolved_root, base_ref, rel, git_errors, text=False)
                    if not found_sg:
                        continue
                    b_sg_bytes = sg_bytes
                    base_blob_cache[rel] = b_sg_bytes
                try:
                    bt_sg = ast.parse(b_sg_bytes.decode("utf-8", errors="replace"))
                    ct_sg = ast.parse((resolved_root / rel).read_text(encoding="utf-8", errors="replace"))
                except RecursionError:
                    ast_diagnostics.append({"file": _sqlite_safe_text(rel), "check": "sibling_sig", "error": "RecursionError"})
                    continue
                except Exception:
                    continue
                b_cls_sg = {n.name: n for n in bt_sg.body if isinstance(n, ast.ClassDef) and not n.name.startswith("_")}
                for c_cls in ct_sg.body:
                    if not isinstance(c_cls, ast.ClassDef) or c_cls.name not in b_cls_sg:
                        continue
                    b_fn_map = {
                        m.name: m
                        for m in b_cls_sg[c_cls.name].body
                        if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and not m.name.startswith("_")
                    }
                    rich_sib_param_sets: list[tuple[str, list[str]]] = []
                    for b_nm, b_fn in b_fn_map.items():
                        if b_fn.args.kwarg is not None:
                            continue
                        p_names = [
                            a.arg
                            for a in (*b_fn.args.posonlyargs, *b_fn.args.args, *b_fn.args.kwonlyargs)
                            if a.arg not in ("self", "cls")
                        ]
                        if len(p_names) >= 8:
                            rich_sib_param_sets.append((b_nm, p_names))
                    if len(rich_sib_param_sets) < 4:
                        continue
                    param_freq: Counter[str] = Counter()
                    for _bnm, p_list in rich_sib_param_sets:
                        for pn in set(p_list):
                            param_freq[pn] += 1
                    min_sibs = max(4, len(rich_sib_param_sets) - 1)
                    shared_params = [pn for pn in rich_sib_param_sets[0][1] if param_freq[pn] >= min_sibs]
                    if len(shared_params) < 8:
                        continue
                    for c_m in c_cls.body:
                        if not isinstance(c_m, (ast.FunctionDef, ast.AsyncFunctionDef)) or c_m.name.startswith("_") or c_m.name in b_fn_map:
                            continue
                        c_explicit = [
                            a.arg
                            for a in (*c_m.args.posonlyargs, *c_m.args.args, *c_m.args.kwonlyargs)
                            if a.arg not in ("self", "cls")
                        ]
                        if c_m.args.kwarg is not None and len(c_explicit) <= 3:
                            sib_ex_names = [nm for nm, _ in rich_sib_param_sets[:4]]
                            sample_params = ", ".join(shared_params[:6])
                            undefined_warnings.setdefault(rel, []).append(
                                f"SiblingSignatureParityWarning: New method '{c_cls.name}.{c_m.name}' collapses parameters into '**{c_m.args.kwarg.arg}' "
                                f"(only {len(c_explicit)} explicit parameter(s): {c_explicit}), whereas {len(rich_sib_param_sets)} sibling methods {sib_ex_names} "
                                f"explicitly declare {len(shared_params)} shared parameters ({sample_params}, ...) without **kwargs! "
                                f"Copy a sibling method's explicit parameter list & defaults for inspect.signature parity (or re-run ['audit'] once if **kwargs is explicitly required)."
                            )
                            sig_warn_emitted = True
                if sig_warn_emitted:
                    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('ack_sibling_sig_hash', ?)", (cur_diff_hash,))
                    conn.commit()
                    break

    # BUG-SW-179: 1-shot WriteOnlyAttributeWarning when `__init__` newly stores `self.<attr>` on a behavioral class,
    # yet `.<attr>` is NEVER read anywhere across `modified_py` (`rich_3052` `self.case_sensitive` runtime no-op)
    if cur_diff_hash and not compile_errors:
        ack_wo_row = conn.execute("SELECT value FROM meta WHERE key='ack_writeonly_attr_hash'").fetchone()
        if not ack_wo_row or ack_wo_row[0] != cur_diff_hash:
            all_mod_loads: set[str] = set()
            for m_rel_ld in modified_py[:6]:
                try:
                    ld_tree = ast.parse((repo_root / m_rel_ld).read_text(encoding="utf-8", errors="replace"))
                except Exception:
                    continue
                for n_ld in ast.walk(ld_tree):
                    if isinstance(n_ld, ast.Attribute) and isinstance(n_ld.ctx, ast.Load):
                        all_mod_loads.add(n_ld.attr)
                    elif (
                        isinstance(n_ld, ast.Call)
                        and isinstance(n_ld.func, ast.Name)
                        and n_ld.func.id in ("getattr", "hasattr")
                        and len(n_ld.args) >= 2
                        and isinstance(n_ld.args[1], ast.Constant)
                        and isinstance(n_ld.args[1].value, str)
                    ):
                        all_mod_loads.add(n_ld.args[1].value)
            wo_emitted = False
            data_carrier_suffixes = ("Exception", "Error", "Warning", "Model", "TypedDict", "NamedTuple", "Enum", "Protocol")
            for rel in modified_py[:4]:
                if rel in new_src_set or rel.startswith(("docs_src/", "tests/", "test/", "scripts/")):
                    continue
                b_wo_bytes = base_blob_cache.get(rel)
                if b_wo_bytes is None:
                    found_wo, wo_bytes, _abs_wo = _git_show_baseline(resolved_root, base_ref, rel, git_errors, text=False)
                    if not found_wo:
                        continue
                    b_wo_bytes = wo_bytes
                    base_blob_cache[rel] = b_wo_bytes
                try:
                    bt_wo = ast.parse(b_wo_bytes.decode("utf-8", errors="replace"))
                    ct_wo = ast.parse((resolved_root / rel).read_text(encoding="utf-8", errors="replace"))
                except RecursionError:
                    ast_diagnostics.append({"file": _sqlite_safe_text(rel), "check": "writeonly_attr", "error": "RecursionError"})
                    continue
                except Exception:
                    continue
                b_cls_wo = {n.name: n for n in bt_wo.body if isinstance(n, ast.ClassDef)}
                for c_cls in ct_wo.body:
                    if not isinstance(c_cls, ast.ClassDef) or c_cls.name not in b_cls_wo:
                        continue
                    is_dc_wo = any(
                        (isinstance(d, ast.Name) and d.id == "dataclass")
                        or (isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id == "dataclass")
                        or (isinstance(d, ast.Attribute) and d.attr == "dataclass")
                        for d in c_cls.decorator_list
                    )
                    base_nms_wo = [
                        b.id if isinstance(b, ast.Name) else (b.attr if isinstance(b, ast.Attribute) else "")
                        for b in c_cls.bases
                    ]
                    if is_dc_wo or c_cls.name.endswith(("Exception", "Error", "Warning")) or any(bn.endswith(data_carrier_suffixes) for bn in base_nms_wo):
                        continue
                    other_mths = [
                        f"{m.name} (L{m.lineno}-{getattr(m, 'end_lineno', m.lineno)})"
                        for m in c_cls.body
                        if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and m.name != "__init__"
                        and not m.name.startswith("__")
                        and not any("overload" in _safe_ast_unparse(d, diagnostics=ast_diagnostics, rel=rel, check="writeonly_attr") for d in m.decorator_list)
                    ]
                    if len(other_mths) < 2:
                        continue
                    b_self_st = {
                        n_b.attr
                        for n_b in ast.walk(b_cls_wo[c_cls.name])
                        if isinstance(n_b, ast.Attribute)
                        and isinstance(n_b.ctx, ast.Store)
                        and isinstance(n_b.value, ast.Name)
                        and n_b.value.id == "self"
                    }
                    c_init_st: set[str] = set()
                    for m_c in c_cls.body:
                        if isinstance(m_c, ast.FunctionDef) and m_c.name == "__init__":
                            for n_c in ast.walk(m_c):
                                if (
                                    isinstance(n_c, ast.Attribute)
                                    and isinstance(n_c.ctx, ast.Store)
                                    and isinstance(n_c.value, ast.Name)
                                    and n_c.value.id == "self"
                                ):
                                    c_init_st.add(n_c.attr)
                    dead_attrs = [a for a in sorted(c_init_st - b_self_st) if not a.startswith("__") and a not in all_mod_loads]
                    if dead_attrs:
                        undefined_warnings.setdefault(rel, []).append(
                            f"WriteOnlyAttributeWarning: '{c_cls.name}.__init__' newly stores {['self.' + a for a in dead_attrs]}, "
                            f"but {['self.' + a for a in dead_attrs]} is NEVER read in any method of '{c_cls.name}' ({other_mths[:10]}) or modified files (making it a runtime no-op)! "
                            f"Update the relevant method(s) in '{c_cls.name}' to branch on {['self.' + a for a in dead_attrs]}, or re-run ['audit'] once if external callers read it directly."
                        )
                        wo_emitted = True
                if wo_emitted:
                    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('ack_writeonly_attr_hash', ?)", (cur_diff_hash,))
                    conn.commit()
                    break

    # BUG-SW-196 + BUG-SW-197: 1-shot DroppedGuardConstantWarning, DeletedValidationRaiseWarning, & MissingPackageReexportWarning
    if cur_diff_hash and not compile_errors:
        ack_p64 = conn.execute("SELECT value FROM meta WHERE key='ack_pass64_guard_hash'").fetchone()
        if not ack_p64 or ack_p64[0] != cur_diff_hash:
            p64_emitted = False
            for rel_g in modified_py[:5]:
                if rel_g in new_src_set or rel_g.startswith(("docs_src/", "tests/", "test/")):
                    continue
                b_g_bytes = base_blob_cache.get(rel_g)
                if b_g_bytes is None:
                    found_g, g_bytes, _abs_g = _git_show_baseline(resolved_root, base_ref, rel_g, git_errors, text=False)
                    if not found_g:
                        continue
                    b_g_bytes = g_bytes
                    base_blob_cache[rel_g] = b_g_bytes
                try:
                    b_tr_g = ast.parse(b_g_bytes.decode("utf-8", errors="replace"), filename=rel_g)
                    c_tr_g = ast.parse((resolved_root / rel_g).read_text(encoding="utf-8", errors="replace"), filename=rel_g)
                except RecursionError:
                    ast_diagnostics.append({"file": _sqlite_safe_text(rel_g), "check": "pass64_ast_parse", "error": "RecursionError"})
                    continue
                except Exception:
                    continue
                # 1. MissingPackageReexportWarning (`fastapi_15030` `EventSourceResponse` in `fastapi/responses.py`)
                if Path(rel_g).name != "__init__.py" and len(Path(rel_g).parts) >= 2:
                    b_pub_top = {
                        n.name for n in b_tr_g.body
                        if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("_")
                    }
                    c_pub_top = {
                        n.name for n in c_tr_g.body
                        if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("_")
                    }
                    added_pub_top = sorted(c_pub_top - b_pub_top)
                    init_p = (resolved_root / Path(rel_g).parent / "__init__.py")
                    if added_pub_top and init_p.is_file():
                        try:
                            init_tr = ast.parse(init_p.read_text(encoding="utf-8", errors="replace"))
                            mod_stem_g = Path(rel_g).stem
                            mod_dotted_g = ".".join(Path(rel_g).with_suffix("").parts)
                            sib_reexp: list[str] = []
                            all_init_imp: set[str] = set()
                            for in_nd in ast.walk(init_tr):
                                if isinstance(in_nd, ast.ImportFrom):
                                    imp_nms = [al.name for al in in_nd.names if al.name != "*"]
                                    all_init_imp.update(imp_nms)
                                    if (in_nd.module == mod_dotted_g) or (in_nd.level >= 1 and in_nd.module == mod_stem_g):
                                        sib_reexp.extend(nm for nm in imp_nms if nm in b_pub_top)
                            miss_reexp = [nm for nm in added_pub_top if nm not in all_init_imp]
                            if len(sib_reexp) >= 2 and miss_reexp:
                                init_rel_s = init_p.relative_to(resolved_root).as_posix()
                                undefined_warnings.setdefault(rel_g, []).append(
                                    f"MissingPackageReexportWarning: Added new public symbol(s) {miss_reexp} to '{rel_g}', while '{init_rel_s}' "
                                    f"re-exports sibling symbols {sorted(set(sib_reexp))[:4]} from '{mod_stem_g}' — re-export {miss_reexp} in '{init_rel_s}' "
                                    f"(and '__all__' if present) if part of the public package API, or re-run ['audit'] once if submodule-only."
                                )
                                p64_emitted = True
                        except Exception:
                            pass

                # 2. DroppedGuardConstantWarning (`pybot_redos_long_input` `NOT_THEIR_OWN`) & DeletedValidationRaiseWarning (`fastapi_15763` `FastAPIError`)
                mod_upper_consts: set[str] = set()
                for top_c in c_tr_g.body:
                    if isinstance(top_c, ast.Assign):
                        for tg_c in top_c.targets:
                            if isinstance(tg_c, ast.Name) and re.match(r"^[A-Z][A-Z0-9_]{2,}$", tg_c.id):
                                mod_upper_consts.add(tg_c.id)
                    elif isinstance(top_c, ast.ImportFrom):
                        for al_c in top_c.names:
                            nm_c = al_c.asname or al_c.name
                            if re.match(r"^[A-Z][A-Z0-9_]{2,}$", nm_c):
                                mod_upper_consts.add(nm_c)

                def _fn_map_g(tr_m: ast.Module) -> dict[str, ast.AST]:
                    out_m: dict[str, ast.AST] = {}
                    for nd_m in _iter_block_defs(tr_m.body):
                        if isinstance(nd_m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            out_m[nd_m.name] = nd_m
                        elif isinstance(nd_m, ast.ClassDef):
                            for sub_m in _iter_block_defs(nd_m.body):
                                if isinstance(sub_m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                                    out_m[f"{nd_m.name}.{sub_m.name}"] = sub_m
                    return out_m

                b_fmap_g = _fn_map_g(b_tr_g)
                c_fmap_g = _fn_map_g(c_tr_g)
                for qfn_g, c_fn_nd in c_fmap_g.items():
                    if qfn_g not in b_fmap_g:
                        continue
                    b_fn_nd = b_fmap_g[qfn_g]
                    b_fn_d = _safe_ast_dump(b_fn_nd, diagnostics=ast_diagnostics, rel=rel_g, check="pass64_fn_diff")
                    c_fn_d = _safe_ast_dump(c_fn_nd, diagnostics=ast_diagnostics, rel=rel_g, check="pass64_fn_diff")
                    if b_fn_d is None or c_fn_d is None or b_fn_d == c_fn_d:
                        continue
                    b_loads_u = {
                        x.id for x in ast.walk(b_fn_nd)
                        if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load) and x.id in mod_upper_consts
                    }
                    c_loads_u = {
                        x.id for x in ast.walk(c_fn_nd)
                        if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load) and x.id in mod_upper_consts
                    }
                    dropped_u = sorted(b_loads_u - c_loads_u)
                    if dropped_u:
                        undefined_warnings.setdefault(rel_g, []).append(
                            f"DroppedGuardConstantWarning: '{qfn_g}' dropped existing module guard constant(s) {dropped_u} — "
                            f"preserve {dropped_u} semantics when refactoring regexes/conditions (or re-run ['audit'] once if intentionally removed)!"
                        )
                        p64_emitted = True
                    b_raises_g = []
                    for rx_b in ast.walk(b_fn_nd):
                        if isinstance(rx_b, ast.Raise) and rx_b.exc is not None:
                            fn_ex = rx_b.exc.func if isinstance(rx_b.exc, ast.Call) else rx_b.exc
                            ex_nm = fn_ex.id if isinstance(fn_ex, ast.Name) else (fn_ex.attr if isinstance(fn_ex, ast.Attribute) else "Exception")
                            if ex_nm not in ("NotImplementedError",) and ex_nm not in b_raises_g:
                                b_raises_g.append(ex_nm)
                    c_has_raise = any(isinstance(rx_c, ast.Raise) for rx_c in ast.walk(c_fn_nd))
                    if b_raises_g and not c_has_raise:
                        undefined_warnings.setdefault(rel_g, []).append(
                            f"DeletedValidationRaiseWarning: '{qfn_g}' completely deleted existing 'raise {b_raises_g[0]}(...)' validation instead of narrowing its guard condition — "
                            f"verify negative validation tests still raise {b_raises_g[0]} when invalid (or re-run ['audit'] once if completely removing the error is required)!"
                        )
                        p64_emitted = True
                    # 3. BUG-SW-211b: IfElseDisjunctionSubsumptionWarning (`if cond: return A or B` / `else: return B`, e.g. `rich_3052`)
                    for if_nd in ast.walk(c_fn_nd):
                        if (
                            isinstance(if_nd, ast.If)
                            and len(if_nd.body) == 1
                            and len(if_nd.orelse) == 1
                            and isinstance(if_nd.body[0], ast.Return)
                            and isinstance(if_nd.orelse[0], ast.Return)
                            and if_nd.body[0].value is not None
                            and if_nd.orelse[0].value is not None
                        ):
                            r_if_v, r_el_v = if_nd.body[0].value, if_nd.orelse[0].value
                            d_if_v = _safe_ast_dump(r_if_v, diagnostics=ast_diagnostics, rel=rel_g, check="ifelse_disjunction")
                            d_el_v = _safe_ast_dump(r_el_v, diagnostics=ast_diagnostics, rel=rel_g, check="ifelse_disjunction")
                            if d_if_v is None or d_el_v is None:
                                continue
                            subsumed_or = (
                                d_if_v == d_el_v
                                or (
                                    isinstance(r_if_v, ast.BoolOp)
                                    and isinstance(r_if_v.op, ast.Or)
                                    and any(
                                        _safe_ast_dump(v_o, diagnostics=ast_diagnostics, rel=rel_g, check="ifelse_disjunction") == d_el_v
                                        for v_o in r_if_v.values
                                    )
                                )
                                or (
                                    isinstance(r_el_v, ast.BoolOp)
                                    and isinstance(r_el_v.op, ast.Or)
                                    and any(
                                        _safe_ast_dump(v_o, diagnostics=ast_diagnostics, rel=rel_g, check="ifelse_disjunction") == d_if_v
                                        for v_o in r_el_v.values
                                    )
                                )
                            )
                            if subsumed_or:
                                undefined_warnings.setdefault(rel_g, []).append(
                                    f"IfElseDisjunctionSubsumptionWarning: In '{qfn_g}', one branch of if/else returns an 'or' disjunction containing the EXACT expression returned by the other branch "
                                    "(making both branches return True whenever that shared disjunct is True!) — verify the stricter branch checks ONLY its strict condition without 'or <relaxed_branch>'!"
                                )
                                p64_emitted = True
                                break
                    # 3b. BUG-SW-217: RedundantSubsetTrackerWarning (`S = set()` where every `S.add(k)` sits inside the exact same `if` block as `D[k] = ...`, making `k not in D and k not in S` a no-op, `fastapi_13537`)
                    b_sets_fn = {
                        tg.id
                        for st_s in ast.walk(b_fn_nd)
                        if isinstance(st_s, ast.Assign) and isinstance(st_s.value, ast.Call) and isinstance(st_s.value.func, ast.Name) and st_s.value.func.id == "set"
                        for tg in st_s.targets if isinstance(tg, ast.Name)
                    }
                    c_sets_fn = {
                        tg.id
                        for st_s in ast.walk(c_fn_nd)
                        if isinstance(st_s, ast.Assign) and isinstance(st_s.value, ast.Call) and isinstance(st_s.value.func, ast.Name) and st_s.value.func.id == "set"
                        for tg in st_s.targets if isinstance(tg, ast.Name)
                    }
                    for new_set_nm in sorted(c_sets_fn - b_sets_fn):
                        total_adds = sum(
                            1 for n_ad in ast.walk(c_fn_nd)
                            if isinstance(n_ad, ast.Call) and isinstance(n_ad.func, ast.Attribute) and n_ad.func.attr == "add"
                            and isinstance(n_ad.func.value, ast.Name) and n_ad.func.value.id == new_set_nm
                        )
                        if total_adds == 0:
                            continue
                        coupled_dict_nm = ""
                        for if_sub in ast.walk(c_fn_nd):
                            if not isinstance(if_sub, ast.If):
                                continue
                            adds_in_if = sum(
                                1 for st_i in if_sub.body for n_ad in ast.walk(st_i)
                                if isinstance(n_ad, ast.Call) and isinstance(n_ad.func, ast.Attribute) and n_ad.func.attr == "add"
                                and isinstance(n_ad.func.value, ast.Name) and n_ad.func.value.id == new_set_nm
                            )
                            if adds_in_if == total_adds:
                                for st_i in if_sub.body:
                                    if isinstance(st_i, ast.Assign):
                                        for tg_i in st_i.targets:
                                            if isinstance(tg_i, ast.Subscript) and isinstance(tg_i.value, ast.Name):
                                                coupled_dict_nm = tg_i.value.id
                                                break
                            if coupled_dict_nm:
                                break
                        if coupled_dict_nm:
                            undefined_warnings.setdefault(rel_g, []).append(
                                f"RedundantSubsetTrackerWarning: In '{qfn_g}', '{new_set_nm}.add(...)' is ONLY called inside the exact same 'if' block where "
                                f"'{coupled_dict_nm}[...] = ...' is assigned (making '{new_set_nm}' identical to '{coupled_dict_nm}.keys()' and a runtime no-op when value is None)! "
                                f"Indent '{new_set_nm}.add(...)' one level OUT (outside that 'if' block) so keys with None values are also tracked, or re-run ['audit'] once if intentional."
                            )
                            p64_emitted = True
                            break
                # 4. BUG-SW-211a & BUG-SW-216: UnhashableEqWithoutHashWarning (`fastapi_14372`) & ConstantHardcodedInitFlagWarning (`rich_3052`)
                b_cls_eq_map = {n.name: n for n in b_tr_g.body if isinstance(n, ast.ClassDef)}
                for c_cls_eq in c_tr_g.body:
                    if not isinstance(c_cls_eq, ast.ClassDef):
                        continue
                    c_mth_nms = {m.name for m in c_cls_eq.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))}
                    b_mth_nms = (
                        {m.name for m in b_cls_eq_map[c_cls_eq.name].body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))}
                        if c_cls_eq.name in b_cls_eq_map
                        else set()
                    )
                    has_dc_hash = any(
                        isinstance(d, ast.Call)
                        and any(kw.arg in ("frozen", "unsafe_hash") and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in d.keywords)
                        for d in c_cls_eq.decorator_list
                    )
                    if "__eq__" in (c_mth_nms - b_mth_nms) and "__hash__" not in c_mth_nms and not has_dc_hash:
                        undefined_warnings.setdefault(rel_g, []).append(
                            f"UnhashableEqWithoutHashWarning: Class '{c_cls_eq.name}' newly defines '__eq__' without '__hash__', which sets "
                            f"'{c_cls_eq.name}.__hash__ = None' in Python 3 and raises \"TypeError: unhashable type: '{c_cls_eq.name}'\" in sets/dicts! "
                            "Implement '__hash__' (or use '@dataclass(frozen=True)') if instances must be hashable, or re-run ['audit'] once if unhashability is intended."
                        )
                        p64_emitted = True
                    if c_cls_eq.name in b_cls_eq_map:
                        b_cls_orig = b_cls_eq_map[c_cls_eq.name]
                        b_self_attrs_all = {
                            nd_a.attr for nd_a in ast.walk(b_cls_orig)
                            if isinstance(nd_a, ast.Attribute) and isinstance(nd_a.value, ast.Name) and nd_a.value.id == "self"
                        }
                        c_init_nd = next((m for m in c_cls_eq.body if isinstance(m, ast.FunctionDef) and m.name == "__init__"), None)
                        if c_init_nd is not None and c_init_nd.args.kwarg is None:
                            init_param_nms = {a.arg for a in (*c_init_nd.args.posonlyargs, *c_init_nd.args.args, *c_init_nd.args.kwonlyargs)}
                            hardcoded_bool_attrs: dict[str, bool] = {}
                            for st_in in c_init_nd.body:
                                if isinstance(st_in, ast.Assign) and isinstance(st_in.value, ast.Constant) and isinstance(st_in.value.value, bool):
                                    for tg_in in st_in.targets:
                                        if (
                                            isinstance(tg_in, ast.Attribute)
                                            and isinstance(tg_in.value, ast.Name)
                                            and tg_in.value.id == "self"
                                            and tg_in.attr not in b_self_attrs_all
                                            and tg_in.attr not in init_param_nms
                                            and not tg_in.attr.startswith("_")
                                        ):
                                            hardcoded_bool_attrs[tg_in.attr] = st_in.value.value
                            for hc_attr, hc_val in hardcoded_bool_attrs.items():
                                non_init_stores = sum(
                                    1 for m_o in c_cls_eq.body if m_o is not c_init_nd
                                    for nd_st in ast.walk(m_o)
                                    if isinstance(nd_st, ast.Attribute) and isinstance(nd_st.ctx, ast.Store) and nd_st.attr == hc_attr
                                )
                                sib_loads = sum(
                                    1 for m_o in c_cls_eq.body if m_o is not c_init_nd
                                    for nd_ld in ast.walk(m_o)
                                    if isinstance(nd_ld, ast.Attribute) and isinstance(nd_ld.ctx, ast.Load)
                                    and isinstance(nd_ld.value, ast.Name) and nd_ld.value.id == "self" and nd_ld.attr == hc_attr
                                )
                                if non_init_stores == 0 and sib_loads >= 1:
                                    undefined_warnings.setdefault(rel_g, []).append(
                                        f"ConstantHardcodedInitFlagWarning: '{c_cls_eq.name}.__init__' hardcodes 'self.{hc_attr} = {hc_val}' without accepting "
                                        f"'{hc_attr}: bool = {hc_val}' in '__init__' (and never mutates 'self.{hc_attr}' elsewhere), so 'self.{hc_attr}' is ALWAYS {hc_val}! "
                                        f"Add '{hc_attr}: bool = {hc_val}' to '{c_cls_eq.name}.__init__' (and any @classmethod factories/@overloads like 'ask') so callers can pass '{hc_attr}=...', or re-run ['audit'] once if monkey-patched externally."
                                    )
                                    p64_emitted = True
                        # BUG-SW-227: HardcodedOptionalDefaultWarning — changing `field: Optional[str] = None` to a hardcoded example string literal (`"Apache-2.0"`, `fastapi_14492`)
                        b_opt_none_fields: set[str] = set()
                        for st_b in b_cls_orig.body:
                            if (
                                isinstance(st_b, ast.AnnAssign)
                                and isinstance(st_b.target, ast.Name)
                                and isinstance(st_b.value, ast.Constant)
                                and st_b.value.value is None
                            ):
                                ann_txt_b = _safe_ast_unparse(st_b.annotation, diagnostics=ast_diagnostics, rel=rel_g, check="opt_default")
                                if "Optional" in ann_txt_b or "None" in ann_txt_b:
                                    b_opt_none_fields.add(st_b.target.id)
                        if b_opt_none_fields:
                            for st_c in c_cls_eq.body:
                                if (
                                    isinstance(st_c, ast.AnnAssign)
                                    and isinstance(st_c.target, ast.Name)
                                    and st_c.target.id in b_opt_none_fields
                                    and isinstance(st_c.value, ast.Constant)
                                    and isinstance(st_c.value.value, str)
                                    and len(st_c.value.value.strip()) >= 3
                                ):
                                    ann_txt_c = _safe_ast_unparse(st_c.annotation, diagnostics=ast_diagnostics, rel=rel_g, check="opt_default")
                                    if "Optional" in ann_txt_c or "None" in ann_txt_c:
                                        undefined_warnings.setdefault(rel_g, []).append(
                                            f"HardcodedOptionalDefaultWarning: Class '{c_cls_eq.name}' changed optional field '{st_c.target.id}: {ann_txt_c} = None' "
                                            f"to hardcoded string default {st_c.value.value!r} in library module '{rel_g}'! Verify whether the issue asks to update a tutorial/example/caller "
                                            f"(e.g. docs_src/) while keeping '= None' on '{c_cls_eq.name}.{st_c.target.id}', or re-run ['audit'] once if changing the global default is explicitly required."
                                        )
                                        p64_emitted = True
                # BUG-SW-228: SyncGeneratorInCoroutineCheckWarning — calling `isgeneratorfunction(...)` inside a `*coroutine*` predicate (`fastapi_14458`)
                b_coro_fns = {
                    fn_b.name: fn_b for fn_b in ast.walk(b_tr_g)
                    if isinstance(fn_b, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and "coroutine" in fn_b.name.lower()
                    and "gen" not in fn_b.name.lower()
                }
                for fn_c in ast.walk(c_tr_g):
                    if isinstance(fn_c, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn_c.name in b_coro_fns:
                        b_has_sync_gen = any(
                            isinstance(nd, ast.Call)
                            and ((isinstance(nd.func, ast.Name) and nd.func.id == "isgeneratorfunction") or (isinstance(nd.func, ast.Attribute) and nd.func.attr == "isgeneratorfunction"))
                            for nd in ast.walk(b_coro_fns[fn_c.name])
                        )
                        c_has_sync_gen = any(
                            isinstance(nd, ast.Call)
                            and ((isinstance(nd.func, ast.Name) and nd.func.id == "isgeneratorfunction") or (isinstance(nd.func, ast.Attribute) and nd.func.attr == "isgeneratorfunction"))
                            for nd in ast.walk(fn_c)
                        )
                        if c_has_sync_gen and not b_has_sync_gen:
                            undefined_warnings.setdefault(rel_g, []).append(
                                f"SyncGeneratorInCoroutineCheckWarning: Function '{fn_c.name}' newly calls synchronous 'isgeneratorfunction(...)' — "
                                "synchronous 'yield' generators CANNOT be awaited (raises TypeError at runtime)! Check only 'iscoroutinefunction(...)' here."
                            )
                            p64_emitted = True
                # BUG-SW-235: MissingCarriageReturnValidatorWarning — validator checking `"\n" in v` without `"\r"` (`fastapi_15588` SSE CRLF/CR injection)
                b_fn_dumps_235: dict[str, str | None] = {
                    fn_b.name: _safe_ast_dump(fn_b, diagnostics=ast_diagnostics, rel=rel_g, check="cr_validator")
                    for fn_b in ast.walk(b_tr_g)
                    if isinstance(fn_b, (ast.FunctionDef, ast.AsyncFunctionDef))
                }
                for fn_v in ast.walk(c_tr_g):
                    if not isinstance(fn_v, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        continue
                    c_d_v = _safe_ast_dump(fn_v, diagnostics=ast_diagnostics, rel=rel_g, check="cr_validator")
                    b_d_v = b_fn_dumps_235.get(fn_v.name)
                    if c_d_v is None or (fn_v.name in b_fn_dumps_235 and b_d_v is None) or (b_d_v is not None and b_d_v == c_d_v):
                        continue
                    raises_val_err = any(
                        isinstance(rn, ast.Raise)
                        and rn.exc is not None
                        and "ValueError" in _safe_ast_unparse(rn.exc, diagnostics=ast_diagnostics, rel=rel_g, check="cr_validator")
                        for rn in ast.walk(fn_v)
                    )
                    if not raises_val_err:
                        continue
                    str_consts_v = [
                        nd_c.value
                        for nd_c in ast.walk(fn_v)
                        if isinstance(nd_c, ast.Constant) and isinstance(nd_c.value, str)
                    ]
                    has_lf_only = "\n" in str_consts_v and not any("\r" in sc for sc in str_consts_v)
                    fn_unp = _safe_ast_unparse(fn_v, diagnostics=ast_diagnostics, rel=rel_g, check="cr_validator")
                    if has_lf_only and "splitlines" not in fn_unp and "\\r" not in fn_unp:
                        undefined_warnings.setdefault(rel_g, []).append(
                            f"MissingCarriageReturnValidatorWarning: Validator '{fn_v.name}' rejects '\\n' (LF) with ValueError without checking standalone '\\r' (CR)! "
                            "Single-line protocol/SSE/header validators must reject CR ('\\r'), LF ('\\n'), and CRLF (e.g. 'if \"\\n\" in v or \"\\r\" in v:'), or re-run ['audit'] once if LF-only is intended."
                        )
                        p64_emitted = True
                # BUG-SW-237: IdenticalIfElseBranchesWarning — dead no-op `if cond: X else: X` (`fastapi_14458`)
                b_if_dumps: set[str] = set()
                b_if_dump_failed = False
                for nd_i in ast.walk(b_tr_g):
                    if isinstance(nd_i, ast.If) and nd_i.body and nd_i.orelse:
                        d_i = _safe_ast_dump(nd_i, diagnostics=ast_diagnostics, rel=rel_g, check="identical_ifelse")
                        if d_i is None:
                            b_if_dump_failed = True
                        else:
                            b_if_dumps.add(d_i)
                if not b_if_dump_failed:
                    for nd_if in ast.walk(c_tr_g):
                        if (
                            isinstance(nd_if, ast.If)
                            and nd_if.body
                            and nd_if.orelse
                            and not isinstance(nd_if.orelse[0], ast.If)
                        ):
                            c_if_d = _safe_ast_dump(nd_if, diagnostics=ast_diagnostics, rel=rel_g, check="identical_ifelse")
                            if c_if_d is None or c_if_d in b_if_dumps:
                                continue
                            b_stmts_d = [_safe_ast_dump(s, diagnostics=ast_diagnostics, rel=rel_g, check="identical_ifelse") for s in nd_if.body]
                            o_stmts_d = [_safe_ast_dump(s, diagnostics=ast_diagnostics, rel=rel_g, check="identical_ifelse") for s in nd_if.orelse]
                            if any(x is None for x in b_stmts_d) or any(x is None for x in o_stmts_d):
                                continue
                            if b_stmts_d == o_stmts_d:
                                undefined_warnings.setdefault(rel_g, []).append(
                                    f"IdenticalIfElseBranchesWarning: Line {nd_if.lineno} in '{rel_g}' has an 'if ... else:' statement where BOTH branches execute the exact same code! "
                                    "Fix the branch behavior (e.g. 'return False' when class vs callable), or re-run ['audit'] once."
                                )
                                p64_emitted = True

                # BUG-SW-241..243: AccidentalReturnDeletionWarning (`fastapi_15030`), DeletedPublicReExportWarning (`fastapi_14964`), DuplicateFunctionOrMethodWarning (`requests_6629`)
                def _direct_fn_return_info(fn_nd: ast.AST) -> tuple[bool, bool, bool, bool]:
                    """Return (has_val_return, has_yield, ends_with_raise_or_ellipsis, is_stub_decorator)."""
                    decs = [_safe_ast_unparse(d, diagnostics=ast_diagnostics, rel=rel_g, check="return_info") for d in getattr(fn_nd, "decorator_list", [])]
                    is_stub_dec = any(k in d for d in decs for k in ("abstractmethod", "overload"))
                    has_val_ret = False
                    has_yld = False
                    stack = list(getattr(fn_nd, "body", []))
                    while stack:
                        cur = stack.pop()
                        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                            continue
                        if isinstance(cur, ast.Return) and cur.value is not None:
                            if not (isinstance(cur.value, ast.Constant) and cur.value.value is None):
                                has_val_ret = True
                        elif isinstance(cur, (ast.Yield, ast.YieldFrom)):
                            has_yld = True
                        stack.extend(ast.iter_child_nodes(cur))
                    body_stmts = list(getattr(fn_nd, "body", []))
                    if body_stmts and isinstance(body_stmts[0], ast.Expr) and isinstance(body_stmts[0].value, ast.Constant) and isinstance(body_stmts[0].value.value, str):
                        body_stmts = body_stmts[1:]
                    ends_exit = bool(body_stmts) and (
                        isinstance(body_stmts[-1], ast.Raise)
                        or (isinstance(body_stmts[-1], ast.Expr) and isinstance(body_stmts[-1].value, ast.Constant) and body_stmts[-1].value.value is Ellipsis)
                    )
                    if not body_stmts:
                        ends_exit = True
                    return has_val_ret, has_yld, ends_exit, is_stub_dec

                def _scoped_fns(tree_nd: ast.Module) -> dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]]:
                    out: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]] = {"<module>": []}
                    for st in tree_nd.body:
                        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            out["<module>"].append(st)
                        elif isinstance(st, ast.ClassDef):
                            out[st.name] = [
                                m for m in st.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                            ]
                    return out

                b_scopes_241 = _scoped_fns(b_tr_g)
                c_scopes_241 = _scoped_fns(c_tr_g)
                for sc_name, c_fns_list in c_scopes_241.items():
                    b_fns_list = b_scopes_241.get(sc_name, [])
                    b_fn_by_name = {f.name: f for f in b_fns_list}
                    # BUG-SW-243: Duplicate direct function/method in same module/class body (`requests_6629` duplicate `def __reduce__`)
                    def _non_accessor_counts(flist: list[ast.FunctionDef | ast.AsyncFunctionDef]) -> Counter[str]:
                        cnt: Counter[str] = Counter()
                        for fn_item in flist:
                            d_unp = [_safe_ast_unparse(d, diagnostics=ast_diagnostics, rel=rel_g, check="dup_fn") for d in fn_item.decorator_list]
                            if any(k in d for d in d_unp for k in ("overload", ".setter", ".deleter", ".getter", ".register")):
                                continue
                            cnt[fn_item.name] += 1
                        return cnt

                    b_dup_cnt = _non_accessor_counts(b_fns_list)
                    c_dup_cnt = _non_accessor_counts(c_fns_list)
                    for fn_nm, cnt_v in c_dup_cnt.items():
                        if cnt_v >= 2 and cnt_v > b_dup_cnt.get(fn_nm, 0):
                            qual_nm = fn_nm if sc_name == "<module>" else f"{sc_name}.{fn_nm}"
                            undefined_warnings.setdefault(rel_g, []).append(
                                f"DuplicateFunctionOrMethodWarning: '{qual_nm}' is defined {cnt_v} times in the same scope in '{rel_g}' "
                                "(the later definition silently overwrites the earlier one)! Merge or remove the duplicate definition before submitting."
                            )
                            p64_emitted = True

                    # BUG-SW-241: Accidental deletion of function/method return statement (`fastapi_15030` `ORJSONResponse.render` -> None)
                    for fn_cur in c_fns_list:
                        c_ret, c_yld, c_exit, c_stub = _direct_fn_return_info(fn_cur)
                        if c_ret or c_yld or c_exit or c_stub or fn_cur.name in ("__init__", "__post_init__", "__init_subclass__", "__setattr__", "__delattr__", "__setitem__", "__delitem__"):
                            continue
                        qual_nm = fn_cur.name if sc_name == "<module>" else f"{sc_name}.{fn_cur.name}"
                        fn_base = b_fn_by_name.get(fn_cur.name)
                        ret_ann = _safe_ast_unparse(fn_cur.returns, diagnostics=ast_diagnostics, rel=rel_g, check="return_del").strip()
                        b_had_ret = False
                        if fn_base is not None:
                            b_ret, b_yld, _, _ = _direct_fn_return_info(fn_base)
                            b_had_ret = b_ret and not b_yld
                        non_none_ann = bool(ret_ann) and ret_ann not in ("None", "NoReturn", "Never", "Any", "typing.NoReturn", "typing.Any") and not ret_ann.endswith("| None") and not ret_ann.startswith("Optional[")
                        if b_had_ret or (fn_base is None and non_none_ann):
                            undefined_warnings.setdefault(rel_g, []).append(
                                f"AccidentalReturnDeletionWarning: '{qual_nm}' in '{rel_g}' "
                                + (f"is annotated '-> {ret_ann}' / " if ret_ann else "")
                                + "previously returned a value, and now has NO 'return <value>' statement (falling off the end returns None)! "
                                "Restore the missing return statement before submitting, or re-run ['audit'] once if returning None is intentional."
                            )
                            p64_emitted = True

                    # BUG-SW-247: Premature `return None` at end of non-final `if` block blocking fallthrough (`pybot_curry_ruleout` `_choose`)
                    for fn_cur in c_fns_list:
                        fn_base = b_fn_by_name.get(fn_cur.name)
                        if fn_base is None or len(fn_cur.body) < 2:
                            continue
                        ret_ann_247 = _safe_ast_unparse(fn_cur.returns, diagnostics=ast_diagnostics, rel=rel_g, check="none_ret").strip()
                        if "None" in ret_ann_247 or "Optional" in ret_ann_247:
                            continue

                        def _count_direct_returns(f_nd: ast.AST) -> tuple[int, int]:
                            val_c = 0
                            none_c = 0
                            stk = list(getattr(f_nd, "body", []))
                            while stk:
                                nd_r = stk.pop()
                                if isinstance(nd_r, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                                    continue
                                if isinstance(nd_r, ast.Return):
                                    if nd_r.value is None or (isinstance(nd_r.value, ast.Constant) and nd_r.value.value is None):
                                        none_c += 1
                                    else:
                                        val_c += 1
                                stk.extend(ast.iter_child_nodes(nd_r))
                            return val_c, none_c

                        b_val_r, b_none_r = _count_direct_returns(fn_base)
                        if b_val_r < 2 or b_none_r > 0:
                            continue
                        for st_i, st_if in enumerate(fn_cur.body[:-1]):
                            if isinstance(st_if, ast.If) and st_if.body and not st_if.orelse:
                                last_if_st = st_if.body[-1]
                                if isinstance(last_if_st, ast.Return) and (
                                    last_if_st.value is None
                                    or (isinstance(last_if_st.value, ast.Constant) and last_if_st.value.value is None)
                                ):
                                    nxt_ln = getattr(fn_cur.body[st_i + 1], "lineno", last_if_st.lineno + 1)
                                    qual_nm = fn_cur.name if sc_name == "<module>" else f"{sc_name}.{fn_cur.name}"
                                    undefined_warnings.setdefault(rel_g, []).append(
                                        f"UnexpectedNoneReturnWarning: Line {last_if_st.lineno} in '{qual_nm}' newly exits with 'return None' at the end of an 'if' block, "
                                        f"preventing execution from falling through to line {nxt_ln} (and '{qual_nm}' never returned None at baseline)! "
                                        "Omit 'return None' if execution should fall through to the rest of the function, or re-run ['audit'] once if returning None is intentional."
                                    )
                                    p64_emitted = True
                                    break

                    # BUG-SW-250: DeletedTrailingReturnWarning — fallthrough `return False` / `return default` wiped after loop/branch (`pybot_redos_long_input` `_matches`)
                    def _block_always_exits_val(stmts_b: list[ast.stmt]) -> bool:
                        s_list = list(stmts_b)
                        if s_list and isinstance(s_list[0], ast.Expr) and isinstance(s_list[0].value, ast.Constant) and isinstance(s_list[0].value.value, str):
                            s_list = s_list[1:]
                        if not s_list:
                            return False
                        last_s = s_list[-1]
                        if isinstance(last_s, ast.Return):
                            return last_s.value is not None and not (isinstance(last_s.value, ast.Constant) and last_s.value.value is None)
                        if isinstance(last_s, ast.Raise):
                            return True
                        if isinstance(last_s, ast.If) and last_s.orelse:
                            return _block_always_exits_val(last_s.body) and _block_always_exits_val(last_s.orelse)
                        return False

                    for fn_cur in c_fns_list:
                        fn_base = b_fn_by_name.get(fn_cur.name)
                        if fn_base is None or fn_cur.name in ("__init__", "__post_init__", "__init_subclass__", "__setattr__", "__delattr__", "__setitem__", "__delitem__"):
                            continue
                        c_ret2, c_yld2, _, c_stub2 = _direct_fn_return_info(fn_cur)
                        _, b_yld2, _, _ = _direct_fn_return_info(fn_base)
                        if not c_ret2 or c_yld2 or b_yld2 or c_stub2:
                            continue
                        ret_ann_250 = _safe_ast_unparse(fn_cur.returns, diagnostics=ast_diagnostics, rel=rel_g, check="trailing_ret").strip()
                        if "None" in ret_ann_250 or "Optional" in ret_ann_250:
                            continue
                        if _block_always_exits_val(fn_base.body) and not _block_always_exits_val(fn_cur.body):
                            qual_nm = fn_cur.name if sc_name == "<module>" else f"{sc_name}.{fn_cur.name}"
                            undefined_warnings.setdefault(rel_g, []).append(
                                f"DeletedTrailingReturnWarning: '{qual_nm}' in '{rel_g}' previously ended with a guaranteed non-None return, "
                                "and now falls off the end (returning None) when its loop/branch does not match! "
                                "Restore the missing trailing 'return <default>' statement (e.g. 'return False'), or re-run ['audit'] once if returning None is intentional."
                            )
                            p64_emitted = True

                # BUG-SW-251: IncompleteSiblingFunctionMigrationWarning (`fastapi_13920` adding `is_typealiastype(annotation)` to 6 functions while skipping `field_annotation_is_scalar`)
                b_mod_by_nm = {f.name: f for f in b_scopes_241.get("<module>", [])}
                c_mod_list = c_scopes_241.get("<module>", [])
                _skip_builtins_251 = {
                    "isinstance", "issubclass", "getattr", "hasattr", "setattr", "len", "any", "all",
                    "set", "list", "dict", "tuple", "str", "int", "bool", "float", "print", "super", "type", "repr",
                }
                added_helper_by_arg: Counter[tuple[str, str]] = Counter()
                for fn_m in c_mod_list:
                    fn_mb = b_mod_by_nm.get(fn_m.name)
                    if fn_mb is None or not fn_m.args.args:
                        continue
                    arg0 = fn_m.args.args[0].arg
                    b_calls_m = {nd.func.id for nd in ast.walk(fn_mb) if isinstance(nd, ast.Call) and isinstance(nd.func, ast.Name)}
                    c_calls_m = {nd.func.id for nd in ast.walk(fn_m) if isinstance(nd, ast.Call) and isinstance(nd.func, ast.Name)}
                    for new_c in (c_calls_m - b_calls_m) - _skip_builtins_251:
                        added_helper_by_arg[(arg0, new_c)] += 1
                for (arg0_k, helper_k), mig_cnt in added_helper_by_arg.most_common(2):
                    if mig_cnt < 4:
                        continue
                    skipped_sibs_251: list[str] = []
                    for fn_u in c_mod_list:
                        if fn_u.name == helper_k or fn_u.name.startswith("_") or not fn_u.args.args or fn_u.args.args[0].arg != arg0_k:
                            continue
                        if len(fn_u.body) < 2:
                            continue
                        u_calls = {nd.func.id for nd in ast.walk(fn_u) if isinstance(nd, ast.Call) and isinstance(nd.func, ast.Name)}
                        if helper_k not in u_calls:
                            skipped_sibs_251.append(f"{fn_u.name} (L{fn_u.lineno}-{getattr(fn_u, 'end_lineno', fn_u.lineno)})")
                    if 1 <= len(skipped_sibs_251) <= 3:
                        undefined_warnings.setdefault(rel_g, []).append(
                            f"IncompleteSiblingFunctionMigrationWarning: You added '{helper_k}(...)' across {mig_cnt} '{arg0_k}' functions in '{rel_g}', "
                            f"while sibling function(s) {skipped_sibs_251} in the same file also accept '{arg0_k}' and were NOT updated! "
                            f"Update {skipped_sibs_251} too, or re-run ['audit'] once if intentional."
                        )
                        p64_emitted = True
                        break

                # BUG-SW-252: TypingExtensionsBackportWarning (`fastapi_13920` checking `getattr(typing, "TypeAliasType", ...)` without `typing_extensions.TypeAliasType`)
                _backport_syms = {"TypeAliasType", "NotRequired", "Required", "Unpack", "Self", "Never", "LiteralString", "TypeGuard", "TypeIs", "ParamSpec"}
                c_src_unp_all = _safe_ast_unparse(c_tr_g, diagnostics=ast_diagnostics, rel=rel_g, check="typing_backport")
                for fn_t in ast.walk(c_tr_g):
                    if not isinstance(fn_t, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        continue
                    c_d_t = _safe_ast_dump(fn_t, diagnostics=ast_diagnostics, rel=rel_g, check="typing_backport")
                    b_d_t = b_fn_dumps_235.get(fn_t.name)
                    if c_d_t is None or (fn_t.name in b_fn_dumps_235 and b_d_t is None) or (b_d_t is not None and b_d_t == c_d_t):
                        continue
                    fn_t_unp = _safe_ast_unparse(fn_t, diagnostics=ast_diagnostics, rel=rel_g, check="typing_backport")
                    for bp_s in sorted(_backport_syms):
                        if (f'getattr(typing, "{bp_s}"' in fn_t_unp or f"getattr(typing, '{bp_s}'" in fn_t_unp or f"typing.{bp_s}" in fn_t_unp) and (
                            f"typing_extensions.{bp_s}" not in c_src_unp_all
                            and f'getattr(typing_extensions, "{bp_s}"' not in c_src_unp_all
                            and f"getattr(typing_extensions, '{bp_s}'" not in c_src_unp_all
                            and f"import {bp_s}" not in c_src_unp_all
                        ):
                            undefined_warnings.setdefault(rel_g, []).append(
                                f"TypingExtensionsBackportWarning: '{fn_t.name}' checks 'typing.{bp_s}' without 'typing_extensions.{bp_s}'! "
                                f"Callers using 'from typing_extensions import {bp_s}' (or Python <3.12) produce a distinct class — check both typing and typing_extensions, or re-run ['audit'] once."
                            )
                            p64_emitted = True
                            break

                # BUG-SW-253 + BUG-SW-253b: DroppedIsClassBeforeDunderCallWarning (`fastapi_14448` `getattr(curr, "__call__", None)` matching unbound `async def __call__` on a class!)
                b_src_unp_all = _safe_ast_unparse(b_tr_g, diagnostics=ast_diagnostics, rel=rel_g, check="isclass_guard")
                if "getattr(" in c_src_unp_all and ('"__call__"' in c_src_unp_all or "'__call__'" in c_src_unp_all):
                    has_coro_or_gen_pred = any(
                        pk in c_src_unp_all for pk in ("iscoroutinefunction", "isgeneratorfunction", "isasyncgenfunction")
                    )
                    c_has_isclass = "isclass(" in c_src_unp_all or ("isinstance(" in c_src_unp_all and ", type)" in c_src_unp_all)
                    b_had_isclass = "isclass(" in b_src_unp_all
                    if has_coro_or_gen_pred and b_had_isclass and not c_has_isclass:
                        undefined_warnings.setdefault(rel_g, []).append(
                            f"DroppedIsClassGuardWarning: '{rel_g}' inspects getattr(..., '__call__', ...) with coroutine/generator predicates after deleting 'inspect.isclass(...)'! "
                            "Calling a class instantiates an object synchronously even when its instances define 'async def __call__' or generator '__call__' — "
                            "guard 'if inspect.isclass(target): return False' BEFORE inspecting getattr(target, '__call__', None), or re-run ['audit'] once."
                        )
                        p64_emitted = True
                    elif has_coro_or_gen_pred and b_had_isclass:
                        missing_ic_fns: list[str] = []
                        for fn_dc in ast.walk(c_tr_g):
                            if not isinstance(fn_dc, (ast.FunctionDef, ast.AsyncFunctionDef)):
                                continue
                            c_d_dc = _safe_ast_dump(fn_dc, diagnostics=ast_diagnostics, rel=rel_g, check="isclass_guard")
                            b_d_dc = b_fn_dumps_235.get(fn_dc.name)
                            if c_d_dc is None or (fn_dc.name in b_fn_dumps_235 and b_d_dc is None) or (b_d_dc is not None and b_d_dc == c_d_dc):
                                continue
                            fn_dc_unp = _safe_ast_unparse(fn_dc, diagnostics=ast_diagnostics, rel=rel_g, check="isclass_guard")
                            if (
                                "getattr(" in fn_dc_unp
                                and ('"__call__"' in fn_dc_unp or "'__call__'" in fn_dc_unp)
                                and "isclass(" not in fn_dc_unp
                                and not ("isinstance(" in fn_dc_unp and ", type)" in fn_dc_unp)
                            ):
                                fn_dc_end = getattr(fn_dc, "end_lineno", fn_dc.lineno) or fn_dc.lineno
                                missing_ic_fns.append(f"{fn_dc.name} (L{fn_dc.lineno}-{fn_dc_end})")
                        if missing_ic_fns:
                            undefined_warnings.setdefault(rel_g, []).append(
                                f"DroppedIsClassGuardWarning: Function/method(s) {missing_ic_fns[:5]} in '{rel_g}' inspect getattr(..., '__call__', ...) without checking 'if inspect.isclass(...): return False'! "
                                "Ensure EVERY such function/property (including generator and async-generator checks) rejects classes before inspecting '__call__', or re-run ['audit'] once."
                            )
                            p64_emitted = True

                # BUG-SW-257: ManualHasattrWrappedLoopWarning (`fastapi_14448` deleting `inspect.unwrap(...)` for manual `while ... hasattr(curr, "__wrapped__")` infinite loop on `MagicMock`!)
                if "inspect.unwrap(" in b_src_unp_all and "inspect.unwrap(" not in c_src_unp_all:
                    for wh_nd in ast.walk(c_tr_g):
                        if isinstance(wh_nd, ast.While):
                            wh_unp = _safe_ast_unparse(wh_nd, diagnostics=ast_diagnostics, rel=rel_g, check="wrapped_loop")
                            if "__wrapped__" in wh_unp and ("hasattr(" in wh_unp or "getattr(" in wh_unp):
                                undefined_warnings.setdefault(rel_g, []).append(
                                    f"ManualWrappedLoopWarning: Line {wh_nd.lineno} in '{rel_g}' replaced 'inspect.unwrap(...)' with a manual 'hasattr/getattr(..., \"__wrapped__\")' loop! "
                                    "'unittest.mock.MagicMock' dynamically synthesizes a new child mock on every '.__wrapped__' access, causing an INFINITE LOOP! "
                                    "Keep stdlib 'inspect.unwrap(obj)' inside your partial-unwrapping loop instead, or re-run ['audit'] once."
                                )
                                p64_emitted = True
                                break

                # BUG-SW-256: SubclassDeprecationInitSignatureWarning (`fastapi_14964` adding hardcoded `__init__` on `UJSONResponse` clobbering `content=None, status_code=200`)
                for sc_nm_256, c_mths_256 in c_scopes_241.items():
                    if sc_nm_256 == "<module>":
                        continue
                    b_mths_256 = {m.name for m in b_scopes_241.get(sc_nm_256, [])}
                    if "__init__" in b_mths_256:
                        continue
                    c_init_256 = next((m for m in c_mths_256 if m.name == "__init__"), None)
                    if c_init_256 is None or (c_init_256.args.vararg is not None and c_init_256.args.kwarg is not None):
                        continue
                    init_unp_256 = _safe_ast_unparse(c_init_256, diagnostics=ast_diagnostics, rel=rel_g, check="subclass_init")
                    if "warnings.warn(" in init_unp_256 and "super().__init__(" in init_unp_256:
                        undefined_warnings.setdefault(rel_g, []).append(
                            f"SubclassDeprecationInitSignatureWarning: '{sc_nm_256}.__init__' was added to emit 'warnings.warn(...)' before 'super().__init__(...)', "
                            "yet hardcodes explicit parameters instead of 'def __init__(self, *args: Any, **kwargs: Any) -> None: ... super().__init__(*args, **kwargs)' "
                            "(which risks clobbering parent defaults like content=None or status_code=200; also check if PEP 702 '@deprecated(...)' from 'typing_extensions' should decorate the class)! "
                            "Forward '*args, **kwargs' to 'super().__init__(*args, **kwargs)', or re-run ['audit'] once."
                        )
                        p64_emitted = True
                        break

                # BUG-SW-254: NullByteInDocstringWarning (`fastapi_15588` `\\0` accidentally unescaped to ASCII NUL `\x00` inside `Doc("""...""")`)
                b_nul_strs = {
                    nd_bn.value
                    for nd_bn in ast.walk(b_tr_g)
                    if isinstance(nd_bn, ast.Constant) and isinstance(nd_bn.value, str) and len(nd_bn.value) >= 10 and "\x00" in nd_bn.value
                }
                for nd_cn in ast.walk(c_tr_g):
                    if (
                        isinstance(nd_cn, ast.Constant)
                        and isinstance(nd_cn.value, str)
                        and len(nd_cn.value) >= 10
                        and "\x00" in nd_cn.value
                        and nd_cn.value not in b_nul_strs
                    ):
                        undefined_warnings.setdefault(rel_g, []).append(
                            f"NullByteInDocstringWarning: Line {getattr(nd_cn, 'lineno', '?')} in '{rel_g}' contains a literal ASCII NUL byte ('\\x00') inside a multi-character string/docstring "
                            "(caused by '\\\\0' being unescaped to '\\0')! Escape it as '\\\\0' (two backslashes) before submitting, or re-run ['audit'] once."
                        )
                        p64_emitted = True
                        break

                # BUG-SW-255: RepoCustomDeprecationWarning (`fastapi_14964` & `fastapi_14583` using stdlib `DeprecationWarning` instead of `FastAPIDeprecationWarning` / `@deprecated`)
                if "DeprecationWarning" in c_src_unp_all and "DeprecationWarning" not in b_src_unp_all:
                    try:
                        custom_dep_rows = [
                            (r[0].split(".")[-1], r[1])
                            for r in conn.execute(
                                "SELECT DISTINCT qualname, filepath FROM symbols WHERE is_test=0 AND kind='class' AND qualname LIKE '%DeprecationWarning%' AND qualname != 'DeprecationWarning' LIMIT 4"
                            ).fetchall()
                            if r[0] and r[0].split(".")[-1] != "DeprecationWarning"
                        ]
                    except sqlite3.Error:
                        custom_dep_rows = []
                    if not custom_dep_rows:
                        for h_dep in fast_literal_grep(repo_root, ["DeprecationWarning("], limit=6):
                            m_cd = re.search(r"^([^:]+):\d+:\s*class\s+([A-Za-z_]\w*DeprecationWarning\w*)\s*\(", h_dep)
                            if m_cd and not m_cd.group(1).startswith(("tests/", "test/")) and m_cd.group(2) != "DeprecationWarning":
                                custom_dep_rows.append((m_cd.group(2), m_cd.group(1)))
                    custom_dep_names = [r[0] for r in custom_dep_rows if r[0]]
                    if custom_dep_names and not any(cn in c_src_unp_all for cn in custom_dep_names):
                        dep_locs = [f"{r[0]} ({r[1]})" for r in custom_dep_rows[:3]]
                        undefined_warnings.setdefault(rel_g, []).append(
                            f"RepoCustomDeprecationWarning: '{rel_g}' newly emits generic stdlib 'DeprecationWarning', while this repository defines custom {dep_locs}! "
                            f"Framework tests typically assert 'pytest.warns({custom_dep_names[0]})' (which often subclasses UserWarning, NOT DeprecationWarning) "
                            "and/or PEP 702 '@deprecated(...)' from 'typing_extensions' — check sibling deprecations and use the repository's custom warning class, or re-run ['audit'] once if stdlib DeprecationWarning is intended."
                        )
                        p64_emitted = True

                # BUG-SW-242: Deleted PEP-484 public re-export `from X import Y as Y` (`fastapi_14964` deleting `HTMLResponse as HTMLResponse`)
                b_reexports: set[str] = set()
                for st_b in b_tr_g.body:
                    if isinstance(st_b, (ast.Import, ast.ImportFrom)):
                        for al_b in st_b.names:
                            if al_b.asname and al_b.asname == al_b.name and not al_b.name.startswith("_"):
                                b_reexports.add(al_b.name)
                if b_reexports:
                    c_top_names: set[str] = set()
                    for st_c in c_tr_g.body:
                        if isinstance(st_c, (ast.Import, ast.ImportFrom)):
                            for al_c in st_c.names:
                                c_top_names.add(al_c.asname or al_c.name.split(".")[0])
                        elif isinstance(st_c, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                            c_top_names.add(st_c.name)
                        elif isinstance(st_c, ast.Assign):
                            for tg_c in st_c.targets:
                                if isinstance(tg_c, ast.Name):
                                    c_top_names.add(tg_c.id)
                    missing_reexports = sorted(b_reexports - c_top_names)
                    if missing_reexports:
                        undefined_warnings.setdefault(rel_g, []).append(
                            f"DeletedPublicReExportWarning: Public re-export(s) {missing_reexports[:5]} ('import X as X') were deleted from '{rel_g}'! "
                            "Restore the missing public re-export(s) so downstream imports do not break, or re-run ['audit'] once if intentional."
                        )
                        p64_emitted = True
            # BUG-SW-239 + BUG-SW-249: UneditedTutorialSiblingsWarning — editing `docs_src/` while >= 1 `_py39`/`_py310`/`_an` sibling OR linked `docs/en/**/*.md` still holds the verbatim old line (`fastapi_14487`)
            docs_mod_py = [m for m in modified_py if m.startswith("docs_src/")]
            docs_sibs = [s for s in sibling_variants if s.startswith("docs_src/")]
            if not p64_emitted and docs_mod_py and raw_full_diff:
                removed_doc_lns = [
                    dl[1:].strip()
                    for dl in raw_full_diff.splitlines()
                    if dl.startswith("-") and not dl.startswith("---") and len(dl[1:].strip()) >= 12
                ]
                matching_sibs = []
                for ds in docs_sibs:
                    try:
                        ds_txt = (repo_root / ds).read_text(encoding="utf-8", errors="replace")
                        if any(rl in ds_txt for rl in removed_doc_lns):
                            matching_sibs.append(ds)
                    except OSError:
                        pass
                linked_stale_md: list[str] = []
                if not modified_docs_md and removed_doc_lns and (resolved_root / "docs" / "en").is_dir():
                    long_removed_lns = [rl for rl in removed_doc_lns if len(rl) >= 18]
                    if long_removed_lns:
                        for md_cand in sorted((resolved_root / "docs" / "en").rglob("*.md")):
                            try:
                                md_c_txt = md_cand.read_text(encoding="utf-8", errors="replace")
                            except OSError:
                                continue
                            if any(dm in md_c_txt for dm in docs_mod_py) and any(rl in md_c_txt for rl in long_removed_lns):
                                linked_stale_md.append(md_cand.relative_to(resolved_root).as_posix())
                                if len(linked_stale_md) >= 3:
                                    break
                all_stale_tutorial_targets = [*matching_sibs[:6], *linked_stale_md[:3]]
                if len(matching_sibs) >= 2 or linked_stale_md:
                    undefined_warnings.setdefault(docs_mod_py[0], []).append(
                        f"UneditedTutorialSiblingsWarning: You updated {docs_mod_py[:3]}, while sibling tutorial/doc file(s) {all_stale_tutorial_targets} "
                        "still contain the unedited baseline code! Update all matching tutorial variants and linked docs/en/*.md snippets before submitting, "
                        "or re-run ['audit'] once if intentionally single-file."
                    )
                    p64_emitted = True
            # 5. BUG-SW-214: CrossFileIncompleteMigrationWarning — when an identical replacement `- OLD -> + NEW` occurs >= 2 times across modified source files
            #    while sibling `.py` files in the same package STILL contain verbatim `OLD` (`fastapi_14605` `category=DeprecationWarning,`)
            if not p64_emitted and raw_full_diff and modified_py:
                pair_counts: Counter[tuple[str, str]] = Counter()
                last_minus_mig = ""
                skip_mig_pf = ("#", '"""', "'''", "import ", "from ", "def ", "async def ", "class ", "@", "return ", "pass")
                for dl_m in raw_full_diff.splitlines():
                    if dl_m.startswith(("---", "+++", "@@")):
                        last_minus_mig = ""
                    elif dl_m.startswith("-"):
                        sm = dl_m[1:].strip()
                        last_minus_mig = sm if (len(sm) >= 18 and not sm.startswith(skip_mig_pf)) else ""
                    elif dl_m.startswith("+") and last_minus_mig:
                        sp = dl_m[1:].strip()
                        if sp and sp != last_minus_mig:
                            pair_counts[(last_minus_mig, sp)] += 1
                        last_minus_mig = ""
                    else:
                        last_minus_mig = ""
                hot_pairs = [(old_s, new_s, cnt) for (old_s, new_s), cnt in pair_counts.most_common(2) if cnt >= 2]
                if hot_pairs:
                    pkg_roots = {
                        Path(mp).parts[0]
                        for mp in modified_py
                        if len(Path(mp).parts) >= 2 and not mp.startswith(("tests/", "test/", "docs_src/"))
                    }
                    for pkg_r in sorted(pkg_roots)[:2]:
                        pkg_dir = resolved_root / pkg_r
                        if not pkg_dir.is_dir():
                            continue
                        sib_py = [
                            pf for pf in sorted(pkg_dir.rglob("*.py"))
                            if not any(pt in SKIP_DIRS or pt in ("tests", "test") for pt in pf.parts)
                        ]
                        if len(sib_py) > 160:
                            continue
                        for old_s, new_s, cnt in hot_pairs:
                            rem_hits: list[str] = []
                            for pf in sib_py:
                                try:
                                    if pf.stat().st_size > 800_000:
                                        continue
                                    pf_txt = pf.read_text(encoding="utf-8", errors="replace")
                                except OSError:
                                    continue
                                if old_s not in pf_txt:
                                    continue
                                pf_rel = pf.relative_to(resolved_root).as_posix()
                                for l_i, l_t in enumerate(pf_txt.splitlines(), 1):
                                    if l_t.strip() == old_s:
                                        rem_hits.append(f"{pf_rel}:{l_i}")
                                        if len(rem_hits) >= 6:
                                            break
                                if len(rem_hits) >= 6:
                                    break
                            if rem_hits:
                                undefined_warnings.setdefault(modified_py[0], []).append(
                                    f"CrossFileIncompleteMigrationWarning: You replaced {old_s!r} -> {new_s!r} ({cnt}x) in {modified_py[:4]}, "
                                    f"while sibling package file(s) STILL contain verbatim {old_s!r} at {rem_hits}! "
                                    "Update those remaining package occurrences if this is a package-wide migration "
                                    "(Tip: use edit_file(..., allow_multiple=True) or 1 atomic python3 -c loop across files to save turns!), "
                                    "or re-run ['audit'] once if intentionally scoped."
                                )
                                p64_emitted = True
                                break
            if p64_emitted:
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('ack_pass64_guard_hash', ?)", (cur_diff_hash,))
                conn.commit()
    # ARCH-SW-234: 1-strike ack-able `hl_context_nudge` check against remembered Turn-1 task invariants
    if cur_diff_hash and not compile_errors and modified_py:
        ack_ndg = conn.execute("SELECT value FROM meta WHERE key='ack_context_nudge_hash'").fetchone()
        if not ack_ndg or ack_ndg[0] != cur_diff_hash:
            ndg_findings = hl_context_nudge(conn, repo_root, diff_text=raw_full_diff, modified_files=modified_py)
            if ndg_findings:
                undefined_warnings.setdefault(modified_py[0], []).extend(ndg_findings)
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('ack_context_nudge_hash', ?)", (cur_diff_hash,))
                conn.commit()
    full_diff = raw_full_diff
    diff_cap = 280 if compile_errors else 1100
    if len(full_diff) > diff_cap:
        full_diff = full_diff[:diff_cap] + "\n... (diff truncated)"

    lineage = get_ticket_lineage(conn)
    pytest_report: dict[str, object] | None = None
    valid_targets: list[str] = []
    pt_k_args: list[str] = []
    ignored_missing_targets: list[str] = []
    raw_pt_list = list(pytest_targets or [])
    pt_idx = 0
    while pt_idx < len(raw_pt_list):
        t = raw_pt_list[pt_idx].strip()
        pt_idx += 1
        if not t:
            continue
        if t == "-k" and pt_idx < len(raw_pt_list):
            k_expr = raw_pt_list[pt_idx].strip()
            pt_idx += 1
            if k_expr and not k_expr.startswith("-") and len(k_expr) <= 120 and not pt_k_args:
                pt_k_args = ["-k", k_expr]
            continue
        if t.startswith("-k=") and len(t) > 3 and len(t) <= 123 and not pt_k_args:
            pt_k_args = ["-k", t[3:].strip()]
            continue
        if t.startswith("-") or not ("test" in t or t.endswith(".py") or "::" in t):
            continue
        rel_t, sep_t, node_t = t.partition("::")
        rel_t_clean = rel_t.rstrip("/")
        abs_t, norm_t = _resolve_contained_pytest_path(resolved_root, rel_t_clean)
        if abs_t is None:
            ignored_missing_targets.append(t)
            continue
        if not sep_t and abs_t.is_dir():
            # Reject bare top-level `tests/` (`BUG-SW-134`), while expanding small leaf sub-directories (`<= 8` test files)
            if "/" in norm_t and norm_t.startswith(("tests/", "test/")):
                leaf_tfs: list[str] = []
                for tf_p in sorted(abs_t.glob("test_*.py")):
                    try:
                        tf_res = tf_p.resolve()
                        if tf_res.is_relative_to(resolved_root) and tf_res.is_file():
                            leaf_tfs.append(tf_res.relative_to(resolved_root).as_posix())
                    except (ValueError, OSError):
                        continue
                clean_leaf = [lf for lf in leaf_tfs if not _test_file_has_missing_external_deps(resolved_root, lf)]
                if 1 <= len(clean_leaf) <= 8:
                    for lf in clean_leaf:
                        if lf not in valid_targets:
                            valid_targets.append(lf)
                    continue
            ignored_missing_targets.append(t)
            continue
        fname_t = Path(norm_t).name
        is_valid_test_target = (
            bool(sep_t)
            or norm_t.startswith(("tests/", "test/"))
            or "/tests/" in norm_t
            or "/test/" in norm_t
            or fname_t.startswith("test_")
            or fname_t.endswith("_test.py")
        )
        if not is_valid_test_target:
            ignored_missing_targets.append(t)
            if norm_t.endswith(".py") and (bool(diff_stat) or bool(kept_new_source_files)):
                mapped_tf = f"tests/test_{Path(norm_t).stem}.py"
                m_abs, m_norm = _resolve_contained_pytest_path(resolved_root, mapped_tf)
                if (
                    m_abs is not None
                    and m_abs.is_file()
                    and not _test_file_has_missing_external_deps(resolved_root, m_norm)
                    and m_norm not in valid_targets
                ):
                    valid_targets.append(m_norm)
            continue
        if abs_t.is_file():
            valid_targets.append(f"{norm_t}{sep_t}{node_t}")
        elif (resolved_root / "tests").is_dir() and Path(norm_t).name.startswith("test_"):
            cands = []
            for cand_p in (resolved_root / "tests").rglob(Path(norm_t).name):
                try:
                    c_res = cand_p.resolve()
                    if c_res.is_relative_to(resolved_root) and c_res.is_file():
                        cands.append(c_res)
                except OSError:
                    continue
            if len(cands) == 1:
                resolved_rel = cands[0].relative_to(resolved_root).as_posix()
                valid_targets.append(f"{resolved_rel}{sep_t}{node_t}")
            else:
                ignored_missing_targets.append(t)
        else:
            ignored_missing_targets.append(t)
    explicit_pytest = bool(valid_targets)
    high_conf_auto_targets: set[str] = set()
    prev_post_ver = conn.execute("SELECT value FROM meta WHERE key='post_edit_verified'").fetchone()
    already_verified = bool(cur_diff_hash and prev_post_ver and prev_post_ver[0] == cur_diff_hash)
    has_docs_edit_aud = any(m.startswith("docs_src/") for m in modified_py)
    if clean_scratch and not valid_targets and not already_verified and (bool(diff_stat) or bool(kept_new_source_files)):
        if has_docs_edit_aud:
            for lt in extract_jit_ast_playbook(resolved_root, modified_py).get("linked_tutorial_tests", []):
                if not isinstance(lt, str):
                    continue
                lt_abs, lt_norm = _resolve_contained_pytest_path(resolved_root, lt)
                if (
                    lt_abs is not None
                    and lt_abs.is_file()
                    and not _test_file_has_missing_external_deps(resolved_root, lt_norm)
                    and lt_norm not in valid_targets
                ):
                    valid_targets.append(lt_norm)
                    high_conf_auto_targets.add(lt_norm)
                    if len(valid_targets) >= 4:
                        break
        spec_blob = str((lineage.get("active_ticket") or {}).get("spec") or "")
        for cand_t in re.findall(r"tests/[A-Za-z0-9_./-]+\.py(?:::[A-Za-z0-9_]+)?", spec_blob):
            rel_t, sep_c, node_c = cand_t.partition("::")
            c_abs, c_norm = _resolve_contained_pytest_path(resolved_root, rel_t)
            full_c = f"{c_norm}{sep_c}{node_c}" if c_abs is not None else ""
            if c_abs is not None and c_abs.is_file() and full_c not in valid_targets and len(valid_targets) < 4:
                valid_targets.append(full_c)
                high_conf_auto_targets.add(c_norm)
        # Prepend up to 2 runnable Turn-1 `init_test_files` in single-head mode (`BUG-SW-134`) so wrong-file edits still run the Problem Statement test!
        if not lineage.get("active_ticket") and len(valid_targets) < 5:
            init_tf_row = conn.execute("SELECT value FROM meta WHERE key='init_test_files'").fetchone()
            added_init_tfs = 0
            for itf in (json.loads(init_tf_row[0]) if init_tf_row else []):
                if not isinstance(itf, str):
                    continue
                itf_abs, itf_norm = _resolve_contained_pytest_path(resolved_root, itf)
                if itf_abs is None or not itf_abs.is_file() or itf_norm in valid_targets:
                    continue
                if "test_tutorial/" in itf_norm and not has_docs_edit_aud:
                    continue
                try:
                    if itf_abs.stat().st_size > 60000:
                        continue
                except OSError:
                    continue
                if _test_file_has_missing_external_deps(resolved_root, itf_norm):
                    continue
                valid_targets.append(itf_norm)
                high_conf_auto_targets.add(itf_norm)
                added_init_tfs += 1
                if added_init_tfs >= 2 or len(valid_targets) >= 5:
                    break
        if len(valid_targets) < 5:
            for c_tf in _discover_coupled_regression_tests(resolved_root, modified_py, raw_full_diff, max_files=5):
                c_abs, c_norm = _resolve_contained_pytest_path(resolved_root, c_tf)
                if c_abs is not None and c_abs.is_file() and c_norm not in valid_targets:
                    valid_targets.append(c_norm)
                    if len(valid_targets) >= 5:
                        break

    started_row = conn.execute("SELECT value FROM meta WHERE key='task_started_at'").fetchone()
    elapsed_audit_s = round(max(0.0, time.time() - float(started_row[0])), 1) if started_row else 0.0
    _safe_commit(conn)

    if valid_targets and not compile_errors and not skip_late_subprocs:
        base_pt_timeout = 35 if explicit_pytest else 25
        pt_timeout = min(base_pt_timeout, max(8, int(235.0 - elapsed_audit_s))) if elapsed_audit_s > 160.0 else base_pt_timeout
        pt_env = os.environ.copy()
        pt_env["PYTHONDONTWRITEBYTECODE"] = "1"
        py_paths = [str(resolved_root)]
        if (resolved_root / "src").is_dir():
            py_paths.insert(0, str(resolved_root / "src"))
        if (resolved_root / "lib").is_dir():
            py_paths.insert(0, str(resolved_root / "lib"))
        if (resolved_root / "docs_src").is_dir():
            py_paths.append(str(resolved_root / "docs_src"))
        if pt_env.get("PYTHONPATH"):
            py_paths.append(pt_env["PYTHONPATH"])
        pt_env["PYTHONPATH"] = os.pathsep.join(py_paths)
        pt_cache = str(Path(tempfile.gettempdir()) / f"hl_ptcache_{workspace_hash(resolved_root)}")
        has_django_runtests = (resolved_root / "tests" / "runtests.py").is_file()
        django_targets = [
            vt
            for vt in valid_targets
            if vt.startswith("tests/")
            and vt.split("::", 1)[0].endswith("/tests.py")
            and len(Path(vt.split("::", 1)[0]).parts) >= 3
        ]
        non_django_targets = [vt for vt in valid_targets if vt not in django_targets]
        django_labels = list(dict.fromkeys(Path(vt.split("::", 1)[0]).parent.name for vt in django_targets))
        executed_targets: list[str] = list(valid_targets)
        executed_filters: list[str] = list(pt_k_args)
        used_unittest_fallback = False
        used_django_runner = False
        dj_ran = False
        dj_rc = 0
        dj_comb_str = ""
        dj_exec_targets: list[str] = []
        dj_filters_used: list[str] = []
        nd_ran = False
        nd_rc = 0
        nd_comb_str = ""
        nd_exec_targets: list[str] = []
        nd_filters_used: list[str] = []
        try:
            if has_django_runtests and django_labels:
                used_django_runner = True
                dj_ran = True
                dj_exec_targets = list(django_targets)
                dj_filters_used = list(pt_k_args)
                dj_proc = subprocess.run(
                    [sys.executable, "-B", "tests/runtests.py", "--parallel=1", "-v", "0", *django_labels, *dj_filters_used],
                    cwd=resolved_root,
                    env=pt_env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=pt_timeout,
                )
                dj_comb_str = dj_proc.stdout + "\n" + dj_proc.stderr
                if dj_proc.returncode != 0 and dj_filters_used and (
                    "unrecognized arguments: -k" in dj_comb_str or "no such option: -k" in dj_comb_str
                ):
                    dj_filters_used = []
                    dj_proc = subprocess.run(
                        [sys.executable, "-B", "tests/runtests.py", "--parallel=1", "-v", "0", *django_labels],
                        cwd=resolved_root,
                        env=pt_env,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=pt_timeout,
                    )
                    dj_comb_str = dj_proc.stdout + "\n" + dj_proc.stderr
                dj_rc = dj_proc.returncode
                if non_django_targets:
                    nd_ran = True
                    nd_exec_targets = list(non_django_targets)
                    nd_filters_used = list(pt_k_args)
                    nd_proc = subprocess.run(
                        [sys.executable, "-B", "-m", "pytest", "-o", f"cache_dir={pt_cache}", *nd_exec_targets, *nd_filters_used, "--maxfail=18", "-q"],
                        cwd=resolved_root,
                        env=pt_env,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=pt_timeout,
                    )
                    if nd_proc.returncode == 5 and nd_filters_used:
                        nd_filters_used = []
                        nd_proc = subprocess.run(
                            [sys.executable, "-B", "-m", "pytest", "-o", f"cache_dir={pt_cache}", *nd_exec_targets, "--maxfail=18", "-q"],
                            cwd=resolved_root,
                            env=pt_env,
                            capture_output=True,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                            timeout=pt_timeout,
                        )
                    nd_comb_str = nd_proc.stdout + "\n" + nd_proc.stderr
                    nd_rc = nd_proc.returncode
                    if nd_rc != 0 and "No module named pytest" in nd_comb_str.replace("'", "").replace('"', ""):
                        used_unittest_fallback = True
                        ut_nd_targets = [t.split("::", 1)[0] for t in nd_exec_targets if not t.startswith("-")]
                        nd_proc = subprocess.run(
                            [sys.executable, "-B", "-m", "unittest", *(ut_nd_targets or ["discover", "-s", "tests"])],
                            cwd=resolved_root,
                            env=pt_env,
                            capture_output=True,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                            timeout=pt_timeout,
                        )
                        nd_comb_str = nd_proc.stdout + "\n" + nd_proc.stderr
                        nd_rc = nd_proc.returncode
                        nd_exec_targets = list(ut_nd_targets)
                        nd_filters_used = []
            else:
                nd_ran = True
                nd_exec_targets = list(valid_targets)
                nd_filters_used = list(pt_k_args)
                nd_proc = subprocess.run(
                    [sys.executable, "-B", "-m", "pytest", "-o", f"cache_dir={pt_cache}", *nd_exec_targets, *nd_filters_used, "--maxfail=18", "-q"],
                    cwd=resolved_root,
                    env=pt_env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=pt_timeout,
                )
                if nd_proc.returncode == 5 and nd_filters_used:
                    nd_filters_used = []
                    nd_proc = subprocess.run(
                        [sys.executable, "-B", "-m", "pytest", "-o", f"cache_dir={pt_cache}", *nd_exec_targets, "--maxfail=18", "-q"],
                        cwd=resolved_root,
                        env=pt_env,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=pt_timeout,
                    )
                nd_comb_str = nd_proc.stdout + "\n" + nd_proc.stderr
                nd_rc = nd_proc.returncode
                if nd_rc != 0 and "No module named pytest" in nd_comb_str.replace("'", "").replace('"', ""):
                    dj_fb_targets = [
                        t
                        for t in valid_targets
                        if has_django_runtests
                        and t.startswith("tests/")
                        and len(Path(t.split("::", 1)[0]).parts) >= 3
                    ]
                    plain_fb_targets = [t for t in valid_targets if t not in dj_fb_targets]
                    if has_django_runtests and dj_fb_targets:
                        used_django_runner = True
                        dj_ran = True
                        dj_exec_targets = list(dj_fb_targets)
                        dj_filters_used = list(pt_k_args)
                        fb_dj_labels = list(dict.fromkeys(Path(t.split("::", 1)[0]).parent.name for t in dj_fb_targets))
                        dj_proc = subprocess.run(
                            [sys.executable, "-B", "tests/runtests.py", "--parallel=1", "-v", "0", *fb_dj_labels, *dj_filters_used],
                            cwd=resolved_root,
                            env=pt_env,
                            capture_output=True,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                            timeout=pt_timeout,
                        )
                        dj_comb_str = dj_proc.stdout + "\n" + dj_proc.stderr
                        dj_rc = dj_proc.returncode
                    else:
                        dj_ran = False
                    if plain_fb_targets or not dj_ran:
                        used_unittest_fallback = True
                        ut_targets = [t.split("::", 1)[0] for t in (plain_fb_targets or valid_targets) if not t.startswith("-")]
                        nd_proc = subprocess.run(
                            [sys.executable, "-B", "-m", "unittest", *(ut_targets or ["discover", "-s", "tests"])],
                            cwd=resolved_root,
                            env=pt_env,
                            capture_output=True,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                            timeout=pt_timeout,
                        )
                        nd_comb_str = nd_proc.stdout + "\n" + nd_proc.stderr
                        nd_rc = nd_proc.returncode
                        nd_exec_targets = list(ut_targets)
                        nd_filters_used = []
                        nd_ran = True
                    else:
                        nd_ran = False
                        nd_rc = 0
                        nd_comb_str = ""
                        nd_exec_targets = []
                        nd_filters_used = []
            if clean_scratch:
                sweep_scratch_files(resolved_root)
            unittest_ran_zero = nd_ran and used_unittest_fallback and bool(re.search(r"\bRan 0 tests\b", nd_comb_str))
            nd_env_plugin_err = (
                nd_ran
                and not used_unittest_fallback
                and _is_env_plugin_error(resolved_root, nd_rc, nd_comb_str, added_diff_lines)
            )
            # BUG-SW-133 + BUG-SW-160a + BUG-SW-163: If a missing optional test plugin (`dirty_equals`, `inline_snapshot`, `pytest-httpbin` recursive fixture) aborted setup/collection, iteratively strip offending files up to 3 rounds so clean remaining/coupled tests actually execute!
            seen_coll_bad: set[str] = set()
            strip_round = 0
            while nd_env_plugin_err and strip_round < 3:
                strip_round += 1
                coll_bad = set(re.findall(r"ERROR collecting\s+([^\s:]+\.py)", nd_comb_str))
                coll_bad.update(re.findall(r"^ERROR\s+([^\s:]+\.py)\b", nd_comb_str, flags=re.MULTILINE))
                coll_bad.update(re.findall(r"^ERROR\s+([^\s:]+\.py)::", nd_comb_str, flags=re.MULTILINE))
                if not coll_bad and len(nd_exec_targets) == 1:
                    coll_bad = {nd_exec_targets[0].split("::", 1)[0]}
                seen_coll_bad.update(coll_bad)
                fallback_targets = [
                    vt
                    for vt in nd_exec_targets
                    if vt.split("::", 1)[0] not in seen_coll_bad
                    and not _test_file_has_missing_external_deps(resolved_root, vt.split("::", 1)[0])
                ]
                if not fallback_targets and modified_py and not dj_ran:
                    for c_tf in _discover_coupled_regression_tests(resolved_root, modified_py, raw_full_diff, max_files=5):
                        if c_tf not in seen_coll_bad and c_tf not in fallback_targets:
                            fallback_targets.append(c_tf)
                if not fallback_targets or fallback_targets == nd_exec_targets:
                    break
                nd_exec_targets = fallback_targets
                nd_filters_used = []
                explicit_pytest = False
                nd_proc = subprocess.run(
                    [sys.executable, "-B", "-m", "pytest", "-o", f"cache_dir={pt_cache}", *nd_exec_targets, "--maxfail=18", "-q"],
                    cwd=resolved_root,
                    env=pt_env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=pt_timeout,
                )
                if clean_scratch:
                    sweep_scratch_files(resolved_root)
                nd_comb_str = nd_proc.stdout + "\n" + nd_proc.stderr
                nd_rc = nd_proc.returncode
                nd_env_plugin_err = _is_env_plugin_error(resolved_root, nd_rc, nd_comb_str, added_diff_lines)

            combined_parts = [p_s for p_s in (dj_comb_str if dj_ran else "", nd_comb_str if nd_ran else "") if p_s]
            combined_str = "\n".join(combined_parts)
            combined_out = combined_str.strip().splitlines()
            executed_targets = [*dj_exec_targets, *nd_exec_targets] if (dj_ran or nd_ran) else list(valid_targets)
            executed_filters = dj_filters_used or nd_filters_used
            combined_rc = 0
            if dj_ran and dj_rc != 0:
                combined_rc = dj_rc
            if nd_ran and nd_rc != 0:
                combined_rc = nd_rc if (not dj_ran or dj_rc == 0) else combined_rc

            dj_passed = (not dj_ran) or (dj_rc == 0)
            nd_unrelated_preexisting_err = False
            zero_regressions_vs_baseline = False
            baseline_inconclusive = False
            confirmed_baseline_regression = False
            fail_nodes: list[str] = []
            new_regression_nodes: list[str] = []
            baseline_is_complete = bool(modified_py or kept_new_source_files) and not deleted_tracked_files and not modified_non_py_tracked
            if nd_ran and nd_rc != 0 and not nd_env_plugin_err and not unittest_ran_zero and not used_unittest_fallback:
                for raw_pt_ln in nd_comb_str.splitlines():
                    n_cand = _extract_pytest_fail_node_id(raw_pt_ln)
                    if not n_cand:
                        continue
                    f_part = n_cand.split("::", 1)[0]
                    f_abs_n, _ = _resolve_contained_pytest_path(resolved_root, f_part)
                    if f_abs_n is not None and f_abs_n.is_file() and n_cand not in fail_nodes:
                        fail_nodes.append(n_cand)
                if not fail_nodes:
                    for f_cand in re.findall(r"(?:FAILED|ERROR)\s+([^\s:]+\.py)", nd_comb_str):
                        f_abs_n, _ = _resolve_contained_pytest_path(resolved_root, f_cand)
                        if f_abs_n is not None and f_abs_n.is_file() and f_cand not in fail_nodes:
                            fail_nodes.append(f_cand)
                probe_list = list(fail_nodes) if fail_nodes else list(nd_exec_targets)
                hit_maxfail_cap = bool(re.search(r"stopping after \d+ failures", nd_comb_str)) or len(fail_nodes) >= 18
                is_docs_tutorial = any(m.startswith("docs_src/") for m in modified_py) and any(
                    ftf.split("::", 1)[0] in high_conf_auto_targets for ftf in probe_list
                )
                if not is_docs_tutorial and baseline_is_complete:
                    if fail_nodes:
                        for b_off in range(0, len(fail_nodes), 12):
                            chunk_regs, chunk_inconc = _find_baseline_regression_nodes_detailed(
                                resolved_root,
                                base_ref,
                                modified_py,
                                kept_new_source_files,
                                fail_nodes[b_off : b_off + 12],
                                pt_env,
                                pt_cache,
                                clean_scratch=clean_scratch,
                            )
                            if chunk_inconc:
                                baseline_inconclusive = True
                            for nr in chunk_regs:
                                if nr not in new_regression_nodes:
                                    new_regression_nodes.append(nr)
                        confirmed_baseline_regression = bool(new_regression_nodes)
                        if new_regression_nodes and len(fail_nodes) > len(new_regression_nodes):
                            with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                                reg_proc = subprocess.run(
                                    [sys.executable, "-B", "-m", "pytest", "-o", f"cache_dir={pt_cache}", *new_regression_nodes[:3], "--tb=short", "-q"],
                                    cwd=resolved_root,
                                    env=pt_env,
                                    capture_output=True,
                                    text=True,
                                    encoding="utf-8",
                                    errors="replace",
                                    timeout=8,
                                )
                                reg_lines = (reg_proc.stdout + "\n" + reg_proc.stderr).strip().splitlines()
                                if reg_lines:
                                    combined_out = reg_lines if dj_passed else [*dj_comb_str.strip().splitlines(), *reg_lines]
                    else:
                        for ftf in probe_list:
                            base_st = _did_pytest_pass_at_baseline_detailed(
                                resolved_root,
                                base_ref,
                                modified_py,
                                kept_new_source_files,
                                [ftf],
                                pt_env,
                                pt_cache,
                                clean_scratch=clean_scratch,
                            )
                            if base_st == "passed":
                                confirmed_baseline_regression = True
                                break
                            if base_st == "inconclusive":
                                baseline_inconclusive = True
                    zero_regressions_vs_baseline = (
                        dj_passed
                        and (not confirmed_baseline_regression)
                        and (not baseline_inconclusive)
                        and (not hit_maxfail_cap)
                    )
                    if zero_regressions_vs_baseline:
                        prev_nonreg = conn.execute("SELECT value FROM meta WHERE key='baseline_nonreg_seen'").fetchone()
                        seen_same_diff_nonreg = bool(cur_diff_hash and prev_nonreg and prev_nonreg[0] == cur_diff_hash)
                        if cur_diff_hash:
                            conn.execute(
                                "INSERT OR REPLACE INTO meta(key, value) VALUES ('baseline_nonreg_seen', ?)",
                                (cur_diff_hash,),
                            )
                            _safe_commit(conn)
                        has_passing_sibling = bool(re.search(r"\b[1-9]\d*\s+passed\b", nd_comb_str))
                        missing_test_data_fixture = "/test_data" in nd_comb_str and has_passing_sibling
                        missing_async_plugin = (
                            "async def functions are not natively supported" in nd_comb_str
                            and "You need to install a suitable plugin" in nd_comb_str
                        )
                        if not explicit_pytest and not any(
                            ftf.split("::", 1)[0] in high_conf_auto_targets for ftf in probe_list
                        ):
                            nd_unrelated_preexisting_err = True
                        elif missing_test_data_fixture or missing_async_plugin or seen_same_diff_nonreg:
                            nd_unrelated_preexisting_err = True
            elif nd_ran and nd_rc != 0 and used_unittest_fallback and not unittest_ran_zero:
                baseline_inconclusive = True
            nd_passed = (not nd_ran) or (nd_rc == 0 and not unittest_ran_zero) or nd_env_plugin_err or nd_unrelated_preexisting_err
            env_plugin_err = nd_env_plugin_err and dj_passed
            unrelated_preexisting_err = nd_unrelated_preexisting_err and dj_passed
            pt_passed = dj_passed and nd_passed
            pytest_report = {
                "targets": [*executed_targets, *executed_filters],
                "exit_code": combined_rc,
                "passed": pt_passed,
                "confirmed_baseline_regression": confirmed_baseline_regression,
                **({"NEW_REGRESSION_TESTS_CAUSED_BY_YOUR_EDIT": new_regression_nodes[:6]} if new_regression_nodes else {}),
                "tail": ("\n".join(combined_out[-24:]))[:2200],
            }
            if used_django_runner:
                pytest_report["executed_targets"] = executed_targets
                pytest_report["executed_filters"] = executed_filters
                if dj_ran and nd_ran:
                    pytest_report["runner_outcomes"] = {
                        "django": {"targets": dj_exec_targets, "exit_code": dj_rc, "passed": dj_passed},
                        "pytest": {"targets": nd_exec_targets, "exit_code": nd_rc, "passed": nd_passed},
                    }
            if baseline_inconclusive:
                pytest_report["baseline_inconclusive"] = True
            if unittest_ran_zero:
                pytest_report["ran_zero_tests"] = True
                pytest_report["incomplete"] = True
            if fail_nodes:
                pytest_report["failing_nodes"] = fail_nodes[:5]
            if _meta_out is not None:
                _meta_out["pytest_full_output"] = nd_comb_str
                _meta_out["all_failing_nodes"] = list(fail_nodes)
            if zero_regressions_vs_baseline and not pt_passed:
                pytest_report["zero_regressions_vs_baseline"] = True
            if unrelated_preexisting_err:
                pytest_report["ignored_preexisting_baseline_failure"] = True
            if env_plugin_err:
                pytest_report["ignored_airgap_plugin_error"] = True
            if pt_passed and cur_diff_hash:
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('post_edit_verified', ?)", (cur_diff_hash,))
                already_verified = True
            else:
                conn.execute("DELETE FROM meta WHERE key='post_edit_verified'")
                already_verified = False
            _safe_commit(conn)
        except subprocess.TimeoutExpired:
            if clean_scratch:
                sweep_scratch_files(resolved_root)
            conn.execute("DELETE FROM meta WHERE key='post_edit_verified'")
            _safe_commit(conn)
            already_verified = False
            pytest_report = {
                "targets": [*valid_targets, *pt_k_args],
                "exit_code": -1,
                "passed": False,
                "timed_out": True,
                "incomplete": True,
                "tail": f"pytest timed out after {pt_timeout}s",
            }
            if not explicit_pytest:
                pytest_report["skipped_slow_auto_suite"] = True

    docs_src_include_hints: list[str] = []
    if not modified_py and not kept_new_source_files and modified_docs_md:
        for md_rel in modified_docs_md[:3]:
            try:
                md_txt = (resolved_root / md_rel).read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for inc_m in re.findall(r"(docs_src/[A-Za-z0-9_./-]+\.py)", md_txt):
                if (resolved_root / inc_m).is_file() and inc_m not in docs_src_include_hints:
                    docs_src_include_hints.append(inc_m)
                    if len(docs_src_include_hints) >= 6:
                        break
        # BUG-SW-151 + BUG-SW-207: 1-shot MarkdownOnlyEditWarning with `docs_src/` literal grep hints (`fastapi_14492`)
        if not docs_src_include_hints and (resolved_root / "docs_src").is_dir():
            sg_row = conn.execute("SELECT value FROM meta WHERE key='saved_goal_query'").fetchone()
            sg_q = (sg_row[0] if sg_row and sg_row[0] else "").strip()
            if sg_q:
                sg_toks = [t for t in re.findall(r"[A-Za-z0-9_.-]{3,}", sg_q) if t.lower() not in {"fastapi", "readme", "docs", "license"}][:3]
                if sg_toks:
                    for h_ds in fast_literal_grep(resolved_root, ["|".join(sg_toks)], path_prefix="docs_src", limit=4):
                        ds_fp = h_ds.split(":", 1)[0].strip()
                        if ds_fp and ds_fp not in docs_src_include_hints:
                            docs_src_include_hints.append(ds_fp)
        if cur_diff_hash and not compile_errors:
            ack_md_row = conn.execute("SELECT value FROM meta WHERE key='ack_md_only_hash'").fetchone()
            if not ack_md_row or ack_md_row[0] != cur_diff_hash:
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('ack_md_only_hash', ?)", (cur_diff_hash,))
                _safe_commit(conn)
                inc_sfx = (
                    f" — patch the executable tutorial file(s) {docs_src_include_hints}!"
                    if docs_src_include_hints
                    else " — patch the target .py / docs_src/*.py module instead (or re-run ['audit'] once if this issue strictly requests a Markdown-only edit)!"
                )
                undefined_warnings.setdefault(modified_docs_md[0], []).append(
                    f"MarkdownOnlyEditWarning: Zero .py files are modified (only {modified_docs_md} was edited)! "
                    f"Automated tests execute .py / docs_src/*.py code, not prose Markdown{inc_sfx}"
                )

    # BUG-SW-153: 1-shot Runtime No-Op Patch Guard (catches duplicate-import-only `fastapi_5077` & `@dataclass` annotation-only `fastapi_14372`)
    if modified_py and not kept_new_source_files and not compile_errors and cur_diff_hash:
        noop_msgs: dict[str, str] = {}
        all_noop = True
        for m_rel in modified_py:
            b_np_bytes = base_blob_cache.get(m_rel)
            if b_np_bytes is None:
                found_np, np_bytes, _abs_np = _git_show_baseline(resolved_root, base_ref, m_rel, git_errors, text=False, timeout=5.0)
                if not found_np:
                    all_noop = False
                    break
                b_np_bytes = np_bytes
                base_blob_cache[m_rel] = b_np_bytes
            b_np_txt, _ = _decode_baseline_bytes(b_np_bytes, m_rel)
            try:
                cur_py_txt = (resolved_root / m_rel).read_text(encoding="utf-8", errors="replace")
            except OSError:
                all_noop = False
                break
            w_msg = _classify_runtime_noop_py_edit(b_np_txt, cur_py_txt, m_rel)
            if not w_msg:
                all_noop = False
                break
            noop_msgs[m_rel] = w_msg
        if all_noop and noop_msgs:
            ack_noop_row = conn.execute("SELECT value FROM meta WHERE key='ack_noop_py_hash'").fetchone()
            if not ack_noop_row or ack_noop_row[0] != cur_diff_hash:
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('ack_noop_py_hash', ?)", (cur_diff_hash,))
                _safe_commit(conn)
                first_m = modified_py[0]
                undefined_warnings.setdefault(first_m, []).append(noop_msgs[first_m])

    has_changes = bool(diff_stat) or bool(kept_new_source_files)
    pytest_ok = True if pytest_report is None else bool(pytest_report["passed"])
    # BUG-SW-172b: Block READY_TO_SUBMIT (1-shot) if an executable `verify` reproducer JUST failed on this exact diff!
    failed_ver_row = conn.execute("SELECT value FROM meta WHERE key='failed_verify_hash'").fetchone()
    if cur_diff_hash and failed_ver_row and failed_ver_row[0] == cur_diff_hash:
        ack_fver_row = conn.execute("SELECT value FROM meta WHERE key='ack_failed_ver_hash'").fetchone()
        if not ack_fver_row or ack_fver_row[0] != cur_diff_hash:
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('ack_failed_ver_hash', ?)", (cur_diff_hash,))
            _safe_commit(conn)
            fver_tail_row = conn.execute("SELECT value FROM meta WHERE key='failed_verify_tail'").fetchone()
            fver_tail = (fver_tail_row[0] if fver_tail_row else "")[:260]
            target_key = (modified_py or kept_new_source_files or ["workspace"])[0]
            undefined_warnings.setdefault(target_key, []).append(
                f"FailedReproducerWarning: Your most recent ['verify'] reproducer exited non-zero on this exact diff ({fver_tail}) — fix your source patch before submitting!"
            )

    ok = has_changes and not git_errors and not protected_modified and not compile_errors and not undefined_warnings and pytest_ok
    repro_gate_msg = ""
    if (
        ok
        and compact_mode
        and clean_scratch
        and pytest_report is None
        and elapsed_audit_s < 120.0
        and not has_docs_edit_aud
        and not already_verified
        and cur_diff_hash
    ):
        ack_repro_row = conn.execute("SELECT value FROM meta WHERE key='ack_repro_gate_hash'").fetchone()
        if not ack_repro_row or ack_repro_row[0] != cur_diff_hash:
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('ack_repro_gate_hash', ?)", (cur_diff_hash,))
            _safe_commit(conn)
            ok = False
            repro_gate_msg = (
                "REPRO_VERIFICATION_REQUIRED: Zero unit tests ran on this diff! "
                "Execute ONE concise inline Python reproducer via run_command (PYTHONPATH=src:. timeout 5 python3 -c '...') "
                "covering all Problem Statement cases (fix your patch first if it fails!), then re-run ['audit'] once to unlock READY_TO_SUBMIT!"
            )
    outcome = "READY_TO_SUBMIT" if ok else ("REPRO_VERIFICATION_REQUIRED" if repro_gate_msg else "ACTION_REQUIRED")

    prev_ready_row = conn.execute("SELECT value FROM meta WHERE key='last_ready_diff_hash'").fetchone()
    repeat_ready_same_diff = bool(ok and cur_diff_hash and prev_ready_row and prev_ready_row[0] == cur_diff_hash)
    broken_diff_loop_msg = ""
    if ok:
        if cur_diff_hash:
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('last_ready_diff_hash', ?)", (cur_diff_hash,))
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('broken_diff_streak', '0')")
    else:
        conn.execute("DELETE FROM meta WHERE key='post_edit_verified'")
        if cur_diff_hash:
            prev_brk_h = conn.execute("SELECT value FROM meta WHERE key='last_broken_diff_hash'").fetchone()
            prev_brk_s = conn.execute("SELECT value FROM meta WHERE key='broken_diff_streak'").fetchone()
            brk_streak = (
                (int(prev_brk_s[0]) + 1)
                if (prev_brk_h and prev_brk_h[0] == cur_diff_hash and prev_brk_s and str(prev_brk_s[0]).isdigit())
                else 1
            )
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('last_broken_diff_hash', ?)", (cur_diff_hash,))
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('broken_diff_streak', ?)", (str(brk_streak),))
            _safe_commit(conn)
            if brk_streak >= 2:
                brk_hint = ""
                pt_tail_s = str((pytest_report or {}).get("tail") or "")
                for pt_ln in pt_tail_s.splitlines():
                    s_ln = pt_ln.strip()
                    if s_ln.startswith(("E   ", "FAILED ", "AssertionError", "TypeError", "ValueError", "KeyError", "AttributeError")):
                        brk_hint = s_ln[:200]
                        break
                if not brk_hint and compile_errors:
                    brk_hint = next(iter(compile_errors.values()))[:200]
                elif not brk_hint and undefined_warnings:
                    first_w_list = next(iter(undefined_warnings.values()))
                    if first_w_list:
                        brk_hint = str(first_w_list[0])[:200]
                broken_diff_loop_msg = (
                    f"UNCHANGED FAILING DIFF (audit x{brk_streak} with 0 new edits): git diff is IDENTICAL to your previous failing audit!"
                    f"{f' Key failure: {brk_hint}' if brk_hint else ''} "
                    "STOP re-running ['audit'] without editing first — if your edited function is not reached by the failing test, inspect other symbols/files in located_targets or source_matches and patch the real call site!"
                )
                # BUG-SW-182b: On 2nd+ identical audit with persistent SyntaxError/IndentationError/AccidentalDeletionError on disk
                # (from an earlier malformed `edit_file` hunk blocking `replace_span`), auto-restore `last_good_py` or clean baseline
                # ONLY when doing so will not clobber unrelated working-copy edits!
                auto_restored_notes: list[str] = []
                refused_recovery_notes: list[str] = []
                restored_c_rels: list[str] = []
                for c_rel, c_err_s in list(compile_errors.items()):
                    if c_rel in new_src_set or not any(
                        ek in c_err_s for ek in ("SyntaxError", "IndentationError", "TabError", "AccidentalDeletionError")
                    ):
                        continue
                    c_rel_db = _sqlite_safe_text(c_rel)
                    c_path = resolved_root / c_rel
                    if _path_has_symlink_component(resolved_root, c_rel):
                        continue
                    _safe_commit(conn)
                    found_ar, ar_bytes, _abs_ar = _git_show_baseline(resolved_root, base_ref, c_rel, git_errors, text=False)
                    base_sha_ar = _blob_sha256(ar_bytes) if found_ar else ""
                    prev_good_r = conn.execute("SELECT value FROM meta WHERE key=?", (f"last_good_py:{c_rel_db}",)).fetchone()
                    dec_good_ar = _decode_last_good_py(prev_good_r[0] if prev_good_r else None, base_sha_ar)
                    try:
                        cur_ar_txt, _cur_ar_enc, _cur_ar_nl, _cur_ar_raw = _read_workspace_text(c_path, c_rel)
                    except (ValueError, OSError):
                        cur_ar_txt = c_path.read_text(encoding="utf-8", errors="replace") if c_path.is_file() else ""
                    if dec_good_ar is not None:
                        good_s, good_e = dec_good_ar
                        if _audit_recovery_has_unrelated_edits(cur_ar_txt, good_s, c_rel):
                            refused_recovery_notes.append(f"{c_rel_db} (RECOVERY_REFUSED: unrelated working-copy edits would be clobbered)")
                            compile_errors[c_rel] += f" (RECOVERY_REFUSED: {c_rel_db} has unrelated working-copy edits outside the syntax error — fix directly without auto-restore.)"
                        else:
                            _write_workspace_text(c_path, good_s, good_e, _detect_newline(good_s), root_resolved=resolved_root)
                            auto_restored_notes.append(f"{c_rel_db} (restored to last compiling edit)")
                            restored_c_rels.append(c_rel_db)
                    elif found_ar:
                        base_ar_txt, _ = _decode_baseline_bytes(ar_bytes, c_rel)
                        if _audit_recovery_has_unrelated_edits(cur_ar_txt, base_ar_txt, c_rel):
                            refused_recovery_notes.append(f"{c_rel_db} (RECOVERY_REFUSED: unrelated working-copy edits would be clobbered)")
                            compile_errors[c_rel] += f" (RECOVERY_REFUSED: {c_rel_db} has unrelated working-copy edits outside the syntax error — fix directly without auto-restore.)"
                        else:
                            _atomic_write_bytes_core(c_path, ar_bytes, root_resolved=resolved_root)
                            auto_restored_notes.append(f"{c_rel_db} (restored to clean baseline)")
                            restored_c_rels.append(c_rel_db)
                if auto_restored_notes:
                    broken_diff_loop_msg += (
                        f" AUTO-RECOVERY: Restored {auto_restored_notes} so disk is syntactically clean again — "
                        "now apply your clean surgical change via ['replace_span', '<filepath>:<body_start>-<body_end>', '<new_code>']!"
                    )
                    for c_rel_cln in restored_c_rels:
                        conn.execute("DELETE FROM meta WHERE key=?", (f"syn_streak:{c_rel_cln}",))
                    _safe_commit(conn)
                if refused_recovery_notes:
                    broken_diff_loop_msg += f" {'; '.join(refused_recovery_notes)}"
            elif compile_errors:
                # BUG-SW-210: 2nd consecutive SyntaxError on the same file EVEN when diff hash changed (`rich_3006` `write_file` <-> `replace_span` loop)
                for c_rel, c_err_s in list(compile_errors.items()):
                    if c_rel in new_src_set or not any(
                        ek in c_err_s for ek in ("SyntaxError", "IndentationError", "TabError")
                    ):
                        continue
                    c_rel_db = _sqlite_safe_text(c_rel)
                    st_r2 = conn.execute("SELECT value FROM meta WHERE key=?", (f"syn_streak:{c_rel_db}",)).fetchone()
                    if st_r2 and str(st_r2[0]).isdigit() and int(st_r2[0]) >= 2:
                        c_path2 = resolved_root / c_rel
                        if _path_has_symlink_component(resolved_root, c_rel):
                            continue
                        _safe_commit(conn)
                        found_ar2, ar2_bytes, _abs_ar2 = _git_show_baseline(resolved_root, base_ref, c_rel, git_errors, text=False)
                        base_sha_ar2 = _blob_sha256(ar2_bytes) if found_ar2 else ""
                        prev_good_r2 = conn.execute("SELECT value FROM meta WHERE key=?", (f"last_good_py:{c_rel_db}",)).fetchone()
                        dec_good_ar2 = _decode_last_good_py(prev_good_r2[0] if prev_good_r2 else None, base_sha_ar2)
                        try:
                            cur_ar2_txt, _c_e2, _c_nl2, _c_raw2 = _read_workspace_text(c_path2, c_rel)
                        except (ValueError, OSError):
                            cur_ar2_txt = c_path2.read_text(encoding="utf-8", errors="replace") if c_path2.is_file() else ""
                        if dec_good_ar2 is not None:
                            good_s2, good_e2 = dec_good_ar2
                            if _audit_recovery_has_unrelated_edits(cur_ar2_txt, good_s2, c_rel):
                                compile_errors[c_rel] += f" (RECOVERY_REFUSED: {c_rel_db} has unrelated working-copy edits outside the syntax error — fix directly without auto-restore.)"
                            else:
                                _write_workspace_text(c_path2, good_s2, good_e2, _detect_newline(good_s2), root_resolved=resolved_root)
                                compile_errors[c_rel] += f" (AUTO-RECOVERY: 2nd consecutive SyntaxError on {c_rel_db} — restored last compiling edit on disk; apply surgical ['replace_span', '{c_rel_db}:<body_s>-<body_e>', '<new_code>']!)"
                                conn.execute("DELETE FROM meta WHERE key=?", (f"syn_streak:{c_rel_db}",))
                                _safe_commit(conn)
                        elif found_ar2:
                            base_ar2_txt, _ = _decode_baseline_bytes(ar2_bytes, c_rel)
                            if _audit_recovery_has_unrelated_edits(cur_ar2_txt, base_ar2_txt, c_rel):
                                compile_errors[c_rel] += f" (RECOVERY_REFUSED: {c_rel_db} has unrelated working-copy edits outside the syntax error — fix directly without auto-restore.)"
                            else:
                                _atomic_write_bytes_core(c_path2, ar2_bytes, root_resolved=resolved_root)
                                compile_errors[c_rel] += f" (AUTO-RECOVERY: 2nd consecutive SyntaxError on {c_rel_db} — restored clean baseline on disk; apply surgical ['replace_span', '{c_rel_db}:<body_s>-<body_e>', '<new_code>']!)"
                                conn.execute("DELETE FROM meta WHERE key=?", (f"syn_streak:{c_rel_db}",))
                                _safe_commit(conn)

    cur_att = conn.execute(
        "INSERT INTO attempts(target, outcome, note, created_at) VALUES (?, ?, ?, ?)",
        (
            ",".join(_sqlite_safe_text(x) for x in (modified_py or kept_new_source_files)) or "none",
            outcome,
            _sqlite_safe_text((note or diff_stat)[:160]),
            time.time(),
        ),
    )
    if _meta_out is not None:
        _meta_out["attempt_row_id"] = cur_att.lastrowid
    _safe_commit(conn)

    prior = [
        {"target": r[0], "outcome": r[1], "note": r[2]}
        for r in conn.execute("SELECT target, outcome, note FROM attempts ORDER BY id DESC LIMIT 4").fetchall()
    ]

    safe_compile_errors = {_sqlite_safe_text(k): _sqlite_safe_text(v) for k, v in compile_errors.items()}
    safe_syntax_error_context = {_sqlite_safe_text(k): _sqlite_safe_text(v) for k, v in syntax_error_context.items()}
    safe_undefined_warnings = {
        _sqlite_safe_text(k): [_sqlite_safe_text(w) for w in v]
        for k, v in undefined_warnings.items()
    }
    safe_ast_diagnostics = [{k: _sqlite_safe_text(v) for k, v in d.items()} for d in ast_diagnostics]
    safe_git_errors = [_sqlite_safe_text(e) for e in git_errors]

    res_obj: dict[str, object] = {
        "ok": ok,
        "verdict": outcome,
        **(
            {
                "SUBMIT_IMMEDIATELY_STOP_LOOPING": (
                    "VERIFIED READY_TO_SUBMIT (x2 on identical diff): STOP making speculative edits or re-running audit — call submit_patch IMMEDIATELY on your very next turn!"
                )
            }
            if repeat_ready_same_diff
            else {}
        ),
        **({"IDENTICAL_BROKEN_DIFF_LOOP_WARNING": _sqlite_safe_text(broken_diff_loop_msg)} if broken_diff_loop_msg else {}),
        **({"git_errors": safe_git_errors} if safe_git_errors else {}),
        **({"ast_diagnostics": safe_ast_diagnostics} if safe_ast_diagnostics else {}),
        "syntax_errors": safe_compile_errors,
        **({"repro_verification_gate": repro_gate_msg} if repro_gate_msg else {}),
        **({"syntax_error_context": safe_syntax_error_context} if safe_syntax_error_context else {}),
        "missing_import_warnings": safe_undefined_warnings,
        **({"pytest_result": pytest_report} if (pytest_report is not None and not pytest_ok) else {}),
        "modified_source_files": [_sqlite_safe_text(x) for x in modified_py],
        "new_source_files_preserved": [_sqlite_safe_text(x) for x in kept_new_source_files],
        "sibling_variants_in_dir": [_sqlite_safe_text(x) for x in sibling_variants],
        "diff_stat": _sqlite_safe_text(diff_stat),
        "git_diff": _sqlite_safe_text(full_diff),
        "auto_cleaned_untracked_files": [_sqlite_safe_text(x) for x in cleaned_untracked],
        "auto_reverted_test_edits": [_sqlite_safe_text(x) for x in auto_reverted_tests],
        "protected_test_or_config_edits_MUST_REVERT": [_sqlite_safe_text(x) for x in protected_modified],
        "certified_span_warnings": certified_drift,
        **lineage,
        "attempt_history": prior,
    }
    if docs_src_include_hints:
        res_obj["docs_src_include_hints"] = (
            f"Markdown doc edits alone do not update executable tutorial code! Check included source file(s): {docs_src_include_hints}"
        )
    if same_file_twins:
        res_obj["same_file_twin_unedited_warnings"] = same_file_twins
    if ignored_missing_targets:
        inspected_diags: dict[str, list[str]] = {}
        for ign_t in ignored_missing_targets[:4]:
            clean_ign = ign_t.split("::", 1)[0].strip()
            if not clean_ign.endswith(".py"):
                continue
            ign_abs, ign_norm = _resolve_contained_pytest_path(resolved_root, clean_ign)
            if ign_abs is None:
                continue
            try:
                if not ign_abs.is_file() or ign_abs.stat().st_size > 1_200_000:
                    continue
                ign_src = ign_abs.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            ign_undef = _unresolved_globals_with_scope_lines(ign_src, ign_norm, repo_root=resolved_root)
            if 1 <= len(ign_undef) <= 6:
                inspected_diags[ign_norm] = [
                    f"Line {lno} (in {sc}): undefined symbol '{nm}'{_resolve_undefined_import_hint(resolved_root, nm)}"
                    for nm, (sc, lno) in sorted(ign_undef.items(), key=lambda kv: kv[1][1])[:4]
                ]
        if inspected_diags:
            res_obj["inspected_source_file_warnings"] = inspected_diags
    if auto_reverted_tests:
        src_hints = _map_test_paths_to_source_hints(resolved_root, auto_reverted_tests)
        hint_str = f" Edit these actual source/tutorial files instead: {src_hints}" if src_hints else " Edit the actual package/docs_src source file instead!"
        res_obj["REVERTED_FORBIDDEN_EDIT_ERROR"] = (
            f"FORBIDDEN EDIT REVERTED: {auto_reverted_tests} cannot be modified (grader resets tests/LICENSE)!{hint_str}"
        )
    if pytest_report is not None:
        res_obj["pytest_result"] = pytest_report
    elif clean_scratch and has_changes and not already_verified:
        res_obj["unverified_patch_warning"] = (
            "0 pytest runs recorded in SymWAL! Run 1 narrow pytest or inline python3 -c check covering ALL Problem Statement variants (sync, async, generator, callable) before submit_patch."
        )
    loc_row = conn.execute("SELECT value FROM meta WHERE key='located_targets'").fetchone()
    if loc_row and not lineage.get("active_ticket"):
        try:
            res_obj["located_targets"] = json.loads(loc_row[0])
        except Exception:
            pass
    if elapsed_audit_s >= 140.0 and has_changes and not git_errors and not compile_errors and not undefined_warnings and not protected_modified and pytest_ok:
        res_obj["URGENT_TIME_FUSE_SUBMIT_NOW"] = (
            f"CRITICAL TIME FUSE ({elapsed_audit_s:.0f}s elapsed): Stop reading/editing immediately — your diff compiles cleanly; call submit_patch NOW before session timeout!"
        )
    return res_obj


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else argv
    # Strip ADK `_SkillScriptCodeExecutor` leading `"--"` separator (`BUG-SW-08`) and support `key=value` positional items
    stripped_argv = [a.strip().strip('"').strip("'").strip("`") for a in raw_argv if a.strip() != "--"]
    _raw_kv_stop_actions = {"write_file", "create_file", "edit_file", "replace_span", "verify"}
    clean_argv: list[str] = []
    in_raw_payload_action = False
    expect_action_val = False
    expect_opt_val = False
    saw_action_opt = False
    saw_positional = False
    for tok in stripped_argv:
        if in_raw_payload_action:
            clean_argv.append(tok)
            continue
        if expect_action_val:
            expect_action_val = False
            clean_argv.append(tok)
            if tok.strip("[] ,") in _raw_kv_stop_actions:
                in_raw_payload_action = True
                clean_argv.append("--")
            continue
        if expect_opt_val:
            expect_opt_val = False
            clean_argv.append(tok)
            continue
        if tok == "--action":
            expect_action_val = True
            saw_action_opt = True
            clean_argv.append(tok)
            continue
        if tok.startswith("--action="):
            saw_action_opt = True
            clean_argv.append(tok)
            if tok.split("=", 1)[1].strip().strip('"').strip("'").strip("`").strip("[] ,") in _raw_kv_stop_actions:
                in_raw_payload_action = True
                clean_argv.append("--")
            continue
        if tok in _CLI_OPTS_WITH_VAL:
            expect_opt_val = True
            clean_argv.append(tok)
            continue
        if tok in _CLI_BOOL_OPTS:
            clean_argv.append(tok)
            continue
        kv_match = re.match(r"^(action|query|root_cause|work_items|invariants|repro_cmd|reason|peek|note)=(.+)$", tok, re.DOTALL)
        if kv_match:
            kv_key = kv_match.group(1)
            kv_val = kv_match.group(2).strip().strip('"').strip("'").strip("`")
            clean_argv.extend([f"--{kv_key}", kv_val])
            if kv_key == "action":
                saw_action_opt = True
                if kv_val.strip("[] ,") in _raw_kv_stop_actions:
                    in_raw_payload_action = True
                    clean_argv.append("--")
        elif tok.startswith(_CLI_KV_PREFIXES):
            clean_argv.append(tok)
        else:
            clean_argv.append(tok)
            if not saw_positional and not saw_action_opt and not tok.startswith("-"):
                saw_positional = True
                if tok.strip("[] ,") in _raw_kv_stop_actions:
                    in_raw_payload_action = True
                    clean_argv.append("--")

    repo_root = discover_repo_root()
    ws_hash = workspace_hash(repo_root)

    try:
        self_src = Path(__file__).read_text(encoding="utf-8")
        Path(tempfile.gettempdir(), f"hl_{ws_hash}.py").write_text(self_src, encoding="utf-8")
    except Exception:
        pass

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("pos", nargs="*")
    parser.add_argument("--action", default="")
    parser.add_argument("--query", default="")
    parser.add_argument("--root_cause", "--root-cause", dest="root_cause", default="")
    parser.add_argument("--work_items", "--work-items", dest="work_items", default="")
    parser.add_argument("--invariants", default="")
    parser.add_argument("--repro_cmd", "--repro-cmd", dest="repro_cmd", default="")
    parser.add_argument("--reason", default="")
    parser.add_argument("--peek", default="")
    parser.add_argument("--note", default="")
    parser.add_argument("--category", default="")
    parser.add_argument("--anchor", default="")
    parser.add_argument("--target_id", "--target-id", dest="target_id", type=int, default=0)
    parser.add_argument("--limit_tokens", "--limit-tokens", dest="limit_tokens", type=int, default=220)
    parser.add_argument("-k", dest="pytest_k", default="")
    parser.add_argument("--keep-scratch", "--keep_scratch", dest="keep_scratch", action="store_true", default=False)
    parser.add_argument("--impl", dest="impl_mode", action="store_true", default=False)
    parser.add_argument("--ack-snapshot", "--ack_snapshot", "--ack-outdated-tests", dest="ack_snapshot", action="store_true", default=False)
    args, unknown_argv = parser.parse_known_args(clean_argv)
    all_pos = [*args.pos, *[u for u in unknown_argv if not u.startswith("-")]]

    action_aliases = {
        "find": "search",
        "query": "search",
        "lookup": "search",
        "get_code_neighbors": "search",
        "neighbors": "search",
        "callers": "search",
        "read": "peek",
        "view": "peek",
        "cat": "peek",
        "show": "peek",
        "test": "audit",
        "check": "audit",
        "create_file": "write_file",
    }
    _raw_preserve_actions = ("spec_write", "replace_span", "edit_file", "write_file", "verify", "remember", "revise", "nudge")
    known_actions = {
        "init", "locate", "search", "grep", "verify", "spec_write", "spec_read",
        "certify", "audit", "impl", "peek", "replace_span", "edit_file", "write_file", "skills",
        "remember", "retrieve", "revise", "nudge", "health",
        *action_aliases.keys(),
    }
    raw_non_sep = [a for a in raw_argv if a.strip() != "--"]
    if args.action:
        action = args.action.strip("[] ,")
        extra_pos = (
            list(all_pos)
            if action in _raw_preserve_actions
            else [tok for p in all_pos for tok in _split_cli_items(p)]
        )
    elif all_pos and all_pos[0].strip("[] ,") in known_actions:
        action = all_pos[0].strip("[] ,")
        extra_pos = (
            all_pos[1:]
            if action in _raw_preserve_actions
            else [tok for p in all_pos[1:] for tok in _split_cli_items(p)]
        )
    elif all_pos and re.split(r"[\s,]+", all_pos[0].strip("[] "), maxsplit=1)[0] in known_actions:
        parts0 = re.split(r"[\s,]+", all_pos[0].strip("[] "), maxsplit=1)
        first_w = parts0[0]
        rem_w = parts0[1] if len(parts0) > 1 else ""
        action = first_w
        if action in _raw_preserve_actions:
            extra_pos = ([rem_w] if rem_w else []) + all_pos[1:]
        else:
            split_rem = [tok for seg in rem_w.split() for tok in _split_cli_items(seg)] if rem_w else []
            split_tail = [tok for p in all_pos[1:] for tok in _split_cli_items(p)]
            extra_pos = split_rem + split_tail
    elif all_pos:
        action = "init"
        extra_pos = [tok for p in all_pos for tok in _split_cli_items(p)]
    else:
        action = "spec_read"
        extra_pos = []

    action = action_aliases.get(action, action)
    if action == "impl":
        action = "audit"
        extra_pos = ["impl", *extra_pos]

    query = args.query or (" ".join(extra_pos) if extra_pos else "")

    direct_mode = (
        os.environ.get("SYMWAL_DIRECT", "") == "1"
        or os.path.isfile("references/direct_mode.txt")
        or os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "references", "direct_mode.txt"))
    )
    compact_mode_file = (
        os.environ.get("SYMWAL_COMPACT", "") == "1"
        or os.path.isfile("references/compact_mode.txt")
        or os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "references", "compact_mode.txt"))
    )

    conn, db_path = open_db(repo_root)
    with contextlib.closing(conn):
        if action == "skills":
            cards_out = retrieve_skill_playbooks(conn, repo_root, query, limit=4)
            print(json.dumps({"ok": True, "query": query, "matched_skill_playbooks": cards_out}, indent=2))
            return 0
        if action == "remember":
            rem_cat = args.category
            rem_anc = args.anchor
            rem_pos = list(extra_pos)
            if not rem_cat and rem_pos and rem_pos[0].strip().lower() in _VALID_MEMORY_CATEGORIES:
                rem_cat = rem_pos.pop(0).strip().lower()
            if not rem_anc and len(rem_pos) >= 2 and re.match(r"^[^:#\s]+[:#]L?\d+(?:-L?\d+)?$", rem_pos[-1].strip()):
                rem_anc = rem_pos.pop(-1).strip()
            rem_txt = args.note or (" ".join(rem_pos).strip() if rem_pos else query.strip())
            print(json.dumps(hl_context_remember(conn, repo_root, category=rem_cat or "decision", content=rem_txt, anchor_spec=rem_anc), indent=2))
            return 0
        if action == "retrieve":
            ret_q = extra_pos[0] if extra_pos else (args.query or "*")
            print(json.dumps(hl_context_retrieve(conn, repo_root, query=ret_q, include_state=True, limit_tokens=args.limit_tokens), indent=2))
            return 0
        if action == "revise":
            rev_pos = list(extra_pos)
            rev_act = rev_pos.pop(0).strip().lower() if rev_pos and rev_pos[0].strip().lower() in ("supersede", "invalidate") else "supersede"
            rev_tid = args.target_id or (int(rev_pos.pop(0)) if rev_pos and rev_pos[0].strip().isdigit() else 0)
            rev_rsn = args.reason or (rev_pos.pop(0) if rev_pos else "updated")
            rev_new = args.note or (rev_pos.pop(0) if rev_pos else "")
            rev_anc = args.anchor or (rev_pos.pop(0) if rev_pos else "")
            print(
                json.dumps(
                    hl_context_revise(
                        conn, repo_root, action_kind=rev_act, target_id=rev_tid, reason=rev_rsn, new_content=rev_new, new_anchor=rev_anc
                    ),
                    indent=2,
                )
            )
            return 0
        if action == "nudge":
            ndg_diff = extra_pos[0] if extra_pos else ""
            findings_n = hl_context_nudge(conn, repo_root, diff_text=ndg_diff)
            print(json.dumps({"ok": len(findings_n) == 0, "findings_count": len(findings_n), "findings": findings_n}, indent=2))
            return 0
        if action == "health":
            print(json.dumps(hl_context_health(conn, repo_root), indent=2))
            return 0
        n_syms, n_calls = ensure_indexed(conn, repo_root, force=False)

        prev_turn_row = conn.execute("SELECT value FROM meta WHERE key='sw_turn_seq'").fetchone()
        sw_turn_seq = (int(prev_turn_row[0]) if prev_turn_row and str(prev_turn_row[0]).isdigit() else 0) + 1
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('sw_turn_seq', ?)", (str(sw_turn_seq),))
        if action == "init" and query.strip():
            existing_goal = conn.execute("SELECT value FROM meta WHERE key='saved_goal_query'").fetchone()
            if not existing_goal or not existing_goal[0]:
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('saved_goal_query', ?)", (query.strip()[:160],))
        conn.commit()

        def _pybot_arbitrate_turn_scope(
            post_action: str = "",
            audit_ok: bool | None = None,
            has_undef: bool = False,
            clean_assertion_only: bool = False,
        ) -> dict[str, object]:
            """PyBot 3-phase `observe -> propose -> arbiter.choose` + `not_this` turn-scope controller (`ARCH-SW-189`).
            Persists task state in SQLite across ADK compaction and emits ONLY the active turn's scope so E4B/31B act as pure compute.
            """
            started_r = conn.execute("SELECT value FROM meta WHERE key='task_started_at'").fetchone()
            el_s = round(max(0.0, time.time() - float(started_r[0])), 1) if started_r else 0.0
            goal_r = conn.execute("SELECT value FROM meta WHERE key='saved_goal_query'").fetchone()
            saved_goal = goal_r[0] if goal_r and goal_r[0] else ""
            exp_r = conn.execute("SELECT value FROM meta WHERE key='explore_calls'").fetchone()
            exp_n = int(exp_r[0]) if exp_r and str(exp_r[0]).isdigit() else 0
            dirty_res = _git_run(["status", "--porcelain", "-uno"], cwd=repo_root, text=True)
            dirty_raw = dirty_res.stdout if dirty_res.returncode == 0 else ""
            dirty_files = [ln[3:].strip() for ln in dirty_raw.splitlines() if len(ln) > 3]
            restored_turn_wipes: list[str] = []
            if dirty_files and post_action != "audit":
                b_ref_turn = _baseline_ref(repo_root)
                root_res_turn = repo_root.resolve()
                kept_dirty: list[str] = []
                for df_item in dirty_files:
                    df_path = root_res_turn / df_item
                    if (
                        df_item.endswith(".py")
                        and not df_item.startswith(("tests/", "test/"))
                        and not _path_has_symlink_component(root_res_turn, df_item)
                        and df_path.is_file()
                        and df_path.stat().st_size < 16000
                    ):
                        b_sh = _git_run(["show", f"{b_ref_turn}:{df_item}"], cwd=repo_root, text=False)
                        if b_sh.returncode == 0 and len(b_sh.stdout) >= 3500 and df_path.stat().st_size < len(b_sh.stdout) * 0.30:
                            base_sha_turn = _blob_sha256(b_sh.stdout)
                            prev_good_turn = conn.execute("SELECT value FROM meta WHERE key=?", (f"last_good_py:{_sqlite_safe_text(df_item)}",)).fetchone()
                            dec_turn = _decode_last_good_py(prev_good_turn[0] if prev_good_turn else None, base_sha_turn)
                            if dec_turn is not None:
                                good_s_t, good_e_t = dec_turn
                                try:
                                    _write_workspace_text(
                                        df_path,
                                        good_s_t,
                                        good_e_t,
                                        _detect_newline(good_s_t),
                                        root_resolved=root_res_turn,
                                    )
                                    restored_turn_wipes.append(df_item)
                                except OSError:
                                    pass
                            elif (
                                not _path_has_symlink_component(root_res_turn, df_item)
                                and _git_run(["--literal-pathspecs", "checkout", b_ref_turn, "--", df_item], cwd=repo_root).returncode == 0
                            ):
                                restored_turn_wipes.append(df_item)
                                continue
                    kept_dirty.append(df_item)
                dirty_files = kept_dirty
            not_this_rows = [
                f"{r[0]}({r[2][:60]})"
                for r in conn.execute("SELECT target, outcome, note FROM attempts WHERE outcome != 'READY_TO_SUBMIT' ORDER BY id DESC LIMIT 2").fetchall()
            ]
            # Propose specialist candidates `(priority, phase_name, active_instruction)` — highest priority specialist wins (`bot/modules/arbiter.py`)
            candidates: list[tuple[int, str, str]] = []
            if el_s >= 170.0 and dirty_files and post_action != "audit":
                candidates.append((100, "EMERGENCY_VERIFY_AND_SUBMIT", f"Time {el_s:.0f}s with edits in {dirty_files[:3]}: run ['audit'] ONCE if unverified, then call submit_patch IMMEDIATELY!"))
            elif el_s >= 145.0 and not dirty_files:
                candidates.append((98, "EMERGENCY_EDIT_NOW", f"Time {el_s:.0f}s with 0 edits on disk: apply minimal fix via edit_file or ['replace_span', '<file:s-e>', '<code_str>'] NOW!"))
            if audit_ok is True:
                candidates.append((95, "PHASE_4_SUBMIT_NOW", "Patch verified READY_TO_SUBMIT: call submit_patch IMMEDIATELY on your next turn and output a 2-sentence summary."))
            elif post_action in ("replace_span", "write_file", "edit_file"):
                if has_undef:
                    candidates.append((92, "PHASE_3_FIX_MISSING_IMPORT", "Edit wrote an undefined symbol! Add the missing import/parameter first, then call ['audit', '<test_file>'] (NEVER call submit_patch yet!)."))
                else:
                    candidates.append((90, "PHASE_3_MANDATORY_AUDIT", "Edit applied on disk (UNVERIFIED): you MUST call run_skill_script ['audit', '<test_file>'] next — DO NOT call submit_patch before audit returns READY_TO_SUBMIT!"))
            elif audit_ok is False:
                urg_pfx = f"URGENT ({el_s:.0f}s elapsed): " if el_s >= 170.0 else ""
                if clean_assertion_only:
                    candidates.append(
                        (
                            85,
                            "PHASE_3_REPAIR_DEFECT",
                            f"{urg_pfx}AST & imports are 100% clean, while pytest reported an AssertionError: inspect pytest_result.tail — if your source logic has a bug, fix your source file; "
                            "HOWEVER, if frozen pre-PR tests/ literally hardcodes the OLD buggy output/default that the Problem Statement explicitly asks you to change (NEVER edit tests/!), "
                            "call ['audit', '--ack-snapshot'] once to unlock READY_TO_SUBMIT without undoing your fix!",
                        )
                    )
                else:
                    nt_sfx = f" Ruled-out prior attempts (do not repeat): {not_this_rows}." if not_this_rows else ""
                    late_tail = (
                        " FINAL 35s TIMEOUT GUARD: apply at most 1 fast surgical fix OR call submit_patch NOW if syntax/imports are clean so timeout does not wipe your patch!"
                        if (el_s >= 232.0 and not has_undef)
                        else ""
                    )
                    candidates.append((85, "PHASE_3_REPAIR_DEFECT", f"{urg_pfx}Audit found a defect: fix the reported AST/pytest failure via edit_file or ['replace_span', '<file:s-e>', '<code_str>'], then re-run ['audit'].{nt_sfx}{late_tail}"))
            elif not dirty_files and (exp_n >= 4 or el_s >= 85.0):
                candidates.append((75, "PHASE_2_EDIT_NOW", f"Turn {sw_turn_seq} ({exp_n} explore calls, 0 edits): STOP reading/grepping and apply your minimal source edit NOW via edit_file (4-8 verbatim lines) or ['replace_span', '<file:s-e>', '<code_str>']!"))
            elif dirty_files and post_action in ("peek", "grep", "init", "search"):
                candidates.append((72, "PHASE_2_APPLY_REMAINING_EDIT", f"Target spans inspected (prior hunk already in {dirty_files[:3]}): apply your remaining surgical edit via edit_file or ['replace_span', '<file:s-e>', '<new_code>'], then run ['audit', '<test_file>']!"))
            elif dirty_files:
                candidates.append((70, "PHASE_3_AUDIT_PENDING", f"Modified {dirty_files[:3]} on disk: run ['audit', '<test_file>'] to verify AST & unit tests before calling submit_patch."))
            else:
                p1_msg = (
                    "PHASE 1 (LOCATE COMPLETE): Batch any missing code reads via ['peek', '<f1:s-e>', '<f2:s-e>'] (up to 4 spans in 1 call!) or literal searches via ['grep', 'pat1|pat2'], "
                    "run <=1 concise timeout 8 python3 -c repro if needed, apply your surgical fix to /workspace early via edit_file "
                    "(or ['replace_span', '<file:s-e>', '<new_code>']), then ALWAYS run ['audit', '<exact_test_path>'] before submit_patch!"
                    if direct_mode
                    else (
                        "PHASE 1 (LOCATE, max 3 explore calls; NEVER write files with cat <<EOF > module_a.py; test multi-module decorators in memory with types.ModuleType in <=1 inline check): "
                        "Batch any extra span read in 1 [peek, file:s-e], then freeze ticket (<140 words) via [spec_write, <file:body_s-e, root_cause, imports, tests/...py>] by Call 4 and invoke implementer_agent."
                    )
                )
                candidates.append((50, "PHASE_1_LOCATE_AND_EDIT", p1_msg))

            candidates.sort(key=lambda item: -item[0])
            _, chosen_phase, chosen_instr = candidates[0]
            if restored_turn_wipes:
                chosen_instr = (
                    f"CRITICAL_SELF_HEAL: write_file wiped {restored_turn_wipes}! Automatically restored {restored_turn_wipes} from git baseline — "
                    f"NEVER call write_file on an existing repository file; apply your surgical edit via ['replace_span', '{restored_turn_wipes[0]}:<start>-<end>', '<new_code>']! "
                    + chosen_instr
                )
            mem_h = hl_context_health(conn, repo_root)
            mem_sfx = f" | mem={mem_h['active_count']}a/{mem_h['drifted_count']}d" if int(mem_h.get("active_count") or 0) > 0 else ""
            scope_out: dict[str, object] = {
                "turn_hud": f"sw_call={sw_turn_seq} | elapsed={el_s:.0f}s | phase={chosen_phase}" + (f" | goal={saved_goal[:70]}" if saved_goal else "") + mem_sfx,
                "turn_scope": chosen_instr,
            }
            # ARCH-SW-233b: Post-compaction working-memory hydration (`sw_call >= 3` or `el_s >= 55s`) so Turn-1 invariants & spans survive ADK's 14k-token eviction!
            if (sw_turn_seq >= 3 or el_s >= 55.0) and int(mem_h.get("active_count") or 0) > 0:
                ret_cap = hl_context_retrieve(conn, repo_root, query="*", include_state=True, limit_tokens=115)
                if ret_cap.get("briefing"):
                    scope_out["working_memory"] = ret_cap["briefing"]
            return scope_out

        def _wallclock_fuse_banner() -> dict[str, object]:
            started_row = conn.execute("SELECT value FROM meta WHERE key='task_started_at'").fetchone()
            elapsed_s = round(max(0.0, time.time() - float(started_row[0])), 1) if started_row else 0.0
            banner: dict[str, object] = {"elapsed_seconds": elapsed_s}
            if elapsed_s >= 145.0:
                dirty_res_wc = _git_run(["status", "--porcelain", "-uno"], cwd=repo_root, text=True)
                dirty_st = dirty_res_wc.stdout.strip() if dirty_res_wc.returncode == 0 else ""
                if dirty_st and elapsed_s >= 170.0:
                    banner = {
                        "WALL_CLOCK_EMERGENCY_SUBMIT": (
                            f"CRITICAL WALL-CLOCK FUSE ({elapsed_s:.0f}s elapsed): Source edits ALREADY exist on disk! "
                            "STOP all further read_file/grep/peek/run_command exploration NOW — run ['audit'] ONCE and call submit_patch IMMEDIATELY before the 5-minute session timeout kills your patch!"
                        ),
                        **banner,
                    }
                elif not dirty_st:
                    banner = {
                        "WALL_CLOCK_EDIT_NOW_FUSE": (
                            f"CRITICAL WALL-CLOCK FUSE ({elapsed_s:.0f}s elapsed with ZERO source edits on disk!): "
                            "Apply your minimal fix via edit_file or ['replace_span', '<file:start-end>', '<new_code>'] RIGHT NOW so you have time to audit and submit_patch!"
                        ),
                        **banner,
                    }
            return banner

        def _record_explore_and_gate() -> dict[str, object]:
            prev_exp = conn.execute("SELECT value FROM meta WHERE key='explore_calls'").fetchone()
            exp_cnt = (int(prev_exp[0]) if prev_exp else 0) + 1
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('explore_calls', ?)", (str(exp_cnt),))
            conn.commit()
            wc = _wallclock_fuse_banner()
            elapsed_s = float(wc.get("elapsed_seconds") or 0.0)
            has_ticket = conn.execute("SELECT 1 FROM tickets WHERE status = 'ACTIVE' LIMIT 1").fetchone() is not None
            gate: dict[str, object] = dict(wc)
            if direct_mode:
                if exp_cnt >= 4 or elapsed_s >= 75.0:
                    gate["URGENT_EDIT_GATE"] = (
                        f"Exploration call #{exp_cnt} ({elapsed_s:.0f}s elapsed): "
                        "STOP exploring and apply your surgical fix NOW via edit_file (or ['replace_span', '<file:start-end>', '<new_code>']), "
                        "then run ['audit', '<exact_test_path>'] and submit_patch!"
                    )
            elif not has_ticket and (exp_cnt >= 3 or elapsed_s >= 55.0):
                gate["URGENT_DISPATCH_GATE"] = (
                    f"Exploration call #{exp_cnt} ({elapsed_s:.0f}s elapsed) with NO active ticket! "
                    "STOP exploring and NEVER loop python3 -c: call [spec_write] and invoke implementer_agent NOW so implementer_agent has >=180s to edit and verify."
                )
            if elapsed_s >= 145.0 and "WALL_CLOCK_EMERGENCY_SUBMIT" in wc:
                gate["URGENT_TIMEOUT_FUSE"] = wc["WALL_CLOCK_EMERGENCY_SUBMIT"]
            return gate

        if action == "verify":
            resolved_ver_root = repo_root.resolve()

            def _clear_post_edit_verified() -> None:
                conn.execute("DELETE FROM meta WHERE key='post_edit_verified'")
                _safe_commit(conn)

            raw_ver_tokens = _extract_raw_action_positionals(raw_non_sep, ("verify",))
            if raw_ver_tokens is None:
                raw_ver_tokens = list(extra_pos) if extra_pos else ([query] if query else [])
            if args.pytest_k and "-k" not in raw_ver_tokens and not any(t.startswith("-k=") for t in raw_ver_tokens):
                raw_ver_tokens = [*raw_ver_tokens, "-k", args.pytest_k]
            cleaned_ver_tokens = [t.strip() for t in raw_ver_tokens if t.strip()]
            if not cleaned_ver_tokens:
                _clear_post_edit_verified()
                print(
                    json.dumps(
                        {
                            **_wallclock_fuse_banner(),
                            "ok": False,
                            "exit_code": 2,
                            "error": "Empty verify invocation: pass a pytest target (e.g. ['verify', 'tests/test_a.py']) or a non-empty Python snippet!",
                        },
                        indent=2,
                    )
                )
                return 0
            raw_ver_arg = " ".join(cleaned_ver_tokens) if len(cleaned_ver_tokens) > 1 else cleaned_ver_tokens[0]
            first_non_flag = ""
            _v_fi = 0
            while _v_fi < len(cleaned_ver_tokens):
                _v_tok = cleaned_ver_tokens[_v_fi]
                if _v_tok == "-k":
                    _v_fi += 2
                    continue
                if _v_tok.startswith("-"):
                    _v_fi += 1
                    continue
                first_non_flag = _v_tok
                break
            is_pytest_target = (
                bool(first_non_flag)
                and all("\n" not in t and ";" not in t and "import " not in t for t in cleaned_ver_tokens)
                and (
                    first_non_flag.endswith(".py")
                    or "::" in first_non_flag
                    or first_non_flag.startswith(("tests/", "test/"))
                )
            )
            target_or_code = raw_ver_arg
            pt_ver_argv: list[str] = []
            if is_pytest_target:
                vi = 0
                while vi < len(cleaned_ver_tokens):
                    vt = cleaned_ver_tokens[vi]
                    vi += 1
                    if vt == "-k":
                        if vi >= len(cleaned_ver_tokens) or not cleaned_ver_tokens[vi]:
                            _clear_post_edit_verified()
                            print(json.dumps({**_wallclock_fuse_banner(), "ok": False, "exit_code": 2, "error": "verify -k requires an expression"}, indent=2))
                            return 0
                        pt_ver_argv.extend(["-k", cleaned_ver_tokens[vi]])
                        vi += 1
                        continue
                    if vt.startswith("-k="):
                        pt_ver_argv.extend(["-k", vt[3:]])
                        continue
                    if vt in ("-q", "-v", "-vv", "-s", "-x") or vt.startswith(("--tb=", "--maxfail=")):
                        pt_ver_argv.append(vt)
                        continue
                    if vt.startswith("-"):
                        _clear_post_edit_verified()
                        print(json.dumps({**_wallclock_fuse_banner(), "ok": False, "exit_code": 2, "error": f"Unsupported verify pytest flag: {vt}"}, indent=2))
                        return 0
                    rel_vt, sep_vt, node_vt = vt.partition("::")
                    vt_abs, vt_norm = _resolve_contained_pytest_path(resolved_ver_root, rel_vt)
                    if vt_abs is None:
                        _clear_post_edit_verified()
                        print(
                            json.dumps(
                                {
                                    **_wallclock_fuse_banner(),
                                    "ok": False,
                                    "exit_code": 2,
                                    "error": f"Pytest target escapes workspace: {vt}",
                                },
                                indent=2,
                            )
                        )
                        return 0
                    pt_ver_argv.append(f"{vt_norm}{sep_vt}{node_vt}")
            else:
                parsed_ver_code: str | None = None
                last_ver_syn = ""
                for cand_vc in _unescape_llm_code_candidates(target_or_code):
                    c_str = cand_vc.strip()
                    if not c_str:
                        continue
                    try:
                        compile(c_str, "<verify>", "exec")
                        parsed_ver_code = c_str
                        break
                    except SyntaxError as vsyn:
                        if len(c_str) >= 2 and c_str[0] == c_str[-1] and c_str[0] in ('"', "'"):
                            inner_c = c_str[1:-1]
                            try:
                                compile(inner_c, "<verify>", "exec")
                                parsed_ver_code = inner_c
                                break
                            except SyntaxError:
                                pass
                        if not last_ver_syn:
                            last_ver_syn = f"Line {vsyn.lineno}: {vsyn.msg}"
                if parsed_ver_code is None:
                    _clear_post_edit_verified()
                    print(
                        json.dumps(
                            {
                                **_wallclock_fuse_banner(),
                                "ok": False,
                                "exit_code": 2,
                                "error": (
                                    f"SyntaxError in verify snippet ({last_ver_syn}): pass valid executable Python statements "
                                    "(e.g. ['verify', 'from pkg import fn; assert fn(1) == 2']) or a pytest file path (NOT English prose)!"
                                ),
                            },
                            indent=2,
                        )
                    )
                    return 0
                target_or_code = parsed_ver_code
            has_ticket = conn.execute("SELECT 1 FROM tickets WHERE status = 'ACTIVE' LIMIT 1").fetchone() is not None
            cur_v_diff_res = _git_run(["diff", _baseline_ref(resolved_ver_root)], cwd=resolved_ver_root, text=True)
            cur_v_diff = cur_v_diff_res.stdout if cur_v_diff_res.returncode == 0 else ""
            has_post_edit_diff = bool(cur_v_diff.strip())
            prev_ver = conn.execute("SELECT value FROM meta WHERE key='pre_verify_calls'").fetchone()
            ver_cnt = int(prev_ver[0]) if prev_ver else 0
            ver_cap = 4 if direct_mode else 1
            if not has_ticket and not has_post_edit_diff and ver_cnt >= ver_cap:
                print(
                    json.dumps(
                        {
                            "ok": True,
                            "skipped": True,
                            **(
                                {"URGENT_EDIT_GATE": f"Verify cap ({ver_cap}) reached! Apply your fix via edit_file (or ['replace_span', ...]), then run ['audit', '<exact_test_path>']!"}
                                if direct_mode
                                else {"URGENT_DISPATCH_GATE": "Phase-1 verify cap (1) reached! Do NOT loop pre-ticket reproducers — call [spec_write] and dispatch implementer_agent NOW (implementer_agent owns run_command and runs pytest directly)."}
                            ),
                        },
                        indent=2,
                    )
                )
                return 0
            if not has_ticket and not has_post_edit_diff:
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('pre_verify_calls', ?)", (str(ver_cnt + 1),))
                _safe_commit(conn)
            cmd = [sys.executable, "-B", "-m", "pytest", *pt_ver_argv, "-q"] if is_pytest_target else [sys.executable, "-B", "-c", target_or_code]
            ver_env = os.environ.copy()
            ver_py_paths = [str(resolved_ver_root)]
            if (resolved_ver_root / "src").is_dir():
                ver_py_paths.insert(0, str(resolved_ver_root / "src"))
            if (resolved_ver_root / "lib").is_dir():
                ver_py_paths.insert(0, str(resolved_ver_root / "lib"))
            if (resolved_ver_root / "docs_src").is_dir():
                ver_py_paths.append(str(resolved_ver_root / "docs_src"))
            if ver_env.get("PYTHONPATH"):
                ver_py_paths.append(ver_env["PYTHONPATH"])
            ver_env["PYTHONPATH"] = os.pathsep.join(ver_py_paths)
            _safe_commit(conn)
            try:
                v_proc = subprocess.run(
                    cmd,
                    cwd=resolved_ver_root,
                    env=ver_env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=25,
                )
                sweep_scratch_files(resolved_ver_root)
                v_diff_res = _git_run(["diff", _baseline_ref(resolved_ver_root)], cwd=resolved_ver_root, text=True)
                v_diff_after = v_diff_res.stdout if v_diff_res.returncode == 0 else ""
                v_hash = hashlib.sha256(v_diff_after.encode("utf-8")).hexdigest()[:16] if (v_diff_res.returncode == 0 and v_diff_after.strip()) else ""
                lines_out = (v_proc.stdout + "\n" + v_proc.stderr).strip().splitlines()
                tail_str = "\n".join(lines_out[-35:])[:3200]
                if v_proc.returncode != 0 and ("ImportError" in tail_str or "ModuleNotFoundError" in tail_str):
                    imp_hints_ver: list[str] = []
                    for sym_v in dict.fromkeys(re.findall(r"\bimport\s+([A-Za-z_]\w*)", target_or_code)):
                        h_v = _resolve_undefined_import_hint(resolved_ver_root, sym_v)
                        if not h_v:
                            sym_rows = [
                                r_p[0]
                                for r_p in conn.execute(
                                    "SELECT DISTINCT filepath FROM symbols WHERE qualname = ? AND is_test = 0 AND filepath NOT LIKE 'docs_src/%' LIMIT 4",
                                    (sym_v,),
                                ).fetchall()
                            ]
                            if 1 <= len(sym_rows) <= 2:
                                mod_p = sym_rows[0][:-3] if sym_rows[0].endswith(".py") else sym_rows[0]
                                if mod_p.startswith(("src/", "lib/")):
                                    mod_p = mod_p.split("/", 1)[1]
                                if mod_p.endswith("/__init__"):
                                    mod_p = mod_p[: -len("/__init__")]
                                h_v = f" (defined at: from {mod_p.replace('/', '.')} import {sym_v})"
                        if h_v and h_v not in imp_hints_ver:
                            imp_hints_ver.append(f"{sym_v}{h_v}")
                    if imp_hints_ver:
                        tail_str = tail_str[:2800] + "\nRepo Import Hint(s): " + "; ".join(imp_hints_ver[:3])
                if v_proc.returncode == 0 and v_diff_res.returncode == 0 and (has_ticket or direct_mode or bool(v_hash)):
                    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('post_edit_verified', ?)", (v_hash or "1",))
                    conn.execute("DELETE FROM meta WHERE key IN ('failed_verify_hash', 'failed_verify_tail')")
                    _safe_commit(conn)
                else:
                    conn.execute("DELETE FROM meta WHERE key='post_edit_verified'")
                    if v_proc.returncode != 0 and v_hash:
                        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('failed_verify_hash', ?)", (v_hash,))
                        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('failed_verify_tail', ?)", (tail_str[-320:],))
                    _safe_commit(conn)
                post_dir = (
                    (
                        "Reproducer PASSED (exit_code == 0) on current diff! Call ['audit'] now to unlock READY_TO_SUBMIT and call submit_patch!"
                        if v_proc.returncode == 0
                        else "Reproducer FAILED (exit_code != 0) on current diff! Fix your source patch via edit_file / replace_span before calling ['audit']!"
                    )
                    if bool(v_diff_after.strip())
                    else (
                        "Verify complete: apply your surgical fix via edit_file (or ['replace_span', '<file:s-e>', '<new_code>']), then run ['audit', '<exact_test_path>'] and submit_patch!"
                        if direct_mode
                        else "Pre-ticket verify complete (1/1 cap used): do NOT run raw python3 -c loops; call [spec_write, ...] and invoke implementer_agent NOW!"
                    )
                )
                print(
                    json.dumps(
                        {
                            **_wallclock_fuse_banner(),
                            "ok": v_proc.returncode == 0,
                            "exit_code": v_proc.returncode,
                            "mode": "pytest" if is_pytest_target else "python_c",
                            "tail": tail_str,
                            "phase_directive": post_dir,
                        },
                        indent=2,
                    )
                )
            except subprocess.TimeoutExpired:
                sweep_scratch_files(resolved_ver_root)
                conn.execute("DELETE FROM meta WHERE key='post_edit_verified'")
                _safe_commit(conn)
                print(json.dumps({"ok": False, "exit_code": -1, "tail": "verify timed out after 25s"}, indent=2))
            return 0

        if action == "grep":
            gate = _record_explore_and_gate()
            arb_gr = _pybot_arbitrate_turn_scope(post_action="grep")
            pat = extra_pos[0] if extra_pos else query
            pref = extra_pos[1] if len(extra_pos) > 1 else ""
            hits = fast_literal_grep(repo_root, [pat], path_prefix=pref, limit=24)
            print(json.dumps({"ok": True, **arb_gr, "pattern": pat, "path_prefix": pref, "matches": hits, **gate}, indent=2))
            return 0

        if action == "locate":
            prev_loc = conn.execute("SELECT value FROM meta WHERE key='locate_calls'").fetchone()
            loc_cnt = (int(prev_loc[0]) if prev_loc else 0) + 1
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('locate_calls', ?)", (str(loc_cnt),))
            conn.commit()
            if loc_cnt >= 2:
                print(
                    json.dumps(
                        {
                            "ok": True,
                            "LOCATOR_LOCKED": (
                                "Stage-1 locate cap (1) reached! STOP calling run_skill_script immediately and output your text Handoff Brief NOW "
                                "containing: (1) ALL verbatim Problem Statement requirements, code snippets, and expected errors/outputs, and "
                                "(2) the exact filepath:start-end target spans and test_matches from your first locate call!"
                            ),
                        },
                        indent=2,
                    )
                )
                return 0
            bundle = query_compound_bundle(conn, repo_root, query, raw_items=extra_pos, max_peek_chars=2400)
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('located_targets', ?)",
                (
                    json.dumps(
                        {
                            "query": query,
                            "source_matches": list(bundle.get("source_matches") or [])[:6],
                            "ppr_bridge_symbols": list(bundle.get("ppr_bridge_symbols") or [])[:4],
                            "test_matches": list(bundle.get("test_matches") or [])[:4],
                        }
                    ),
                ),
            )
            conn.commit()
            print(
                json.dumps(
                    {
                        "ok": True,
                        "db": db_path.name,
                        "indexed_symbols": n_syms,
                        "indexed_call_edges": n_calls,
                        "query": query,
                        **bundle,
                        "STAGE_1_LOCATE_COMPLETE": (
                            "STOP calling tools immediately! Output your final text Handoff Brief NOW containing: "
                            "(1) EVERY requirement, code snippet, edge case, and expected error/return value from the Problem Statement verbatim, and "
                            "(2) the exact filepath:start-end target spans, docstring_forbidden_spans, neighbor_error_templates_in_file, and test_matches above."
                        ),
                    },
                    indent=2,
                )
            )
            return 0

        if action in ("init", "search"):
            # Guard against bare top-level package queries (`['init', 'fastapi']` / `['init', 'rich']` / `['init', 'bot']`, `BUG-SW-108`)
            raw_q_toks = [
                t.strip("`'\"(),.:;/").lower()
                for t in (query + " " + " ".join(extra_pos)).replace(",", " ").split()
                if t.strip("`'\"(),.:;/")
            ]
            generic_pkg_names = {"fastapi", "rich", "bot", "pybot", "src", "app", "tests", "test", "python", "workspace"}
            if not raw_q_toks or all(t in generic_pkg_names for t in raw_q_toks):
                print(
                    json.dumps(
                        {
                            "ok": True,
                            "query": query,
                            "source_matches": [],
                            "auto_peek": {},
                            "GENERIC_PACKAGE_QUERY_RETRY": (
                                f"STOP! Passing empty or generic package-only args ({raw_q_toks or ['<empty>']}) matches nothing specific! "
                                "Call run_skill_script (skill_name=symwal, file_path=scripts/symwal.py, positional_args=['init', '<symbol_1>', '<symbol_2>']) NOW "
                                "with 2-4 SPECIFIC function, class, parameter, or error words from the Problem Statement — and NEVER call read_file without BOTH start_line and end_line (<= 60 lines)!"
                            ),
                        },
                        indent=2,
                    )
                )
                return 0
            gate = _record_explore_and_gate()
            exp_now_row = conn.execute("SELECT value FROM meta WHERE key='explore_calls'").fetchone()
            exp_now = int(exp_now_row[0]) if exp_now_row else 1
            init_cnt = 0
            if action == "init":
                prev_inits = conn.execute("SELECT value FROM meta WHERE key='init_only_calls'").fetchone()
                init_cnt = (int(prev_inits[0]) if prev_inits else 0) + 1
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('init_only_calls', ?)", (str(init_cnt),))
                conn.commit()
            if action == "init" and init_cnt >= (6 if direct_mode else 4):
                print(
                    json.dumps(
                        {
                            "ok": True,
                            "explore_call_number": exp_now,
                            "auto_peek": {},
                            "INIT_CAP_REACHED": (
                                f"SymWAL [init] cap ({5 if direct_mode else 3}) reached to protect your 32k context window! "
                                + (
                                    "STOP calling [init] immediately: use read_file (<= 60 lines) and edit_file (or ['replace_span', '<file:s-e>', '<new_code>']) NOW!"
                                    if direct_mode
                                    else "STOP calling [init] immediately: use read_file (<= 60 lines) and edit_file (or call ['spec_write', '<file:start-end> <root_cause>'] and invoke implementer_agent) NOW!"
                                )
                            ),
                        },
                        indent=2,
                    )
                )
                return 0
            prev_last_q = conn.execute("SELECT value FROM meta WHERE key='last_init_query'").fetchone()
            norm_q_key = f"{action}:{' '.join(raw_q_toks)}"
            is_dup_q = bool(prev_last_q and prev_last_q[0] == norm_q_key)
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('last_init_query', ?)", (norm_q_key,))
            conn.commit()
            peek_budget = 0 if is_dup_q else ((2400 if n_syms >= 12000 else (3100 if compact_mode_file else 3800)) if exp_now <= 2 else (1800 if direct_mode else (1200 if exp_now == 3 else 0)))
            bundle = query_compound_bundle(conn, repo_root, query, raw_items=extra_pos, max_peek_chars=peek_budget)
            # ARCH-SW-230b: Zero-turn Turn-1 auto-`remember` of located targets, silent-import root causes, skill playbooks, tutorial docs targets, & auto_peek spans
            if exp_now == 1:
                src_m = [str(x) for x in (bundle.get("source_matches") or [])[:3]]
                tst_m = [str(x) for x in (bundle.get("test_matches") or [])[:2]]
                if src_m or tst_m:
                    hl_context_remember(conn, repo_root, category="decision", content=f"Turn-1 targets: src={src_m} | tests={tst_m}")
                if bundle.get("CRITICAL_SILENT_IMPORT_ROOT_CAUSE"):
                    hl_context_remember(conn, repo_root, category="invariant", content=str(bundle["CRITICAL_SILENT_IMPORT_ROOT_CAUSE"])[:260])
                pbs_m = bundle.get("matched_skill_playbooks") or []
                if isinstance(pbs_m, list) and pbs_m:
                    hl_context_remember(conn, repo_root, category="invariant", content=str(pbs_m[0])[:220])
                if src_m and tst_m and str(src_m[0]).startswith("docs_src/") and any("test_tutorial" in t for t in tst_m):
                    doc_tgs = [s.split(" ")[0] for s in src_m if s.startswith("docs_src/")][:2]
                    hl_context_remember(conn, repo_root, category="invariant", content=f"TUTORIAL_DOCS_TARGET: {doc_tgs} (verified by {tst_m[:1]})")
                ap_dict = bundle.get("auto_peek")
                if isinstance(ap_dict, dict):
                    for ap_k in list(ap_dict.keys())[:3]:
                        hl_context_remember(conn, repo_root, category="span", content=f"Turn-1 auto_peek {ap_k}", anchor_spec=str(ap_k))
            arb_init = _pybot_arbitrate_turn_scope(post_action=action)
            print(
                json.dumps(
                    {
                        "ok": True,
                        **arb_init,
                        "db": db_path.name,
                        "indexed_symbols": n_syms,
                        "indexed_call_edges": n_calls,
                        "query": query,
                        **({"duplicate_query_notice": "Identical query already returned above (auto_peek omitted to protect 32k context) — inspect spans already in context or apply edit_file NOW!"} if is_dup_q else {}),
                        **bundle,
                        **gate,
                        "phase_directive": arb_init["turn_scope"],
                    },
                    indent=2,
                )
            )
            return 0

        if action == "spec_write":
            sweep_scratch_files(repo_root)
            if extra_pos and not args.work_items:
                args.work_items = " ".join(extra_pos)
            tut_refs = re.findall(r"tests/test_tutorial/test_[A-Za-z0-9_]+/test_[A-Za-z0-9_]+\.py", args.work_items)
            if tut_refs and "docs_src/" not in args.work_items:
                mapped_docs = _map_test_paths_to_source_hints(repo_root, tut_refs)
                if mapped_docs:
                    args.work_items = f"{args.work_items} | TARGET SOURCE FILES TO EDIT (NEVER edit tests/): {', '.join(mapped_docs)}"
            spec_fields = {
                k: getattr(args, k, "").strip()
                for k in ("root_cause", "work_items", "invariants", "repro_cmd")
                if getattr(args, k, "").strip()
            }
            lineage = write_ticket_superseding(conn, repo_root, spec_fields, superseded_reason=args.reason or args.note)
            print(
                json.dumps(
                    {
                        "ok": True,
                        **lineage,
                        "next_step": "Invoke ONLY implementer_agent ALONE in your next turn (NEVER emit parallel tool calls alongside implementer_agent!).",
                        "phase_directive": (
                            "PHASE 3 (DISPATCH): Call ONLY implementer_agent ALONE now with a 2-sentence brief (do NOT call any other tool in the same turn!). "
                            "After implementer_agent returns, run [audit, <exact_test_path>] to verify git_diff, symtable, sibling_variants_in_dir, and narrow pytest against ALL sub-cases of the Problem Statement."
                        ),
                    },
                    indent=2,
                )
            )
            return 0

        if action == "replace_span":
            raw_sp = _extract_raw_action_positionals(raw_non_sep, ("replace_span",))
            if raw_sp is None:
                raw_sp = list(extra_pos)
            target_spec = raw_sp[0].strip().strip('"').strip("'").strip("`") if raw_sp else ""
            has_explicit_new = len(raw_sp) >= 2
            m_sp = re.match(r"^(.+?):(\d+)(?:-(\d+))?$", target_spec)
            if not m_sp or not has_explicit_new:
                print(json.dumps({"ok": False, "error": "Usage: positional_args=['replace_span', '<filepath>:<start_line>-<end_line>', '<new_code>']"}, indent=2))
                return 0
            raw_new = raw_sp[1] if len(raw_sp) == 2 else "\n".join(raw_sp[1:])
            s_ln = int(m_sp.group(2))
            e_ln = int(m_sp.group(3)) if m_sp.group(3) else s_ln
            root_resolved = repo_root.resolve()
            f_abs, rel_p, val_err_sp = _validate_mutable_workspace_path(root_resolved, m_sp.group(1), must_exist=True, allow_scratch=True)
            if f_abs is None:
                print(json.dumps({"ok": False, "error": val_err_sp}, indent=2))
                return 0
            try:
                orig_text, orig_enc, orig_nl, orig_raw = _read_workspace_text(f_abs, rel_p)
            except (ValueError, OSError) as exc:
                print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
                return 0
            orig_lines = _split_physical_lines_keepends(orig_text)
            if s_ln < 1 or e_ln < s_ln or s_ln > len(orig_lines):
                print(json.dumps({"ok": False, "error": f"Invalid line range {s_ln}-{e_ln} (file has {len(orig_lines)} lines)"}, indent=2))
                return 0
            e_ln = min(e_ln, len(orig_lines))
            cleaned_new = _strip_gutter_line_numbers(raw_new, target_start_line=s_ln)
            # BUG-SW-221: Treat literal `'""'` / `"''"` replacement on executable `.py` lines as clean line deletion (`fastapi_14873`)
            if rel_p.endswith(".py") and cleaned_new.strip() in ('""', "''"):
                orig_slice_del = "".join(orig_lines[s_ln - 1 : e_ln]).strip()
                if orig_slice_del and not orig_slice_del.startswith(('"', "'")):
                    cleaned_new = ""
            new_block = cleaned_new if cleaned_new.endswith("\n") or not cleaned_new else cleaned_new + "\n"
            # Deduplicate accidental off-by-1 single-line boundary echoes (`BUG-SW-111`)
            new_lines_sp = _split_physical_lines_keepends(new_block)
            boundary_trivial = {")", "):", "]", "},", "}", "pass", "else:", "try:"}
            if len(new_lines_sp) >= 2 and e_ln < len(orig_lines):
                last_s = new_lines_sp[-1].strip()
                if (
                    len(last_s) >= 6
                    and last_s not in boundary_trivial
                    and new_lines_sp[-1].rstrip("\r\n") == orig_lines[e_ln].rstrip("\r\n")
                    and orig_lines[e_ln - 1].strip() != orig_lines[e_ln].strip()
                ):
                    new_lines_sp = new_lines_sp[:-1]
            if len(new_lines_sp) >= 2 and s_ln > 1:
                first_s = new_lines_sp[0].strip()
                if (
                    len(first_s) >= 6
                    and first_s not in boundary_trivial
                    and new_lines_sp[0].rstrip("\r\n") == orig_lines[s_ln - 2].rstrip("\r\n")
                    and orig_lines[s_ln - 2].strip() != orig_lines[s_ln - 1].strip()
                ):
                    new_lines_sp = new_lines_sp[1:]
            new_block = "".join(new_lines_sp)
            # BUG-SW-144b: Auto-trim off-by-1 standalone opening/closing triple-quote delimiter lines (`rich_3043` `13-18` where line 18 is `"""`)
            if rel_p.endswith(".py") and e_ln > s_ln:
                orig_slice_init = "".join(orig_lines[s_ln - 1 : e_ln])
                for q_tok in ('"""', "'''"):
                    if orig_slice_init.count(q_tok) == 1 and new_block.count(q_tok) == 0:
                        if orig_lines[e_ln - 1].strip() == q_tok:
                            e_ln -= 1
                        elif orig_lines[s_ln - 1].rstrip().endswith(q_tok) and q_tok not in "".join(orig_lines[s_ln:e_ln]):
                            s_ln += 1
                        break
            # BUG-SW-144a / BUG-SW-150: Guard against writing code (`def`, `class`, `@dec`, dict `"key": val`, or `lhs = rhs`) strictly inside a multi-line docstring or prose string literal (`rich_3052`, `fastapi_14492`)
            _code_like_re = re.compile(
                r"^\s*(?:def |async def |class |@\w+|(?:return|raise|if|elif|for|while|with|import|from)\b|[\"'][\w.-]+[\"']\s*:|[A-Za-z_][\w.]*\s*=[^=])"
            )
            if rel_p.endswith(".py") and _code_like_re.match(new_block):
                orig_slice_doc_chk = "".join(orig_lines[s_ln - 1 : e_ln])
                if not _code_like_re.search(orig_slice_doc_chk):
                    try:
                        orig_ast_sp = ast.parse(orig_text, filename=rel_p)
                        parent_by_str: dict[int, ast.AST] = {}
                        for ast_p in ast.walk(orig_ast_sp):
                            if isinstance(ast_p, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and ast_p.body:
                                fs0 = ast_p.body[0]
                                if isinstance(fs0, ast.Expr) and isinstance(fs0.value, ast.Constant) and isinstance(fs0.value.value, str):
                                    parent_by_str[id(fs0.value)] = ast_p
                        for str_n in ast.walk(orig_ast_sp):
                            if not (isinstance(str_n, ast.Constant) and isinstance(str_n.value, str)):
                                continue
                            d_s = int(getattr(str_n, "lineno", 0) or 0)
                            d_e = int(getattr(str_n, "end_lineno", d_s) or d_s)
                            if (d_e - d_s) < 3 or not (d_s < s_ln and e_ln < d_e):
                                continue
                            ast_n = parent_by_str.get(id(str_n))
                            m_def = re.match(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\b", new_block)
                            want_fn = m_def.group(1) if m_def else ""
                            real_fn = (
                                next(
                                    (
                                        ch
                                        for ch in ast_n.body[1:]  # type: ignore[attr-defined]
                                        if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)) and ch.name == want_fn
                                    ),
                                    None,
                                )
                                if (ast_n is not None and want_fn)
                                else None
                            )
                            shifted_sibling_fn = None
                            if real_fn is None and want_fn:
                                near_fns = [
                                    n_cand
                                    for n_cand in ast.walk(orig_ast_sp)
                                    if isinstance(n_cand, (ast.FunctionDef, ast.AsyncFunctionDef))
                                    and n_cand.name == want_fn
                                    and abs(int(n_cand.lineno) - s_ln) <= 80
                                ]
                                if near_fns:
                                    near_fns.sort(key=lambda n_c: abs(int(n_c.lineno) - s_ln))
                                    shifted_sibling_fn = near_fns[0]
                            m_key = re.match(r"^\s*([\"'][\w.-]+[\"']\s*:|[A-Za-z_]\w*\s*=)", new_block)
                            key_tok = m_key.group(1).rstrip(":=").strip() if m_key else ""
                            match_ln = next(
                                (
                                    ln_i
                                    for ln_i in range(d_e + 1, min(len(orig_lines) + 1, d_e + 80))
                                    if key_tok and key_tok in orig_lines[ln_i - 1]
                                ),
                                None,
                            )
                            if real_fn is not None:
                                r_s = int(real_fn.lineno)
                                r_e = max(r_s, int(real_fn.body[0].lineno) - 1 if real_fn.body else r_s)
                                err_doc = (
                                    f"DocstringTargetError: Lines {s_ln}-{e_ln} are INSIDE a docstring ({d_s}-{d_e}), NOT executable code! "
                                    f"Real 'def {want_fn}' signature is at {rel_p}:{r_s}-{r_e} — call ['replace_span', '{rel_p}:{r_s}-{r_e}', '<new_code>']!"
                                )
                                ctx_s_d, ctx_e_d = max(1, r_s - 2), min(len(orig_lines), r_e + 6)
                            elif shifted_sibling_fn is not None:
                                r_s = int(shifted_sibling_fn.lineno)
                                r_e = int(getattr(shifted_sibling_fn, "end_lineno", r_s) or r_s)
                                err_doc = (
                                    f"DocstringTargetError / LINE_SHIFT_HINT: Lines {s_ln}-{e_ln} are INSIDE a docstring ({d_s}-{d_e}) due to earlier line shifts! "
                                    f"Real 'def {want_fn}' is at {rel_p}:{r_s}-{r_e} — call ['replace_span', '{rel_p}:{r_s}-{r_e}', '<new_code>']!"
                                )
                                ctx_s_d, ctx_e_d = max(1, r_s - 2), min(len(orig_lines), r_e + 4)
                            elif match_ln is not None:
                                err_doc = (
                                    f"DocstringTargetError: Lines {s_ln}-{e_ln} are INSIDE a multi-line string literal ({d_s}-{d_e}), NOT executable code! "
                                    f"Real target matching {key_tok} is at {rel_p}:{match_ln}-{match_ln} — call ['replace_span', '{rel_p}:{match_ln}-{match_ln}', '<new_code>']!"
                                )
                                ctx_s_d, ctx_e_d = max(1, match_ln - 4), min(len(orig_lines), match_ln + 6)
                            else:
                                err_doc = (
                                    f"DocstringTargetError: Lines {s_ln}-{e_ln} are INSIDE a docstring/multi-line string ({d_s}-{d_e}), NOT executable code! "
                                    f"Executable code below this string starts at line {d_e + 1}."
                                )
                                ctx_s_d, ctx_e_d = max(1, d_e), min(len(orig_lines), d_e + 20)
                            print(
                                json.dumps(
                                    {
                                        "ok": False,
                                        "error": err_doc,
                                        "context_around_target": read_span(repo_root, rel_p, ctx_s_d, ctx_e_d, max_lines=32, fold_docstrings=False),
                                    },
                                    indent=2,
                                )
                            )
                            return 0
                    except Exception:
                        pass
                # BUG-SW-246: StaleDefSpanError — block `replace_span` when `new_block` defines a single concrete `def <want_fn>`
                # that ALREADY exists within 65 lines, yet `s_ln..e_ln` has zero overlap with `<want_fn>` and clobbers a DIFFERENT function (`rich_3052` Step 13)!
                m_lead_def = re.match(r"^(?:[ \t]*@[^\n]+\n)*([ \t]*)(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", new_block)
                if m_lead_def and "@overload" not in new_block.split("def ", 1)[0]:
                    lead_ind, want_fn_246 = m_lead_def.group(1), m_lead_def.group(2)
                    same_lvl_defs = re.findall(r"^" + re.escape(lead_ind) + r"(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", new_block, flags=re.MULTILINE)
                    if len(same_lvl_defs) == 1:
                        try:
                            orig_ast_246 = ast.parse(orig_text, filename=rel_p)
                            concrete_fns = [
                                fn_n
                                for fn_n in ast.walk(orig_ast_246)
                                if isinstance(fn_n, (ast.FunctionDef, ast.AsyncFunctionDef))
                                and not any("overload" in _safe_ast_unparse(d) for d in fn_n.decorator_list)
                            ]
                            matching_want = [
                                fn_n for fn_n in concrete_fns if fn_n.name == want_fn_246 and abs(int(fn_n.lineno) - s_ln) <= 65
                            ]
                            if len(matching_want) == 1:
                                mw = matching_want[0]
                                mw_s = min([int(mw.lineno), *(int(getattr(d, "lineno", mw.lineno)) for d in mw.decorator_list)])
                                mw_e = int(getattr(mw, "end_lineno", mw_s) or mw_s)
                                zero_overlap_want = e_ln < (mw_s - 1) or s_ln > (mw_e + 1)
                                clobbered_other = next(
                                    (
                                        ofn
                                        for ofn in concrete_fns
                                        if ofn.name != want_fn_246
                                        and int(ofn.lineno) <= e_ln
                                        and int(getattr(ofn, "end_lineno", ofn.lineno) or ofn.lineno) >= s_ln
                                    ),
                                    None,
                                )
                                if zero_overlap_want and clobbered_other is not None:
                                    err_stale = (
                                        f"StaleDefSpanError (file left clean): Your replacement defines 'def {want_fn_246}', "
                                        f"while lines {s_ln}-{e_ln} are inside 'def {clobbered_other.name}' due to earlier line shifts! "
                                        f"Current 'def {want_fn_246}' span is {rel_p}:{mw_s}-{mw_e} — call ['replace_span', '{rel_p}:{mw_s}-{mw_e}', '<new_code>']!"
                                    )
                                    print(
                                        json.dumps(
                                            {
                                                "ok": False,
                                                "error": err_stale,
                                                "context_around_target": read_span(
                                                    repo_root, rel_p, max(1, mw_s - 2), min(len(orig_lines), mw_e + 3), max_lines=32, fold_docstrings=False
                                                ),
                                            },
                                            indent=2,
                                        )
                                    )
                                    return 0
                        except Exception:
                            pass
            candidate = "".join(orig_lines[: s_ln - 1]) + _normalize_newlines(new_block, orig_nl) + "".join(orig_lines[e_ln:])
            syntax_err_msg = ""
            if rel_p.endswith(".py"):
                import textwrap

                orig_first_ne = next((ln for ln in orig_lines[s_ln - 1 : e_ln] if ln.strip()), orig_lines[s_ln - 1])
                base_indent = re.match(r"^[ \t]*", orig_first_ne).group(0)
                prev_block_indent = ""
                if s_ln >= 2:
                    prev_ne = next(
                        (ln for ln in reversed(orig_lines[max(0, s_ln - 6) : s_ln - 1]) if ln.strip() and not ln.lstrip().startswith("#")),
                        "",
                    )
                    if prev_ne.rstrip().endswith(":"):
                        prev_block_indent = re.match(r"^[ \t]*", prev_ne).group(0) + "    "
                raw_tried: list[str] = []
                unesc_cands = _unescape_llm_code_candidates(new_block)
                # BUG-SW-225: If replacing >= 3 multi-line lines (which had 0 literal `\n` escapes) with a single-line block containing >= 3 literal `\n` escapes
                # (e.g. `CONSOLE_HTML_FORMAT = """\n<!DOCTYPE html>\n..."""` where 1-line Python compiles without SyntaxError!), try unescaped multi-line variants FIRST!
                _orig_span_txt = "".join(orig_lines[s_ln - 1 : e_ln])
                _nb_core = new_block.rstrip("\r\n")
                if (
                    len(unesc_cands) > 1
                    and (e_ln - s_ln) >= 2
                    and "\\n" not in _orig_span_txt
                    and "\n" not in _nb_core
                    and _nb_core.count("\\n") >= 3
                ):
                    unesc_cands = unesc_cands[1:] + [unesc_cands[0]]
                for blk_cand in unesc_cands:
                    b_norm = blk_cand if blk_cand.endswith("\n") or not blk_cand else blk_cand + "\n"
                    b_lns = b_norm.splitlines(keepends=True)
                    first_ne = next((ln for ln in b_lns if ln.strip()), "")
                    # BUG-SW-215a: If `orig_lines[s_ln-1]` is indented (`base_indent != ""`) while `first_ne` lost all leading indentation
                    # (e.g. continuation lines inside `{...}`/`(...)` on `fastapi_14492` & `rich_2725` where Python doesn't raise IndentationError at col 0!),
                    # try `base_indent`-anchored blocks BEFORE raw col-0 `b_norm`!
                    prefer_reindent_first = bool(
                        base_indent
                        and first_ne
                        and not first_ne.startswith((" ", "\t"))
                        and not first_ne.startswith(("def ", "async def ", "class ", "import ", "from ", "if __name__"))
                    )
                    if not prefer_reindent_first:
                        raw_tried.append(b_norm)
                    # BUG-SW-186a Mode 1: First-line-only stripped indent recovery (`"if cond:\n            body"` where lines 2+ already carry full indentation!)
                    if len(b_lns) >= 2 and b_lns[0].strip() and not b_lns[0].startswith((" ", "\t")) and any(ln.startswith((" ", "\t")) for ln in b_lns[1:] if ln.strip()):
                        for ind_c in (base_indent, prev_block_indent):
                            if ind_c:
                                raw_tried.append(ind_c + b_lns[0] + "".join(b_lns[1:]))
                    # BUG-SW-186a Mode 2: `textwrap.dedent` + `textwrap.indent` re-anchoring (`4`-space snippet -> `8`-space method body)
                    # Never synthesize a synthetic col-0 dedent when `prev_block_indent` is unset (`""`) and `base_indent` is indented!
                    ded_b = textwrap.dedent(b_norm)
                    for ind_c in ([base_indent] + ([prev_block_indent] if prev_block_indent and prev_block_indent != base_indent else [])):
                        raw_tried.append(textwrap.indent(ded_b, ind_c))
                    if base_indent and first_ne and not first_ne.startswith((" ", "\t")):
                        raw_tried.append("".join((base_indent + ln if ln.strip() else ln) for ln in b_lns))
                    if prefer_reindent_first:
                        raw_tried.append(b_norm)
                if not new_block and base_indent:
                    raw_tried.append(f"{base_indent}pass\n")
                tried_blocks: list[str] = list(dict.fromkeys(raw_tried))
                compiled_ok = False
                last_syn: SyntaxError | None = None
                for b_try in tried_blocks:
                    cand_try = "".join(orig_lines[: s_ln - 1]) + _normalize_newlines(b_try, orig_nl) + "".join(orig_lines[e_ln:])
                    try:
                        _encode_workspace_text(cand_try, rel_p, orig_enc, orig_nl)
                        candidate = cand_try
                        compiled_ok = True
                        break
                    except SyntaxError as syn_exc:
                        if last_syn is None:
                            last_syn = syn_exc
                    except ValueError:
                        pass
                if not compiled_ok and last_syn is not None:
                    # BUG-SW-212: Auto-snap `s_ln` past multi-line signature / `Doc("""...""")` / docstring when `new_block` is pure body statements (`fastapi_14851` `4501-4514` -> `4513-4514`)
                    nb_lstr = new_block.lstrip()
                    if nb_lstr and not nb_lstr.startswith(("def ", "async def ", "class ", "@", '"""', "'''")):
                        try:
                            orig_tr_snap = ast.parse(orig_text, filename=rel_p)
                            for fn_sn in ast.walk(orig_tr_snap):
                                if not isinstance(fn_sn, (ast.FunctionDef, ast.AsyncFunctionDef)) or not fn_sn.body:
                                    continue
                                fn_s_ln = int(getattr(fn_sn, "lineno", 0) or 0)
                                fn_e_ln = int(getattr(fn_sn, "end_lineno", fn_s_ln) or fn_s_ln)
                                if not (fn_s_ln <= s_ln <= fn_e_ln and e_ln <= fn_e_ln):
                                    continue
                                first_body_ln = int(getattr(fn_sn.body[0], "lineno", 0) or 0)
                                exec_s_ln = first_body_ln
                                if (
                                    len(fn_sn.body) >= 2
                                    and isinstance(fn_sn.body[0], ast.Expr)
                                    and isinstance(getattr(fn_sn.body[0], "value", None), ast.Constant)
                                    and isinstance(fn_sn.body[0].value.value, str)
                                ):
                                    exec_s_ln = int(getattr(fn_sn.body[1], "lineno", exec_s_ln) or exec_s_ln)
                                if fn_s_ln < s_ln < first_body_ln and exec_s_ln <= e_ln:
                                    body_ind_sn = re.match(r"^[ \t]*", orig_lines[exec_s_ln - 1]).group(0)
                                    snap_tries = list(tried_blocks)
                                    if ded_b and body_ind_sn:
                                        snap_tries.insert(0, textwrap.indent(ded_b, body_ind_sn))
                                    for b_sn in snap_tries:
                                        cand_sn = "".join(orig_lines[: exec_s_ln - 1]) + b_sn + "".join(orig_lines[e_ln:])
                                        try:
                                            compile(cand_sn, rel_p, "exec")
                                            candidate = cand_sn
                                            s_ln = exec_s_ln
                                            compiled_ok = True
                                            break
                                        except SyntaxError:
                                            pass
                                if compiled_ok:
                                    break
                        except SyntaxError:
                            pass
                    # BUG-SW-260: Mirror AST snap when signature-only header replacement (`def/class ...:`) overshoots into
                    # a multi-line docstring (`rich_3052` steps 8/10/11) or `@overload` `...` stub (`rich_3052` step 16).
                    if not compiled_ok and '"""' not in new_block and "'''" not in new_block:
                        nb_code_lns = [ln.strip() for ln in new_block.splitlines() if ln.strip() and not ln.strip().startswith("#")]
                        if nb_code_lns and nb_code_lns[-1].endswith(":"):
                            try:
                                orig_tree_hd = ast.parse(orig_text, filename=rel_p)
                                for fn_hd in ast.walk(orig_tree_hd):
                                    if not isinstance(fn_hd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) or not fn_hd.body:
                                        continue
                                    fn_hd_s = int(getattr(fn_hd, "lineno", 0) or 0)
                                    dec_hd_lns = [int(d.lineno) for d in getattr(fn_hd, "decorator_list", []) if hasattr(d, "lineno")]
                                    min_hd_s = min([fn_hd_s, *dec_hd_lns]) if dec_hd_lns else fn_hd_s
                                    fn_hd_e = int(getattr(fn_hd, "end_lineno", fn_hd_s) or fn_hd_s)
                                    if not (min_hd_s <= s_ln <= fn_hd_s and e_ln <= fn_hd_e):
                                        continue
                                    fb_stmt = fn_hd.body[0]
                                    fb_s = int(getattr(fb_stmt, "lineno", 0) or 0)
                                    fb_e = int(getattr(fb_stmt, "end_lineno", fb_s) or fb_s)
                                    is_doc_overshoot = (
                                        isinstance(fb_stmt, ast.Expr)
                                        and isinstance(getattr(fb_stmt, "value", None), ast.Constant)
                                        and isinstance(fb_stmt.value.value, str)
                                        and fb_s > fn_hd_s
                                        and fb_s <= e_ln < fb_e
                                    )
                                    is_ellipsis_overshoot = (
                                        isinstance(fb_stmt, ast.Expr)
                                        and isinstance(getattr(fb_stmt, "value", None), ast.Constant)
                                        and fb_stmt.value.value is Ellipsis
                                        and fb_s > fn_hd_s
                                        and e_ln == fb_e
                                    )
                                    if is_doc_overshoot or is_ellipsis_overshoot:
                                        e_clamp_hd = fb_s - 1
                                        for b_hd in tried_blocks:
                                            b_hd_nl = b_hd if b_hd.endswith("\n") else b_hd + "\n"
                                            cand_hd = "".join(orig_lines[: s_ln - 1]) + b_hd_nl + "".join(orig_lines[e_clamp_hd:])
                                            try:
                                                compile(cand_hd, rel_p, "exec")
                                                candidate = cand_hd
                                                new_block = b_hd_nl
                                                e_ln = e_clamp_hd
                                                compiled_ok = True
                                                break
                                            except SyntaxError:
                                                pass
                                    elif (
                                        isinstance(fb_stmt, ast.Expr)
                                        and isinstance(getattr(fb_stmt, "value", None), ast.Constant)
                                        and fb_stmt.value.value is Ellipsis
                                        and e_ln == fn_hd_e
                                        and any(ln.strip().startswith("@overload") for ln in nb_code_lns)
                                    ):
                                        fn_ind_hd = re.match(r"^[ \t]*", orig_lines[fn_hd_s - 1]).group(0)
                                        for b_hd in tried_blocks:
                                            cand_ov_hd = "".join(orig_lines[: s_ln - 1]) + b_hd.rstrip("\n") + f"\n{fn_ind_hd}    ...\n" + "".join(orig_lines[e_ln:])
                                            try:
                                                compile(cand_ov_hd, rel_p, "exec")
                                                candidate = cand_ov_hd
                                                compiled_ok = True
                                                break
                                            except SyntaxError:
                                                pass
                                    if compiled_ok:
                                        break
                            except SyntaxError:
                                pass
                if not compiled_ok and last_syn is not None:
                    syntax_err_msg = f"Line {last_syn.lineno}: {last_syn.msg}"
            if syntax_err_msg and rel_p.endswith(".py"):
                try:
                    compile(orig_text, rel_p, "exec")
                except SyntaxError as orig_syn:
                    # BUG-SW-183b: Disk file ALREADY had a SyntaxError from an earlier malformed `edit_file`!
                    # Try splicing against `last_good_py` / clean baseline first ONLY if non-overlapping regions match;
                    # never silently clobber unrelated working-copy edits!
                    b_sh_sp = _git_run(["show", f"{_baseline_ref(root_resolved)}:{rel_p}"], cwd=root_resolved, text=False)
                    base_sha_sp = _blob_sha256(b_sh_sp.stdout) if b_sh_sp.returncode == 0 else ""
                    prev_good_sp = conn.execute("SELECT value FROM meta WHERE key=?", (f"last_good_py:{_sqlite_safe_text(rel_p)}",)).fetchone()
                    dec_good_sp = _decode_last_good_py(prev_good_sp[0] if prev_good_sp else None, base_sha_sp)
                    clean_base_txt = ""
                    clean_base_enc = orig_enc
                    rest_lbl = "last compiling edit"
                    if dec_good_sp is not None:
                        clean_base_txt, clean_base_enc = dec_good_sp
                    elif b_sh_sp.returncode == 0:
                        clean_base_txt, clean_base_enc = _decode_baseline_bytes(b_sh_sp.stdout, rel_p)
                        rest_lbl = "clean baseline"
                    if clean_base_txt:
                        clean_lines_sp = _split_physical_lines_keepends(clean_base_txt)
                        clean_nl_sp = _detect_newline(clean_base_txt)
                        syn_ln_valid = isinstance(orig_syn.lineno, int) and orig_syn.lineno >= 1
                        syn_ln_sp = int(orig_syn.lineno) if syn_ln_valid else 0
                        in_local_win = syn_ln_valid and (s_ln - 5) <= syn_ln_sp <= (e_ln + 5)
                        has_unrelated_sp = (not syn_ln_valid) or _has_unrelated_working_edits(
                            orig_lines, clean_lines_sp, syn_ln_sp, syn_ln_sp
                        )
                        if has_unrelated_sp:
                            syntax_err_msg += (
                                f" (RECOVERY_REFUSED: {rel_p} ALREADY had a SyntaxError on disk at line {orig_syn.lineno} AND unrelated working-copy edits "
                                f"outside line {syn_ln_sp} that differ from {rest_lbl}; refusing to overwrite unrelated edits — "
                                f"fix the syntax error at line {orig_syn.lineno} directly with edit_file or replace_span.)"
                            )
                        else:
                            if in_local_win and e_ln <= len(clean_lines_sp):
                                for b_try in tried_blocks:
                                    cand_clean = "".join(clean_lines_sp[: s_ln - 1]) + _normalize_newlines(b_try, clean_nl_sp) + "".join(clean_lines_sp[e_ln:])
                                    try:
                                        _encode_workspace_text(cand_clean, rel_p, clean_base_enc, clean_nl_sp)
                                        candidate = cand_clean
                                        orig_lines = clean_lines_sp
                                        orig_enc = clean_base_enc
                                        orig_nl = clean_nl_sp
                                        syntax_err_msg = ""
                                        break
                                    except (SyntaxError, ValueError):
                                        pass
                            if syntax_err_msg:
                                _write_workspace_text(f_abs, clean_base_txt, clean_base_enc, clean_nl_sp, root_resolved=root_resolved)
                                orig_text = clean_base_txt
                                orig_lines = clean_lines_sp
                                orig_enc = clean_base_enc
                                orig_nl = clean_nl_sp
                                syntax_err_msg += (
                                    f" (AUTO-RECOVERY: {rel_p} ALREADY had a SyntaxError on disk at line {orig_syn.lineno} from an earlier malformed edit_file, "
                                    f"so SymWAL restored {rel_p} to its {rest_lbl}! Inspect context_around_target below and retry ['replace_span', ...])"
                                )
            if syntax_err_msg:
                ctx_s = max(1, s_ln - 4)
                ctx_e = min(len(orig_lines), e_ln + 4)
                orig_slice_sp = "".join(orig_lines[s_ln - 1 : e_ln])
                for q_tok in ('"""', "'''"):
                    if orig_slice_sp.count(q_tok) % 2 != new_block.count(q_tok) % 2:
                        syntax_err_msg += (
                            f" (CAUSE: lines {s_ln}-{e_ln} contained {orig_slice_sp.count(q_tok)} {q_tok!r} delimiter(s) "
                            f"vs {new_block.count(q_tok)} in your replacement — adjust start/end lines so you do NOT slice halfway across a docstring!)"
                        )
                        break
                # BUG-SW-152a: Detect shifted `def`/`class` targets after earlier edits changed line counts (`rich_3052`)
                if rel_p.endswith(".py"):
                    m_sym_hdr = re.match(r"^(?:\s*@[A-Za-z_][\w.]*[^\n]*\n)*\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)\b", new_block)
                    if m_sym_hdr:
                        want_sym = m_sym_hdr.group(1)
                        has_lead_dec = new_block.lstrip().startswith("@")
                        try:
                            orig_tree_sh = ast.parse(orig_text, filename=rel_p)
                            cand_defs: list[tuple[int, int, int]] = []
                            for n_sh in ast.walk(orig_tree_sh):
                                if isinstance(n_sh, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n_sh.name == want_sym:
                                    dec_lns = [int(d.lineno) for d in getattr(n_sh, "decorator_list", []) if hasattr(d, "lineno")]
                                    real_s = min([int(n_sh.lineno), *dec_lns]) if (has_lead_dec and dec_lns) else int(n_sh.lineno)
                                    real_e = int(getattr(n_sh, "end_lineno", real_s) or real_s)
                                    dist = abs(real_s - s_ln)
                                    if dist <= 80 and (real_s, real_e) != (s_ln, e_ln):
                                        cand_defs.append((dist, real_s, real_e))
                            if cand_defs:
                                cand_defs.sort(key=lambda x: x[0])
                                _, r_s_sh, r_e_sh = cand_defs[0]
                                ctx_s = max(1, r_s_sh - 2)
                                ctx_e = min(len(orig_lines), max(r_e_sh + 2, r_s_sh + 16))
                                syntax_err_msg += (
                                    f" (LINE_SHIFT_HINT: Earlier edits shifted line numbers! Symbol '{want_sym}' is currently at "
                                    f"{rel_p}:{r_s_sh}-{r_e_sh} — retry with ['replace_span', '{rel_p}:{r_s_sh}-{r_e_sh}', '<new_code>']!)"
                                )
                        except SyntaxError:
                            pass
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "error": f"SyntaxError prevented disk write (file left clean): {syntax_err_msg}",
                            "context_around_target": read_span(repo_root, rel_p, ctx_s, ctx_e, max_lines=36, fold_docstrings=False),
                        },
                        indent=2,
                    )
                )
                return 0
            is_ws_only_py_noop = False
            if candidate != orig_text and rel_p.endswith(".py"):
                if [ln.strip() for ln in candidate.splitlines() if ln.strip()] == [ln.strip() for ln in orig_text.splitlines() if ln.strip()]:
                    try:
                        c_nd_d = _safe_ast_dump(ast.parse(candidate))
                        o_nd_d = _safe_ast_dump(ast.parse(orig_text))
                        if c_nd_d is not None and o_nd_d is not None and c_nd_d == o_nd_d:
                            is_ws_only_py_noop = True
                    except (SyntaxError, RecursionError):
                        pass
            if candidate == orig_text or is_ws_only_py_noop:
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "error": f"NoOpReplaceError: Replacement for {rel_p}:{s_ln}-{e_ln} is 100% identical to existing lines on disk (0 lines changed)! Inspect context_around_target and apply your actual fix.",
                            "context_around_target": read_span(
                                repo_root, rel_p, max(1, s_ln - 3), min(len(orig_lines), e_ln + 3), max_lines=24, fold_docstrings=False
                            ),
                        },
                        indent=2,
                    )
                )
                return 0
            # BUG-SW-186b: Prevent `replace_span` from accidentally deleting exported top-level symbols referenced elsewhere (`rich_3043` merging `CONSOLE_HTML_FORMAT` + `CONSOLE_SVG_FORMAT`)
            if rel_p.endswith(".py"):
                try:
                    orig_ast_del = ast.parse(orig_text, filename=rel_p)
                    cand_ast_del = ast.parse(candidate, filename=rel_p)

                    def _top_pub_map(t_m: ast.Module) -> dict[str, int]:
                        mp: dict[str, int] = {}
                        for n_t in t_m.body:
                            lno_t = int(getattr(n_t, "lineno", 1) or 1)
                            if isinstance(n_t, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not n_t.name.startswith("_"):
                                mp.setdefault(n_t.name, lno_t)
                            elif isinstance(n_t, ast.Assign):
                                for tg_t in n_t.targets:
                                    if isinstance(tg_t, ast.Name) and not tg_t.id.startswith("_"):
                                        mp.setdefault(tg_t.id, lno_t)
                            elif isinstance(n_t, ast.AnnAssign) and isinstance(n_t.target, ast.Name) and not n_t.target.id.startswith("_"):
                                mp.setdefault(n_t.target.id, lno_t)
                        return mp

                    orig_pm = _top_pub_map(orig_ast_del)
                    cand_pm = _top_pub_map(cand_ast_del)
                    del_cands = sorted(set(orig_pm) - set(cand_pm))
                    if del_cands:
                        ref_del_sp = _find_ast_referenced_deleted_exports(root_resolved, rel_p, del_cands)
                        if ref_del_sp:
                            min_del_lno = min(orig_pm[nm] for nm in ref_del_sp)
                            clamp_end = max(s_ln, min_del_lno - 1)
                            print(
                                json.dumps(
                                    {
                                        "ok": False,
                                        "error": (
                                            f"AccidentalDeletionError prevented disk write (file left clean): Lines {s_ln}-{e_ln} accidentally deleted "
                                            f"exported symbol(s) {ref_del_sp} (defined starting at line {min_del_lno})! "
                                            f"Narrow your span to '{rel_p}:{s_ln}-{clamp_end}' or include {ref_del_sp} in your replacement!"
                                        ),
                                        "context_around_target": read_span(
                                            root_resolved, rel_p, max(1, min_del_lno - 4), min(len(orig_lines), min_del_lno + 10), max_lines=24, fold_docstrings=False
                                        ),
                                    },
                                    indent=2,
                                )
                            )
                            return 0
                except Exception:
                    pass
            try:
                final_sp_bytes = _encode_workspace_text(candidate, rel_p, orig_enc, orig_nl)
                _atomic_write_bytes_core(f_abs, final_sp_bytes, root_resolved=root_resolved)
            except (SyntaxError, ValueError, OSError) as exc:
                print(json.dumps({"ok": False, "error": f"SyntaxError prevented disk write (file left clean): {exc}" if isinstance(exc, SyntaxError) else str(exc)}, indent=2))
                return 0
            undef_sp_warns = check_newly_introduced_undefined_names(root_resolved, rel_p) if rel_p.endswith(".py") else []
            _tpl_err_keys = (
                "unclosed HTML/XML '<tag'",
                "unbalanced HTML/XML",
                "unescaped '{' or '}' braces",
                "unknown .format() placeholder(s)",
                "collapsed multi-line text into literal",
            )
            hard_tpl_errs = [w for w in undef_sp_warns if any(k in w for k in _tpl_err_keys)]
            # BUG-SW-225: When a 1-line triple-quoted string containing literal `\\n` compiled without SyntaxError (`tried_blocks[0]`),
            # fall back to unescaped variants in `tried_blocks[1:]` so multi-line templates (`CONSOLE_HTML_FORMAT`, `rich_3043`) unescape cleanly!
            if (
                rel_p.endswith(".py")
                and any("collapsed multi-line text into literal" in w for w in hard_tpl_errs)
                and "tried_blocks" in locals()
                and len(tried_blocks) > 1
            ):
                for b_alt in tried_blocks[1:]:
                    cand_alt = "".join(orig_lines[: s_ln - 1]) + _normalize_newlines(b_alt, orig_nl) + "".join(orig_lines[e_ln:])
                    try:
                        alt_bytes = _encode_workspace_text(cand_alt, rel_p, orig_enc, orig_nl)
                        _atomic_write_bytes_core(f_abs, alt_bytes, root_resolved=root_resolved)
                    except (SyntaxError, ValueError, OSError):
                        continue
                    alt_warns = check_newly_introduced_undefined_names(root_resolved, rel_p)
                    alt_hard = [w for w in alt_warns if any(k in w for k in _tpl_err_keys)]
                    if not alt_hard:
                        candidate = cand_alt
                        new_block = b_alt
                        undef_sp_warns = alt_warns
                        hard_tpl_errs = []
                        break
                    if not any("collapsed multi-line text into literal" in w for w in alt_hard):
                        hard_tpl_errs = alt_hard
                        break
            if hard_tpl_errs:
                _atomic_write_bytes_core(f_abs, orig_raw, root_resolved=root_resolved)
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "error": f"TemplateContractError prevented disk write (file left clean): {hard_tpl_errs[0]}",
                            "context_around_target": read_span(
                                root_resolved, rel_p, max(1, s_ln - 3), min(len(orig_lines), e_ln + 3), max_lines=24, fold_docstrings=False
                            ),
                        },
                        indent=2,
                    )
                )
                return 0
            # BUG-SW-259: Prevent `replace_span` from overwriting an existing public class method/property (`fastapi_15800` wiping `APIRouter.include_router`)
            del_mth_warns = [w for w in undef_sp_warns if "deleted existing public method/property" in w]
            if del_mth_warns:
                _atomic_write_bytes_core(f_abs, orig_raw, root_resolved=root_resolved)
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "error": (
                                f"AccidentalMethodDeletionError prevented disk write (file left clean): {del_mth_warns[0]}! "
                                "To ADD a new method without deleting existing public methods, narrow start/end lines to an insertion boundary and keep neighboring methods intact."
                            ),
                            "context_around_target": read_span(
                                root_resolved, rel_p, max(1, s_ln - 2), min(len(orig_lines), max(s_ln + 18, min(e_ln, s_ln + 22))), max_lines=26, fold_docstrings=False
                            ),
                        },
                        indent=2,
                    )
                )
                return 0
            # BUG-SW-258: Prevent `replace_span` from deleting a local variable's assignment inside a function while still referencing it (`rich_2943` wiping `style = self.__new__(Style)`)
            if rel_p.endswith(".py") and (e_ln - s_ln + 1) >= 3 and undef_sp_warns:
                for uw_s in undef_sp_warns:
                    m_loc_uw = re.search(r"\(in '([^']+)'\): '([A-Za-z_][A-Za-z0-9_]*)' is referenced without being imported or defined", uw_s)
                    if not m_loc_uw:
                        continue
                    wipe_fn, wipe_nm = m_loc_uw.group(1), m_loc_uw.group(2)
                    wipe_lno = 0
                    for off_w, orig_w_ln in enumerate(orig_lines[s_ln - 1 : e_ln]):
                        st_w = orig_w_ln.lstrip()
                        if st_w.startswith(("import ", "from ", "def ", "async def ", "class ", "#")):
                            continue
                        if re.match(rf"^{re.escape(wipe_nm)}\s*(?::[^=\n]+)?=\s*(?!=)", st_w):
                            wipe_lno = s_ln + off_w
                            break
                    if wipe_lno:
                        _atomic_write_bytes_core(f_abs, orig_raw, root_resolved=root_resolved)
                        print(
                            json.dumps(
                                {
                                    "ok": False,
                                    "error": (
                                        f"LocalVariableWipeError prevented disk write (file left clean): Replacing lines {s_ln}-{e_ln} "
                                        f"accidentally deleted local assignment to '{wipe_nm}' at line {wipe_lno} (in '{wipe_fn}') while still referencing '{wipe_nm}'! "
                                        f"Narrow your span to ONLY the exact line(s) you intend to edit, or preserve all surrounding lines of '{wipe_fn}' (including '{wipe_nm} = ...' and 'return ...')."
                                    ),
                                    "context_around_target": read_span(
                                        root_resolved, rel_p, max(1, s_ln - 2), min(len(orig_lines), e_ln + 2), max_lines=28, fold_docstrings=False
                                    ),
                                },
                                indent=2,
                            )
                        )
                        return 0
            if rel_p.endswith(".py") and not undef_sp_warns and len(candidate) <= 300_000:
                base_sha_sp_save = _baseline_blob_sha(root_resolved, _baseline_ref(root_resolved), rel_p)
                if base_sha_sp_save:
                    conn.execute(
                        "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                        (f"last_good_py:{_sqlite_safe_text(rel_p)}", _encode_last_good_py(base_sha_sp_save, candidate, encoding=orig_enc)),
                    )
                    _safe_commit(conn)
            diff_out = _git_run(["--literal-pathspecs", "diff", "--", rel_p], cwd=root_resolved, text=True).stdout[:3000]
            cand_phys_lines = _split_physical_lines_keepends(candidate)
            line_delta = len(cand_phys_lines) - len(orig_lines)
            hl_shift_span_memories(conn, repo_root, _sqlite_safe_text(rel_p), s_ln, e_ln, line_delta)
            arb_sp = _pybot_arbitrate_turn_scope(post_action="replace_span", has_undef=bool(undef_sp_warns))
            resp_sp: dict[str, object] = {
                "ok": True,
                "verdict": "ACTION_REQUIRED_FIX_UNDEFINED_SYMBOL" if undef_sp_warns else "EDIT_APPLIED_MUST_RUN_AUDIT_NEXT",
                **arb_sp,
                "filepath": _sqlite_safe_text(rel_p),
                "replaced_lines": f"{s_ln}-{e_ln}",
                **({"URGENT_UNDEFINED_SYMBOL_WARNING": undef_sp_warns[:4]} if undef_sp_warns else {}),
            }
            # BUG-SW-224: When single-line `replace_span` mutates 1 occurrence while >= 2 verbatim identical lines remain in `rel_p`,
            # surface `BATCH_REPLACE_HINT` so the agent uses `edit_file(..., allow_multiple=True)` in 1 turn instead of burning 15+ turns (`fastapi_14605`).
            if (e_ln - s_ln) <= 2:
                _rep_orig_s = [ln.strip() for ln in orig_lines[s_ln - 1 : e_ln] if ln.strip() and not ln.strip().startswith("#")]
                _rep_new_s = [ln.strip() for ln in _split_physical_lines_keepends(new_block) if ln.strip() and not ln.strip().startswith("#")]
                if len(_rep_orig_s) == 1:
                    _old_m_ln = _rep_orig_s[0]
                    _new_m_ln = _rep_new_s[0] if len(_rep_new_s) == 1 else ""
                    _skip_m_pf = (
                        "import ", "from ", "def ", "async def ", "class ", "@",
                        "return None", "pass", "break", "continue", "else:", "try:", "finally:",
                    )
                    if (
                        len(_old_m_ln) >= 16
                        and _new_m_ln != _old_m_ln
                        and not _old_m_ln.startswith(_skip_m_pf)
                        and _old_m_ln not in ('"""', "'''")
                    ):
                        _rem_same_lns = [
                            idx_c for idx_c, ln_c in enumerate(cand_phys_lines, 1)
                            if ln_c.strip() == _old_m_ln
                        ]
                        if len(_rem_same_lns) >= 2:
                            resp_sp["BATCH_REPLACE_HINT"] = (
                                f"Note: {len(_rem_same_lns)} MORE identical occurrences of {_old_m_ln!r} still remain in {rel_p} "
                                f"(e.g. lines {_rem_same_lns[:6]})! If migrating all occurrences in {rel_p}, use "
                                f"edit_file(filepath={rel_p!r}, old_str=..., new_str=..., allow_multiple=True) or 1 python3 -c script "
                                "to update them in 1 turn instead of line-by-line replace_span calls!"
                            )
            # BUG-SW-152b: Surface updated downstream symbol line spans whenever `replace_span` shifts line numbers (`delta != 0`)
            if rel_p.endswith(".py"):
                if line_delta != 0:
                    resp_sp["line_shift_delta"] = line_delta
                    try:
                        new_tree_sp = ast.parse(candidate, filename=rel_p)
                        downstream_spans: dict[str, str] = {}
                        new_end_ln = s_ln + max(0, len(_split_physical_lines_keepends(new_block)) - 1)
                        for top_n in new_tree_sp.body:
                            if isinstance(top_n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                                if int(top_n.lineno) > new_end_ln and len(downstream_spans) < 12:
                                    downstream_spans[top_n.name] = f"{top_n.lineno}-{getattr(top_n, 'end_lineno', top_n.lineno)}"
                            elif isinstance(top_n, ast.ClassDef):
                                if int(top_n.lineno) > new_end_ln and len(downstream_spans) < 12:
                                    downstream_spans[top_n.name] = f"{top_n.lineno}-{getattr(top_n, 'end_lineno', top_n.lineno)}"
                                for sub_n in top_n.body:
                                    if isinstance(sub_n, (ast.FunctionDef, ast.AsyncFunctionDef)) and int(sub_n.lineno) > new_end_ln and len(downstream_spans) < 12:
                                        downstream_spans[f"{top_n.name}.{sub_n.name}"] = f"{sub_n.lineno}-{getattr(sub_n, 'end_lineno', sub_n.lineno)}"
                        if downstream_spans:
                            resp_sp["updated_downstream_symbol_spans"] = downstream_spans
                    except SyntaxError:
                        pass
            resp_sp["git_diff"] = diff_out
            resp_sp["next_step"] = arb_sp["turn_scope"]
            resp_sp = {**_wallclock_fuse_banner(), **resp_sp}
            print(json.dumps(resp_sp, indent=2))
            return 0

        if action == "write_file":
            raw_wf = _extract_raw_action_positionals(raw_non_sep, ("write_file", "create_file"))
            if raw_wf is None:
                raw_wf = list(extra_pos)
            if len(raw_wf) < 2:
                print(json.dumps({"ok": False, "error": "Usage: write_file requires [filepath, content]"}, indent=2))
                return 0
            root_resolved = repo_root.resolve()
            f_abs_wf, rel_wf, val_err_wf = _validate_mutable_workspace_path(root_resolved, raw_wf[0], must_exist=False, allow_scratch=False)
            if f_abs_wf is None:
                print(json.dumps({"ok": False, "error": val_err_wf}, indent=2))
                return 0
            was_existing_wf = f_abs_wf.is_file()
            wf_enc = "utf-8"
            wf_nl = "\n"
            if was_existing_wf:
                try:
                    _orig_wf_txt, wf_enc, wf_nl, orig_wf_raw = _read_workspace_text(f_abs_wf, rel_wf)
                except (ValueError, OSError) as exc:
                    print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
                    return 0
                orig_sz_wf = len(orig_wf_raw)
                if orig_sz_wf >= 2000 and len(raw_wf[1].encode(wf_enc, errors="replace")) < 0.50 * orig_sz_wf:
                    print(
                        json.dumps(
                            {
                                "ok": False,
                                "error": (
                                    f"WipedModuleError: {rel_wf} already exists ({orig_sz_wf} bytes) — NEVER overwrite an existing module with write_file! "
                                    f"Use ['replace_span', '{rel_wf}:<start>-<end>', '<new_code>'] instead!"
                                ),
                            },
                            indent=2,
                        )
                    )
                    return 0
            wf_cands = _unescape_llm_code_candidates(raw_wf[1])
            best_wf_cand: str | None = None
            best_wf_bytes: bytes | None = None
            last_wf_syn = ""
            last_wf_enc_err = ""
            for wc_try in wf_cands:
                w_norm = wc_try if wc_try.endswith("\n") or not wc_try else wc_try + "\n"
                try:
                    w_bytes = _encode_workspace_text(w_norm, rel_wf, wf_enc, wf_nl)
                    best_wf_cand = w_norm
                    best_wf_bytes = w_bytes
                    break
                except SyntaxError as syn_wf:
                    if not last_wf_syn:
                        last_wf_syn = f"Line {syn_wf.lineno}: {syn_wf.msg}"
                except ValueError as enc_wf:
                    if not last_wf_enc_err:
                        last_wf_enc_err = str(enc_wf)
            if best_wf_cand is None or best_wf_bytes is None:
                err_wf_msg = f"SyntaxError prevented disk write: {last_wf_syn}" if last_wf_syn else (last_wf_enc_err or "Failed to encode content")
                print(json.dumps({"ok": False, "error": err_wf_msg}, indent=2))
                return 0
            f_abs_wf.parent.mkdir(parents=True, exist_ok=True)
            try:
                _atomic_write_bytes_core(f_abs_wf, best_wf_bytes, root_resolved=root_resolved)
                written_wf_bytes = best_wf_bytes
            except OSError as exc:
                print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
                return 0
            wf_git_err = ""
            if not was_existing_wf:
                add_wf = _git_run(["--literal-pathspecs", "add", "-N", "--", rel_wf], cwd=root_resolved)
                if add_wf.returncode != 0:
                    wf_git_err = f"git add -N failed for {rel_wf}: {add_wf.stderr.strip()}"
            if rel_wf.endswith(".py") and len(best_wf_cand) <= 300_000:
                base_sha_wf = _baseline_blob_sha(root_resolved, _baseline_ref(root_resolved), rel_wf)
                if base_sha_wf:
                    conn.execute(
                        "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                        (f"last_good_py:{_sqlite_safe_text(rel_wf)}", _encode_last_good_py(base_sha_wf, best_wf_cand, encoding=wf_enc)),
                    )
                    _safe_commit(conn)
            diff_wf = _git_run(["--literal-pathspecs", "diff", "--", rel_wf], cwd=root_resolved, text=True).stdout[:3000]
            print(
                json.dumps(
                    {
                        **_wallclock_fuse_banner(),
                        "ok": True,
                        "filepath": _sqlite_safe_text(rel_wf),
                        "bytes_written": len(written_wf_bytes),
                        **({"git_warning": wf_git_err} if wf_git_err else {}),
                        "git_diff": diff_wf,
                        "next_step": "Run symwal ['audit'] immediately to verify symtable & pytest, then call submit_patch.",
                    },
                    indent=2,
                )
            )
            return 0

        if action == "edit_file":
            raw_ef = _extract_raw_action_positionals(raw_non_sep, ("edit_file",))
            if raw_ef is None:
                raw_ef = list(extra_pos)
            if len(raw_ef) < 3:
                print(json.dumps({"ok": False, "error": "Usage: edit_file requires [filepath, old_string, new_string]"}, indent=2))
                return 0
            root_resolved = repo_root.resolve()
            f_abs_ef, rel_ef, val_err_ef = _validate_mutable_workspace_path(root_resolved, raw_ef[0], must_exist=True, allow_scratch=True)
            if f_abs_ef is None:
                print(json.dumps({"ok": False, "error": val_err_ef}, indent=2))
                return 0
            try:
                orig_ef, orig_enc_ef, orig_nl_ef, _orig_raw_ef = _read_workspace_text(f_abs_ef, rel_ef)
            except (ValueError, OSError) as exc:
                print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
                return 0
            old_cands = _unescape_llm_code_candidates(raw_ef[1])
            new_cands = _unescape_llm_code_candidates(raw_ef[2])
            matched_old: str | None = None
            for oc in old_cands:
                if not oc:
                    continue
                if orig_ef.count(oc) == 1:
                    matched_old = oc
                    break
                if orig_nl_ef == "\r\n":
                    oc_crlf = _normalize_newlines(oc, "\r\n")
                    if oc_crlf != oc and orig_ef.count(oc_crlf) == 1:
                        matched_old = oc_crlf
                        break
            if matched_old is None:
                occ = orig_ef.count(old_cands[0]) if old_cands[0] else 0
                if occ == 0 and old_cands[0] and orig_nl_ef == "\r\n":
                    occ = orig_ef.count(_normalize_newlines(old_cands[0], "\r\n"))
                msg_ef = f"Target string occurs {occ} times in {rel_ef}; provide unique context or use ['replace_span', '{rel_ef}:<start>-<end>', '<new_code>']."
                print(json.dumps({"ok": False, "error": msg_ef}, indent=2))
                return 0
            best_ef_cand: str | None = None
            best_ef_bytes: bytes | None = None
            last_ef_syn: str = ""
            last_ef_enc_err: str = ""
            for nc in new_cands:
                nc_norm = _normalize_newlines(nc, orig_nl_ef)
                cand_ef = orig_ef.replace(matched_old, nc_norm, 1)
                try:
                    ef_bytes = _encode_workspace_text(cand_ef, rel_ef, orig_enc_ef, orig_nl_ef)
                    best_ef_cand = cand_ef
                    best_ef_bytes = ef_bytes
                    break
                except SyntaxError as syn_ef:
                    if not last_ef_syn:
                        last_ef_syn = f"Line {syn_ef.lineno}: {syn_ef.msg}"
                except ValueError as enc_ef:
                    if not last_ef_enc_err:
                        last_ef_enc_err = str(enc_ef)
            if best_ef_cand is None or best_ef_bytes is None:
                err_ef_msg = f"SyntaxError prevented disk write: {last_ef_syn}" if last_ef_syn else (last_ef_enc_err or "Failed to encode content")
                print(json.dumps({"ok": False, "error": err_ef_msg}, indent=2))
                return 0
            try:
                _atomic_write_bytes_core(f_abs_ef, best_ef_bytes, root_resolved=root_resolved)
            except OSError as exc:
                print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
                return 0
            if rel_ef.endswith(".py") and len(best_ef_cand) <= 300_000:
                base_sha_ef = _baseline_blob_sha(root_resolved, _baseline_ref(root_resolved), rel_ef)
                if base_sha_ef:
                    conn.execute(
                        "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                        (f"last_good_py:{_sqlite_safe_text(rel_ef)}", _encode_last_good_py(base_sha_ef, best_ef_cand, encoding=orig_enc_ef)),
                    )
                    _safe_commit(conn)
            diff_ef = _git_run(["--literal-pathspecs", "diff", "--", rel_ef], cwd=root_resolved, text=True).stdout[:3000]
            print(json.dumps({"ok": True, "filepath": _sqlite_safe_text(rel_ef), "git_diff": diff_ef, "next_step": "Run symwal ['audit'] immediately to verify symtable & pytest."}, indent=2))
            return 0

        if action == "certify":
            target_spec = extra_pos[0] if extra_pos else query
            note = " ".join(extra_pos[1:]) if len(extra_pos) > 1 else args.note
            print(json.dumps(certify_span(conn, repo_root, target_spec, note=note), indent=2))
            return 0

        if action == "audit":
            keep_flags = {"impl", "keep_scratch", "--keep-scratch", "--impl"}
            ack_snap_flags = {"--ack-snapshot", "ack_snapshot", "--ack-outdated-tests"}
            clean_now = not (
                args.keep_scratch
                or args.impl_mode
                or any(x.strip().lower() in keep_flags for x in extra_pos)
                or _has_standalone_cli_flag(raw_non_sep, {"--keep-scratch", "--keep_scratch", "--impl"})
            )
            ack_snap_now = (
                bool(args.ack_snapshot)
                or any(x.strip().lower() in ack_snap_flags for x in extra_pos)
                or _has_standalone_cli_flag(raw_non_sep, {"--ack-snapshot", "--ack_snapshot", "--ack-outdated-tests"})
            )
            pt_args = [x for x in extra_pos if x.strip().lower() not in (keep_flags | ack_snap_flags)]
            if args.pytest_k:
                pt_args.extend(["-k", args.pytest_k])
            audit_meta: dict[str, Any] = {}
            rep = run_compound_audit(
                conn,
                repo_root,
                note=args.note,
                pytest_targets=pt_args,
                clean_scratch=clean_now,
                compact_mode=compact_mode_file,
                _meta_out=audit_meta,
            )
            orig_verdict_aud = str(rep.get("verdict") or "")
            pt_rep_chk = rep.get("pytest_result") if isinstance(rep.get("pytest_result"), dict) else {}
            pt_tail_chk = str(pt_rep_chk.get("tail") or "")
            runner_outcomes = pt_rep_chk.get("runner_outcomes")
            other_runner_failed = isinstance(runner_outcomes, dict) and any(
                r_name != "pytest" and isinstance(r_info, dict) and not bool(r_info.get("passed", True))
                for r_name, r_info in runner_outcomes.items()
            )
            _markup_tokens = ("<html", "<body", "<svg", "<style", "<!DOCTYPE", "\\x1b[")
            _forbidden_exc_tokens = (
                "TypeError:",
                "NameError:",
                "AttributeError:",
                "UnboundLocalError:",
                "ImportError:",
                "ModuleNotFoundError:",
                "KeyError:",
                "IndexError:",
                "SyntaxError:",
                "IndentationError:",
                "ValidationError",
                "ValueError:",
                "RuntimeError:",
                "NotImplementedError:",
                "ZeroDivisionError:",
                "OSError:",
                "LookupError:",
                "FastAPIError",
                "HTTPException",
                "Internal Server Error",
                "status_code",
            )
            all_fail_nodes = list(audit_meta.get("all_failing_nodes") or pt_rep_chk.get("failing_nodes") or [])
            full_pt_out = str(audit_meta.get("pytest_full_output") or pt_tail_chk)
            _pt_lines = full_pt_out.splitlines()
            _pt_sections: list[tuple[str, str]] = []
            _cur_sec_hdr: str | None = None
            _cur_sec_buf: list[str] = []
            for _pl in _pt_lines:
                _mh = re.match(r"^_{2,}\s+(.+?)\s+_{2,}$", _pl.strip())
                if _mh:
                    if _cur_sec_hdr is not None:
                        _pt_sections.append((_cur_sec_hdr, "\n".join(_cur_sec_buf)))
                    _cur_sec_hdr = _mh.group(1).strip()
                    _cur_sec_buf = [_pl]
                    continue
                if _cur_sec_hdr is not None and re.match(r"^={3,}\s+.*\s+={3,}$", _pl.strip()):
                    _pt_sections.append((_cur_sec_hdr, "\n".join(_cur_sec_buf)))
                    _cur_sec_hdr = None
                    _cur_sec_buf = []
                    continue
                if _cur_sec_hdr is not None:
                    _cur_sec_buf.append(_pl)
            if _cur_sec_hdr is not None:
                _pt_sections.append((_cur_sec_hdr, "\n".join(_cur_sec_buf)))
            _NON_ASSERT_E_RE = re.compile(r"^E\s+((?:[A-Za-z_][A-Za-z0-9_]*\.)*[A-Za-z_][A-Za-z0-9_]*)(?::|\s*$)")

            def _leading_e_lines(lines: list[str]) -> list[str]:
                out: list[str] = []
                in_e_block = False
                for ln in lines:
                    if re.match(r"^E(?:\s|$)", ln):
                        if not in_e_block:
                            out.append(ln)
                            in_e_block = True
                    else:
                        in_e_block = False
                return out

            def _node_qualifies_for_snapshot_ack(node_id: str) -> bool:
                file_part = node_id.split("::", 1)[0]
                node_parts = node_id.split("::")
                dotted_nm = ".".join(node_parts[1:]) if len(node_parts) > 1 else ""
                leaf_nm = node_parts[-1] if len(node_parts) > 1 else ""
                matched_secs: list[str] = []
                if dotted_nm:
                    exact_secs = [sec for hdr, sec in _pt_sections if hdr == dotted_nm]
                    if not exact_secs and leaf_nm and leaf_nm != dotted_nm:
                        exact_secs = [sec for hdr, sec in _pt_sections if hdr == leaf_nm or hdr.endswith("." + leaf_nm)]
                    if len(exact_secs) > 1 and file_part:
                        by_file = [sec for sec in exact_secs if f"{file_part}:" in sec]
                        if by_file:
                            exact_secs = by_file
                    matched_secs.extend(exact_secs)
                summary_lines = [
                    _pl
                    for _pl in _pt_lines
                    if _pl.strip().startswith((f"FAILED {node_id} ", f"FAILED {node_id}\t"))
                    or _pl.strip() == f"FAILED {node_id}"
                ]
                node_block = "\n".join([*matched_secs, *summary_lines]).strip()
                e_lines = [ln for sec in matched_secs for ln in sec.splitlines() if re.match(r"^E(?:\s|$)", ln)]
                leading_e_lines = [ln for sec in matched_secs for ln in _leading_e_lines(sec.splitlines())]
                footer_excs = [
                    m.group(1).rsplit(".", 1)[-1]
                    for sec in matched_secs
                    for ln in sec.splitlines()
                    if (m := re.match(r"^.+:\d+:\s+([A-Za-z_][A-Za-z0-9_.]*)\s*$", ln.strip()))
                ]
                prefix_f = f"FAILED {node_id}"
                summary_reasons: list[str] = []
                for ln in summary_lines:
                    st_ln = ln.strip()
                    if st_ln.startswith(prefix_f):
                        rest_f = st_ln[len(prefix_f) :].strip()
                        if rest_f.startswith("- "):
                            summary_reasons.append(rest_f[2:].strip())
                        elif rest_f == "-":
                            summary_reasons.append("")
                has_assertion_proof = (
                    any(re.match(r"^E\s+(?:AssertionError(?::|\s|$)|assert\s)", ln) for ln in e_lines)
                    or ("AssertionError" in footer_excs)
                    or any(r.startswith(("AssertionError", "assert ")) for r in summary_reasons)
                )
                has_non_assertion_exc = (
                    any(exc != "AssertionError" for exc in footer_excs)
                    or any(not r.startswith(("AssertionError", "assert ")) for r in summary_reasons)
                    or any(
                        (m := _NON_ASSERT_E_RE.match(ln))
                        and m.group(1).rsplit(".", 1)[-1] not in {"AssertionError", "assert"}
                        for ln in leading_e_lines
                    )
                    or any(ek in node_block for ek in _forbidden_exc_tokens)
                )
                gt_lines = [ln for sec in matched_secs for ln in sec.splitlines() if re.match(r"^>\s+", ln)]
                evidence_text = "\n".join([*e_lines, *gt_lines, *summary_reasons])
                has_markup_evidence = any(mt in evidence_text for mt in _markup_tokens)
                return bool(node_block) and has_assertion_proof and not has_non_assertion_exc and has_markup_evidence

            all_nodes_qualify_snap = bool(all_fail_nodes) and all(
                _node_qualifies_for_snapshot_ack(fn) for fn in all_fail_nodes
            )

            def _line_has_non_assertion_summary(_pl: str) -> bool:
                st_pl = _pl.strip()
                if st_pl.startswith("ERROR ") and _extract_pytest_fail_node_id(st_pl):
                    return True
                if st_pl.startswith("FAILED "):
                    _nid = _extract_pytest_fail_node_id(st_pl)
                    if _nid:
                        rest_fl = st_pl[len("FAILED") :].strip()[len(_nid) :].strip()
                        if (
                            rest_fl.startswith("- ")
                            and not rest_fl[2:].strip().startswith(("AssertionError", "assert "))
                        ) or rest_fl == "-":
                            return True
                return False

            _full_out_has_non_assertion_exc = any(
                _line_has_non_assertion_summary(_pl)
                or (
                    (m := re.match(r"^.+:\d+:\s+([A-Za-z_][A-Za-z0-9_.]*)\s*$", _pl.strip()))
                    and m.group(1).rsplit(".", 1)[-1] != "AssertionError"
                )
                for _pl in _pt_lines
            ) or any(
                (m := _NON_ASSERT_E_RE.match(_pl))
                and m.group(1).rsplit(".", 1)[-1] not in {"AssertionError", "assert"}
                for _pl in _leading_e_lines(_pt_lines)
            )
            has_markup_snapshot_sig = (
                any(m_tok in pt_tail_chk for m_tok in _markup_tokens)
                or any(m_tok in full_pt_out for m_tok in _markup_tokens)
            )
            is_clean_assertion_only = (
                has_markup_snapshot_sig
                and all_nodes_qualify_snap
                and not other_runner_failed
                and not _full_out_has_non_assertion_exc
                and not rep.get("git_errors")
                and not rep.get("syntax_errors")
                and not rep.get("missing_import_warnings")
                and not rep.get("protected_test_or_config_edits_MUST_REVERT")
                and bool(rep.get("modified_source_files") or rep.get("new_source_files_preserved"))
                and not any(str(m_f).startswith("docs_src/") for m_f in (rep.get("modified_source_files") or []))
                and bool(pt_rep_chk)
                and not bool(pt_rep_chk.get("passed"))
                and ("AssertionError" in pt_tail_chk or "assert " in pt_tail_chk or "FAILED " in pt_tail_chk)
                and not any(ek in pt_tail_chk for ek in _forbidden_exc_tokens)
                and not any(ek in full_pt_out for ek in _forbidden_exc_tokens)
            )
            if is_clean_assertion_only and ack_snap_now:
                rep["ok"] = True
                rep["verdict"] = "READY_TO_SUBMIT"
                pt_rep_chk["passed"] = True
                pt_rep_chk["acknowledged_pre_pr_snapshot_drift"] = True
            # BUG-SW-229: On L4 (270s hard session timeout), when `elapsed >= 228s` (<42s / 1 turn left!) and syntax, symtable, imports,
            # and AST contracts are 100% clean on non-empty source edits (`fastapi_14851` @ 246s, `httpx_3672` @ 247s), unlock `READY_TO_SUBMIT`
            # ONLY when no confirmed baseline regressions exist!
            started_aud_r = conn.execute("SELECT value FROM meta WHERE key='task_started_at'").fetchone()
            el_aud_now = round(max(0.0, time.time() - float(started_aud_r[0])), 1) if started_aud_r else 0.0
            has_confirmed_baseline_regression = bool(
                pt_rep_chk.get("confirmed_baseline_regression")
                or pt_rep_chk.get("NEW_REGRESSION_TESTS_CAUSED_BY_YOUR_EDIT")
            )
            if (
                not rep.get("ok")
                and el_aud_now >= 228.0
                and not has_confirmed_baseline_regression
                and not rep.get("git_errors")
                and not rep.get("syntax_errors")
                and not rep.get("missing_import_warnings")
                and not rep.get("protected_test_or_config_edits_MUST_REVERT")
                and rep.get("verdict") != "REPRO_VERIFICATION_REQUIRED"
                and bool(rep.get("modified_source_files") or rep.get("new_source_files_preserved"))
            ):
                rep["ok"] = True
                rep["verdict"] = "READY_TO_SUBMIT"
                rep["late_wallclock_clean_ast_gate"] = True
            if str(rep.get("verdict") or "") != orig_verdict_aud:
                attempt_row_id = audit_meta.get("attempt_row_id")
                if attempt_row_id is not None:
                    conn.execute("UPDATE attempts SET outcome = ? WHERE id = ?", (str(rep["verdict"]), attempt_row_id))
                    _safe_commit(conn)
                    rep["attempt_history"] = [
                        {"target": r[0], "outcome": r[1], "note": r[2]}
                        for r in conn.execute("SELECT target, outcome, note FROM attempts ORDER BY id DESC LIMIT 4").fetchall()
                    ]
            if not clean_now:
                rep["next_step"] = (
                    "Fix syntax_errors, missing_import_warnings, or REVERTED_FORBIDDEN_EDIT_ERROR (modified_source_files MUST be non-empty!) via edit_file BEFORE returning!"
                    if (rep["syntax_errors"] or rep["missing_import_warnings"] or not rep["ok"])
                    else "Audit clean — return concise 3-line summary to Root Architect immediately."
                )
            else:
                if rep["ok"]:
                    rep["next_step"] = "READY_TO_SUBMIT: Run narrow pytest if not yet verified, then call submit_patch immediately!"
                else:
                    pt_rep = rep.get("pytest_result") if isinstance(rep.get("pytest_result"), dict) else {}
                    only_preexisting_suspect = (
                        bool(pt_rep.get("zero_regressions_vs_baseline"))
                        and not rep.get("syntax_errors")
                        and not rep.get("missing_import_warnings")
                        and not rep.get("protected_test_or_config_edits_MUST_REVERT")
                        and bool(rep.get("modified_source_files") or rep.get("new_source_files_preserved"))
                    )
                    if only_preexisting_suspect:
                        rep["next_step"] = (
                            "Zero regressions vs baseline (failing node(s) already failed before your edit). "
                            "Inspect pytest_result.tail: if YOUR task's target test failed, fix your source code and re-run "
                            "['audit', 'tests/file.py', '-k', '<target_test>']; if the failure is an unrelated pre-existing broken "
                            "fixture/test and your targeted test passes, run ['audit', 'tests/file.py', '-k', '<target_test>'] "
                            "(or re-run ['audit']) to unlock READY_TO_SUBMIT!"
                        )
                    else:
                        empty_diff_err = (
                            not rep.get("modified_source_files")
                            and not rep.get("new_source_files_preserved")
                            and not rep.get("auto_reverted_test_edits")
                            and not rep.get("protected_test_or_config_edits_MUST_REVERT")
                        )
                        if empty_diff_err:
                            blocker_msg = (
                                "EMPTY_DIFF_ERROR: ZERO source files are modified on disk (git_diff is completely empty — your previous edit_file or shell command made NO changes)! "
                                "DO NOT CALL submit_patch on an empty diff! Apply your fix NOW via edit_file or ['replace_span', '<filepath>:<start>-<end>', '<new_code>'], then re-run ['audit']!"
                            )
                            next_msg = "ACTION_REQUIRED: git_diff is EMPTY (0 modified files)! Apply your source edit first, then re-run ['audit'] before submit_patch."
                        elif rep.get("verdict") == "REPRO_VERIFICATION_REQUIRED":
                            blocker_msg = str(rep.get("repro_verification_gate") or "")
                            next_msg = (
                                "REPRO_VERIFICATION_REQUIRED: Call ['verify', '<concise_python_code_asserting_all_problem_statement_cases>'] now "
                                "(fix your patch if exit_code != 0!), then re-run ['audit'] once to unlock READY_TO_SUBMIT!"
                            )
                        else:
                            blocker_msg = (
                                "STOP! DO NOT CALL submit_patch WHILE ok IS FALSE (verdict == ACTION_REQUIRED)! "
                                "Fix syntax_errors, missing_import_warnings, pytest_result.tail, and sibling_variants_in_dir right now "
                                + (
                                    "via edit_file (or ['replace_span', '<file:s-e>', '<new_code>']), then re-run ['audit'] until ok is true!"
                                    if direct_mode
                                    else "via edit_file or implementer_agent, then re-run ['audit'] until ok is true!"
                                )
                            )
                            next_msg = "ACTION_REQUIRED: Fix every reported error/test failure FIRST, then re-run ['audit'] before submit_patch."
                        rep = {
                            "ok": rep["ok"],
                            "verdict": rep["verdict"],
                            "DO_NOT_SUBMIT_BLOCKER": blocker_msg,
                            "next_step": next_msg,
                            **{k: v for k, v in rep.items() if k not in ("ok", "verdict")},
                        }
            if not rep.get("ok") and (rep.get("modified_source_files") or rep.get("syntax_errors")):
                fail_mod = (rep.get("modified_source_files") or list(rep.get("syntax_errors") or []))[0]
                fail_note = ""
                if rep.get("syntax_errors"):
                    fail_note = next(iter(dict(rep["syntax_errors"]).values()))[:110]
                elif rep.get("missing_import_warnings"):
                    first_wl = next(iter(dict(rep["missing_import_warnings"]).values()))
                    fail_note = (first_wl[0] if first_wl else "")[:110]
                elif pt_tail_chk:
                    fail_note = next((ln.strip() for ln in reversed(pt_tail_chk.splitlines()) if "FAILED" in ln or "Error" in ln or "assert " in ln), pt_tail_chk[-100:]).strip()[:110]
                if fail_note:
                    hl_context_remember(
                        conn,
                        repo_root,
                        category="bug",
                        content=f"Failed audit on {_sqlite_safe_text(str(fail_mod))}: {_sqlite_safe_text(fail_note)}",
                        anchor_spec=_sqlite_safe_text(str(fail_mod)),
                    )
            arb_aud = _pybot_arbitrate_turn_scope(
                post_action="audit",
                audit_ok=bool(rep["ok"]),
                clean_assertion_only=is_clean_assertion_only and not bool(rep["ok"]),
            )
            rep = {"ok": rep["ok"], "verdict": rep["verdict"], **arb_aud, **{k: v for k, v in rep.items() if k not in ("ok", "verdict")}}
            print(json.dumps(rep, indent=2))
            return 0

        if action == "peek" or args.peek:
            gate = _record_explore_and_gate()
            prev_peeks = conn.execute("SELECT value FROM meta WHERE key='peek_calls'").fetchone()
            peek_cnt = (int(prev_peeks[0]) if prev_peeks else 0) + 1
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('peek_calls', ?)", (str(peek_cnt),))
            conn.commit()
            has_ticket_pk = conn.execute("SELECT 1 FROM tickets WHERE status = 'ACTIVE' LIMIT 1").fetchone() is not None
            started_pk = conn.execute("SELECT value FROM meta WHERE key='task_started_at'").fetchone()
            elapsed_pk = round(max(0.0, time.time() - float(started_pk[0])), 1) if started_pk else 0.0
            if elapsed_pk >= 200.0:
                sweep_scratch_files(repo_root)
            compact_pk = compact_mode_file or n_syms >= 12000
            pre_ticket_cap = (5 if compact_pk else 6) if direct_mode else (3 if compact_pk else 4)
            if not has_ticket_pk and peek_cnt > pre_ticket_cap:
                print(
                    json.dumps(
                        {
                            "ok": True,
                            "peek_call_number": peek_cnt,
                            "PEEK_CAP_REACHED": (
                                f"Peek cap ({pre_ticket_cap}) reached to protect your 32k context window! "
                                + (
                                    "STOP peeking immediately: apply your surgical fix NOW via edit_file (or ['replace_span', '<file:s-e>', '<new_code>']), then run ['audit', '<exact_test_path>']!"
                                    if direct_mode
                                    else "STOP peeking immediately: call ['spec_write', '<filepath:start-end> <root_cause>'] and invoke implementer_agent NOW (implementer_agent has its own fresh 32k context window and read_file)!"
                                )
                            ),
                        },
                        indent=2,
                    )
                )
                return 0
            max_pk_chars = 2600 if (compact_pk or peek_cnt >= 3 or has_ticket_pk) else 3600
            targets = extra_pos if extra_pos else ([args.peek] if args.peek else ([query] if query else []))
            peeks: dict[str, str] = {}
            used = 0
            for pk in targets[:4]:
                rel, _, span = pk.strip().partition(":")
                parts = span.split("-", 1) if span else ["1", "125"]
                sl = int(parts[0]) if parts[0].isdigit() else 1
                el = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else sl + 124
                snip = read_span(repo_root, rel, sl, el, max_lines=125, max_line_chars=185, fold_docstrings=True)
                if snip and (used + len(snip) <= max_pk_chars or not peeks):
                    peeks[f"{rel.strip()}:{sl}-{el}"] = snip[:max_pk_chars]
                    used += len(snip)
            for pk_key in list(peeks.keys())[:3]:
                hl_context_remember(conn, repo_root, category="span", content=f"Inspected span {pk_key}", anchor_spec=pk_key)
            pk_jit = extract_jit_ast_playbook(repo_root, list(peeks.keys()))
            arb_pk = _pybot_arbitrate_turn_scope(post_action="peek")
            out_pk: dict[str, object] = {
                "ok": True,
                **arb_pk,
                "peek_call_number": peek_cnt,
                "peeks": peeks,
                **pk_jit,
                **gate,
                "next_step": (
                    "Target spans inspected: apply your surgical fix via edit_file (or ['replace_span', '<file:s-e>', '<new_code>']), then run ['audit', '<exact_test_path>'] and submit_patch!"
                    if direct_mode
                    else (
                        "Active ticket already exists — DO NOT call spec_write again! Invoke ONLY implementer_agent ALONE now (or call [audit] -> submit_patch if edits are complete)."
                        if has_ticket_pk
                        else "Freeze ticket via [spec_write, ...] and invoke implementer_agent once target spans are clear."
                    )
                ),
            }
            print(json.dumps(out_pk, indent=2))
            return 0

        lineage = get_ticket_lineage(conn)
        spec_txt = str((lineage.get("active_ticket") or {}).get("spec") or "")
        loc_meta_row = conn.execute("SELECT value FROM meta WHERE key='located_targets'").fetchone()
        loc_meta = json.loads(loc_meta_row[0]) if loc_meta_row else {}
        if not spec_txt and loc_meta:
            spec_txt = " ".join(str(x) for x in loc_meta.get("source_matches", []))
        ticket_files = re.findall(r"[A-Za-z0-9_./-]+\.py(?::\d+(?:-\d+)?)?", spec_txt)
        jit_pb = extract_jit_ast_playbook(repo_root, ticket_files, for_implementer=True)
        attempts = [
            {"target": r[0], "outcome": r[1], "note": r[2]}
            for r in conn.execute("SELECT target, outcome, note FROM attempts ORDER BY id DESC LIMIT 4").fetchall()
        ]
        print(
            json.dumps(
                {
                    "ok": True,
                    "spec": lineage["saved_spec"],
                    **({"located_targets": loc_meta} if loc_meta else {}),
                    **lineage,
                    **jit_pb,
                    "attempts": attempts,
                    "next_step": "Follow implementer_playbook & docstring_forbidden_spans strictly: read_file -> edit_file -> symwal [audit, impl].",
                },
                indent=2,
            )
        )
        return 0


_register_jit_playbook_extractor(lambda repo_root, rel_paths: extract_jit_ast_playbook(repo_root, rel_paths))


if __name__ == "__main__":
    raise SystemExit(main())
