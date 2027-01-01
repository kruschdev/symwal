from __future__ import annotations

import ast as _ast
import contextlib
import hashlib
import io
import os
import re
import sqlite3
import stat
import tempfile
import threading
import time
import tokenize
from collections.abc import Iterator
from pathlib import Path
from typing import Any

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    _fcntl = None  # type: ignore[assignment]

from symwal.config import (
    _baseline_ref,
    _run_git,
    _run_git_bytes,
    workspace_hash,
)
from symwal.graph.spans import _find_large_docstring_ranges  # noqa: F401
from symwal.text import (
    _hash_file_span,
    _is_test_filepath,
    _resolve_repo_path,
    _strip_gutter_line_numbers,
    _unescape_llm_code_candidates,
    decode_sqlite_safe_text,
    is_canonical_sqlite_safe_path,
    sqlite_safe_text,
)

_STRICT_NEWLINE_RE = re.compile(r"\r\n|\n|\r")
_FILE_LOCKS_GUARD = threading.Lock()
_FILE_LOCKS: dict[Path, threading.Lock] = {}


def _get_file_lock(canonical_path: Path) -> threading.Lock:
    with _FILE_LOCKS_GUARD:
        lock = _FILE_LOCKS.get(canonical_path)
        if lock is None:
            lock = threading.Lock()
            _FILE_LOCKS[canonical_path] = lock
        return lock


@contextlib.contextmanager
def _cross_process_file_lock(locks_dir: Path, canonical_path: Path) -> Iterator[None]:
    """Serialize `replace_span` across threads and concurrent processes using a store-side advisory lock."""
    with _get_file_lock(canonical_path):
        if _fcntl is None:
            yield
            return
        locks_dir.mkdir(parents=True, exist_ok=True)
        lock_digest = hashlib.blake2b(os.fsencode(canonical_path)).hexdigest()[:16]
        lock_path = locks_dir / f"{lock_digest}.lock"
        with open(lock_path, "a+b") as lock_fh:
            _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_EX)
            try:
                yield
            finally:
                with contextlib.suppress(OSError):
                    _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_UN)


def _detect_newline(text: str) -> str:
    m = _STRICT_NEWLINE_RE.search(text)
    return m.group(0) if m is not None else "\n"


def _split_strict_lines_keepends(text: str) -> list[tuple[str, str]]:
    """Split text strictly on CRLF/LF/CR into `(body, terminator)` pairs without splitting Unicode separators."""
    if text == "":
        return []
    out: list[tuple[str, str]] = []
    pos = 0
    for m in _STRICT_NEWLINE_RE.finditer(text):
        out.append((text[pos : m.start()], m.group(0)))
        pos = m.end()
    if pos < len(text):
        out.append((text[pos:], ""))
    return out


def _split_strict_lines(text: str) -> tuple[list[str], bool]:
    """Split text strictly on CRLF/LF/CR without splitting Unicode line separators (`\\x0c`, `\\u2028`, etc.)."""
    pairs = _split_strict_lines_keepends(text)
    if not pairs:
        return [], False
    return [body for body, _ in pairs], bool(pairs[-1][1])


def _collect_git_diff_stat(repo_root: Path) -> str:
    base_ref = _baseline_ref(repo_root)
    safe_base_ref = base_ref if base_ref and not base_ref.startswith("-") else "HEAD"
    _, diff_raw = _run_git(["diff", "--stat", safe_base_ref, "--"], repo_root, timeout=5.0)
    return diff_raw.strip()[:160]


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    orig_mode = stat.S_IMODE(target.stat().st_mode)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".symwal.tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
        with contextlib.suppress(OSError):
            os.chmod(tmp_path, orig_mode)
        os.replace(tmp_path, target)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


class StoreEditorMixin:
    models_dir: Path
    repos_dir: Path

    def _sw_core(self) -> Any:
        raise NotImplementedError

    def resolve_repo_root(self, repo_path: str | Path | None) -> Path:
        raise NotImplementedError

    def _open_repo_db(self, repo_root: Path) -> tuple[sqlite3.Connection, str, Path]:
        raise NotImplementedError

    def _open_model_db(self, model_id: str | None) -> tuple[sqlite3.Connection, str, Path]:
        raise NotImplementedError

    def get_workspace_lineage(self, model_conn: sqlite3.Connection, ws_hash: str) -> dict[str, Any]:
        raise NotImplementedError

    def get_shared_sweep_lineage(
        self, repo_conn: sqlite3.Connection, model_conn: sqlite3.Connection, ws_hash: str
    ) -> dict[str, Any]:
        raise NotImplementedError

    def _arbitrate_session_hud(
        self,
        model_conn: sqlite3.Connection,
        repo_root: Path,
        ws_hash: str,
        session_id: str,
        *,
        post_action: str,
        goal: str = "",
        has_undef: bool = False,
    ) -> dict[str, Any]:
        raise NotImplementedError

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
        repo_root = self.resolve_repo_root(repo_path)
        root_resolved = repo_root.resolve()
        raw_ts = target_span or ""
        if not raw_ts.strip():
            raise ValueError(f"Forbidden or malformed target_span: {target_span}")
        m_ts = re.match(r"^(.*):(\s*\d+(?:\s*-\s*\d+)?)\s*$", raw_ts)
        if m_ts:
            rel_p, rng = m_ts.group(1), m_ts.group(2).strip()
        else:
            rel_p, _, rng = raw_ts.rpartition(":")
            rng = rng.strip()
        if not is_canonical_sqlite_safe_path(rel_p):
            rel_p = rel_p.lstrip("/")
        if (
            rel_p.startswith("workspace/")
            and not is_canonical_sqlite_safe_path(rel_p)
            and not (root_resolved / rel_p).exists()
        ):
            rel_p = rel_p.removeprefix("workspace/")
        if not rel_p or not rel_p.strip() or not rng or "\x00" in rel_p:
            raise ValueError(f"Forbidden or malformed target_span: {target_span}")
        cand_rel = rel_p
        if is_canonical_sqlite_safe_path(rel_p):
            cand_rel = decode_sqlite_safe_text(rel_p)
            if not cand_rel or "\x00" in cand_rel or Path(cand_rel).is_absolute():
                raise ValueError(f"Forbidden or malformed target_span: {target_span}")

        raw_abs = root_resolved / cand_rel
        cur = raw_abs
        while cur != root_resolved and cur != cur.parent:
            if cur.is_symlink():
                raise ValueError(f"Forbidden symlink target_span: {target_span}")
            cur = cur.parent
        resolved = _resolve_repo_path(root_resolved, rel_p)
        if resolved is None:
            raise ValueError(f"File not found inside workspace: {rel_p}")
        _, f_abs = resolved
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
        if ".git" in Path(rel_p).parts:
            raise ValueError(f"Forbidden VCS metadata target_span: {target_span}")
        if _is_test_filepath(rel_p) or fname_low in protected_files:
            raise ValueError(f"Forbidden or malformed target_span: {target_span}")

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

        with _cross_process_file_lock(self.repos_dir / ".locks", f_abs):
            orig_bytes = f_abs.read_bytes()
            if rel_p.endswith(".py"):
                try:
                    encoding, _ = tokenize.detect_encoding(io.BytesIO(orig_bytes).readline)
                    orig_text = orig_bytes.decode(encoding)
                except (SyntaxError, LookupError, UnicodeDecodeError) as exc:
                    raise ValueError(f"Cannot decode {rel_p} cleanly: {exc}") from exc
            else:
                encoding = "utf-8"
                try:
                    orig_text = orig_bytes.decode(encoding)
                except UnicodeDecodeError as exc:
                    raise ValueError(f"Cannot decode {rel_p} as strict UTF-8: {exc}") from exc

            orig_pairs = _split_strict_lines_keepends(orig_text)
            orig_lines = [body for body, _ in orig_pairs]
            if len(orig_lines) == 0:
                if s_ln != 1 or e_ln != 1:
                    raise ValueError(f"Invalid line range {s_ln}-{e_ln} (file has 0 lines)")
                e_ln = 0
            else:
                if s_ln < 1 or e_ln < s_ln or s_ln > len(orig_lines):
                    raise ValueError(f"Invalid line range {s_ln}-{e_ln} (file has {len(orig_lines)} lines)")
                e_ln = min(e_ln, len(orig_lines))

            prefix_pairs = orig_pairs[: s_ln - 1]
            replaced_pairs = orig_pairs[s_ln - 1 : e_ln]
            suffix_pairs = orig_pairs[e_ln:]
            span_nl = next((end for _, end in replaced_pairs if end), "") or _detect_newline(orig_text)
            trailing_span_nl = (replaced_pairs[-1][1] if replaced_pairs else "") or span_nl

            cleaned_code = _strip_gutter_line_numbers(new_code, target_start_line=s_ln)
            cands = _unescape_llm_code_candidates(cleaned_code)
            best_candidate: str | None = None
            best_bytes: bytes | None = None
            best_block = ""
            last_syn = ""
            for cand_blk in cands:
                repl_lines = _split_strict_lines(cand_blk)[0] if cand_blk else []
                repl_pairs: list[tuple[str, str]] = []
                if repl_lines:
                    for ln in repl_lines[:-1]:
                        repl_pairs.append((ln, span_nl))
                    repl_pairs.append((repl_lines[-1], trailing_span_nl if suffix_pairs else span_nl))
                merged_pairs = prefix_pairs + repl_pairs + suffix_pairs
                candidate_txt = "".join(body + end for body, end in merged_pairs)
                try:
                    cand_bytes = candidate_txt.encode(encoding)
                except UnicodeEncodeError as exc:
                    if not last_syn:
                        last_syn = f"Encoding error ({encoding}): {exc}"
                    continue
                if not rel_p.endswith(".py"):
                    best_candidate = candidate_txt
                    best_bytes = cand_bytes
                    best_block = cand_blk
                    break
                try:
                    compile(cand_bytes, rel_p, "exec")
                    best_candidate = candidate_txt
                    best_bytes = cand_bytes
                    best_block = cand_blk
                    break
                except SyntaxError as exc:
                    if not last_syn:
                        last_syn = f"Line {exc.lineno}: {exc.msg}"

            if best_candidate is None or best_bytes is None:
                raise ValueError(f"SyntaxError prevented disk write: {last_syn}")

            best_lines, _ = _split_strict_lines(best_candidate)
            if len(orig_lines) >= 100 and len(best_lines) < len(orig_lines) * 0.5:
                raise ValueError(
                    f"WipedModuleError: Replacement would truncate {len(orig_lines)}-line {rel_p} below 50%; target only the surgical hunk!"
                )

            sw_core = self._sw_core()
            base_sha = ""
            base_byte_size = 0
            found_b = False
            is_git_repo = False
            if rel_p.endswith(".py"):
                ok_top, top_bytes = _run_git_bytes(["rev-parse", "--show-toplevel"], root_resolved)
                top_clean = os.fsdecode(top_bytes.rstrip(b"\r\n"))
                if ok_top and top_clean:
                    git_root = Path(top_clean).resolve()
                    if not f_abs.is_relative_to(git_root):
                        raise RuntimeError(
                            f"Failed to verify git baseline for {rel_p} before write: resolved path outside git toplevel"
                        )
                    is_git_repo = True
                    git_rel = f_abs.relative_to(git_root).as_posix()
                    base_ref = _baseline_ref(git_root)
                    safe_base_ref = base_ref if base_ref and not base_ref.startswith("-") else "HEAD"
                    git_errs: list[str] = []
                    found_b, base_bytes_b, confirmed_absent = sw_core._git_show_baseline(
                        git_root, safe_base_ref, git_rel, git_errs, text=False
                    )
                    if not found_b and not confirmed_absent:
                        raise RuntimeError(
                            f"Failed to verify git baseline for {rel_p} before write: {'; '.join(git_errs) or 'git lookup failed'}"
                        )
                    if found_b:
                        base_sha = sw_core._blob_sha256(base_bytes_b)
                        base_byte_size = len(base_bytes_b)
                elif ok_top or (root_resolved / ".git").exists():
                    raise RuntimeError(
                        f"Failed to verify git baseline for {rel_p} before write: git rev-parse --show-toplevel returned inconsistent root"
                    )

            is_byte_wipe = bool(found_b and base_byte_size >= 4000 and len(best_bytes) < 0.30 * base_byte_size)
            orig_is_byte_wipe = bool(found_b and base_byte_size >= 4000 and len(orig_bytes) < 0.30 * base_byte_size)
            if is_byte_wipe:
                raise ValueError(
                    f"WipedModuleError: Replacement would truncate {base_byte_size}-byte {rel_p} below 30% of baseline; target only the surgical hunk!"
                )
            if (
                rel_p.endswith(".py")
                and not is_git_repo
                and len(orig_bytes) >= 4000
                and len(best_bytes) < 0.30 * len(orig_bytes)
            ):
                raise ValueError(
                    f"WipedModuleError: Replacement would truncate {len(orig_bytes)}-byte {rel_p} below 30%; target only the surgical hunk!"
                )

            db_rel_p = sqlite_safe_text(rel_p)
            repo_conn, ws_hash, _ = self._open_repo_db(repo_root)
            with contextlib.closing(repo_conn):
                model_conn, canonical_model, _ = self._open_model_db(model_id)
                with contextlib.closing(model_conn):
                    if rel_p.endswith(".py") and base_sha and not orig_is_byte_wipe and len(orig_text) <= 300_000:
                        repo_conn.execute(
                            "INSERT OR IGNORE INTO meta(key, value) VALUES (?, ?)",
                            (
                                f"last_good_py:{db_rel_p}",
                                sw_core._encode_last_good_py(base_sha, orig_text, encoding=encoding),
                            ),
                        )
                        repo_conn.commit()
                    if f_abs.read_bytes() != orig_bytes:
                        raise RuntimeError(
                            f"Concurrent modification detected on {rel_p} before write; re-read span and retry"
                        )
                    _atomic_write_bytes(f_abs, best_bytes)
                    model_conn.execute(
                        "DELETE FROM ws_seen_peeks WHERE ws_hash = ? AND (span_key = ? OR substr(span_key, 1, length(?) + 1) = ? || ':')",
                        (ws_hash, db_rel_p, db_rel_p, db_rel_p),
                    )
                    repo_conn.execute(
                        "DELETE FROM repo_seen_peeks WHERE span_key = ? OR substr(span_key, 1, length(?) + 1) = ? || ':'",
                        (db_rel_p, db_rel_p, db_rel_p),
                    )
                    model_conn.commit()
                    repo_conn.commit()
                    undef_warns = (
                        sw_core.check_newly_introduced_undefined_names(repo_root, rel_p)
                        if rel_p.endswith(".py")
                        else []
                    )
                    if (
                        rel_p.endswith(".py")
                        and base_sha
                        and not is_byte_wipe
                        and not undef_warns
                        and len(best_candidate) <= 300_000
                    ):
                        repo_conn.execute(
                            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                            (
                                f"last_good_py:{db_rel_p}",
                                sw_core._encode_last_good_py(base_sha, best_candidate, encoding=encoding),
                            ),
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
                        "filepath": db_rel_p,
                        "replaced_lines": f"{s_ln}-{e_ln}",
                        **({"URGENT_UNDEFINED_SYMBOL_WARNING": undef_warns[:4]} if undef_warns else {}),
                    }
                    if rel_p.endswith(".py"):
                        line_delta = len(best_lines) - len(orig_lines)
                        if line_delta != 0:
                            resp["line_shift_delta"] = line_delta
                            with contextlib.suppress(SyntaxError):
                                new_tree = _ast.parse(best_bytes, filename=rel_p)
                                downstream_spans: dict[str, str] = {}
                                best_blk_lines = _split_strict_lines(best_block)[0] if best_block else []
                                new_end_ln = s_ln + len(best_blk_lines) - 1
                                for top_n in new_tree.body:
                                    if isinstance(top_n, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
                                        if int(top_n.lineno) > new_end_ln and len(downstream_spans) < 12:
                                            downstream_spans[top_n.name] = (
                                                f"{top_n.lineno}-{getattr(top_n, 'end_lineno', top_n.lineno)}"
                                            )
                                    elif isinstance(top_n, _ast.ClassDef):
                                        if int(top_n.lineno) > new_end_ln and len(downstream_spans) < 12:
                                            downstream_spans[top_n.name] = (
                                                f"{top_n.lineno}-{getattr(top_n, 'end_lineno', top_n.lineno)}"
                                            )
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
        ws_hash = workspace_hash(repo_root)
        model_conn, canonical_model, model_db = self._open_model_db(model_id)
        is_shared_sweep = session_id.startswith("sweep:")

        with contextlib.closing(model_conn):
            now = time.time()
            if action == "certify":
                root_resolved = repo_root.resolve()
                raw_ts = target_span or ""
                if not raw_ts.strip():
                    raise ValueError(f"Malformed target_span: {target_span}")
                m_ts = re.match(r"^(.*):(\s*\d+(?:\s*-\s*\d+)?)\s*$", raw_ts)
                if m_ts:
                    rel, span = m_ts.group(1), m_ts.group(2).strip()
                elif ":" in raw_ts:
                    cand = raw_ts if is_canonical_sqlite_safe_path(raw_ts) else raw_ts.lstrip("/")
                    if (
                        cand.startswith("workspace/")
                        and not is_canonical_sqlite_safe_path(cand)
                        and not (root_resolved / cand).exists()
                    ):
                        cand = cand.removeprefix("workspace/")
                    cand_exists = False
                    if cand and cand.strip() and "\x00" not in cand:
                        with contextlib.suppress(OSError, ValueError):
                            if not is_canonical_sqlite_safe_path(cand):
                                cand_p = root_resolved / cand
                                cand_exists = cand_p.is_symlink() or (
                                    cand_p.resolve().is_relative_to(root_resolved) and cand_p.exists()
                                )
                            else:
                                res_c = _resolve_repo_path(root_resolved, cand)
                                cand_exists = bool(res_c is not None and res_c[1].exists())
                    if cand_exists:
                        rel, span = raw_ts, ""
                    else:
                        rel, sep, span = raw_ts.rpartition(":")
                        span = span.strip()
                        if sep and not span:
                            raise ValueError(f"Malformed line range in target_span: {target_span}")
                else:
                    rel, span = raw_ts, ""
                if not is_canonical_sqlite_safe_path(rel):
                    rel = rel.lstrip("/")
                if (
                    rel.startswith("workspace/")
                    and not is_canonical_sqlite_safe_path(rel)
                    and not (root_resolved / rel).exists()
                ):
                    rel = rel.removeprefix("workspace/")
                if not rel or not rel.strip() or "\x00" in rel:
                    raise ValueError(f"Malformed target_span: {target_span}")
                cand_rel = rel
                if is_canonical_sqlite_safe_path(rel):
                    cand_rel = decode_sqlite_safe_text(rel)
                    if not cand_rel or "\x00" in cand_rel or Path(cand_rel).is_absolute():
                        raise ValueError(f"Malformed target_span: {target_span}")
                raw_p = root_resolved / cand_rel
                cur = raw_p
                while cur != root_resolved and cur != cur.parent:
                    if cur.is_symlink():
                        raise ValueError(f"Refusing symlink target_span: {target_span}")
                    cur = cur.parent
                resolved = _resolve_repo_path(root_resolved, rel)
                if resolved is None:
                    raise ValueError(f"Path outside workspace: {rel}")
                _, p = resolved
                try:
                    rel = p.relative_to(root_resolved).as_posix()
                except ValueError as exc:
                    raise ValueError(f"Path outside workspace: {rel}") from exc
                if not p.is_file():
                    raise ValueError(f"File not found: {rel}")
                db_rel = sqlite_safe_text(rel)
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
                            f"Invalid line range {s_ln}-{e_ln} for {db_rel} (file has {total_lines} lines)"
                        )
                    e_ln = min(e_ln, total_lines)
                else:
                    s_ln, e_ln = 1, total_lines
                h = _hash_file_span(repo_root, db_rel, s_ln, e_ln)
                model_conn.execute(
                    """
                    INSERT OR REPLACE INTO ws_certified_spans(ws_hash, filepath, start_line, end_line, span_hash, note, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (ws_hash, db_rel, s_ln, e_ln, h, note[:160], now),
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
                            (db_rel, s_ln, e_ln, h, note[:160], canonical_model, now),
                        )
                        repo_conn.commit()
                        lineage = self.get_shared_sweep_lineage(repo_conn, model_conn, ws_hash)
                    return {
                        "model_id": canonical_model,
                        "certified": f"{db_rel}:{s_ln}-{e_ln}",
                        "span_hash": h,
                        **lineage,
                    }
                return {
                    "model_id": canonical_model,
                    "certified": f"{db_rel}:{s_ln}-{e_ln}",
                    "span_hash": h,
                    **self.get_workspace_lineage(model_conn, ws_hash),
                }

            if action == "resolve":
                diff_stat = _collect_git_diff_stat(repo_root)
                res_reason = (reason.strip() or note.strip() or "Resolved on CLEAN_PASS")[:200]
                local_resolved_id: int | None = None
                if is_shared_sweep:
                    shared_resolved_id: int | None = None
                    resolved_scope = session_id
                    repo_conn, _, _ = self._open_repo_db(repo_root)
                    with contextlib.closing(repo_conn):
                        repo_conn.execute("BEGIN IMMEDIATE")
                        try:
                            shared_act = repo_conn.execute(
                                """
                                SELECT id, session_scope
                                FROM repo_sweep_tickets
                                WHERE status = 'ACTIVE'
                                  AND (session_scope = ? OR session_scope = '' OR session_scope NOT GLOB 'sweep:*')
                                ORDER BY id DESC LIMIT 1
                                """,
                                (session_id,),
                            ).fetchone()
                            if shared_act is not None:
                                cand_shared = int(shared_act[0])
                                raw_cand_scope = str(shared_act[1] or "")
                                cand_scope = raw_cand_scope if raw_cand_scope.startswith("sweep:") else session_id
                                cur_s = repo_conn.execute(
                                    """
                                    UPDATE repo_sweep_tickets
                                    SET status = 'RESOLVED', superseded_reason = ?, git_diff_stat = ?
                                    WHERE id = ? AND status = 'ACTIVE'
                                      AND (session_scope = ? OR session_scope = '' OR session_scope NOT GLOB 'sweep:*')
                                    """,
                                    (res_reason, diff_stat, cand_shared, session_id),
                                )
                                if cur_s.rowcount > 0:
                                    shared_resolved_id = cand_shared
                                    resolved_scope = cand_scope
                                    repo_conn.execute("DELETE FROM repo_sweep_spec")
                            else:
                                any_active = repo_conn.execute(
                                    "SELECT 1 FROM repo_sweep_tickets WHERE status = 'ACTIVE' LIMIT 1"
                                ).fetchone()
                                if any_active is None:
                                    repo_conn.execute("DELETE FROM repo_sweep_spec")
                            repo_conn.commit()
                        except BaseException:
                            if repo_conn.in_transaction:
                                repo_conn.rollback()
                            raise

                        if shared_resolved_id is not None:
                            m_cols = {
                                str(r[1])
                                for r in model_conn.execute("PRAGMA table_info(ws_tickets)").fetchall()
                            }
                            model_conn.execute("BEGIN IMMEDIATE")
                            try:
                                if "shared_ticket_id" in m_cols:
                                    cur_act = model_conn.execute(
                                        """
                                        SELECT id FROM ws_tickets
                                        WHERE ws_hash = ? AND status = 'ACTIVE'
                                          AND session_scope = ?
                                          AND (shared_ticket_id IS NULL OR shared_ticket_id <= ?)
                                        ORDER BY id DESC LIMIT 1
                                        """,
                                        (ws_hash, resolved_scope, shared_resolved_id),
                                    ).fetchone()
                                else:
                                    cur_act = model_conn.execute(
                                        """
                                        SELECT id FROM ws_tickets
                                        WHERE ws_hash = ? AND status = 'ACTIVE' AND session_scope = ?
                                        ORDER BY id DESC LIMIT 1
                                        """,
                                        (ws_hash, resolved_scope),
                                    ).fetchone()
                                if cur_act is not None:
                                    cand_id = int(cur_act[0])
                                    cur_upd = model_conn.execute(
                                        """
                                        UPDATE ws_tickets
                                        SET status = 'RESOLVED', superseded_reason = ?, git_diff_stat = ?
                                        WHERE id = ? AND status = 'ACTIVE' AND session_scope = ?
                                        """,
                                        (res_reason, diff_stat, cand_id, resolved_scope),
                                    )
                                    if cur_upd.rowcount > 0:
                                        local_resolved_id = cand_id
                                        model_conn.execute("DELETE FROM ws_spec_state WHERE ws_hash = ?", (ws_hash,))
                                model_conn.commit()
                            except BaseException:
                                if model_conn.in_transaction:
                                    model_conn.rollback()
                                raise

                            for peer_db in sorted(self.models_dir.glob("*.sqlite")):
                                if peer_db == model_db:
                                    continue
                                try:
                                    p_conn = sqlite3.connect(str(peer_db), timeout=5.0)
                                    with contextlib.closing(p_conn):
                                        p_conn.execute("PRAGMA busy_timeout=5000")
                                        p_cols = {
                                            str(r[1])
                                            for r in p_conn.execute("PRAGMA table_info(ws_tickets)").fetchall()
                                        }
                                        if "session_scope" not in p_cols:
                                            continue
                                        p_conn.execute("BEGIN IMMEDIATE")
                                        try:
                                            if "shared_ticket_id" in p_cols:
                                                p_act = p_conn.execute(
                                                    """
                                                    SELECT id FROM ws_tickets
                                                    WHERE ws_hash = ? AND status = 'ACTIVE'
                                                      AND session_scope = ?
                                                      AND (shared_ticket_id IS NULL OR shared_ticket_id <= ?)
                                                    ORDER BY id DESC LIMIT 1
                                                    """,
                                                    (ws_hash, resolved_scope, shared_resolved_id),
                                                ).fetchone()
                                            else:
                                                p_act = p_conn.execute(
                                                    """
                                                    SELECT id FROM ws_tickets
                                                    WHERE ws_hash = ? AND status = 'ACTIVE' AND session_scope = ?
                                                    ORDER BY id DESC LIMIT 1
                                                    """,
                                                    (ws_hash, resolved_scope),
                                                ).fetchone()
                                            if p_act is not None:
                                                p_upd = p_conn.execute(
                                                    """
                                                    UPDATE ws_tickets
                                                    SET status = 'RESOLVED', superseded_reason = ?, git_diff_stat = ?
                                                    WHERE id = ? AND status = 'ACTIVE' AND session_scope = ?
                                                    """,
                                                    (res_reason, diff_stat, int(p_act[0]), resolved_scope),
                                                )
                                                if p_upd.rowcount > 0:
                                                    p_conn.execute(
                                                        "DELETE FROM ws_spec_state WHERE ws_hash = ?", (ws_hash,)
                                                    )
                                            p_conn.commit()
                                        except BaseException:
                                            if p_conn.in_transaction:
                                                p_conn.rollback()
                                            raise
                                except sqlite3.Error:
                                    continue
                        lineage = self.get_shared_sweep_lineage(repo_conn, model_conn, ws_hash)
                    return {
                        "model_id": canonical_model,
                        "model_db": str(model_db),
                        "workspace_hash": ws_hash,
                        "resolved_ticket_id": shared_resolved_id,
                        "local_ticket_id": local_resolved_id,
                        **lineage,
                    }

                model_conn.execute("BEGIN IMMEDIATE")
                try:
                    cur_act = model_conn.execute(
                        "SELECT id FROM ws_tickets WHERE ws_hash = ? AND status = 'ACTIVE' ORDER BY id DESC LIMIT 1",
                        (ws_hash,),
                    ).fetchone()
                    if cur_act is not None:
                        cand_id = int(cur_act[0])
                        cur_upd = model_conn.execute(
                            "UPDATE ws_tickets SET status = 'RESOLVED', superseded_reason = ?, git_diff_stat = ? WHERE id = ? AND status = 'ACTIVE'",
                            (res_reason, diff_stat, cand_id),
                        )
                        if cur_upd.rowcount > 0:
                            local_resolved_id = cand_id
                    model_conn.execute("DELETE FROM ws_spec_state WHERE ws_hash = ?", (ws_hash,))
                    model_conn.commit()
                except BaseException:
                    if model_conn.in_transaction:
                        model_conn.rollback()
                    raise
                return {
                    "model_id": canonical_model,
                    "model_db": str(model_db),
                    "workspace_hash": ws_hash,
                    "resolved_ticket_id": local_resolved_id,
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
                diff_stat = _collect_git_diff_stat(repo_root)
                shared_ticket_id: int | None = None
                if is_shared_sweep and fields:
                    repo_conn, _, _ = self._open_repo_db(repo_root)
                    with contextlib.closing(repo_conn):
                        repo_conn.execute("BEGIN IMMEDIATE")
                        try:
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
                                "SELECT id, spec_text, session_scope FROM repo_sweep_tickets WHERE status = 'ACTIVE' ORDER BY id DESC LIMIT 1"
                            ).fetchone()
                            if s_act is not None:
                                if s_act[1] != shared_spec or str(s_act[2] or "") != session_id:
                                    auto_reason = reason.strip() or note.strip() or "Superseded by updated hypothesis"
                                    repo_conn.execute(
                                        "UPDATE repo_sweep_tickets SET status = 'SUPERSEDED', superseded_reason = ?, git_diff_stat = ? WHERE id = ? AND status = 'ACTIVE'",
                                        (auto_reason[:200], diff_stat, int(s_act[0])),
                                    )
                                    cur_ins = repo_conn.execute(
                                        "INSERT INTO repo_sweep_tickets(ws_hash, repo_root, owner_model, status, supersedes_id, spec_text, superseded_reason, git_diff_stat, session_scope, created_at) VALUES (?, ?, ?, 'ACTIVE', ?, ?, '', ?, ?, ?)",
                                        (ws_hash, str(repo_root), canonical_model, int(s_act[0]), shared_spec, diff_stat, session_id, now),
                                    )
                                    shared_ticket_id = int(cur_ins.lastrowid) if cur_ins.lastrowid is not None else None
                                else:
                                    shared_ticket_id = int(s_act[0])
                            else:
                                cur_ins = repo_conn.execute(
                                    "INSERT INTO repo_sweep_tickets(ws_hash, repo_root, owner_model, status, supersedes_id, spec_text, superseded_reason, git_diff_stat, session_scope, created_at) VALUES (?, ?, ?, 'ACTIVE', NULL, ?, '', ?, ?, ?)",
                                    (ws_hash, str(repo_root), canonical_model, shared_spec, diff_stat, session_id, now),
                                )
                                shared_ticket_id = int(cur_ins.lastrowid) if cur_ins.lastrowid is not None else None
                            repo_conn.commit()
                        except BaseException:
                            if repo_conn.in_transaction:
                                repo_conn.rollback()
                            raise

                canonical_spec = ""
                model_conn.execute("BEGIN IMMEDIATE")
                try:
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
                            "SELECT id, spec_text, session_scope, shared_ticket_id FROM ws_tickets WHERE ws_hash = ? AND status = 'ACTIVE' ORDER BY id DESC LIMIT 1",
                            (ws_hash,),
                        ).fetchone()
                        if cur_act is not None:
                            prev_id = int(cur_act[0])
                            if cur_act[1] != canonical_spec:
                                auto_reason = reason.strip() or note.strip() or "Superseded by updated hypothesis"
                                model_conn.execute(
                                    "UPDATE ws_tickets SET status = 'SUPERSEDED', superseded_reason = ?, git_diff_stat = ? WHERE id = ? AND status = 'ACTIVE'",
                                    (auto_reason[:200], diff_stat, prev_id),
                                )
                                model_conn.execute(
                                    "INSERT INTO ws_tickets(ws_hash, repo_root, status, supersedes_id, spec_text, superseded_reason, git_diff_stat, session_scope, shared_ticket_id, created_at) VALUES (?, ?, 'ACTIVE', ?, ?, '', ?, ?, ?, ?)",
                                    (ws_hash, str(repo_root), prev_id, canonical_spec, diff_stat, session_id, shared_ticket_id, now),
                                )
                            elif is_shared_sweep and (
                                str(cur_act[2] or "") != session_id or cur_act[3] != shared_ticket_id
                            ):
                                model_conn.execute(
                                    "UPDATE ws_tickets SET session_scope = ?, shared_ticket_id = ? WHERE id = ? AND status = 'ACTIVE'",
                                    (session_id, shared_ticket_id, prev_id),
                                )
                        else:
                            model_conn.execute(
                                "INSERT INTO ws_tickets(ws_hash, repo_root, status, supersedes_id, spec_text, superseded_reason, git_diff_stat, session_scope, shared_ticket_id, created_at) VALUES (?, ?, 'ACTIVE', NULL, ?, '', ?, ?, ?, ?)",
                                (ws_hash, str(repo_root), canonical_spec, diff_stat, session_id, shared_ticket_id, now),
                            )
                    model_conn.commit()
                except BaseException:
                    if model_conn.in_transaction:
                        model_conn.rollback()
                    raise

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
