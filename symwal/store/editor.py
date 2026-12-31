from __future__ import annotations

import ast as _ast
import contextlib
import io
import os
import re
import sqlite3
import stat
import tempfile
import threading
import time
import tokenize
from pathlib import Path
from typing import Any

from symwal.config import (
    _baseline_ref,
    _run_git,
    workspace_hash,
)
from symwal.graph.spans import _find_large_docstring_ranges  # noqa: F401
from symwal.text import (
    _hash_file_span,
    _is_test_filepath,
    _strip_gutter_line_numbers,
    _unescape_llm_code_candidates,
)

_STRICT_NEWLINE_RE = re.compile(r"\r\n|\n")
_FILE_LOCKS_GUARD = threading.Lock()
_FILE_LOCKS: dict[Path, threading.Lock] = {}


def _get_file_lock(canonical_path: Path) -> threading.Lock:
    with _FILE_LOCKS_GUARD:
        lock = _FILE_LOCKS.get(canonical_path)
        if lock is None:
            lock = threading.Lock()
            _FILE_LOCKS[canonical_path] = lock
        return lock


def _detect_newline(text: str) -> str:
    return "\r\n" if "\r\n" in text else "\n"


def _split_strict_lines(text: str) -> tuple[list[str], bool]:
    """Split text strictly on CRLF/LF without splitting Unicode line separators (`\\x0c`, `\\u2028`, etc.)."""
    if text == "":
        return [], False
    if text.endswith("\r\n"):
        return _STRICT_NEWLINE_RE.split(text[:-2]), True
    if text.endswith("\n"):
        return _STRICT_NEWLINE_RE.split(text[:-1]), True
    return _STRICT_NEWLINE_RE.split(text), False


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

        with _get_file_lock(f_abs):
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

            newline = _detect_newline(orig_text)
            orig_lines, has_trailing_nl = _split_strict_lines(orig_text)
            if len(orig_lines) == 0:
                if s_ln != 1 or e_ln != 1:
                    raise ValueError(f"Invalid line range {s_ln}-{e_ln} (file has 0 lines)")
                e_ln = 0
            else:
                if s_ln < 1 or e_ln < s_ln or s_ln > len(orig_lines):
                    raise ValueError(f"Invalid line range {s_ln}-{e_ln} (file has {len(orig_lines)} lines)")
                e_ln = min(e_ln, len(orig_lines))

            cleaned_code = _strip_gutter_line_numbers(new_code, target_start_line=s_ln)
            cands = _unescape_llm_code_candidates(cleaned_code)
            best_candidate: str | None = None
            best_bytes: bytes | None = None
            best_block = ""
            last_syn = ""
            for cand_blk in cands:
                repl_lines = _split_strict_lines(cand_blk)[0] if cand_blk else []
                merged_lines = orig_lines[: s_ln - 1] + repl_lines + orig_lines[e_ln:]
                candidate_txt = newline.join(merged_lines) + (newline if (has_trailing_nl or merged_lines) and merged_lines else "")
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
            repo_conn, ws_hash, _ = self._open_repo_db(repo_root)
            with contextlib.closing(repo_conn):
                model_conn, canonical_model, _ = self._open_model_db(model_id)
                with contextlib.closing(model_conn):
                    if rel_p.endswith(".py") and len(orig_text) <= 300_000:
                        repo_conn.execute(
                            "INSERT OR IGNORE INTO meta(key, value) VALUES (?, ?)",
                            (f"last_good_py:{rel_p}", orig_text),
                        )
                        repo_conn.commit()
                    if f_abs.read_bytes() != orig_bytes:
                        raise RuntimeError(
                            f"Concurrent modification detected on {rel_p} before write; re-read span and retry"
                        )
                    _atomic_write_bytes(f_abs, best_bytes)
                    undef_warns = (
                        sw_core.check_newly_introduced_undefined_names(repo_root, rel_p)
                        if rel_p.endswith(".py")
                        else []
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
                h = _hash_file_span(repo_root, rel, s_ln, e_ln)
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
                diff_stat = _collect_git_diff_stat(repo_root)
                res_reason = (reason.strip() or note.strip() or "Resolved on CLEAN_PASS")[:200]
                local_resolved_id: int | None = None
                model_conn.execute("BEGIN IMMEDIATE")
                try:
                    if is_shared_sweep:
                        cur_act = model_conn.execute(
                            "SELECT id FROM ws_tickets WHERE ws_hash = ? AND status = 'ACTIVE' AND session_scope = ? ORDER BY id DESC LIMIT 1",
                            (ws_hash, session_id),
                        ).fetchone()
                    else:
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
                    if not is_shared_sweep or local_resolved_id is not None:
                        model_conn.execute("DELETE FROM ws_spec_state WHERE ws_hash = ?", (ws_hash,))
                    model_conn.commit()
                except BaseException:
                    if model_conn.in_transaction:
                        model_conn.rollback()
                    raise

                if is_shared_sweep:
                    shared_resolved_id: int | None = None
                    repo_conn, _, _ = self._open_repo_db(repo_root)
                    with contextlib.closing(repo_conn):
                        repo_conn.execute("BEGIN IMMEDIATE")
                        try:
                            shared_act = repo_conn.execute(
                                "SELECT id FROM repo_sweep_tickets WHERE status = 'ACTIVE' ORDER BY id DESC LIMIT 1"
                            ).fetchone()
                            if shared_act is not None:
                                cand_shared = int(shared_act[0])
                                cur_s = repo_conn.execute(
                                    "UPDATE repo_sweep_tickets SET status = 'RESOLVED', superseded_reason = ?, git_diff_stat = ? WHERE id = ? AND status = 'ACTIVE'",
                                    (res_reason, diff_stat, cand_shared),
                                )
                                if cur_s.rowcount > 0:
                                    shared_resolved_id = cand_shared
                            repo_conn.execute("DELETE FROM repo_sweep_spec")
                            repo_conn.commit()
                        except BaseException:
                            if repo_conn.in_transaction:
                                repo_conn.rollback()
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
                                        p_act = p_conn.execute(
                                            "SELECT id FROM ws_tickets WHERE ws_hash = ? AND status = 'ACTIVE' AND session_scope = ? ORDER BY id DESC LIMIT 1",
                                            (ws_hash, session_id),
                                        ).fetchone()
                                        if p_act is not None:
                                            p_upd = p_conn.execute(
                                                "UPDATE ws_tickets SET status = 'RESOLVED', superseded_reason = ?, git_diff_stat = ? WHERE id = ? AND status = 'ACTIVE'",
                                                (res_reason, diff_stat, int(p_act[0])),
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
                        "resolved_ticket_id": shared_resolved_id
                        if shared_resolved_id is not None
                        else local_resolved_id,
                        "local_ticket_id": local_resolved_id,
                        **lineage,
                    }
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
                            "SELECT id, spec_text FROM ws_tickets WHERE ws_hash = ? AND status = 'ACTIVE' ORDER BY id DESC LIMIT 1",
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
                                    "INSERT INTO ws_tickets(ws_hash, repo_root, status, supersedes_id, spec_text, superseded_reason, git_diff_stat, session_scope, created_at) VALUES (?, ?, 'ACTIVE', ?, ?, '', ?, ?, ?)",
                                    (ws_hash, str(repo_root), prev_id, canonical_spec, diff_stat, session_id, now),
                                )
                        else:
                            model_conn.execute(
                                "INSERT INTO ws_tickets(ws_hash, repo_root, status, supersedes_id, spec_text, superseded_reason, git_diff_stat, session_scope, created_at) VALUES (?, ?, 'ACTIVE', NULL, ?, '', ?, ?, ?)",
                                (ws_hash, str(repo_root), canonical_spec, diff_stat, session_id, now),
                            )
                    model_conn.commit()
                except BaseException:
                    if model_conn.in_transaction:
                        model_conn.rollback()
                    raise

                if canonical_spec and is_shared_sweep:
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
                                "SELECT id, spec_text FROM repo_sweep_tickets WHERE status = 'ACTIVE' ORDER BY id DESC LIMIT 1"
                            ).fetchone()
                            if s_act is not None:
                                if s_act[1] != shared_spec:
                                    auto_reason = reason.strip() or note.strip() or "Superseded by updated hypothesis"
                                    repo_conn.execute(
                                        "UPDATE repo_sweep_tickets SET status = 'SUPERSEDED', superseded_reason = ?, git_diff_stat = ? WHERE id = ? AND status = 'ACTIVE'",
                                        (auto_reason[:200], diff_stat, int(s_act[0])),
                                    )
                                    repo_conn.execute(
                                        "INSERT INTO repo_sweep_tickets(ws_hash, repo_root, owner_model, status, supersedes_id, spec_text, superseded_reason, git_diff_stat, created_at) VALUES (?, ?, ?, 'ACTIVE', ?, ?, '', ?, ?)",
                                        (ws_hash, str(repo_root), canonical_model, int(s_act[0]), shared_spec, diff_stat, now),
                                    )
                            else:
                                repo_conn.execute(
                                    "INSERT INTO repo_sweep_tickets(ws_hash, repo_root, owner_model, status, supersedes_id, spec_text, superseded_reason, git_diff_stat, created_at) VALUES (?, ?, ?, 'ACTIVE', NULL, ?, '', ?, ?)",
                                    (ws_hash, str(repo_root), canonical_model, shared_spec, diff_stat, now),
                                )
                            repo_conn.commit()
                        except BaseException:
                            if repo_conn.in_transaction:
                                repo_conn.rollback()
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
