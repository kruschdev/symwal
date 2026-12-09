from __future__ import annotations

import ast as _ast
import contextlib
import sqlite3
import time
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

        cleaned_code = _strip_gutter_line_numbers(new_code, target_start_line=s_ln)
        cands = _unescape_llm_code_candidates(cleaned_code)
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

        sw_core = self._sw_core()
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
                cur_act = model_conn.execute(
                    "SELECT id FROM ws_tickets WHERE ws_hash = ? AND status = 'ACTIVE' ORDER BY id DESC LIMIT 1",
                    (ws_hash,),
                ).fetchone()
                resolved_id: int | None = int(cur_act[0]) if cur_act is not None else None
                base_ref = _baseline_ref(repo_root)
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
                    base_ref = _baseline_ref(repo_root)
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
