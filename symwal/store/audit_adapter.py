from __future__ import annotations

import contextlib
import json
import os
import re
import sqlite3
import stat
import time
from pathlib import Path
from typing import Any

from symwal.config import _is_excluded_subdir, _run_git, workspace_hash  # noqa: F401
from symwal.graph.ast_cache import _ACTIVE_REPO_CONN  # noqa: F401
from symwal.graph.ppr import _shadow_repo_meta_temp
from symwal.text import _hash_file_span  # noqa: F401

_CERT_SPAN_COORD_RE = re.compile(r"^(.+?:\d+-\d+)(?:\s|\||$)")


def _extract_cert_span_coord(warning: Any) -> str:
    text = str(warning).strip()
    m = _CERT_SPAN_COORD_RE.match(text)
    return m.group(1) if m else text.split(" ", 1)[0]


class StoreAuditAdapterMixin:
    """Mixin for read-only and compound workspace audits."""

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
        sw_core = self._sw_core()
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
                    raw_bytes = fpath.read_bytes()
                    compile(raw_bytes, rel, "exec")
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
        pruned_keys: list[tuple[str, int, int, str]] = []
        model_stale_extra: list[tuple[str, int, int, str]] = []
        model_cert_hashes: dict[tuple[str, int, int], str] = {}
        cert_map: dict[tuple[str, int, int], tuple[str, float]] = {}
        for rel_fp, s_ln, e_ln, expected_hash, created_at in model_conn.execute(
            "SELECT filepath, start_line, end_line, span_hash, created_at FROM ws_certified_spans WHERE ws_hash = ?",
            (ws_hash,),
        ).fetchall():
            ck = (str(rel_fp), int(s_ln), int(e_ln))
            model_cert_hashes[ck] = str(expected_hash)
            cert_map[ck] = (str(expected_hash), float(created_at or 0.0))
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
                    pruned_keys.append((rel_fp, int(s_ln), int(e_ln), expected_hash))
                    local_h = model_cert_hashes.get((rel_fp, int(s_ln), int(e_ln)))
                    if local_h and local_h != expected_hash and local_h != cur_hash:
                        model_stale_extra.append((rel_fp, int(s_ln), int(e_ln), local_h))
                else:
                    drifted_spans.append(span_label)

        if prune_stale_sweep_certs and pruned_keys:
            for rel_fp, s_ln, e_ln, stale_hash in pruned_keys:
                model_conn.execute(
                    "DELETE FROM ws_certified_spans WHERE ws_hash = ? AND filepath = ? AND start_line = ? AND end_line = ? AND span_hash = ?",
                    (ws_hash, rel_fp, s_ln, e_ln, stale_hash),
                )
                if shared_sweep and repo_conn is not None:
                    repo_conn.execute(
                        "DELETE FROM repo_sweep_certified_spans WHERE filepath = ? AND start_line = ? AND end_line = ? AND span_hash = ?",
                        (rel_fp, s_ln, e_ln, stale_hash),
                    )
            for rel_fp, s_ln, e_ln, local_stale_hash in model_stale_extra:
                model_conn.execute(
                    "DELETE FROM ws_certified_spans WHERE ws_hash = ? AND filepath = ? AND start_line = ? AND end_line = ? AND span_hash = ?",
                    (ws_hash, rel_fp, s_ln, e_ln, local_stale_hash),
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
                            for rel_fp, s_ln, e_ln, stale_hash in pruned_keys:
                                cur = p_conn.execute(
                                    "DELETE FROM ws_certified_spans WHERE ws_hash = ? AND filepath = ? AND start_line = ? AND end_line = ? AND span_hash = ?",
                                    (ws_hash, rel_fp, s_ln, e_ln, stale_hash),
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
        is_shared_sweep = session_id.startswith("sweep:") or note.startswith("sweep:")
        is_daemon_ro_sweep = read_only and session_id.startswith("sweep:")
        repo_conn, ws_hash, _ = self._open_repo_db(repo_root)
        with contextlib.closing(repo_conn):
            model_conn, canonical_model, model_db = self._open_model_db(model_id)
            with contextlib.closing(model_conn):
                pre_files: dict[str, tuple[int, int]] = {
                    str(r[0]): (int(r[1]), int(r[2]))
                    for r in repo_conn.execute("SELECT filepath, mtime_ns, size FROM files").fetchall()
                }
                self.ensure_repo_indexed(repo_conn, repo_root, force=False)
                post_files: dict[str, tuple[int, int]] = {
                    str(r[0]): (int(r[1]), int(r[2]))
                    for r in repo_conn.execute("SELECT filepath, mtime_ns, size FROM files").fetchall()
                }
                changed_files = {fp for fp, sig in pre_files.items() if post_files.get(fp) != sig}
                if changed_files:
                    for rel_ch in changed_files:
                        model_conn.execute(
                            "DELETE FROM ws_seen_peeks WHERE ws_hash = ? AND (span_key = ? OR substr(span_key, 1, length(?) + 1) = ? || ':')",
                            (ws_hash, rel_ch, rel_ch, rel_ch),
                        )
                        repo_conn.execute(
                            "DELETE FROM repo_seen_peeks WHERE span_key = ? OR substr(span_key, 1, length(?) + 1) = ? || ':'",
                            (rel_ch, rel_ch, rel_ch),
                        )
                    model_conn.commit()
                    repo_conn.commit()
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
                    sw_core = self._sw_core()
                    # Connection-local TEMP tables keep per-model ticket/certified/meta state isolated in RAM while sharing warm repo AST
                    model_audit_meta = {
                        str(k): str(v)
                        for k, v in model_conn.execute(
                            "SELECT key, value FROM ws_audit_meta WHERE ws_hash = ?",
                            (ws_hash,),
                        ).fetchall()
                    }
                    _shadow_repo_meta_temp(repo_conn, extra_meta=model_audit_meta)
                    pre_last_good: dict[str, str] = {
                        str(k): str(v)
                        for k, v in repo_conn.execute(
                            "SELECT key, value FROM temp.meta WHERE key LIKE 'last_good_py:%'"
                        ).fetchall()
                    }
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
                        """
                        SELECT target, outcome, note, created_at FROM (
                            SELECT id, target, outcome, note, created_at
                            FROM ws_attempts
                            WHERE ws_hash = ?
                            ORDER BY id DESC
                            LIMIT 20
                        ) ORDER BY id ASC
                        """,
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
                        [_extract_cert_span_coord(w) for w in (report.get("certified_span_warnings") or [])],
                    )
                    # Sync only changed last_good_py:* back to shared main.meta with CAS expected-old-value guards
                    lg_rows = repo_conn.execute(
                        "SELECT key, value FROM temp.meta WHERE key LIKE 'last_good_py:%'"
                    ).fetchall()
                    new_last_good = {str(k): str(v) for k, v in lg_rows}
                    lg_dirty = False
                    for lg_k, lg_v in new_last_good.items():
                        if lg_k not in pre_last_good:
                            repo_conn.execute(
                                "INSERT OR IGNORE INTO main.meta(key, value) VALUES (?, ?)",
                                (lg_k, lg_v),
                            )
                            lg_dirty = True
                        elif pre_last_good[lg_k] != lg_v:
                            repo_conn.execute(
                                "UPDATE main.meta SET value = ? WHERE key = ? AND value = ?",
                                (lg_v, lg_k, pre_last_good[lg_k]),
                            )
                            lg_dirty = True
                    for lg_k, old_lg_v in pre_last_good.items():
                        if lg_k not in new_last_good:
                            repo_conn.execute(
                                "DELETE FROM main.meta WHERE key = ? AND value = ?",
                                (lg_k, old_lg_v),
                            )
                            lg_dirty = True
                    if lg_dirty:
                        repo_conn.commit()

                    ignored_meta_keys = {
                        "fts5_enabled",
                        "schema_v7",
                        "schema_v8",
                        "schema_v9",
                        "schema_v10",
                        "schema_v11",
                        "schema_v12",
                        "index_format_v",
                        "repo_root",
                    }
                    per_model_rows = repo_conn.execute(
                        """
                        SELECT key, value FROM temp.meta
                        WHERE key NOT IN ('fts5_enabled', 'schema_v7', 'schema_v8', 'schema_v9', 'schema_v10', 'schema_v11', 'schema_v12', 'index_format_v', 'repo_root')
                          AND key NOT LIKE 'last_good_py:%'
                        """
                    ).fetchall()
                    new_per_model = {str(k): str(v) for k, v in per_model_rows}
                    for mk, old_mv in model_audit_meta.items():
                        if mk in ignored_meta_keys or mk.startswith("last_good_py:"):
                            continue
                        if mk not in new_per_model:
                            model_conn.execute(
                                "DELETE FROM ws_audit_meta WHERE ws_hash = ? AND key = ? AND value = ?",
                                (ws_hash, mk, old_mv),
                            )
                        elif new_per_model[mk] != old_mv:
                            model_conn.execute(
                                "UPDATE ws_audit_meta SET value = ? WHERE ws_hash = ? AND key = ? AND value = ?",
                                (new_per_model[mk], ws_hash, mk, old_mv),
                            )
                    for mk, new_mv in new_per_model.items():
                        if mk not in model_audit_meta:
                            model_conn.execute(
                                "INSERT OR IGNORE INTO ws_audit_meta(ws_hash, key, value) VALUES (?, ?, ?)",
                                (ws_hash, mk, new_mv),
                            )

                learned_updates: list[str] = []
                now = time.time()
                prev_attempt_row = model_conn.execute(
                    "SELECT outcome FROM ws_attempts WHERE ws_hash = ? AND UPPER(outcome) != 'CLEAN_READ_ONLY' ORDER BY id DESC LIMIT 1",
                    (ws_hash,),
                ).fetchone()
                prev_attempt_failed = bool(
                    prev_attempt_row is not None and str(prev_attempt_row[0]).upper() != "PASS"
                )
                if read_only:
                    outcome = "CLEAN_READ_ONLY" if report.get("ok") else "ACTION_REQUIRED"
                else:
                    outcome = "PASS" if report.get("ok") else "ACTION_REQUIRED"
                summary_note = (
                    note
                    or f"verdict={report.get('verdict')} files={','.join(report.get('modified_source_files', [])[:3])}"
                )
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

                if not is_daemon_ro_sweep and (
                    report.get("drifted_certified_spans") or report.get("certified_span_warnings")
                ):
                    self._upsert_guardrail(
                        model_conn,
                        pattern_key="learned_certified_span_drift",
                        ws_scope=ws_hash,
                        category="certified_span_clobber",
                        rule_text="Mutated a previously CERTIFIED code span; check certified_spans before editing shared files.",
                    )
                    learned_updates.append("learned_certified_span_drift")

                promotion_candidate: dict[str, Any] | None = None
                if not read_only and report.get("ok") and prev_attempt_failed:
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
