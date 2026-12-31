from __future__ import annotations

import contextlib
import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

from symwal.config import _baseline_ref, _run_git, workspace_hash

_SPEC_FIELD_KEYS = frozenset({"invariants", "repro_cmd", "root_cause", "work_items"})
_SPEC_FIELD_SPLIT_RE = re.compile(r"\s+\|\s+(?=(?:root_cause|work_items|invariants|repro_cmd):)")


def _parse_spec_fields(spec_text: str) -> dict[str, str]:
    """Parse canonical `key: value | ...` spec strings into structured fields without breaking literal pipes."""
    fields: dict[str, str] = {}
    raw = str(spec_text or "").strip()
    if not raw:
        return fields
    for seg in _SPEC_FIELD_SPLIT_RE.split(raw):
        k, sep, v = seg.partition(":")
        k_clean = k.strip()
        v_clean = v.strip()
        if sep and k_clean in _SPEC_FIELD_KEYS and v_clean:
            fields[k_clean] = v_clean
    return fields


def _tombstone_dedupe_key(spec_text: str) -> str:
    """Normalize sweep tombstone specs so repeated refutations collapse to one entry."""
    norm = re.sub(r"\s+", " ", str(spec_text or "")).strip().lower()
    if not norm:
        return ""
    if "| work_items:" in norm:
        rc_part, _, wi_part = norm.partition("| work_items:")
        rc_clean = re.sub(r"\s*\(`?[^`()]+`?\)\s*$", "", rc_part.strip())
        return f"{rc_clean}|{wi_part.strip()}"
    return re.sub(r"\s*\(`?[^`()]+`?\)\s*$", "", norm)


class StoreGuardrailsMixin:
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
            ws_scope = workspace_hash(self.resolve_repo_root(repo_path))

        model_conn, canonical, db_path = self._open_model_db(model_id)
        with contextlib.closing(model_conn):
            self._upsert_guardrail(
                model_conn,
                pattern_key=clean_key,
                ws_scope=ws_scope,
                category=category,
                rule_text=rule_text.strip()[:360],
                source="manual",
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
                source = CASE
                    WHEN excluded.source = 'manual' THEN 'manual'
                    ELSE model_guardrails.source
                END,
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
        sup_rows = model_conn.execute(
            """
            SELECT id, COALESCE(superseded_reason, ''), spec_text
            FROM ws_tickets
            WHERE ws_hash = ?
              AND (
                    (status = 'SUPERSEDED'
                     AND LOWER(COALESCE(superseded_reason, '')) NOT LIKE 'master backlog cycle%'
                     AND LOWER(COALESCE(superseded_reason, '')) NOT LIKE 'superseded during sweep lineage sync%')
                    OR (status = 'RESOLVED'
                        AND (LOWER(COALESCE(superseded_reason, '')) LIKE 'refuted%'
                             OR LOWER(COALESCE(superseded_reason, '')) LIKE '%false positive%'))
                  )
            ORDER BY id DESC LIMIT 16
            """,
            (ws_hash,),
        ).fetchall()
        superseded: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        for r in sup_rows:
            p_spec = str(r[2] or "")[:220]
            dkey = _tombstone_dedupe_key(p_spec)
            if dkey and dkey in seen_keys:
                continue
            if dkey:
                seen_keys.add(dkey)
            superseded.append(
                {
                    "ticket_id": int(r[0]),
                    "why_superseded_DO_NOT_REPEAT": str(r[1] or "")[:200],
                    "prior_spec": p_spec,
                }
            )
            if len(superseded) >= 4:
                break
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
            SELECT id, COALESCE(superseded_reason, ''), spec_text
            FROM repo_sweep_tickets
            WHERE (status = 'RESOLVED'
                   AND (LOWER(COALESCE(superseded_reason, '')) LIKE 'refuted%'
                        OR LOWER(COALESCE(superseded_reason, '')) LIKE '%false positive%'))
               OR (status = 'SUPERSEDED'
                   AND (LOWER(COALESCE(superseded_reason, '')) LIKE 'refuted%'
                        OR LOWER(COALESCE(superseded_reason, '')) LIKE '%false positive%'))
            ORDER BY id DESC LIMIT 16
            """
        ).fetchall()
        superseded: list[dict[str, Any]] = []
        sup_seen_specs: set[str] = set()
        for r in sup_rows:
            p_spec = str(r[2] or "")[:220]
            dkey = _tombstone_dedupe_key(p_spec)
            if dkey and dkey in sup_seen_specs:
                continue
            if dkey:
                sup_seen_specs.add(dkey)
            superseded.append(
                {
                    "ticket_id": int(r[0]),
                    "why_superseded_DO_NOT_REPEAT": str(r[1] or "")[:200],
                    "prior_spec": p_spec,
                }
            )
            if len(superseded) >= 4:
                break
        if len(superseded) < 4:
            for m_tomb in base["superseded_tombstones"]:
                m_reason_low = str(m_tomb.get("why_superseded_DO_NOT_REPEAT") or "").lower()
                m_spec = str(m_tomb.get("prior_spec") or "")
                m_dkey = _tombstone_dedupe_key(m_spec)
                if (
                    (m_reason_low.startswith("refuted") or "false positive" in m_reason_low)
                    and (not m_dkey or m_dkey not in sup_seen_specs)
                ):
                    if m_dkey:
                        sup_seen_specs.add(m_dkey)
                    superseded.append(m_tomb)
                    if len(superseded) >= 4:
                        break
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
                    r_tkt_cols = {
                        str(r[1]) for r in r_conn.execute("PRAGMA table_info(repo_sweep_tickets)").fetchall()
                    }
                    if "session_scope" in r_tkt_cols:
                        has_bad_scope = r_conn.execute(
                            "SELECT 1 FROM repo_sweep_tickets WHERE status = 'ACTIVE' AND session_scope != '' AND session_scope NOT LIKE 'sweep:%' LIMIT 1"
                        ).fetchone()
                        if has_bad_scope is not None:
                            r_conn.execute("BEGIN IMMEDIATE")
                            try:
                                r_conn.execute(
                                    "UPDATE repo_sweep_tickets SET session_scope = '' WHERE status = 'ACTIVE' AND session_scope != '' AND session_scope NOT LIKE 'sweep:%'"
                                )
                                r_conn.commit()
                            except BaseException:
                                if r_conn.in_transaction:
                                    r_conn.rollback()
                                raise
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
                    tkt_cols = {
                        str(r[1]) for r in m_conn.execute("PRAGMA table_info(ws_tickets)").fetchall()
                    }
                    scope_expr = "session_scope" if "session_scope" in tkt_cols else "''"
                    tkt_items = m_conn.execute(
                        f"SELECT ws_hash, repo_root, status, spec_text, superseded_reason, git_diff_stat, {scope_expr}, created_at FROM ws_tickets WHERE status IN ('ACTIVE', 'SUPERSEDED') ORDER BY created_at ASC, id ASC"
                    ).fetchall()
                    span_items = m_conn.execute(
                        "SELECT ws_hash, filepath, start_line, end_line, span_hash, note, created_at FROM ws_certified_spans"
                    ).fetchall()
                except sqlite3.Error:
                    continue

                for _ws_hash, repo_root_str, status, spec_txt, sup_reason, diff_stat, tkt_scope, created_at in tkt_items:
                    r_path = Path(str(repo_root_str))
                    if not r_path.is_dir():
                        continue
                    ws_roots.setdefault(str(_ws_hash), str(r_path))
                    try:
                        repo_conn, r_ws_hash, _ = self._open_repo_db(r_path)
                    except sqlite3.Error:
                        continue
                    with contextlib.closing(repo_conn):
                        try:
                            repo_conn.execute("BEGIN IMMEDIATE")
                            repo_conn.execute(
                                "UPDATE repo_sweep_tickets SET session_scope = '' WHERE status = 'ACTIVE' AND session_scope != '' AND session_scope NOT LIKE 'sweep:%'"
                            )
                            cur_active = repo_conn.execute(
                                "SELECT id, created_at, spec_text FROM repo_sweep_tickets WHERE status = 'ACTIVE' ORDER BY created_at DESC, id DESC LIMIT 1"
                            ).fetchone()
                            cur_latest = repo_conn.execute(
                                "SELECT id, status, created_at FROM repo_sweep_tickets WHERE status IN ('ACTIVE', 'RESOLVED') ORDER BY created_at DESC, id DESC LIMIT 1"
                            ).fetchone()
                            existing_fields = dict(
                                repo_conn.execute("SELECT key, value FROM repo_sweep_spec ORDER BY key").fetchall()
                            )
                            if cur_active is not None:
                                for fk, fv in _parse_spec_fields(str(cur_active[2] or "")).items():
                                    existing_fields.setdefault(fk, fv)
                            incoming_fields = _parse_spec_fields(str(spec_txt))
                            if str(status) == "ACTIVE" and incoming_fields and existing_fields:
                                merged_fields = {**existing_fields, **incoming_fields}
                                merged_spec = (
                                    " | ".join(f"{fk}: {fv}" for fk, fv in sorted(merged_fields.items()) if fv)
                                )[:1600]
                            else:
                                merged_fields = incoming_fields
                                merged_spec = str(spec_txt)

                            exists = repo_conn.execute(
                                "SELECT id, status, created_at FROM repo_sweep_tickets WHERE spec_text IN (?, ?) ORDER BY id DESC LIMIT 1",
                                (str(spec_txt), merged_spec),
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
                                eff_spec = str(spec_txt)
                                if eff_status == "ACTIVE":
                                    if cur_latest is not None and float(created_at or 0.0) < float(cur_latest[2] or 0.0):
                                        eff_status = "SUPERSEDED"
                                        eff_reason = eff_reason or "Superseded during sweep lineage sync"
                                    else:
                                        eff_spec = merged_spec
                                        if cur_active is not None:
                                            repo_conn.execute(
                                                "UPDATE repo_sweep_tickets SET status = 'SUPERSEDED', superseded_reason = 'Superseded during sweep lineage sync' WHERE status = 'ACTIVE'"
                                            )
                                raw_scope = str(tkt_scope or "")
                                shared_scope = raw_scope if raw_scope.startswith("sweep:") else ""
                                repo_conn.execute(
                                    "INSERT INTO repo_sweep_tickets(ws_hash, repo_root, owner_model, status, supersedes_id, spec_text, superseded_reason, git_diff_stat, session_scope, created_at) VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?, ?)",
                                    (r_ws_hash, str(repo_root_str), mod_id, eff_status, eff_spec, eff_reason, diff_stat, shared_scope, created_at),
                                )
                                if eff_status == "ACTIVE" and merged_fields:
                                    ts_val = float(created_at or time.time())
                                    for fk, fv in merged_fields.items():
                                        repo_conn.execute(
                                            "INSERT OR REPLACE INTO repo_sweep_spec(key, value, updated_at) VALUES (?, ?, ?)",
                                            (fk, fv[:1200], ts_val),
                                        )
                                repo_conn.commit()
                                tickets_synced += 1
                            else:
                                repo_conn.commit()
                        except sqlite3.Error:
                            if repo_conn.in_transaction:
                                repo_conn.rollback()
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
        act_norm = (post_action or "").strip().lower()
        is_mutating_act = act_norm in ("replace_span", "write_file", "edit_file", "stage_diff")
        if session_id.startswith("sweep:") and not is_mutating_act:
            sweep_row = model_conn.execute(
                "SELECT pending_audit FROM ws_session_hud WHERE ws_hash = ? AND session_id = ?",
                (ws_hash, session_id),
            ).fetchone()
            has_pending_sweep_edit = bool(sweep_row and int(sweep_row[0] or 0) != 0)
            if not has_pending_sweep_edit:
                goal_snip = goal.strip()[:70] if goal and goal.strip() else ""
                return {
                    "turn_hud": f"session={session_id} | phase=READ_ONLY_SWEEP"
                    + (f" | goal={goal_snip}" if goal_snip else ""),
                    "arbitrated_phase": "READ_ONLY_SWEEP",
                    "turn_scope": "READ_ONLY_SWEEP: Inspect unvisited spans/symbols via AST/PPR and verify findings without mutating tracked files.",
                    "not_this": [],
                    "pending_audit": False,
                }

        # Compute working-tree dirty files & diff fingerprint BEFORE acquiring SQLite write lock
        ok_git = False
        disk_dirty: list[str] = []
        tree_fp = ""
        if dirty_files_override is not None:
            override_dirty = [str(f).strip() for f in dirty_files_override if str(f).strip()]
            tree_fp = hashlib.blake2b("\n".join(sorted(override_dirty)).encode("utf-8"), digest_size=8).hexdigest()
        else:
            override_dirty = None
            ok_git, status_raw = _run_git(["status", "--porcelain", "-z", "-uall"], repo_root)
            if ok_git:
                entries = status_raw.split("\x00")
                untracked_paths: list[str] = []
                idx = 0
                while idx < len(entries):
                    entry = entries[idx]
                    idx += 1
                    if len(entry) < 4:
                        continue
                    xy = entry[:2]
                    path_part = entry[3:]
                    if not path_part:
                        continue
                    if "R" in xy or "C" in xy:
                        idx += 1
                    if xy == "??":
                        untracked_paths.append(path_part)
                    disk_dirty.append(path_part)

                base_ref = _baseline_ref(repo_root)
                safe_base_ref = base_ref if base_ref and not base_ref.startswith("-") else "HEAD"
                ok_diff, diff_body = _run_git(["diff", safe_base_ref, "--"], repo_root)
                if not ok_diff:
                    _, unstaged_diff = _run_git(["diff", "--"], repo_root)
                    _, staged_diff = _run_git(["diff", "--cached", "--"], repo_root)
                    diff_body = f"{staged_diff}\x00{unstaged_diff}"
                fp_hash = hashlib.blake2b(digest_size=8)
                fp_hash.update(status_raw.encode("utf-8", errors="replace"))
                fp_hash.update(b"\x00DIFF\x00")
                fp_hash.update(diff_body.encode("utf-8", errors="replace"))
                fp_hash.update(b"\x00UNTRACKED\x00")
                root_resolved = repo_root.resolve()
                for u_rel in sorted(untracked_paths):
                    fp_hash.update(u_rel.encode("utf-8", errors="replace"))
                    fp_hash.update(b"\x00")
                    try:
                        u_abs = (root_resolved / u_rel).resolve()
                        if u_abs.is_relative_to(root_resolved) and u_abs.is_file():
                            st = u_abs.lstat()
                            fp_hash.update(f"{st.st_size}:{st.st_mtime_ns}:".encode("ascii"))
                            if st.st_size <= 1_000_000:
                                fp_hash.update(hashlib.blake2b(u_abs.read_bytes(), digest_size=8).digest())
                    except OSError:
                        fp_hash.update(b"ERR")
                    fp_hash.update(b"\x00")
                tree_fp = fp_hash.hexdigest()

        now = time.time()
        started_tx = False
        if not model_conn.in_transaction:
            model_conn.execute("BEGIN IMMEDIATE")
            started_tx = True
        try:
            row = model_conn.execute(
                """
                SELECT sw_turn_seq, started_at, saved_goal, explore_calls, staged_edits,
                       pending_audit, has_undef, last_audit_ok, last_action, dirty_files_json,
                       last_audit_fp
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
                last_audit_fp = str(row[10] or "")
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
                last_audit_fp = ""

            if goal and goal.strip() and not saved_goal:
                saved_goal = goal.strip()[:160]

            if override_dirty is not None:
                dirty_files = override_dirty
            elif ok_git:
                dirty_files = disk_dirty if (disk_dirty or act_norm != "stage_diff") else stored_dirty
            else:
                dirty_files = stored_dirty

            if act_norm in ("peek", "grep", "search", "read_file"):
                exp_n += 1
            elif is_mutating_act:
                staged_n += 1
                pending_audit = 1
                cur_undef = 1 if has_undef else 0
                last_audit_ok = None
                last_audit_fp = ""
            elif act_norm in ("audit", "verify"):
                if audit_ok is True:
                    pending_audit = 0
                    cur_undef = 0
                    last_audit_ok = 1
                    last_audit_fp = tree_fp or "verified:nogit"
                elif audit_ok is False:
                    pending_audit = 1
                    cur_undef = 1 if has_undef else 0
                    last_audit_ok = 0
                    last_audit_fp = ""

            # Invalidate prior audit PASS on legacy empty fingerprint or when working-tree fingerprint changed
            if (
                last_audit_ok == 1
                and act_norm not in ("audit", "verify")
                and (not last_audit_fp or (tree_fp and tree_fp != last_audit_fp))
            ):
                last_audit_ok = None
                last_audit_fp = ""
                if dirty_files:
                    pending_audit = 1

            eff_action = act_norm or last_action
            model_conn.execute(
                """
                INSERT OR REPLACE INTO ws_session_hud(
                    ws_hash, session_id, sw_turn_seq, started_at, saved_goal,
                    explore_calls, staged_edits, pending_audit, has_undef,
                    last_audit_ok, last_action, dirty_files_json, last_audit_fp, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    last_audit_fp,
                    now,
                ),
            )
            if started_tx:
                model_conn.commit()
        except BaseException:
            if started_tx and model_conn.in_transaction:
                model_conn.rollback()
            raise

        el_s = round(max(0.0, now - started_at), 1)
        not_this_rows = [
            f"{r[0]}({r[2][:80]})"
            for r in model_conn.execute(
                "SELECT target, outcome, note FROM ws_attempts WHERE ws_hash = ? AND UPPER(outcome) NOT IN ('PASS', 'CLEAN_READ_ONLY') ORDER BY id DESC LIMIT 3",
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
        if (
            last_audit_ok == 1
            and not pending_audit
            and bool(last_audit_fp)
            and (not tree_fp or last_audit_fp == tree_fp)
        ):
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
        ws_hash = workspace_hash(repo_root)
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
