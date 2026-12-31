from __future__ import annotations

import contextlib
import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path

from symwal.config import _baseline_ref, _run_git
from symwal.text import (
    _hash_file_span,
    _resolve_repo_path,
    _split_physical_lines,
    is_canonical_sqlite_safe_path,
    sqlite_safe_text,
)


def write_ticket_superseding(
    conn: sqlite3.Connection,
    repo_root: Path,
    spec_fields: dict[str, str],
    superseded_reason: str = "",
) -> dict[str, object]:
    """Single-active (`max_count: 1`) contradiction supersession (`ACTIVE` -> `SUPERSEDED` with tombstone lineage)."""
    now = time.time()
    base_ref = _baseline_ref(repo_root)
    diff_ok, diff_out = _run_git(["diff", "--stat", base_ref, "--"], repo_root, timeout=15.0)
    diff_stat = diff_out.strip()[:160] if diff_ok else "(git diff unavailable)"

    was_in_tx = conn.in_transaction
    started_tx = False
    sp_name = "symwal_ticket_sp"
    try:
        if was_in_tx:
            conn.execute(f"SAVEPOINT {sp_name}")
        else:
            conn.execute("BEGIN IMMEDIATE")
            started_tx = True

        spec_hashes: dict[str, str] = {}
        with contextlib.suppress(sqlite3.Error, ValueError, TypeError):
            h_row = conn.execute("SELECT value FROM meta WHERE key = 'spec_state_hashes'").fetchone()
            if h_row and h_row[0]:
                loaded = json.loads(h_row[0])
                if isinstance(loaded, dict):
                    spec_hashes = {str(k): str(v) for k, v in loaded.items()}

        for k, val in spec_fields.items():
            if val:
                conn.execute(
                    "INSERT OR REPLACE INTO spec_state(key, value, updated_at) VALUES (?, ?, ?)",
                    (k, val[:1200], now),
                )
                spec_hashes[k] = hashlib.sha256(val.encode("utf-8")).hexdigest()

        merged_spec = dict(conn.execute("SELECT key, value FROM spec_state ORDER BY key").fetchall())
        canonical_text = (" | ".join(f"{k}: {v}" for k, v in merged_spec.items() if v))[:1600]
        if not canonical_text:
            if was_in_tx:
                conn.execute(f"RELEASE SAVEPOINT {sp_name}")
            elif started_tx and conn.in_transaction:
                conn.commit()
            return get_ticket_lineage(conn)

        for k, v in merged_spec.items():
            if v and k not in spec_hashes:
                spec_hashes[k] = hashlib.sha256(str(v).encode("utf-8")).hexdigest()
        full_spec_digest = hashlib.sha256(
            "\n".join(f"{k}={spec_hashes[k]}" for k in sorted(merged_spec) if merged_spec[k]).encode("utf-8")
        ).hexdigest()

        cur_active = conn.execute(
            "SELECT id, spec_text FROM tickets WHERE status = 'ACTIVE' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        prev_digest = ""
        with contextlib.suppress(sqlite3.Error):
            pd_row = conn.execute(
                "SELECT value FROM meta WHERE key = 'active_ticket_spec_sha256'"
            ).fetchone()
            if pd_row and pd_row[0]:
                prev_digest = str(pd_row[0])

        prev_id: int | None = None
        if cur_active is not None:
            prev_id = int(cur_active[0])
            if cur_active[1] == canonical_text and prev_digest == full_spec_digest:
                with contextlib.suppress(sqlite3.Error):
                    conn.execute(
                        "INSERT OR REPLACE INTO meta(key, value) VALUES ('spec_state_hashes', ?)",
                        (json.dumps(spec_hashes),),
                    )
                if was_in_tx:
                    conn.execute(f"RELEASE SAVEPOINT {sp_name}")
                elif started_tx:
                    conn.commit()
                return get_ticket_lineage(conn)
            last_attempt = conn.execute("SELECT outcome, note FROM attempts ORDER BY id DESC LIMIT 1").fetchone()
            auto_reason = superseded_reason.strip()
            if not auto_reason and last_attempt:
                auto_reason = f"{last_attempt[0]}: {last_attempt[1]}"[:180]
            if not auto_reason:
                auto_reason = "Superseded by updated root ticket"
            conn.execute(
                "UPDATE tickets SET status = 'SUPERSEDED', superseded_reason = ?, git_diff_stat = ? WHERE status = 'ACTIVE'",
                (auto_reason, diff_stat),
            )

        conn.execute(
            "INSERT INTO tickets(status, supersedes_id, spec_text, superseded_reason, git_diff_stat, created_at) VALUES ('ACTIVE', ?, ?, '', ?, ?)",
            (prev_id, canonical_text, diff_stat, now),
        )
        with contextlib.suppress(sqlite3.Error):
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('spec_state_hashes', ?)",
                (json.dumps(spec_hashes),),
            )
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('active_ticket_spec_sha256', ?)",
                (full_spec_digest,),
            )
        if was_in_tx:
            conn.execute(f"RELEASE SAVEPOINT {sp_name}")
        elif started_tx:
            conn.commit()
        return get_ticket_lineage(conn)
    except BaseException:
        if was_in_tx:
            with contextlib.suppress(sqlite3.Error):
                conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
                conn.execute(f"RELEASE SAVEPOINT {sp_name}")
        elif started_tx and conn.in_transaction:
            with contextlib.suppress(sqlite3.Error):
                conn.rollback()
        raise


def get_ticket_lineage(conn: sqlite3.Connection) -> dict[str, object]:
    spec = dict(conn.execute("SELECT key, value FROM spec_state ORDER BY key").fetchall())
    act = conn.execute(
        "SELECT id, supersedes_id, spec_text FROM tickets WHERE status = 'ACTIVE' ORDER BY id DESC LIMIT 1"
    ).fetchone()
    active_ticket = (
        {"ticket_id": int(act[0]), "supersedes_id": act[1], "spec": act[2]}
        if act is not None
        else None
    )
    superseded = [
        {
            "ticket_id": int(r[0]),
            "why_superseded_DO_NOT_REPEAT": r[1][:200],
            "prior_spec": r[2][:220],
        }
        for r in conn.execute(
            "SELECT id, superseded_reason, spec_text FROM tickets WHERE status = 'SUPERSEDED' ORDER BY id DESC LIMIT 3"
        ).fetchall()
    ]
    certified = [
        f"{r[0]}:{r[1]}-{r[2]}" + (f" ({r[3]})" if r[3] else "")
        for r in conn.execute("SELECT filepath, start_line, end_line, note FROM certified_spans ORDER BY id").fetchall()
    ]
    return {
        "saved_spec": spec,
        "active_ticket": active_ticket,
        "superseded_tombstones": superseded,
        "certified_spans": certified,
    }


def certify_span(conn: sqlite3.Connection, repo_root: Path, target_spec: str, note: str = "") -> dict[str, object]:
    """Span `certify` guard: hash a verified source span so subsequent implementer passes are warned if they mutate it."""
    raw = target_spec.strip()
    if not raw:
        return {"ok": False, "error": "Target path must be non-empty"}
    try:
        root_resolved = Path(repo_root).resolve()
    except (OSError, ValueError):
        return {"ok": False, "error": f"Path outside workspace: {raw}"}

    m_sp = re.match(r"^(.*):(L?\d+(?:-L?\d+)?)$", raw)
    if m_sp:
        rel_raw, sep, span = m_sp.group(1), ":", m_sp.group(2)
    else:
        raw_exists = False
        if ":" in raw and "\x00" not in raw:
            with contextlib.suppress(OSError, ValueError):
                cand = (root_resolved / raw).resolve()
                raw_exists = cand.is_relative_to(root_resolved) and cand.exists()
        if ":" in raw and not raw_exists:
            rel_raw, sep, span = raw.rpartition(":")
        else:
            rel_raw, sep, span = raw, "", ""

    if not is_canonical_sqlite_safe_path(rel_raw):
        rel_raw = rel_raw.strip()
    if not rel_raw:
        return {"ok": False, "error": "Target path must be non-empty"}
    if "\x00" in rel_raw:
        return {"ok": False, "error": f"Path outside workspace: {rel_raw}"}
    if Path(rel_raw).is_absolute():
        try:
            p = Path(rel_raw).resolve()
        except (OSError, ValueError):
            return {"ok": False, "error": f"Path outside workspace: {rel_raw}"}
        if not p.is_relative_to(root_resolved) or p == root_resolved:
            return {"ok": False, "error": f"Path outside workspace: {rel_raw}"}
    else:
        resolved = _resolve_repo_path(root_resolved, rel_raw)
        if resolved is None:
            return {"ok": False, "error": f"Path outside workspace: {rel_raw}"}
        _, p = resolved
    if not p.is_file():
        return {"ok": False, "error": f"File not found: {rel_raw}"}
    try:
        real_rel = p.relative_to(root_resolved).as_posix()
    except ValueError:
        return {"ok": False, "error": f"Path outside workspace: {rel_raw}"}
    db_rel = sqlite_safe_text(real_rel)

    try:
        total_lines = len(_split_physical_lines(p.read_text(encoding="utf-8", errors="replace")))
    except OSError as exc:
        return {"ok": False, "error": f"Failed to read {db_rel}: {exc}"}
    if total_lines <= 0:
        return {"ok": False, "error": f"File is empty: {db_rel}"}

    if sep:
        span_clean = span.strip()
        m = re.fullmatch(r"L?(\d+)(?:-L?(\d+))?", span_clean)
        if not m:
            return {"ok": False, "error": f"Malformed span syntax: '{span_clean}'"}
        s_ln = int(m.group(1))
        e_ln = int(m.group(2)) if m.group(2) is not None else s_ln
        if s_ln > total_lines:
            return {
                "ok": False,
                "error": f"Start line {s_ln} out of range (1..{total_lines}) for {db_rel}",
            }
        # Preserve `0-0` -> `1-1` and inverted `15-5` -> `15-15` clamping (`test_audit_fix_security_containment_and_edge_case_regressions`)
        s_ln = max(1, s_ln)
        e_ln = min(max(s_ln, e_ln), total_lines)
    else:
        s_ln, e_ln = 1, total_lines

    h = _hash_file_span(root_resolved, db_rel, s_ln, e_ln)
    if not h:
        return {"ok": False, "error": f"Unable to hash span {db_rel}:{s_ln}-{e_ln}"}
    conn.execute(
        "INSERT OR REPLACE INTO certified_spans(filepath, start_line, end_line, span_hash, note, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (db_rel, s_ln, e_ln, h, note[:140], time.time()),
    )
    conn.commit()
    return {"ok": True, "certified": f"{db_rel}:{s_ln}-{e_ln}", "span_hash": h}


def check_certified_spans(conn: sqlite3.Connection, repo_root: Path) -> list[str]:
    drifted: list[str] = []
    for rel, s_ln, e_ln, old_hash, note in conn.execute(
        "SELECT filepath, start_line, end_line, span_hash, note FROM certified_spans ORDER BY id"
    ).fetchall():
        cur_hash = _hash_file_span(repo_root, rel, int(s_ln), int(e_ln))
        if cur_hash != old_hash:
            suffix = f" ({note})" if note else ""
            drifted.append(f"{rel}:{s_ln}-{e_ln}{suffix} was CERTIFIED earlier and has been mutated!")
    return drifted
