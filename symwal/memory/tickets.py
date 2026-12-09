from __future__ import annotations

import sqlite3
import subprocess
import time
from pathlib import Path

from symwal.config import _baseline_ref
from symwal.text import _hash_file_span


def write_ticket_superseding(
    conn: sqlite3.Connection,
    repo_root: Path,
    spec_fields: dict[str, str],
    superseded_reason: str = "",
) -> dict[str, object]:
    """Single-active (`max_count: 1`) contradiction supersession (`ACTIVE` -> `SUPERSEDED` with tombstone lineage)."""
    now = time.time()
    for k, val in spec_fields.items():
        if val:
            conn.execute(
                "INSERT OR REPLACE INTO spec_state(key, value, updated_at) VALUES (?, ?, ?)",
                (k, val[:1200], now),
            )

    merged_spec = dict(conn.execute("SELECT key, value FROM spec_state ORDER BY key").fetchall())
    canonical_text = (" | ".join(f"{k}: {v}" for k, v in merged_spec.items() if v))[:1600]
    if not canonical_text:
        return get_ticket_lineage(conn)

    cur_active = conn.execute(
        "SELECT id, spec_text FROM tickets WHERE status = 'ACTIVE' ORDER BY id DESC LIMIT 1"
    ).fetchone()
    base_ref = _baseline_ref(repo_root)
    diff_stat = subprocess.run(
        ["git", "diff", "--stat", base_ref], cwd=repo_root, capture_output=True, text=True
    ).stdout.strip()[:160]

    prev_id: int | None = None
    if cur_active is not None:
        prev_id = int(cur_active[0])
        if cur_active[1] == canonical_text:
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
    conn.commit()
    return get_ticket_lineage(conn)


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
    rel, _, span = target_spec.strip().partition(":")
    rel = rel.strip()
    root_resolved = repo_root.resolve()
    p = (root_resolved / rel).resolve()
    try:
        rel = p.relative_to(root_resolved).as_posix()
    except ValueError:
        return {"ok": False, "error": f"Path outside workspace: {rel}"}
    if not p.is_file():
        return {"ok": False, "error": f"File not found: {rel}"}

    total_lines = len(p.read_text(encoding="utf-8", errors="replace").splitlines())
    if span:
        parts = [pt.strip() for pt in span.split("-", 1)]
        s_ln = max(1, int(parts[0])) if parts[0].isascii() and parts[0].isdigit() else 1
        e_ln = max(s_ln, int(parts[1])) if len(parts) > 1 and parts[1].isascii() and parts[1].isdigit() else s_ln
    else:
        s_ln, e_ln = 1, max(1, total_lines)

    h = _hash_file_span(repo_root, rel, s_ln, e_ln)
    conn.execute(
        "INSERT OR REPLACE INTO certified_spans(filepath, start_line, end_line, span_hash, note, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (rel, s_ln, e_ln, h, note[:140], time.time()),
    )
    conn.commit()
    return {"ok": True, "certified": f"{rel}:{s_ln}-{e_ln}", "span_hash": h}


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
