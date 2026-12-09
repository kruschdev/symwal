from __future__ import annotations

import contextlib
import hashlib
import re
import sqlite3
import subprocess
import time
from pathlib import Path

from symwal.config import _baseline_ref
from symwal.db import _VALID_MEMORY_CATEGORIES, _ensure_memories_table, _has_fts5
from symwal.text import _compute_span_sha256, _parse_anchor_spec, split_identifier_tokens


def hl_context_remember(
    conn: sqlite3.Connection,
    repo_root: Path,
    *,
    category: str = "decision",
    content: str = "",
    anchor_spec: str = "",
) -> dict[str, object]:
    """Verb 1 (`remember`): Persist per-task working memory with optional SHA-256 line-span provenance (`ARCH-SW-230`)."""
    _ensure_memories_table(conn)
    cat = category.strip().lower() if category else "decision"
    if cat not in _VALID_MEMORY_CATEGORIES:
        cat = "decision"
    clean_txt = re.sub(r"\s+", " ", (content or "").strip())[:360]
    if not clean_txt:
        return {"ok": False, "error": "Memory content must be non-empty"}
    ap, sl, el, sh = _parse_anchor_spec(repo_root, anchor_spec)
    now_ts = time.time()
    if cat == "span" and ap and sl > 0:
        ex_sp = conn.execute(
            "SELECT id FROM memories WHERE status='ACTIVE' AND category='span' AND anchor_path=? AND start_line=? AND end_line=? LIMIT 1",
            (ap, sl, el),
        ).fetchone()
        if ex_sp:
            mid = int(ex_sp[0])
            conn.execute(
                "UPDATE memories SET content=?, span_hash=?, created_at=? WHERE id=?",
                (clean_txt, sh, now_ts, mid),
            )
            conn.commit()
            return {"ok": True, "id": mid, "category": cat, "deduplicated": True, "anchor": f"{ap}:{sl}-{el}", "span_hash": sh}
    ex_dup = conn.execute(
        "SELECT id FROM memories WHERE status='ACTIVE' AND category=? AND lower(content)=lower(?) LIMIT 1",
        (cat, clean_txt),
    ).fetchone()
    if ex_dup:
        return {"ok": True, "id": int(ex_dup[0]), "category": cat, "deduplicated": True, "anchor": f"{ap}:{sl}-{el}" if ap and sl else ap}
    cur = conn.execute(
        "INSERT INTO memories(category, status, supersedes_id, content, anchor_path, start_line, end_line, span_hash, reason, created_at) "
        "VALUES (?, 'ACTIVE', NULL, ?, ?, ?, ?, ?, '', ?)",
        (cat, clean_txt, ap, sl, el, sh, now_ts),
    )
    mid = int(cur.lastrowid or 0)
    if _has_fts5(conn):
        with contextlib.suppress(sqlite3.Error):
            conn.execute(
                "INSERT INTO memories_fts(mem_id, category, content, anchor_path) VALUES (?, ?, ?, ?)",
                (str(mid), cat, split_identifier_tokens(clean_txt), ap),
            )
    conn.commit()
    return {
        "ok": True,
        "id": mid,
        "category": cat,
        "content": clean_txt,
        **({"anchor": f"{ap}:{sl}-{el}" if sl > 0 else ap, "span_hash": sh} if ap else {}),
    }


def hl_context_revise(
    conn: sqlite3.Connection,
    repo_root: Path,
    *,
    action_kind: str = "supersede",
    target_id: int = 0,
    reason: str = "",
    new_content: str = "",
    new_anchor: str = "",
) -> dict[str, object]:
    """Verb 2 (`revise`): Supersede evolving decisions/spans with lineage or invalidate ruled-out hypotheses (`ARCH-SW-231`)."""
    _ensure_memories_table(conn)
    row = conn.execute(
        "SELECT id, category, content, anchor_path, start_line, end_line FROM memories WHERE id=?",
        (int(target_id),),
    ).fetchone()
    if not row:
        return {"ok": False, "error": f"Memory #{target_id} not found"}
    old_id, old_cat, old_txt, old_ap, old_sl, old_el = int(row[0]), str(row[1]), str(row[2]), str(row[3]), int(row[4]), int(row[5])
    act = action_kind.strip().lower()
    clean_reason = re.sub(r"\s+", " ", (reason or "updated").strip())[:220]
    if act == "invalidate":
        conn.execute("UPDATE memories SET status='INVALIDATED', reason=? WHERE id=?", (clean_reason, old_id))
        conn.commit()
        return {"ok": True, "action": "invalidate", "invalidated_id": old_id, "reason": clean_reason}
    conn.execute("UPDATE memories SET status='SUPERSEDED', reason=? WHERE id=?", (clean_reason, old_id))
    succ_txt = re.sub(r"\s+", " ", (new_content or old_txt).strip())[:360]
    if new_anchor:
        ap, sl, el, sh = _parse_anchor_spec(repo_root, new_anchor)
    else:
        ap, sl, el = old_ap, old_sl, old_el
        sh = _compute_span_sha256(repo_root, ap, sl, el) if ap and sl > 0 else ""
    cur = conn.execute(
        "INSERT INTO memories(category, status, supersedes_id, content, anchor_path, start_line, end_line, span_hash, reason, created_at) "
        "VALUES (?, 'ACTIVE', ?, ?, ?, ?, ?, ?, '', ?)",
        (old_cat, old_id, succ_txt, ap, sl, el, sh, time.time()),
    )
    new_id = int(cur.lastrowid or 0)
    if _has_fts5(conn):
        with contextlib.suppress(sqlite3.Error):
            conn.execute(
                "INSERT INTO memories_fts(mem_id, category, content, anchor_path) VALUES (?, ?, ?, ?)",
                (str(new_id), old_cat, split_identifier_tokens(succ_txt), ap),
            )
    conn.commit()
    return {
        "ok": True,
        "action": "supersede",
        "superseded_id": old_id,
        "new_id": new_id,
        "category": old_cat,
        "content": succ_txt,
        **({"anchor": f"{ap}:{sl}-{el}" if sl > 0 else ap, "span_hash": sh} if ap else {}),
    }


def hl_shift_span_memories(
    conn: sqlite3.Connection, repo_root: Path, rel_path: str, edit_start: int, edit_end: int, line_delta: int
) -> int:
    """Auto-supersede anchored `span` memories in `rel_path` when `replace_span` shifts line numbers (`ARCH-SW-231b`)."""
    _ensure_memories_table(conn)
    rows = conn.execute(
        "SELECT id, content, start_line, end_line FROM memories WHERE status='ACTIVE' AND anchor_path=? AND start_line > 0",
        (rel_path,),
    ).fetchall()
    shifted = 0
    for mid, c_txt, sl, el in rows:
        mid_i, sl_i, el_i = int(mid), int(sl), int(el)
        if sl_i > edit_end and line_delta != 0:
            ns, ne = max(1, sl_i + line_delta), max(1, el_i + line_delta)
            new_spec = f"{rel_path}:{ns}-{ne}"
            upd_txt = re.sub(rf"{re.escape(rel_path)}:\d+(?:-\d+)?", new_spec, str(c_txt))
            hl_context_revise(
                conn,
                repo_root,
                action_kind="supersede",
                target_id=mid_i,
                reason=f"line_shift({line_delta:+d})",
                new_content=upd_txt,
                new_anchor=new_spec,
            )
            shifted += 1
        elif not (el_i < edit_start or sl_i > edit_end):
            ns = sl_i if sl_i < edit_start else edit_start
            ne = max(ns, (el_i + line_delta) if el_i > edit_end else max(edit_start, edit_end + line_delta))
            sh_now = _compute_span_sha256(repo_root, rel_path, ns, ne)
            conn.execute(
                "UPDATE memories SET start_line=?, end_line=?, span_hash=?, created_at=? WHERE id=?",
                (ns, ne, sh_now, time.time(), mid_i),
            )
            conn.commit()
    return shifted


def hl_context_health(conn: sqlite3.Connection, repo_root: Path) -> dict[str, object]:
    """Verb 3 (`health`): Inspect store counts and SHA-256 span-drift status (`VALID` vs `STALE_DRIFT`, `ARCH-SW-232`)."""
    _ensure_memories_table(conn)
    counts = {"ACTIVE": 0, "SUPERSEDED": 0, "INVALIDATED": 0}
    for st, cnt in conn.execute("SELECT status, COUNT(*) FROM memories GROUP BY status").fetchall():
        counts[str(st)] = int(cnt)
    valid_spans = 0
    drifted: list[dict[str, object]] = []
    for mid, cat, ap, sl, el, sh in conn.execute(
        "SELECT id, category, anchor_path, start_line, end_line, span_hash FROM memories "
        "WHERE status='ACTIVE' AND anchor_path != '' AND start_line > 0"
    ).fetchall():
        live_sh = _compute_span_sha256(repo_root, str(ap), int(sl), int(el))
        if sh and live_sh == sh:
            valid_spans += 1
        else:
            drifted.append({"id": int(mid), "category": str(cat), "anchor": f"{ap}:{sl}-{el}", "drift_status": "STALE_DRIFT"})
    return {
        "ok": True,
        "active_count": counts.get("ACTIVE", 0),
        "superseded_count": counts.get("SUPERSEDED", 0),
        "invalidated_count": counts.get("INVALIDATED", 0),
        "valid_spans": valid_spans,
        "drifted_count": len(drifted),
        "drifted_spans": drifted[:6],
    }


def hl_context_retrieve(
    conn: sqlite3.Connection,
    repo_root: Path,
    *,
    query: str = "*",
    include_state: bool = True,
    limit_tokens: int = 220,
) -> dict[str, object]:
    """Verb 4 (`retrieve`): Hydrate active invariants, decisions, blockers, spans, and revision lineage within a strict token cap (`ARCH-SW-233`)."""
    _ensure_memories_table(conn)
    cat_prio = {"invariant": 0, "blocker": 1, "bug": 2, "decision": 3, "lesson": 4, "span": 5}
    q_str = (query or "*").strip()
    fts_ids: set[int] = set()
    q_toks: set[str] = set()
    if q_str and q_str != "*":
        q_toks = {t.lower() for t in re.findall(r"[A-Za-z0-9_]{3,}", split_identifier_tokens(q_str))}
        if _has_fts5(conn) and q_toks:
            fts_expr = " OR ".join(f'"{t}"' for t in sorted(q_toks)[:12] if t.isalnum())
            if fts_expr:
                with contextlib.suppress(sqlite3.Error):
                    for (m_id_s,) in conn.execute(
                        "SELECT mem_id FROM memories_fts WHERE memories_fts MATCH ? LIMIT 16", (fts_expr,)
                    ).fetchall():
                        if str(m_id_s).isdigit():
                            fts_ids.add(int(m_id_s))

    rows = conn.execute(
        "SELECT id, category, content, anchor_path, start_line, end_line, span_hash, supersedes_id "
        "FROM memories WHERE status='ACTIVE' ORDER BY id DESC LIMIT 32"
    ).fetchall()
    scored_rows: list[tuple[int, dict[str, object], str]] = []
    for mid, cat, txt, ap, sl, el, sh, sup_id in rows:
        mid_i, cat_s, txt_s, ap_s, sl_i, el_i = int(mid), str(cat), str(txt), str(ap), int(sl), int(el)
        base_rank = 100 - 15 * cat_prio.get(cat_s, 4)
        if q_toks:
            row_toks = {t.lower() for t in re.findall(r"[A-Za-z0-9_]{3,}", split_identifier_tokens(f"{txt_s} {ap_s}"))}
            ov = len(q_toks & row_toks)
            if mid_i in fts_ids:
                base_rank += 40
            base_rank += 12 * ov
            if ov == 0 and mid_i not in fts_ids and cat_s != "invariant":
                continue
        drift = ""
        if ap_s and sl_i > 0 and sh:
            live_sh = _compute_span_sha256(repo_root, ap_s, sl_i, el_i)
            drift = "VALID" if live_sh == sh else "STALE_DRIFT"
        anc_lbl = f"{ap_s}:{sl_i}-{el_i}" if (ap_s and sl_i > 0) else ap_s
        tag = f"{cat_s.upper()}:{drift}" if drift else cat_s.upper()
        line_str = f"[#{mid_i} {tag}] {txt_s}" + (f" @{anc_lbl}" if anc_lbl and anc_lbl not in txt_s else "")
        item_obj: dict[str, object] = {
            "id": mid_i,
            "category": cat_s,
            "content": txt_s,
            **({"anchor": anc_lbl} if anc_lbl else {}),
            **({"drift_status": drift} if drift else {}),
            **({"supersedes_id": int(sup_id)} if sup_id is not None else {}),
        }
        scored_rows.append((base_rank, item_obj, line_str))

    scored_rows.sort(key=lambda x: (-x[0], -int(x[1]["id"])))
    char_budget = max(220, int(limit_tokens) * 4)
    used_chars = 0
    packed_items: list[dict[str, object]] = []
    briefing: list[str] = []
    for _rk, it_obj, l_str in scored_rows:
        if used_chars + len(l_str) > char_budget and briefing:
            break
        packed_items.append(it_obj)
        briefing.append(l_str)
        used_chars += len(l_str)

    revisions: list[str] = []
    if include_state:
        for r_id, r_st, r_cat, r_rsn, r_txt in conn.execute(
            "SELECT id, status, category, reason, content FROM memories WHERE status IN ('SUPERSEDED', 'INVALIDATED') ORDER BY id DESC LIMIT 2"
        ).fetchall():
            rev_line = f"[#{r_id} {r_st} {r_cat}: {r_rsn}] {str(r_txt)[:90]}"
            if used_chars + len(rev_line) <= char_budget + 140:
                revisions.append(rev_line)
                used_chars += len(rev_line)

    health = hl_context_health(conn, repo_root) if include_state else {}
    return {
        "ok": True,
        "query": q_str,
        "items": packed_items,
        "briefing": briefing,
        **({"recent_revisions": revisions} if revisions else {}),
        **({"health": health} if include_state else {}),
    }


def hl_context_nudge(
    conn: sqlite3.Connection,
    repo_root: Path,
    *,
    diff_text: str = "",
    modified_files: list[str] | None = None,
) -> list[str]:
    """Verb 5 (`nudge`): Pre-commit audit checking staged diffs/files against active task invariants (`ARCH-SW-234`, max 3 findings)."""
    _ensure_memories_table(conn)
    if not diff_text:
        base_r = _baseline_ref(repo_root)
        diff_text = subprocess.run(["git", "diff", base_r], cwd=repo_root, capture_output=True, text=True).stdout
    if modified_files is None:
        base_r = _baseline_ref(repo_root)
        raw_mf = subprocess.run(["git", "diff", "--name-only", base_r], cwd=repo_root, capture_output=True, text=True).stdout
        modified_files = [ln.strip() for ln in raw_mf.splitlines() if ln.strip()]
    if not diff_text.strip() and not modified_files:
        return []

    added_lines = "\n".join(
        ln[1:] for ln in diff_text.splitlines() if ln.startswith("+") and not ln.startswith("+++")
    )
    diff_hash = hashlib.sha256(diff_text.encode("utf-8")).hexdigest()[:16] if diff_text.strip() else ""
    findings: list[str] = []

    for _mid, _cat, txt, ap in conn.execute(
        "SELECT id, category, content, anchor_path FROM memories WHERE status='ACTIVE' AND category IN ('invariant', 'blocker') ORDER BY id ASC"
    ).fetchall():
        txt_s, ap_s = str(txt), str(ap)
        if txt_s.startswith("TUTORIAL_DOCS_TARGET:") and modified_files:
            if all(not f.startswith("docs_src/") for f in modified_files):
                findings.append(
                    f"ContextNudgeWarning: Turn-1 working memory pinned {txt_s}, while your diff only edits {modified_files[:3]} outside docs_src/! "
                    "Check whether the tutorial file(s) under docs_src/ should be updated instead, or re-run ['audit'] once if editing core library code is intended."
                )
        elif txt_s.startswith("RULED_OUT_DIFF:") and diff_hash and f"RULED_OUT_DIFF:{diff_hash}:" in txt_s:
            findings.append(
                f"ContextNudgeWarning: Staged diff exactly matches an earlier failed attempt ({txt_s.split(':', 2)[-1]})! Modify your approach before submitting."
            )
        elif "MUST_TOUCH:" in txt_s and modified_files:
            for req_p in re.findall(r"MUST_TOUCH:([A-Za-z0-9_./-]+)", txt_s):
                if req_p not in modified_files:
                    findings.append(
                        f"ContextNudgeWarning: Active invariant requires touching '{req_p}', which is absent from modified files {modified_files[:4]}."
                    )
        elif "FORBID_TOKEN:" in txt_s and added_lines:
            for bad_tok in re.findall(r"FORBID_TOKEN:([^\s,;]+)", txt_s):
                if bad_tok in added_lines:
                    findings.append(
                        f"ContextNudgeWarning: Staged diff introduces forbidden token '{bad_tok}' violating active invariant ({txt_s[:120]})."
                    )
        elif "MUST_CONTAIN:" in txt_s and added_lines:
            for req_tok in re.findall(r"MUST_CONTAIN:([^\s,;]+)", txt_s):
                if (not ap_s or ap_s in modified_files) and req_tok not in added_lines:
                    findings.append(
                        f"ContextNudgeWarning: Staged diff is missing required token '{req_tok}' from active invariant ({txt_s[:120]})."
                    )
        if len(findings) >= 3:
            break
    return findings[:3]


context_remember = hl_context_remember
context_revise = hl_context_revise
shift_span_memories = hl_shift_span_memories
context_health = hl_context_health
context_retrieve = hl_context_retrieve
context_nudge = hl_context_nudge
