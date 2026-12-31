from __future__ import annotations

import contextlib
import hashlib
import os
import re
import sqlite3
import time
from pathlib import Path

from symwal.config import _baseline_ref, _run_git, _run_git_bytes
from symwal.db import _VALID_MEMORY_CATEGORIES, _ensure_memories_table, _has_fts5
from symwal.text import (
    _SURR_PREFIX,
    _compute_span_sha256,
    _parse_anchor_spec,
    decode_sqlite_safe_text,
    split_identifier_tokens,
    sqlite_safe_text,
)


def _delete_memory_fts(conn: sqlite3.Connection, mem_id: int) -> None:
    if _has_fts5(conn):
        with contextlib.suppress(sqlite3.Error):
            conn.execute("DELETE FROM memories_fts WHERE mem_id = ?", (str(mem_id),))


def _upsert_memory_fts(
    conn: sqlite3.Connection, mem_id: int, category: str, content: str, anchor_path: str
) -> None:
    if _has_fts5(conn):
        with contextlib.suppress(sqlite3.Error):
            conn.execute("DELETE FROM memories_fts WHERE mem_id = ?", (str(mem_id),))
            conn.execute(
                "INSERT INTO memories_fts(mem_id, category, content, anchor_path) VALUES (?, ?, ?, ?)",
                (str(mem_id), category, split_identifier_tokens(content), anchor_path),
            )


def _span_drift_status(repo_root: Path, ap: str, sl: int, el: int, sh: str) -> str:
    if not ap or sl <= 0:
        return ""
    if not sh or sh == "OUT_OF_RANGE":
        return "STALE_DRIFT"
    live_sh = _compute_span_sha256(repo_root, ap, sl, el)
    if not live_sh or live_sh == "OUT_OF_RANGE":
        return "STALE_DRIFT"
    return "VALID" if live_sh == sh else "STALE_DRIFT"


_GIT_C_ESCAPES: dict[str, int] = {
    "a": 0x07,
    "b": 0x08,
    "f": 0x0C,
    "n": 0x0A,
    "r": 0x0D,
    "t": 0x09,
    "v": 0x0B,
    '"': 0x22,
    "\\": 0x5C,
}


def _unquote_git_path(raw: str) -> str:
    """Decode Git C-quoted pathnames (including octal-escaped UTF-8 bytes such as `\"caf\\303\\251.py\"`)."""
    s = raw.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        inner = s[1:-1]
        buf = bytearray()
        i = 0
        n = len(inner)
        while i < n:
            ch = inner[i]
            if ch == "\\" and i + 1 < n:
                nxt = inner[i + 1]
                if (
                    nxt in "01234567"
                    and i + 3 < n
                    and inner[i + 2] in "01234567"
                    and inner[i + 3] in "01234567"
                ):
                    buf.append(int(inner[i + 1 : i + 4], 8))
                    i += 4
                    continue
                if nxt in _GIT_C_ESCAPES:
                    buf.append(_GIT_C_ESCAPES[nxt])
                    i += 2
                    continue
                buf.extend(nxt.encode("utf-8", errors="surrogateescape"))
                i += 2
                continue
            buf.extend(ch.encode("utf-8", errors="surrogateescape"))
            i += 1
        return os.fsdecode(bytes(buf))
    return s


def _replace_exact_anchor_ref(text: str, old_path: str, old_s: int, old_e: int, new_spec: str) -> str:
    """Rewrite only the exact original anchor substring (`path:old_s-old_e` or `path:old_s`), leaving other span refs untouched."""
    exact_range_pat = rf"(?<![A-Za-z0-9_./-]){re.escape(old_path)}:{old_s}-{old_e}(?!\d)"
    if re.search(exact_range_pat, text):
        return re.sub(exact_range_pat, lambda _m: new_spec, text)
    exact_single_pat = rf"(?<![A-Za-z0-9_./-]){re.escape(old_path)}:{old_s}(?![\d-])"
    if re.search(exact_single_pat, text):
        return re.sub(exact_single_pat, lambda _m: new_spec, text)
    return text


def _parse_diff_added_by_file(diff_text: str) -> tuple[dict[str, str], set[str]]:
    """Parse unified git diff into per-file added lines and touched relative filepaths."""
    added_lists: dict[str, list[str]] = {}
    touched: set[str] = set()
    current_file: str | None = None
    pending_old: str | None = None
    for ln in diff_text.splitlines():
        if ln.startswith("diff --git "):
            m_dg = re.match(r'^diff --git ("(?:[^"\\]|\\.)*"|\S+) ("(?:[^"\\]|\\.)*"|\S+)$', ln)
            if m_dg:
                old_raw = _unquote_git_path(m_dg.group(1))
                new_raw = _unquote_git_path(m_dg.group(2))
                old_p = old_raw[2:] if old_raw.startswith("a/") else old_raw
                new_p = new_raw[2:] if new_raw.startswith("b/") else new_raw
                pending_old = old_p
                current_file = new_p or old_p
                if current_file:
                    touched.add(current_file)
                    added_lists.setdefault(current_file, [])
            else:
                current_file = None
                pending_old = None
            continue
        if ln.startswith("--- "):
            raw_old = _unquote_git_path(ln[4:])
            if raw_old.startswith("a/"):
                pending_old = raw_old[2:]
            continue
        if ln.startswith("+++ "):
            raw_new = _unquote_git_path(ln[4:])
            if raw_new == "/dev/null":
                current_file = pending_old
            elif raw_new.startswith("b/"):
                current_file = raw_new[2:]
            else:
                current_file = raw_new
            if current_file:
                touched.add(current_file)
                added_lists.setdefault(current_file, [])
            continue
        if ln.startswith("+") and not ln.startswith("+++") and current_file is not None:
            added_lists.setdefault(current_file, []).append(ln[1:])
    return {fp: "\n".join(lines) for fp, lines in added_lists.items()}, touched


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

    was_in_tx = conn.in_transaction
    started_tx = False
    try:
        if not was_in_tx:
            conn.execute("BEGIN IMMEDIATE")
            started_tx = True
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
                _upsert_memory_fts(conn, mid, cat, clean_txt, ap)
                if started_tx:
                    conn.commit()
                return {
                    "ok": True,
                    "id": mid,
                    "category": cat,
                    "deduplicated": True,
                    "anchor": f"{ap}:{sl}-{el}",
                    "span_hash": sh,
                }
        ex_dup = conn.execute(
            "SELECT id FROM memories WHERE status='ACTIVE' AND category=? AND lower(content)=lower(?) "
            "AND anchor_path=? AND start_line=? AND end_line=? LIMIT 1",
            (cat, clean_txt, ap, sl, el),
        ).fetchone()
        if ex_dup:
            if started_tx:
                conn.commit()
            return {
                "ok": True,
                "id": int(ex_dup[0]),
                "category": cat,
                "deduplicated": True,
                "anchor": f"{ap}:{sl}-{el}" if ap and sl else ap,
            }
        cur = conn.execute(
            "INSERT INTO memories(category, status, supersedes_id, content, anchor_path, start_line, end_line, span_hash, reason, created_at) "
            "VALUES (?, 'ACTIVE', NULL, ?, ?, ?, ?, ?, '', ?)",
            (cat, clean_txt, ap, sl, el, sh, now_ts),
        )
        mid = int(cur.lastrowid or 0)
        _upsert_memory_fts(conn, mid, cat, clean_txt, ap)
        if started_tx:
            conn.commit()
        return {
            "ok": True,
            "id": mid,
            "category": cat,
            "content": clean_txt,
            **({"anchor": f"{ap}:{sl}-{el}" if sl > 0 else ap, "span_hash": sh} if ap else {}),
        }
    except BaseException:
        if started_tx and conn.in_transaction:
            with contextlib.suppress(sqlite3.Error):
                conn.rollback()
        raise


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
    act = action_kind.strip().lower()
    clean_reason = re.sub(r"\s+", " ", (reason or "updated").strip())[:220]
    was_in_tx = conn.in_transaction
    started_tx = False
    try:
        if not was_in_tx:
            conn.execute("BEGIN IMMEDIATE")
            started_tx = True
        row = conn.execute(
            "SELECT id, category, status, content, anchor_path, start_line, end_line FROM memories WHERE id=?",
            (int(target_id),),
        ).fetchone()
        if not row:
            if started_tx and conn.in_transaction:
                conn.rollback()
            return {"ok": False, "error": f"Memory #{target_id} not found"}
        old_id, old_cat, old_status, old_txt, old_ap, old_sl, old_el = (
            int(row[0]),
            str(row[1]),
            str(row[2]),
            str(row[3]),
            str(row[4]),
            int(row[5]),
            int(row[6]),
        )
        if act == "invalidate":
            cur = conn.execute(
                "UPDATE memories SET status='INVALIDATED', reason=? WHERE id=? AND status='ACTIVE'",
                (clean_reason, old_id),
            )
            if cur.rowcount != 1:
                if started_tx and conn.in_transaction:
                    conn.rollback()
                return {"ok": False, "error": f"Memory #{old_id} is not ACTIVE (status={old_status})"}
            _delete_memory_fts(conn, old_id)
            if started_tx:
                conn.commit()
            return {"ok": True, "action": "invalidate", "invalidated_id": old_id, "reason": clean_reason}

        cur = conn.execute(
            "UPDATE memories SET status='SUPERSEDED', reason=? WHERE id=? AND status='ACTIVE'",
            (clean_reason, old_id),
        )
        if cur.rowcount != 1:
            if started_tx and conn.in_transaction:
                conn.rollback()
            return {"ok": False, "error": f"Memory #{old_id} is not ACTIVE (status={old_status})"}
        _delete_memory_fts(conn, old_id)
        succ_txt = re.sub(r"\s+", " ", (new_content or old_txt).strip())[:360]
        if new_anchor:
            ap, sl, el, sh = _parse_anchor_spec(repo_root, new_anchor)
        else:
            ap, sl, el = old_ap, old_sl, old_el
            sh = _compute_span_sha256(repo_root, ap, sl, el) if ap and sl > 0 else ""
        ins_cur = conn.execute(
            "INSERT INTO memories(category, status, supersedes_id, content, anchor_path, start_line, end_line, span_hash, reason, created_at) "
            "VALUES (?, 'ACTIVE', ?, ?, ?, ?, ?, ?, '', ?)",
            (old_cat, old_id, succ_txt, ap, sl, el, sh, time.time()),
        )
        new_id = int(ins_cur.lastrowid or 0)
        _upsert_memory_fts(conn, new_id, old_cat, succ_txt, ap)
        if started_tx:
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
    except BaseException:
        if started_tx and conn.in_transaction:
            with contextlib.suppress(sqlite3.Error):
                conn.rollback()
        raise


def hl_shift_span_memories(
    conn: sqlite3.Connection, repo_root: Path, rel_path: str, edit_start: int, edit_end: int, line_delta: int
) -> int:
    """Auto-supersede anchored `span` memories in `rel_path` when `replace_span` shifts line numbers (`ARCH-SW-231b`)."""
    _ensure_memories_table(conn)
    if rel_path.startswith(_SURR_PREFIX):
        decoded = decode_sqlite_safe_text(rel_path)
        try:
            root_resolved = Path(repo_root).resolve()
            dec_exists = (
                decoded != rel_path
                and "\x00" not in decoded
                and not Path(decoded).is_absolute()
                and (root_resolved / decoded).resolve().is_relative_to(root_resolved)
                and (root_resolved / decoded).resolve().exists()
            )
            lit_exists = (
                "\x00" not in rel_path
                and not Path(rel_path).is_absolute()
                and (root_resolved / rel_path).resolve().is_relative_to(root_resolved)
                and (root_resolved / rel_path).resolve().exists()
            )
        except (OSError, ValueError):
            dec_exists = False
            lit_exists = False
        if dec_exists:
            db_rel = rel_path
        elif lit_exists:
            db_rel = sqlite_safe_text(rel_path)
        else:
            try:
                rel_path.encode("utf-8")
                db_rel = rel_path
            except UnicodeEncodeError:
                db_rel = sqlite_safe_text(rel_path)
    else:
        db_rel = sqlite_safe_text(rel_path)
    was_in_tx = conn.in_transaction
    started_tx = False
    try:
        if not was_in_tx:
            conn.execute("BEGIN IMMEDIATE")
            started_tx = True
        rows = conn.execute(
            "SELECT id, category, content, start_line, end_line FROM memories WHERE status='ACTIVE' AND anchor_path=? AND start_line > 0",
            (db_rel,),
        ).fetchall()
        shifted = 0
        for mid, cat, c_txt, sl, el in rows:
            mid_i, cat_s, sl_i, el_i = int(mid), str(cat), int(sl), int(el)
            if sl_i > edit_end and line_delta != 0:
                ns, ne = max(1, sl_i + line_delta), max(1, el_i + line_delta)
                new_spec = f"{db_rel}:{ns}-{ne}"
                upd_txt = _replace_exact_anchor_ref(str(c_txt), db_rel, sl_i, el_i, new_spec)
                rev = hl_context_revise(
                    conn,
                    repo_root,
                    action_kind="supersede",
                    target_id=mid_i,
                    reason=f"line_shift({line_delta:+d})",
                    new_content=upd_txt,
                    new_anchor=new_spec,
                )
                if rev.get("ok"):
                    shifted += 1
            elif not (el_i < edit_start or sl_i > edit_end):
                ns = sl_i if sl_i < edit_start else edit_start
                ne = max(ns, (el_i + line_delta) if el_i > edit_end else max(edit_start, edit_end + line_delta))
                new_spec = f"{db_rel}:{ns}-{ne}"
                upd_txt = _replace_exact_anchor_ref(str(c_txt), db_rel, sl_i, el_i, new_spec)
                sh_now = _compute_span_sha256(repo_root, db_rel, ns, ne)
                cur = conn.execute(
                    "UPDATE memories SET content=?, start_line=?, end_line=?, span_hash=?, created_at=? WHERE id=? AND status='ACTIVE'",
                    (upd_txt, ns, ne, sh_now, time.time(), mid_i),
                )
                if cur.rowcount == 1:
                    _upsert_memory_fts(conn, mid_i, cat_s, upd_txt, db_rel)
        if started_tx:
            conn.commit()
        return shifted
    except BaseException:
        if started_tx and conn.in_transaction:
            with contextlib.suppress(sqlite3.Error):
                conn.rollback()
        raise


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
        status = _span_drift_status(repo_root, str(ap), int(sl), int(el), str(sh))
        if status == "VALID":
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
    has_fts = _has_fts5(conn)
    if q_str and q_str != "*":
        q_toks = {t.lower() for t in re.findall(r"[A-Za-z0-9_]{3,}", split_identifier_tokens(q_str))}
        if has_fts and q_toks:
            fts_expr = " OR ".join(f'"{t}"' for t in sorted(q_toks)[:12] if t.isalnum())
            if fts_expr:
                with contextlib.suppress(sqlite3.Error):
                    for (m_id_s,) in conn.execute(
                        "SELECT mem_id FROM memories_fts WHERE memories_fts MATCH ? LIMIT 32", (fts_expr,)
                    ).fetchall():
                        if str(m_id_s).isdigit():
                            fts_ids.add(int(m_id_s))

    rows_by_id: dict[int, tuple[object, ...]] = {}
    base_select = (
        "SELECT id, category, content, anchor_path, start_line, end_line, span_hash, supersedes_id "
        "FROM memories WHERE status='ACTIVE'"
    )
    if fts_ids:
        fts_list = sorted(fts_ids)
        ph = ",".join("?" for _ in fts_list)
        for r in conn.execute(f"{base_select} AND id IN ({ph})", fts_list).fetchall():
            rows_by_id[int(r[0])] = r
    for r in conn.execute(
        f"{base_select} AND category IN ('invariant', 'blocker') ORDER BY id DESC"
    ).fetchall():
        rows_by_id[int(r[0])] = r
    recent_limit = 128 if (q_toks and not has_fts) else 32
    for r in conn.execute(f"{base_select} ORDER BY id DESC LIMIT ?", (recent_limit,)).fetchall():
        rows_by_id[int(r[0])] = r

    scored_rows: list[tuple[int, dict[str, object], str]] = []
    for mid, cat, txt, ap, sl, el, sh, sup_id in rows_by_id.values():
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
        drift = _span_drift_status(repo_root, ap_s, sl_i, el_i, str(sh))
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
    char_budget = max(0, int(limit_tokens) * 4)
    used_chars = 0
    packed_items: list[dict[str, object]] = []
    briefing: list[str] = []
    for _rk, it_obj, l_str in scored_rows:
        if char_budget <= 0:
            break
        if used_chars + len(l_str) > char_budget:
            if briefing:
                break
            trimmed = (l_str[: char_budget - 3] + "...") if char_budget >= 4 else l_str[:char_budget]
            raw_content = str(it_obj.get("content", ""))
            if len(raw_content) > char_budget:
                trimmed_content = (
                    (raw_content[: char_budget - 3] + "...") if char_budget >= 4 else raw_content[:char_budget]
                )
                it_obj = {**it_obj, "content": trimmed_content}
            packed_items.append(it_obj)
            briefing.append(trimmed)
            used_chars += len(trimmed)
            break
        packed_items.append(it_obj)
        briefing.append(l_str)
        used_chars += len(l_str)

    revisions: list[str] = []
    if include_state and char_budget > 0:
        for r_id, r_st, r_cat, r_rsn, r_txt in conn.execute(
            "SELECT id, status, category, reason, content FROM memories WHERE status IN ('SUPERSEDED', 'INVALIDATED') ORDER BY id DESC LIMIT 2"
        ).fetchall():
            rev_line = f"[#{r_id} {r_st} {r_cat}: {r_rsn}] {str(r_txt)[:90]}"
            if used_chars + len(rev_line) <= char_budget:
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
    git_failed = False
    base_r: str | None = None
    explicit_diff = bool(diff_text)
    if not explicit_diff:
        base_r = _baseline_ref(repo_root)
        ok_diff, diff_out = _run_git(["diff", base_r, "--"], repo_root, timeout=15.0)
        if ok_diff:
            diff_text = diff_out
        else:
            git_failed = True
    added_by_file, touched_in_diff = _parse_diff_added_by_file(diff_text)
    if modified_files is None:
        if explicit_diff:
            modified_files = sorted(touched_in_diff)
        else:
            if base_r is None:
                base_r = _baseline_ref(repo_root)
            ok_mf, raw_mf_bytes = _run_git_bytes(
                ["diff", "--name-only", "-z", base_r, "--"], repo_root, timeout=15.0
            )
            if ok_mf:
                modified_files = [os.fsdecode(part) for part in raw_mf_bytes.split(b"\x00") if part]
            else:
                git_failed = True
                modified_files = []
    if git_failed and not diff_text.strip() and not modified_files:
        return [
            "ContextNudgeWarning: git diff inspection failed; unable to verify active invariants against workspace changes."
        ]
    if not diff_text.strip() and not modified_files:
        return []

    added_lines = "\n".join(
        ln[1:] for ln in diff_text.splitlines() if ln.startswith("+") and not ln.startswith("+++")
    )
    diff_hash = (
        hashlib.sha256(diff_text.encode("utf-8", errors="surrogateescape")).hexdigest()[:16]
        if diff_text.strip()
        else ""
    )
    modified_set = set(modified_files) | {sqlite_safe_text(f) for f in modified_files}
    touched_set = set(touched_in_diff) | {sqlite_safe_text(f) for f in touched_in_diff}
    added_lookup: dict[str, str] = {sqlite_safe_text(k): v for k, v in added_by_file.items()}
    for k, v in added_by_file.items():
        added_lookup.setdefault(k, v)
    findings: list[str] = []

    def _push_finding(msg: str) -> None:
        if len(findings) < 3 and msg not in findings:
            findings.append(msg)

    for _mid, _cat, txt, ap in conn.execute(
        "SELECT id, category, content, anchor_path FROM memories WHERE status='ACTIVE' AND category IN ('invariant', 'blocker') ORDER BY id ASC"
    ).fetchall():
        txt_s, ap_s = str(txt), str(ap).strip()
        if txt_s.startswith("TUTORIAL_DOCS_TARGET:") and modified_files and all(
            not f.startswith("docs_src/") for f in modified_files
        ):
            _push_finding(
                f"ContextNudgeWarning: Turn-1 working memory pinned {txt_s}, while your diff only edits {modified_files[:3]} outside docs_src/! "
                "Check whether the tutorial file(s) under docs_src/ should be updated instead, or re-run ['audit'] once if editing core library code is intended."
            )
        if txt_s.startswith("RULED_OUT_DIFF:") and diff_hash and f"RULED_OUT_DIFF:{diff_hash}:" in txt_s:
            _push_finding(
                f"ContextNudgeWarning: Staged diff exactly matches an earlier failed attempt ({txt_s.split(':', 2)[-1]})! Modify your approach before submitting."
            )
        if "MUST_TOUCH:" in txt_s and modified_files:
            for req_p in re.findall(r"MUST_TOUCH:([A-Za-z0-9_./-]+)", txt_s):
                if req_p not in modified_set and sqlite_safe_text(req_p) not in modified_set:
                    _push_finding(
                        f"ContextNudgeWarning: Active invariant requires touching '{req_p}', which is absent from modified files {modified_files[:4]}."
                    )

        if ap_s:
            ap_touched = (ap_s in modified_set) or (ap_s in touched_set)
            scoped_added = added_lookup.get(ap_s, "") if touched_set else (added_lines if ap_touched else "")
        else:
            ap_touched = bool(diff_text.strip() or modified_files)
            scoped_added = added_lines

        if ap_touched and "FORBID_TOKEN:" in txt_s and scoped_added:
            for bad_tok in re.findall(r"FORBID_TOKEN:([^\s,;]+)", txt_s):
                if bad_tok in scoped_added:
                    _push_finding(
                        f"ContextNudgeWarning: Staged diff introduces forbidden token '{bad_tok}' violating active invariant ({txt_s[:120]})."
                    )
        if ap_touched and "MUST_NOT_CONTAIN:" in txt_s and scoped_added:
            for bad_tok in re.findall(r"MUST_NOT_CONTAIN:([^\s,;]+)", txt_s):
                if bad_tok in scoped_added:
                    _push_finding(
                        f"ContextNudgeWarning: Staged diff introduces forbidden token '{bad_tok}' violating active invariant ({txt_s[:120]})."
                    )
        if ap_touched and "MUST_CONTAIN:" in txt_s:
            for req_tok in re.findall(r"MUST_CONTAIN:([^\s,;]+)", txt_s):
                if req_tok not in scoped_added:
                    _push_finding(
                        f"ContextNudgeWarning: Staged diff is missing required token '{req_tok}' from active invariant ({txt_s[:120]})."
                    )
        if len(findings) >= 3:
            break

    if git_failed and len(findings) < 3:
        _push_finding(
            "ContextNudgeWarning: git diff inspection failed; unable to verify all active invariants against workspace changes."
        )
    return findings[:3]


context_remember = hl_context_remember
context_revise = hl_context_revise
shift_span_memories = hl_shift_span_memories
context_health = hl_context_health
context_retrieve = hl_context_retrieve
context_nudge = hl_context_nudge
