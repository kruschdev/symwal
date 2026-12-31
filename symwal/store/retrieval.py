from __future__ import annotations

import contextlib
import hashlib
import json
import re
import sqlite3
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from symwal.graph.ast_cache import _ACTIVE_REPO_CONN, _SWEEP_NORMALIZE_JIT_PATHS
from symwal.graph.bundle import (
    _emitted_span_key,
    _extract_hard_excludes,
    _is_hard_excluded_path,
)
from symwal.graph.ppr import _prioritize_sweep_production_bundle, _shadow_repo_meta_temp
from symwal.graph.spans import _polyglot_literal_grep
from symwal.text import (
    _SURR_PREFIX,
    _SWEEP_SECONDARY_PREFIXES,
    _is_secondary_sweep_entry,
    _is_test_filepath,
    _strip_span_key,
    decode_sqlite_safe_text,
    span_key_filepath,
    sqlite_safe_text,
)

_PEEK_LINE_NO_RE = re.compile(r"^(\d+):")
_PEEK_FOLD_RANGE_RE = re.compile(r"lines\s+(\d+)-(\d+)\s+folded by SymWAL")
_PEEK_TRUNC_FOOTER_RE = re.compile(r"^\.\.\.\s*\(truncated at line (\d+) of (\d+);")


def _entry_filepath(entry: str) -> str:
    s = str(entry or "").strip()
    m_grep = re.match(r"^(.*?):\d+:(?:\s|$)", s)
    if m_grep:
        return m_grep.group(1)
    return span_key_filepath(_strip_span_key(s))


def _split_target_span(root_resolved: Path, raw_target: str) -> tuple[str, str]:
    pk_s = raw_target.strip()
    if not pk_s:
        return "", ""
    m = re.match(r"^(.*):(\d+(?:-\d+)?)$", pk_s)
    if m:
        return m.group(1).strip(), m.group(2)
    if ":" in pk_s:
        cand_rel = pk_s.lstrip("/")
        cand_rel_ws = cand_rel.removeprefix("workspace/") if cand_rel.startswith("workspace/") else cand_rel
        cand_exists = False
        if "\x00" not in pk_s:
            with contextlib.suppress(OSError, ValueError):
                if Path(pk_s).is_absolute():
                    abs_c = Path(pk_s).resolve()
                    cand_exists = abs_c.is_relative_to(root_resolved) and abs_c.exists()
                if not cand_exists and cand_rel:
                    rel_c = (root_resolved / cand_rel).resolve()
                    cand_exists = rel_c.is_relative_to(root_resolved) and rel_c.exists()
                if not cand_exists and cand_rel_ws != cand_rel and cand_rel_ws:
                    ws_c = (root_resolved / cand_rel_ws).resolve()
                    cand_exists = ws_c.is_relative_to(root_resolved) and ws_c.exists()
        if not cand_exists:
            head, tail = pk_s.rsplit(":", 1)
            return head.strip(), tail.strip()
    return pk_s, ""


def _current_file_peek_sig(root_resolved: Path, rel_path: str, cache: dict[str, str | None]) -> str | None:
    if rel_path in cache:
        return cache[rel_path]
    cand_rel = str(rel_path or "").strip()
    if not cand_rel or "\x00" in cand_rel or Path(cand_rel).is_absolute():
        cache[rel_path] = None
        return None
    try:
        p: Path | None = None
        if cand_rel.startswith(_SURR_PREFIX):
            decoded = decode_sqlite_safe_text(cand_rel)
            if decoded != cand_rel:
                if not decoded or "\x00" in decoded or Path(decoded).is_absolute():
                    cache[rel_path] = None
                    return None
                dec_p = (root_resolved / decoded).resolve()
                if not dec_p.is_relative_to(root_resolved):
                    cache[rel_path] = None
                    return None
                if dec_p.exists():
                    p = dec_p
        if p is None:
            lit_p = (root_resolved / cand_rel).resolve()
            if lit_p.is_relative_to(root_resolved):
                p = lit_p
        if p is None or not p.is_file():
            cache[rel_path] = None
            return None
        st = p.stat()
        if st.st_size <= 1_200_000:
            digest = hashlib.blake2b(p.read_bytes(), digest_size=8).hexdigest()
            sig = f"{st.st_mtime_ns}:{st.st_size}:{digest}"
        else:
            sig = f"{st.st_mtime_ns}:{st.st_size}"
    except (OSError, ValueError):
        cache[rel_path] = None
        return None
    cache[rel_path] = sig
    return sig


def _extract_delivered_line_bounds(
    delivered_snip: str,
    full_snip: str,
    requested_start: int,
    requested_end: int,
) -> tuple[int, int, bool]:
    """Compute actual delivered `(start_line, end_line, was_truncated)` from a `read_span` output (LF-only)."""
    char_truncated = len(full_snip) > len(delivered_snip)
    line_truncated = False
    raw_lines = delivered_snip.split("\n") if delivered_snip else []
    ended_with_nl = bool(raw_lines and raw_lines[-1] == "")
    if ended_with_nl:
        raw_lines = raw_lines[:-1]
    # If truncated mid-line by the char cap, drop the partial trailing line when earlier lines exist
    scan_lines = raw_lines[:-1] if (char_truncated and len(raw_lines) > 1 and not ended_with_nl) else raw_lines
    first_ln: int | None = None
    last_ln: int | None = None
    for ln in scan_lines:
        m_trunc = _PEEK_TRUNC_FOOTER_RE.match(ln)
        if m_trunc:
            line_truncated = True
            t_end = int(m_trunc.group(1))
            if last_ln is None or t_end < last_ln:
                last_ln = t_end
            continue
        m_no = _PEEK_LINE_NO_RE.match(ln)
        if m_no:
            lno = int(m_no.group(1))
            if first_ln is None:
                first_ln = lno
            last_ln = lno
            continue
        m_fold = _PEEK_FOLD_RANGE_RE.search(ln)
        if m_fold:
            fs, fe = int(m_fold.group(1)), int(m_fold.group(2))
            if first_ln is None:
                first_ln = fs
            last_ln = fe
    if not line_truncated and "... (truncated at line " in full_snip:
        line_truncated = True
    eff_start = first_ln if first_ln is not None else requested_start
    eff_end = last_ln if last_ln is not None else requested_end
    eff_end = max(eff_start, eff_end)
    return eff_start, eff_end, (char_truncated or line_truncated)

_EXHAUSTED_SWEEP_CACHE_MAX = 256
_EXHAUSTED_SWEEP_LOCK = threading.Lock()
_EXHAUSTED_SWEEP_BACKFILL_CACHE: OrderedDict[tuple[str, str], tuple[int, int, frozenset[str]]] = OrderedDict()


def _clear_exhausted_sweep_cache(repo_db_key: str | None = None) -> None:
    """Clear exhausted-backfill entries globally or for a single repo cache path."""
    with _EXHAUSTED_SWEEP_LOCK:
        if repo_db_key is None:
            _EXHAUSTED_SWEEP_BACKFILL_CACHE.clear()
            return
        stale_keys = [k for k in _EXHAUSTED_SWEEP_BACKFILL_CACHE if k[0] == repo_db_key]
        for k in stale_keys:
            _EXHAUSTED_SWEEP_BACKFILL_CACHE.pop(k, None)


def _is_sweep_backfill_exhausted(
    repo_db_key: str, session_id: str, n_syms: int, n_calls: int, seen_all: set[str]
) -> bool:
    """Check whether all production spans in this sweep session are already seen."""
    with _EXHAUSTED_SWEEP_LOCK:
        entry = _EXHAUSTED_SWEEP_BACKFILL_CACHE.get((repo_db_key, session_id))
        if entry is None:
            return False
        c_syms, c_calls, snap = entry
        if c_syms != n_syms or c_calls != n_calls or len(seen_all) < len(snap) or not snap.issubset(seen_all):
            _EXHAUSTED_SWEEP_BACKFILL_CACHE.pop((repo_db_key, session_id), None)
            return False
        _EXHAUSTED_SWEEP_BACKFILL_CACHE.move_to_end((repo_db_key, session_id))
        return True


def _mark_sweep_backfill_exhausted(
    repo_db_key: str, session_id: str, n_syms: int, n_calls: int, seen_all: set[str]
) -> None:
    """Record an exhausted production backfill state bounded by LRU capacity."""
    with _EXHAUSTED_SWEEP_LOCK:
        key = (repo_db_key, session_id)
        _EXHAUSTED_SWEEP_BACKFILL_CACHE.pop(key, None)
        _EXHAUSTED_SWEEP_BACKFILL_CACHE[key] = (n_syms, n_calls, frozenset(seen_all))
        while len(_EXHAUSTED_SWEEP_BACKFILL_CACHE) > _EXHAUSTED_SWEEP_CACHE_MAX:
            _EXHAUSTED_SWEEP_BACKFILL_CACHE.popitem(last=False)


class StoreRetrievalMixin:
    models_dir: Path

    def _sw_core(self) -> Any:
        raise NotImplementedError

    def resolve_repo_root(self, repo_path: str | Path | None) -> Path:
        raise NotImplementedError

    def _open_repo_db(self, repo_root: Path) -> tuple[sqlite3.Connection, str, Path]:
        raise NotImplementedError

    def _open_model_db(self, model_id: str | None) -> tuple[sqlite3.Connection, str, Path]:
        raise NotImplementedError

    def ensure_repo_indexed(
        self, repo_conn: sqlite3.Connection, repo_root: Path, *, force: bool = False
    ) -> tuple[int, int, int]:
        raise NotImplementedError

    def get_workspace_lineage(self, model_conn: sqlite3.Connection, ws_hash: str) -> dict[str, Any]:
        raise NotImplementedError

    def get_shared_sweep_lineage(
        self, repo_conn: sqlite3.Connection, model_conn: sqlite3.Connection, ws_hash: str
    ) -> dict[str, Any]:
        raise NotImplementedError

    def get_model_guardrails(
        self, model_conn: sqlite3.Connection, ws_hash: str, *, limit: int = 6
    ) -> list[dict[str, Any]]:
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

    def retrieve_playbooks(
        self,
        *,
        repo_path: str | Path | None,
        query: str,
        context_paths: list[str] | None = None,
        limit: int = 3,
    ) -> dict[str, Any]:
        sw_core = self._sw_core()
        repo_root = self.resolve_repo_root(repo_path)
        repo_conn, ws_hash, _ = self._open_repo_db(repo_root)
        with contextlib.closing(repo_conn):
            cards = sw_core.retrieve_skill_playbooks(
                repo_conn,
                repo_root,
                query,
                context_paths=context_paths,
                limit=max(1, min(int(limit or 3), 6)),
            )
            return {
                "repo_root": str(repo_root),
                "workspace_hash": ws_hash,
                "query": query,
                "matched_skill_playbooks": cards,
            }

    def query_bundle(
        self,
        *,
        repo_path: str | Path | None,
        query: str,
        model_id: str | None = None,
        session_id: str = "default",
        max_peek_chars: int = 3800,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        sw_core = self._sw_core()
        repo_root = self.resolve_repo_root(repo_path)
        repo_conn, ws_hash, repo_db = self._open_repo_db(repo_root)
        with contextlib.closing(repo_conn):
            model_conn, canonical_model, model_db = self._open_model_db(model_id)
            with contextlib.closing(model_conn):
                pre_files: dict[str, tuple[int, int]] = {
                    str(r[0]): (int(r[1]), int(r[2]))
                    for r in repo_conn.execute("SELECT filepath, mtime_ns, size FROM files").fetchall()
                }
                n_syms, n_calls, reindexed_files = self.ensure_repo_indexed(repo_conn, repo_root, force=False)
                post_files: dict[str, tuple[int, int]] = {
                    str(r[0]): (int(r[1]), int(r[2]))
                    for r in repo_conn.execute("SELECT filepath, mtime_ns, size FROM files").fetchall()
                }
                changed_files = {fp for fp, sig in pre_files.items() if post_files.get(fp) != sig}
                repo_db_key = str(repo_db)
                if reindexed_files > 0 or changed_files:
                    _clear_exhausted_sweep_cache(repo_db_key)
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

                is_shared_sweep = session_id.startswith("sweep:")
                root_resolved = repo_root.resolve()
                sig_cache: dict[str, str | None] = {}

                repo_seen_set: set[str] = set()
                stale_repo_keys: list[str] = []
                if is_shared_sweep:
                    for rk, stored_sig in repo_conn.execute(
                        "SELECT span_key, file_sig FROM repo_seen_peeks WHERE session_id = ?",
                        (session_id,),
                    ).fetchall():
                        rk_s = str(rk)
                        fp = span_key_filepath(rk_s)
                        sig_s = str(stored_sig or "")
                        cur_sig = _current_file_peek_sig(root_resolved, fp, sig_cache)
                        if fp in changed_files or cur_sig is None or (sig_s and sig_s != cur_sig):
                            stale_repo_keys.append(rk_s)
                        else:
                            repo_seen_set.add(rk_s)

                seen_peeks: list[str] = []
                model_seen_set: set[str] = set()
                stale_model_keys: list[str] = []
                for mk, stored_sig in model_conn.execute(
                    "SELECT span_key, file_sig FROM ws_seen_peeks WHERE ws_hash = ? AND session_id = ?",
                    (ws_hash, session_id),
                ).fetchall():
                    mk_s = str(mk)
                    fp = span_key_filepath(mk_s)
                    sig_s = str(stored_sig or "")
                    cur_sig = _current_file_peek_sig(root_resolved, fp, sig_cache)
                    if (
                        fp in changed_files
                        or cur_sig is None
                        or (sig_s and sig_s != cur_sig)
                        or (not sig_s and not is_shared_sweep)
                        or (not sig_s and is_shared_sweep and mk_s not in repo_seen_set)
                    ):
                        stale_model_keys.append(mk_s)
                    else:
                        seen_peeks.append(mk_s)
                        model_seen_set.add(mk_s)

                if stale_model_keys:
                    model_conn.executemany(
                        "DELETE FROM ws_seen_peeks WHERE ws_hash = ? AND session_id = ? AND span_key = ?",
                        [(ws_hash, session_id, sk) for sk in stale_model_keys],
                    )
                    model_conn.commit()
                if stale_repo_keys:
                    repo_conn.executemany(
                        "DELETE FROM repo_seen_peeks WHERE session_id = ? AND span_key = ?",
                        [(session_id, sk) for sk in stale_repo_keys],
                    )
                    repo_conn.commit()
                if stale_model_keys or stale_repo_keys:
                    _clear_exhausted_sweep_cache(repo_db_key)

                if is_shared_sweep:
                    seen_set = set(model_seen_set)
                    for rk_s in repo_seen_set:
                        if rk_s not in seen_set:
                            seen_set.add(rk_s)
                            seen_peeks.append(rk_s)
                _shadow_repo_meta_temp(repo_conn, extra_meta={"seen_auto_peeks": json.dumps(seen_peeks)})

                raw_items = [tok for tok in query.split() if tok.strip()]
                hard_excludes = _extract_hard_excludes(query)
                sweep_tok = _SWEEP_NORMALIZE_JIT_PATHS.set(is_shared_sweep)
                repo_tok = _ACTIVE_REPO_CONN.set(repo_conn)
                try:
                    bundle = sw_core.query_compound_bundle(
                        repo_conn,
                        repo_root,
                        query,
                        raw_items=raw_items,
                        max_peek_chars=max_peek_chars,
                    )
                    if repo_conn.in_transaction:
                        repo_conn.commit()
                except BaseException:
                    if repo_conn.in_transaction:
                        repo_conn.rollback()
                    raise
                finally:
                    _ACTIVE_REPO_CONN.reset(repo_tok)
                    _SWEEP_NORMALIZE_JIT_PATHS.reset(sweep_tok)
                if is_shared_sweep:
                    _prioritize_sweep_production_bundle(repo_conn, bundle, raw_items)
                if hard_excludes:
                    for list_key in (
                        "source_matches",
                        "ppr_bridge_symbols",
                        "inbound_callers",
                        "test_matches",
                        "literal_grep_matches",
                    ):
                        vals = bundle.get(list_key)
                        if isinstance(vals, list):
                            bundle[list_key] = [
                                e
                                for e in vals
                                if not _is_hard_excluded_path(_entry_filepath(str(e)), hard_excludes)
                            ]
                    auto_peek_raw = bundle.get("auto_peek")
                    if isinstance(auto_peek_raw, dict):
                        bundle["auto_peek"] = {
                            k: v
                            for k, v in auto_peek_raw.items()
                            if not _is_hard_excluded_path(span_key_filepath(str(k)), hard_excludes)
                        }
                if (
                    not bundle.get("literal_grep_matches")
                    and raw_items
                    and len(bundle.get("source_matches") or []) < 3
                ):
                    grep_source_tokens: list[str] = []
                    skip_next = False
                    for tok in raw_items:
                        if skip_next:
                            skip_next = False
                            continue
                        low_tok = tok.lower()
                        if low_tok == "--exclude":
                            skip_next = True
                            continue
                        if low_tok.startswith("--exclude="):
                            continue
                        grep_source_tokens.append(tok)
                    clean_grep_items = [tok.strip("`'\"(),.:;") for tok in grep_source_tokens[:3]]
                    clean_grep_items = [tok for tok in clean_grep_items if len(tok) >= 3]
                    if clean_grep_items:
                        raw_grep = _polyglot_literal_grep(
                            repo_root,
                            clean_grep_items,
                            limit=32 if hard_excludes else 8,
                            max_files=200 if is_shared_sweep else 600,
                            deadline_s=0.15 if is_shared_sweep else 0.5,
                        )
                        if hard_excludes:
                            raw_grep = [
                                m
                                for m in raw_grep
                                if not _is_hard_excluded_path(_entry_filepath(str(m)), hard_excludes)
                            ]
                        bundle["literal_grep_matches"] = raw_grep[:8]

                updated_seen_row = repo_conn.execute("SELECT value FROM temp.meta WHERE key='seen_auto_peeks'").fetchone()
                updated_seen: list[str] = json.loads(updated_seen_row[0]) if updated_seen_row else []
                if is_shared_sweep and (max_peek_chars is None or max_peek_chars > 0) and not bundle.get("auto_peek"):
                    seen_all = set(seen_peeks) | set(updated_seen)
                    seen_ranges: dict[str, list[tuple[int, int]]] = {}
                    for sp in seen_all:
                        m_sp = re.match(r"^(.*):(\d+)(?:-(\d+))?$", sp)
                        if not m_sp:
                            continue
                        s_rel = m_sp.group(1)
                        s_sl = int(m_sp.group(2))
                        s_el = max(s_sl, int(m_sp.group(3))) if m_sp.group(3) else s_sl
                        seen_ranges.setdefault(s_rel, []).append((s_sl, s_el))
                    backfill_candidates = [
                        *(bundle.get("source_matches") or []),
                        *(bundle.get("ppr_bridge_symbols") or []),
                    ]
                    backfill_repo_tok = _ACTIVE_REPO_CONN.set(repo_conn)
                    try:

                        def _is_span_already_seen(rel: str, sl: int, el: int, *, el_explicit: bool = True) -> bool:
                            el_capped = min(max(sl, el), sl + 119)
                            norm_key = f"{rel}:{sl}-{el_capped}"
                            raw_span_key = f"{rel}:{sl}-{el}" if el_explicit else f"{rel}:{sl}"
                            return (
                                norm_key in seen_all
                                or raw_span_key in seen_all
                                or any(
                                    s_sl == sl
                                    or (el_explicit and s_sl <= sl and el_capped <= s_el)
                                    or (not el_explicit and s_sl <= sl <= s_el)
                                    for s_sl, s_el in seen_ranges.get(rel, ())
                                )
                            )

                        def _try_backfill_span(rel: str, sl: int, el: int, *, el_explicit: bool = True) -> bool:
                            if (
                                not rel
                                or _is_test_filepath(rel)
                                or _is_hard_excluded_path(rel, hard_excludes)
                                or _is_span_already_seen(rel, sl, el, el_explicit=el_explicit)
                            ):
                                return False
                            el_capped = min(max(sl, el), sl + 119)
                            norm_key = f"{rel}:{sl}-{el_capped}"
                            snip = sw_core.read_span(
                                repo_root,
                                rel,
                                sl,
                                el_capped,
                                max_lines=120,
                                max_line_chars=190,
                                fold_docstrings=True,
                            )
                            if not snip:
                                return False
                            delivered = snip[:max_peek_chars] if max_peek_chars is not None else snip
                            emitted_key = _emitted_span_key(rel, snip, delivered, sl, el_capped)
                            if emitted_key is not None and ("\u2028" in delivered or "\u2029" in delivered):
                                es, ee, _ = _extract_delivered_line_bounds(delivered, snip, sl, el_capped)
                                emitted_key = f"{rel}:{es}-{ee}"
                            auto_peek_map = bundle.get("auto_peek")
                            if not isinstance(auto_peek_map, dict):
                                auto_peek_map = {}
                                bundle["auto_peek"] = auto_peek_map
                            auto_peek_map[emitted_key or norm_key] = delivered
                            if emitted_key is not None:
                                updated_seen.append(emitted_key)
                            return True

                        backfilled = False
                        for entry in backfill_candidates:
                            if _is_secondary_sweep_entry(entry):
                                continue
                            span_key = _strip_span_key(entry)
                            m_bf = re.match(r"^(.*):(\d+)(?:-(\d+))?$", span_key)
                            if not m_bf:
                                continue
                            rel = m_bf.group(1)
                            if not rel or _is_hard_excluded_path(rel, hard_excludes):
                                continue
                            sl = max(1, int(m_bf.group(2)))
                            el_str = m_bf.group(3) or ""
                            el = max(sl, int(el_str)) if el_str else sl + 80
                            if _try_backfill_span(rel, sl, el, el_explicit=bool(el_str)):
                                backfilled = True
                                break

                        if not backfilled and (
                            hard_excludes
                            or not _is_sweep_backfill_exhausted(repo_db_key, session_id, n_syms, n_calls, seen_all)
                        ):
                            sec_clauses = " ".join("AND s.filepath NOT LIKE ?" for _ in _SWEEP_SECONDARY_PREFIXES)
                            sec_params = [f"{pref}%" for pref in _SWEEP_SECONDARY_PREFIXES]
                            low_toks = [
                                t.lower().strip("`'\"(),.:;")
                                for t in raw_items
                                if len(t.strip("`'\"(),.:;")) >= 3
                            ]
                            call_counts: dict[str, int] | None = None
                            page_size = 2000
                            offset = 0
                            while not backfilled:
                                prod_rows = repo_conn.execute(
                                    f"""
                                    SELECT s.filepath, s.start_line, s.end_line, s.qualname, s.tokens, s.kind
                                    FROM symbols s
                                    WHERE s.is_test = 0
                                      AND s.kind IN ('function', 'method', 'class')
                                      {sec_clauses}
                                    ORDER BY s.id ASC
                                    LIMIT ? OFFSET ?
                                    """,
                                    (*sec_params, page_size, offset),
                                ).fetchall()
                                if not prod_rows:
                                    break
                                unseen_prod: list[tuple[str, int, int, str, str, str]] = []
                                for fp, sl_val, el_val, qn, toks, kind in prod_rows:
                                    fp_s = str(fp)
                                    if _is_test_filepath(fp_s) or _is_hard_excluded_path(fp_s, hard_excludes):
                                        continue
                                    sl_i = max(1, int(sl_val))
                                    el_i = max(sl_i, int(el_val))
                                    if _is_span_already_seen(fp_s, sl_i, el_i, el_explicit=True):
                                        continue
                                    unseen_prod.append((fp_s, sl_i, el_i, str(qn), str(toks), str(kind)))

                                if unseen_prod:
                                    if call_counts is None:
                                        call_counts = {
                                            str(r[0]): int(r[1])
                                            for r in repo_conn.execute(
                                                "SELECT callee_name, COUNT(*) FROM calls GROUP BY callee_name"
                                            ).fetchall()
                                        }
                                    ranked_prod: list[tuple[int, int, int, str, int, int]] = []
                                    for fp_s, sl_i, el_i, qn, toks, kind in unseen_prod:
                                        leaf = qn.rsplit(".", 1)[-1]
                                        in_deg = call_counts.get(leaf, 0)
                                        hay = f"{fp_s} {qn} {toks}".lower()
                                        tok_hits = sum(1 for t in low_toks if t in hay)
                                        kind_rank = 1 if kind in ("function", "method", "class") else 0
                                        ranked_prod.append((tok_hits, in_deg, kind_rank, fp_s, sl_i, el_i))
                                    ranked_prod.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3], item[4]))
                                    for _th, _idg, _kr, fp_s, sl_i, el_i in ranked_prod:
                                        if _try_backfill_span(fp_s, sl_i, el_i, el_explicit=True):
                                            backfilled = True
                                            break
                                if len(prod_rows) < page_size:
                                    break
                                offset += page_size
                            if not backfilled and not hard_excludes:
                                _mark_sweep_backfill_exhausted(repo_db_key, session_id, n_syms, n_calls, seen_all)
                        if repo_conn.in_transaction:
                            repo_conn.commit()
                    except BaseException:
                        if repo_conn.in_transaction:
                            repo_conn.rollback()
                        raise
                    finally:
                        _ACTIVE_REPO_CONN.reset(backfill_repo_tok)
                new_for_model = [sp for sp in updated_seen if sp not in model_seen_set]
                new_for_repo = [sp for sp in updated_seen if sp not in repo_seen_set] if is_shared_sweep else []
                if new_for_model or new_for_repo:
                    now = time.time()
                    if new_for_model:
                        model_conn.executemany(
                            "INSERT OR REPLACE INTO ws_seen_peeks(ws_hash, session_id, span_key, created_at, file_sig) VALUES (?, ?, ?, ?, ?)",
                            [
                                (
                                    ws_hash,
                                    session_id,
                                    sp,
                                    now,
                                    _current_file_peek_sig(root_resolved, span_key_filepath(sp), sig_cache) or "",
                                )
                                for sp in new_for_model
                            ],
                        )
                        model_conn.commit()
                    if new_for_repo:
                        repo_conn.executemany(
                            "INSERT OR REPLACE INTO repo_seen_peeks(session_id, span_key, created_at, file_sig) VALUES (?, ?, ?, ?)",
                            [
                                (
                                    session_id,
                                    sp,
                                    now,
                                    _current_file_peek_sig(root_resolved, span_key_filepath(sp), sig_cache) or "",
                                )
                                for sp in new_for_repo
                            ],
                        )
                        repo_conn.commit()

                lineage = (
                    self.get_shared_sweep_lineage(repo_conn, model_conn, ws_hash)
                    if is_shared_sweep
                    else self.get_workspace_lineage(model_conn, ws_hash)
                )
                guardrails = self.get_model_guardrails(model_conn, ws_hash, limit=6)
                hud = self._arbitrate_session_hud(
                    model_conn,
                    repo_root,
                    ws_hash,
                    session_id,
                    post_action="init",
                    goal=query,
                )

                return {
                    "model_id": canonical_model,
                    "model_db": str(model_db),
                    "repo_root": str(repo_root),
                    "repo_db": str(repo_db),
                    "workspace_hash": ws_hash,
                    "session_id": session_id,
                    "indexed_symbols": n_syms,
                    "indexed_call_edges": n_calls,
                    "incrementally_reindexed_files": reindexed_files,
                    "persistent_model_guardrails": guardrails,
                    "active_ticket": lineage["active_ticket"],
                    "superseded_tombstones": lineage["superseded_tombstones"],
                    "certified_spans": lineage["certified_spans"],
                    **hud,
                    **bundle,
                    "query_ms": round((time.perf_counter() - t0) * 1000, 1),
                }

    def peek_spans(
        self,
        *,
        repo_path: str | Path | None,
        targets: list[str],
        model_id: str | None = None,
        session_id: str = "default",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        sw_core = self._sw_core()
        repo_root = self.resolve_repo_root(repo_path)
        root_resolved = repo_root.resolve()
        peeks: dict[str, str] = {}
        seen_keys_recorded: list[str] = []
        used = 0
        now = time.time()

        repo_conn, ws_hash, _ = self._open_repo_db(repo_root)
        with contextlib.closing(repo_conn):
            model_conn, canonical_model, _ = self._open_model_db(model_id)
            with contextlib.closing(model_conn):
                repo_tok = _ACTIVE_REPO_CONN.set(repo_conn)
                try:
                    for pk in targets[:4]:
                        rel_raw, span = _split_target_span(root_resolved, pk)
                        if not rel_raw or "\x00" in rel_raw:
                            continue
                        if span:
                            parts = [p.strip() for p in span.split("-", 1)]
                            if not parts[0].isascii() or not parts[0].isdigit():
                                raise ValueError(f"Malformed line range in target: {pk}")
                            sl = max(1, int(parts[0]))
                            if len(parts) > 1:
                                if not parts[1].isascii() or not parts[1].isdigit():
                                    raise ValueError(f"Malformed line range in target: {pk}")
                                el = max(sl, int(parts[1]))
                            else:
                                el = sl + 119
                        else:
                            sl, el = 1, 120
                        rel_clean = rel_raw.lstrip("/")
                        if rel_clean.startswith("workspace/") and not (root_resolved / rel_clean).exists():
                            rel_clean = rel_clean.removeprefix("workspace/")
                        resolved_path: Path | None = None
                        if Path(rel_raw).is_absolute():
                            try:
                                abs_cand = Path(rel_raw).resolve()
                                if abs_cand.is_relative_to(root_resolved) and abs_cand.is_file():
                                    resolved_path = abs_cand
                            except OSError:
                                resolved_path = None
                        if resolved_path is None and rel_clean.startswith(_SURR_PREFIX):
                            dec_rel = decode_sqlite_safe_text(rel_clean)
                            if dec_rel != rel_clean and dec_rel and "\x00" not in dec_rel and not Path(dec_rel).is_absolute():
                                try:
                                    dec_cand = (root_resolved / dec_rel).resolve()
                                    if dec_cand.is_relative_to(root_resolved) and dec_cand.is_file():
                                        resolved_path = dec_cand
                                except OSError:
                                    resolved_path = None
                        if resolved_path is None and rel_clean:
                            try:
                                rel_cand = (root_resolved / rel_clean).resolve()
                                if rel_cand.is_relative_to(root_resolved) and rel_cand.is_file():
                                    resolved_path = rel_cand
                            except OSError:
                                resolved_path = None
                        if resolved_path is None:
                            continue
                        rel = resolved_path.relative_to(root_resolved).as_posix()
                        db_rel = sqlite_safe_text(rel)

                        snip = sw_core.read_span(
                            repo_root, db_rel, sl, el, max_lines=120, max_line_chars=190, fold_docstrings=True
                        )
                        if snip and (used + len(snip) <= 6000 or not peeks):
                            delivered = snip[:6000]
                            emitted_start, emitted_end, was_truncated = _extract_delivered_line_bounds(
                                delivered, snip, sl, el
                            )
                            seen_key = f"{db_rel}:{emitted_start}-{emitted_end}"
                            peek_key = seen_key if was_truncated else f"{db_rel}:{sl}-{el}"
                            peeks[peek_key] = delivered
                            seen_keys_recorded.append(seen_key)
                            used += len(delivered)
                    sweep_tok = _SWEEP_NORMALIZE_JIT_PATHS.set(session_id.startswith("sweep:"))
                    try:
                        jit_pb = sw_core.extract_jit_ast_playbook(repo_root, list(peeks.keys()))
                    finally:
                        _SWEEP_NORMALIZE_JIT_PATHS.reset(sweep_tok)
                    if seen_keys_recorded:
                        pk_sig_cache: dict[str, str | None] = {}
                        model_conn.executemany(
                            "INSERT OR REPLACE INTO ws_seen_peeks(ws_hash, session_id, span_key, created_at, file_sig) VALUES (?, ?, ?, ?, ?)",
                            [
                                (
                                    ws_hash,
                                    session_id,
                                    sk,
                                    now,
                                    _current_file_peek_sig(root_resolved, span_key_filepath(sk), pk_sig_cache) or "",
                                )
                                for sk in seen_keys_recorded
                            ],
                        )
                        if session_id.startswith("sweep:"):
                            repo_conn.executemany(
                                "INSERT OR REPLACE INTO repo_seen_peeks(session_id, span_key, created_at, file_sig) VALUES (?, ?, ?, ?)",
                                [
                                    (
                                        session_id,
                                        sk,
                                        now,
                                        _current_file_peek_sig(root_resolved, span_key_filepath(sk), pk_sig_cache) or "",
                                    )
                                    for sk in seen_keys_recorded
                                ],
                            )
                        model_conn.commit()
                    if repo_conn.in_transaction:
                        repo_conn.commit()
                except BaseException:
                    if repo_conn.in_transaction:
                        repo_conn.rollback()
                    if model_conn.in_transaction:
                        model_conn.rollback()
                    raise
                finally:
                    _ACTIVE_REPO_CONN.reset(repo_tok)
                matched_playbooks = sw_core.retrieve_skill_playbooks(
                    repo_conn,
                    repo_root,
                    " ".join(targets[:4]),
                    context_paths=list(peeks.keys()),
                    limit=2,
                )
                guardrails = self.get_model_guardrails(model_conn, ws_hash, limit=4)
                hud = self._arbitrate_session_hud(
                    model_conn,
                    repo_root,
                    ws_hash,
                    session_id,
                    post_action="peek",
                )

        return {
            "model_id": canonical_model,
            "repo_root": str(repo_root),
            **hud,
            "peeks": peeks,
            "persistent_model_guardrails": guardrails,
            **({"matched_skill_playbooks": matched_playbooks} if matched_playbooks else {}),
            **jit_pb,
            "query_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
