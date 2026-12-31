from __future__ import annotations

import contextlib
import json
import re
import sqlite3
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from symwal.db import _ensure_skill_cards_seeded, _has_fts5
from symwal.graph.indexer import _format_span_label
from symwal.graph.ppr import compute_ppr_bridges
from symwal.graph.spans import fast_literal_grep, read_span
from symwal.text import (
    _is_secondary_sweep_entry,
    _is_test_filepath,
    _strip_span_key,
    span_key_filepath,
    split_identifier_tokens,
)

_PYBOT_NOT_S_STRIP: frozenset[str] = frozenset(
    {"this", "thus", "pass", "class", "args", "kwargs", "cls", "sys", "os", "ws", "is", "as", "us", "status", "alias"}
)
_PYBOT_CONV_RULE_OUT_RE = re.compile(
    r"\b(?:not|without|exclude|excluding|except|skip|ignore)\s+(?:in\s+|from\s+|the\s+)?([A-Za-z0-9_./:-]+)",
    re.IGNORECASE,
)
_CODE_SCOPE_RULE_OUT_NAMES: frozenset[str] = frozenset(
    {"docs", "docs_src", "doc", "tutorial", "tutorials", "tests", "test", "examples", "example", "benchmarks", "scripts"}
)
_CODE_PATH_RULE_OUT_RE = re.compile(
    r"(?:(?<!\w)(?:--exclude(?:=|\s+)|!)(?P<flag>[A-Za-z0-9_./-]+)|\b(?:not|without|exclude|excluding)\s+(?:in\s+|from\s+|under\s+|the\s+)?(?P<word>[A-Za-z0-9_./-]+))",
    re.IGNORECASE,
)
_EXPLICIT_EXCLUDE_FLAG_RE = re.compile(
    r"(?<!\w)--exclude(?:=|\s+)([A-Za-z0-9_./-]+)",
    re.IGNORECASE,
)


def _extract_hard_excludes(query: str) -> set[str]:
    """Extract normalized path filters from explicit `--exclude=<path>` / `--exclude <path>` flags."""
    out: set[str] = set()
    for m in _EXPLICIT_EXCLUDE_FLAG_RE.finditer(query or ""):
        tok = m.group(1).strip("`'\"(),.:;").replace("\\", "/").lstrip("./").rstrip("/").lower()
        if tok:
            out.add(tok)
    return out


_extract_explicit_exclude_paths = _extract_hard_excludes


def _is_hard_excluded_path(filepath: str, hard_excludes: set[str]) -> bool:
    if not hard_excludes:
        return False
    norm = str(filepath or "").replace("\\", "/").strip().lstrip("./").lower()
    if not norm:
        return False
    parts = norm.split("/")
    for ex in hard_excludes:
        ex_norm = str(ex or "").replace("\\", "/").strip().lstrip("./").rstrip("/").lower()
        if not ex_norm:
            continue
        if norm == ex_norm or norm.startswith(ex_norm + "/") or f"/{ex_norm}/" in f"/{norm}" or ex_norm in parts:
            return True
    return False


def _emitted_span_key(
    fp: str,
    full_snippet: str,
    emitted_snippet: str,
    fallback_sl: int,
    fallback_el: int,
    *,
    truncated: bool = False,
) -> str | None:
    """Return the actual line span emitted to the caller so early truncation never hides unread lines in `seen_peeks`."""
    if not emitted_snippet:
        return None
    was_char_truncated = len(emitted_snippet) < len(full_snippet)
    was_line_truncated = "... (truncated at line " in emitted_snippet
    raw_lines = emitted_snippet.splitlines()
    full_lines = full_snippet.splitlines()
    if not raw_lines:
        return None
    # Single-line mid-line truncation (including read_span max_line_chars ellipsis clamp)
    if (
        len(raw_lines) == 1
        and (
            was_char_truncated
            or truncated
            or (len(full_lines) == 1 and raw_lines[0].endswith("...") and len(raw_lines[0]) >= 185)
        )
        and (
            truncated
            or not full_lines
            or len(raw_lines[0]) < len(full_lines[0])
            or raw_lines[0] != full_lines[0]
            or raw_lines[0].endswith("...")
        )
    ):
        return None
    if not was_char_truncated and not was_line_truncated and not truncated:
        return f"{fp}:{fallback_sl}-{fallback_el}"
    if was_char_truncated or truncated:
        idx_last = len(raw_lines) - 1
        last_cut_midline = (
            idx_last >= len(full_lines)
            or raw_lines[-1] != full_lines[idx_last]
            or (
                len(full_snippet) > len(emitted_snippet)
                and full_snippet[len(emitted_snippet)] != "\n"
            )
            or (truncated and raw_lines[-1].endswith("..."))
        )
        if last_cut_midline:
            raw_lines = raw_lines[:-1]
    min_ln: int | None = None
    max_ln: int | None = None
    for ln in raw_lines:
        m_num = re.match(r"^(\d+): ", ln)
        if m_num:
            v = int(m_num.group(1))
            min_ln = v if min_ln is None else min(min_ln, v)
            max_ln = v if max_ln is None else max(max_ln, v)
            continue
        m_fold = re.search(r"lines (\d+)-(\d+) folded by SymWAL", ln)
        if m_fold:
            a, b = int(m_fold.group(1)), int(m_fold.group(2))
            min_ln = a if min_ln is None else min(min_ln, a)
            max_ln = b if max_ln is None else max(max_ln, b)
    if min_ln is not None and max_ln is not None:
        return f"{fp}:{min_ln}-{max_ln}"
    return None


def _filter_jit_playbook_hard_excludes(
    jit_pb: dict[str, object],
    hard_excludes: set[str],
    raw_silent_targets: list[object],
    kept_silent_targets: list[object],
    critical_silent_msg: object,
) -> tuple[dict[str, object], object]:
    """Strip any hard-excluded paths from JIT diagnostics and silent-import alerts."""
    if not hard_excludes:
        return jit_pb, critical_silent_msg
    filtered_pb: dict[str, object] = {}
    excluded_silent_rels = {
        str(st[0])
        for st in raw_silent_targets
        if isinstance(st, (list, tuple)) and st and _is_hard_excluded_path(str(st[0]), hard_excludes)
    }
    path_list_keys = {
        "docstring_forbidden_spans",
        "sibling_methods_consuming_target",
        "neighbor_error_templates_in_file",
        "neighbor_type_tuples",
        "linked_tutorial_tests",
        "linked_tutorial_test_assertions",
        "linked_en_docs",
    }
    for k, val in jit_pb.items():
        if k in path_list_keys and isinstance(val, list):
            kept = [
                it
                for it in val
                if not _is_hard_excluded_path(str(it).split(":", 1)[0].strip(), hard_excludes)
            ]
            if kept:
                filtered_pb[k] = kept
        elif k == "file_symbol_body_spans" and isinstance(val, dict):
            kept_d = {
                fk: fv for fk, fv in val.items() if not _is_hard_excluded_path(str(fk), hard_excludes)
            }
            if kept_d:
                filtered_pb[k] = kept_d
        elif k == "jit_ast_guards" and isinstance(val, list):
            kept_g: list[object] = []
            for g in val:
                gs = str(g)
                m_plug = re.match(r"^Plugin module ([^\s(]+)", gs)
                if m_plug and _is_hard_excluded_path(m_plug.group(1), hard_excludes):
                    continue
                if any(ex_r in gs for ex_r in excluded_silent_rels):
                    continue
                kept_g.append(g)
            if kept_g:
                filtered_pb[k] = kept_g
        else:
            filtered_pb[k] = val

    if critical_silent_msg:
        if raw_silent_targets and not kept_silent_targets:
            critical_silent_msg = None
        elif isinstance(critical_silent_msg, str) and excluded_silent_rels:
            m_notes = re.search(r"via symtable \((.+?)\)!", critical_silent_msg)
            if m_notes:
                clauses = [c.strip() for c in m_notes.group(1).split("; ") if c.strip()]
                kept_clauses = [
                    c
                    for c in clauses
                    if not _is_hard_excluded_path(c.split(" -> ", 1)[0].strip(), hard_excludes)
                ]
                if not kept_clauses:
                    critical_silent_msg = None
                else:
                    critical_silent_msg = (
                        critical_silent_msg[: m_notes.start(1)]
                        + "; ".join(kept_clauses)
                        + critical_silent_msg[m_notes.end(1) :]
                    )
            elif any(ex_r in critical_silent_msg for ex_r in excluded_silent_rels):
                critical_silent_msg = None
    return filtered_pb, critical_silent_msg

_jit_playbook_extractor: Callable[[Path, list[str]], dict[str, object]] | None = None


def register_jit_playbook_extractor(
    extractor: Callable[[Path, list[str]], dict[str, object]] | None,
) -> None:
    """Register an optional Layer-2 JIT AST playbook extractor without upward Layer-1 imports."""
    global _jit_playbook_extractor
    _jit_playbook_extractor = extractor


def extract_jit_ast_playbook(repo_root: Path, rel_paths: list[str]) -> dict[str, object]:
    """Delegate to the registered JIT AST playbook extractor when available."""
    if _jit_playbook_extractor is not None:
        return dict(_jit_playbook_extractor(repo_root, rel_paths))
    return {}


def retrieve_skill_playbooks(
    conn: sqlite3.Connection,
    repo_root: Path,
    query: str,
    context_paths: list[str] | None = None,
    limit: int = 2,
) -> list[str]:
    """Retrieve up to `limit` high-precision SWE micro-skills from SQLite (`skill_cards` + `skill_cards_fts`, `ARCH-SW-188`)."""
    _ensure_skill_cards_seeded(conn)
    q_blob = f"{query} {' '.join(context_paths or [])}"
    q_toks = {t.lower() for t in re.findall(r"[A-Za-z0-9_]{3,}", split_identifier_tokens(q_blob))}
    fts_hits: set[str] = set()
    if _has_fts5(conn) and q_toks:
        fts_expr = " OR ".join(f'"{t}"' for t in sorted(q_toks)[:14] if t.isalnum())
        if fts_expr:
            with contextlib.suppress(sqlite3.Error):
                for (cid_f,) in conn.execute(
                    "SELECT card_id FROM skill_cards_fts WHERE skill_cards_fts MATCH ? LIMIT 8",
                    (fts_expr,),
                ).fetchall():
                    fts_hits.add(str(cid_f))

    scored: list[tuple[int, str]] = []
    for cid, _title, markers_json, req_trig, triggers, guidance in conn.execute(
        "SELECT card_id, title, repo_markers, require_trigger, triggers, guidance FROM skill_cards"
    ).fetchall():
        markers: list[str] = json.loads(markers_json) if markers_json else []
        marker_hit = any((repo_root / m).exists() for m in markers) if markers else False
        if markers and not marker_hit:
            continue
        trig_toks = {t.lower() for t in re.findall(r"[A-Za-z0-9_]{3,}", split_identifier_tokens(triggers))}
        overlap = q_toks & trig_toks
        if markers:
            if req_trig and not overlap:
                continue
            score = 25 + 15 * len(overlap) + (8 if cid in fts_hits else 0)
        else:
            if len(overlap) < 2:
                continue
            score = 18 * len(overlap) + (10 if cid in fts_hits else 0)
        scored.append((score, f"[{cid}] {guidance}"))

    scored.sort(key=lambda x: (-x[0], x[1]))
    return [entry for _sc, entry in scored[:limit]]


def _pybot_one_edit(shorter: str, longer: str) -> bool:
    """Return True iff two tokens are <= 1 Damerau-Levenshtein slip apart (`pybot` `lookup._one_edit`)."""
    if shorter == longer:
        return True
    if abs(len(shorter) - len(longer)) > 1:
        return False
    if len(shorter) > len(longer):
        shorter, longer = longer, shorter
    i = 0
    while i < len(shorter) and shorter[i] == longer[i]:
        i += 1
    if len(shorter) < len(longer):
        return shorter[i:] == longer[i + 1 :]
    rest, tail = shorter[i:], longer[i:]
    if rest[1:] == tail[1:]:
        return True
    return len(rest) > 1 and rest[0] == tail[1] and rest[1] == tail[0] and rest[2:] == tail[2:]


def _pybot_stem_family(word: str) -> str:
    w = word.lower().strip("_")
    for pfx in ("unwrap",):
        if w.startswith(pfx):
            return "wrap"
    if w.startswith(("dependenc", "dependant", "dependent")):
        return "depend"
    for ending in ("isation", "ization", "ising", "izing", "ised", "ized", "ies", "ing", "ed", "es", "s"):
        if w.endswith(ending) and len(w) - len(ending) >= 3:
            return w[: -len(ending)]
    return w


def _pybot_word_forms(word: str) -> set[str]:
    """Sibilant-safe morphological + UK/US + code-family forms (`pybot` `lookup._work_out_forms`)."""
    w = word.lower().strip()
    if len(w) < 3:
        return {w} if w else set()
    forms: set[str] = {w}
    if w.endswith("ise") and len(w) >= 6:
        forms.add(w[:-3] + "ize")
    elif w.endswith("ize") and len(w) >= 6:
        forms.add(w[:-3] + "ise")
    elif w.endswith("isation") and len(w) >= 9:
        forms.add(w[:-7] + "ization")
    elif w.endswith("ization") and len(w) >= 9:
        forms.add(w[:-7] + "isation")
    if w in ("colour", "color"):
        forms.update({"colour", "color"})
    elif w in ("behaviour", "behavior"):
        forms.update({"behaviour", "behavior"})
    if w.endswith("ies") and len(w) >= 4:
        if w.endswith(("kies", "vies")) or len(w) == 4:
            forms.add(w[:-1])
        if len(w) > 4:
            forms.add(w[:-3] + "y")
    elif w.endswith("y") and len(w) > 3 and w[-2] not in "aeiou":
        forms.add(w[:-1] + "ies")
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss") and w not in _PYBOT_NOT_S_STRIP:
        if w.endswith(("sses", "zzes", "ches", "shes", "xes", "tuses", "iases", "buses")) or (
            w.endswith("oes") and len(w) > 4 and not w.endswith(("shoes", "toes", "foes"))
        ):
            forms.add(w[:-2])
        elif not w.endswith("ies") or w.endswith(("kies", "vies")) or len(w) == 4:
            forms.add(w[:-1])
    if w.endswith("ed") and len(w) > 4:
        stem_ed = w[:-2]
        if len(stem_ed) >= 3 and stem_ed[-1] == stem_ed[-2] and stem_ed[-1] not in "aeiou":
            forms.add(stem_ed[:-1])
        elif len(stem_ed) >= 3:
            forms.add(stem_ed)
            forms.add(w[:-1])
    elif w.endswith("ing") and len(w) > 5:
        stem_ing = w[:-3]
        if len(stem_ing) >= 3 and stem_ing[-1] == stem_ing[-2] and stem_ing[-1] not in "aeiou":
            forms.add(stem_ing[:-1])
        elif len(stem_ing) >= 3:
            forms.add(stem_ing)
            forms.add(stem_ing + "e")
    # Code-domain derivational bridges (`wraps`/`wrapped` <-> `unwrap`/`unwrapped`; `dependencies` <-> `dependant`)
    if forms & {"wrap", "wraps", "wrapped", "wrapping", "unwrap", "unwrapped"}:
        forms.update({"wrap", "unwrap", "unwrapped"})
    if any(f.startswith(("dependenc", "dependant", "dependent")) for f in list(forms)):
        forms.update({"dependency", "dependant", "dependent"})
    return {f for f in forms if len(f) >= 3}


def _pybot_parse_ruled_out_and_active_query(
    query: str, *, conversational: bool = False, raw_items: list[str] | None = None
) -> tuple[str, set[str]]:
    """Extract negated targets: conversational items when `conversational=True`, or explicit path/scope exclusions for code queries (`BUG-SW-92`)."""
    ruled_out: set[str] = set()
    if conversational:
        def _collect_conv(m: re.Match[str]) -> str:
            tok = m.group(1).strip("`'\"(),.:;").lower()
            if len(tok) >= 2:
                ruled_out.add(tok)
            return " "

        return _PYBOT_CONV_RULE_OUT_RE.sub(_collect_conv, query), ruled_out

    def _collect_code(m: re.Match[str]) -> str:
        raw_tok = (m.group("flag") or m.group("word") or "").strip("`'\"(),.:;")
        low_tok = raw_tok.lower().strip("/")
        is_flag = bool(m.group("flag"))
        is_scope_or_path = (
            is_flag
            or "/" in low_tok
            or low_tok.endswith(".py")
            or low_tok in _CODE_SCOPE_RULE_OUT_NAMES
        )
        if len(low_tok) >= 2 and is_scope_or_path:
            ruled_out.add(low_tok)
            return " "
        return m.group(0)

    cleaned = _CODE_PATH_RULE_OUT_RE.sub(_collect_code, query)
    return cleaned, ruled_out


def _pybot_resolve_symbol_slips(conn: sqlite3.Connection, unresolved_terms: list[str]) -> set[str]:
    """Unambiguous single-family 1-edit slip recovery against indexed repo symbols (`pybot` `lookup._typo_forms`)."""
    cands_in = [t for t in unresolved_terms if len(t) >= 6 and "." not in t and "/" not in t]
    if not cands_in:
        return set()
    vocab = {
        str(r[0]).rsplit(".", 1)[-1].lower()
        for r in conn.execute("SELECT DISTINCT qualname FROM symbols LIMIT 5000").fetchall()
        if r[0]
    }
    recovered: set[str] = set()
    for w in cands_in[:6]:
        if w in vocab:
            continue
        close = [
            v for v in vocab
            if v[:1] == w[:1] and abs(len(v) - len(w)) <= 1 and _pybot_one_edit(w, v)
        ]
        families = {_pybot_stem_family(v) for v in close}
        if len(families) == 1:
            recovered.update(close)
    return recovered


def query_compound_bundle(
    conn: sqlite3.Connection,
    repo_root: Path,
    query: str,
    raw_items: list[str] | None = None,
    max_peek_chars: int = 3800,
) -> dict[str, object]:
    hard_excludes = _extract_hard_excludes(query)
    active_query, ruled_out_terms = _pybot_parse_ruled_out_and_active_query(query, raw_items=raw_items)
    raw_terms = [t.strip("`'\"(),.:;") for t in active_query.replace(",", " ").split()]
    terms = [t.lower() for t in raw_terms if len(t) >= 2]
    base_sub_terms = [st for t in raw_terms for st in split_identifier_tokens(t).split() if len(st) >= 3]
    compound_join_terms: list[str] = []
    for t in raw_terms:
        if "_" in t or "-" in t:
            joined = re.sub(r"[^a-z0-9]+", "", t.lower())
            if 5 <= len(joined) <= 24:
                compound_join_terms.append(joined)
    morph_terms = sorted(
        {
            mf
            for st in base_sub_terms
            for mf in _pybot_word_forms(st)
            if mf not in ruled_out_terms
        }
    )
    sub_terms = list(dict.fromkeys(base_sub_terms + compound_join_terms + morph_terms))
    if not terms and not sub_terms:
        return {
            "source_matches": [],
            "ppr_bridge_symbols": [],
            "inbound_callers": [],
            "test_matches": [],
            "auto_peek": {},
        }

    root_resolved = repo_root.resolve()

    def _is_safe_repo_file(rel_cand: str) -> bool:
        clean_rel = rel_cand.strip().lstrip("/")
        if not clean_rel:
            return False
        try:
            cand_abs = (root_resolved / clean_rel).resolve()
            return cand_abs.is_relative_to(root_resolved) and cand_abs.is_file()
        except OSError:
            return False

    candidate_rows: list[tuple[str, int, int, str, str, int, int, int, str]] = []
    # Parse dotted module-qualified terms (`fastapi.params.Header`, `bot.runtime.turn`) AND pure module paths (`fastapi.dependencies.utils`, `BUG-SW-36`, `BUG-SW-93`)
    dotted_specs: list[tuple[str, str, str]] = []
    exact_module_files: set[str] = set()
    exact_mod_order: dict[str, int] = {}
    dotted_parent_files: set[str] = set()
    for t_idx, t in enumerate(terms):
        if "." in t and not t.endswith(".py"):
            d_parts = [p for p in t.split(".") if p and p not in (".", "..")]
            if len(d_parts) >= 2:
                cand_mod = "/".join(d_parts) + ".py"
                cand_init = "/".join(d_parts) + "/__init__.py"
                if _is_safe_repo_file(cand_mod):
                    exact_module_files.add(cand_mod.lower())
                    exact_mod_order.setdefault(cand_mod.lower(), t_idx)
                elif _is_safe_repo_file(cand_init):
                    exact_module_files.add(cand_init.lower())
                    exact_mod_order.setdefault(cand_init.lower(), t_idx)
                else:
                    dotted_specs.append(("/".join(d_parts[:-1]), ".".join(d_parts[-2:]), d_parts[-1]))
                    parent_base = "/".join(d_parts[:-1])
                    for p_cand in (
                        f"{parent_base}.py",
                        f"{parent_base}/__init__.py",
                        f"src/{parent_base}.py",
                        f"src/{parent_base}/__init__.py",
                        f"lib/{parent_base}.py",
                        f"lib/{parent_base}/__init__.py",
                    ):
                        if _is_safe_repo_file(p_cand):
                            dotted_parent_files.add(p_cand.lower())
                            exact_mod_order.setdefault(p_cand.lower(), t_idx)
                            break
        elif t.endswith(".py") and _is_safe_repo_file(t):
            clean_mod = t.lstrip("/").lower()
            exact_module_files.add(clean_mod)
            exact_mod_order.setdefault(clean_mod, t_idx)
        elif "/" not in t and "." not in t and len(t) >= 3 and t.isidentifier():
            stem_hits = [
                str(r[0])
                for r in conn.execute(
                    "SELECT filepath FROM files WHERE (LOWER(filepath) LIKE ? OR LOWER(filepath) = ?) AND filepath NOT LIKE 'tests/%' AND filepath NOT LIKE '%/tests/%' AND filepath NOT LIKE 'docs_src/%' LIMIT 3",
                    (f"%/{t}.py", f"{t}.py"),
                ).fetchall()
            ]
            if len(stem_hits) == 1:
                exact_module_files.add(stem_hits[0].lower())
                exact_mod_order.setdefault(stem_hits[0].lower(), t_idx)

    slip_terms = _pybot_resolve_symbol_slips(conn, terms)
    if slip_terms:
        for slp in sorted(slip_terms):
            if slp not in terms:
                terms.append(slp)

    if _has_fts5(conn):
        try:
            repo_top_dirs = {
                c.name.lower()
                for c in root_resolved.iterdir()
                if c.is_dir() and not c.name.startswith(".")
            } | {"src", "tests", "docs", "docs_src"}
        except OSError:
            repo_top_dirs = {"src", "tests", "docs", "docs_src"}

        primary_toks = [
            part
            for x in ([t.rsplit(".", 1)[-1] for t in terms] + terms + base_sub_terms + compound_join_terms)
            for part in re.split(r"[^a-z0-9]+", x.lower())
            if len(part) >= 2 and part not in ruled_out_terms
        ]
        secondary_toks = [
            part
            for x in morph_terms
            for part in re.split(r"[^a-z0-9]+", x.lower())
            if len(part) >= 2 and part not in ruled_out_terms
        ]
        ordered_fts = list(dict.fromkeys(primary_toks + secondary_toks))
        non_pkg_fts = [tok for tok in ordered_fts if tok not in repo_top_dirs]
        fts_tokens = non_pkg_fts if non_pkg_fts else ordered_fts
        if fts_tokens:
            fts_expr = " OR ".join(f'"{tok}"*' for tok in fts_tokens[:20])
            try:
                fts_ids = [
                    int(r[0])
                    for r in conn.execute(
                        "SELECT sym_id FROM symbols_fts WHERE symbols_fts MATCH ? ORDER BY bm25(symbols_fts) LIMIT 320",
                        (fts_expr,),
                    ).fetchall()
                ]
                if fts_ids:
                    ph = ",".join("?" for _ in fts_ids)
                    candidate_rows = conn.execute(
                        f"SELECT filepath, is_test, is_overload, kind, qualname, start_line, code_start_line, end_line, signature FROM symbols WHERE id IN ({ph})",
                        fts_ids,
                    ).fetchall()
            except sqlite3.OperationalError:
                candidate_rows = []

    if hard_excludes:
        exact_module_files = {p for p in exact_module_files if not _is_hard_excluded_path(p, hard_excludes)}
        dotted_parent_files = {p for p in dotted_parent_files if not _is_hard_excluded_path(p, hard_excludes)}

    must_include_files = exact_module_files | dotted_parent_files
    if must_include_files:
        em_ph = ",".join("?" for _ in must_include_files)
        mod_rows = conn.execute(
            f"SELECT filepath, is_test, is_overload, kind, qualname, start_line, code_start_line, end_line, signature FROM symbols WHERE LOWER(filepath) IN ({em_ph})",
            tuple(must_include_files),
        ).fetchall()
        seen_keys = {(r[0], r[4], r[5]) for r in candidate_rows}
        for mr in mod_rows:
            if (mr[0], mr[4], mr[5]) not in seen_keys:
                candidate_rows.append(mr)

    if not candidate_rows:
        candidate_rows = conn.execute(
            "SELECT filepath, is_test, is_overload, kind, qualname, start_line, code_start_line, end_line, signature FROM symbols"
        ).fetchall()

    scored_src: list[tuple[int, int, str, int, int, str, str]] = []
    scored_tst: list[tuple[int, str]] = []
    active_q_low = active_query.lower()
    q_wants_docs = "docs_src" in active_q_low or "tutorial" in active_q_low
    for filepath, is_test, is_ov, kind, qualname, s_line, code_s_line, e_line, sig in candidate_rows:
        if _is_hard_excluded_path(filepath, hard_excludes):
            continue
        q_low = qualname.lower()
        leaf_low = q_low.rsplit(".", 1)[-1]
        f_low = filepath.lower()
        s_low = sig.lower()
        score = 0
        if f_low in exact_module_files:
            score += 40 if kind in ("class", "function", "method") else 10
        for mod_slash, qual_pair, sym_leaf in dotted_specs:
            if leaf_low == sym_leaf and f_low in {
                f"{mod_slash}.py",
                f"{mod_slash}/__init__.py",
                f"src/{mod_slash}.py",
                f"src/{mod_slash}/__init__.py",
                f"lib/{mod_slash}.py",
                f"lib/{mod_slash}/__init__.py",
            }:
                score += 68
            elif leaf_low == sym_leaf and mod_slash in f_low:
                score += 48
            elif q_low == qual_pair:
                score += 36
            elif leaf_low == sym_leaf:
                score += 14
        for t in terms:
            if q_low == t or leaf_low == t:
                score += 20
            elif t in q_low:
                score += 12
            elif t in s_low or t in f_low:
                score += 10
        for st in sub_terms:
            if st in q_low:
                score += 4
            elif st in s_low:
                score += 2
        if ruled_out_terms and f_low not in exact_module_files and any(
            ro in f_low or leaf_low == ro for ro in ruled_out_terms
        ):
            score -= 18
        if score <= 0:
            continue
        if f_low.startswith("docs_src/") and not q_wants_docs:
            score -= 18
        if is_ov:
            score -= 8
        entry = _format_span_label(filepath, s_line, int(code_s_line), e_line, qualname, sig)
        if is_test:
            scored_tst.append((score, entry))
        else:
            scored_src.append((score, int(is_ov), filepath, s_line, e_line, qualname, entry))

    scored_src.sort(key=lambda x: (-x[0], x[1], exact_mod_order.get(x[2].lower(), 999), x[2], x[3]))
    scored_tst.sort(key=lambda x: (-x[0], x[1]))
    if not q_wants_docs and any(not x[2].startswith("docs_src/") for x in scored_src[:6]):
        filtered_src: list[tuple[int, int, str, int, int, str, str]] = []
        docs_kept = 0
        for item in scored_src:
            if item[2].startswith("docs_src/"):
                if docs_kept >= 2:
                    continue
                docs_kept += 1
            filtered_src.append(item)
        scored_src = filtered_src

    # Per-file diversity cap (`BUG-SW-99` + `BUG-SW-139`) so a single large module cannot monopolize all 14 `source_matches` slots
    distinct_top_files = len({x[2] for x in scored_src[:30]})
    if distinct_top_files >= 2:
        diverse_head: list[tuple[int, int, str, int, int, str, str]] = []
        overflow_tail: list[tuple[int, int, str, int, int, str, str]] = []
        per_file_cnt: Counter[str] = Counter()
        per_file_cap = 3 if len(exact_module_files) >= 3 else 4
        for item in scored_src:
            if per_file_cnt[item[2]] < per_file_cap:
                per_file_cnt[item[2]] += 1
                diverse_head.append(item)
            else:
                overflow_tail.append(item)
        scored_src = diverse_head + overflow_tail

    # Deduplicate already-shown `auto_peek` windows by interval containment (`BUG-SW-37`), refreshing after compaction (`>=85s`, `BUG-SW-138`)
    started_qb_row = conn.execute("SELECT value FROM meta WHERE key='task_started_at'").fetchone()
    elapsed_qb_s = (time.time() - float(started_qb_row[0])) if started_qb_row else 0.0
    seen_row = conn.execute("SELECT value FROM meta WHERE key='seen_auto_peeks'").fetchone()
    seen_peeks: list[str] = json.loads(seen_row[0]) if seen_row else []
    already_shown: list[str] = []

    def _is_already_peeked(fp_chk: str, s_chk: int, e_chk: int) -> bool:
        if elapsed_qb_s >= 85.0:
            return False
        for sp in seen_peeks:
            m_sp = re.match(r"^(.*):(\d+)-(\d+)$", sp)
            if (
                m_sp
                and m_sp.group(1) == fp_chk
                and s_chk >= int(m_sp.group(2))
                and e_chk <= int(m_sp.group(3))
            ):
                return True
        return False

    src_cap = 14 if max_peek_chars > 1600 else (8 if max_peek_chars > 0 else 5)
    tst_cap = 8 if max_peek_chars > 1600 else (4 if max_peek_chars > 0 else 3)
    cal_cap = 8 if max_peek_chars > 1600 else 4
    top_entries = [x[6] for x in scored_src[:src_cap]]

    peek_windows: list[list[object]] = []
    top_leaf_names: list[str] = []
    allow_docs_src_peek = (
        "docs_src" in active_q_low
        or "tutorial" in active_q_low
        or (bool(scored_src) and all(x[2].startswith("docs_src/") for x in scored_src[:2]))
    )
    for _sc, is_ov, fp, sl, el, qn, _ent in scored_src[:10]:
        leaf = qn.rsplit(".", 1)[-1]
        if leaf not in top_leaf_names and len(top_leaf_names) < 4:
            top_leaf_names.append(leaf)
        if is_ov or (fp.startswith("docs_src/") and not allow_docs_src_peek):
            continue
        cand_key = f"{fp}:{sl}-{el}"
        if _is_already_peeked(fp, sl, el):
            if cand_key not in already_shown:
                already_shown.append(cand_key)
            continue
        merged = False
        for win in peek_windows:
            w_fp, w_sl, w_el = str(win[0]), int(win[1]), int(win[2])
            if w_fp == fp and sl <= w_el + 25 and el >= w_sl - 25 and (max(w_el, el) - min(w_sl, sl)) <= 65:
                win[1] = min(w_sl, sl)
                win[2] = max(w_el, el)
                merged = True
                break
        if not merged and len(peek_windows) < 3:
            peek_windows.append([fp, sl, el])

    ppr_limit = 5 if max_peek_chars > 0 else 2
    ppr_bridges = compute_ppr_bridges(
        conn,
        top_leaf_names,
        set(top_entries),
        alpha=0.15,
        limit=(ppr_limit + 6) if hard_excludes else ppr_limit,
    )
    if hard_excludes:
        ppr_bridges = [
            b for b in ppr_bridges if not _is_hard_excluded_path(span_key_filepath(_strip_span_key(b)), hard_excludes)
        ][:ppr_limit]
    if ppr_bridges and peek_windows and max_peek_chars > 1600:
        p0_span = _strip_span_key(ppr_bridges[0])
        p0_fp = span_key_filepath(p0_span)
        if p0_fp and all(str(w[0]) != p0_fp for w in peek_windows):
            m_ppr = re.match(r"^.*:(\d+)-(\d+)$", p0_span)
            if m_ppr:
                p_sl, p_el = int(m_ppr.group(1)), int(m_ppr.group(2))
                if not _is_already_peeked(p0_fp, p_sl, p_el):
                    if len(peek_windows) < 3:
                        peek_windows.append([p0_fp, p_sl, p_el])
                    elif len({str(w[0]) for w in peek_windows}) == 1:
                        peek_windows[-1] = [p0_fp, p_sl, p_el]

    auto_peek: dict[str, str] = {}
    used_chars = 0
    if max_peek_chars > 0:
        for win in peek_windows:
            fp, sl, el = str(win[0]), int(win[1]), int(win[2])
            key = f"{fp}:{sl}-{el}"
            snippet = read_span(repo_root, fp, max(1, sl - 2), el + 2, max_lines=85, max_line_chars=185, fold_docstrings=True)
            if snippet and (used_chars + len(snippet) <= max_peek_chars or not auto_peek):
                cap = max_peek_chars - used_chars if auto_peek else max_peek_chars
                emitted = snippet[:cap]
                auto_peek[key] = emitted
                used_chars += len(emitted)
                seen_k = _emitted_span_key(fp, snippet, emitted, sl, el)
                if seen_k and seen_k not in seen_peeks:
                    seen_peeks.append(seen_k)
    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('seen_auto_peeks', ?)", (json.dumps(seen_peeks),))
    prev_tf_row = conn.execute("SELECT value FROM meta WHERE key='init_test_files'").fetchone()
    init_tfs: list[str] = json.loads(prev_tf_row[0]) if prev_tf_row else []
    for _tsc, tent in scored_tst[:6]:
        tf_rel = span_key_filepath(_strip_span_key(tent))
        if tf_rel.endswith(".py") and tf_rel not in init_tfs and len(init_tfs) < 6:
            init_tfs.append(tf_rel)
    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('init_test_files', ?)", (json.dumps(init_tfs),))
    conn.commit()

    callers: list[str] = []
    if top_leaf_names:
        ph = ",".join("?" for _ in top_leaf_names)
        c_rows = conn.execute(
            f"""
            SELECT caller_file, caller_qual, caller_line, callee_name
            FROM calls
            WHERE callee_name IN ({ph})
            ORDER BY
                CASE
                    WHEN caller_file LIKE 'tests/%' OR caller_file LIKE '%/tests/%' OR caller_file LIKE 'test_%' THEN 2
                    WHEN caller_file LIKE 'docs_src/%' THEN 1
                    ELSE 0
                END ASC,
                caller_file ASC,
                caller_line ASC
            LIMIT 48
            """,
            top_leaf_names,
        ).fetchall()
        per_callee_cap = max(2, (cal_cap + 1) // 2)
        per_callee_seen: Counter[str] = Counter()
        overflow_callers: list[str] = []
        for cf, cq, cl, cn in c_rows:
            if _is_hard_excluded_path(cf, hard_excludes):
                continue
            fmt_c = f"{cf}:{cl} in {cq} -> calls {cn}()"
            if per_callee_seen[cn] < per_callee_cap and len(callers) < cal_cap:
                per_callee_seen[cn] += 1
                callers.append(fmt_c)
            else:
                overflow_callers.append(fmt_c)
        for oc in overflow_callers:
            if len(callers) >= cal_cap:
                break
            callers.append(oc)

    phrase_items = [it for it in (raw_items or []) if (" " in it.strip() or "(" in it or "/" in it) and len(it.strip()) >= 4]
    grep_pats = phrase_items if phrase_items else (raw_terms[:4] if len(top_entries) < 3 else [])
    lit_limit = 10 if max_peek_chars > 1600 else 5
    literal_hits = (
        fast_literal_grep(repo_root, grep_pats, limit=(lit_limit * 3) if hard_excludes else lit_limit)
        if grep_pats
        else []
    )
    def _literal_hit_fp_line(lh: str) -> tuple[str, int | None]:
        m_lh = re.match(r"^(.*?):(\d+):(?: |$)", lh)
        if m_lh:
            return m_lh.group(1).strip(), int(m_lh.group(2))
        return span_key_filepath(lh), None

    if hard_excludes and literal_hits:
        literal_hits = [
            lh for lh in literal_hits if not _is_hard_excluded_path(_literal_hit_fp_line(lh)[0], hard_excludes)
        ][:lit_limit]
    # BUG-SW-165: Polyglot Turn-1 `auto_peek` fallback when repository has zero `.py` AST matches (e.g. TypeScript/JS/Go/Rust repos)
    added_fallback = False
    if not auto_peek and not already_shown and max_peek_chars > 0 and literal_hits:
        allow_test_fallback = "test" in active_q_low
        for lh in literal_hits:
            if len(auto_peek) >= 3:
                break
            fp_lh, ln_lh = _literal_hit_fp_line(lh)
            if fp_lh and ln_lh is not None:
                if (
                    fp_lh.lower().endswith((".md", ".markdown", ".rst", ".txt"))
                    or _is_secondary_sweep_entry(fp_lh)
                    or (_is_test_filepath(fp_lh) and not allow_test_fallback)
                ):
                    continue
                sl_lh, el_lh = max(1, ln_lh - 15), ln_lh + 20
                if _is_already_peeked(fp_lh, sl_lh, el_lh):
                    continue
                key_lh = f"{fp_lh}:{sl_lh}-{el_lh}"
                if key_lh not in auto_peek:
                    snip_lh = read_span(repo_root, fp_lh, sl_lh, el_lh, max_lines=40, max_line_chars=185, fold_docstrings=False)
                    if snip_lh and (used_chars + len(snip_lh) <= max_peek_chars or not auto_peek):
                        cap_lh = max_peek_chars - used_chars if auto_peek else max_peek_chars
                        emitted_lh = snip_lh[:cap_lh]
                        auto_peek[key_lh] = emitted_lh
                        used_chars += len(emitted_lh)
                        seen_lh = _emitted_span_key(fp_lh, snip_lh, emitted_lh, sl_lh, el_lh)
                        if seen_lh and seen_lh not in seen_peeks:
                            seen_peeks.append(seen_lh)
                            added_fallback = True
    if added_fallback:
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('seen_auto_peeks', ?)", (json.dumps(seen_peeks),))
        conn.commit()

    peeked_rels = (
        [f"{w[0]}:{w[1]}-{w[2]}" for w in peek_windows]
        + [f"{x[2]}:{x[3]}-{x[4]}" for x in scored_src[:10]]
        + [
            f"{fp_m}:{ln_m}" if ln_m is not None else fp_m
            for fp_m, ln_m in (_literal_hit_fp_line(m) for m in literal_hits[:2])
            if fp_m
        ]
    )
    if hard_excludes:
        peeked_rels = [
            pr for pr in peeked_rels if not _is_hard_excluded_path(span_key_filepath(pr), hard_excludes)
        ]
    global _jit_playbook_extractor
    if _jit_playbook_extractor is None:
        from symwal.audit.jit_playbook import extract_jit_ast_playbook as _default_jit_extractor

        _jit_playbook_extractor = _default_jit_extractor
    jit_pb = extract_jit_ast_playbook(repo_root, peeked_rels)
    raw_silent_targets = jit_pb.pop("_silent_submodule_targets", None) or []
    silent_targets = (
        [
            st
            for st in raw_silent_targets
            if not (isinstance(st, (list, tuple)) and st and _is_hard_excluded_path(str(st[0]), hard_excludes))
        ]
        if hard_excludes
        else list(raw_silent_targets)
    )
    critical_silent_msg = jit_pb.pop("CRITICAL_SILENT_IMPORT_ROOT_CAUSE", None)
    jit_pb, critical_silent_msg = _filter_jit_playbook_hard_excludes(
        jit_pb, hard_excludes, list(raw_silent_targets), silent_targets, critical_silent_msg
    )
    added_silent = False
    if max_peek_chars > 0 and silent_targets:
        for s_rel, s_lno in silent_targets[:2]:
            silent_spans: list[tuple[int, int, int, bool]] = [(1, 25, 25, True)]
            if isinstance(s_lno, int) and s_lno > 25:
                silent_spans.append((max(1, s_lno - 6), s_lno + 6, 15, False))
            for sp_s, sp_e, sp_ml, sp_fold in silent_spans:
                remaining = max_peek_chars - used_chars
                if remaining <= 0:
                    break
                sp_key = f"{s_rel}:{sp_s}-{sp_e}"
                if sp_key in auto_peek:
                    continue
                if _is_already_peeked(s_rel, sp_s, sp_e):
                    if sp_key not in already_shown:
                        already_shown.append(sp_key)
                    continue
                snip_s = read_span(repo_root, s_rel, sp_s, sp_e, max_lines=sp_ml, max_line_chars=185, fold_docstrings=sp_fold)
                if not snip_s:
                    continue
                emitted_s = snip_s[: min(900, remaining)]
                auto_peek[sp_key] = emitted_s
                used_chars += len(emitted_s)
                seen_s = _emitted_span_key(s_rel, snip_s, emitted_s, sp_s, sp_e)
                if seen_s and seen_s not in seen_peeks:
                    seen_peeks.append(seen_s)
                    added_silent = True
    if added_silent:
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('seen_auto_peeks', ?)", (json.dumps(seen_peeks),))
        conn.commit()
    out_bundle: dict[str, object] = {}
    if critical_silent_msg:
        out_bundle["CRITICAL_SILENT_IMPORT_ROOT_CAUSE"] = critical_silent_msg
    out_bundle.update(
        {
            "source_matches": top_entries,
            "ppr_bridge_symbols": ppr_bridges,
            "inbound_callers": callers,
            "test_matches": [e for _, e in scored_tst[:tst_cap]],
            "literal_grep_matches": literal_hits,
            "auto_peek": auto_peek,
        }
    )
    if already_shown:
        out_bundle["already_shown_in_prior_init"] = already_shown
    if max_peek_chars > 0:
        matched_playbooks = retrieve_skill_playbooks(conn, repo_root, query, context_paths=peeked_rels[:8], limit=2)
        if matched_playbooks:
            out_bundle["matched_skill_playbooks"] = matched_playbooks
    out_bundle.update(jit_pb)
    return out_bundle
