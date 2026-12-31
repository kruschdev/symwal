from __future__ import annotations

import sqlite3
from collections import defaultdict
from typing import Any

from symwal.graph.indexer import _format_span_label
from symwal.text import _SWEEP_SECONDARY_PREFIXES, _is_secondary_sweep_entry, _strip_span_key


def compute_ppr_bridges(
    conn: sqlite3.Connection,
    seed_leaf_names: list[str],
    exclude_entries: set[str],
    alpha: float = 0.20,
    iterations: int = 16,
    limit: int = 6,
) -> list[str]:
    """Graph-based Personalized PageRank (`strategy: ppr`) over bidirectional call edges to surface 2-3 hop bridge symbols."""
    if not seed_leaf_names or limit <= 0:
        return []

    total_calls_cnt = int(conn.execute("SELECT COUNT(*) FROM calls").fetchone()[0])
    if total_calls_cnt > 10_000:
        # BUG-SW-164: Bound PageRank subgraph on large monorepos (>10k edges) so PPR stays <0.05s!
        seed_slice = seed_leaf_names[:8]
        ph_s = ",".join("?" for _ in seed_slice)
        # 1. Reserve seed-definition files FIRST so alphabetical neighbor truncation can never evict the seed
        seed_def_files: list[str] = sorted(
            {
                str(r[0])
                for r in conn.execute(
                    f"SELECT DISTINCT filepath FROM symbols WHERE is_test = 0 AND filepath NOT LIKE 'docs_src/%' "
                    f"AND (qualname IN ({ph_s}) OR substr(qualname, instr(qualname, '.') + 1) IN ({ph_s})) LIMIT 40",
                    (*seed_slice, *seed_slice),
                ).fetchall()
            }
        )
        seed_def_set = set(seed_def_files)
        # 2. Inbound callers of seed symbols
        inbound_files: list[str] = sorted(
            {
                str(r[0])
                for r in conn.execute(
                    f"SELECT DISTINCT caller_file FROM calls WHERE callee_name IN ({ph_s}) AND caller_file NOT LIKE 'docs_src/%' LIMIT 80",
                    seed_slice,
                ).fetchall()
            }
            - seed_def_set
        )
        # 3. Outbound callees called BY seed symbols (expand their defining files)
        out_callees: list[str] = [
            str(r[0])
            for r in conn.execute(
                f"SELECT DISTINCT callee_name FROM calls WHERE caller_file NOT LIKE 'docs_src/%' "
                f"AND (caller_qual IN ({ph_s}) OR substr(caller_qual, instr(caller_qual, '.') + 1) IN ({ph_s})) LIMIT 80",
                (*seed_slice, *seed_slice),
            ).fetchall()
            if r[0]
        ]
        outbound_files: list[str] = []
        if out_callees:
            ph_oc = ",".join("?" for _ in out_callees)
            already_seen = seed_def_set | set(inbound_files)
            outbound_files = sorted(
                {
                    str(r[0])
                    for r in conn.execute(
                        f"SELECT DISTINCT filepath FROM symbols WHERE is_test = 0 AND filepath NOT LIKE 'docs_src/%' "
                        f"AND (qualname IN ({ph_oc}) OR substr(qualname, instr(qualname, '.') + 1) IN ({ph_oc})) LIMIT 60",
                        (*out_callees, *out_callees),
                    ).fetchall()
                }
                - already_seen
            )
        sf_list = seed_def_files[:90]
        remaining = max(0, 90 - len(sf_list))
        if remaining > 0:
            in_quota = remaining // 2 if outbound_files else remaining
            out_quota = remaining - min(len(inbound_files), in_quota)
            take_out = outbound_files[:out_quota]
            in_extra = remaining - len(take_out)
            take_in = inbound_files[:in_extra]
            sf_list.extend(take_in)
            sf_list.extend(take_out)
        if not sf_list:
            return []
        ph_f = ",".join("?" for _ in sf_list)
        sym_rows = conn.execute(
            f"SELECT filepath, qualname, start_line, code_start_line, end_line, signature FROM symbols "
            f"WHERE is_test = 0 AND is_overload = 0 AND filepath NOT LIKE 'docs_src/%' AND filepath IN ({ph_f})",
            sf_list,
        ).fetchall()
        raw_call_rows = conn.execute(
            f"SELECT caller_file, caller_qual, caller_line, callee_name FROM calls "
            f"WHERE caller_file NOT LIKE 'docs_src/%' AND (caller_file IN ({ph_f}) OR callee_name IN ({ph_s})) LIMIT 12000",
            (*sf_list, *seed_slice),
        ).fetchall()
    else:
        sym_rows = conn.execute(
            "SELECT filepath, qualname, start_line, code_start_line, end_line, signature FROM symbols WHERE is_test = 0 AND is_overload = 0 AND filepath NOT LIKE 'docs_src/%'"
        ).fetchall()
        raw_call_rows = (
            conn.execute(
                "SELECT caller_file, caller_qual, caller_line, callee_name FROM calls WHERE caller_file NOT LIKE 'docs_src/%'"
            ).fetchall()
            if sym_rows
            else []
        )
    if not sym_rows:
        return []

    nids: list[str] = []
    raw_meta: list[tuple[str, int, int, int, str, str]] = []
    nid_to_idx: dict[str, int] = {}
    leaf_to_nodes: dict[str, list[int]] = defaultdict(list)
    qual_to_nodes: dict[str, list[int]] = defaultdict(list)
    for fp, qn, sl, csl, el, sig in sym_rows:
        sl_i = int(sl)
        nid = f"{fp}::{qn}:{sl_i}"
        idx = nid_to_idx.get(nid)
        if idx is None:
            idx = len(nids)
            nid_to_idx[nid] = idx
            nids.append(nid)
            raw_meta.append((fp, sl_i, int(csl), int(el), qn, sig))
        else:
            raw_meta[idx] = (fp, sl_i, int(csl), int(el), qn, sig)
        leaf = qn.rsplit(".", 1)[-1]
        leaf_to_nodes[leaf].append(idx)
        qual_to_nodes[f"{fp}::{qn}"].append(idx)

    n_nodes = len(nids)
    adj_sets: list[set[int]] = [set() for _ in range(n_nodes)]
    for caller_file, caller_qual, _ln, callee_name in raw_call_rows:
        src_ids = qual_to_nodes.get(f"{caller_file}::{caller_qual}")
        if not src_ids:
            continue
        targets = leaf_to_nodes.get(callee_name)
        if not targets or len(targets) > 12:
            continue
        for src_id in src_ids:
            src_adj = adj_sets[src_id]
            for dst_id in targets:
                if dst_id != src_id:
                    src_adj.add(dst_id)
                    adj_sets[dst_id].add(src_id)

    seeds: list[int] = []
    seed_set: set[int] = set()
    for s_leaf in seed_leaf_names:
        for idx in leaf_to_nodes.get(s_leaf, ()):
            if idx not in seed_set:
                seed_set.add(idx)
                seeds.append(idx)
    if not seeds:
        return []

    adj_tuples: list[tuple[int, ...]] = [tuple(s) for s in adj_sets]
    damping = 1.0 - alpha
    inv_deg: list[float] = [damping / len(t) if t else damping for t in adj_tuples]
    seed_weight = 1.0 / len(seeds)
    teleport = alpha * seed_weight

    scores: list[float] = [0.0] * n_nodes
    reachable: list[bool] = [False] * n_nodes
    active: list[int] = []
    for idx in seeds:
        scores[idx] = seed_weight
        reachable[idx] = True
        active.append(idx)

    for _ in range(iterations):
        nxt: list[float] = [0.0] * n_nodes
        for idx in seeds:
            nxt[idx] = teleport
        new_active: list[int] = []
        for idx in active:
            val = scores[idx]
            nbrs = adj_tuples[idx]
            if not nbrs:
                nxt[idx] += damping * val
                continue
            share = val * inv_deg[idx]
            for nb in nbrs:
                nxt[nb] += share
                if not reachable[nb]:
                    reachable[nb] = True
                    new_active.append(nb)
        if new_active:
            active.extend(new_active)
        scores = nxt

    ranked = sorted(
        ((scores[idx], nids[idx], idx) for idx in active if idx not in seed_set),
        key=lambda x: (-x[0], x[1]),
    )
    out: list[str] = []
    for _sc, _nid, idx in ranked:
        fp, sl_i, csl_i, el_i, qn, sig = raw_meta[idx]
        label = _format_span_label(fp, sl_i, csl_i, el_i, qn, sig)
        if label not in exclude_entries:
            out.append(label)
            if len(out) >= limit:
                break
    return out


def _shadow_repo_meta_temp(
    repo_conn: sqlite3.Connection,
    *,
    extra_meta: dict[str, str] | None = None,
) -> None:
    """Shadow `main.meta` with a connection-local `temp.meta` so per-model/session keys never race across Chairs."""
    was_in_tx = repo_conn.in_transaction
    repo_conn.execute("CREATE TEMP TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
    repo_conn.execute("DELETE FROM temp.meta")
    repo_conn.execute(
        """
        INSERT INTO temp.meta(key, value)
        SELECT key, value FROM main.meta
        WHERE key IN ('fts5_enabled', 'schema_v7', 'schema_v8', 'index_format_v', 'repo_root')
           OR key LIKE 'last_good_py:%'
        """
    )
    if extra_meta:
        repo_conn.executemany(
            "INSERT OR REPLACE INTO temp.meta(key, value) VALUES (?, ?)",
            [(str(k), str(v)) for k, v in extra_meta.items()],
        )
    if not was_in_tx:
        repo_conn.commit()


def _prioritize_sweep_production_bundle(
    repo_conn: sqlite3.Connection, bundle: dict[str, Any], raw_items: list[str]
) -> None:
    """For sweep:* sessions, sort production source matches/bridges ahead of benchmark/doc noise without hiding explicit queries."""
    sec_clauses = " ".join("AND s.filepath NOT LIKE ?" for _ in _SWEEP_SECONDARY_PREFIXES)
    sec_params = [f"{pref}%" for pref in _SWEEP_SECONDARY_PREFIXES]
    call_counts_cache: dict[str, int] | None = None

    def _get_prod_candidates(limit_rows: int = 2000) -> tuple[list[tuple[Any, ...]], dict[str, int]]:
        nonlocal call_counts_cache
        if call_counts_cache is None:
            call_counts_cache = {
                str(r[0]): int(r[1])
                for r in repo_conn.execute("SELECT callee_name, COUNT(*) FROM calls GROUP BY callee_name").fetchall()
            }
        rows = repo_conn.execute(
            f"""
            SELECT s.filepath, s.start_line, s.code_start_line, s.end_line, s.qualname, s.signature, s.tokens, s.kind
            FROM symbols s
            WHERE s.is_test = 0
              AND s.kind IN ('function', 'method', 'class')
              {sec_clauses}
            ORDER BY s.id ASC
            LIMIT ?
            """,
            (*sec_params, limit_rows),
        ).fetchall()
        return rows, call_counts_cache

    src_matches = bundle.get("source_matches")
    if isinstance(src_matches, list):
        primary_src = [e for e in src_matches if not _is_secondary_sweep_entry(e)]
        secondary_src = [e for e in src_matches if _is_secondary_sweep_entry(e)]
        if (not src_matches or secondary_src) and len(primary_src) < 4:
            existing_keys = {_strip_span_key(e) for e in primary_src}
            low_toks = [t.lower().strip("`'\"(),.:;") for t in raw_items if len(t.strip("`'\"(),.:;")) >= 3]
            rows, call_counts = _get_prod_candidates(2000)
            scored: list[tuple[int, int, int, str]] = []
            for fp, sl, csl, el, qn, sig, toks, kind in rows:
                span_key = f"{fp}:{sl}-{el}"
                if span_key in existing_keys:
                    continue
                leaf = str(qn).rsplit(".", 1)[-1]
                in_deg = call_counts.get(leaf, 0)
                hay = f"{fp} {qn} {toks}".lower()
                tok_hits = sum(1 for t in low_toks if t in hay)
                kind_rank = 1 if kind in ("function", "method", "class") else 0
                label = _format_span_label(fp, int(sl), int(csl or sl), int(el), qn, sig)
                scored.append((tok_hits, in_deg, kind_rank, label))
            scored.sort(key=lambda item: (-item[0], -item[1], -item[2]))
            backfill = [item[3] for item in scored[: max(0, 4 - len(primary_src))]]
            primary_src.extend(backfill)
        bundle["source_matches"] = (primary_src + secondary_src)[: max(len(src_matches), 14)]

    ppr_bridges = bundle.get("ppr_bridge_symbols")
    if isinstance(ppr_bridges, list):
        primary_ppr = [e for e in ppr_bridges if not _is_secondary_sweep_entry(e)]
        secondary_ppr = [e for e in ppr_bridges if _is_secondary_sweep_entry(e)]
        if not ppr_bridges or secondary_ppr:
            if len(primary_ppr) < 3:
                existing_ppr = {_strip_span_key(e) for e in (*primary_ppr, *(bundle.get("source_matches") or []))}
                rows, call_counts = _get_prod_candidates(2000)
                scored_ppr: list[tuple[int, int, str, str]] = []
                for fp, sl, csl, el, qn, sig, _toks, kind in rows:
                    span_key = f"{fp}:{sl}-{el}"
                    if span_key in existing_ppr:
                        continue
                    leaf = str(qn).rsplit(".", 1)[-1]
                    in_deg = call_counts.get(leaf, 0)
                    kind_rank = 1 if kind in ("function", "method", "class") else 0
                    label = _format_span_label(fp, int(sl), int(csl or sl), int(el), qn, sig)
                    scored_ppr.append((in_deg, kind_rank, span_key, label))
                scored_ppr.sort(key=lambda item: (-item[0], -item[1]))
                for _in_deg, _kr, span_key, label in scored_ppr:
                    if span_key in existing_ppr:
                        continue
                    existing_ppr.add(span_key)
                    primary_ppr.append(label)
                    if len(primary_ppr) >= 4:
                        break
            if primary_ppr:
                bundle["ppr_bridge_symbols"] = primary_ppr[: max(len(ppr_bridges), 5)]
