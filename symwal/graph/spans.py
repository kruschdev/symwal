from __future__ import annotations

import ast
import hashlib
import os
import re
import stat
import time
from pathlib import Path

from symwal.config import _is_excluded_subdir
from symwal.graph.ast_cache import (
    _DOCSTRING_CACHE_MAX,
    _DOCSTRING_RANGES_CACHE,
    _READ_SPAN_CACHE,
    _READ_SPAN_CACHE_MAX,
    _WHOLE_SIG_CACHE_MAX,
    _WHOLE_SIG_CANDIDATES_CACHE,
    _CachedAstProxy,
    _lru_put,
    _repo_jit_cache_get,
    _repo_jit_cache_put,
)
from symwal.graph.indexer import (
    _JS_EXTS,
    _POLYGLOT_TEXT_EXTS,
    _code_start_line,
    _format_args_sig,
)
from symwal.text import (
    _SURR_PREFIX,
    _is_secondary_sweep_entry,
    _is_test_filepath,
    _split_physical_lines,
    decode_sqlite_safe_text,
    sqlite_safe_text,
)

_cached_ast = _CachedAstProxy()
_ISO_LOCALE_DIR_RE = re.compile(r"[a-z]{2}(?:-[a-z]{2,4})?", re.IGNORECASE)


def _iter_scope_defs(tree: ast.AST) -> list[ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef]:
    """Statement-block DFS returning all FunctionDef/AsyncFunctionDef/ClassDef nodes without walking expressions."""
    scope_types = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    defs: list[ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef] = []
    stack: list[ast.AST] = [tree]
    while stack:
        cur = stack.pop()
        for attr in ("body", "orelse", "handlers", "finalbody", "cases"):
            children = getattr(cur, attr, None)
            if not children:
                continue
            for child in children:
                if isinstance(child, scope_types):
                    defs.append(child)
                if (
                    hasattr(child, "body")
                    or hasattr(child, "orelse")
                    or hasattr(child, "handlers")
                    or hasattr(child, "finalbody")
                    or hasattr(child, "cases")
                ):
                    stack.append(child)
    return defs


def _extract_large_docstring_ranges_from_tree(
    tree: ast.AST, min_doc_lines: int = 12
) -> list[tuple[int, int, int]]:
    ranges: list[tuple[int, int, int]] = []
    for node in _iter_scope_defs(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for sub in ast.walk(node.args):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    ds = int(getattr(sub, "lineno", 0))
                    de = int(getattr(sub, "end_lineno", ds))
                    if (de - ds) >= 6:
                        ranges.append((ds, de, 1))
        if node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                ds = int(getattr(first, "lineno", 0))
                de = int(getattr(first, "end_lineno", ds))
                if (de - ds) >= min_doc_lines:
                    ranges.append((ds, de, 2))
    ranges.sort()
    return ranges


def _extract_whole_sig_candidates_from_tree(tree: ast.AST) -> list[tuple[int, int, str]]:
    """Extract `(lineno, code_start_line, args_sig)` for functions with `>= 45`-line signatures/docstrings."""
    candidates: list[tuple[int, int, str]] = []
    for sp_n in _iter_scope_defs(tree):
        if isinstance(sp_n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            csl_n = _code_start_line(sp_n)
            if (csl_n - sp_n.lineno) >= 45:
                candidates.append((int(sp_n.lineno), int(csl_n), _format_args_sig(sp_n)))
    candidates.sort()
    return candidates


def _lookup_cached_docstring_ranges(eff_digest: bytes, min_lines_i: int) -> list[tuple[int, int, int]] | None:
    key = (eff_digest, min_lines_i)
    hit = _DOCSTRING_RANGES_CACHE.get(key)
    if hit is not None:
        _DOCSTRING_RANGES_CACHE.move_to_end(key)
        return list(hit)
    disk_key = f"doc:{eff_digest.hex()}:{min_lines_i}"
    disk_hit = _repo_jit_cache_get(disk_key)
    if isinstance(disk_hit, list):
        res = [(int(r[0]), int(r[1]), int(r[2])) for r in disk_hit if isinstance(r, list) and len(r) == 3]
        _lru_put(_DOCSTRING_RANGES_CACHE, key, res, max_size=_DOCSTRING_CACHE_MAX)
        return list(res)
    return None


def _lookup_cached_whole_sig_candidates(eff_digest: bytes) -> list[tuple[int, int, str]] | None:
    hit = _WHOLE_SIG_CANDIDATES_CACHE.get(eff_digest)
    if hit is not None:
        _WHOLE_SIG_CANDIDATES_CACHE.move_to_end(eff_digest)
        return list(hit)
    disk_key = f"sig:{eff_digest.hex()}"
    disk_hit = _repo_jit_cache_get(disk_key)
    if isinstance(disk_hit, list):
        res = [
            (int(r[0]), int(r[1]), str(r[2]))
            for r in disk_hit
            if isinstance(r, list) and len(r) == 3
        ]
        _lru_put(_WHOLE_SIG_CANDIDATES_CACHE, eff_digest, res, max_size=_WHOLE_SIG_CACHE_MAX)
        return list(res)
    return None


def _get_cached_docstring_ranges(
    raw_text: str,
    min_doc_lines: int = 12,
    *,
    digest: bytes | None = None,
    parsed_tree: ast.AST | None = None,
) -> list[tuple[int, int, int]]:
    eff_digest = digest or hashlib.blake2b(raw_text.encode("utf-8", errors="replace"), digest_size=16).digest()
    min_lines_i = int(min_doc_lines)
    cached = _lookup_cached_docstring_ranges(eff_digest, min_lines_i)
    if cached is not None:
        return cached
    tree = parsed_tree
    if tree is None:
        try:
            tree = _cached_ast.parse(raw_text)
        except Exception:
            return []
    res = _extract_large_docstring_ranges_from_tree(tree, min_doc_lines=min_lines_i)
    _lru_put(_DOCSTRING_RANGES_CACHE, (eff_digest, min_lines_i), res, max_size=_DOCSTRING_CACHE_MAX)
    _repo_jit_cache_put(
        f"doc:{eff_digest.hex()}:{min_lines_i}",
        "doc",
        [[int(a), int(b), int(c)] for a, b, c in res],
    )
    return list(res)


def _get_cached_whole_sig_candidates(
    raw_text: str,
    *,
    digest: bytes | None = None,
    parsed_tree: ast.AST | None = None,
    rel_clean: str = "<unknown>",
) -> list[tuple[int, int, str]]:
    eff_digest = digest or hashlib.blake2b(raw_text.encode("utf-8", errors="replace"), digest_size=16).digest()
    cached = _lookup_cached_whole_sig_candidates(eff_digest)
    if cached is not None:
        return cached
    tree = parsed_tree
    if tree is None:
        try:
            tree = _cached_ast.parse(raw_text, filename=rel_clean)
        except Exception:
            return []
    res = _extract_whole_sig_candidates_from_tree(tree)
    _lru_put(_WHOLE_SIG_CANDIDATES_CACHE, eff_digest, res, max_size=_WHOLE_SIG_CACHE_MAX)
    _repo_jit_cache_put(
        f"sig:{eff_digest.hex()}",
        "sig",
        [[int(a), int(b), str(c)] for a, b, c in res],
    )
    return list(res)


def _find_large_docstring_ranges(raw_text: str, min_doc_lines: int = 12) -> list[tuple[int, int, int]]:
    """Locate giant `Doc(\"\"\"...\"\"\")` signature strings and function/class docstrings (`ARCH-SW-21`, `BUG-SW-25`)."""
    return _get_cached_docstring_ranges(raw_text, min_doc_lines=min_doc_lines)


def _resolve_repo_rel(root_resolved: Path, rel_path: str) -> tuple[str, Path] | None:
    rel_clean = rel_path.strip()
    if not rel_clean or "\x00" in rel_clean or Path(rel_clean).is_absolute():
        return None
    try:
        if rel_clean.startswith(_SURR_PREFIX):
            decoded = decode_sqlite_safe_text(rel_clean)
            if decoded != rel_clean:
                if not decoded or "\x00" in decoded or Path(decoded).is_absolute():
                    return None
                dec_target = (root_resolved / decoded).resolve()
                if not dec_target.is_relative_to(root_resolved):
                    return None
                if dec_target.exists():
                    return decoded, dec_target
        target = (root_resolved / rel_clean).resolve()
        if not target.is_relative_to(root_resolved):
            return None
        return rel_clean, target
    except (OSError, ValueError):
        return None


def read_span(
    repo_root: Path,
    rel_path: str,
    s_ln: int,
    e_ln: int,
    max_lines: int = 95,
    max_line_chars: int = 190,
    fold_docstrings: bool = True,
) -> str:
    try:
        root_resolved = Path(repo_root).resolve()
    except (OSError, ValueError):
        return ""
    resolved = _resolve_repo_rel(root_resolved, rel_path)
    if resolved is None:
        return ""
    rel_clean, target = resolved
    try:
        if not target.is_file():
            return ""
        raw_bytes = target.read_bytes()
    except (OSError, ValueError):
        return ""

    is_foldable_py = bool(fold_docstrings and rel_clean.endswith(".py"))
    digest: bytes | None = None
    span_cache_key: tuple[bytes, str, int, int, int, int] | None = None
    span_disk_key: str | None = None
    if is_foldable_py:
        digest = hashlib.blake2b(raw_bytes, digest_size=16).digest()
        s_i, e_i, ml_i, mc_i = int(s_ln), int(e_ln), int(max_lines), int(max_line_chars)
        span_cache_key = (digest, rel_clean, s_i, e_i, ml_i, mc_i)
        hit = _READ_SPAN_CACHE.get(span_cache_key)
        if hit is not None:
            _READ_SPAN_CACHE.move_to_end(span_cache_key)
            return hit
        rel_hash = hashlib.blake2b(os.fsencode(rel_clean), digest_size=6).hexdigest()
        span_disk_key = f"span:{digest.hex()}:{rel_hash}:{s_i}:{e_i}:{ml_i}:{mc_i}"
        disk_hit = _repo_jit_cache_get(span_disk_key)
        if isinstance(disk_hit, str):
            _lru_put(_READ_SPAN_CACHE, span_cache_key, disk_hit, max_size=_READ_SPAN_CACHE_MAX)
            return disk_hit

    raw_text = raw_bytes.decode("utf-8", errors="replace")
    lines = _split_physical_lines(raw_text)
    if not lines:
        return ""
    past_eof = s_ln > len(lines)
    if past_eof:
        s_ln = max(1, len(lines) - 25)
        e_ln = len(lines)
    s_ln = max(1, s_ln)
    eff_end = min(len(lines), max(s_ln, e_ln))

    elide_map: dict[int, tuple[int, str]] = {}
    if is_foldable_py and (eff_end - s_ln) >= 20:
        whole_sig_spans: list[tuple[int, int]] = []
        eff_digest = digest or hashlib.blake2b(raw_bytes, digest_size=16).digest()
        sig_candidates = _lookup_cached_whole_sig_candidates(eff_digest)
        doc_ranges_opt = _lookup_cached_docstring_ranges(eff_digest, 12)
        if sig_candidates is None or doc_ranges_opt is None:
            try:
                sp_tree: ast.AST | None = _cached_ast.parse(raw_text, filename=rel_clean)
            except Exception:
                sp_tree = None
            if sp_tree is not None:
                if sig_candidates is None:
                    sig_candidates = _get_cached_whole_sig_candidates(
                        raw_text, digest=eff_digest, parsed_tree=sp_tree, rel_clean=rel_clean
                    )
                if doc_ranges_opt is None:
                    doc_ranges_opt = _get_cached_docstring_ranges(
                        raw_text, min_doc_lines=12, digest=eff_digest, parsed_tree=sp_tree
                    )
            else:
                sig_candidates = sig_candidates or []
                doc_ranges_opt = doc_ranges_opt or []
        for fn_lineno, csl_n, args_sig in sig_candidates:
            if s_ln <= fn_lineno + 3 and eff_end >= csl_n:
                wf_s = max(s_ln, fn_lineno + 1)
                wf_e = csl_n - 1
                if wf_e > wf_s:
                    whole_sig_spans.append((wf_s, wf_e))
                    elide_map[wf_s] = (
                        wf_e,
                        f"  ... [signature/docstring lines {wf_s}-{wf_e} folded by SymWAL; signature: {args_sig}; executable body follows at line {csl_n}] ...",
                    )
        doc_ranges = doc_ranges_opt
        for ds, de, head_keep in doc_ranges:
            if any(w_s <= ds and de <= w_e for w_s, w_e in whole_sig_spans):
                continue
            fold_s = ds + head_keep
            fold_e = de - 1
            if fold_e > fold_s and fold_s <= eff_end and fold_e >= s_ln:
                eff_fe = min(eff_end, fold_e)
                elide_map[max(s_ln, fold_s)] = (
                    eff_fe,
                    f"  ... [docstring lines {max(s_ln, fold_s)}-{eff_fe} folded by SymWAL; executable body follows at line {de + 1}] ...",
                )

    out: list[str] = []
    idx = s_ln
    emitted = 0
    last_idx = s_ln
    while idx <= eff_end and emitted < max_lines:
        if idx in elide_map:
            fold_end, fold_msg = elide_map[idx]
            out.append(fold_msg)
            emitted += 1
            last_idx = fold_end
            idx = fold_end + 1
            continue
        raw_ln = lines[idx - 1]
        if len(raw_ln) > max_line_chars:
            raw_ln = raw_ln[: max_line_chars - 3] + "..."
        out.append(f"{idx}: {raw_ln}")
        emitted += 1
        last_idx = idx
        idx += 1

    if past_eof:
        out.append(f"... (clamped to EOF; file has {len(lines)} lines total)")
    elif eff_end > last_idx:
        out.append(f"... (truncated at line {last_idx} of {eff_end}; total file lines={len(lines)})")
    rendered = "\n".join(out)
    if span_cache_key is not None and span_disk_key is not None:
        _lru_put(_READ_SPAN_CACHE, span_cache_key, rendered, max_size=_READ_SPAN_CACHE_MAX)
        _repo_jit_cache_put(span_disk_key, "span", rendered)
    return rendered


def fast_literal_grep(
    repo_root: Path,
    patterns: list[str],
    path_prefix: str = "",
    limit: int = 16,
    *,
    _allow_fallback: bool = True,
) -> list[str]:
    """Zero-subprocess literal/phrase/alternation line search across `.py` & `.md` files (`ARCH-SW-19`, `ARCH-SW-101`)."""
    expanded_pats: list[str] = []
    for raw_p in patterns:
        p = raw_p.strip().replace(r"\|", "|")
        if not p:
            continue
        cands_p = [a.strip() for a in p.split("|")] if "|" in p else [p]
        for a in cands_p:
            if len(a) >= 3 and a not in expanded_pats:
                expanded_pats.append(a)
            hyph_a = re.sub(r"\s+(?=\d)", "-", a)
            if hyph_a != a and len(hyph_a) >= 3 and hyph_a not in expanded_pats:
                expanded_pats.append(hyph_a)
    if not expanded_pats:
        return []
    low_pats = [p.lower() for p in expanded_pats[:16]]
    pref = path_prefix.strip().strip("/")
    raw_prefs = [sp.strip().strip("/") for sp in re.split(r"[|,]", pref) if sp.strip().strip("/") and sp.strip().strip("/") != "."] if pref and pref != "." else [""]
    root_resolved = repo_root.resolve()
    start_dirs: list[tuple[str, Path]] = []
    for rp_item in raw_prefs:
        if rp_item:
            resolved_pref = _resolve_repo_rel(root_resolved, rp_item)
            if resolved_pref is None:
                continue
            rp_clean, sd = resolved_pref
        else:
            rp_clean, sd = "", root_resolved
        if sd.exists():
            start_dirs.append((rp_clean, sd))
    if not start_dirs:
        return []

    # BUG-SW-155 / BUG-SW-157: 4-tier priority (0=package .py, 1=docs_src/*.py, 2=English/root docs & configs, 3=tests/) + multi-prefix alternation (`docs|docs_src`) & docs_src slot reservation!
    buckets: tuple[list[str], list[str], list[str], list[str]] = ([], [], [], [])
    tier_files: tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]] = (
        [],
        [],
        [],
        [],
    )
    seen_scan: set[str] = set()
    root_real_str = str(root_resolved)
    root_prefix = root_real_str + ("" if root_real_str.endswith(os.sep) else os.sep)
    _grep_exts = (
        ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
        ".go", ".rs", ".java", ".kt", ".c", ".cc", ".cpp", ".h", ".hpp",
        ".rb", ".php", ".cs", ".swift", ".md", ".yml", ".yaml", ".toml", ".cfg", ".ini",
    )

    def _tier_for_rel(rel_p: str) -> int:
        if rel_p.startswith("tests/") or "/tests/" in rel_p:
            return 3
        if rel_p.startswith("docs_src/") and rel_p.endswith(".py"):
            return 1
        if rel_p.endswith(".py"):
            return 0
        return 2

    for rp_item, start_dir in start_dirs:
        if start_dir.is_file():
            sd_str = str(start_dir)
            if sd_str not in seen_scan:
                seen_scan.add(sd_str)
                try:
                    rel_f = start_dir.relative_to(root_resolved).as_posix()
                except ValueError:
                    continue
                tier_files[_tier_for_rel(rel_f)].append((rel_f, sd_str))
            continue
        for root_str, dirs, files in os.walk(start_dir, followlinks=False):
            cur_root = Path(root_str)
            rel_dir = "" if root_str == root_real_str else root_str[len(root_prefix):].replace(os.sep, "/")
            if rel_dir == "docs" and not rp_item.startswith("docs/"):
                # Skip translated human-language doc trees (`docs/de`, `docs/es`, `docs/fr`, `docs/pt-BR`, `docs/zh-Hans`, etc.) unless explicitly requested
                dirs[:] = sorted(
                    d
                    for d in dirs
                    if not _is_excluded_subdir(cur_root, d)
                    and not (d.lower() != "en" and _ISO_LOCALE_DIR_RE.fullmatch(d))
                )
            else:
                dirs[:] = sorted(d for d in dirs if not _is_excluded_subdir(cur_root, d))
            for fn in sorted(files):
                if fn.endswith(_grep_exts):
                    fpath_str = os.path.join(root_str, fn)
                    if fpath_str not in seen_scan:
                        seen_scan.add(fpath_str)
                        rel_f = f"{rel_dir}/{fn}" if rel_dir else fn
                        tier_files[_tier_for_rel(rel_f)].append((rel_f, fpath_str))
            if root_str == root_real_str:
                gh_dir = root_resolved / ".github"
                gh_wf_dir = gh_dir / "workflows"
                try:
                    if (
                        not gh_dir.is_symlink()
                        and not gh_wf_dir.is_symlink()
                        and gh_dir.resolve().is_relative_to(root_resolved)
                        and gh_wf_dir.resolve().is_relative_to(root_resolved)
                        and gh_wf_dir.is_dir()
                    ):
                        for wf in sorted(gh_wf_dir.glob("*.y*ml")):
                            wf_str = str(wf)
                            if wf_str not in seen_scan:
                                seen_scan.add(wf_str)
                                tier_files[2].append((f".github/workflows/{wf.name}", wf_str))
                except OSError:
                    pass

    for tier_idx in (0, 1, 2, 3):
        if tier_idx == 2 and len(buckets[0]) + len(buckets[1]) >= limit:
            break
        if tier_idx == 3 and len(buckets[0]) + len(buckets[1]) + len(buckets[2]) >= limit:
            break
        tier_bucket = buckets[tier_idx]
        if len(tier_bucket) >= limit:
            continue
        for rel, fpath_str in tier_files[tier_idx]:
            if len(tier_bucket) >= limit:
                break
            try:
                lst = os.lstat(fpath_str)
                if stat.S_ISLNK(lst.st_mode):
                    real_str = os.path.realpath(fpath_str)
                    if not (real_str == root_real_str or real_str.startswith(root_prefix)):
                        continue
                    st = os.stat(real_str)
                    open_path = real_str
                else:
                    st = lst
                    open_path = fpath_str
                if not stat.S_ISREG(st.st_mode) or st.st_size > 1_200_000:
                    continue
                with open(open_path, "rb") as fh:
                    text = fh.read().decode("utf-8", errors="replace")
            except OSError:
                continue
            t_low = text.lower()
            if not any(lp in t_low for lp in low_pats):
                continue
            safe_rel = sqlite_safe_text(rel)
            for lno, raw_ln in enumerate(_split_physical_lines(text), 1):
                ln_low = raw_ln.lower()
                if any(lp in ln_low for lp in low_pats):
                    snippet = raw_ln.strip()
                    if len(snippet) > 150:
                        snippet = snippet[:147] + "..."
                    tier_bucket.append(f"{safe_rel}:{lno}: {snippet}")
                    if len(tier_bucket) >= limit:
                        break

    if buckets[0] and buckets[1] and len(buckets[0]) + len(buckets[1]) > limit:
        docs_src_slots = min(len(buckets[1]), max(4, limit // 3))
        pkg_slots = max(1, limit - docs_src_slots)
        merged = buckets[0][:pkg_slots] + buckets[1][:docs_src_slots] + buckets[2] + buckets[3]
    else:
        merged = buckets[0] + buckets[1] + buckets[2] + buckets[3]

    # BUG-SW-181: If multi-word prose grep (`"validation errors"`) had 0 literal matches in `docs_src` / subdir,
    # retry with joined/singular identifier stems (`validationerror`, `validation_error`) and repo-wide fallback!
    if not merged and _allow_fallback:
        synth_pats: list[str] = []
        for ep in expanded_pats:
            w_toks = [w.lower() for w in re.findall(r"[A-Za-z0-9]+", ep) if len(w) >= 3]
            if len(w_toks) >= 2:
                stem_toks = [w[:-1] if (len(w) >= 5 and w.endswith("s") and not w.endswith("ss")) else w for w in w_toks]
                for cand_j in ("".join(w_toks), "".join(stem_toks), "_".join(stem_toks), "-".join(w_toks)):
                    if len(cand_j) >= 6 and cand_j not in low_pats and cand_j not in synth_pats:
                        synth_pats.append(cand_j)
        if synth_pats:
            merged = fast_literal_grep(repo_root, synth_pats[:10], path_prefix=path_prefix, limit=limit, _allow_fallback=False)
        if not merged and pref and pref != ".":
            merged = fast_literal_grep(repo_root, expanded_pats + synth_pats[:6], path_prefix="", limit=limit, _allow_fallback=False)

    return merged[:limit]


def _polyglot_literal_grep(
    repo_root: Path,
    patterns: list[str],
    path_prefix: str = "",
    limit: int = 16,
    *,
    max_files: int = 600,
    deadline_s: float = 0.5,
) -> list[str]:
    expanded_pats: list[str] = []
    for raw_p in patterns:
        p = raw_p.strip()
        if not p:
            continue
        if "|" in p:
            for alt in p.split("|"):
                a = alt.strip()
                if len(a) >= 3 and a not in expanded_pats:
                    expanded_pats.append(a)
        elif len(p) >= 3 and p not in expanded_pats:
            expanded_pats.append(p)
    if not expanded_pats:
        return []
    low_pats = [p.lower() for p in expanded_pats[:16]]
    root_resolved = repo_root.resolve()
    pref = path_prefix.strip().strip("/")
    if pref:
        resolved_pref = _resolve_repo_rel(root_resolved, pref)
        if resolved_pref is None:
            return []
        _, start_dir = resolved_pref
    else:
        start_dir = root_resolved
    if not start_dir.exists():
        return []

    file_cap = max(1, int(max_files))
    walk_cap = max(file_cap * 4, 2000)
    deadline = time.monotonic() + max(0.05, float(deadline_s))
    code_exts = (".py", *_JS_EXTS)
    primary_code_files: list[Path] = []
    secondary_code_files: list[Path] = []
    doc_files: list[Path] = []
    _primary_dirs = frozenset({"src", "lib", "pkg", "app", "core", "skills"})
    _secondary_dirs = frozenset({"benchmark", "benchmarks", "examples", "fixtures", "docs", "test", "tests", "__tests__"})

    def _dir_sort_key(dirname: str) -> tuple[int, str]:
        low = dirname.lower()
        if low in _primary_dirs:
            return (0, dirname)
        if low in _secondary_dirs:
            return (2, dirname)
        return (1, dirname)

    if start_dir.is_file():
        if start_dir.name.endswith(_POLYGLOT_TEXT_EXTS):
            primary_code_files.append(start_dir)
    elif start_dir.is_dir():
        for walked_dirs, (root_str, dirs, files) in enumerate(os.walk(start_dir), 1):
            if walked_dirs % 16 == 0 and time.monotonic() >= deadline:
                break
            root_path = Path(root_str)
            dirs[:] = sorted((d for d in dirs if not _is_excluded_subdir(root_path, d)), key=_dir_sort_key)
            for fn in sorted(files):
                fpath = Path(root_str) / fn
                if fn.endswith(code_exts):
                    try:
                        rel_cand = fpath.relative_to(root_resolved).as_posix()
                    except ValueError:
                        rel_cand = fn
                    if _is_secondary_sweep_entry(rel_cand) or _is_test_filepath(rel_cand):
                        secondary_code_files.append(fpath)
                    else:
                        primary_code_files.append(fpath)
                elif fn.endswith(_POLYGLOT_TEXT_EXTS):
                    doc_files.append(fpath)
                if len(primary_code_files) + len(secondary_code_files) + len(doc_files) >= walk_cap:
                    break
            if len(primary_code_files) + len(secondary_code_files) + len(doc_files) >= walk_cap:
                break

    files_to_scan = primary_code_files + secondary_code_files + doc_files
    buckets: tuple[list[str], list[str]] = ([], [])

    for idx, fpath in enumerate(files_to_scan):
        if idx >= file_cap or (idx > 0 and idx % 24 == 0 and time.monotonic() >= deadline):
            break
        try:
            fpath_resolved = fpath.resolve()
            if not fpath_resolved.is_relative_to(root_resolved):
                continue
            if fpath_resolved.stat().st_size > 1_200_000:
                continue
            rel = fpath_resolved.relative_to(root_resolved).as_posix()
            text = fpath_resolved.read_bytes().decode("utf-8", errors="replace")
        except (OSError, ValueError):
            continue
        t_low = text.lower()
        if not any(lp in t_low for lp in low_pats):
            continue
        is_test_file = int(_is_test_filepath(rel))
        safe_rel = sqlite_safe_text(rel)
        for lno, raw_ln in enumerate(_split_physical_lines(text), 1):
            if any(lp in raw_ln.lower() for lp in low_pats):
                snippet = raw_ln.strip()
                if len(snippet) > 150:
                    snippet = snippet[:147] + "..."
                if is_test_file == 0 or len(buckets[1]) < limit:
                    buckets[is_test_file].append(f"{safe_rel}:{lno}: {snippet}")
                if len(buckets[0]) >= limit:
                    return buckets[0][:limit]
    return (buckets[0] + buckets[1])[:limit]
