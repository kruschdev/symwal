from __future__ import annotations

import ast
import hashlib
import os
import re
import stat
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Any

from symwal.audit.baseline import _find_unedited_sibling_variants
from symwal.audit.symtable_checks import (
    _resolve_undefined_import_hint,
    _unresolved_globals_with_scope_lines,
)
from symwal.config import _EXTRA_SKIP_DIRS, SKIP_DIRS, workspace_hash
from symwal.graph.ast_cache import (
    _JIT_FILE_CACHE_MAX,
    _JIT_FILE_SUMMARY_CACHE,
    _CachedAstProxy,
    _lru_put,
    _repo_jit_cache_get,
    _repo_jit_cache_put,
)
from symwal.graph.spans import _get_cached_docstring_ranges
from symwal.text import _resolve_repo_path

_cached_ast = _CachedAstProxy()
_PY_VER = f"{sys.version_info.major}.{sys.version_info.minor}"
_JIT_SCHEMA_V = 2
_PLUG_SCHEMA_V = 2
_PLUG_SCAN_CACHE_MAX = 128
_PLUG_SCAN_CACHE: OrderedDict[str, list[tuple[str, list[tuple[str, str, int]], int]]] = OrderedDict()


def _safe_unparse(node: ast.AST) -> str | None:
    if not hasattr(ast, "unparse"):
        return None
    try:
        return ast.unparse(node).strip()
    except (RecursionError, ValueError):
        return None


_WILDCARD_IMP_BYTES_RE = re.compile(rb"\bimport(?:\s|\\\r?\n)*\*")


def _get_cached_file_jit_summary(
    raw_bytes: bytes, rel: str, *, repo_root: Path | None = None
) -> dict[str, Any] | None:
    has_wildcard_imp = bool(_WILDCARD_IMP_BYTES_RE.search(raw_bytes))
    digest = hashlib.blake2b(raw_bytes, digest_size=16).digest()
    mem_key = (digest, f"py{_PY_VER}:s{_JIT_SCHEMA_V}:{rel}")
    rel_hash = hashlib.blake2b(os.fsencode(rel), digest_size=6).hexdigest()
    disk_key = f"jitf:v1:py{_PY_VER}:s{_JIT_SCHEMA_V}:{digest.hex()}:{rel_hash}"
    if not has_wildcard_imp:
        hit = _JIT_FILE_SUMMARY_CACHE.get(mem_key)
        if hit is not None:
            _JIT_FILE_SUMMARY_CACHE.move_to_end(mem_key)
            return hit
        disk_hit = _repo_jit_cache_get(disk_key)
        if isinstance(disk_hit, dict):
            _lru_put(_JIT_FILE_SUMMARY_CACHE, mem_key, disk_hit, max_size=_JIT_FILE_CACHE_MAX)
            return disk_hit

    src = raw_bytes.decode("utf-8", errors="replace")
    try:
        tree = _cached_ast.parse(src, filename=rel)
    except Exception:
        return None

    doc_ranges = _get_cached_docstring_ranges(src, min_doc_lines=4, digest=digest, parsed_tree=tree)
    has_fastapi_doc = any(hk == 1 for _, _, hk in doc_ranges)
    has_docstrings = bool(has_fastapi_doc or ('"""' in src or "'''" in src))

    top_symbols: list[list[Any]] = []
    if len(src.splitlines()) >= 350 and hasattr(tree, "body"):
        emitted_count = 0
        for top_s in tree.body:
            if isinstance(top_s, (ast.FunctionDef, ast.AsyncFunctionDef)) and not top_s.name.startswith("_"):
                s_l = int(getattr(top_s, "lineno", 1) or 1)
                e_l = int(getattr(top_s, "end_lineno", s_l) or s_l)
                b_s = int(getattr(top_s.body[0], "lineno", s_l) or s_l) if top_s.body else s_l
                if (
                    top_s.body
                    and isinstance(top_s.body[0], ast.Expr)
                    and isinstance(getattr(top_s.body[0], "value", None), ast.Constant)
                    and isinstance(top_s.body[0].value.value, str)
                    and len(top_s.body) >= 2
                ):
                    b_s = int(getattr(top_s.body[1], "lineno", b_s) or b_s)
                top_symbols.append(["fn", f"{top_s.name}:{s_l}-{e_l}(body:{b_s}-{e_l})"])
                emitted_count += 1
            elif isinstance(top_s, ast.ClassDef) and not top_s.name.startswith("_"):
                cs_l = int(getattr(top_s, "lineno", 1) or 1)
                ce_l = int(getattr(top_s, "end_lineno", cs_l) or cs_l)
                methods: list[list[Any]] = []
                if (ce_l - cs_l) >= 150:
                    for m_s in top_s.body:
                        if not isinstance(m_s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            continue
                        if m_s.name.startswith("_") and m_s.name not in ("__init__", "__call__"):
                            continue
                        if any(
                            (isinstance(d, ast.Name) and d.id == "overload")
                            or (isinstance(d, ast.Attribute) and d.attr == "overload")
                            for d in m_s.decorator_list
                        ):
                            continue
                        ms_l = int(getattr(m_s, "lineno", cs_l) or cs_l)
                        me_l = int(getattr(m_s, "end_lineno", ms_l) or ms_l)
                        mb_s = int(getattr(m_s.body[0], "lineno", ms_l) or ms_l) if m_s.body else ms_l
                        if (
                            m_s.body
                            and isinstance(m_s.body[0], ast.Expr)
                            and isinstance(getattr(m_s.body[0], "value", None), ast.Constant)
                            and isinstance(m_s.body[0].value.value, str)
                            and len(m_s.body) >= 2
                        ):
                            mb_s = int(getattr(m_s.body[1], "lineno", mb_s) or mb_s)
                        methods.append(
                            [ms_l, me_l, m_s.name, f"{top_s.name}.{m_s.name}:{ms_l}-{me_l}(body:{mb_s}-{me_l})"]
                        )
                top_symbols.append(["cls", f"class {top_s.name}:{cs_l}-{ce_l}", methods])
                emitted_count += 1 + min(26, len(methods))
            if emitted_count >= 30:
                break

    has_hash_attr = False
    has_choices_ci = False
    has_broad_except = False
    file_templates: list[list[Any]] = []
    file_tuples: list[list[Any]] = []
    seen_file_tpls: set[str] = set()
    try:
        walked_nodes = _cached_ast.walk(tree)
    except RecursionError:
        walked_nodes = ()
    for node in walked_nodes:
        if isinstance(node, ast.Attribute) and node.attr == "_hash":
            has_hash_attr = True
        elif isinstance(node, ast.arg) and node.arg in ("case_sensitive", "choices"):
            has_choices_ci = True
        elif isinstance(node, ast.ExceptHandler) and (
            node.type is None or (isinstance(node.type, ast.Name) and node.type.id in ("Exception", "BaseException"))
        ):
            has_broad_except = True
        elif (
            isinstance(node, ast.Call)
            and hasattr(ast, "unparse")
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Tuple)
            and len(node.args[1].elts) >= 2
        ):
            fn_nm = _safe_unparse(node.func)
            if fn_nm and any(k in fn_nm for k in ("isinstance", "issubclass")):
                tup_s = _safe_unparse(node.args[1])
                if tup_s is not None and len(tup_s) <= 140:
                    lno = int(getattr(node, "lineno", 0) or 0)
                    file_tuples.append([lno, f"{rel}:{lno}: {fn_nm}(..., {tup_s})"])
        elif isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
            exc_fn = _safe_unparse(node.exc.func) or ""
            if node.exc.args:
                arg0 = _safe_unparse(node.exc.args[0])
                if arg0 is not None and ("'" in arg0 or '"' in arg0) and len(arg0) <= 185:
                    lno = int(getattr(node, "lineno", 0) or 0)
                    tpl = f"{rel}:{lno or '?'}: raise {exc_fn}({arg0})"
                    if tpl not in seen_file_tpls:
                        seen_file_tpls.add(tpl)
                        file_templates.append([lno, tpl])
        elif isinstance(node, ast.Assert) and node.msg is not None:
            amsg = _safe_unparse(node.msg)
            if amsg is not None and len(amsg) <= 185:
                lno = int(getattr(node, "lineno", 0) or 0)
                tpl = f"{rel}:{lno or '?'}: assert ..., {amsg}"
                if tpl not in seen_file_tpls:
                    seen_file_tpls.add(tpl)
                    file_templates.append([lno, tpl])

    class_self_refs: list[list[Any]] = []
    if hasattr(tree, "body"):
        for top_n in tree.body:
            if not isinstance(top_n, ast.ClassDef):
                continue
            cls_methods = [m_n for m_n in top_n.body if isinstance(m_n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            if len(cls_methods) < 2:
                continue
            method_names = {m_n.name for m_n in cls_methods}
            m_records: list[list[Any]] = []
            for m_n in cls_methods:
                s_l = int(getattr(m_n, "lineno", 0) or 0)
                e_l = int(getattr(m_n, "end_lineno", s_l) or s_l)
                refs = sorted(
                    {
                        sub.attr
                        for sub in _cached_ast.walk(m_n)
                        if isinstance(sub, ast.Attribute)
                        and sub.attr != m_n.name
                        and sub.attr in method_names
                        and isinstance(sub.value, ast.Name)
                        and sub.value.id in ("self", "cls")
                    }
                )
                m_records.append([m_n.name, s_l, e_l, refs])
            if any(r[3] for r in m_records):
                class_self_refs.append([top_n.name, m_records])

    pre_undef_map = _unresolved_globals_with_scope_lines(src, rel, repo_root=repo_root)
    sorted_pre_undef = (
        [[nm, sc, int(lno)] for nm, (sc, lno) in sorted(pre_undef_map.items(), key=lambda kv: kv[1][1])[:4]]
        if 1 <= len(pre_undef_map) <= 6
        else []
    )

    summary: dict[str, Any] = {
        "doc_ranges": [[int(a), int(b), int(c)] for a, b, c in doc_ranges],
        "has_fastapi_doc": has_fastapi_doc,
        "has_docstrings": has_docstrings,
        "top_symbols": top_symbols,
        "has_hash_attr": has_hash_attr,
        "has_choices_ci": has_choices_ci,
        "has_broad_except": has_broad_except,
        "file_templates": file_templates,
        "file_tuples": file_tuples,
        "class_self_refs": class_self_refs,
        "sorted_pre_undef": sorted_pre_undef,
    }
    if not has_wildcard_imp:
        _lru_put(_JIT_FILE_SUMMARY_CACHE, mem_key, summary, max_size=_JIT_FILE_CACHE_MAX)
        _repo_jit_cache_put(disk_key, "jit_file", summary)
    return summary


def extract_jit_ast_playbook(
    repo_root: Path, rel_paths: list[str], for_implementer: bool = False
) -> dict[str, object]:
    """SymWAL v1.1 Just-In-Time AST Playbook: moves static prompt rules into live AST-computed spans & phase playbooks."""
    error_templates: list[str] = []
    type_tuples: list[str] = []
    forbidden_doc_spans: list[str] = []
    sibling_consumers: list[str] = []
    guards: list[str] = []
    tutorial_tests: list[str] = []
    tutorial_assertions: list[str] = []
    linked_en_docs: list[str] = []
    file_symbol_body_spans: dict[str, list[str]] = {}
    seen_guards: set[str] = set()
    has_any_docstrings = False
    has_any_fastapi_doc = False

    def _add_guard(msg: str) -> None:
        if msg not in seen_guards:
            seen_guards.add(msg)
            guards.append(msg)

    clean_rels: list[str] = []
    target_mids: dict[str, list[int]] = defaultdict(list)
    for rp in rel_paths:
        raw_rp = rp.strip()
        m_sp = re.match(r"^(.*):(\d+(?:-\d+)?)$", raw_rp)
        if m_sp:
            r, span = m_sp.group(1), m_sp.group(2)
        else:
            r, span = raw_rp, ""
        r = r.strip().lstrip("/")
        if r.endswith(".py"):
            if r not in clean_rels:
                clean_rels.append(r)
            if span:
                sp_parts = re.findall(r"\d+", span)
                if len(sp_parts) >= 2:
                    target_mids[r].append((int(sp_parts[0]) + int(sp_parts[1])) // 2)
                elif len(sp_parts) == 1:
                    target_mids[r].append(int(sp_parts[0]))

    # Prioritize distinct `(parent_dir, base_stem)` families first (`BUG-SW-160b`) so 6 `_an`/`_py39`/`_py310` variants of one tutorial never starve a 2nd modified file!
    seen_stem_fams: set[tuple[str, str]] = set()
    primary_rels: list[str] = []
    sibling_dup_rels: list[str] = []
    for r in clean_rels:
        rp_obj = Path(r)
        fam_key = (rp_obj.parent.as_posix(), re.sub(r"(_an)?(_py3\d+)?$", "", rp_obj.stem))
        if fam_key not in seen_stem_fams:
            seen_stem_fams.add(fam_key)
            primary_rels.append(r)
        else:
            sibling_dup_rels.append(r)
    prioritized_rels = (primary_rels + sibling_dup_rels)[:10]
    silent_sub_targets: list[tuple[str, int]] = []
    silent_sub_notes: list[str] = []

    resolved_root = repo_root.resolve()
    canonical_clean_rels: list[str] = []
    for r_c in clean_rels[:6]:
        res_c = _resolve_repo_path(resolved_root, r_c)
        if res_c is None:
            continue
        canonical_clean_rels.append(res_c[1].relative_to(resolved_root).as_posix())

    for raw_rel in prioritized_rels:
        res = _resolve_repo_path(resolved_root, raw_rel)
        if res is None:
            continue
        _, p = res
        if not p.is_file():
            continue
        rel = p.relative_to(resolved_root).as_posix()
        try:
            raw_bytes = p.read_bytes()
        except OSError:
            continue
        summary = _get_cached_file_jit_summary(raw_bytes, rel, repo_root=resolved_root)
        if summary is None:
            continue

        # 1. Tutorial -> Test auto-linking (`docs_src/x/tutorial004.py` -> `tests/test_tutorial/test_x/test_tutorial004*.py`)
        if rel.startswith("docs_src/"):
            parts = Path(rel).parts
            if len(parts) >= 3:
                topic = parts[1]
                base_stem = re.sub(r"(_an)?(_py3\d+)?$", "", p.stem)
                t_dir = resolved_root / "tests" / "test_tutorial" / f"test_{topic}"
                try:
                    t_dir_ok = t_dir.is_dir() and t_dir.resolve().is_relative_to(resolved_root)
                except OSError:
                    t_dir_ok = False
                if t_dir_ok:
                    for tm in sorted(t_dir.glob(f"*{base_stem}*.py")):
                        try:
                            tm_res = tm.resolve()
                            if not tm_res.is_relative_to(resolved_root) or not tm_res.is_file():
                                continue
                            t_rel = tm_res.relative_to(resolved_root).as_posix()
                        except (ValueError, OSError):
                            continue
                        if t_rel not in tutorial_tests:
                            tutorial_tests.append(t_rel)
                        if len(tutorial_assertions) < 8:
                            try:
                                t_tree = _cached_ast.parse(tm_res.read_text(encoding="utf-8", errors="replace"), filename=t_rel)
                                for tnode in _cached_ast.walk(t_tree):
                                    if isinstance(tnode, ast.Assert) and len(tutorial_assertions) < 8:
                                        a_txt = _safe_unparse(tnode)
                                        if a_txt is not None and len(a_txt) <= 180:
                                            entry_a = f"{t_rel}:{getattr(tnode, 'lineno', '?')}: {a_txt}"
                                            if entry_a not in tutorial_assertions:
                                                tutorial_assertions.append(entry_a)
                            except Exception:
                                pass
            # Reverse link `docs_src/**/<file>.py` -> English `docs/en/**/*.md` include directives (`BUG-SW-156`, `fastapi_14487`)
            en_docs_root = resolved_root / "docs" / "en"
            try:
                en_docs_ok = en_docs_root.is_dir() and en_docs_root.resolve().is_relative_to(resolved_root)
            except OSError:
                en_docs_ok = False
            if en_docs_ok and len(linked_en_docs) < 6:
                for md_f in sorted(en_docs_root.rglob("*.md")):
                    try:
                        md_res = md_f.resolve()
                        if not md_res.is_relative_to(resolved_root) or not md_res.is_file():
                            continue
                        md_rel = md_res.relative_to(resolved_root).as_posix()
                        md_txt = md_res.read_text(encoding="utf-8", errors="replace")
                    except (ValueError, OSError):
                        continue
                    if rel not in md_txt:
                        continue
                    for md_lno, md_ln in enumerate(md_txt.splitlines(), 1):
                        if rel in md_ln:
                            entry_md = f"{md_rel}:{md_lno}: {md_ln.strip()[:140]}"
                            if entry_md not in linked_en_docs and len(linked_en_docs) < 6:
                                linked_en_docs.append(entry_md)
            sibs = _find_unedited_sibling_variants(resolved_root, [rel])
            if sibs or tutorial_tests:
                _add_guard(
                    f"Tutorial family in {rel}: satisfy linked_tutorial_test_assertions verbatim, and update all sibling variants {sibs[:6]} in 1 atomic python3 -c loop to save tool calls."
                )

        # 2. Exact AST Docstring Forbidden Spans & `Annotated[..., Doc("""...""")]` detection (consolidated once at end per `BUG-SW-139`)
        doc_ranges = [(int(r[0]), int(r[1]), int(r[2])) for r in summary.get("doc_ranges", ())]
        mids = target_mids.get(raw_rel) or target_mids.get(rel) or []
        if summary.get("has_fastapi_doc"):
            has_any_fastapi_doc = True
            has_any_docstrings = True
        elif summary.get("has_docstrings"):
            has_any_docstrings = True
        for ds, de, hk in doc_ranges:
            if len(forbidden_doc_spans) < 6 and (
                not mids or any(abs(((ds + de) // 2) - m) <= 140 for m in mids)
            ):
                kind_lbl = "Doc(...) signature" if hk == 1 else "docstring"
                forbidden_doc_spans.append(f"{rel}:{ds}-{de} ({kind_lbl}: DO NOT include in old_string; start >= line {de + 1})")

        # BUG-SW-171: Emit compact `(body:start-end)` symbol map on large (>350-line) modules so agents never scroll 12x read_file through Doc(...) walls (`fastapi_11194`)
        top_symbols = summary.get("top_symbols") or []
        if top_symbols and len(file_symbol_body_spans) < 3:
            sym_entries: list[str] = []
            anchor_names = {"__init__", "__call__", "get", "post", "include_router", "mount", "add_api_route", "ask"}
            for entry in top_symbols:
                if entry[0] == "fn":
                    sym_entries.append(str(entry[1]))
                elif entry[0] == "cls":
                    sym_entries.append(str(entry[1]))
                    methods = entry[2] if len(entry) >= 3 else []
                    if methods:
                        cand_m_entries: list[tuple[int, str]] = []
                        for ms_l, me_l, m_name, m_lbl in methods:
                            ms_i, me_i = int(ms_l), int(me_l)
                            dist_m = min((abs(((ms_i + me_i) // 2) - md) for md in mids), default=ms_i)
                            prio_m = 0 if (mids and dist_m <= 260) else (1 if m_name in anchor_names else 2)
                            cand_m_entries.append((prio_m * 100000 + dist_m, str(m_lbl)))
                        cand_m_entries.sort(key=lambda x: x[0])
                        for _rk, m_lbl in cand_m_entries[:26]:
                            sym_entries.append(m_lbl)
                if len(sym_entries) >= 30:
                    break
            if sym_entries:
                file_symbol_body_spans[rel] = sym_entries[:30]

        # 3. Reconstruct verbatim neighbor `raise`/`assert` templates + neighbor `isinstance`/`issubclass` type tuples
        file_templates = [(int(lno), str(tpl)) for lno, tpl in summary.get("file_templates", ())]
        file_tuples = [(int(lno), str(te)) for lno, te in summary.get("file_tuples", ())]
        if mids:
            file_templates.sort(key=lambda item: (min(abs(item[0] - m) for m in mids), item[0]))
            file_tuples.sort(key=lambda item: (min(abs(item[0] - m) for m in mids), item[0]))
        else:
            file_templates.sort(key=lambda item: item[0])
            file_tuples.sort(key=lambda item: item[0])
        for _, tpl in file_templates[:6]:
            if len(error_templates) < 8 and tpl not in error_templates:
                error_templates.append(tpl)
        for lno, tup_entry in file_tuples[:3]:
            if (not mids or any(abs(lno - m) <= 45 for m in mids)) and tup_entry not in type_tuples:
                type_tuples.append(tup_entry)

        if summary.get("has_hash_attr"):
            _add_guard(f"{rel} caches self._hash: reset _hash = None inside clone/clear/copy methods.")
        if summary.get("has_choices_ci"):
            _add_guard(f"{rel} handles choices/case_sensitive: return the matching canonical item from choices when case_sensitive=False.")
        sorted_pre = summary.get("sorted_pre_undef") or []
        if sorted_pre:
            pre_items = [
                f"{nm}@L{int(lno)}" + (f"(in {sc})" if sc and sc != "top" else "") + _resolve_undefined_import_hint(repo_root, nm)
                for nm, sc, lno in sorted_pre
            ]
            pre_summary = "; ".join(pre_items)
            _add_guard(
                f"{rel} has pre-existing undefined symbol(s) via symtable (potential runtime NameError): {pre_summary}."
            )
        # 3b. Dynamic plugin/module swallow scanner (`BUG-SW-108` + `BUG-SW-218`): if `rel` swallows broad `Exception` and lives next to a `modules/`/`plugins/`/`handlers/` subpackage, scan priority sibling modules first even in >240-file packages (`PyBot` 637K lines)!
        rel_parts_jit = Path(rel).parts
        if summary.get("has_broad_except") and len(rel_parts_jit) >= 2:
            pkg_base = resolved_root / rel_parts_jit[0]
            safe_pkg = re.sub(r"[^A-Za-z0-9_.-]", "_", rel_parts_jit[0])
            root_real_str = str(resolved_root)
            root_prefix = root_real_str + ("" if root_real_str.endswith(os.sep) else os.sep)
            prio_dirs = {"modules", "plugins", "handlers", "commands", "understanding"}
            skip_plug_dirs = SKIP_DIRS | _EXTRA_SKIP_DIRS | {"tests", "test"}
            cand_records: list[tuple[int, str, str, int, int]] = []
            if pkg_base.is_dir():
                for cur_dir, dirs, files in os.walk(pkg_base, followlinks=False):
                    dirs[:] = sorted(d for d in dirs if d not in skip_plug_dirs and not d.startswith("."))
                    rel_dir = "" if cur_dir == root_real_str else cur_dir[len(root_prefix):].replace(os.sep, "/")
                    rel_parts_cur = rel_dir.split("/") if rel_dir else []
                    prio = 0 if any(pt in prio_dirs for pt in rel_parts_cur) else 1
                    for fn in sorted(files):
                        if not fn.endswith(".py") or fn == "__init__.py":
                            continue
                        fpath_str = os.path.join(cur_dir, fn)
                        try:
                            lst = os.lstat(fpath_str)
                            if stat.S_ISLNK(lst.st_mode):
                                real_str = os.path.realpath(fpath_str)
                                if not (real_str == root_real_str or real_str.startswith(root_prefix)):
                                    continue
                                st = os.stat(real_str)
                                target_str = real_str
                            else:
                                st = lst
                                target_str = fpath_str
                        except OSError:
                            continue
                        if not stat.S_ISREG(st.st_mode) or st.st_size > 1_200_000:
                            continue
                        m_rel = f"{rel_dir}/{fn}" if rel_dir else fn
                        cand_records.append((prio, m_rel, target_str, st.st_mtime_ns, st.st_size))
            cand_records.sort(key=lambda rec: (rec[0], rec[1]))
            cand_records = cand_records[:120]
            fp_hasher = hashlib.blake2b(digest_size=16)
            cand_raw_bytes: dict[str, bytes] = {}
            for _prio, m_rel, target_str, m_ns, sz in cand_records:
                try:
                    with open(target_str, "rb") as fh_b:
                        m_raw = fh_b.read()
                except OSError:
                    continue
                cand_raw_bytes[m_rel] = m_raw
                c_dig = hashlib.blake2b(m_raw, digest_size=8).digest()
                fp_hasher.update(os.fsencode(m_rel))
                fp_hasher.update(b"\x00")
                fp_hasher.update(c_dig)
                fp_hasher.update(f":{m_ns}:{sz}\n".encode("ascii"))
            plug_has_wildcard = any(bool(_WILDCARD_IMP_BYTES_RE.search(m_raw)) for m_raw in cand_raw_bytes.values())
            plug_key = (
                f"plug:v4:py{_PY_VER}:s{_PLUG_SCHEMA_V}:{workspace_hash(resolved_root)}:{safe_pkg}:{fp_hasher.hexdigest()}"
            )
            cached_plugs: list[tuple[str, list[tuple[str, str, int]], int]] | None = None
            if not plug_has_wildcard:
                cached_plugs = _PLUG_SCAN_CACHE.get(plug_key)
                if cached_plugs is not None:
                    _PLUG_SCAN_CACHE.move_to_end(plug_key)
                else:
                    disk_hit = _repo_jit_cache_get(plug_key)
                    if isinstance(disk_hit, list):
                        parsed_plugs: list[tuple[str, list[tuple[str, str, int]], int]] = []
                        for x in disk_hit:
                            if isinstance(x, list) and len(x) == 3 and isinstance(x[1], list):
                                raw_u = [
                                    (str(u[0]), str(u[1]), int(u[2]))
                                    for u in x[1]
                                    if isinstance(u, list) and len(u) == 3
                                ]
                                parsed_plugs.append((str(x[0]), raw_u, int(x[2])))
                        cached_plugs = parsed_plugs
                        _lru_put(_PLUG_SCAN_CACHE, plug_key, cached_plugs, max_size=_PLUG_SCAN_CACHE_MAX)
            if cached_plugs is None:
                cached_plugs = []
                for _prio, m_rel, _target_str, _m_ns, _sz in cand_records:
                    if len(cached_plugs) >= 4:
                        break
                    m_raw_opt = cand_raw_bytes.get(m_rel)
                    if m_raw_opt is None:
                        continue
                    m_src = m_raw_opt.decode("utf-8", errors="replace")
                    m_undef = _unresolved_globals_with_scope_lines(m_src, m_rel, repo_root=resolved_root)
                    if 1 <= len(m_undef) <= 4:
                        sorted_u = sorted(m_undef.items(), key=lambda kv: kv[1][1])[:3]
                        first_lno_u = int(sorted_u[0][1][1])
                        raw_u_list = [(nm, sc, int(lno)) for nm, (sc, lno) in sorted_u]
                        cached_plugs.append((m_rel, raw_u_list, first_lno_u))
                if not plug_has_wildcard:
                    _lru_put(_PLUG_SCAN_CACHE, plug_key, cached_plugs, max_size=_PLUG_SCAN_CACHE_MAX)
                    _repo_jit_cache_put(
                        plug_key,
                        "plug_scan",
                        [[a, [[nm, sc, int(lno)] for nm, sc, lno in b], int(c)] for a, b, c in cached_plugs],
                    )
            for m_rel, raw_u_list, m_first_lno in cached_plugs:
                m_items = [
                    f"{nm}@L{lno}"
                    + (f"(in {sc})" if sc and sc != "top" else "")
                    + _resolve_undefined_import_hint(repo_root, nm)
                    for nm, sc, lno in raw_u_list
                ]
                m_summary = "; ".join(m_items)
                if m_rel not in canonical_clean_rels:
                    plug_msg = (
                        f"Plugin module {m_rel} (dispatched behind broad except) has pre-existing undefined symbol(s) via symtable (silent runtime NameError!): {m_summary}."
                    )
                    _add_guard(plug_msg)
                if (m_rel, m_first_lno) not in silent_sub_targets:
                    silent_sub_targets.append((m_rel, m_first_lno))
                    silent_sub_notes.append(f"{m_rel} -> {m_summary}")

        # 4. Intra-class `self.<sym>` consumer blast radius (`ARCH-SW-83`): when targeting a class helper/property, surface sibling methods consuming it!
        if mids:
            for cls_name, m_records in summary.get("class_self_refs", ()):
                targeted_fns = [
                    rec
                    for rec in m_records
                    if any((int(rec[1]) - 2) <= mid <= (int(rec[2]) + 2) for mid in mids)
                ]
                for fn_name, _fs, _fe, _frefs in targeted_fns:
                    consumers_here: list[str] = []
                    for sib_name, sib_s, sib_e, sib_refs in m_records:
                        if sib_name == fn_name or fn_name not in sib_refs:
                            continue
                        entry_c = f"{rel}:{int(sib_s)}-{int(sib_e)} {cls_name}.{sib_name}"
                        consumers_here.append(entry_c)
                        if entry_c not in sibling_consumers and len(sibling_consumers) < 8:
                            sibling_consumers.append(entry_c)
                    if consumers_here:
                        _add_guard(
                            f"Helper {cls_name}.{fn_name} is referenced by {consumers_here[:4]}; keep edits surgical inside the target helper (do NOT rewrite unrelated sibling methods; note inspect.unwrap on a callable class instance checks the instance unless unwrapping .__call__)."
                        )

    if has_any_fastapi_doc:
        _add_guard(
            "Inspected files use multi-line Doc(...) signature strings: never include triple-quotes in edit_file; when adding a method alongside sibling methods (e.g. get/post/put), preserve the full explicit sibling parameter list & defaults (do NOT collapse into **kwargs), and NEVER write empty zero-arg Doc()."
        )
    elif has_any_docstrings:
        _add_guard(
            'Inspected files contain triple-quoted docstrings: never edit docstrings; start old_string strictly on executable code below closing """.'
        )

    # BUG-SW-164: Warn immediately when repo uses `src/` or `lib/` package layout so inline `python3 -c` doesn't import stale `site-packages`!
    src_pkg_dir = repo_root / "src"
    lib_pkg_dir = repo_root / "lib"
    if src_pkg_dir.is_dir() and any(c.is_dir() and not c.name.startswith(".") and c.name != "__pycache__" for c in src_pkg_dir.iterdir()):
        _add_guard(
            "Repo uses src/ package layout: ALWAYS prefix inline python3 -c and pytest commands with PYTHONPATH=src:. so python3 imports /workspace/src instead of stale site-packages!"
        )
    elif lib_pkg_dir.is_dir() and any((c / "__init__.py").is_file() for c in lib_pkg_dir.iterdir() if c.is_dir()):
        _add_guard(
            "Repo uses lib/ package layout: ALWAYS prefix inline python3 -c and pytest commands with PYTHONPATH=lib:. so python3 imports /workspace/lib instead of stale site-packages!"
        )

    out: dict[str, object] = {}
    if silent_sub_notes:
        out["CRITICAL_SILENT_IMPORT_ROOT_CAUSE"] = (
            "URGENT SILENT SUBMODULE NAMEERROR AT HEAD: Dispatcher catches broad 'except Exception:' while sibling submodule(s) "
            f"have pre-existing undefined symbol(s) via symtable ({'; '.join(silent_sub_notes[:2])})! "
            "Inspect auto_peek for that submodule and fix its missing import FIRST instead of only printing exceptions in the dispatcher!"
        )
        out["_silent_submodule_targets"] = silent_sub_targets[:2]
    if forbidden_doc_spans:
        out["docstring_forbidden_spans"] = forbidden_doc_spans
    if sibling_consumers:
        out["sibling_methods_consuming_target"] = sibling_consumers
    if guards:
        out["jit_ast_guards"] = guards
    if error_templates:
        out["neighbor_error_templates_in_file"] = error_templates
    if type_tuples:
        out["neighbor_type_tuples"] = type_tuples
    if tutorial_tests:
        out["linked_tutorial_tests"] = tutorial_tests
    if tutorial_assertions:
        out["linked_tutorial_test_assertions"] = tutorial_assertions
    if linked_en_docs:
        out["linked_en_docs"] = linked_en_docs
    if file_symbol_body_spans:
        out["file_symbol_body_spans"] = file_symbol_body_spans
    if for_implementer:
        playbook = [
            "1. READ_FIRST: Call read_file on exact target body lines (+ lines 1-35 if adding imports, + linked_tutorial_tests if present). Always re-read overlapping lines before making a 2nd edit to the same file.",
            "2. SURGICAL_EDIT: Call edit_file with ALL 3 required strings (filepath, old_string, new_string), keeping each hunk <= 18 lines (4-8 verbatim context lines) so parameters never truncate; NEVER create or edit files under tests/; preserve None vs falsy (0, '', []) and match neighbor_error_templates_in_file & neighbor_type_tuples.",
            "3. TWO_STRIKE_ANY_ERROR_FALLBACK: After ANY 2 edit_file errors (including 'mandatory input parameters are not present: old_string' parser errors OR FileEditError), STOP calling edit_file immediately and either call run_skill_script with positional_args=['replace_span', '<filepath>:<start_line>-<end_line>', '<new_code>'] or apply atomically via run_command python3 -c \"from pathlib import Path; ...\".",
            "4. GATE_EXIT: Run symwal [audit, impl], fix any syntax/import warnings immediately, and return a 3-line summary.",
        ]
        if has_any_fastapi_doc:
            playbook.insert(
                2,
                'DOC_PROSE_OMIT: Never include """ or \'\'\' in edit_file, skip docstring_forbidden_spans, preserve full explicit sibling parameter lists on new methods (do NOT collapse into **kwargs), and NEVER write empty Doc().',
            )
        elif has_any_docstrings:
            playbook.insert(
                2,
                'DOCSTRING_SKIP: Never edit docstrings or include """ / \'\'\' inside old_string or new_string; start strictly below closing """ (see docstring_forbidden_spans).',
            )
        out["implementer_playbook"] = playbook
    return out
