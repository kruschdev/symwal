from __future__ import annotations

import ast
import contextlib
import json
import re
import tempfile
from collections import defaultdict
from pathlib import Path

from symwal.audit.baseline import _find_unedited_sibling_variants
from symwal.audit.symtable_checks import (
    _resolve_undefined_import_hint,
    _unresolved_globals_with_scope_lines,
)
from symwal.config import SKIP_DIRS, workspace_hash
from symwal.graph.spans import _find_large_docstring_ranges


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
        r, _, span = raw_rp.partition(":")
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
    for rel in prioritized_rels:
        p = (resolved_root / rel).resolve()
        if not p.is_relative_to(resolved_root):
            continue
        if not p.is_file():
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except Exception:
            continue

        # 1. Tutorial -> Test auto-linking (`docs_src/x/tutorial004.py` -> `tests/test_tutorial/test_x/test_tutorial004*.py`)
        if rel.startswith("docs_src/"):
            parts = Path(rel).parts
            if len(parts) >= 3:
                topic = parts[1]
                base_stem = re.sub(r"(_an)?(_py3\d+)?$", "", p.stem)
                t_dir = repo_root / "tests" / "test_tutorial" / f"test_{topic}"
                if t_dir.is_dir():
                    for tm in sorted(t_dir.glob(f"*{base_stem}*.py")):
                        t_rel = tm.relative_to(repo_root).as_posix()
                        if t_rel not in tutorial_tests:
                            tutorial_tests.append(t_rel)
                        if len(tutorial_assertions) < 8:
                            try:
                                t_tree = ast.parse(tm.read_text(encoding="utf-8", errors="replace"))
                                for tnode in ast.walk(t_tree):
                                    if isinstance(tnode, ast.Assert) and hasattr(ast, "unparse") and len(tutorial_assertions) < 8:
                                        a_txt = " ".join(ast.unparse(tnode).split())
                                        if len(a_txt) <= 180:
                                            entry_a = f"{t_rel}:{getattr(tnode, 'lineno', '?')}: {a_txt}"
                                            if entry_a not in tutorial_assertions:
                                                tutorial_assertions.append(entry_a)
                            except Exception:
                                pass
            # Reverse link `docs_src/**/<file>.py` -> English `docs/en/**/*.md` include directives (`BUG-SW-156`, `fastapi_14487`)
            en_docs_root = repo_root / "docs" / "en"
            if en_docs_root.is_dir() and len(linked_en_docs) < 6:
                for md_f in sorted(en_docs_root.rglob("*.md")):
                    try:
                        md_txt = md_f.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        continue
                    if rel not in md_txt:
                        continue
                    md_rel = md_f.relative_to(repo_root).as_posix()
                    for md_lno, md_ln in enumerate(md_txt.splitlines(), 1):
                        if rel in md_ln:
                            entry_md = f"{md_rel}:{md_lno}: {md_ln.strip()[:140]}"
                            if entry_md not in linked_en_docs and len(linked_en_docs) < 6:
                                linked_en_docs.append(entry_md)
            sibs = _find_unedited_sibling_variants(repo_root, [rel])
            if sibs or tutorial_tests:
                _add_guard(
                    f"Tutorial family in {rel}: satisfy linked_tutorial_test_assertions verbatim, and update all sibling variants {sibs[:6]} in 1 atomic python3 -c loop to save tool calls."
                )

        # 2. Exact AST Docstring Forbidden Spans & `Annotated[..., Doc("""...""")]` detection (consolidated once at end per `BUG-SW-139`)
        doc_ranges = _find_large_docstring_ranges(src, min_doc_lines=4)
        mids = target_mids.get(rel) or []
        if any(hk == 1 for _, _, hk in doc_ranges):
            has_any_fastapi_doc = True
            has_any_docstrings = True
        elif '"""' in src or "'''" in src:
            has_any_docstrings = True
        for ds, de, hk in doc_ranges:
            if len(forbidden_doc_spans) < 6 and (
                not mids or any(abs(((ds + de) // 2) - m) <= 140 for m in mids)
            ):
                kind_lbl = "Doc(...) signature" if hk == 1 else "docstring"
                forbidden_doc_spans.append(f"{rel}:{ds}-{de} ({kind_lbl}: DO NOT include in old_string; start >= line {de + 1})")

        # BUG-SW-171: Emit compact `(body:start-end)` symbol map on large (>350-line) modules so agents never scroll 12x read_file through Doc(...) walls (`fastapi_11194`)
        if len(src.splitlines()) >= 350 and len(file_symbol_body_spans) < 3:
            sym_entries: list[str] = []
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
                    sym_entries.append(f"{top_s.name}:{s_l}-{e_l}(body:{b_s}-{e_l})")
                elif isinstance(top_s, ast.ClassDef) and not top_s.name.startswith("_"):
                    cs_l = int(getattr(top_s, "lineno", 1) or 1)
                    ce_l = int(getattr(top_s, "end_lineno", cs_l) or cs_l)
                    sym_entries.append(f"class {top_s.name}:{cs_l}-{ce_l}")
                    # BUG-SW-180: Expand public method `(body:start-end)` spans inside large classes (`FastAPI`, `APIRouter`, `Console`)
                    if (ce_l - cs_l) >= 150:
                        cand_m_entries: list[tuple[int, str]] = []
                        anchor_names = {"__init__", "__call__", "get", "post", "include_router", "mount", "add_api_route", "ask"}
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
                            dist_m = min((abs(((ms_l + me_l) // 2) - md) for md in mids), default=ms_l)
                            prio_m = 0 if (mids and dist_m <= 260) else (1 if m_s.name in anchor_names else 2)
                            cand_m_entries.append((prio_m * 100000 + dist_m, f"{top_s.name}.{m_s.name}:{ms_l}-{me_l}(body:{mb_s}-{me_l})"))
                        cand_m_entries.sort(key=lambda x: x[0])
                        for _rk, m_lbl in cand_m_entries[:26]:
                            sym_entries.append(m_lbl)
                if len(sym_entries) >= 30:
                    break
            if sym_entries:
                file_symbol_body_spans[rel] = sym_entries[:30]

        # 3. Extract verbatim neighbor `raise`/`assert` templates + neighbor `isinstance`/`issubclass` type tuples
        has_hash_attr = False
        has_choices_ci = False
        file_templates: list[tuple[int, str]] = []
        file_tuples: list[tuple[int, str]] = []
        seen_file_tpls: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "_hash":
                has_hash_attr = True
            elif isinstance(node, ast.arg) and node.arg in ("case_sensitive", "choices"):
                has_choices_ci = True
            elif (
                isinstance(node, ast.Call)
                and hasattr(ast, "unparse")
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Tuple)
                and len(node.args[1].elts) >= 2
            ):
                fn_nm = ast.unparse(node.func)
                if any(k in fn_nm for k in ("isinstance", "issubclass")):
                    tup_s = ast.unparse(node.args[1])
                    if len(tup_s) <= 140:
                        lno = int(getattr(node, "lineno", 0) or 0)
                        file_tuples.append((lno, f"{rel}:{lno}: {fn_nm}(..., {tup_s})"))
            elif isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
                exc_fn = ast.unparse(node.exc.func) if hasattr(ast, "unparse") else ""
                if node.exc.args and hasattr(ast, "unparse"):
                    arg0 = " ".join(ast.unparse(node.exc.args[0]).split())
                    if ("'" in arg0 or '"' in arg0) and len(arg0) <= 185:
                        lno = int(getattr(node, "lineno", 0) or 0)
                        tpl = f"{rel}:{lno or '?'}: raise {exc_fn}({arg0})"
                        if tpl not in seen_file_tpls:
                            seen_file_tpls.add(tpl)
                            file_templates.append((lno, tpl))
            elif isinstance(node, ast.Assert) and node.msg is not None and hasattr(ast, "unparse"):
                amsg = " ".join(ast.unparse(node.msg).split())
                if len(amsg) <= 185:
                    lno = int(getattr(node, "lineno", 0) or 0)
                    tpl = f"{rel}:{lno or '?'}: assert ..., {amsg}"
                    if tpl not in seen_file_tpls:
                        seen_file_tpls.add(tpl)
                        file_templates.append((lno, tpl))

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

        if has_hash_attr:
            _add_guard(f"{rel} caches self._hash: reset _hash = None inside clone/clear/copy methods.")
        if has_choices_ci:
            _add_guard(f"{rel} handles choices/case_sensitive: return the matching canonical item from choices when case_sensitive=False.")
        pre_undef_map = _unresolved_globals_with_scope_lines(src, rel)
        if 1 <= len(pre_undef_map) <= 6:
            sorted_pre = sorted(pre_undef_map.items(), key=lambda kv: kv[1][1])[:4]
            pre_items = [
                f"{nm}@L{lno}" + (f"(in {sc})" if sc and sc != "top" else "") + _resolve_undefined_import_hint(repo_root, nm)
                for nm, (sc, lno) in sorted_pre
            ]
            pre_summary = "; ".join(pre_items)
            _add_guard(
                f"{rel} has pre-existing undefined symbol(s) via symtable (potential runtime NameError): {pre_summary}."
            )
            first_pre_lno = int(sorted_pre[0][1][1])
            if (rel, first_pre_lno) not in silent_sub_targets:
                silent_sub_targets.append((rel, first_pre_lno))
                silent_sub_notes.append(f"{rel} -> {pre_summary}")
        # 3b. Dynamic plugin/module swallow scanner (`BUG-SW-108` + `BUG-SW-218`): if `rel` swallows broad `Exception` and lives next to a `modules/`/`plugins/`/`handlers/` subpackage, scan priority sibling modules first even in >240-file packages (`PyBot` 637K lines)!
        rel_parts_jit = Path(rel).parts
        has_broad_except = any(
            isinstance(n, ast.ExceptHandler)
            and (
                n.type is None
                or (isinstance(n.type, ast.Name) and n.type.id in ("Exception", "BaseException"))
            )
            for n in ast.walk(tree)
        )
        if has_broad_except and len(rel_parts_jit) >= 2:
            pkg_base = resolved_root / rel_parts_jit[0]
            safe_pkg = re.sub(r"[^A-Za-z0-9_.-]", "_", rel_parts_jit[0])
            cache_fp = Path(tempfile.gettempdir()) / f"hl_plug_v3_{workspace_hash(resolved_root)}_{safe_pkg}.json"
            cached_plugs: list[tuple[str, str, int]] | None = None
            if cache_fp.is_file():
                try:
                    cached_plugs = [(str(x[0]), str(x[1]), int(x[2])) for x in json.loads(cache_fp.read_text(encoding="utf-8"))]
                except Exception:
                    cached_plugs = None
            if cached_plugs is None:
                cached_plugs = []
                cand_sub_mods = [
                    p_m
                    for p_m in sorted(pkg_base.rglob("*.py"))
                    if p_m.name != "__init__.py"
                    and not any(pt in SKIP_DIRS or pt in ("tests", "test") for pt in p_m.parts)
                ]
                prio_dirs = {"modules", "plugins", "handlers", "commands", "understanding"}
                cand_sub_mods.sort(key=lambda pm: (0 if any(pt in prio_dirs for pt in pm.parts) else 1, pm.as_posix()))
                for p_m in cand_sub_mods[:120]:
                    if len(cached_plugs) >= 4:
                        break
                    try:
                        p_m_res = p_m.resolve()
                        if not p_m_res.is_relative_to(resolved_root) or not p_m_res.is_file():
                            continue
                        m_rel = p_m_res.relative_to(resolved_root).as_posix()
                        if p_m_res.stat().st_size > 1_200_000:
                            continue
                        m_src = p_m_res.read_text(encoding="utf-8", errors="replace")
                    except (ValueError, OSError):
                        continue
                    m_undef = _unresolved_globals_with_scope_lines(m_src, m_rel)
                    if 1 <= len(m_undef) <= 4:
                        sorted_u = sorted(m_undef.items(), key=lambda kv: kv[1][1])[:3]
                        first_lno_u = int(sorted_u[0][1][1])
                        m_items = [
                            f"{nm}@L{lno}" + (f"(in {sc})" if sc and sc != "top" else "") + _resolve_undefined_import_hint(repo_root, nm)
                            for nm, (sc, lno) in sorted_u
                        ]
                        cached_plugs.append((m_rel, "; ".join(m_items), first_lno_u))
                with contextlib.suppress(OSError):
                    cache_fp.write_text(json.dumps(cached_plugs), encoding="utf-8")
            for m_rel, m_summary, m_first_lno in cached_plugs:
                if m_rel not in clean_rels[:6]:
                    plug_msg = (
                        f"Plugin module {m_rel} (dispatched behind broad except) has pre-existing undefined symbol(s) via symtable (silent runtime NameError!): {m_summary}."
                    )
                    _add_guard(plug_msg)
                if (m_rel, m_first_lno) not in silent_sub_targets:
                    silent_sub_targets.append((m_rel, m_first_lno))
                    silent_sub_notes.append(f"{m_rel} -> {m_summary}")

        # 4. Intra-class `self.<sym>` consumer blast radius (`ARCH-SW-83`): when targeting a class helper/property, surface sibling methods consuming it!
        if mids:
            for top_n in tree.body:
                if not isinstance(top_n, ast.ClassDef):
                    continue
                cls_methods = [
                    m_n for m_n in top_n.body if isinstance(m_n, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                targeted_fns = [
                    m_n
                    for m_n in cls_methods
                    if any(
                        (getattr(m_n, "lineno", 0) - 2) <= mid <= (getattr(m_n, "end_lineno", getattr(m_n, "lineno", 0)) + 2)
                        for mid in mids
                    )
                ]
                for t_fn in targeted_fns:
                    consumers_here: list[str] = []
                    for sib_fn in cls_methods:
                        if sib_fn.name == t_fn.name:
                            continue
                        uses_self_attr = any(
                            isinstance(sub, ast.Attribute)
                            and sub.attr == t_fn.name
                            and isinstance(sub.value, ast.Name)
                            and sub.value.id in ("self", "cls")
                            for sub in ast.walk(sib_fn)
                        )
                        if uses_self_attr:
                            s_l = getattr(sib_fn, "lineno", 0)
                            e_l = getattr(sib_fn, "end_lineno", s_l)
                            entry_c = f"{rel}:{s_l}-{e_l} {top_n.name}.{sib_fn.name}"
                            consumers_here.append(entry_c)
                            if entry_c not in sibling_consumers and len(sibling_consumers) < 8:
                                sibling_consumers.append(entry_c)
                    if consumers_here:
                        _add_guard(
                            f"Helper {top_n.name}.{t_fn.name} is referenced by {consumers_here[:4]}; keep edits surgical inside the target helper (do NOT rewrite unrelated sibling methods; note inspect.unwrap on a callable class instance checks the instance unless unwrapping .__call__)."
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
