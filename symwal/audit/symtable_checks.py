from __future__ import annotations

import ast
import hashlib
import io
import os
import re
import subprocess
import symtable
import sys
import tokenize
from pathlib import Path

from symwal.audit.class_checks import (
    _fn_local_init_profile,
    _invalid_property_arities,
    _public_class_members,
    _undefined_basefree_self_attrs,
    _zero_arg_doc_calls,
)
from symwal.audit.contracts import _check_api_and_template_contracts  # [VERIFY_LOCALLY]
from symwal.config import SKIP_DIRS, _baseline_ref
from symwal.graph.ast_cache import (
    _UNDEF_CACHE_MAX,
    _UNDEF_GLOBALS_CACHE,
    _CachedAstProxy,
    _lru_put,
    _repo_jit_cache_get,
    _repo_jit_cache_put,
)
from symwal.graph.indexer import _iter_block_defs
from symwal.text import BUILTIN_NAMES

_cached_ast = _CachedAstProxy()
_PY_VER = f"{sys.version_info.major}.{sys.version_info.minor}"
_UNDEF_SCHEMA_V = 2


def _decode_python_bytes(raw: bytes) -> str:
    """Decode Python source bytes respecting PEP 263 coding cookies with UTF-8 replace fallback."""
    try:
        enc, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
        return raw.decode(enc, errors="replace")
    except (SyntaxError, LookupError, UnicodeDecodeError):
        return raw.decode("utf-8", errors="replace")


def _extract_assign_targets(target: ast.AST) -> set[str]:
    names: set[str] = set()
    if isinstance(target, ast.Name):
        names.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for el in target.elts:
            names.update(_extract_assign_targets(el))
    elif isinstance(target, ast.Starred):
        names.update(_extract_assign_targets(target.value))
    return names


def _extract_pattern_targets(pat: ast.AST) -> set[str]:
    names: set[str] = set()
    if isinstance(pat, ast.MatchAs):
        if pat.name:
            names.add(pat.name)
        if pat.pattern is not None:
            names.update(_extract_pattern_targets(pat.pattern))
    elif isinstance(pat, ast.MatchStar):
        if pat.name:
            names.add(pat.name)
    elif isinstance(pat, ast.MatchSequence):
        for el in pat.patterns:
            names.update(_extract_pattern_targets(el))
    elif isinstance(pat, ast.MatchMapping):
        if pat.rest:
            names.add(pat.rest)
        for el in pat.patterns:
            names.update(_extract_pattern_targets(el))
    elif isinstance(pat, ast.MatchClass):
        for el in pat.patterns:
            names.update(_extract_pattern_targets(el))
        for el in pat.kwd_patterns:
            names.update(_extract_pattern_targets(el))
    elif isinstance(pat, ast.MatchOr):
        for el in pat.patterns:
            names.update(_extract_pattern_targets(el))
    return names


def _is_type_checking_expr(expr: ast.expr) -> bool:
    return (isinstance(expr, ast.Name) and expr.id == "TYPE_CHECKING") or (
        isinstance(expr, ast.Attribute) and expr.attr == "TYPE_CHECKING"
    )


def _classify_type_checking_if(node: ast.If) -> str:
    """Return 'pos' for `if TYPE_CHECKING:`, 'neg' for `if not TYPE_CHECKING:`, else ''."""
    if _is_type_checking_expr(node.test):
        return "pos"
    if isinstance(node.test, ast.UnaryOp) and isinstance(node.test.op, ast.Not) and _is_type_checking_expr(node.test.operand):
        return "neg"
    return ""


def _read_git_blob_text(repo_root: Path, base_ref: str, rel: str) -> tuple[str, str]:
    """Read `base_ref:rel` from git. Returns `(status, text)` where status in {'ok', 'absent', 'error'}."""
    try:
        res = subprocess.run(
            ["git", "show", f"{base_ref}:{rel}"],
            cwd=repo_root,
            capture_output=True,
            timeout=15,
        )
    except (subprocess.TimeoutExpired, OSError):
        return "error", ""
    if res.returncode == 0:
        return "ok", _decode_python_bytes(res.stdout)
    err_low = res.stderr.decode("utf-8", errors="replace").lower()
    if "exists on disk, but not in" in err_low or "does not exist in" in err_low:
        return "absent", ""
    try:
        ref_ok = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", f"{base_ref}^{{commit}}"],
            cwd=repo_root,
            capture_output=True,
            timeout=5,
        )
        if ref_ok.returncode != 0:
            return "error", ""
        ls_res = subprocess.run(
            ["git", "ls-tree", "--name-only", base_ref, "--", rel],
            cwd=repo_root,
            capture_output=True,
            timeout=5,
        )
        if ls_res.returncode == 0 and ls_res.stdout.strip() == b"":
            return "absent", ""
    except (subprocess.TimeoutExpired, OSError):
        return "error", ""
    return "error", ""


def _resolve_local_module_rel(
    root_res: Path,
    mod_parts: list[str],
    cur_dir: Path | None = None,
    level: int = 0,
    base_ref: str | None = None,
) -> tuple[str, Path | None] | None:
    """Resolve a local repo module (including `src/` and `lib/` roots) to `(rel_posix, abs_path_or_none)`."""
    if not mod_parts and level == 0:
        return None
    rel_candidates: list[str] = []
    if level >= 1:
        if cur_dir is None:
            return None
        base_dir = cur_dir
        for _ in range(level - 1):
            base_dir = base_dir.parent
        try:
            rel_base = base_dir.relative_to(root_res)
        except ValueError:
            return None
        target_rel = rel_base / Path(*mod_parts) if mod_parts else rel_base
        if mod_parts:
            rel_candidates.append(target_rel.with_suffix(".py").as_posix())
        rel_candidates.append((target_rel / "__init__.py").as_posix())
    else:
        for prefix in (Path(), Path("src"), Path("lib")):
            target_rel = prefix / Path(*mod_parts)
            rel_candidates.append(target_rel.with_suffix(".py").as_posix())
            rel_candidates.append((target_rel / "__init__.py").as_posix())

    for cand_rel in rel_candidates:
        if base_ref is not None:
            status, _ = _read_git_blob_text(root_res, base_ref, cand_rel)
            if status == "ok":
                return cand_rel, None
        else:
            try:
                cand = (root_res / cand_rel).resolve()
                if cand.is_file() and cand.is_relative_to(root_res):
                    return cand.relative_to(root_res).as_posix(), cand
            except OSError:
                continue
    return None


def _module_exported_names_from_src(src: str, filename: str = "<module>") -> set[str] | None:
    """Return statically known runtime top-level exports in `src`, or `None` if dynamic (`__getattr__` / `import *`)."""
    try:
        mtree = ast.parse(src, filename=filename)
    except (SyntaxError, RecursionError):
        return None
    names: set[str] = set()
    for node in _iter_block_defs(mtree.body):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == "__getattr__":
                return None
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                names.update(_extract_assign_targets(t))
        elif isinstance(node, ast.AnnAssign):
            if node.value is not None:
                names.update(_extract_assign_targets(node.target))
        elif isinstance(node, ast.AugAssign):
            names.update(_extract_assign_targets(node.target))
        elif hasattr(ast, "TypeAlias") and isinstance(node, ast.TypeAlias):
            tid = getattr(getattr(node, "name", None), "id", None)
            if isinstance(tid, str):
                names.add(tid)
        elif isinstance(node, ast.Import):
            for al in node.names:
                names.add(al.asname or al.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for al in node.names:
                if al.name == "*":
                    return None
                names.add(al.asname or al.name)
    return names


def _module_exported_names(mod_path: Path) -> set[str] | None:
    """Return all top-level defined/imported names in `mod_path`, or `None` if dynamic (`__getattr__` / `import *`)."""
    try:
        raw = mod_path.read_bytes()
    except OSError:
        return None
    return _module_exported_names_from_src(_decode_python_bytes(raw), filename=str(mod_path))


def _module_wildcard_exports(
    repo_root: Path,
    rel: str,
    imp_node: ast.ImportFrom,
    base_ref: str | None = None,
) -> set[str] | None:
    """Resolve `from <local_mod> import *` exports statically; return `None` for third-party/dynamic modules."""
    root_res = repo_root.resolve()
    cur_dir = (root_res / rel).resolve().parent if rel and not os.path.isabs(rel) else Path(rel).resolve().parent
    mod_parts = imp_node.module.split(".") if imp_node.module else []
    resolved = _resolve_local_module_rel(root_res, mod_parts, cur_dir=cur_dir, level=imp_node.level, base_ref=base_ref)
    if resolved is None:
        return None
    mod_rel, abs_p = resolved
    if base_ref is not None:
        status, mod_src = _read_git_blob_text(root_res, base_ref, mod_rel)
        if status != "ok":
            return None
    else:
        assert abs_p is not None
        try:
            mod_src = _decode_python_bytes(abs_p.read_bytes())
        except OSError:
            return None
    exp = _module_exported_names_from_src(mod_src, filename=mod_rel)
    if exp is None:
        return None
    # Honor literal `__all__ = [...]` if present, else non-underscore public exports
    try:
        mtree = ast.parse(mod_src, filename=mod_rel)
        for st in mtree.body:
            if (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
                and st.targets[0].id == "__all__"
                and isinstance(st.value, (ast.List, ast.Tuple))
                and all(isinstance(el, ast.Constant) and isinstance(el.value, str) for el in st.value.elts)
            ):
                return {el.value for el in st.value.elts if isinstance(el, ast.Constant) and isinstance(el.value, str)}
    except (SyntaxError, RecursionError):
        pass
    return {nm for nm in exp if not nm.startswith("_")}


def _unresolved_globals_by_scope(
    src: str,
    filename: str = "<module>",
    *,
    repo_root: Path | None = None,
    base_ref: str | None = None,
) -> dict[tuple[str, str], tuple[str, int]]:
    """Return `(scope_qualname, sym_name) -> (scope_display_name, exact_load_lineno)` for unresolved global/free names."""
    fn_str = str(filename)
    try:
        tree = _cached_ast.parse(src, filename=fn_str)
    except Exception:
        return {}

    wildcard_nodes = [
        n
        for n in _cached_ast.walk(tree)
        if isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names)
    ]
    wildcard_imports: set[str] = set()
    if wildcard_nodes:
        eff_root = repo_root
        eff_rel = fn_str
        if eff_root is None and os.path.isabs(fn_str):
            p_abs = Path(fn_str)
            if p_abs.parent.is_dir():
                eff_root = p_abs.parent
                eff_rel = p_abs.name
        if eff_root is None:
            return {}
        for wn in wildcard_nodes:
            exp = _module_wildcard_exports(eff_root, eff_rel, wn, base_ref=base_ref)
            if exp is None:
                return {}
            wildcard_imports.update(exp)

    try:
        top_st = symtable.symtable(src, fn_str, "exec")
    except Exception:
        return {}

    has_explicit_cond_ann = any(
        isinstance(n, ast.Name) and n.id == "__conditional_annotations__"
        for n in _cached_ast.walk(tree)
    )

    module_all_defined: set[str] = set(BUILTIN_NAMES) | wildcard_imports
    for sym in top_st.get_symbols():
        if sym.is_assigned() or sym.is_imported() or sym.is_namespace() or sym.is_parameter():
            module_all_defined.add(sym.get_name())

    mod_runtime_defs: set[str] = set(BUILTIN_NAMES) | wildcard_imports
    mod_tc_defs: set[str] = set()
    mod_bare_ann_defs: set[str] = set()
    tc_line_ranges: list[tuple[int, int]] = []

    def _collect_mod_expr_walrus(expr: ast.AST | None, target_set: set[str]) -> None:
        if expr is None:
            return
        for sub in ast.walk(expr):
            if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                target_set.add(sub.target.id)

    def _walk_mod_level_defs(stmts: list[ast.stmt], in_tc: bool) -> None:
        """Walk module-level statements (NOT descending into function/class bodies per `BUG-SW-184`), distinguishing runtime bindings from `if TYPE_CHECKING:` and bare `x: int`."""
        dst_set = mod_tc_defs if in_tc else mod_runtime_defs
        for node in stmts:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                dst_set.add(node.name)
                module_all_defined.add(node.name)
                continue
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    nm = alias.asname or alias.name.split(".")[0]
                    dst_set.add(nm)
                    module_all_defined.add(nm)
                continue
            if isinstance(node, ast.Assign):
                _collect_mod_expr_walrus(node.value, dst_set)
                for tg in node.targets:
                    t_names = _extract_assign_targets(tg)
                    dst_set.update(t_names)
                    module_all_defined.update(t_names)
                continue
            if isinstance(node, ast.AnnAssign):
                t_names = _extract_assign_targets(node.target)
                module_all_defined.update(t_names)
                if node.value is not None:
                    _collect_mod_expr_walrus(node.value, dst_set)
                    dst_set.update(t_names)
                elif not in_tc:
                    mod_bare_ann_defs.update(t_names)
                continue
            if isinstance(node, ast.AugAssign):
                t_names = _extract_assign_targets(node.target)
                dst_set.update(t_names)
                module_all_defined.update(t_names)
                continue
            if hasattr(ast, "TypeVar") and type(node).__name__ in ("TypeVar", "ParamSpec", "TypeVarTuple"):
                n_attr = getattr(node, "name", None)
                if isinstance(n_attr, str):
                    dst_set.add(n_attr)
                    module_all_defined.add(n_attr)
                continue
            if hasattr(ast, "TypeAlias") and isinstance(node, ast.TypeAlias):
                tid = getattr(getattr(node, "name", None), "id", None)
                if isinstance(tid, str):
                    dst_set.add(tid)
                    module_all_defined.add(tid)
                continue
            if isinstance(node, ast.If):
                tc_kind = _classify_type_checking_if(node)
                if tc_kind == "pos":
                    if node.body:
                        s_l = int(getattr(node.body[0], "lineno", getattr(node, "lineno", 0)) or 0)
                        e_l = int(getattr(node.body[-1], "end_lineno", s_l) or s_l)
                        tc_line_ranges.append((s_l, e_l))
                    _walk_mod_level_defs(node.body, True)
                    _walk_mod_level_defs(node.orelse, in_tc)
                    continue
                if tc_kind == "neg":
                    if node.orelse:
                        s_l = int(getattr(node.orelse[0], "lineno", getattr(node, "lineno", 0)) or 0)
                        e_l = int(getattr(node.orelse[-1], "end_lineno", s_l) or s_l)
                        tc_line_ranges.append((s_l, e_l))
                    _walk_mod_level_defs(node.body, in_tc)
                    _walk_mod_level_defs(node.orelse, True)
                    continue
                _collect_mod_expr_walrus(node.test, dst_set)
                _walk_mod_level_defs(node.body, in_tc)
                _walk_mod_level_defs(node.orelse, in_tc)
                continue
            if isinstance(node, (ast.For, ast.AsyncFor)):
                t_names = _extract_assign_targets(node.target)
                dst_set.update(t_names)
                module_all_defined.update(t_names)
                _walk_mod_level_defs(node.body, in_tc)
                _walk_mod_level_defs(node.orelse, in_tc)
                continue
            if isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if item.optional_vars is not None:
                        t_names = _extract_assign_targets(item.optional_vars)
                        dst_set.update(t_names)
                        module_all_defined.update(t_names)
                _walk_mod_level_defs(node.body, in_tc)
                continue
            if isinstance(node, ast.Match):
                for case in node.cases:
                    t_names = _extract_pattern_targets(case.pattern)
                    dst_set.update(t_names)
                    module_all_defined.update(t_names)
                    _walk_mod_level_defs(case.body, in_tc)
                continue
            for child_attr in ("body", "orelse", "finalbody", "handlers", "cases"):
                sub = getattr(node, child_attr, None)
                if isinstance(sub, list):
                    for item in sub:
                        if isinstance(item, ast.stmt):
                            _walk_mod_level_defs([item], in_tc)
                        elif isinstance(item, ast.ExceptHandler):
                            if item.name:
                                dst_set.add(item.name)
                                module_all_defined.add(item.name)
                            _walk_mod_level_defs(item.body, in_tc)
                        elif hasattr(item, "body") and isinstance(item.body, list):
                            _walk_mod_level_defs(item.body, in_tc)

    _walk_mod_level_defs(tree.body, False)
    mod_tc_only = mod_tc_defs - mod_runtime_defs
    mod_bare_ann_only = mod_bare_ann_defs - mod_runtime_defs
    module_runtime_defined = (module_all_defined - (mod_tc_only | mod_bare_ann_only)) | mod_runtime_defs

    def _in_tc_block(lno: int) -> bool:
        return any(s_l <= lno <= e_l for s_l, e_l in tc_line_ranges)

    # Pre-index AST scope nodes by qualified name and span for accurate line lookup & in-function TYPE_CHECKING guards
    scope_nodes: list[tuple[str, str, int, int, ast.AST]] = []

    def _index_ast_scopes(body: list[ast.stmt], prefix: str) -> None:
        for st in body:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                qn = f"{prefix}.{st.name}" if prefix else st.name
                decs = getattr(st, "decorator_list", None) or []
                start_l = min([int(getattr(st, "lineno", 1))] + [int(getattr(d, "lineno", 1)) for d in decs])
                end_l = int(getattr(st, "end_lineno", start_l) or start_l)
                scope_nodes.append((qn, st.name, start_l, end_l, st))
                _index_ast_scopes(st.body, qn)
            else:
                for attr in ("body", "orelse", "finalbody", "handlers", "cases"):
                    sub = getattr(st, attr, None)
                    if isinstance(sub, list):
                        for item in sub:
                            if isinstance(item, ast.stmt):
                                _index_ast_scopes([item], prefix)
                            elif hasattr(item, "body") and isinstance(item.body, list):
                                _index_ast_scopes(item.body, prefix)

    _index_ast_scopes(tree.body, "")

    def _runtime_load_lines_in_fn(fn_node: ast.AST, sname: str) -> list[int]:
        """Collect runtime `Name(Load)` line numbers for `sname` in `fn_node.body`, skipping nested defs and `if TYPE_CHECKING:` blocks."""
        lines_found: list[int] = []

        def _walk_expr(ex: ast.AST | None) -> None:
            if ex is None:
                return
            if isinstance(ex, ast.Name) and isinstance(ex.ctx, ast.Load) and ex.id == sname:
                lines_found.append(int(getattr(ex, "lineno", 0) or 0))
                return
            for ch in ast.iter_child_nodes(ex):
                _walk_expr(ch)

        def _walk_stmts(stmts: list[ast.stmt]) -> None:
            for st in stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(st, ast.If):
                    tc_kind = _classify_type_checking_if(st)
                    if tc_kind == "pos":
                        _walk_stmts(st.orelse)
                        continue
                    if tc_kind == "neg":
                        _walk_stmts(st.body)
                        continue
                    _walk_expr(st.test)
                    _walk_stmts(st.body)
                    _walk_stmts(st.orelse)
                    continue
                if isinstance(st, ast.AnnAssign):
                    if st.value is not None:
                        _walk_expr(st.value)
                    continue
                for ch in ast.iter_child_nodes(st):
                    if isinstance(ch, ast.stmt):
                        _walk_stmts([ch])
                    elif isinstance(ch, ast.ExceptHandler):
                        _walk_expr(ch.type)
                        _walk_stmts(ch.body)
                    elif hasattr(ch, "body") and isinstance(ch.body, list):
                        if hasattr(ch, "guard") and ch.guard is not None:
                            _walk_expr(ch.guard)
                        _walk_stmts(ch.body)
                    elif isinstance(ch, ast.expr):
                        _walk_expr(ch)

        fn_body = getattr(fn_node, "body", None)
        if isinstance(fn_body, list):
            _walk_stmts(fn_body)
        return lines_found

    _IGNORED_DUNDERS = {
        "_",
        "__name__",
        "__file__",
        "__doc__",
        "__package__",
        "__loader__",
        "__spec__",
        "__annotations__",
        "__builtins__",
        "__cached__",
        "__path__",
        "__class__",
        "__classdict__",
        "__annotate__",
        "__all__",
        "__debug__",
    }
    unresolved_scopes: dict[tuple[str, str], tuple[str, int, bool]] = {}

    def _walk_st(table: symtable.SymbolTable, enclosing_defs: set[str], parent_qn: str) -> None:
        tbl_type = table.get_type()
        tbl_name = table.get_name()
        tbl_lno = int(table.get_lineno() or 1)
        if tbl_type == "module":
            cur_qn = "top"
        elif parent_qn in ("", "top"):
            cur_qn = tbl_name
        else:
            cur_qn = f"{parent_qn}.{tbl_name}"

        local_defs = set(enclosing_defs)
        class_defs: set[str] = set()
        is_module_scope = tbl_type == "module"
        is_class_scope = tbl_type == "class"
        is_fn_scope = tbl_type == "function"
        in_tc = _in_tc_block(tbl_lno)

        for sym in table.get_symbols():
            if sym.is_local() or sym.is_parameter() or sym.is_imported():
                if is_class_scope:
                    class_defs.add(sym.get_name())
                elif not is_module_scope:
                    local_defs.add(sym.get_name())

        allowed_mod = module_runtime_defined if (is_fn_scope and not in_tc) else module_all_defined

        for sym in table.get_symbols():
            sname = sym.get_name()
            if (
                sname.startswith(".")
                or sname in _IGNORED_DUNDERS
                or (sname == "__conditional_annotations__" and not has_explicit_cond_ann)
                or bool(re.match(r"^_[A-Za-z0-9]+__", sname))
            ):
                continue
            if not (sym.is_referenced() and (sym.is_global() or sym.is_free())):
                continue
            if sym.is_declared_global():
                # Explicit `global x` resolves exclusively against module bindings + builtins, NOT enclosing function locals!
                is_missing = sname not in allowed_mod and not sym.is_assigned()
            else:
                is_missing = sname not in allowed_mod and sname not in local_defs
            if is_missing:
                is_tc_only_hit = is_fn_scope and not in_tc and (sname in mod_tc_only)
                unresolved_scopes.setdefault((cur_qn, sname), (tbl_name, tbl_lno, is_tc_only_hit))

        for child in table.get_children():
            child_defs = (local_defs | class_defs) if (is_class_scope and child.get_type() == "annotation") else local_defs
            _walk_st(child, child_defs, cur_qn)

    _walk_st(top_st, set(), "")
    if not unresolved_scopes:
        return {}

    resolved: dict[tuple[str, str], tuple[str, int]] = {}
    for (sc_qn, sname), (sc_name, sc_lno, is_tc_only_hit) in unresolved_scopes.items():
        best_lno = 0
        matched: list[tuple[str, str, int, int, ast.AST]] = []
        if sc_qn != "top":
            matched = [sn for sn in scope_nodes if sn[0] == sc_qn and (sn[2] - 2 <= sc_lno <= sn[3] + 1)]
            if not matched:
                matched = [sn for sn in scope_nodes if sn[1] == sc_name and (sn[2] - 2 <= sc_lno <= sn[3] + 1)]
            if not matched:
                matched = [sn for sn in scope_nodes if sn[0] == sc_qn or sn[1] == sc_name]
        if is_tc_only_hit and matched:
            rt_loads = _runtime_load_lines_in_fn(matched[0][4], sname)
            if not rt_loads:
                # Only referenced inside an `if TYPE_CHECKING:` branch inside this function -> valid!
                continue
            best_lno = min(rt_loads)
        elif matched:
            for _, _, _, _, snode in matched:
                loads = [
                    int(getattr(sub, "lineno", 0) or 0)
                    for sub in _cached_ast.walk(snode)
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id == sname
                ]
                if loads:
                    best_lno = min(loads)
                    break
        if not best_lno:
            all_loads = [
                int(getattr(sub, "lineno", 0) or 0)
                for sub in _cached_ast.walk(tree)
                if isinstance(sub, ast.Name)
                and isinstance(sub.ctx, ast.Load)
                and sub.id == sname
                and int(getattr(sub, "lineno", 0) or 0) >= sc_lno
            ]
            if not all_loads:
                all_loads = [
                    int(getattr(sub, "lineno", 0) or 0)
                    for sub in _cached_ast.walk(tree)
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id == sname
                ]
            best_lno = min(all_loads) if all_loads else sc_lno
        resolved[(sc_qn, sname)] = (sc_name, best_lno)
    return resolved


def _unresolved_globals_with_scope_lines(
    src: str, filename: str = "<module>", repo_root: Path | None = None
) -> dict[str, tuple[str, int]]:
    """Return `symbol_name -> (scope_name, exact_load_lineno)` for unresolved global/free names (`BUG-SW-04`, `BUG-SW-42`)."""
    fn_str = str(filename)
    use_cache = repo_root is None
    digest = hashlib.blake2b(src.encode("utf-8", errors="replace"), digest_size=16).digest()
    fn_hash = hashlib.blake2b(os.fsencode(fn_str), digest_size=8).hexdigest()
    mem_key = (digest, f"py{_PY_VER}:s{_UNDEF_SCHEMA_V}:{fn_str}")
    disk_key = f"undef:py{_PY_VER}:s{_UNDEF_SCHEMA_V}:{digest.hex()}:{fn_hash}"
    if use_cache:
        hit = _UNDEF_GLOBALS_CACHE.get(mem_key)
        if hit is not None:
            _UNDEF_GLOBALS_CACHE.move_to_end(mem_key)
            return dict(hit)
        disk_hit = _repo_jit_cache_get(disk_key)
        if isinstance(disk_hit, dict):
            cached_res = {
                str(k): (str(v[0]), int(v[1]))
                for k, v in disk_hit.items()
                if isinstance(v, list) and len(v) == 2
            }
            _lru_put(_UNDEF_GLOBALS_CACHE, mem_key, cached_res, max_size=_UNDEF_CACHE_MAX)
            return dict(cached_res)

    by_scope = _unresolved_globals_by_scope(src, fn_str, repo_root=repo_root)
    collapsed: dict[str, tuple[str, int]] = {}
    for (_sc_qn, sname), (sc_name, lno) in sorted(by_scope.items(), key=lambda kv: kv[1][1]):
        if sname not in collapsed:
            collapsed[sname] = (sc_name, lno)

    if use_cache:
        _lru_put(_UNDEF_GLOBALS_CACHE, mem_key, dict(collapsed), max_size=_UNDEF_CACHE_MAX)
        _repo_jit_cache_put(disk_key, "undef", {k: [v[0], int(v[1])] for k, v in collapsed.items()})
    return collapsed


_STDLIB_SYMBOL_MODULES: dict[str, str] = {
    "partial": "functools",
    "wraps": "functools",
    "lru_cache": "functools",
    "cached_property": "functools",
    "reduce": "functools",
    "dataclass": "dataclasses",
    "field": "dataclasses",
    "defaultdict": "collections",
    "deque": "collections",
    "Counter": "collections",
    "OrderedDict": "collections",
    "Annotated": "typing",
    "Any": "typing",
    "Callable": "typing",
    "Literal": "typing",
    "Optional": "typing",
    "Sequence": "typing",
    "TypeAliasType": "typing",
    "Union": "typing",
}


def _resolve_undefined_import_hint(repo_root: Path, nm: str) -> str:
    """Return a zero-guesswork repo-submodule or stdlib import hint when unambiguous (`BUG-SW-42`, `OPT-01`)."""
    if nm.isidentifier() and nm.islower():
        matches: list[str] = []
        target_fname = f"{nm}.py"
        root_resolved = repo_root.resolve()
        for cur_dir, dirnames, filenames in os.walk(root_resolved):
            dirnames[:] = [
                d
                for d in dirnames
                if d not in SKIP_DIRS
                and d not in {"tests", "docs", "docs_src", "benchmarks", "examples"}
                and not d.startswith(".")
            ]
            if target_fname in filenames:
                rel_c = (Path(cur_dir) / target_fname).relative_to(root_resolved).as_posix()
                matches.append(rel_c)
                if len(matches) > 2:
                    break
        if len(matches) == 1:
            m_clean = matches[0][:-3] if matches[0].endswith(".py") else matches[0]
            if m_clean.startswith(("src/", "lib/")):
                m_clean = m_clean.split("/", 1)[1]
            m_parts = [pt for pt in m_clean.split("/") if pt]
            imp_clause = (
                f" -> import via: from {'.'.join(m_parts[:-1])} import {nm}"
                if len(m_parts) >= 2
                else f" -> import via: import {nm}"
            )
            return f" (repo module exists: {matches[0]}{imp_clause})"
    std_mod = _STDLIB_SYMBOL_MODULES.get(nm)
    if std_mod:
        return f" (stdlib hint: from {std_mod} import {nm})"
    return ""


def _unresolved_globals_via_symtable(src: str, filename: str = "<module>") -> set[str]:
    """Use CPython's lexical `symtable` compiler pass to find genuinely unresolved global/free names (`BUG-SW-04`)."""
    return set(_unresolved_globals_with_scope_lines(src, filename).keys())


def _attr_chain(expr: ast.expr) -> tuple[str, ...] | None:
    parts: list[str] = []
    cur: ast.expr = expr
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return tuple(parts)
    return None


def _collect_local_non_import_binds(body: list[ast.stmt]) -> set[str]:
    """Collect names bound in a scope body by non-import statements (params handled separately), without descending into nested defs/classes/lambdas/comprehensions."""
    bound: set[str] = set()
    non_local: set[str] = set()

    def _walk(node: ast.AST) -> None:
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            non_local.update(node.names)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
            return
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Lambda)):
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for sub in ast.walk(node):
                if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                    bound.add(sub.target.id)
            return
        if isinstance(node, ast.Assign):
            for tg in node.targets:
                bound.update(_extract_assign_targets(tg))
            _walk(node.value)
            return
        if isinstance(node, ast.AnnAssign):
            if node.value is not None:
                bound.update(_extract_assign_targets(node.target))
                _walk(node.value)
            return
        if isinstance(node, ast.AugAssign):
            bound.update(_extract_assign_targets(node.target))
            _walk(node.value)
            return
        if isinstance(node, (ast.For, ast.AsyncFor)):
            bound.update(_extract_assign_targets(node.target))
            _walk(node.iter)
            for s in node.body:
                _walk(s)
            for s in node.orelse:
                _walk(s)
            return
        if isinstance(node, (ast.With, ast.AsyncWith)):
            for it in node.items:
                _walk(it.context_expr)
                if it.optional_vars is not None:
                    bound.update(_extract_assign_targets(it.optional_vars))
            for s in node.body:
                _walk(s)
            return
        if isinstance(node, ast.ExceptHandler):
            if node.name:
                bound.add(node.name)
            for s in node.body:
                _walk(s)
            return
        if isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
            bound.add(node.target.id)
            _walk(node.value)
            return
        if isinstance(node, ast.Match):
            _walk(node.subject)
            for case in node.cases:
                bound.update(_extract_pattern_targets(case.pattern))
                for s in case.body:
                    _walk(s)
            return
        for ch in ast.iter_child_nodes(node):
            _walk(ch)

    for st in body:
        _walk(st)
    return bound - non_local


def _fn_param_names(args: ast.arguments) -> set[str]:
    names = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    if args.vararg:
        names.add(args.vararg.arg)
    if args.kwarg:
        names.add(args.kwarg.arg)
    return names


def _unresolved_local_module_attrs(
    repo_root: Path,
    src: str,
    rel: str,
    *,
    base_ref: str | None = None,
) -> dict[tuple[str, str], tuple[str, int]]:
    """Detect `params.Json` (`AttributeError` on imported local repo module) with lexical-scope shadowing, dotted `import pkg.helper`, and `src/`/`lib/` support."""
    try:
        tree = ast.parse(src, filename=rel)
    except (SyntaxError, RecursionError):
        return {}
    root_res = repo_root.resolve()
    cur_dir = (root_res / rel).resolve().parent
    exports_cache: dict[str, set[str] | None] = {}

    def _load_exports(mod_rel: str, abs_p: Path | None) -> set[str] | None:
        if mod_rel in exports_cache:
            return exports_cache[mod_rel]
        if base_ref is not None:
            status, mod_src = _read_git_blob_text(root_res, base_ref, mod_rel)
            exp = _module_exported_names_from_src(mod_src, filename=mod_rel) if status == "ok" else None
        else:
            exp = _module_exported_names(abs_p) if abs_p is not None else None
        exports_cache[mod_rel] = exp
        return exp

    def _bind_import_node(
        node: ast.Import | ast.ImportFrom,
        chain_map: dict[tuple[str, ...], tuple[str, set[str]]],
    ) -> None:
        if isinstance(node, ast.ImportFrom) and (node.module or node.level >= 1):
            base_parts = node.module.split(".") if node.module else []
            for al in node.names:
                if al.name == "*":
                    continue
                resolved = _resolve_local_module_rel(
                    root_res, [*base_parts, al.name], cur_dir=cur_dir, level=node.level, base_ref=base_ref
                )
                if resolved is not None:
                    mod_rel, abs_p = resolved
                    exp = _load_exports(mod_rel, abs_p)
                    if exp is not None:
                        chain_map[(al.asname or al.name,)] = (mod_rel, exp)
        elif isinstance(node, ast.Import):
            for al in node.names:
                parts = [pt for pt in al.name.split(".") if pt]
                if not parts:
                    continue
                resolved = _resolve_local_module_rel(root_res, parts, cur_dir=cur_dir, level=0, base_ref=base_ref)
                if resolved is not None:
                    mod_rel, abs_p = resolved
                    exp = _load_exports(mod_rel, abs_p)
                    if exp is not None:
                        key = (al.asname,) if al.asname else tuple(parts)
                        chain_map[key] = (mod_rel, exp)

    bad: dict[tuple[str, str], tuple[str, int]] = {}

    def _drop_shadowed(
        chain_map: dict[tuple[str, ...], tuple[str, set[str]]],
        shadowed: set[str],
    ) -> dict[tuple[str, ...], tuple[str, set[str]]]:
        if not shadowed:
            return dict(chain_map)
        return {k: v for k, v in chain_map.items() if k[0] not in shadowed}

    def _scan_expr(expr: ast.AST | None, chain_map: dict[tuple[str, ...], tuple[str, set[str]]]) -> None:
        if expr is None or not chain_map:
            return
        if isinstance(expr, ast.Lambda):
            for dflt in expr.args.defaults:
                _scan_expr(dflt, chain_map)
            for kdflt in expr.args.kw_defaults:
                if kdflt is not None:
                    _scan_expr(kdflt, chain_map)
            _scan_expr(expr.body, _drop_shadowed(chain_map, _fn_param_names(expr.args)))
            return
        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            cur_map = dict(chain_map)
            for gen in expr.generators:
                _scan_expr(gen.iter, cur_map)
                cur_map = _drop_shadowed(cur_map, _extract_assign_targets(gen.target))
                for if_c in gen.ifs:
                    _scan_expr(if_c, cur_map)
            if isinstance(expr, ast.DictComp):
                _scan_expr(expr.key, cur_map)
                _scan_expr(expr.value, cur_map)
            else:
                _scan_expr(expr.elt, cur_map)
            return
        if (
            isinstance(expr, ast.Attribute)
            and isinstance(expr.ctx, ast.Load)
            and not expr.attr.startswith("__")
        ):
            chain = _attr_chain(expr.value)
            if chain is not None and chain in chain_map:
                mod_rel, exp = chain_map[chain]
                if expr.attr not in exp:
                    bad.setdefault((".".join(chain), expr.attr), (mod_rel, int(getattr(expr, "lineno", 0) or 0)))
                return
        for ch in ast.iter_child_nodes(expr):
            _scan_expr(ch, chain_map)

    def _scan_stmts(stmts: list[ast.stmt], chain_map: dict[tuple[str, ...], tuple[str, set[str]]]) -> None:
        cur_map = dict(chain_map)
        # First bind imports visible in this block's immediate control flow
        for st in _iter_block_defs(stmts):
            if isinstance(st, (ast.Import, ast.ImportFrom)):
                _bind_import_node(st, cur_map)
        for st in stmts:
            if isinstance(st, (ast.Import, ast.ImportFrom)):
                _bind_import_node(st, cur_map)
            elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in st.decorator_list:
                    _scan_expr(dec, cur_map)
                for dflt in st.args.defaults:
                    _scan_expr(dflt, cur_map)
                for kdflt in st.args.kw_defaults:
                    if kdflt is not None:
                        _scan_expr(kdflt, cur_map)
                shadowed = _fn_param_names(st.args) | _collect_local_non_import_binds(st.body)
                fn_map = _drop_shadowed(cur_map, shadowed)
                _scan_stmts(st.body, fn_map)
            elif isinstance(st, ast.ClassDef):
                for dec in st.decorator_list:
                    _scan_expr(dec, cur_map)
                for base in st.bases:
                    _scan_expr(base, cur_map)
                for kw in st.keywords:
                    _scan_expr(kw.value, cur_map)
                cls_map = _drop_shadowed(cur_map, _collect_local_non_import_binds(st.body))
                _scan_stmts(st.body, cls_map)
            elif isinstance(st, ast.If):
                _scan_expr(st.test, cur_map)
                _scan_stmts(st.body, cur_map)
                _scan_stmts(st.orelse, cur_map)
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                _scan_expr(st.iter, cur_map)
                loop_map = _drop_shadowed(cur_map, _extract_assign_targets(st.target))
                _scan_stmts(st.body, loop_map)
                _scan_stmts(st.orelse, cur_map)
            elif isinstance(st, ast.While):
                _scan_expr(st.test, cur_map)
                _scan_stmts(st.body, cur_map)
                _scan_stmts(st.orelse, cur_map)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                w_map = dict(cur_map)
                for it in st.items:
                    _scan_expr(it.context_expr, w_map)
                    if it.optional_vars is not None:
                        w_map = _drop_shadowed(w_map, _extract_assign_targets(it.optional_vars))
                _scan_stmts(st.body, w_map)
            elif isinstance(st, (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)):
                _scan_stmts(st.body, cur_map)
                for h in st.handlers:
                    if h.type is not None:
                        _scan_expr(h.type, cur_map)
                    h_map = _drop_shadowed(cur_map, {h.name}) if h.name else cur_map
                    _scan_stmts(h.body, h_map)
                _scan_stmts(st.orelse, cur_map)
                _scan_stmts(st.finalbody, cur_map)
            elif isinstance(st, ast.Match):
                _scan_expr(st.subject, cur_map)
                for case in st.cases:
                    c_map = _drop_shadowed(cur_map, _extract_pattern_targets(case.pattern))
                    if case.guard is not None:
                        _scan_expr(case.guard, c_map)
                    _scan_stmts(case.body, c_map)
            else:
                if isinstance(st, ast.Assign):
                    _scan_expr(st.value, cur_map)
                    for tg in st.targets:
                        cur_map = _drop_shadowed(cur_map, _extract_assign_targets(tg))
                elif isinstance(st, ast.AnnAssign):
                    _scan_expr(st.annotation, cur_map)
                    if st.value is not None:
                        _scan_expr(st.value, cur_map)
                        cur_map = _drop_shadowed(cur_map, _extract_assign_targets(st.target))
                else:
                    for ch in ast.iter_child_nodes(st):
                        if isinstance(ch, ast.expr):
                            _scan_expr(ch, cur_map)

    try:
        _scan_stmts(tree.body, {})
    except RecursionError:
        return {}
    return bad


_SAFE_STDLIB_ATTR_MODULES = (
    "types",
    "typing",
    "inspect",
    "functools",
    "collections",
    "collections.abc",
    "dataclasses",
    "enum",
    "re",
    "os",
    "sys",
    "pathlib",
    "itertools",
    "contextlib",
    "json",
    "math",
    "copy",
)


def _extract_hasattr_guards(test: ast.expr) -> tuple[set[tuple[str, str]], set[tuple[str, str]], bool]:
    """Extract `(pos_guards, neg_guards, is_env_guard)` from a boolean condition expression."""
    pos_g: set[tuple[str, str]] = set()
    neg_g: set[tuple[str, str]] = set()
    env_g = False

    def _is_env_expr(ex: ast.AST) -> bool:
        for sub in ast.walk(ex):
            if (
                isinstance(sub, ast.Attribute)
                and isinstance(sub.value, ast.Name)
                and ((sub.value.id == "sys" and sub.attr in ("platform", "version_info")) or (sub.value.id == "os" and sub.attr == "name"))
            ):
                return True
        return False

    if _is_env_expr(test):
        env_g = True

    def _parse_hasattr(call: ast.AST) -> tuple[str, str] | None:
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "hasattr"
            and len(call.args) >= 2
            and isinstance(call.args[0], ast.Name)
            and isinstance(call.args[1], ast.Constant)
            and isinstance(call.args[1].value, str)
        ):
            return (call.args[0].id, call.args[1].value)
        return None

    def _walk_cond(ex: ast.expr, negated: bool) -> None:
        ha = _parse_hasattr(ex)
        if ha is not None:
            (neg_g if negated else pos_g).add(ha)
            return
        if isinstance(ex, ast.UnaryOp) and isinstance(ex.op, ast.Not):
            _walk_cond(ex.operand, not negated)
            return
        if isinstance(ex, ast.BoolOp) and (
            (isinstance(ex.op, ast.And) and not negated) or (isinstance(ex.op, ast.Or) and negated)
        ):
            for val in ex.values:
                _walk_cond(val, negated)

    _walk_cond(test, False)
    return pos_g, neg_g, env_g


def _stmts_terminate(stmts: list[ast.stmt]) -> bool:
    if not stmts:
        return False
    last = stmts[-1]
    if isinstance(last, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
        return True
    if isinstance(last, ast.If) and last.orelse:
        return _stmts_terminate(last.body) and _stmts_terminate(last.orelse)
    return False


def _unresolved_stdlib_module_attrs(src: str, filename: str = "<module>") -> dict[tuple[str, str], tuple[str, int, str]]:
    """Catch hallucinated stdlib module placement (`types.TypeAliasType` or `getattr(types, 'TypeAliasType', ...)` when it lives in `typing`, `BUG-SW-112`) with lexical scoping & `hasattr`/`sys.platform`/`sys.version_info` guards."""
    import importlib

    try:
        tree = ast.parse(src, filename=filename)
    except (SyntaxError, RecursionError):
        return {}

    safe_set = set(_SAFE_STDLIB_ATTR_MODULES)
    loaded_mods: dict[str, object] = {}

    def _get_std_mod(mod_name: str) -> object | None:
        if mod_name in loaded_mods:
            return loaded_mods[mod_name]
        try:
            obj = importlib.import_module(mod_name)
        except Exception:
            return None
        loaded_mods[mod_name] = obj
        return obj

    peer_mods: list[tuple[str, object]] = []
    for m_nm in ("typing", "types", "inspect", "functools", "collections.abc", "dataclasses", "enum"):
        obj = _get_std_mod(m_nm)
        if obj is not None:
            peer_mods.append((m_nm, obj))

    def _find_peer_home(attr_nm: str, wrong_mod: str) -> str:
        for pm_nm, pm_obj in peer_mods:
            if pm_nm != wrong_mod and hasattr(pm_obj, attr_nm):
                return pm_nm
        return ""

    bad: dict[tuple[str, str], tuple[str, int, str]] = {}

    def _bind_std_import(node: ast.Import, alias_map: dict[str, tuple[str, object]]) -> None:
        for al in node.names:
            if al.name in safe_set and ("." not in al.name or al.asname):
                mod_obj = _get_std_mod(al.name)
                if mod_obj is not None:
                    bound = al.asname if al.asname else al.name.split(".", 1)[0]
                    alias_map[bound] = (al.name, mod_obj)

    def _drop_shadowed(
        alias_map: dict[str, tuple[str, object]],
        shadowed: set[str],
    ) -> dict[str, tuple[str, object]]:
        if not shadowed:
            return dict(alias_map)
        return {k: v for k, v in alias_map.items() if k not in shadowed}

    def _scan_expr(
        expr: ast.AST | None,
        alias_map: dict[str, tuple[str, object]],
        guarded: set[tuple[str, str]],
        in_env_guard: bool,
    ) -> None:
        if expr is None or not alias_map:
            return
        if isinstance(expr, ast.Lambda):
            for dflt in expr.args.defaults:
                _scan_expr(dflt, alias_map, guarded, in_env_guard)
            for kdflt in expr.args.kw_defaults:
                if kdflt is not None:
                    _scan_expr(kdflt, alias_map, guarded, in_env_guard)
            _scan_expr(expr.body, _drop_shadowed(alias_map, _fn_param_names(expr.args)), guarded, in_env_guard)
            return
        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            cur_map = dict(alias_map)
            for gen in expr.generators:
                _scan_expr(gen.iter, cur_map, guarded, in_env_guard)
                cur_map = _drop_shadowed(cur_map, _extract_assign_targets(gen.target))
                for if_c in gen.ifs:
                    _scan_expr(if_c, cur_map, guarded, in_env_guard)
            if isinstance(expr, ast.DictComp):
                _scan_expr(expr.key, cur_map, guarded, in_env_guard)
                _scan_expr(expr.value, cur_map, guarded, in_env_guard)
            else:
                _scan_expr(expr.elt, cur_map, guarded, in_env_guard)
            return
        if isinstance(expr, ast.IfExp):
            _scan_expr(expr.test, alias_map, guarded, in_env_guard)
            pos_g, neg_g, env_g = _extract_hasattr_guards(expr.test)
            _scan_expr(expr.body, alias_map, guarded | pos_g, in_env_guard or env_g)
            _scan_expr(expr.orelse, alias_map, guarded | neg_g, in_env_guard or env_g)
            return
        if isinstance(expr, ast.BoolOp):
            cur_g = set(guarded)
            cur_env = in_env_guard
            for val in expr.values:
                _scan_expr(val, alias_map, cur_g, cur_env)
                pos_g, neg_g, env_g = _extract_hasattr_guards(val)
                if isinstance(expr.op, ast.And):
                    cur_g |= pos_g
                elif isinstance(expr.op, ast.Or):
                    cur_g |= neg_g
                cur_env = cur_env or env_g
            return
        if (
            isinstance(expr, ast.Attribute)
            and isinstance(expr.ctx, ast.Load)
            and isinstance(expr.value, ast.Name)
            and expr.value.id in alias_map
            and not expr.attr.startswith("_")
        ):
            if not in_env_guard and (expr.value.id, expr.attr) not in guarded:
                mod_nm, mod_obj = alias_map[expr.value.id]
                if not hasattr(mod_obj, expr.attr):
                    bad.setdefault(
                        (expr.value.id, expr.attr),
                        (mod_nm, int(getattr(expr, "lineno", 0) or 0), _find_peer_home(expr.attr, mod_nm)),
                    )
            return
        if (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Name)
            and expr.func.id in ("getattr", "hasattr")
            and len(expr.args) >= 2
            and isinstance(expr.args[0], ast.Name)
            and expr.args[0].id in alias_map
            and isinstance(expr.args[1], ast.Constant)
            and isinstance(expr.args[1].value, str)
        ):
            attr_nm = expr.args[1].value
            if attr_nm and not attr_nm.startswith("_") and not in_env_guard:
                mod_nm, mod_obj = alias_map[expr.args[0].id]
                if not hasattr(mod_obj, attr_nm):
                    peer_home = _find_peer_home(attr_nm, mod_nm)
                    if peer_home:
                        bad.setdefault(
                            (expr.args[0].id, attr_nm),
                            (mod_nm, int(getattr(expr, "lineno", 0) or 0), peer_home),
                        )
        for ch in ast.iter_child_nodes(expr):
            _scan_expr(ch, alias_map, guarded, in_env_guard)

    def _scan_stmts(
        stmts: list[ast.stmt],
        alias_map: dict[str, tuple[str, object]],
        guarded: set[tuple[str, str]],
        in_env_guard: bool,
    ) -> None:
        cur_map = dict(alias_map)
        cur_g = set(guarded)
        cur_env = in_env_guard
        for st in _iter_block_defs(stmts):
            if isinstance(st, ast.Import):
                _bind_std_import(st, cur_map)
        for st in stmts:
            if isinstance(st, ast.Import):
                _bind_std_import(st, cur_map)
            elif isinstance(st, ast.ImportFrom):
                # Rebinding an alias via `from x import os` shadows stdlib `os`
                for al in st.names:
                    if al.name != "*":
                        cur_map.pop(al.asname or al.name, None)
            elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in st.decorator_list:
                    _scan_expr(dec, cur_map, cur_g, cur_env)
                for dflt in st.args.defaults:
                    _scan_expr(dflt, cur_map, cur_g, cur_env)
                for kdflt in st.args.kw_defaults:
                    if kdflt is not None:
                        _scan_expr(kdflt, cur_map, cur_g, cur_env)
                shadowed = _fn_param_names(st.args) | _collect_local_non_import_binds(st.body)
                fn_map = _drop_shadowed(cur_map, shadowed)
                _scan_stmts(st.body, fn_map, cur_g, cur_env)
            elif isinstance(st, ast.ClassDef):
                for dec in st.decorator_list:
                    _scan_expr(dec, cur_map, cur_g, cur_env)
                for base in st.bases:
                    _scan_expr(base, cur_map, cur_g, cur_env)
                for kw in st.keywords:
                    _scan_expr(kw.value, cur_map, cur_g, cur_env)
                cls_map = _drop_shadowed(cur_map, _collect_local_non_import_binds(st.body))
                _scan_stmts(st.body, cls_map, cur_g, cur_env)
            elif isinstance(st, ast.If):
                _scan_expr(st.test, cur_map, cur_g, cur_env)
                pos_g, neg_g, env_g = _extract_hasattr_guards(st.test)
                _scan_stmts(st.body, cur_map, cur_g | pos_g, cur_env or env_g)
                _scan_stmts(st.orelse, cur_map, cur_g | neg_g, cur_env or env_g)
                # Dominating guard: `if not hasattr(mod, "attr"): return/raise` guards subsequent statements
                if neg_g and _stmts_terminate(st.body) and not st.orelse:
                    cur_g |= neg_g
                elif pos_g and _stmts_terminate(st.orelse):
                    cur_g |= pos_g
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                _scan_expr(st.iter, cur_map, cur_g, cur_env)
                loop_map = _drop_shadowed(cur_map, _extract_assign_targets(st.target))
                _scan_stmts(st.body, loop_map, cur_g, cur_env)
                _scan_stmts(st.orelse, cur_map, cur_g, cur_env)
            elif isinstance(st, ast.While):
                _scan_expr(st.test, cur_map, cur_g, cur_env)
                pos_g, _neg_g, env_g = _extract_hasattr_guards(st.test)
                _scan_stmts(st.body, cur_map, cur_g | pos_g, cur_env or env_g)
                _scan_stmts(st.orelse, cur_map, cur_g, cur_env)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                w_map = dict(cur_map)
                for it in st.items:
                    _scan_expr(it.context_expr, w_map, cur_g, cur_env)
                    if it.optional_vars is not None:
                        w_map = _drop_shadowed(w_map, _extract_assign_targets(it.optional_vars))
                _scan_stmts(st.body, w_map, cur_g, cur_env)
            elif isinstance(st, (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)):
                catches_attr_err = any(
                    h.type is None
                    or any(isinstance(sub, ast.Name) and sub.id == "AttributeError" for sub in ast.walk(h.type))
                    for h in st.handlers
                )
                _scan_stmts(st.body, cur_map, cur_g, cur_env or catches_attr_err)
                for h in st.handlers:
                    if h.type is not None:
                        _scan_expr(h.type, cur_map, cur_g, cur_env)
                    h_map = _drop_shadowed(cur_map, {h.name}) if h.name else cur_map
                    _scan_stmts(h.body, h_map, cur_g, cur_env)
                _scan_stmts(st.orelse, cur_map, cur_g, cur_env)
                _scan_stmts(st.finalbody, cur_map, cur_g, cur_env)
            elif isinstance(st, ast.Match):
                _scan_expr(st.subject, cur_map, cur_g, cur_env)
                for case in st.cases:
                    c_map = _drop_shadowed(cur_map, _extract_pattern_targets(case.pattern))
                    if case.guard is not None:
                        _scan_expr(case.guard, c_map, cur_g, cur_env)
                    _scan_stmts(case.body, c_map, cur_g, cur_env)
            else:
                if isinstance(st, ast.Assign):
                    _scan_expr(st.value, cur_map, cur_g, cur_env)
                    for tg in st.targets:
                        cur_map = _drop_shadowed(cur_map, _extract_assign_targets(tg))
                elif isinstance(st, ast.AnnAssign):
                    _scan_expr(st.annotation, cur_map, cur_g, cur_env)
                    if st.value is not None:
                        _scan_expr(st.value, cur_map, cur_g, cur_env)
                        cur_map = _drop_shadowed(cur_map, _extract_assign_targets(st.target))
                else:
                    for ch in ast.iter_child_nodes(st):
                        if isinstance(ch, ast.expr):
                            _scan_expr(ch, cur_map, cur_g, cur_env)

    try:
        _scan_stmts(tree.body, {}, set(), False)
    except RecursionError:
        return {}
    return bad


def check_newly_introduced_undefined_names(repo_root: Path, rel: str) -> list[str]:
    """Compare post-edit `symtable` unresolved names, local module attrs, base-free `self.<attr>`, deleted public class APIs, `@property` arities, zero-arg `Doc()`, and `UnboundLocalError` local init removals against baseline."""
    p = repo_root / rel
    try:
        cur_src = _decode_python_bytes(p.read_bytes())
    except OSError:
        return []

    base_ref = _baseline_ref(repo_root)
    base_status, base_src = _read_git_blob_text(repo_root, base_ref, rel)
    if base_status == "error":
        # Git failure or timeout: skip unreliable baseline subtraction instead of reporting pre-existing defects as newly introduced
        return []

    cur_undef_by_scope = _unresolved_globals_by_scope(cur_src, rel, repo_root=repo_root)
    cur_mod_bad = _unresolved_local_module_attrs(repo_root, cur_src, rel)
    cur_std_bad = _unresolved_stdlib_module_attrs(cur_src, rel)
    cur_self_bad = _undefined_basefree_self_attrs(cur_src, rel)
    cur_cls_pub = _public_class_members(cur_src, rel)
    cur_fn_prof = _fn_local_init_profile(cur_src, rel)
    cur_prop_bad = _invalid_property_arities(cur_src, rel)
    cur_zero_doc = _zero_arg_doc_calls(cur_src, rel)

    base_undef_by_scope = (
        _unresolved_globals_by_scope(base_src, rel, repo_root=repo_root, base_ref=base_ref) if base_src else {}
    )
    base_mod_bad = (
        set(_unresolved_local_module_attrs(repo_root, base_src, rel, base_ref=base_ref).keys()) if base_src else set()
    )
    base_std_bad = set(_unresolved_stdlib_module_attrs(base_src, rel).keys()) if base_src else set()
    base_self_bad = set(_undefined_basefree_self_attrs(base_src, rel).keys()) if base_src else set()
    base_cls_pub = _public_class_members(base_src, rel) if base_src else {}
    base_fn_prof = _fn_local_init_profile(base_src, rel) if base_src else {}
    base_prop_bad = set(_invalid_property_arities(base_src, rel).keys()) if base_src else set()
    base_zero_doc = _zero_arg_doc_calls(base_src, rel) if base_src else []

    added_undef_keys = sorted(
        cur_undef_by_scope.keys() - base_undef_by_scope.keys(),
        key=lambda k: (cur_undef_by_scope[k][1], k[0], k[1]),
    )
    added_mod_bad = [k for k in cur_mod_bad if k not in base_mod_bad]
    added_std_bad = [k for k in cur_std_bad if k not in base_std_bad]
    added_self_bad = [k for k in cur_self_bad if k not in base_self_bad]
    added_prop_bad = [k for k in cur_prop_bad if k not in base_prop_bad]
    if len(cur_zero_doc) > len(base_zero_doc):
        base_zd_set = set(base_zero_doc)
        added_zero_doc = [lno for lno in cur_zero_doc if lno not in base_zd_set]
        if not added_zero_doc:
            added_zero_doc = cur_zero_doc[len(base_zero_doc) :]
    else:
        added_zero_doc = []
    deleted_pub: list[tuple[str, str]] = []
    for cls_nm, base_members in base_cls_pub.items():
        if cls_nm in cur_cls_pub:
            for m_nm in sorted(base_members - cur_cls_pub[cls_nm]):
                deleted_pub.append((cls_nm, m_nm))
    unbound_locals: list[tuple[str, str]] = []
    for qn, (b_top, _b_asgn, _b_load) in base_fn_prof.items():
        if qn in cur_fn_prof:
            c_top, c_asgn, c_load = cur_fn_prof[qn]
            for v_nm in sorted(b_top - c_top):
                if v_nm in c_load and (v_nm in c_asgn or v_nm not in BUILTIN_NAMES) and v_nm in c_asgn:
                    unbound_locals.append((qn, v_nm))

    contract_diags = _check_api_and_template_contracts(base_src, cur_src, rel, repo_root=repo_root) if base_src else []

    if (
        not added_undef_keys
        and not added_mod_bad
        and not added_std_bad
        and not added_self_bad
        and not added_prop_bad
        and not added_zero_doc
        and not deleted_pub
        and not unbound_locals
        and not contract_diags
    ):
        return []

    warnings: list[str] = list(contract_diags[:6])
    for lno in added_zero_doc[:4]:
        warnings.append(
            f"Line {lno or '?'}: empty zero-argument Doc() raises TypeError at import time — pass a string Doc('...') or omit Doc(...) while keeping explicit parameter types"
        )
    for cls_nm, fn_nm in added_prop_bad[:4]:
        dec_nm, lno, req_pos = cur_prop_bad[(cls_nm, fn_nm)]
        if req_pos == 0:
            warnings.append(
                f"Line {lno or '?'}: '{cls_nm}.{fn_nm}' is decorated with @{dec_nm} but takes 0 positional arguments (properties always pass 'self'; add 'self' or remove @{dec_nm})"
            )
        else:
            warnings.append(
                f"Line {lno or '?'}: '{cls_nm}.{fn_nm}' is decorated with @{dec_nm} but requires {req_pos} positional arguments (properties only pass 'self'; remove @{dec_nm} if '{fn_nm}' takes extra parameters)"
            )
    for sc_qn, nm in added_undef_keys[:6]:
        sc_nm, lno = cur_undef_by_scope[(sc_qn, nm)]
        sc_lbl = f" (in '{sc_nm}')" if sc_nm and sc_nm != "top" else ""
        imp_hint = _resolve_undefined_import_hint(repo_root, nm)
        warnings.append(
            f"Line {lno or '?'}{sc_lbl}: '{nm}' is referenced without being imported or defined{imp_hint}"
        )
    for alias, attr in added_mod_bad[:4]:
        mod_rel, lno = cur_mod_bad[(alias, attr)]
        warnings.append(f"Line {lno or '?'}: module '{mod_rel}' ('{alias}') has no attribute '{attr}'")
    for alias, attr in added_std_bad[:4]:
        mod_nm, lno, peer_home = cur_std_bad[(alias, attr)]
        home_hint = (
            f" — '{attr}' actually lives in stdlib module '{peer_home}' (import from '{peer_home}' / 'typing_extensions' instead)"
            if peer_home
            else ""
        )
        warnings.append(
            f"Line {lno or '?'}: stdlib module '{mod_nm}' ('{alias}') has no attribute '{attr}'{home_hint}"
        )
    for cls_nm, attr in added_self_bad[:4]:
        lno = cur_self_bad[(cls_nm, attr)]
        warnings.append(f"Line {lno or '?'}: class '{cls_nm}' has no method or attribute 'self.{attr}'")
    for cls_nm, m_nm in deleted_pub[:4]:
        warnings.append(
            f"Class '{cls_nm}' deleted existing public method/property '{m_nm}' — preserve '{m_nm}' for callers and extend or add helpers instead"
        )
    for qn, v_nm in unbound_locals[:4]:
        warnings.append(
            f"Function '{qn}' deleted top-level initialization of local variable '{v_nm}' while still assigning/reading '{v_nm}' inside a branch (UnboundLocalError)"
        )
    return warnings
