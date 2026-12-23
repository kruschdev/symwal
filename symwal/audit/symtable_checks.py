import ast
import contextlib
import hashlib
import os
import re
import subprocess
import symtable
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


def _unresolved_globals_with_scope_lines(src: str, filename: str = "<module>") -> dict[str, tuple[str, int]]:
    """Return `symbol_name -> (scope_name, exact_load_lineno)` for unresolved global/free names (`BUG-SW-04`, `BUG-SW-42`)."""
    fn_str = str(filename)
    digest = hashlib.blake2b(src.encode("utf-8", errors="replace"), digest_size=16).digest()
    mem_key = (digest, fn_str)
    hit = _UNDEF_GLOBALS_CACHE.get(mem_key)
    if hit is not None:
        _UNDEF_GLOBALS_CACHE.move_to_end(mem_key)
        return dict(hit)
    disk_key = f"undef:{digest.hex()}:{fn_str}"
    disk_hit = _repo_jit_cache_get(disk_key)
    if isinstance(disk_hit, dict):
        cached_res = {
            str(k): (str(v[0]), int(v[1]))
            for k, v in disk_hit.items()
            if isinstance(v, list) and len(v) == 2
        }
        _lru_put(_UNDEF_GLOBALS_CACHE, mem_key, cached_res, max_size=_UNDEF_CACHE_MAX)
        return dict(cached_res)

    def _store_undef_cache(res: dict[str, tuple[str, int]]) -> dict[str, tuple[str, int]]:
        _lru_put(_UNDEF_GLOBALS_CACHE, mem_key, dict(res), max_size=_UNDEF_CACHE_MAX)
        _repo_jit_cache_put(disk_key, "undef", {k: [v[0], int(v[1])] for k, v in res.items()})
        return res

    try:
        tree = _cached_ast.parse(src, filename=fn_str)
        if any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names) for n in _cached_ast.walk(tree)):
            return _store_undef_cache({})
        top_st = symtable.symtable(src, fn_str, "exec")
    except Exception:
        return {}

    module_defined: set[str] = set(BUILTIN_NAMES)
    for sym in top_st.get_symbols():
        if sym.is_assigned() or sym.is_imported() or sym.is_namespace() or sym.is_parameter():
            module_defined.add(sym.get_name())

    def _walk_mod_level_defs(stmts: list[ast.stmt]) -> None:
        """Walk only module-level statements (descending into `if`/`try`/`with`/`match`, NOT into function/class bodies per `BUG-SW-184` so function-local imports never mask sibling `NameError`s!)."""
        for node in stmts:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    module_defined.add(alias.asname or alias.name.split(".")[0])
            elif hasattr(ast, "TypeVar") and type(node).__name__ in ("TypeVar", "ParamSpec", "TypeVarTuple"):
                n_attr = getattr(node, "name", None)
                if isinstance(n_attr, str):
                    module_defined.add(n_attr)
            elif hasattr(ast, "TypeAlias") and isinstance(node, ast.TypeAlias):
                tid = getattr(getattr(node, "name", None), "id", None)
                if isinstance(tid, str):
                    module_defined.add(tid)
            for child_attr in ("body", "orelse", "finalbody", "handlers", "cases"):
                sub = getattr(node, child_attr, None)
                if isinstance(sub, list):
                    for item in sub:
                        if isinstance(item, ast.stmt):
                            _walk_mod_level_defs([item])
                        elif hasattr(item, "body") and isinstance(item.body, list):
                            _walk_mod_level_defs(item.body)

    _walk_mod_level_defs(tree.body)

    unresolved_scopes: dict[str, tuple[str, int]] = {}

    def _walk_st(table: symtable.SymbolTable, enclosing_defs: set[str]) -> None:
        local_defs = set(enclosing_defs)
        is_class_scope = table.get_type() == "class"
        for sym in table.get_symbols():
            if (sym.is_local() or sym.is_parameter() or sym.is_imported()) and not is_class_scope:
                local_defs.add(sym.get_name())
        for sym in table.get_symbols():
            sname = sym.get_name()
            if (
                sname.startswith(".")
                or sname
                in {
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
                or bool(re.match(r"^_[A-Za-z0-9]+__", sname))
            ):
                continue
            if (
                sym.is_referenced()
                and (sym.is_global() or sym.is_free())
                and sname not in module_defined
                and sname not in local_defs
            ):
                unresolved_scopes.setdefault(sname, (table.get_name(), int(table.get_lineno() or 1)))
        for child in table.get_children():
            _walk_st(child, local_defs)

    _walk_st(top_st, set())
    if not unresolved_scopes:
        return _store_undef_cache({})

    scope_nodes: list[tuple[str, int, int, ast.AST]] = []
    for n in _cached_ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            decs = getattr(n, "decorator_list", None) or []
            start_l = min([int(getattr(n, "lineno", 1))] + [int(getattr(d, "lineno", 1)) for d in decs])
            end_l = int(getattr(n, "end_lineno", start_l) or start_l)
            scope_nodes.append((n.name, start_l, end_l, n))

    resolved: dict[str, tuple[str, int]] = {}
    for sname, (sc_name, sc_lno) in unresolved_scopes.items():
        best_lno = 0
        if sc_name != "top":
            matched = [sn for sn in scope_nodes if sn[0] == sc_name and (sn[1] - 2 <= sc_lno <= sn[2] + 1)]
            if not matched:
                matched = [sn for sn in scope_nodes if sn[0] == sc_name]
            for _, _, _, snode in matched:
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
        resolved[sname] = (sc_name, best_lno)
    return _store_undef_cache(resolved)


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


def _module_exported_names(mod_path: Path) -> set[str] | None:
    """Return all top-level defined/imported names in `mod_path`, or `None` if dynamic (`__getattr__` / `import *`)."""
    try:
        mtree = ast.parse(mod_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return None
    names: set[str] = set()
    for node in _iter_block_defs(mtree.body):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == "__getattr__":
                return None
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.Import):
            for al in node.names:
                names.add(al.asname or al.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for al in node.names:
                if al.name == "*":
                    return None
                names.add(al.asname or al.name)
    return names


def _unresolved_local_module_attrs(repo_root: Path, src: str, rel: str) -> dict[tuple[str, str], tuple[str, int]]:
    """Detect `params.Json` (`AttributeError` on imported local repo module) with zero false positives."""
    try:
        tree = ast.parse(src, filename=rel)
    except SyntaxError:
        return {}
    alias_to_mod: dict[str, tuple[str, set[str]]] = {}
    root_res = repo_root.resolve()
    cur_dir = (root_res / rel).resolve().parent
    for node in _iter_block_defs(tree.body):
        if isinstance(node, ast.ImportFrom) and (node.module or node.level >= 1):
            base_dir = cur_dir
            if node.level > 1:
                for _ in range(node.level - 1):
                    base_dir = base_dir.parent
            if node.module:
                if node.level == 0:
                    mod_prefix = Path(*node.module.split("."))
                else:
                    try:
                        mod_prefix = base_dir.relative_to(root_res) / Path(*node.module.split("."))
                    except ValueError:
                        continue
            else:
                try:
                    mod_prefix = base_dir.relative_to(root_res)
                except ValueError:
                    continue
            for al in node.names:
                cand = (root_res / mod_prefix / f"{al.name}.py").resolve()
                if cand.is_file() and cand.is_relative_to(root_res):
                    exp = _module_exported_names(cand)
                    if exp is not None:
                        alias_to_mod[al.asname or al.name] = (cand.relative_to(root_res).as_posix(), exp)
        elif isinstance(node, ast.Import):
            for al in node.names:
                if al.asname and "." in al.name:
                    cand = (root_res / Path(*al.name.split("."))).with_suffix(".py").resolve()
                    if cand.is_file() and cand.is_relative_to(root_res):
                        exp = _module_exported_names(cand)
                        if exp is not None:
                            alias_to_mod[al.asname] = (cand.relative_to(root_res).as_posix(), exp)
    if not alias_to_mod:
        return {}
    bad: dict[tuple[str, str], tuple[str, int]] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.ctx, ast.Load)
            and isinstance(node.value, ast.Name)
            and node.value.id in alias_to_mod
            and not node.attr.startswith("__")
        ):
            mod_rel, exp = alias_to_mod[node.value.id]
            if node.attr not in exp:
                bad.setdefault((node.value.id, node.attr), (mod_rel, getattr(node, "lineno", 0)))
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


def _unresolved_stdlib_module_attrs(src: str, filename: str = "<module>") -> dict[tuple[str, str], tuple[str, int, str]]:
    """Catch hallucinated stdlib module placement (`types.TypeAliasType` or `getattr(types, 'TypeAliasType', ...)` when it lives in `typing`, `BUG-SW-112`)."""
    import importlib

    try:
        tree = ast.parse(src, filename=filename)
    except SyntaxError:
        return {}
    alias_to_std: dict[str, tuple[str, object]] = {}
    safe_set = set(_SAFE_STDLIB_ATTR_MODULES)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for al in node.names:
                if al.name in safe_set:
                    try:
                        mod_obj = importlib.import_module(al.name)
                    except Exception:
                        continue
                    bound = al.asname if al.asname else al.name.split(".", 1)[0]
                    if "." not in al.name or al.asname:
                        alias_to_std[bound] = (al.name, mod_obj)
    if not alias_to_std:
        return {}

    peer_mods: list[tuple[str, object]] = []
    for m_nm in ("typing", "types", "inspect", "functools", "collections.abc", "dataclasses", "enum"):
        with contextlib.suppress(Exception):
            peer_mods.append((m_nm, importlib.import_module(m_nm)))

    def _find_peer_home(attr_nm: str, wrong_mod: str) -> str:
        for pm_nm, pm_obj in peer_mods:
            if pm_nm != wrong_mod and hasattr(pm_obj, attr_nm):
                return pm_nm
        return ""

    bad: dict[tuple[str, str], tuple[str, int, str]] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.ctx, ast.Load)
            and isinstance(node.value, ast.Name)
            and node.value.id in alias_to_std
            and not node.attr.startswith("_")
        ):
            mod_nm, mod_obj = alias_to_std[node.value.id]
            if not hasattr(mod_obj, node.attr):
                bad.setdefault(
                    (node.value.id, node.attr),
                    (mod_nm, getattr(node, "lineno", 0), _find_peer_home(node.attr, mod_nm)),
                )
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("getattr", "hasattr")
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id in alias_to_std
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            attr_nm = node.args[1].value
            if attr_nm and not attr_nm.startswith("_"):
                mod_nm, mod_obj = alias_to_std[node.args[0].id]
                if not hasattr(mod_obj, attr_nm):
                    peer_home = _find_peer_home(attr_nm, mod_nm)
                    # Only flag `getattr`/`hasattr` when `attr_nm` provably lives in a sibling stdlib module (zero false positives on future-Python version guards!)
                    if peer_home:
                        bad.setdefault(
                            (node.args[0].id, attr_nm),
                            (mod_nm, getattr(node, "lineno", 0), peer_home),
                        )
    return bad


def check_newly_introduced_undefined_names(repo_root: Path, rel: str) -> list[str]:
    """Compare post-edit `symtable` unresolved names, local module attrs, base-free `self.<attr>`, deleted public class APIs, `@property` arities, zero-arg `Doc()`, and `UnboundLocalError` local init removals against baseline."""
    p = repo_root / rel
    cur_src = p.read_text(encoding="utf-8", errors="replace")
    cur_undef_map = _unresolved_globals_with_scope_lines(cur_src, rel)
    cur_undef = set(cur_undef_map.keys())
    cur_mod_bad = _unresolved_local_module_attrs(repo_root, cur_src, rel)
    cur_std_bad = _unresolved_stdlib_module_attrs(cur_src, rel)
    cur_self_bad = _undefined_basefree_self_attrs(cur_src, rel)
    cur_cls_pub = _public_class_members(cur_src, rel)
    cur_fn_prof = _fn_local_init_profile(cur_src, rel)
    cur_prop_bad = _invalid_property_arities(cur_src, rel)
    cur_zero_doc = _zero_arg_doc_calls(cur_src, rel)

    base_ref = _baseline_ref(repo_root)
    head_res = subprocess.run(
        ["git", "show", f"{base_ref}:{rel}"], cwd=repo_root, capture_output=True, text=True
    )
    base_src = head_res.stdout if head_res.returncode == 0 else ""
    base_undef = _unresolved_globals_via_symtable(base_src, rel) if base_src else set()
    base_mod_bad = set(_unresolved_local_module_attrs(repo_root, base_src, rel).keys()) if base_src else set()
    base_std_bad = set(_unresolved_stdlib_module_attrs(base_src, rel).keys()) if base_src else set()
    base_self_bad = set(_undefined_basefree_self_attrs(base_src, rel).keys()) if base_src else set()
    base_cls_pub = _public_class_members(base_src, rel) if base_src else {}
    base_fn_prof = _fn_local_init_profile(base_src, rel) if base_src else {}
    base_prop_bad = set(_invalid_property_arities(base_src, rel).keys()) if base_src else set()
    base_zero_doc = set(_zero_arg_doc_calls(base_src, rel)) if base_src else set()

    added_undef = sorted(cur_undef - base_undef)
    added_mod_bad = [k for k in cur_mod_bad if k not in base_mod_bad]
    added_std_bad = [k for k in cur_std_bad if k not in base_std_bad]
    added_self_bad = [k for k in cur_self_bad if k not in base_self_bad]
    added_prop_bad = [k for k in cur_prop_bad if k not in base_prop_bad]
    added_zero_doc = [lno for lno in cur_zero_doc if lno not in base_zero_doc]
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
        not added_undef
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
        warnings.append(
            f"Line {lno or '?'}: '{cls_nm}.{fn_nm}' is decorated with @{dec_nm} but requires {req_pos} positional arguments (properties only pass 'self'; remove @{dec_nm} if '{fn_nm}' takes extra parameters)"
        )
    for nm in added_undef[:6]:
        sc_nm, lno = cur_undef_map.get(nm, ("top", 0))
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
