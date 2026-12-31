from __future__ import annotations

import ast
from collections.abc import Iterator

from symwal.graph.indexer import _iter_block_defs


def _public_class_members(src: str, filename: str = "<module>") -> dict[str, set[str]]:
    """Collect public methods, properties, and dataclass/class fields on top-level public classes (`ARCH-SW-66`, `BUG-SW-78`)."""
    try:
        tree = ast.parse(src, filename=filename)
    except (SyntaxError, RecursionError):
        return {}
    out: dict[str, set[str]] = {}
    for node in _iter_block_defs(tree.body):
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            members: set[str] = set()
            for sub in _iter_block_defs(node.body):
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and not sub.name.startswith("_"):
                    members.add(sub.name)
                elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name) and not sub.target.id.startswith("_"):
                    members.add(sub.target.id)
                elif isinstance(sub, ast.Assign):
                    for t in sub.targets:
                        if isinstance(t, ast.Name) and not t.id.startswith("_"):
                            members.add(t.id)
            out[node.name] = members
    return out


def _iter_class_own_nodes(cls: ast.ClassDef) -> Iterator[ast.AST]:
    """Yield AST nodes belonging to `cls` without descending into nested `ast.ClassDef` bodies."""
    stack: list[ast.AST] = list(reversed(cls.body))
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, ast.ClassDef):
            continue
        children = list(ast.iter_child_nodes(node))
        if children:
            stack.extend(reversed(children))


def _extract_slots_names(val: ast.AST | None) -> set[str]:
    names: set[str] = set()
    if isinstance(val, ast.Constant) and isinstance(val.value, str):
        names.add(val.value)
    elif isinstance(val, (ast.Tuple, ast.List, ast.Set)):
        for el in val.elts:
            if isinstance(el, ast.Constant) and isinstance(el.value, str):
                names.add(el.value)
    elif isinstance(val, ast.Dict):
        for k in val.keys:
            if isinstance(k, ast.Constant) and isinstance(k.value, str):
                names.add(k.value)
    return names


def _undefined_basefree_self_attrs(src: str, filename: str = "<module>") -> dict[tuple[str, str], int]:
    """Detect `self.<missing>()` on base-free classes like `ThemeStack._clear_cache()` (`ARCH-SW-67`) with zero inheritance false positives."""
    try:
        tree = ast.parse(src, filename=filename)
    except (SyntaxError, RecursionError):
        return {}
    bad: dict[tuple[str, str], int] = {}
    for cls in _iter_block_defs(tree.body):
        if not isinstance(cls, ast.ClassDef):
            continue
        if cls.bases and not all(isinstance(b, ast.Name) and b.id == "object" for b in cls.bases):
            continue
        dynamic = False
        defined: set[str] = set()
        for sub in _iter_block_defs(cls.body):
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if sub.name in ("__getattr__", "__getattribute__"):
                    dynamic = True
                defined.add(sub.name)
            elif isinstance(sub, ast.Assign):
                for t in sub.targets:
                    if isinstance(t, ast.Name):
                        defined.add(t.id)
                        if t.id == "__slots__":
                            defined.update(_extract_slots_names(sub.value))
            elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name):
                defined.add(sub.target.id)
                if sub.target.id == "__slots__" and sub.value is not None:
                    defined.update(_extract_slots_names(sub.value))
        for n in _iter_class_own_nodes(cls):
            if isinstance(n, ast.Call):
                if isinstance(n.func, ast.Name) and n.func.id == "setattr":
                    dynamic = True
                    break
                if isinstance(n.func, ast.Attribute) and n.func.attr == "__setattr__":
                    # Handle `object.__setattr__(self, "x", v)` and `super().__setattr__("x", v)` / `self.__setattr__("x", v)`
                    if (
                        len(n.args) >= 3
                        and isinstance(n.args[0], ast.Name)
                        and n.args[0].id == "self"
                        and isinstance(n.args[1], ast.Constant)
                        and isinstance(n.args[1].value, str)
                    ):
                        defined.add(n.args[1].value)
                    elif (
                        len(n.args) >= 2
                        and isinstance(n.args[0], ast.Constant)
                        and isinstance(n.args[0].value, str)
                    ):
                        defined.add(n.args[0].value)
                    else:
                        dynamic = True
                        break
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self":
                if n.attr == "__dict__":
                    dynamic = True
                    break
                if not isinstance(n.ctx, ast.Load):
                    defined.add(n.attr)
        if dynamic:
            continue
        for n in _iter_class_own_nodes(cls):
            if (
                isinstance(n, ast.Attribute)
                and isinstance(n.ctx, ast.Load)
                and isinstance(n.value, ast.Name)
                and n.value.id == "self"
                and not n.attr.startswith("__")
                and n.attr not in defined
            ):
                bad.setdefault((cls.name, n.attr), getattr(n, "lineno", 0))
    return bad


def _fn_local_init_profile(src: str, filename: str = "<module>") -> dict[str, tuple[set[str], set[str], set[str]]]:
    """Return `qualname -> (unconditional_top_inits, any_assigned, loaded)` to catch `UnboundLocalError` (`BUG-SW-79`)."""
    try:
        tree = ast.parse(src, filename=filename)
    except (SyntaxError, RecursionError):
        return {}
    out: dict[str, tuple[set[str], set[str], set[str]]] = {}
    try_types: tuple[type[ast.AST], ...] = (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)

    def _stmt_terminates(stmts: list[ast.stmt]) -> bool:
        if not stmts:
            return False
        last = stmts[-1]
        if isinstance(last, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
            return True
        if isinstance(last, ast.If) and last.orelse:
            return _stmt_terminates(last.body) and _stmt_terminates(last.orelse)
        return False

    def _extract_target_names(target: ast.AST) -> set[str]:
        names: set[str] = set()
        if isinstance(target, ast.Name):
            names.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for el in target.elts:
                names.update(_extract_target_names(el))
        elif isinstance(target, ast.Starred):
            names.update(_extract_target_names(target.value))
        return names

    def _extract_pattern_names(pat: ast.AST) -> set[str]:
        names: set[str] = set()
        if isinstance(pat, ast.MatchAs):
            if pat.name:
                names.add(pat.name)
            if pat.pattern is not None:
                names.update(_extract_pattern_names(pat.pattern))
        elif isinstance(pat, ast.MatchStar):
            if pat.name:
                names.add(pat.name)
        elif isinstance(pat, ast.MatchSequence):
            for el in pat.patterns:
                names.update(_extract_pattern_names(el))
        elif isinstance(pat, ast.MatchMapping):
            if pat.rest:
                names.add(pat.rest)
            for el in pat.patterns:
                names.update(_extract_pattern_names(el))
        elif isinstance(pat, ast.MatchClass):
            for el in pat.patterns:
                names.update(_extract_pattern_names(el))
            for el in pat.kwd_patterns:
                names.update(_extract_pattern_names(el))
        elif isinstance(pat, ast.MatchOr):
            for el in pat.patterns:
                names.update(_extract_pattern_names(el))
        return names

    def _is_irrefutable_pattern(pat: ast.AST) -> bool:
        if isinstance(pat, ast.MatchAs):
            return pat.pattern is None
        if isinstance(pat, ast.MatchOr):
            return any(_is_irrefutable_pattern(p) for p in pat.patterns)
        return False

    def _visit_fn(fn: ast.FunctionDef | ast.AsyncFunctionDef, prefix: str = "") -> None:
        qn = f"{prefix}.{fn.name}" if prefix else fn.name
        param_inits: set[str] = set()
        for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs:
            param_inits.add(a.arg)
        if fn.args.vararg:
            param_inits.add(fn.args.vararg.arg)
        if fn.args.kwarg:
            param_inits.add(fn.args.kwarg.arg)

        declared_non_local: set[str] = set()
        any_assigned: set[str] = set()
        loaded: set[str] = set()

        def _collect_scope(node: ast.AST) -> None:
            if isinstance(node, (ast.Global, ast.Nonlocal)):
                declared_non_local.update(node.names)
                return
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                any_assigned.add(node.name)
                for dec in node.decorator_list:
                    _collect_scope(dec)
                for dflt in node.args.defaults:
                    _collect_scope(dflt)
                for kdflt in node.args.kw_defaults:
                    if kdflt is not None:
                        _collect_scope(kdflt)
                return
            if isinstance(node, ast.ClassDef):
                any_assigned.add(node.name)
                for dec in node.decorator_list:
                    _collect_scope(dec)
                for base in node.bases:
                    _collect_scope(base)
                for kw in node.keywords:
                    _collect_scope(kw.value)
                return
            if isinstance(node, ast.Lambda):
                for dflt in node.args.defaults:
                    _collect_scope(dflt)
                for kdflt in node.args.kw_defaults:
                    if kdflt is not None:
                        _collect_scope(kdflt)
                return
            if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                if node.generators:
                    _collect_scope(node.generators[0].iter)
                # Walrus `NamedExpr` inside a comprehension binds in the enclosing function scope (PEP 572),
                # while comprehension loop targets remain local to the comprehension.
                comp_targets: set[str] = set()
                for gen in node.generators:
                    comp_targets.update(_extract_target_names(gen.target))
                for sub in ast.walk(node):
                    if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                        any_assigned.add(sub.target.id)
                    elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id not in comp_targets:
                        loaded.add(sub.id)
                return
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for al in node.names:
                    if al.name != "*":
                        any_assigned.add(al.asname or al.name.split(".", 1)[0])
                return
            if isinstance(node, ast.ExceptHandler):
                if node.type is not None:
                    _collect_scope(node.type)
                if node.name:
                    any_assigned.add(node.name)
                for st in node.body:
                    _collect_scope(st)
                return
            if isinstance(node, ast.AugAssign):
                if isinstance(node.target, ast.Name):
                    loaded.add(node.target.id)
                    any_assigned.add(node.target.id)
                else:
                    _collect_scope(node.target)
                _collect_scope(node.value)
                return
            if isinstance(node, ast.Match):
                _collect_scope(node.subject)
                for case in node.cases:
                    any_assigned.update(_extract_pattern_names(case.pattern))
                    if case.guard is not None:
                        _collect_scope(case.guard)
                    for st in case.body:
                        _collect_scope(st)
                return
            if isinstance(node, ast.Name):
                if isinstance(node.ctx, (ast.Store, ast.Del)):
                    any_assigned.add(node.id)
                elif isinstance(node.ctx, ast.Load):
                    loaded.add(node.id)
                return
            for ch in ast.iter_child_nodes(node):
                _collect_scope(ch)

        try:
            for st in fn.body:
                _collect_scope(st)
        except RecursionError:
            return

        any_assigned -= declared_non_local
        loaded -= declared_non_local

        may_read_unbound: set[str] = set()

        def _scan_expr(expr: ast.AST | None, def_set: set[str]) -> None:
            if expr is None:
                return
            if isinstance(expr, ast.Lambda):
                for dflt in expr.args.defaults:
                    _scan_expr(dflt, def_set)
                for kdflt in expr.args.kw_defaults:
                    if kdflt is not None:
                        _scan_expr(kdflt, def_set)
                lam_args = {a.arg for a in (expr.args.posonlyargs + expr.args.args + expr.args.kwonlyargs)}
                if expr.args.vararg:
                    lam_args.add(expr.args.vararg.arg)
                if expr.args.kwarg:
                    lam_args.add(expr.args.kwarg.arg)
                _scan_expr(expr.body, def_set | lam_args)
                return
            if isinstance(expr, ast.BoolOp):
                if expr.values:
                    _scan_expr(expr.values[0], def_set)
                    branch_defs = set(def_set)
                    for val in expr.values[1:]:
                        _scan_expr(val, branch_defs)
                return
            if isinstance(expr, ast.IfExp):
                _scan_expr(expr.test, def_set)
                d_body = set(def_set)
                _scan_expr(expr.body, d_body)
                d_else = set(def_set)
                _scan_expr(expr.orelse, d_else)
                def_set.update(d_body & d_else)
                return
            if isinstance(expr, ast.NamedExpr) and isinstance(expr.target, ast.Name):
                _scan_expr(expr.value, def_set)
                if expr.target.id not in declared_non_local:
                    def_set.add(expr.target.id)
                return
            if isinstance(expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                comp_defs = set(def_set)
                for gen in expr.generators:
                    _scan_expr(gen.iter, comp_defs)
                    comp_defs.update(_extract_target_names(gen.target))
                    for if_c in gen.ifs:
                        _scan_expr(if_c, comp_defs)
                if isinstance(expr, ast.DictComp):
                    _scan_expr(expr.key, comp_defs)
                    _scan_expr(expr.value, comp_defs)
                else:
                    _scan_expr(expr.elt, comp_defs)
                return
            if isinstance(expr, ast.Name) and isinstance(expr.ctx, ast.Load):
                if expr.id in any_assigned and expr.id not in def_set:
                    may_read_unbound.add(expr.id)
                return
            for ch in ast.iter_child_nodes(expr):
                _scan_expr(ch, def_set)

        def _flow_stmts(stmts: list[ast.stmt], cur_defs: set[str]) -> set[str]:
            defs = set(cur_defs)
            for st in stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for dec in st.decorator_list:
                        _scan_expr(dec, defs)
                    for dflt in st.args.defaults:
                        _scan_expr(dflt, defs)
                    for kdflt in st.args.kw_defaults:
                        if kdflt is not None:
                            _scan_expr(kdflt, defs)
                    if st.name not in declared_non_local:
                        defs.add(st.name)
                elif isinstance(st, ast.ClassDef):
                    for dec in st.decorator_list:
                        _scan_expr(dec, defs)
                    for base in st.bases:
                        _scan_expr(base, defs)
                    for kw in st.keywords:
                        _scan_expr(kw.value, defs)
                    if st.name not in declared_non_local:
                        defs.add(st.name)
                elif isinstance(st, (ast.Import, ast.ImportFrom)):
                    for al in st.names:
                        if al.name != "*":
                            nm = al.asname or al.name.split(".", 1)[0]
                            if nm not in declared_non_local:
                                defs.add(nm)
                elif isinstance(st, ast.Assign):
                    _scan_expr(st.value, defs)
                    for tg in st.targets:
                        defs.update(_extract_target_names(tg) - declared_non_local)
                elif isinstance(st, ast.AnnAssign):
                    if st.value is not None:
                        _scan_expr(st.value, defs)
                        defs.update(_extract_target_names(st.target) - declared_non_local)
                elif isinstance(st, ast.AugAssign):
                    if isinstance(st.target, ast.Name):
                        if st.target.id in any_assigned and st.target.id not in defs:
                            may_read_unbound.add(st.target.id)
                    else:
                        _scan_expr(st.target, defs)
                    _scan_expr(st.value, defs)
                    defs.update(_extract_target_names(st.target) - declared_non_local)
                elif isinstance(st, ast.Delete):
                    for tg in st.targets:
                        if isinstance(tg, ast.Name):
                            defs.discard(tg.id)
                        else:
                            _scan_expr(tg, defs)
                elif isinstance(st, ast.If):
                    _scan_expr(st.test, defs)
                    d_then = _flow_stmts(st.body, defs)
                    d_else = _flow_stmts(st.orelse, defs) if st.orelse else set(defs)
                    term_t = _stmt_terminates(st.body)
                    term_e = _stmt_terminates(st.orelse) if st.orelse else False
                    if term_t and not term_e:
                        defs = d_else
                    elif term_e and not term_t:
                        defs = d_then
                    elif not (term_t and term_e):
                        defs = d_then & d_else
                elif isinstance(st, (ast.For, ast.AsyncFor)):
                    _scan_expr(st.iter, defs)
                    loop_defs = set(defs) | (_extract_target_names(st.target) - declared_non_local)
                    _flow_stmts(st.body, loop_defs)
                    if st.orelse:
                        _flow_stmts(st.orelse, defs)
                elif isinstance(st, ast.While):
                    _scan_expr(st.test, defs)
                    _flow_stmts(st.body, defs)
                    if st.orelse:
                        _flow_stmts(st.orelse, defs)
                elif isinstance(st, (ast.With, ast.AsyncWith)):
                    for item in st.items:
                        _scan_expr(item.context_expr, defs)
                        if item.optional_vars is not None:
                            defs.update(_extract_target_names(item.optional_vars) - declared_non_local)
                    defs = _flow_stmts(st.body, defs)
                elif isinstance(st, try_types):
                    d_try = _flow_stmts(st.body, defs)
                    h_sets: list[set[str]] = []
                    for h in st.handlers:
                        if h.type is not None:
                            _scan_expr(h.type, defs)
                        h_in = set(defs)
                        if h.name and h.name not in declared_non_local:
                            h_in.add(h.name)
                        h_out = _flow_stmts(h.body, h_in)
                        if not _stmt_terminates(h.body):
                            h_sets.append(h_out)
                    if st.orelse:
                        d_try = _flow_stmts(st.orelse, d_try)
                    cand_sets = ([] if _stmt_terminates(st.body) else [d_try]) + h_sets
                    if cand_sets:
                        inter = set(cand_sets[0])
                        for cs in cand_sets[1:]:
                            inter &= cs
                        defs = inter
                    if st.finalbody:
                        defs = _flow_stmts(st.finalbody, defs)
                elif isinstance(st, ast.Match):
                    _scan_expr(st.subject, defs)
                    has_irrefutable = False
                    branch_outs: list[set[str]] = []
                    for case in st.cases:
                        c_in = set(defs) | (_extract_pattern_names(case.pattern) - declared_non_local)
                        if case.guard is not None:
                            _scan_expr(case.guard, c_in)
                        c_out = _flow_stmts(case.body, c_in)
                        if not _stmt_terminates(case.body):
                            branch_outs.append(c_out)
                        if case.guard is None and _is_irrefutable_pattern(case.pattern):
                            has_irrefutable = True
                    if has_irrefutable and branch_outs:
                        inter_m = set(branch_outs[0])
                        for bo in branch_outs[1:]:
                            inter_m &= bo
                        defs = inter_m
                else:
                    for ch in ast.iter_child_nodes(st):
                        if isinstance(ch, ast.expr):
                            _scan_expr(ch, defs)
            return defs

        try:
            final_defs = _flow_stmts(fn.body, param_inits)
        except RecursionError:
            return
        safe_inits = (param_inits | final_defs | (any_assigned - may_read_unbound)) - may_read_unbound
        out[qn] = (safe_inits, any_assigned, loaded)

    for top in _iter_block_defs(tree.body):
        if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _visit_fn(top)
        elif isinstance(top, ast.ClassDef):
            for sub in _iter_block_defs(top.body):
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _visit_fn(sub, prefix=top.name)
    return out


def _invalid_property_arities(src: str, filename: str = "<module>") -> dict[tuple[str, str], tuple[str, int, int]]:
    """Detect `@property` / `@cached_property` getters with invalid arity (0-arg, >=2 required positional, or required keyword-only args; `BUG-SW-141`)."""
    try:
        tree = ast.parse(src, filename=filename)
    except (SyntaxError, RecursionError):
        return {}
    bad: dict[tuple[str, str], tuple[str, int, int]] = {}
    for cls in _iter_block_defs(tree.body):
        if not isinstance(cls, ast.ClassDef):
            continue
        for sub in _iter_block_defs(cls.body):
            if not isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            prop_dec = ""
            for dec in sub.decorator_list:
                if isinstance(dec, ast.Name) and dec.id in ("property", "cached_property"):
                    prop_dec = dec.id
                    break
                if isinstance(dec, ast.Attribute) and dec.attr in ("property", "cached_property"):
                    prop_dec = dec.attr
                    break
            if prop_dec:
                total_pos = len(sub.args.posonlyargs) + len(sub.args.args)
                req_pos = total_pos - len(sub.args.defaults)
                req_kw = sum(1 for d in sub.args.kw_defaults if d is None)
                lno = int(getattr(sub, "lineno", 0) or 0)
                if req_pos >= 2:
                    bad[(cls.name, sub.name)] = (prop_dec, lno, req_pos)
                elif total_pos == 0 and sub.args.vararg is None:
                    bad[(cls.name, sub.name)] = (prop_dec, lno, 0)
                elif req_kw >= 1:
                    bad[(cls.name, sub.name)] = (prop_dec, lno, max(2, req_pos + req_kw))
    return bad


def _zero_arg_doc_calls(src: str, filename: str = "<module>") -> list[int]:
    """Detect zero-argument `Doc()` calls (`TypeError` at import time in `typing_extensions.Doc`, `BUG-SW-161a`)."""
    try:
        tree = ast.parse(src, filename=filename)
    except (SyntaxError, RecursionError):
        return []

    imported_doc_aliases: set[str] = set()
    imported_typing_mods: set[str] = set()
    local_req_arg_doc = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in ("typing", "typing_extensions"):
            for al in node.names:
                if al.name == "Doc":
                    imported_doc_aliases.add(al.asname or al.name)
        elif isinstance(node, ast.Import):
            for al in node.names:
                if al.name in ("typing", "typing_extensions"):
                    imported_typing_mods.add(al.asname or al.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "Doc":
            req_pos = len(node.args.posonlyargs) + len(node.args.args) - len(node.args.defaults)
            if req_pos >= 1:
                local_req_arg_doc = True

    lines: list[int] = []

    def _is_annotated_subscript(n: ast.AST) -> bool:
        if not isinstance(n, ast.Subscript):
            return False
        return (isinstance(n.value, ast.Name) and n.value.id == "Annotated") or (
            isinstance(n.value, ast.Attribute) and n.value.attr == "Annotated"
        )

    def _scan(node: ast.AST, in_annotated: bool) -> None:
        now_ann = in_annotated or _is_annotated_subscript(node)
        if isinstance(node, ast.Call) and not node.args and not node.keywords:
            is_bad = False
            if isinstance(node.func, ast.Name):
                if node.func.id in imported_doc_aliases or (
                    node.func.id == "Doc" and (now_ann or local_req_arg_doc)
                ):
                    is_bad = True
            elif (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "Doc"
                and (now_ann or (isinstance(node.func.value, ast.Name) and node.func.value.id in imported_typing_mods))
            ):
                is_bad = True
            if is_bad:
                lines.append(int(getattr(node, "lineno", 0) or 0))
        for ch in ast.iter_child_nodes(node):
            _scan(ch, now_ann)

    try:
        _scan(tree, False)
    except RecursionError:
        return []
    return sorted(lines)
