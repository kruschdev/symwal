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
            return pat.pattern is None or _is_irrefutable_pattern(pat.pattern)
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

        def _scan_cond(expr: ast.AST | None, base_defs: set[str]) -> tuple[set[str], set[str], set[str]]:
            """Scan a condition expression, returning `(must_defs, true_defs, false_defs)` across short-circuit ops."""
            if expr is None:
                d = set(base_defs)
                return d, set(d), set(d)
            if isinstance(expr, ast.NamedExpr) and isinstance(expr.target, ast.Name):
                m_d, t_d, f_d = _scan_cond(expr.value, base_defs)
                if expr.target.id not in declared_non_local:
                    m_d = m_d | {expr.target.id}
                    t_d = t_d | {expr.target.id}
                    f_d = f_d | {expr.target.id}
                return m_d, t_d, f_d
            if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
                m_d, t_d, f_d = _scan_cond(expr.operand, base_defs)
                return m_d, f_d, t_d
            if isinstance(expr, ast.BoolOp) and expr.values:
                if isinstance(expr.op, ast.And):
                    cur_true = set(base_defs)
                    must_all = set(base_defs)
                    false_exits: list[set[str]] = []
                    for idx_v, val in enumerate(expr.values):
                        m_i, t_i, f_i = _scan_cond(val, cur_true)
                        if idx_v == 0:
                            must_all = m_i
                        false_exits.append(f_i)
                        cur_true = t_i
                    false_all = set(false_exits[0])
                    for fe in false_exits[1:]:
                        false_all &= fe
                    return must_all, cur_true, false_all
                if isinstance(expr.op, ast.Or):
                    cur_false = set(base_defs)
                    must_all = set(base_defs)
                    true_exits: list[set[str]] = []
                    for idx_v, val in enumerate(expr.values):
                        m_i, t_i, f_i = _scan_cond(val, cur_false)
                        if idx_v == 0:
                            must_all = m_i
                        true_exits.append(t_i)
                        cur_false = f_i
                    true_all = set(true_exits[0])
                    for te in true_exits[1:]:
                        true_all &= te
                    return must_all, true_all, cur_false
            if isinstance(expr, ast.IfExp):
                _, t_test, f_test = _scan_cond(expr.test, base_defs)
                m_b, t_b, f_b = _scan_cond(expr.body, t_test)
                m_e, t_e, f_e = _scan_cond(expr.orelse, f_test)
                return m_b & m_e, t_b & t_e, f_b & f_e
            d = set(base_defs)
            _scan_expr(expr, d)
            return d, set(d), set(d)

        def _scan_expr(expr: ast.AST | None, def_set: set[str]) -> None:
            if expr is None:
                return
            if isinstance(expr, ast.Lambda):
                # Lambda body is deferred until invocation; only defaults/kw_defaults execute at creation time
                for dflt in expr.args.defaults:
                    _scan_expr(dflt, def_set)
                for kdflt in expr.args.kw_defaults:
                    if kdflt is not None:
                        _scan_expr(kdflt, def_set)
                return
            if isinstance(expr, ast.BoolOp):
                m_defs, _, _ = _scan_cond(expr, def_set)
                def_set.update(m_defs)
                return
            if isinstance(expr, ast.IfExp):
                m_defs, _, _ = _scan_cond(expr, def_set)
                def_set.update(m_defs)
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

        def _apply_assign_target(target: ast.AST, def_set: set[str]) -> None:
            """Scan `Subscript.value`/`Subscript.slice`/`Attribute.value` reads BEFORE registering target bindings."""
            if isinstance(target, ast.Name):
                if target.id not in declared_non_local:
                    def_set.add(target.id)
            elif isinstance(target, ast.Attribute):
                _scan_expr(target.value, def_set)
            elif isinstance(target, ast.Subscript):
                _scan_expr(target.value, def_set)
                _scan_expr(target.slice, def_set)
            elif isinstance(target, (ast.Tuple, ast.List)):
                for el in target.elts:
                    _apply_assign_target(el, def_set)
            elif isinstance(target, ast.Starred):
                _apply_assign_target(target.value, def_set)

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
                        _apply_assign_target(tg, defs)
                elif isinstance(st, ast.AnnAssign):
                    if st.value is not None:
                        _scan_expr(st.value, defs)
                        _apply_assign_target(st.target, defs)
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
                    _, true_defs, false_defs = _scan_cond(st.test, defs)
                    d_then = _flow_stmts(st.body, true_defs)
                    d_else = _flow_stmts(st.orelse, false_defs) if st.orelse else set(false_defs)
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
                    loop_defs = set(defs)
                    _apply_assign_target(st.target, loop_defs)
                    _flow_stmts(st.body, loop_defs)
                    if st.orelse:
                        _flow_stmts(st.orelse, defs)
                elif isinstance(st, ast.While):
                    must_w, true_w, false_w = _scan_cond(st.test, defs)
                    _flow_stmts(st.body, true_w)
                    if st.orelse:
                        _flow_stmts(st.orelse, false_w)
                    defs = must_w
                elif isinstance(st, (ast.With, ast.AsyncWith)):
                    for item in st.items:
                        _scan_expr(item.context_expr, defs)
                        if item.optional_vars is not None:
                            _apply_assign_target(item.optional_vars, defs)
                    defs = _flow_stmts(st.body, defs)
                elif isinstance(st, try_types):
                    entry_defs = set(defs)
                    d_try = _flow_stmts(st.body, entry_defs)
                    h_fallthrough_sets: list[set[str]] = []
                    h_all_exit_sets: list[set[str]] = []
                    for h in st.handlers:
                        if h.type is not None:
                            _scan_expr(h.type, entry_defs)
                        h_in = set(entry_defs)
                        if h.name and h.name not in declared_non_local:
                            h_in.add(h.name)
                        h_out = _flow_stmts(h.body, h_in)
                        # Python implicitly deletes `handler.name` (`except E as x:`) upon exiting the handler!
                        if h.name:
                            h_out.discard(h.name)
                        h_all_exit_sets.append(h_out)
                        if not _stmt_terminates(h.body):
                            h_fallthrough_sets.append(h_out)
                    d_try_end = d_try
                    try_terminates = _stmt_terminates(st.body)
                    if st.orelse and not try_terminates:
                        d_try_end = _flow_stmts(st.orelse, d_try)
                        try_terminates = _stmt_terminates(st.orelse)
                    cand_sets = ([] if try_terminates else [d_try_end]) + h_fallthrough_sets
                    if cand_sets:
                        fallthrough_defs = set(cand_sets[0])
                        for cs in cand_sets[1:]:
                            fallthrough_defs &= cs
                    else:
                        fallthrough_defs = set(entry_defs)
                    if st.finalbody:
                        # `finally` runs on BOTH terminating paths, uncaught exceptions at entry, and normal fallthrough
                        fin_paths = [entry_defs, d_try, d_try_end, *h_all_exit_sets]
                        fin_entry = set(fin_paths[0])
                        for fp in fin_paths[1:]:
                            fin_entry &= fp
                        fin_out = _flow_stmts(st.finalbody, fin_entry)
                        defs = _flow_stmts(st.finalbody, fallthrough_defs) if fallthrough_defs != fin_entry else fin_out
                    else:
                        defs = fallthrough_defs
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
    """Detect zero-argument `Doc()` calls (`TypeError` at import time in `typing_extensions.Doc`, `BUG-SW-161a`) with lexical-scope binding resolution."""
    try:
        tree = ast.parse(src, filename=filename)
    except (SyntaxError, RecursionError):
        return []

    lines: list[int] = []
    try_types: tuple[type[ast.AST], ...] = (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)

    def _extract_names(target: ast.AST) -> set[str]:
        out_n: set[str] = set()
        if isinstance(target, ast.Name):
            out_n.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for el in target.elts:
                out_n.update(_extract_names(el))
        elif isinstance(target, ast.Starred):
            out_n.update(_extract_names(target.value))
        return out_n

    def _param_names(args: ast.arguments) -> set[str]:
        pnames = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
        if args.vararg:
            pnames.add(args.vararg.arg)
        if args.kwarg:
            pnames.add(args.kwarg.arg)
        return pnames

    def _is_annotated_subscript(n: ast.AST) -> bool:
        if not isinstance(n, ast.Subscript):
            return False
        return (isinstance(n.value, ast.Name) and n.value.id == "Annotated") or (
            isinstance(n.value, ast.Attribute) and n.value.attr == "Annotated"
        )

    def _collect_scope_bindings(stmts: list[ast.stmt]) -> dict[str, str]:
        """Collect name bindings in a single lexical scope (`'doc_fn' | 'typing_mod' | 'other'`) without descending into nested scopes."""
        binds: dict[str, str] = {}
        non_local: set[str] = set()

        def _walk_stmt(st: ast.stmt) -> None:
            if isinstance(st, (ast.Global, ast.Nonlocal)):
                non_local.update(st.names)
                return
            if isinstance(st, ast.ImportFrom):
                is_typing = st.module in ("typing", "typing_extensions") and st.level == 0
                for al in st.names:
                    if al.name == "*":
                        continue
                    bound = al.asname or al.name
                    binds[bound] = "doc_fn" if (is_typing and al.name == "Doc") else "other"
                return
            if isinstance(st, ast.Import):
                for al in st.names:
                    bound = al.asname or al.name.split(".", 1)[0]
                    if al.name in ("typing", "typing_extensions") and ("." not in al.name or al.asname):
                        binds[bound] = "typing_mod"
                    else:
                        binds[bound] = "other"
                return
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if st.name == "Doc":
                    req_pos = len(st.args.posonlyargs) + len(st.args.args) - len(st.args.defaults)
                    req_kw = sum(1 for d in st.args.kw_defaults if d is None)
                    binds[st.name] = "doc_fn" if (req_pos >= 1 or req_kw >= 1) else "other"
                else:
                    binds[st.name] = "other"
                return
            if isinstance(st, ast.ClassDef):
                binds[st.name] = "other"
                return
            if isinstance(st, ast.Assign):
                for tg in st.targets:
                    for nm in _extract_names(tg):
                        binds[nm] = "other"
                return
            if isinstance(st, ast.AnnAssign):
                if st.value is not None:
                    for nm in _extract_names(st.target):
                        binds[nm] = "other"
                return
            if isinstance(st, ast.AugAssign):
                for nm in _extract_names(st.target):
                    binds[nm] = "other"
                return
            if isinstance(st, (ast.For, ast.AsyncFor)):
                for nm in _extract_names(st.target):
                    binds[nm] = "other"
                for sub in (*st.body, *st.orelse):
                    _walk_stmt(sub)
                return
            if isinstance(st, (ast.With, ast.AsyncWith)):
                for it in st.items:
                    if it.optional_vars is not None:
                        for nm in _extract_names(it.optional_vars):
                            binds[nm] = "other"
                for sub in st.body:
                    _walk_stmt(sub)
                return
            if isinstance(st, ast.If):
                for sub in (*st.body, *st.orelse):
                    _walk_stmt(sub)
                return
            if isinstance(st, ast.While):
                for sub in (*st.body, *st.orelse):
                    _walk_stmt(sub)
                return
            if isinstance(st, try_types):
                for sub in (*st.body, *st.orelse, *st.finalbody):
                    _walk_stmt(sub)
                for h in st.handlers:
                    if h.name:
                        binds[h.name] = "other"
                    for sub in h.body:
                        _walk_stmt(sub)
                return
            if isinstance(st, ast.Match):
                for case in st.cases:
                    for sub in case.body:
                        _walk_stmt(sub)

        for s in stmts:
            _walk_stmt(s)
        for nl in non_local:
            binds.pop(nl, None)
        return binds

    def _scan_expr(expr: ast.AST | None, env: dict[str, str], in_annotated: bool) -> None:
        if expr is None:
            return
        now_ann = in_annotated or _is_annotated_subscript(expr)
        if isinstance(expr, ast.Lambda):
            for dflt in expr.args.defaults:
                _scan_expr(dflt, env, now_ann)
            for kdflt in expr.args.kw_defaults:
                if kdflt is not None:
                    _scan_expr(kdflt, env, now_ann)
            lam_env = dict(env)
            for p_nm in _param_names(expr.args):
                lam_env[p_nm] = "other"
            _scan_expr(expr.body, lam_env, now_ann)
            return
        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            comp_env = dict(env)
            for gen in expr.generators:
                _scan_expr(gen.iter, comp_env, now_ann)
                for t_nm in _extract_names(gen.target):
                    comp_env[t_nm] = "other"
                for if_c in gen.ifs:
                    _scan_expr(if_c, comp_env, now_ann)
            if isinstance(expr, ast.DictComp):
                _scan_expr(expr.key, comp_env, now_ann)
                _scan_expr(expr.value, comp_env, now_ann)
            else:
                _scan_expr(expr.elt, comp_env, now_ann)
            return
        if isinstance(expr, ast.Call) and not expr.args and not expr.keywords:
            is_bad = False
            if isinstance(expr.func, ast.Name):
                bkind = env.get(expr.func.id)
                if bkind == "doc_fn" or (expr.func.id == "Doc" and now_ann and bkind is None):
                    is_bad = True
            elif isinstance(expr.func, ast.Attribute) and expr.func.attr == "Doc":
                if isinstance(expr.func.value, ast.Name):
                    vkind = env.get(expr.func.value.id)
                    if vkind == "typing_mod" or (now_ann and vkind is None):
                        is_bad = True
                elif now_ann:
                    is_bad = True
            if is_bad:
                lines.append(int(getattr(expr, "lineno", 0) or 0))
        for ch in ast.iter_child_nodes(expr):
            _scan_expr(ch, env, now_ann)

    def _scan_fn_signature(fn: ast.FunctionDef | ast.AsyncFunctionDef, env: dict[str, str]) -> None:
        for dec in fn.decorator_list:
            _scan_expr(dec, env, False)
        for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs):
            if arg.annotation is not None:
                _scan_expr(arg.annotation, env, False)
        if fn.args.vararg and fn.args.vararg.annotation is not None:
            _scan_expr(fn.args.vararg.annotation, env, False)
        if fn.args.kwarg and fn.args.kwarg.annotation is not None:
            _scan_expr(fn.args.kwarg.annotation, env, False)
        if fn.returns is not None:
            _scan_expr(fn.returns, env, False)
        for dflt in fn.args.defaults:
            _scan_expr(dflt, env, False)
        for kdflt in fn.args.kw_defaults:
            if kdflt is not None:
                _scan_expr(kdflt, env, False)

    def _scan_stmts(
        stmts: list[ast.stmt],
        env: dict[str, str],
        *,
        outer_env_for_defs: dict[str, str] | None = None,
    ) -> None:
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _scan_fn_signature(st, env)
                base_env = outer_env_for_defs if outer_env_for_defs is not None else env
                fn_env = dict(base_env)
                fn_env.update(_collect_scope_bindings(st.body))
                for p_nm in _param_names(st.args):
                    fn_env[p_nm] = "other"
                _scan_stmts(st.body, fn_env)
            elif isinstance(st, ast.ClassDef):
                for dec in st.decorator_list:
                    _scan_expr(dec, env, False)
                for base in st.bases:
                    _scan_expr(base, env, False)
                for kw in st.keywords:
                    _scan_expr(kw.value, env, False)
                base_env = outer_env_for_defs if outer_env_for_defs is not None else env
                cls_env = dict(base_env)
                cls_env.update(_collect_scope_bindings(st.body))
                _scan_stmts(st.body, cls_env, outer_env_for_defs=base_env)
            elif isinstance(st, ast.If):
                _scan_expr(st.test, env, False)
                _scan_stmts(st.body, env, outer_env_for_defs=outer_env_for_defs)
                _scan_stmts(st.orelse, env, outer_env_for_defs=outer_env_for_defs)
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                _scan_expr(st.iter, env, False)
                _scan_stmts(st.body, env, outer_env_for_defs=outer_env_for_defs)
                _scan_stmts(st.orelse, env, outer_env_for_defs=outer_env_for_defs)
            elif isinstance(st, ast.While):
                _scan_expr(st.test, env, False)
                _scan_stmts(st.body, env, outer_env_for_defs=outer_env_for_defs)
                _scan_stmts(st.orelse, env, outer_env_for_defs=outer_env_for_defs)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                for it in st.items:
                    _scan_expr(it.context_expr, env, False)
                _scan_stmts(st.body, env, outer_env_for_defs=outer_env_for_defs)
            elif isinstance(st, try_types):
                _scan_stmts(st.body, env, outer_env_for_defs=outer_env_for_defs)
                for h in st.handlers:
                    if h.type is not None:
                        _scan_expr(h.type, env, False)
                    _scan_stmts(h.body, env, outer_env_for_defs=outer_env_for_defs)
                _scan_stmts(st.orelse, env, outer_env_for_defs=outer_env_for_defs)
                _scan_stmts(st.finalbody, env, outer_env_for_defs=outer_env_for_defs)
            elif isinstance(st, ast.Match):
                _scan_expr(st.subject, env, False)
                for case in st.cases:
                    if case.guard is not None:
                        _scan_expr(case.guard, env, False)
                    _scan_stmts(case.body, env, outer_env_for_defs=outer_env_for_defs)
            else:
                for ch in ast.iter_child_nodes(st):
                    if isinstance(ch, ast.expr):
                        _scan_expr(ch, env, False)

    try:
        top_env = _collect_scope_bindings(tree.body)
        _scan_stmts(tree.body, top_env)
    except RecursionError:
        return []
    return sorted(lines)
