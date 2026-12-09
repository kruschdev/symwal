import ast

from symwal.graph.indexer import _iter_block_defs


def _public_class_members(src: str, filename: str = "<module>") -> dict[str, set[str]]:
    """Collect public methods, properties, and dataclass/class fields on top-level public classes (`ARCH-SW-66`, `BUG-SW-78`)."""
    try:
        tree = ast.parse(src, filename=filename)
    except SyntaxError:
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


def _undefined_basefree_self_attrs(src: str, filename: str = "<module>") -> dict[tuple[str, str], int]:
    """Detect `self.<missing>()` on base-free classes like `ThemeStack._clear_cache()` (`ARCH-SW-67`) with zero inheritance false positives."""
    try:
        tree = ast.parse(src, filename=filename)
    except SyntaxError:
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
            elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name):
                defined.add(sub.target.id)
        for n in ast.walk(cls):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "setattr":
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
        for n in ast.walk(cls):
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
    except SyntaxError:
        return {}
    out: dict[str, tuple[set[str], set[str], set[str]]] = {}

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
        return names

    def _visit_fn(fn: ast.FunctionDef | ast.AsyncFunctionDef, prefix: str = "") -> None:
        qn = f"{prefix}.{fn.name}" if prefix else fn.name
        param_inits: set[str] = set()
        for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs:
            param_inits.add(a.arg)
        if fn.args.vararg:
            param_inits.add(fn.args.vararg.arg)
        if fn.args.kwarg:
            param_inits.add(fn.args.kwarg.arg)

        any_assigned: set[str] = set()
        loaded: set[str] = set()
        for n in fn.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            for sub in ast.walk(n):
                if sub is not n and isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                    continue
                if isinstance(sub, ast.Name):
                    if isinstance(sub.ctx, ast.Store):
                        any_assigned.add(sub.id)
                    elif isinstance(sub.ctx, ast.Load):
                        loaded.add(sub.id)

        may_read_unbound: set[str] = set()

        def _scan_expr(expr: ast.AST | None, def_set: set[str]) -> None:
            if expr is None:
                return
            if isinstance(expr, ast.Lambda):
                lam_args = {a.arg for a in (expr.args.posonlyargs + expr.args.args + expr.args.kwonlyargs)}
                if expr.args.vararg:
                    lam_args.add(expr.args.vararg.arg)
                if expr.args.kwarg:
                    lam_args.add(expr.args.kwarg.arg)
                _scan_expr(expr.body, def_set | lam_args)
                return
            if isinstance(expr, ast.NamedExpr) and isinstance(expr.target, ast.Name):
                _scan_expr(expr.value, def_set)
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
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    defs.add(st.name)
                elif isinstance(st, (ast.Import, ast.ImportFrom)):
                    for al in st.names:
                        if al.name != "*":
                            defs.add(al.asname or al.name.split(".", 1)[0])
                elif isinstance(st, ast.Assign):
                    _scan_expr(st.value, defs)
                    for tg in st.targets:
                        defs.update(_extract_target_names(tg))
                elif isinstance(st, ast.AnnAssign):
                    if st.value is not None:
                        _scan_expr(st.value, defs)
                        defs.update(_extract_target_names(st.target))
                elif isinstance(st, ast.AugAssign):
                    _scan_expr(st.target, defs)
                    _scan_expr(st.value, defs)
                    defs.update(_extract_target_names(st.target))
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
                    loop_defs = set(defs) | _extract_target_names(st.target)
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
                            defs.update(_extract_target_names(item.optional_vars))
                    defs = _flow_stmts(st.body, defs)
                elif isinstance(st, ast.Try):
                    d_try = _flow_stmts(st.body, defs)
                    h_sets: list[set[str]] = []
                    for h in st.handlers:
                        h_in = set(defs)
                        if h.name:
                            h_in.add(h.name)
                        if not _stmt_terminates(h.body):
                            h_sets.append(_flow_stmts(h.body, h_in))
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
                else:
                    for ch in ast.iter_child_nodes(st):
                        if isinstance(ch, ast.expr):
                            _scan_expr(ch, defs)
            return defs

        final_defs = _flow_stmts(fn.body, param_inits)
        safe_inits = param_inits | final_defs | (any_assigned - may_read_unbound)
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
    """Detect `@property` / `@cached_property` methods requiring >= 2 positional args (`BUG-SW-141`)."""
    try:
        tree = ast.parse(src, filename=filename)
    except SyntaxError:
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
                req_pos = len(sub.args.posonlyargs) + len(sub.args.args) - len(sub.args.defaults)
                if req_pos >= 2:
                    bad[(cls.name, sub.name)] = (prop_dec, int(getattr(sub, "lineno", 0) or 0), req_pos)
    return bad


def _zero_arg_doc_calls(src: str, filename: str = "<module>") -> list[int]:
    """Detect zero-argument `Doc()` calls (`TypeError` at import time in `typing_extensions.Doc`, `BUG-SW-161a`)."""
    try:
        tree = ast.parse(src, filename=filename)
    except SyntaxError:
        return []
    lines: list[int] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and not node.args
            and not node.keywords
            and (
                (isinstance(node.func, ast.Name) and node.func.id == "Doc")
                or (isinstance(node.func, ast.Attribute) and node.func.attr == "Doc")
            )
        ):
            lno = int(getattr(node, "lineno", 0) or 0)
            if lno not in lines:
                lines.append(lno)
    return sorted(lines)
