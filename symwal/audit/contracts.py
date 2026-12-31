"""Counterfactual API signature, `@overload`, template, and `@dataclass` contract checks."""

from __future__ import annotations

import ast
import contextlib
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from symwal.config import SKIP_DIRS
from symwal.graph.indexer import _iter_block_defs

__all__ = ["_check_api_and_template_contracts"]


def _check_api_and_template_contracts(
    base_src: str, cur_src: str, filename: str = "<module>", repo_root: Path | None = None
) -> list[str]:
    """Verify counterfactual public signature compatibility, `@overload` <-> concrete parity, `.format()` template braces, literal `\\n` collapse, and `@dataclass` base `__hash__` (`BUG-SW-174..175`)."""
    import string

    if not base_src or not cur_src:
        return []
    try:
        b_tree = ast.parse(base_src, filename=filename)
        c_tree = ast.parse(cur_src, filename=filename)
    except (SyntaxError, RecursionError):
        return []

    diags: list[str] = []

    def _is_overload_fn(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
        for dec in fn.decorator_list:
            if (isinstance(dec, ast.Name) and dec.id == "overload") or (
                isinstance(dec, ast.Attribute) and dec.attr == "overload"
            ):
                return True
        return False

    def _accessor_role(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
        for dec in fn.decorator_list:
            if isinstance(dec, ast.Attribute) and dec.attr in ("setter", "deleter"):
                return dec.attr
        return ""

    def _param_profile(fn: ast.FunctionDef | ast.AsyncFunctionDef, is_method: bool) -> dict[str, Any]:
        posonly = [a.arg for a in fn.args.posonlyargs]
        pos_or_kw = [a.arg for a in fn.args.args]
        if is_method:
            if posonly:
                if posonly[0] in ("self", "cls"):
                    posonly = posonly[1:]
            elif pos_or_kw and pos_or_kw[0] in ("self", "cls"):
                pos_or_kw = pos_or_kw[1:]
        all_pos = posonly + pos_or_kw
        n_def = len(fn.args.defaults)
        n_req_pos = max(0, len(all_pos) - n_def)
        req_posonly_count = min(len(posonly), n_req_pos)
        req_pos_or_kw = all_pos[len(posonly) : n_req_pos] if n_req_pos > len(posonly) else []
        req_kwonly = [
            a.arg
            for a, d in zip(fn.args.kwonlyargs, fn.args.kw_defaults, strict=False)
            if d is None
        ]
        return {
            "posonly": posonly,
            "pos_or_kw": pos_or_kw,
            "all_pos": all_pos,
            "req_posonly_count": req_posonly_count,
            "req_pos_count": n_req_pos,
            "req_pos_or_kw": req_pos_or_kw,
            "req_kwonly": req_kwonly,
            "all_pos_or_kw": set(pos_or_kw),
            "all_kwonly": {a.arg for a in fn.args.kwonlyargs},
            "has_vararg": fn.args.vararg is not None,
            "has_kwarg": fn.args.kwarg is not None,
        }

    def _all_explicit_params(fn: ast.FunctionDef | ast.AsyncFunctionDef, is_method: bool) -> set[str]:
        prof = _param_profile(fn, is_method)
        return set(prof["all_pos"]) | prof["all_kwonly"]

    def _collect_callables(tree: ast.Module):
        req_map: dict[str, tuple[dict[str, Any], int]] = {}
        ov_groups: dict[str, tuple[list[ast.FunctionDef | ast.AsyncFunctionDef], ast.FunctionDef | ast.AsyncFunctionDef | None]] = {}

        def _scan_scope(body: list[ast.stmt], prefix: str, is_method: bool) -> None:
            by_key: dict[tuple[str, str], list[ast.FunctionDef | ast.AsyncFunctionDef]] = defaultdict(list)
            for n in _iter_block_defs(body):
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    by_key[(n.name, _accessor_role(n))].append(n)
            for (fn_nm, role), defs in by_key.items():
                base_qn = f"{prefix}.{fn_nm}" if prefix else fn_nm
                qn = f"{base_qn}@{role}" if role else base_qn
                ovs = [d for d in defs if _is_overload_fn(d)]
                impls = [d for d in defs if not _is_overload_fn(d)]
                impl = impls[-1] if impls else None
                if ovs and not role:
                    ov_groups[qn] = (ovs, impl)
                if impl is not None and not fn_nm.startswith("_") and not (prefix and prefix.startswith("_")):
                    req_map[qn] = (_param_profile(impl, is_method), int(getattr(impl, "lineno", 0) or 0))

        _scan_scope(tree.body, "", False)
        for top in _iter_block_defs(tree.body):
            if isinstance(top, ast.ClassDef):
                _scan_scope(top.body, top.name, True)
        return req_map, ov_groups

    b_req, b_ov = _collect_callables(b_tree)
    c_req, c_ov = _collect_callables(c_tree)

    # 1. Required parameter added without default or positional param converted to keyword-only on existing public callable (`BUG-SW-174a`, `rich_3052`)
    for qn, (c_prof, c_lno) in c_req.items():
        if qn in b_req:
            b_prof = b_req[qn][0]
            b_posonly_req_slots = b_prof["req_posonly_count"]
            c_all_req_pos = c_prof["all_pos"][: c_prof["req_pos_count"]]
            added_req: list[str] = []
            for idx, p in enumerate(c_all_req_pos):
                if idx < c_prof["req_posonly_count"]:
                    # Positional-only rename is non-breaking; only flag if required positional count increased
                    if idx >= b_prof["req_pos_count"]:
                        added_req.append(p)
                else:
                    if (
                        p not in b_prof["req_pos_or_kw"]
                        and p not in b_prof["req_kwonly"]
                        and idx >= b_posonly_req_slots
                    ):
                        added_req.append(p)
            for p in c_prof["req_kwonly"]:
                if p not in b_prof["req_kwonly"] and p not in b_prof["pos_or_kw"]:
                    added_req.append(p)
            if added_req:
                diags.append(
                    f"Line {c_lno}: '{qn}' added required parameter(s) {added_req} without default values (breaks existing callers) — give {added_req} a default value or read from self!"
                )
            moved_to_kwonly = [
                p
                for p in b_prof["all_pos"]
                if p in c_prof["all_kwonly"]
                and p not in c_prof["all_pos"]
                and (p in c_prof["req_kwonly"] or not c_prof["has_vararg"])
            ]
            if moved_to_kwonly:
                diags.append(
                    f"Line {c_lno}: '{qn}' changed positional parameter(s) {moved_to_kwonly} to keyword-only (breaks existing positional callers) — keep {moved_to_kwonly} positional-or-keyword!"
                )
            c_req_posonly = set(c_prof["posonly"][: c_prof["req_posonly_count"]])
            moved_to_posonly = [
                p
                for p in (*b_prof["pos_or_kw"], *b_prof["all_kwonly"])
                if p in c_prof["posonly"]
                and p not in c_prof["all_pos_or_kw"]
                and p not in c_prof["all_kwonly"]
                and (p in c_req_posonly or not c_prof["has_kwarg"])
            ]
            if moved_to_posonly:
                diags.append(
                    f"Line {c_lno}: '{qn}' changed keyword-accepting parameter(s) {moved_to_posonly} to positional-only (breaks existing keyword callers) — keep {moved_to_posonly} positional-or-keyword!"
                )

    # 2. `@overload` <-> concrete `def` parameter mismatch (`BUG-SW-174b`, `rich_3052`)
    def _uncovered_overload_params(
        ovs: list[ast.FunctionDef | ast.AsyncFunctionDef],
        impl: ast.FunctionDef | ast.AsyncFunctionDef | None,
        is_m: bool,
    ) -> tuple[set[str], set[str], set[str]]:
        ov_union: set[str] = set()
        ov_profs: list[dict[str, Any]] = []
        for ov_fn in ovs:
            ov_prof = _param_profile(ov_fn, is_m)
            ov_profs.append(ov_prof)
            ov_union |= set(ov_prof["all_pos"]) | ov_prof["all_kwonly"]
        if impl is None:
            return ov_union, set(), set()
        impl_prof = _param_profile(impl, is_m)
        impl_pos_slots = impl_prof["all_pos"]
        impl_pos_or_kw_set = set(impl_prof["pos_or_kw"])
        impl_kwonly_set = set(impl_prof["all_kwonly"])
        impl_explicit = set(impl_pos_slots) | impl_kwonly_set
        has_vararg = bool(impl_prof["has_vararg"])
        has_kwarg = bool(impl_prof["has_kwarg"])
        impl_posonly_req_count = int(impl_prof["req_posonly_count"])
        uncovered: set[str] = set()
        for ov_prof in ov_profs:
            for idx, p in enumerate(ov_prof["all_pos"]):
                if not (has_vararg or idx < len(impl_pos_slots)):
                    uncovered.add(p)
            ov_pos_or_kw_set = ov_prof["all_pos_or_kw"]
            var_kw_ok = has_kwarg and (impl_posonly_req_count <= int(ov_prof["req_posonly_count"]))
            for idx_kw, p in enumerate(ov_prof["all_pos"]):
                if p not in ov_pos_or_kw_set:
                    continue
                occupied = set(impl_pos_slots[:idx_kw])
                slot_collision = (p in impl_pos_or_kw_set) and (p in occupied)
                explicit_kw_ok = (p in impl_kwonly_set) or (p in impl_pos_or_kw_set and p not in occupied)
                if slot_collision or not (explicit_kw_ok or var_kw_ok):
                    uncovered.add(p)
            kwonly_occupied = (
                set(impl_pos_slots)
                if ov_prof["has_vararg"]
                else set(impl_pos_slots[: len(ov_prof["all_pos"])])
            )
            for p in ov_prof["all_kwonly"]:
                slot_collision = (p in impl_pos_or_kw_set) and (p in kwonly_occupied)
                explicit_kw_ok = (p in impl_kwonly_set) or (p in impl_pos_or_kw_set and p not in kwonly_occupied)
                if slot_collision or not (explicit_kw_ok or var_kw_ok):
                    uncovered.add(p)
            if ov_prof["has_kwarg"]:
                ov_named_kw = ov_pos_or_kw_set | ov_prof["all_kwonly"]
                for p in kwonly_occupied:
                    if p in impl_pos_or_kw_set and p not in ov_named_kw:
                        uncovered.add(p)
        return ov_union, impl_explicit, uncovered

    for qn, (c_ovs, c_impl) in c_ov.items():
        if c_impl is None:
            continue
        is_m = "." in qn
        ov_union, impl_explicit, c_uncovered = _uncovered_overload_params(c_ovs, c_impl, is_m)
        b_ovs, b_impl = b_ov.get(qn, ([], None))
        _b_ov_union, b_impl_explicit, b_uncovered = _uncovered_overload_params(b_ovs, b_impl, is_m)

        stub_spans_ov = [
            f"L{min([ov.lineno, *(getattr(d, 'lineno', ov.lineno) for d in ov.decorator_list)])}-{getattr(ov, 'end_lineno', ov.lineno)}"
            for ov in c_ovs
        ]
        miss_impl = sorted(c_uncovered - b_uncovered)
        if miss_impl:
            diags.append(
                f"Line {c_impl.lineno}: '@overload' for '{qn}' ({stub_spans_ov}) declares parameter(s) {miss_impl} missing from concrete 'def {c_impl.name}' (raises TypeError at runtime — add {miss_impl} with defaults to concrete 'def {c_impl.name}' and forward them)!"
            )
        added_on_impl = (impl_explicit - b_impl_explicit) if b_impl is not None else set()
        miss_ov = sorted(added_on_impl - ov_union)
        if miss_ov:
            diags.append(
                f"Line {c_impl.lineno}: concrete 'def {c_impl.name}' added parameter(s) {miss_ov} missing from its '@overload' stubs at {stub_spans_ov}!"
            )

    # 3. String constant literal `\n` collapse & `.format()` unescaped brace corruption (`BUG-SW-175`, `rich_3043`)
    def _collect_str_consts(tree: ast.Module) -> dict[str, tuple[str, int]]:
        consts: dict[str, tuple[str, int]] = {}

        def _scan_c(body: list[ast.stmt], pref: str) -> None:
            for st in body:
                if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                    if isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
                        nm = f"{pref}.{st.targets[0].id}" if pref else st.targets[0].id
                        consts[nm] = (st.value.value, int(getattr(st, "lineno", 0) or 0))
                elif (
                    isinstance(st, ast.AnnAssign)
                    and isinstance(st.target, ast.Name)
                    and st.value is not None
                    and isinstance(st.value, ast.Constant)
                    and isinstance(st.value.value, str)
                ):
                    nm = f"{pref}.{st.target.id}" if pref else st.target.id
                    consts[nm] = (st.value.value, int(getattr(st, "lineno", 0) or 0))

        _scan_c(tree.body, "")
        for top in tree.body:
            if isinstance(top, ast.ClassDef):
                _scan_c(top.body, top.name)
        return consts

    b_consts = _collect_str_consts(b_tree)
    c_consts = _collect_str_consts(c_tree)
    fmt = string.Formatter()

    def _parse_format_field_name(fn: str) -> tuple[bool, str]:
        """Validate PEP 3101 `field_name` grammar and return `(ok, named_root)` (`""` for positional)."""
        if fn == "":
            return True, ""
        idx = 0
        n = len(fn)
        while idx < n and fn[idx] not in ".[":
            idx += 1
        root = fn[:idx]
        if root and not (root.isdigit() or root.isidentifier()):
            return False, ""
        while idx < n:
            ch = fn[idx]
            if ch == ".":
                nxt = idx + 1
                while nxt < n and fn[nxt] not in ".[":
                    nxt += 1
                attr = fn[idx + 1 : nxt]
                if not attr or not attr.isidentifier():
                    return False, ""
                idx = nxt
            elif ch == "[":
                close = fn.find("]", idx + 1)
                if close == -1 or close == idx + 1:
                    return False, ""
                idx_seg = fn[idx + 1 : close]
                if "\n" in idx_seg or "{" in idx_seg or "}" in idx_seg:
                    return False, ""
                idx = close + 1
            else:
                return False, ""
        return True, ("" if root.isdigit() else root)

    def _extract_format_fields(
        tpl_s: str,
        depth: int = 0,
        *,
        css_baseline_lit: str = "",
        baseline_field_pairs: set[tuple[str, str]] | None = None,
    ) -> tuple[bool, bool, list[str], set[tuple[str, str]], str]:
        if depth > 4:
            return False, False, [], set(), ""
        has_any_field = False
        named_roots: list[str] = []
        field_pairs: set[tuple[str, str]] = set()
        lit_parts: list[str] = []
        try:
            parsed = list(fmt.parse(tpl_s))
        except ValueError:
            return False, False, [], set(), ""
        for lit, fn, fspec, conv in parsed:
            if lit:
                lit_parts.append(lit)
            if fn is not None:
                has_any_field = True
                if conv is not None and conv not in ("r", "s", "a"):
                    return False, False, [], set(), ""
                ok_fn, root_nm = _parse_format_field_name(fn)
                if not ok_fn:
                    return False, False, [], set(), ""
                if root_nm:
                    named_roots.append(root_nm)
                field_pairs.add((fn, fspec or ""))
                if fspec:
                    # Reject unescaped CSS declaration blocks like `{color:red;}` only when escaped braces were dropped and a matching `{{fn:...;...}}` block literally existed in baseline literals
                    if (
                        css_baseline_lit
                        and ";" in fspec
                        and not (len(fspec) >= 2 and fspec[0] == ";" and fspec[1] in "<>=^")
                        and (fn, fspec) not in (baseline_field_pairs or ())
                        and (
                            f"{{{fn}:{fspec}}}" in css_baseline_lit
                            or re.search(rf"\{{{re.escape(fn)}:[^}}]*;[^}}]*\}}", css_baseline_lit)
                        )
                    ):
                        return False, False, [], set(), ""
                    if "{" in fspec or "}" in fspec:
                        ok_sub, _sub_has, sub_roots, sub_pairs, sub_lit = _extract_format_fields(
                            fspec,
                            depth + 1,
                            css_baseline_lit=css_baseline_lit,
                            baseline_field_pairs=baseline_field_pairs,
                        )
                        if not ok_sub:
                            return False, False, [], set(), ""
                        named_roots.extend(sub_roots)
                        field_pairs.update(sub_pairs)
                        if sub_lit:
                            lit_parts.append(sub_lit)
        return True, has_any_field, named_roots, field_pairs, "".join(lit_parts)

    def _collect_format_call_sites(f_txt: str, qn: str, fname: str) -> list[tuple[bool, set[str]]]:
        """Inspect AST `.format(...)` calls on receivers matching qualified name `qn`, returning per-site `(has_splat, kw_names)`."""
        try:
            f_tree = ast.parse(f_txt, filename=fname)
        except (SyntaxError, RecursionError):
            return []
        owner_cls, _, leaf = qn.rpartition(".")
        cls_names: set[str] = set()
        cls_direct_bases: dict[str, set[str]] = {}
        cls_own_attrs: dict[str, set[str]] = {}

        def _base_name(b: ast.expr) -> str | None:
            if isinstance(b, ast.Subscript):
                b = b.value
            if isinstance(b, ast.Name):
                return b.id
            if isinstance(b, ast.Attribute):
                return b.attr
            return None

        for nd in ast.walk(f_tree):
            if isinstance(nd, ast.ClassDef):
                cls_names.add(nd.name)
                bases_set = cls_direct_bases.setdefault(nd.name, set())
                for b in nd.bases:
                    bn = _base_name(b)
                    if bn:
                        bases_set.add(bn)
                attrs_set = cls_own_attrs.setdefault(nd.name, set())
                for st in nd.body:
                    if isinstance(st, ast.Assign):
                        for tg in st.targets:
                            if isinstance(tg, ast.Name):
                                attrs_set.add(tg.id)
                    elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
                        attrs_set.add(st.target.id)
                    elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        attrs_set.add(st.name)

        def _inherits_without_override(cn: str, target_cls: str, attr_leaf: str) -> bool:
            if cn == target_cls:
                return False
            if attr_leaf in cls_own_attrs.get(cn, ()):
                return False
            visited: set[str] = {cn}
            frontier = list(cls_direct_bases.get(cn, ()))
            while frontier:
                cur_b = frontier.pop()
                if cur_b == target_cls:
                    return True
                if cur_b in visited:
                    continue
                visited.add(cur_b)
                if attr_leaf in cls_own_attrs.get(cur_b, ()):
                    continue
                frontier.extend(cls_direct_bases.get(cur_b, ()))
            return False

        def _expr_target_cls(rv: ast.expr) -> str | None:
            if isinstance(rv, ast.Name):
                return rv.id
            if isinstance(rv, ast.Attribute):
                return rv.attr
            if isinstance(rv, ast.Call):
                if isinstance(rv.func, ast.Name):
                    return rv.func.id
                if isinstance(rv.func, ast.Attribute):
                    return rv.func.attr
            return None

        sites: list[tuple[bool, set[str]]] = []
        # Stack entries: (node, enclosing_cls, enclosing_own_attrs, in_class_body)
        stack: list[tuple[ast.AST, str | None, set[str], bool]] = [
            (f_tree, None, set(), False)
        ]
        while stack:
            nd, enc_cls, enc_attrs, in_cls_body = stack.pop()
            if isinstance(nd, ast.ClassDef):
                c_attrs = cls_own_attrs.get(nd.name, set())
                for st in reversed(nd.body):
                    stack.append((st, nd.name, c_attrs, True))
                for kw in reversed(nd.keywords):
                    stack.append((kw.value, enc_cls, enc_attrs, in_cls_body))
                for b in reversed(nd.bases):
                    stack.append((b, enc_cls, enc_attrs, in_cls_body))
                for dec in reversed(nd.decorator_list):
                    stack.append((dec, enc_cls, enc_attrs, in_cls_body))
                continue
            if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for st in reversed(nd.body):
                    stack.append((st, enc_cls, enc_attrs, False))
                for dflt in reversed(nd.args.defaults):
                    stack.append((dflt, enc_cls, enc_attrs, in_cls_body))
                for kdflt in reversed(nd.args.kw_defaults):
                    if kdflt is not None:
                        stack.append((kdflt, enc_cls, enc_attrs, in_cls_body))
                for dec in reversed(nd.decorator_list):
                    stack.append((dec, enc_cls, enc_attrs, in_cls_body))
                continue
            if isinstance(nd, ast.Lambda):
                stack.append((nd.body, enc_cls, enc_attrs, False))
                for dflt in reversed(nd.args.defaults):
                    stack.append((dflt, enc_cls, enc_attrs, in_cls_body))
                for kdflt in reversed(nd.args.kw_defaults):
                    if kdflt is not None:
                        stack.append((kdflt, enc_cls, enc_attrs, in_cls_body))
                continue
            if isinstance(nd, ast.Call) and isinstance(nd.func, ast.Attribute) and nd.func.attr == "format":
                recv = nd.func.value
                matched = False
                if owner_cls:
                    if isinstance(recv, ast.Attribute) and recv.attr == leaf:
                        rv = recv.value
                        if isinstance(rv, ast.Name) and rv.id in ("self", "cls"):
                            if enc_cls == owner_cls or (
                                enc_cls is not None and _inherits_without_override(enc_cls, owner_cls, leaf)
                            ):
                                matched = True
                        else:
                            cand_cls = _expr_target_cls(rv)
                            if cand_cls == owner_cls or (
                                cand_cls is not None and _inherits_without_override(cand_cls, owner_cls, leaf)
                            ):
                                matched = True
                    elif isinstance(recv, ast.Name) and recv.id == leaf and in_cls_body and enc_cls == owner_cls:
                        matched = True
                else:
                    if isinstance(recv, ast.Name) and recv.id == leaf:
                        if not (in_cls_body and leaf in enc_attrs):
                            matched = True
                    elif isinstance(recv, ast.Attribute) and recv.attr == leaf:
                        rv = recv.value
                        if not (
                            (isinstance(rv, ast.Name) and (rv.id in ("self", "cls") or rv.id in cls_names))
                            or (isinstance(rv, ast.Attribute) and rv.attr in cls_names)
                        ):
                            matched = True
                if matched:
                    has_splat = any(kw.arg is None for kw in nd.keywords)
                    kws = {kw.arg for kw in nd.keywords if kw.arg is not None}
                    sites.append((has_splat, kws))
            children = list(ast.iter_child_nodes(nd))
            for ch in reversed(children):
                stack.append((ch, enc_cls, enc_attrs, in_cls_body))
        return sites

    for qn, (c_val, c_lno) in c_consts.items():
        if qn not in b_consts:
            continue
        b_val, _ = b_consts[qn]
        if c_val == b_val:
            continue
        if b_val.count("\n") >= 3 and "\\n" not in b_val and c_val.count("\n") == 0 and c_val.count("\\n") >= 3:
            diags.append(
                f"Line {c_lno}: String constant '{qn}' collapsed multi-line text into literal '\\\\n' escape characters (0 real newlines) — write real multi-line text via ['replace_span', ...]!"
            )
        b_ok_fmt, b_has_fields, b_named, b_field_pairs, b_lit_text = _extract_format_fields(b_val)
        has_clean_tpl = b_ok_fmt and b_has_fields
        if has_clean_tpl:
            dropped_escaped_braces = ("{{" in b_val and c_val.count("{{") < b_val.count("{{")) or (
                "}}" in b_val and c_val.count("}}") < b_val.count("}}")
            )
            c_ok_fmt, _c_has_fields, c_named, _c_fp, _c_lit = _extract_format_fields(
                c_val,
                css_baseline_lit=b_lit_text if dropped_escaped_braces else "",
                baseline_field_pairs=b_field_pairs,
            )
            bad_brace = not c_ok_fmt
            if bad_brace:
                diags.append(
                    f"Line {c_lno}: String template '{qn}' has unescaped '{{' or '}}' braces breaking .format() (escape literal CSS/dict braces as '{{{{' and '}}}}')!"
                )
            elif repo_root is not None:
                # BUG-SW-187a: Catch invented `.format()` placeholders (`{style_number}` or nested `{name:{width}}`) not passed by a matching `.format(...)` call site!
                b_roots = set(b_named)
                c_roots = set(c_named)
                added_roots = sorted(c_roots - b_roots)
                if added_roots:
                    qn_leaf = qn.rsplit(".", 1)[-1]
                    pkg_top_f = Path(filename).parts[0] if len(Path(filename).parts) >= 2 else ""
                    scan_rt_f = (repo_root / pkg_top_f) if pkg_top_f and (repo_root / pkg_top_f).is_dir() else repo_root
                    broken_roots: set[str] = set()
                    for py_f in scan_rt_f.rglob("*.py"):
                        try:
                            if any(pt in SKIP_DIRS for pt in py_f.parts) or py_f.stat().st_size > 800_000:
                                continue
                            f_txt = (
                                cur_src
                                if py_f.resolve() == (repo_root / filename).resolve()
                                else py_f.read_text(encoding="utf-8", errors="replace")
                            )
                        except OSError:
                            continue
                        if qn_leaf in f_txt and ".format(" in f_txt:
                            for is_splat, site_kws in _collect_format_call_sites(f_txt, qn, str(py_f)):
                                if is_splat:
                                    continue
                                for r_nm in added_roots:
                                    if r_nm not in site_kws:
                                        broken_roots.add(r_nm)
                    if broken_roots:
                        unbound_roots = sorted(broken_roots)
                        diags.append(
                            f"Line {c_lno}: String template '{qn}' added unknown .format() placeholder(s) {unbound_roots} "
                            f"(existing placeholders: {sorted(b_roots)}), which raises KeyError at runtime because a .format(...) caller does not pass {unbound_roots}!"
                        )
        # BUG-SW-178a: Counterfactual unclosed HTML/XML `<tag` detector (`<html\n<head>` or `<code{code}</code>`, `rich_3043`)
        if re.search(r"</[A-Za-z][A-Za-z0-9]*>", b_val):
            _neut_rx = re.compile(r"<!--.*?-->|<!DOCTYPE[^>]*>|\{\{|\}\}|\{[^{}]*\}", re.DOTALL | re.IGNORECASE)
            b_neut = _neut_rx.sub("X", b_val)
            c_neut = _neut_rx.sub("X", c_val)
            if not re.search(r"<[A-Za-z][^<>]*(?:<|\Z)", b_neut):
                m_unc = re.search(r"<[A-Za-z][^<>]*(?:<|\Z)", c_neut)
                if m_unc:
                    raw_snip = c_val[max(0, m_unc.start()) : min(len(c_val), m_unc.start() + 28)]
                    diags.append(
                        f"Line {c_lno}: String template '{qn}' has an unclosed HTML/XML '<tag' missing '>' (near {raw_snip!r}) — close every opening '<tag ...>' with '>'!"
                    )
            # BUG-SW-236: Counterfactual balanced HTML/SVG container tag check (`rich_3043` deleting `</head>` while fixing duplicate `<html>`)
            for _tag_nm in ("html", "head", "body", "style", "svg", "pre", "code"):
                _b_op = len(re.findall(rf"<{_tag_nm}\b[^<>]*>", b_neut, re.IGNORECASE))
                _b_cl = len(re.findall(rf"</{_tag_nm}\s*>", b_neut, re.IGNORECASE))
                _c_op = len(re.findall(rf"<{_tag_nm}\b[^<>]*>", c_neut, re.IGNORECASE))
                _c_cl = len(re.findall(rf"</{_tag_nm}\s*>", c_neut, re.IGNORECASE))
                if _c_op != _c_cl and (_b_op == _b_cl or abs(_c_op - _c_cl) >= abs(_b_op - _b_cl)):
                    diags.append(
                        f"Line {c_lno}: String template '{qn}' has unbalanced HTML/XML '<{_tag_nm}>' tags "
                        f"({_c_op} opening '<{_tag_nm}>' vs {_c_cl} closing '</{_tag_nm}>') — ensure every '<{_tag_nm}>' has a matching '</{_tag_nm}>'!"
                    )
                    break

    # 4. `@dataclass` subclass defines `__hash__` while in-file `@dataclass` base lacks `__hash__` (`BUG-SW-175b`, `fastapi_14372`)
    #    & `__post_init__` converts field(s) via `tuple(...)`/`frozenset(...)` while `__hash__` is still `None` (`BUG-SW-183a`), counterfactual vs `b_tree`
    def _is_dataclass_node(cls_n: ast.ClassDef) -> bool:
        return any(
            (isinstance(d, ast.Name) and d.id == "dataclass")
            or (isinstance(d, ast.Attribute) and d.attr == "dataclass")
            or (
                isinstance(d, ast.Call)
                and (
                    (isinstance(d.func, ast.Name) and d.func.id == "dataclass")
                    or (isinstance(d.func, ast.Attribute) and d.func.attr == "dataclass")
                )
            )
            for d in cls_n.decorator_list
        )

    def _dc_is_hash_enabled(dc_n: ast.ClassDef) -> bool:
        if any(isinstance(m, ast.FunctionDef) and m.name == "__hash__" for m in dc_n.body):
            return True
        for d in dc_n.decorator_list:
            if isinstance(d, ast.Call) and (
                (isinstance(d.func, ast.Name) and d.func.id == "dataclass")
                or (isinstance(d.func, ast.Attribute) and d.func.attr == "dataclass")
            ):
                for kw in d.keywords:
                    if kw.arg in ("frozen", "unsafe_hash") and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        return True
                    if kw.arg == "eq" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                        return True
        return False

    def _collect_dc_hash_violations(
        tree: ast.Module,
    ) -> tuple[dict[tuple[str, str], tuple[int, int]], dict[str, tuple[int, list[str]]]]:
        dc_classes: dict[str, ast.ClassDef] = {}
        for top in _iter_block_defs(tree.body):
            if isinstance(top, ast.ClassDef) and _is_dataclass_node(top):
                dc_classes[top.name] = top
        sub_hash_bad: dict[tuple[str, str], tuple[int, int]] = {}
        postinit_bad: dict[str, tuple[int, list[str]]] = {}
        for cls_nm, cls_node in dc_classes.items():
            has_own_hash = any(isinstance(m, ast.FunctionDef) and m.name == "__hash__" for m in cls_node.body)
            if has_own_hash:
                for b_expr in cls_node.bases:
                    if isinstance(b_expr, ast.Name) and b_expr.id in dc_classes:
                        base_dc = dc_classes[b_expr.id]
                        if not _dc_is_hash_enabled(base_dc):
                            sub_hash_bad[(cls_nm, base_dc.name)] = (cls_node.lineno, base_dc.lineno)
            post_inits = [m for m in cls_node.body if isinstance(m, ast.FunctionDef) and m.name == "__post_init__"]
            if post_inits:
                converts_to_imm = any(
                    isinstance(c_n, ast.Call) and isinstance(c_n.func, ast.Name) and c_n.func.id in ("tuple", "frozenset")
                    for c_n in ast.walk(post_inits[0])
                )
                if converts_to_imm:
                    unhash_targets: list[str] = []
                    if not _dc_is_hash_enabled(cls_node):
                        unhash_targets.append(cls_nm)
                    for b_expr in cls_node.bases:
                        if isinstance(b_expr, ast.Name) and b_expr.id in dc_classes and not _dc_is_hash_enabled(dc_classes[b_expr.id]):
                            unhash_targets.append(b_expr.id)
                    if unhash_targets:
                        postinit_bad[cls_nm] = (cls_node.lineno, unhash_targets)
        return sub_hash_bad, postinit_bad

    b_sub_hash_bad, b_postinit_bad = _collect_dc_hash_violations(b_tree)
    c_sub_hash_bad, c_postinit_bad = _collect_dc_hash_violations(c_tree)
    for (cls_nm, base_nm), (cls_lno, base_lno) in c_sub_hash_bad.items():
        if (cls_nm, base_nm) not in b_sub_hash_bad:
            diags.append(
                f"Line {cls_lno}: Subclass '{cls_nm}' defines __hash__, but base @dataclass '{base_nm}' (line {base_lno}) still lacks __hash__ (and convert any mutable list/Sequence fields via tuple(...) before hashing)!"
            )
    for cls_nm, (cls_lno, unhash_targets) in c_postinit_bad.items():
        b_targets = set(b_postinit_bad.get(cls_nm, (0, []))[1])
        if set(unhash_targets) - b_targets:
            diags.append(
                f"Line {cls_lno}: @dataclass '{cls_nm}.__post_init__' converts field(s) to tuple/frozenset, "
                f"but @dataclass {unhash_targets} still sets __hash__ = None by default (raises TypeError: unhashable type)! "
                f"Add unsafe_hash=True (or frozen=True or def __hash__) on ALL of {unhash_targets}!"
            )

    # 5. `BUG-SW-187b`: Validator method (`check_choice`) newly checks `case_sensitive` / `.lower()`, while sibling caller (`process_response`) returns raw un-normalized input (`rich_3052`)
    b_cls_by_nm = {n.name: n for n in _iter_block_defs(b_tree.body) if isinstance(n, ast.ClassDef)}
    for c_top in _iter_block_defs(c_tree.body):
        if not isinstance(c_top, ast.ClassDef) or c_top.name not in b_cls_by_nm:
            continue
        b_m_by_nm = {
            m.name: m for m in b_cls_by_nm[c_top.name].body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        c_m_by_nm = {
            m.name: m for m in c_top.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for m_nm, c_m in c_m_by_nm.items():
            b_m = b_m_by_nm.get(m_nm)
            if b_m is None:
                continue
            is_bool_validator = (
                (isinstance(c_m.returns, ast.Name) and c_m.returns.id == "bool")
                or m_nm.startswith(("check_", "is_", "has_", "validate_"))
            )
            if not is_bool_validator:
                continue
            b_has_ci = any(isinstance(x, ast.Attribute) and x.attr in ("case_sensitive", "lower", "casefold") for x in ast.walk(b_m))
            c_has_cs = any(isinstance(x, ast.Attribute) and x.attr == "case_sensitive" for x in ast.walk(c_m))
            c_has_choices = any(isinstance(x, ast.Attribute) and x.attr == "choices" for x in ast.walk(c_m))
            if not b_has_ci and c_has_cs and c_has_choices:
                for sib_nm, sib_m in c_m_by_nm.items():
                    if sib_nm == m_nm or sib_nm.startswith("__"):
                        continue
                    calls_chk = any(
                        isinstance(cl, ast.Call)
                        and isinstance(cl.func, ast.Attribute)
                        and isinstance(cl.func.value, ast.Name)
                        and cl.func.value.id == "self"
                        and cl.func.attr == m_nm
                        for cl in ast.walk(sib_m)
                    )
                    sib_has_ci = any(
                        isinstance(x, ast.Attribute) and x.attr in ("case_sensitive", "lower", "casefold")
                        for x in ast.walk(sib_m)
                    )
                    if calls_chk and not sib_has_ci:
                        diags.append(
                            f"Line {sib_m.lineno}: '{c_top.name}.{m_nm}' checks self.case_sensitive, but '{c_top.name}.{sib_nm}' "
                            f"(which calls self.{m_nm}) does NOT normalize the matched value back to the canonical item from self.choices when not self.case_sensitive!"
                        )

    # 6. `ARCH-SW-189`: Newly introduced `list(set(...))` scrambles insertion order (use `list(dict.fromkeys(...))`)
    def _list_set_lines(t_ls: ast.Module) -> set[int]:
        lns_s: set[int] = set()
        for n_ls in ast.walk(t_ls):
            if (
                isinstance(n_ls, ast.Call)
                and isinstance(n_ls.func, ast.Name)
                and n_ls.func.id == "list"
                and len(n_ls.args) == 1
                and isinstance(n_ls.args[0], ast.Call)
                and isinstance(n_ls.args[0].func, ast.Name)
                and n_ls.args[0].func.id == "set"
            ):
                lns_s.add(int(getattr(n_ls, "lineno", 0) or 0))
        return lns_s

    c_ls_lines = _list_set_lines(c_tree)
    if c_ls_lines and not _list_set_lines(b_tree):
        lno_ls = min(c_ls_lines)
        diags.append(
            f"Line {lno_ls}: list(set(...)) scrambles insertion order — use list(dict.fromkeys(...)) instead to deduplicate deterministically!"
        )

    # 7. `BUG-SW-198`: Subclass newly adds `def __init__(self, *args, **kwargs)` with 0 explicit params, wiping out `inspect.signature(SubCls.__init__)` (`fastapi_14964`)
    b_cls_init_map = {
        n.name: any(isinstance(m, ast.FunctionDef) and m.name == "__init__" for m in n.body)
        for n in _iter_block_defs(b_tree.body)
        if isinstance(n, ast.ClassDef)
    }
    for c_cls_i in _iter_block_defs(c_tree.body):
        if not isinstance(c_cls_i, ast.ClassDef) or not c_cls_i.bases or c_cls_i.name.endswith(("Exception", "Error", "Warning")):
            continue
        if b_cls_init_map.get(c_cls_i.name, False):
            continue
        base_nm_i = (
            c_cls_i.bases[0].id
            if isinstance(c_cls_i.bases[0], ast.Name)
            else (c_cls_i.bases[0].attr if isinstance(c_cls_i.bases[0], ast.Attribute) else "")
        )
        if not base_nm_i or base_nm_i in ("object", "ABC", "Protocol", "Generic", "Enum", "Exception"):
            continue
        has_sig_attr = any(
            (isinstance(st, ast.Assign) and any(isinstance(tg, ast.Name) and tg.id == "__signature__" for tg in st.targets))
            or (isinstance(st, ast.Attribute) and st.attr == "__signature__")
            for st in ast.walk(c_cls_i)
        )
        if has_sig_attr:
            continue
        for m_i in c_cls_i.body:
            if isinstance(m_i, ast.FunctionDef) and m_i.name == "__init__":
                exp_p_i = [
                    a.arg
                    for a in (*m_i.args.posonlyargs, *m_i.args.args, *m_i.args.kwonlyargs)
                    if a.arg not in ("self", "cls")
                ]
                if not exp_p_i and m_i.args.vararg is not None and m_i.args.kwarg is not None:
                    diags.append(
                        f"Line {m_i.lineno}: Subclass '{c_cls_i.name}.__init__(self, *args, **kwargs)' hides base '{base_nm_i}.__init__' explicit parameters "
                        f"(e.g. status_code/content/default) from inspect.signature(...) callers (breaking OpenAPI/DI introspection)! "
                        f"Copy explicit parameters & defaults from '{base_nm_i}.__init__' (or set __signature__ = inspect.signature({base_nm_i}.__init__)) instead of bare (*args, **kwargs)!"
                    )

    # 8. `BUG-SW-199`: Newly added parameter in concrete function/method is NEVER loaded/forwarded in body (`rich_3052` `PromptBase.ask` forgetting `case_sensitive=case_sensitive`)
    def _concrete_fn_map_u(tr_u: ast.Module) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
        mp_u: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
        for nd_u in _iter_block_defs(tr_u.body):
            if isinstance(nd_u, (ast.FunctionDef, ast.AsyncFunctionDef)):
                role_u = _accessor_role(nd_u)
                key_u = f"{nd_u.name}@{role_u}" if role_u else nd_u.name
                mp_u[key_u] = nd_u
            elif isinstance(nd_u, ast.ClassDef):
                for sub_u in _iter_block_defs(nd_u.body):
                    if isinstance(sub_u, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        role_u = _accessor_role(sub_u)
                        base_u = f"{nd_u.name}.{sub_u.name}"
                        key_u = f"{base_u}@{role_u}" if role_u else base_u
                        mp_u[key_u] = sub_u
        return mp_u

    def _is_stub_or_overload_fn(fn_u: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
        for d_u in fn_u.decorator_list:
            d_nm = d_u.id if isinstance(d_u, ast.Name) else (d_u.attr if isinstance(d_u, ast.Attribute) else "")
            if d_nm in ("overload", "abstractmethod", "abstractclassmethod", "abstractstaticmethod"):
                return True
        stmts_u = list(fn_u.body)
        if stmts_u and isinstance(stmts_u[0], ast.Expr) and isinstance(getattr(stmts_u[0], "value", None), ast.Constant) and isinstance(stmts_u[0].value.value, str):
            stmts_u = stmts_u[1:]
        if not stmts_u:
            return True
        if len(stmts_u) == 1:
            s0 = stmts_u[0]
            if isinstance(s0, ast.Pass):
                return True
            if isinstance(s0, ast.Expr) and isinstance(getattr(s0, "value", None), ast.Constant) and s0.value.value is Ellipsis:
                return True
            if isinstance(s0, ast.Raise):
                return True
        return False

    b_cfn_u = _concrete_fn_map_u(b_tree)
    c_cfn_u = _concrete_fn_map_u(c_tree)
    for qn_u, c_fn_u in c_cfn_u.items():
        if qn_u not in b_cfn_u:
            continue
        b_fn_u = b_cfn_u[qn_u]
        if _is_stub_or_overload_fn(c_fn_u) or _is_stub_or_overload_fn(b_fn_u):
            continue
        if any(
            isinstance(cl_u, ast.Call) and isinstance(cl_u.func, ast.Name) and cl_u.func.id in ("locals", "vars", "eval")
            for cl_u in ast.walk(c_fn_u)
        ):
            continue
        b_p_u = {a.arg for a in (*b_fn_u.args.posonlyargs, *b_fn_u.args.args, *b_fn_u.args.kwonlyargs) if a.arg not in ("self", "cls")}
        c_p_u = {a.arg for a in (*c_fn_u.args.posonlyargs, *c_fn_u.args.args, *c_fn_u.args.kwonlyargs) if a.arg not in ("self", "cls")}
        added_p_u = [p for p in sorted(c_p_u - b_p_u) if not p.startswith("_")]
        if not added_p_u:
            continue
        body_loads_u = {
            nd_l.id
            for st_b in c_fn_u.body
            for nd_l in ast.walk(st_b)
            if isinstance(nd_l, ast.Name) and isinstance(nd_l.ctx, ast.Load)
        }
        # Only flag dead added parameters on delegating wrappers/factories (`cls(...)`, `self.x(...)`, `helper(...)`) that forward >=1 sibling parameter!
        delegates_other_param = False
        for st_b in c_fn_u.body:
            for cl_d in ast.walk(st_b):
                if isinstance(cl_d, ast.Call):
                    call_arg_loads = {
                        a_nd.id
                        for arg_e in (*cl_d.args, *(kw.value for kw in cl_d.keywords if kw.value is not None))
                        for a_nd in ast.walk(arg_e)
                        if isinstance(a_nd, ast.Name) and isinstance(a_nd.ctx, ast.Load)
                    }
                    if call_arg_loads & b_p_u:
                        delegates_other_param = True
                        break
            if delegates_other_param:
                break
        dead_p_u = [p for p in added_p_u if p not in body_loads_u] if delegates_other_param else []
        if dead_p_u:
            diags.append(
                f"Line {c_fn_u.lineno}: Newly added parameter(s) {dead_p_u} in '{qn_u}' are NEVER used or forwarded inside '{qn_u}'s body "
                f"(dead parameter — pass '{dead_p_u[0]}={dead_p_u[0]}' to the inner constructor/helper call or branch on '{dead_p_u[0]}')!"
            )

    # 9. `BUG-SW-203`: Hallucinated `self.<method>(...)` call on subclass where neither repo nor resolved imported base classes define `<method>` (`fastapi_14851` `self.add_lifespan_handler`)
    if repo_root is not None:
        imp_map_m: dict[str, tuple[str, str]] = {}
        for top_im in c_tree.body:
            if isinstance(top_im, ast.ImportFrom) and top_im.module and top_im.level == 0:
                for al_im in top_im.names:
                    imp_map_m[al_im.asname or al_im.name] = (top_im.module, al_im.name)
            elif isinstance(top_im, ast.Import):
                for al_im in top_im.names:
                    imp_map_m[al_im.asname or al_im.name] = (al_im.name, "")

        def _self_method_calls_in_cls(cls_nd: ast.ClassDef) -> dict[str, int]:
            out_sc: dict[str, int] = {}
            for nd_sc in ast.walk(cls_nd):
                if (
                    isinstance(nd_sc, ast.Call)
                    and isinstance(nd_sc.func, ast.Attribute)
                    and isinstance(nd_sc.func.value, ast.Name)
                    and nd_sc.func.value.id in ("self", "cls")
                    and not nd_sc.func.attr.startswith("__")
                ):
                    out_sc.setdefault(nd_sc.func.attr, int(getattr(nd_sc, "lineno", 0) or 0))
            return out_sc

        b_cls_sc_map = {n.name: n for n in _iter_block_defs(b_tree.body) if isinstance(n, ast.ClassDef)}
        for c_cls_sc in _iter_block_defs(c_tree.body):
            if not isinstance(c_cls_sc, ast.ClassDef) or not c_cls_sc.bases:
                continue
            b_sc_calls = _self_method_calls_in_cls(b_cls_sc_map[c_cls_sc.name]) if c_cls_sc.name in b_cls_sc_map else {}
            c_sc_calls = _self_method_calls_in_cls(c_cls_sc)
            new_sc_calls = {m_k: l_k for m_k, l_k in c_sc_calls.items() if m_k not in b_sc_calls}
            if not new_sc_calls:
                continue
            own_defs = {
                sub_d.name for sub_d in _iter_block_defs(c_cls_sc.body)
                if isinstance(sub_d, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            for st_d in ast.walk(c_cls_sc):
                if isinstance(st_d, ast.Attribute) and isinstance(st_d.ctx, ast.Store) and isinstance(st_d.value, ast.Name) and st_d.value.id in ("self", "cls"):
                    own_defs.add(st_d.attr)
            cand_missing_m = [m_k for m_k in new_sc_calls if m_k not in own_defs]
            if not cand_missing_m:
                continue
            # Resolve external base classes (`routing.Router` or `BaseAdapter`)
            resolved_bases_sc: list[type] = []
            all_bases_resolved = True
            for b_ex in c_cls_sc.bases:
                if isinstance(b_ex, ast.Subscript):
                    b_ex = b_ex.value
                b_obj = None
                if isinstance(b_ex, ast.Name) and b_ex.id in imp_map_m:
                    mod_nm, sym_nm = imp_map_m[b_ex.id]
                    top_pkg = mod_nm.split(".", 1)[0]
                    if not (repo_root / top_pkg).exists() and not (repo_root / "src" / top_pkg).exists():
                        with contextlib.suppress(Exception):
                            import importlib
                            m_loaded = importlib.import_module(mod_nm)
                            b_obj = getattr(m_loaded, sym_nm, None) if sym_nm else None
                elif isinstance(b_ex, ast.Attribute) and isinstance(b_ex.value, ast.Name) and b_ex.value.id in imp_map_m:
                    mod_nm, sym_nm = imp_map_m[b_ex.value.id]
                    full_mod = f"{mod_nm}.{sym_nm}" if sym_nm else mod_nm
                    top_pkg = full_mod.split(".", 1)[0]
                    if not (repo_root / top_pkg).exists() and not (repo_root / "src" / top_pkg).exists():
                        with contextlib.suppress(Exception):
                            import importlib
                            m_loaded = importlib.import_module(full_mod)
                            b_obj = getattr(m_loaded, b_ex.attr, None)
                if isinstance(b_obj, type):
                    resolved_bases_sc.append(b_obj)
                else:
                    all_bases_resolved = False
                    break
            if all_bases_resolved and resolved_bases_sc:
                for m_k in cand_missing_m:
                    if all(not hasattr(rb, m_k) for rb in resolved_bases_sc):
                        # Double-check repo `.py` files do not monkey-patch `m_k`
                        found_in_repo = False
                        pkg_top_m = Path(filename).parts[0] if len(Path(filename).parts) >= 2 else ""
                        scan_rt_m = (repo_root / pkg_top_m) if pkg_top_m and (repo_root / pkg_top_m).is_dir() else repo_root
                        for py_m in scan_rt_m.rglob("*.py"):
                            try:
                                if py_m.resolve() == (repo_root / filename).resolve() or any(pt in SKIP_DIRS for pt in py_m.parts) or py_m.stat().st_size > 800_000:
                                    continue
                                if m_k in py_m.read_text(encoding="utf-8", errors="replace"):
                                    found_in_repo = True
                                    break
                            except Exception:
                                pass
                        if not found_in_repo:
                            avail_m = sorted({a for rb in resolved_bases_sc for a in dir(rb) if not a.startswith("_")} | own_defs)
                            prefix_tok = m_k.split("_", 1)[0]
                            sim_m = [a for a in avail_m if prefix_tok in a or a.endswith(m_k.rsplit("_", 1)[-1])][:5]
                            diags.append(
                                f"Line {new_sc_calls[m_k]}: '{c_cls_sc.name}' (inheriting {[rb.__name__ for rb in resolved_bases_sc]}) has NO method 'self.{m_k}(...)' "
                                f"(raises AttributeError at runtime" + (f"; similar existing methods: {sim_m}" if sim_m else "") + ")!"
                            )

    # 10. `BUG-SW-205` + `BUG-SW-206`: Identity check `<type_var> is/is not <Class>` inside `issubclass`/`lenient_issubclass` functions (`fastapi_14794`),
    # and `dict.fromkeys(...)` inside `dict`-merging functions (`fastapi_14463` `TypeError: unhashable type: 'dict'`)
    _sentinel_cls_names = {"None", "True", "False", "Ellipsis", "NotImplemented", "Empty", "Undefined", "PydanticUndefined", "Unset", "Required", "RequiredParam"}
    b_fn_map_205 = _concrete_fn_map_u(b_tree)
    c_fn_map_205 = _concrete_fn_map_u(c_tree)
    for qn_205, c_f205 in c_fn_map_205.items():
        b_f205 = b_fn_map_205.get(qn_205)
        if b_f205 is None:
            continue
        try:
            if ast.dump(b_f205) == ast.dump(c_f205):
                continue
        except RecursionError:
            continue
        uses_issub = any(
            isinstance(cl_s, ast.Call)
            and (
                (isinstance(cl_s.func, ast.Name) and cl_s.func.id in ("issubclass", "lenient_issubclass"))
                or (isinstance(cl_s.func, ast.Attribute) and cl_s.func.attr in ("issubclass", "lenient_issubclass"))
            )
            for cl_s in ast.walk(b_f205)
        )
        if uses_issub:
            def _id_cls_checks(fn_ic: ast.AST) -> dict[tuple[str, str], int]:
                res_ic: dict[tuple[str, str], int] = {}
                for nd_ic in ast.walk(fn_ic):
                    if isinstance(nd_ic, ast.Compare) and len(nd_ic.ops) == 1 and isinstance(nd_ic.ops[0], (ast.Is, ast.IsNot)):
                        lhs, rhs = nd_ic.left, nd_ic.comparators[0]
                        if (
                            isinstance(lhs, ast.Name)
                            and isinstance(rhs, ast.Name)
                            and rhs.id[:1].isupper()
                            and not rhs.id.isupper()
                            and rhs.id not in _sentinel_cls_names
                        ):
                            res_ic.setdefault((lhs.id, rhs.id), int(getattr(nd_ic, "lineno", 0) or 0))
                return res_ic

            b_ic = _id_cls_checks(b_f205)
            c_ic = _id_cls_checks(c_f205)
            for (v_ic, cls_ic), lno_ic in c_ic.items():
                if (v_ic, cls_ic) not in b_ic:
                    diags.append(
                        f"Line {lno_ic}: '{v_ic} is/is not {cls_ic}' inside '{qn_205}' rejects subclasses of {cls_ic} — "
                        f"use lenient_issubclass({v_ic}, {cls_ic}) / issubclass(...) (matching the enclosing function) so subclasses of {cls_ic} also work!"
                    )

        has_dict_isinstance = (
            "dict" in qn_205.lower()
            and any(
                isinstance(cl_d, ast.Call)
                and isinstance(cl_d.func, ast.Name)
                and cl_d.func.id == "isinstance"
                and len(cl_d.args) >= 2
                and isinstance(cl_d.args[1], ast.Name)
                and cl_d.args[1].id == "dict"
                for cl_d in ast.walk(c_f205)
            )
        )
        if has_dict_isinstance:
            def _has_fromkeys(fn_fk: ast.AST) -> int:
                for nd_fk in ast.walk(fn_fk):
                    if (
                        isinstance(nd_fk, ast.Call)
                        and isinstance(nd_fk.func, ast.Attribute)
                        and isinstance(nd_fk.func.value, ast.Name)
                        and nd_fk.func.value.id == "dict"
                        and nd_fk.func.attr == "fromkeys"
                    ):
                        return int(getattr(nd_fk, "lineno", 0) or 0)
                return 0

            fk_lno = _has_fromkeys(c_f205)
            if fk_lno and not _has_fromkeys(b_f205):
                diags.append(
                    f"Line {fk_lno}: dict.fromkeys(...) inside '{qn_205}' raises TypeError: unhashable type: 'dict' when list elements are dicts/schemas! "
                    "Either prevent shared list mutation upstream via copy.deepcopy(...) or deduplicate unhashable items with an 'if item not in result' check!"
                )

    return diags
