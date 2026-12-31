"""Regression tests for Dual-Audit R01 Lens 3 P0/P1 fixes (`symwal/audit/*`)."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

from symwal.audit import baseline as baseline_mod
from symwal.audit import class_checks as class_checks_mod
from symwal.audit import contracts as contracts_mod
from symwal.audit import jit_playbook as jit_playbook_mod
from symwal.audit import symtable_checks as symtable_checks_mod
from symwal.graph import ast_cache


def _init_git_repo(ws: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=ws, check=True)


def _commit_all(ws: Path, msg: str = "init", tag_baseline: bool = True) -> None:
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", msg], cwd=ws, check=True)
    if tag_baseline:
        subprocess.run(["git", "tag", "-f", "_swegemma_baseline"], cwd=ws, check=True)


# ---------------------------------------------------------------------------
# Finding 1: Non-UTF-8 UnicodeDecodeError + timeout handling
# ---------------------------------------------------------------------------


def test_symtable_non_utf8_latin1_baseline_and_timeout_handling(tmp_path: Path, monkeypatch) -> None:
    ws = tmp_path / "repo_f1"
    (ws / "pkg").mkdir(parents=True)
    _init_git_repo(ws)

    # PEP 263 Latin-1 source with non-UTF-8 byte 0xe9 ('é')
    base_bytes = b"# -*- coding: latin-1 -*-\nLABEL = 'caf\xe9'\ndef ok():\n    return LABEL\n"
    (ws / "pkg" / "mod.py").write_bytes(base_bytes)
    _commit_all(ws)

    # Edit introduces an undefined symbol while keeping Latin-1 bytes
    cur_bytes = base_bytes + b"def broken():\n    return missing_sym\n"
    (ws / "pkg" / "mod.py").write_bytes(cur_bytes)
    warns = symtable_checks_mod.check_newly_introduced_undefined_names(ws, "pkg/mod.py")
    assert any("missing_sym" in w for w in warns), warns

    # Absent baseline path (brand new file) still reports undefined symbols in the new file
    (ws / "pkg" / "brand_new.py").write_text("def f():\n    return brand_new_missing\n", encoding="utf-8")
    new_warns = symtable_checks_mod.check_newly_introduced_undefined_names(ws, "pkg/brand_new.py")
    assert any("brand_new_missing" in w for w in new_warns), new_warns

    # Git timeout / OSError on `git show` must NOT report pre-existing defects as newly introduced
    (ws / "pkg" / "pre.py").write_text("def pre():\n    return pre_missing\n", encoding="utf-8")
    _commit_all(ws, msg="add pre", tag_baseline=True)

    orig_run = subprocess.run

    def _timeout_git_show(cmd, *args, **kwargs):
        if isinstance(cmd, list) and cmd[:2] == ["git", "show"]:
            raise subprocess.TimeoutExpired(cmd, 15)
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _timeout_git_show)
    assert symtable_checks_mod.check_newly_introduced_undefined_names(ws, "pkg/pre.py") == []

    def _oserror_git_show(cmd, *args, **kwargs):
        if isinstance(cmd, list) and cmd[:2] == ["git", "show"]:
            raise OSError("git unavailable")
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _oserror_git_show)
    assert symtable_checks_mod.check_newly_introduced_undefined_names(ws, "pkg/pre.py") == []


def test_baseline_non_utf8_git_diff_and_pytest_output(tmp_path: Path) -> None:
    ws = tmp_path / "repo_f1_base"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    _init_git_repo(ws)

    # Non-UTF-8 bytes in tracked Python file
    base_bytes = (
        b"# -*- coding: latin-1 -*-\n"
        b"def helper_a():\n"
        b"    return 'caf\xe9_long_pattern_for_twin_check'\n"
        b"def helper_b():\n"
        b"    return 'caf\xe9_long_pattern_for_twin_check'\n"
    )
    (ws / "pkg" / "mod.py").write_bytes(base_bytes)
    (ws / "tests" / "test_nonutf8.py").write_text(
        "import sys\n"
        "from pkg.mod import helper_a\n\n"
        "def test_emit_raw_bytes():\n"
        "    sys.stdout.buffer.write(b'raw\\xff\\xfebytes\\n')\n"
        "    assert helper_a().startswith('caf')\n",
        encoding="utf-8",
    )
    _commit_all(ws)

    # Modify helper_a while leaving helper_b unedited
    cur_bytes = (
        b"# -*- coding: latin-1 -*-\n"
        b"def helper_a():\n"
        b"    return 'fixed'\n"
        b"def helper_b():\n"
        b"    return 'caf\xe9_long_pattern_for_twin_check'\n"
    )
    (ws / "pkg" / "mod.py").write_bytes(cur_bytes)
    twins = baseline_mod._find_same_file_twin_unedited_lines(ws, ["pkg/mod.py"], "_swegemma_baseline")
    assert any("helper_b" in w for w in twins), twins

    pt_env = {**os.environ, "PYTHONPATH": str(ws)}
    pt_cache = str(tmp_path / "pt_cache")
    passed_base = baseline_mod._did_pytest_pass_at_baseline(
        ws, "_swegemma_baseline", ["pkg/mod.py"], [], ["tests/test_nonutf8.py"], pt_env, pt_cache
    )
    assert passed_base is True
    regs = baseline_mod._find_baseline_regression_nodes(
        ws,
        "_swegemma_baseline",
        ["pkg/mod.py"],
        [],
        ["tests/test_nonutf8.py::test_emit_raw_bytes"],
        pt_env,
        pt_cache,
    )
    assert regs == ["tests/test_nonutf8.py::test_emit_raw_bytes"]


# ---------------------------------------------------------------------------
# Finding 2: sweep_scratch_files safety
# ---------------------------------------------------------------------------


def test_sweep_scratch_files_symlink_non_utf8_and_non_scratch_dir(tmp_path: Path) -> None:
    ws = tmp_path / "repo_f2"
    ws.mkdir()
    _init_git_repo(ws)
    (ws / "app.py").write_text("X = 1\n", encoding="utf-8")
    _commit_all(ws)

    # External file pointed to by an untracked scratch symlink inside the repo
    external = tmp_path / "outside_precious.txt"
    external.write_text("DO_NOT_DELETE", encoding="utf-8")
    scratch_link = ws / "repro_link.py"
    scratch_link.symlink_to(external)

    # Non-UTF-8 POSIX filename
    raw_nonutf8_name = os.fsdecode(b"repro_\xff.py")
    nonutf8_path = ws / raw_nonutf8_name
    nonutf8_path.write_text("print(1)\n", encoding="utf-8")

    # Non-scratch directory that happens to have a scratch-looking dir name with user files
    user_dir = ws / "scratch_notes"
    user_dir.mkdir()
    keep_file = user_dir / "keep_important.txt"
    keep_file.write_text("preserve me", encoding="utf-8")

    # Explicitly owned `.adk_exec_*` scratch dir
    adk_dir = ws / ".adk_exec_999"
    adk_dir.mkdir()
    (adk_dir / "repro_run.py").write_text("pass\n", encoding="utf-8")

    cleaned = baseline_mod.sweep_scratch_files(ws)
    assert "repro_link.py" in cleaned
    assert not scratch_link.is_symlink()
    assert external.read_text(encoding="utf-8") == "DO_NOT_DELETE"
    assert raw_nonutf8_name in cleaned
    assert not nonutf8_path.exists()
    # Non-scratch file inside scratch-named dir must NOT be recursively wiped
    assert keep_file.is_file()
    assert keep_file.read_text(encoding="utf-8") == "preserve me"
    # `.adk_exec_*` scratch artifact is cleaned
    assert not (adk_dir / "repro_run.py").exists()


# ---------------------------------------------------------------------------
# Finding 3: Counterfactual baseline swap-and-restore & node parsing
# ---------------------------------------------------------------------------


def test_baseline_swap_preserves_symlink_permissions_deleted_new_and_concurrent_edits(
    tmp_path: Path, monkeypatch
) -> None:
    ws = tmp_path / "repo_f3"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    _init_git_repo(ws)

    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "exec_mod.py").write_text("VAL = 1\n", encoding="utf-8")
    os.chmod(ws / "pkg" / "exec_mod.py", 0o755)
    (ws / "pkg" / "deleted_mod.py").write_text("KEEP = 10\n", encoding="utf-8")
    (ws / "pkg" / "link_mod.py").write_text("LINK = 1\n", encoding="utf-8")
    (ws / "tests" / "test_swap.py").write_text(
        "from pkg.exec_mod import VAL\n"
        "from pkg.deleted_mod import KEEP\n"
        "from pkg.link_mod import LINK\n\n"
        "def test_ok():\n"
        "    assert VAL == 1 and KEEP == 10 and LINK == 1\n",
        encoding="utf-8",
    )
    _commit_all(ws)

    # 1. Edit exec_mod (preserving 0o755), delete deleted_mod, replace link_mod with symlink to external file, add new_mod
    (ws / "pkg" / "exec_mod.py").write_text("VAL = 2\n", encoding="utf-8")
    os.chmod(ws / "pkg" / "exec_mod.py", 0o755)
    (ws / "pkg" / "deleted_mod.py").unlink()
    ext_target = tmp_path / "external_target.py"
    ext_target.write_text("EXTERNAL_SENTINEL = True\n", encoding="utf-8")
    (ws / "pkg" / "link_mod.py").unlink()
    (ws / "pkg" / "link_mod.py").symlink_to(ext_target)
    (ws / "pkg" / "new_mod.py").write_text("NEW = 99\n", encoding="utf-8")
    os.chmod(ws / "pkg" / "new_mod.py", 0o750)

    pt_env = {**os.environ, "PYTHONPATH": str(ws)}
    pt_cache = str(tmp_path / "pt_cache_f3")

    passed = baseline_mod._did_pytest_pass_at_baseline(
        ws,
        "_swegemma_baseline",
        ["pkg/exec_mod.py", "pkg/deleted_mod.py", "pkg/link_mod.py"],
        ["pkg/new_mod.py"],
        ["tests/test_swap.py"],
        pt_env,
        pt_cache,
        clean_scratch=False,
    )
    assert passed is True
    # Verify exact restoration of every file type & permission without touching external symlink target!
    assert (ws / "pkg" / "exec_mod.py").read_text(encoding="utf-8") == "VAL = 2\n"
    assert stat.S_IMODE((ws / "pkg" / "exec_mod.py").stat().st_mode) == 0o755
    assert not (ws / "pkg" / "deleted_mod.py").exists()
    assert (ws / "pkg" / "link_mod.py").is_symlink()
    assert os.readlink(ws / "pkg" / "link_mod.py") == str(ext_target)
    assert ext_target.read_text(encoding="utf-8") == "EXTERNAL_SENTINEL = True\n"
    assert (ws / "pkg" / "new_mod.py").read_text(encoding="utf-8") == "NEW = 99\n"
    assert stat.S_IMODE((ws / "pkg" / "new_mod.py").stat().st_mode) == 0o750

    # 2. Containment guard rejects escaping path without mutating anything outside repo
    outside_py = tmp_path / "outside.py"
    outside_py.write_text("SAFE = 1\n", encoding="utf-8")
    assert (
        baseline_mod._did_pytest_pass_at_baseline(
            ws, "_swegemma_baseline", ["../outside.py"], [], ["tests/test_swap.py"], pt_env, pt_cache
        )
        is False
    )
    assert outside_py.read_text(encoding="utf-8") == "SAFE = 1\n"

    # 3. Abort baseline pytest immediately on `git show` failure (do NOT run pytest on hybrid tree!)
    pytest_called = False
    orig_run = subprocess.run

    def _fail_git_show(cmd, *args, **kwargs):
        nonlocal pytest_called
        if isinstance(cmd, list) and cmd[:2] == ["git", "show"]:
            return subprocess.CompletedProcess(cmd, 128, stdout=b"", stderr=b"fatal: corrupt object")
        if isinstance(cmd, list) and "pytest" in cmd:
            pytest_called = True
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _fail_git_show)
    regs_fail = baseline_mod._find_baseline_regression_nodes(
        ws,
        "_swegemma_baseline",
        ["pkg/exec_mod.py"],
        [],
        ["tests/test_swap.py::test_ok"],
        pt_env,
        pt_cache,
        clean_scratch=False,
    )
    assert pytest_called is False
    assert regs_fail == ["tests/test_swap.py::test_ok"]

    # 4. Concurrent external edit during pytest is not blindly clobbered on restore
    def _concurrent_edit_during_pytest(cmd, *args, **kwargs):
        if isinstance(cmd, list) and "pytest" in cmd:
            (ws / "pkg" / "exec_mod.py").write_text("CONCURRENT_EXTERNAL_EDIT = 42\n", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="1 passed in 0.01s\n", stderr="")
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _concurrent_edit_during_pytest)
    baseline_mod._did_pytest_pass_at_baseline(
        ws, "_swegemma_baseline", ["pkg/exec_mod.py"], [], ["tests/test_swap.py"], pt_env, pt_cache, clean_scratch=False
    )
    assert (ws / "pkg" / "exec_mod.py").read_text(encoding="utf-8") == "CONCURRENT_EXTERNAL_EDIT = 42\n"


def test_baseline_node_parsing_parametrized_spaces_parent_child_and_skipped(tmp_path: Path, monkeypatch) -> None:
    ws = tmp_path / "repo_f3_nodes"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    _init_git_repo(ws)

    (ws / "pkg" / "m.py").write_text("X = 1\n", encoding="utf-8")
    (ws / "tests" / "test_nodes.py").write_text(
        "import pytest\n"
        "from pkg.m import X\n\n"
        "@pytest.mark.parametrize('val', ['a b', 'c d'])\n"
        "def test_param(val):\n"
        "    if val == 'a b':\n"
        "        assert False, 'preexisting space id failure'\n"
        "    assert X == 1\n\n"
        "class TestSuite:\n"
        "    def test_child(self):\n"
        "        assert False\n\n"
        "@pytest.mark.skip(reason='skipped at baseline')\n"
        "def test_only_skipped():\n"
        "    assert True\n",
        encoding="utf-8",
    )
    _commit_all(ws)
    (ws / "pkg" / "m.py").write_text("X = 2\n", encoding="utf-8")

    pt_env = {**os.environ, "PYTHONPATH": str(ws)}
    pt_cache = str(tmp_path / "pt_cache_f3n")

    # Parametrized node with spaces failing at baseline is recognized as pre-existing (not regression),
    # while `c d` passed at baseline (is regression), and parent `TestSuite` matches child baseline failure!
    regs = baseline_mod._find_baseline_regression_nodes(
        ws,
        "_swegemma_baseline",
        ["pkg/m.py"],
        [],
        [
            "tests/test_nodes.py::test_param[a b]",
            "tests/test_nodes.py::test_param[c d]",
            "tests/test_nodes.py::TestSuite",
        ],
        pt_env,
        pt_cache,
        clean_scratch=False,
    )
    assert regs == ["tests/test_nodes.py::test_param[c d]"]

    # Skipped test without `passed` MUST NOT be classified as baseline PASS!
    skipped_pass = baseline_mod._did_pytest_pass_at_baseline(
        ws,
        "_swegemma_baseline",
        ["pkg/m.py"],
        [],
        ["tests/test_nodes.py::test_only_skipped"],
        pt_env,
        pt_cache,
        clean_scratch=False,
    )
    assert skipped_pass is False

    # Timeout / collection error / uncollected nodes return fail_nodes (inconclusive), NOT []
    orig_run = subprocess.run

    def _timeout_pytest(cmd, *args, **kwargs):
        if isinstance(cmd, list) and "pytest" in cmd:
            raise subprocess.TimeoutExpired(cmd, 16)
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _timeout_pytest)
    assert baseline_mod._find_baseline_regression_nodes(
        ws,
        "_swegemma_baseline",
        ["pkg/m.py"],
        [],
        ["tests/test_nodes.py::test_param[a b]"],
        pt_env,
        pt_cache,
        clean_scratch=False,
    ) == ["tests/test_nodes.py::test_param[a b]"]

    def _collection_err_pytest(cmd, *args, **kwargs):
        if isinstance(cmd, list) and "pytest" in cmd:
            return subprocess.CompletedProcess(
                cmd, 2, stdout="ERROR collecting tests/test_nodes.py\n1 error in 0.01s\n", stderr=""
            )
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _collection_err_pytest)
    assert baseline_mod._find_baseline_regression_nodes(
        ws,
        "_swegemma_baseline",
        ["pkg/m.py"],
        [],
        ["tests/test_nodes.py::test_param[a b]"],
        pt_env,
        pt_cache,
        clean_scratch=False,
    ) == ["tests/test_nodes.py::test_param[a b]"]


# ---------------------------------------------------------------------------
# Finding 4: RecursionError & surrogate-escaped POSIX filenames
# ---------------------------------------------------------------------------


def test_recursion_error_and_surrogate_posix_filenames(tmp_path: Path, monkeypatch) -> None:
    deep_expr = "(" * 400 + "1" + ")" * 400
    deep_add = " + ".join(["1"] * 450)
    deep_src = f"def f(x):\n    y = {deep_add}\n    raise ValueError({deep_expr})\n"

    # Force low recursion limit temporarily or construct deep BinOp AST
    ws = tmp_path / "repo_f4"
    (ws / "pkg").mkdir(parents=True)
    surr_name = os.fsdecode(b"mod_\xff.py")
    (ws / "pkg" / surr_name).write_text(deep_src, encoding="utf-8")

    # Surrogate-escaped filename must not raise UnicodeEncodeError
    pb = jit_playbook_mod.extract_jit_ast_playbook(ws, [f"pkg/{surr_name}:1-3"])
    assert isinstance(pb, dict)

    # Simulate RecursionError inside ast.unparse / ast.dump / _scan_expr cleanly
    orig_unparse = jit_playbook_mod.ast.unparse
    monkeypatch.setattr(jit_playbook_mod.ast, "unparse", lambda _n: (_ for _ in ()).throw(RecursionError("deep")))
    ast_cache._JIT_FILE_SUMMARY_CACHE.clear()
    pb2 = jit_playbook_mod.extract_jit_ast_playbook(ws, [f"pkg/{surr_name}:1-3"])
    assert isinstance(pb2, dict)
    monkeypatch.setattr(jit_playbook_mod.ast, "unparse", orig_unparse)

    # Deeply chained binary expression must not crash class_checks, contracts, or baseline noop classifier
    very_deep_add = " + ".join(["x"] * 1200)
    deep_fn_b = f"def compute(x):\n    return {very_deep_add}\n"
    deep_fn_c = f"def compute(x):\n    return ({very_deep_add}) + 1\n"
    assert isinstance(class_checks_mod._fn_local_init_profile(deep_fn_c, "deep.py"), dict)
    assert isinstance(contracts_mod._check_api_and_template_contracts(deep_fn_b, deep_fn_c, "deep.py"), list)
    assert isinstance(baseline_mod._classify_runtime_noop_py_edit(deep_fn_b, deep_fn_c, "deep.py"), str)


# ---------------------------------------------------------------------------
# Finding 5: symwal/audit/contracts.py fixes
# ---------------------------------------------------------------------------


def test_contracts_setter_deleter_param_kinds_and_variadic_overload() -> None:
    # 1. Adding @prop.setter and @prop.deleter must NOT break getter contract
    base_prop = (
        "class Box:\n"
        "    @property\n"
        "    def value(self) -> int:\n"
        "        return 1\n"
    )
    cur_prop = (
        base_prop
        + "    @value.setter\n"
        "    def value(self, new_val: int) -> None:\n"
        "        self._v = new_val\n"
        "    @value.deleter\n"
        "    def value(self) -> None:\n"
        "        del self._v\n"
    )
    assert contracts_mod._check_api_and_template_contracts(base_prop, cur_prop, "box.py") == []

    # 2. Positional -> keyword-only IS a breaking change
    base_kw = "def run(x: int) -> int:\n    return x\n"
    cur_kw = "def run(*, x: int) -> int:\n    return x\n"
    diags_kw = contracts_mod._check_api_and_template_contracts(base_kw, cur_kw, "run.py")
    assert any("keyword-only" in d for d in diags_kw), diags_kw

    # 3. Positional-only parameter rename is NOT a breaking change
    base_po = "def calc(x: int, /) -> int:\n    return x\n"
    cur_po = "def calc(y: int, /) -> int:\n    return y\n"
    assert contracts_mod._check_api_and_template_contracts(base_po, cur_po, "calc.py") == []

    # 4. Variadic `*args` concrete implementation satisfies positional-only `@overload`
    base_ov = (
        "from typing import overload\n"
        "@overload\n"
        "def fetch(x: int, /) -> int: ...\n"
        "def fetch(*args):\n"
        "    return args[0]\n"
    )
    cur_ov = (
        "from typing import overload\n"
        "@overload\n"
        "def fetch(x: int, /) -> int: ...\n"
        "@overload\n"
        "def fetch(x: int, y: str, /) -> str: ...\n"
        "def fetch(*args):\n"
        "    return args[-1]\n"
    )
    assert contracts_mod._check_api_and_template_contracts(base_ov, cur_ov, "ov.py") == []


def test_contracts_format_empty_braces_nested_spec_and_ast_kwargs(tmp_path: Path) -> None:
    ws = tmp_path / "repo_f5_fmt"
    (ws / "pkg").mkdir(parents=True)

    # 1. Valid automatic positional `{}` must NEVER be flagged as malformed
    base_pos = 'MSG = "hello {}"\n'
    cur_pos = 'MSG = "hello {}, world {:d}"\n'
    assert contracts_mod._check_api_and_template_contracts(base_pos, cur_pos, "pkg/tpl.py") == []

    # 2. Nested format spec `{name:{width}}` + unrelated module var `width = 10` must STILL flag missing kwarg in `.format(...)`
    base_nested = (
        'TPL = "hello {name}"\n'
        "width = 10\n"
        "def render():\n"
        '    return TPL.format(name="hi")\n'
    )
    cur_nested = (
        'TPL = "hello {name:{width}}"\n'
        "width = 10\n"
        "def render():\n"
        '    return TPL.format(name="hi")\n'
    )
    (ws / "pkg" / "tpl.py").write_text(cur_nested, encoding="utf-8")
    diags = contracts_mod._check_api_and_template_contracts(base_nested, cur_nested, "pkg/tpl.py", repo_root=ws)
    assert any("width" in d and "KeyError" in d for d in diags), diags

    # When caller actually passes `width=width` in `.format(...)`, zero warnings
    cur_fixed = cur_nested.replace('TPL.format(name="hi")', 'TPL.format(name="hi", width=width)')
    (ws / "pkg" / "tpl.py").write_text(cur_fixed, encoding="utf-8")
    assert contracts_mod._check_api_and_template_contracts(base_nested, cur_fixed, "pkg/tpl.py", repo_root=ws) == []


def test_contracts_dataclass_counterfactual_attr_decorator_and_eq_false() -> None:
    # 1. Pre-existing untouched dataclass violation is NOT flagged when editing an unrelated function
    pre_dc = (
        "import dataclasses\n\n"
        "@dataclasses.dataclass()\n"
        "class Base:\n"
        "    items: object = None\n"
        "    def __post_init__(self):\n"
        "        self.items = tuple(self.items or ())\n\n"
        "def unrelated():\n"
        "    return 1\n"
    )
    cur_unrelated = pre_dc.replace("return 1", "return 2")
    assert contracts_mod._check_api_and_template_contracts(pre_dc, cur_unrelated, "dc.py") == []

    # 2. Newly added `__hash__` on subclass of `@dataclasses.dataclass()` (attribute Call form) IS caught
    base_attr = (
        "import dataclasses\n\n"
        "@dataclasses.dataclass()\n"
        "class Base:\n"
        "    x: int = 1\n\n"
        "@dataclasses.dataclass()\n"
        "class Sub(Base):\n"
        "    y: int = 2\n"
    )
    cur_attr = base_attr + "    def __hash__(self):\n        return hash((self.x, self.y))\n"
    diags_attr = contracts_mod._check_api_and_template_contracts(base_attr, cur_attr, "dc.py")
    assert any("Base" in d and "__hash__" in d for d in diags_attr), diags_attr

    # 3. `@dataclasses.dataclass(eq=False)` inherits `object.__hash__` -> hash-enabled, zero warnings!
    base_eq_false = (
        "import dataclasses\n\n"
        "@dataclasses.dataclass(eq=False)\n"
        "class Base:\n"
        "    x: int = 1\n\n"
        "@dataclasses.dataclass(eq=False)\n"
        "class Sub(Base):\n"
        "    items: object = None\n"
    )
    cur_eq_false = base_eq_false + "    def __post_init__(self):\n        self.items = tuple(self.items or ())\n"
    assert contracts_mod._check_api_and_template_contracts(base_eq_false, cur_eq_false, "dc.py") == []


# ---------------------------------------------------------------------------
# Finding 6: symwal/audit/symtable_checks.py fixes
# ---------------------------------------------------------------------------


def test_symtable_pep649_global_type_checking_and_bare_ann() -> None:
    # 1. PEP 649 class-body annotations + conditional annotations -> zero false positives
    pep649_src = (
        "class Outer:\n"
        "    class Inner:\n"
        "        pass\n"
        "    Alias = int\n"
        "    x: Inner\n"
        "    y: Alias\n"
        "    if True:\n"
        "        z: int = 1\n"
        "    def method(self) -> Inner:\n"
        "        return self.x\n"
    )
    assert symtable_checks_mod._unresolved_globals_with_scope_lines(pep649_src, "pep649.py") == {}

    # 2. Explicit `global x` resolves against module bindings only, NOT enclosing function local `x`
    global_src = (
        "def outer():\n"
        "    x = 1\n"
        "    def inner():\n"
        "        global x\n"
        "        return x\n"
        "    return inner\n"
    )
    undef_g = symtable_checks_mod._unresolved_globals_with_scope_lines(global_src, "glob.py")
    assert "x" in undef_g, undef_g

    # 3. `if TYPE_CHECKING:` valid in annotations, caught on runtime load in function body
    tc_src = (
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    import tc_only_mod\n\n"
        "bare_uninit: int\n\n"
        "def ok_ann(x: 'tc_only_mod.T') -> int:\n"
        "    return 1\n\n"
        "def bad_rt():\n"
        "    return tc_only_mod.run()\n\n"
        "def bad_bare():\n"
        "    return bare_uninit\n"
    )
    undef_tc = symtable_checks_mod._unresolved_globals_with_scope_lines(tc_src, "tc.py")
    assert "tc_only_mod" in undef_tc, undef_tc
    assert "bare_uninit" in undef_tc, undef_tc

    tc_ann_only = (
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    import tc_only_mod\n\n"
        "def ok_ann(x: tc_only_mod.T) -> 'tc_only_mod.T':\n"
        "    return x\n"
    )
    assert symtable_checks_mod._unresolved_globals_with_scope_lines(tc_ann_only, "tc_ok.py") == {}


def test_symtable_scope_qualified_baseline_and_local_wildcard(tmp_path: Path) -> None:
    ws = tmp_path / "repo_f6_scope"
    (ws / "pkg").mkdir(parents=True)
    _init_git_repo(ws)

    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "helper.py").write_text("EXPORTED = 42\n", encoding="utf-8")
    (ws / "pkg" / "mod.py").write_text(
        "from .helper import *\n\n"
        "def a():\n"
        "    return pre_missing\n\n"
        "def use_wild():\n"
        "    return EXPORTED\n",
        encoding="utf-8",
    )
    _commit_all(ws)

    # Adding a NEW reference to `pre_missing` in `def b()` must NOT be hidden by `def a()`,
    # and local wildcard `from .helper import *` must NOT disable undefined-name checking!
    (ws / "pkg" / "mod.py").write_text(
        "from .helper import *\n\n"
        "def a():\n"
        "    return pre_missing\n\n"
        "def b():\n"
        "    return pre_missing + brand_new_missing\n\n"
        "def use_wild():\n"
        "    return EXPORTED\n",
        encoding="utf-8",
    )
    warns = symtable_checks_mod.check_newly_introduced_undefined_names(ws, "pkg/mod.py")
    assert any("in 'b'" in w and "pre_missing" in w for w in warns), warns
    assert any("brand_new_missing" in w for w in warns), warns
    assert not any("EXPORTED" in w for w in warns), warns

    # Third-party wildcard still skips (CB-12)
    tp_src = "from unknown_third_party_pkg import *\ndef f():\n    return anything_here\n"
    assert symtable_checks_mod._unresolved_globals_with_scope_lines(tp_src, "tp.py", repo_root=ws) == {}


def test_symtable_exports_scope_shadowing_hasattr_dotted_src_and_baseline_snapshot(tmp_path: Path) -> None:
    ws = tmp_path / "repo_f6_attrs"
    (ws / "src" / "mypkg").mkdir(parents=True)
    _init_git_repo(ws)

    # Module export inventory: TypeAlias (3.12+), tuple/starred targets, exclude bare AnnAssign
    helper_p = ws / "src" / "mypkg" / "helper.py"
    helper_p.write_text(
        "type MyAlias = list[int]\n"
        "first, *rest = [1, 2, 3]\n"
        "bare_only: int\n"
        "old_fn = lambda: 1\n",
        encoding="utf-8",
    )
    exports = symtable_checks_mod._module_exported_names(helper_p)
    assert exports is not None
    assert {"MyAlias", "first", "rest", "old_fn"} <= exports
    assert "bare_only" not in exports

    # Dotted `import mypkg.helper` under `src/` + lexical shadowing
    consumer_p = ws / "src" / "mypkg" / "consumer.py"
    consumer_p.write_text(
        "import mypkg.helper\n\n"
        "def ok():\n"
        "    return mypkg.helper.old_fn()\n\n"
        "def shadowed(mypkg):\n"
        "    return mypkg.helper.anything_is_fine\n",
        encoding="utf-8",
    )
    _commit_all(ws)

    # No false positive on shadowed param or valid `old_fn`
    assert symtable_checks_mod._unresolved_local_module_attrs(ws, consumer_p.read_text(encoding="utf-8"), "src/mypkg/consumer.py") == {}

    # Remove `old_fn` from `helper.py` AND touch `consumer.py`: baseline snapshot of `helper.py` had `old_fn`, so broken call MUST be caught!
    helper_p.write_text("type MyAlias = list[int]\nfirst, *rest = [1, 2, 3]\n", encoding="utf-8")
    consumer_p.write_text(consumer_p.read_text(encoding="utf-8") + "\n# touched\n", encoding="utf-8")
    warns = symtable_checks_mod.check_newly_introduced_undefined_names(ws, "src/mypkg/consumer.py")
    assert any("old_fn" in w for w in warns), warns

    # Scope-aware stdlib attr checks: function-local import doesn't leak; shadowing & hasattr/sys.platform guards suppress warnings
    std_src = (
        "import os\n"
        "import sys\n\n"
        "def local_imp():\n"
        "    import types\n"
        "    return types.SimpleNamespace\n\n"
        "def sibling_uses_param(types):\n"
        "    return types.nonexistent_ok_because_shadowed\n\n"
        "def guarded_attrs(p):\n"
        "    if hasattr(os, 'startfile'):\n"
        "        os.startfile(p)\n"
        "    if sys.platform == 'win32':\n"
        "        os.startfile(p)\n"
        "    return [os.totally_shadowed for os in [object()]]\n\n"
        "def genuinely_bad():\n"
        "    return os.nonexistent_real_bug\n"
    )
    std_bad = symtable_checks_mod._unresolved_stdlib_module_attrs(std_src, "std_test.py")
    assert ("os", "nonexistent_real_bug") in std_bad
    assert ("os", "startfile") not in std_bad
    assert ("os", "totally_shadowed") not in std_bad
    assert ("types", "nonexistent_ok_because_shadowed") not in std_bad


def test_persistent_cache_keys_include_python_version(tmp_path: Path) -> None:
    import sqlite3

    repo = tmp_path / "repo_f6_cache"
    (repo / "mypkg" / "modules").mkdir(parents=True)
    (repo / "mypkg" / "dispatcher.py").write_text(
        "def run():\n    try:\n        return 1\n    except Exception:\n        return 0\n",
        encoding="utf-8",
    )
    (repo / "mypkg" / "modules" / "worker.py").write_text("def work():\n    return undef_x()\n", encoding="utf-8")

    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE repo_jit_cache (cache_key TEXT PRIMARY KEY, kind TEXT NOT NULL, payload_json TEXT NOT NULL, updated_at REAL NOT NULL)"
    )
    tok = ast_cache._ACTIVE_REPO_CONN.set(conn)
    try:
        ast_cache._UNDEF_GLOBALS_CACHE.clear()
        ast_cache._JIT_FILE_SUMMARY_CACHE.clear()
        jit_playbook_mod._PLUG_SCAN_CACHE.clear()

        jit_playbook_mod.extract_jit_ast_playbook(repo, ["mypkg/dispatcher.py:1-5"])
        rows = conn.execute("SELECT kind, cache_key FROM repo_jit_cache").fetchall()
        py_tag = f"py{sys.version_info.major}.{sys.version_info.minor}:s"
        by_kind = {kind: key for kind, key in rows}
        assert py_tag in by_kind["undef"]
        assert by_kind["jit_file"].startswith(f"jitf:v1:{py_tag}")
        assert by_kind["plug_scan"].startswith(f"plug:v4:{py_tag}")
    finally:
        ast_cache._ACTIVE_REPO_CONN.reset(tok)
        conn.close()


# ---------------------------------------------------------------------------
# Finding 7: symwal/audit/class_checks.py fixes
# ---------------------------------------------------------------------------


def test_class_checks_unbound_local_flow_and_scoping() -> None:
    src = (
        "def terminating_except(flag):\n"
        "    try:\n"
        "        x = 1\n"
        "    except ValueError:\n"
        "        return x\n"
        "    return x\n\n"
        "def aug_unbound():\n"
        "    cnt += 1\n"
        "    return cnt\n\n"
        "def read_before_def():\n"
        "    print(val)\n"
        "    val = 2\n"
        "    return val\n\n"
        "def short_circuit(flag):\n"
        "    _ = flag and (w := 1)\n"
        "    return w\n\n"
        "def starred_ok(items):\n"
        "    a, *rest = items\n"
        "    return a, rest\n\n"
        "def match_irrefutable(v):\n"
        "    match v:\n"
        "        case 1:\n"
        "            res = 'one'\n"
        "        case _:\n"
        "            res = 'other'\n"
        "    return res\n\n"
        "def nested_scope_no_leak():\n"
        "    def inner():\n"
        "        inner_only = 1\n"
        "        return inner_only\n"
        "    ys = [comp_var for comp_var in range(3)]\n"
        "    global g_var\n"
        "    g_var = 5\n"
        "    return inner, ys, g_var\n"
    )
    prof = class_checks_mod._fn_local_init_profile(src, "flow.py")
    assert "x" not in prof["terminating_except"][0]
    assert "cnt" not in prof["aug_unbound"][0] and "cnt" in prof["aug_unbound"][2]
    assert "val" not in prof["read_before_def"][0]
    assert "w" not in prof["short_circuit"][0]
    assert {"a", "rest"} <= prof["starred_ok"][0]
    assert "res" in prof["match_irrefutable"][0]
    assert "inner_only" not in prof["nested_scope_no_leak"][1]
    assert "comp_var" not in prof["nested_scope_no_leak"][1]
    assert "g_var" not in prof["nested_scope_no_leak"][1]


def test_class_checks_self_attrs_property_arity_and_doc_calls(tmp_path: Path) -> None:
    # 1. Nested class isolation + __slots__ + object.__setattr__ / super().__setattr__
    cls_src = (
        "class Outer:\n"
        "    __slots__ = ('slot_a', 'slot_b')\n"
        "    class Inner:\n"
        "        def m(self):\n"
        "            return self.inner_only\n"
        "    def __init__(self):\n"
        "        object.__setattr__(self, 'frozen_x', 1)\n"
        "        super().__setattr__('frozen_y', 2)\n"
        "    def read_ok(self):\n"
        "        return self.slot_a, self.frozen_x, self.frozen_y\n"
        "    def read_bad(self):\n"
        "        return self.truly_missing\n"
    )
    bad_self = class_checks_mod._undefined_basefree_self_attrs(cls_src, "cls.py")
    assert ("Outer", "truly_missing") in bad_self
    assert ("Outer", "inner_only") not in bad_self
    assert ("Outer", "slot_a") not in bad_self
    assert ("Outer", "frozen_x") not in bad_self
    assert ("Outer", "frozen_y") not in bad_self

    # 2. Invalid property arities: 0-arg, required keyword-only, and >= 2 positional
    prop_src = (
        "class C:\n"
        "    @property\n"
        "    def zero_arg():\n"
        "        return 1\n"
        "    @property\n"
        "    def req_kw(self, *, key):\n"
        "        return key\n"
        "    @property\n"
        "    def ok_prop(self, opt=1, *, flag=True):\n"
        "        return opt if flag else 0\n"
    )
    bad_props = class_checks_mod._invalid_property_arities(prop_src, "prop.py")
    assert ("C", "zero_arg") in bad_props and bad_props[("C", "zero_arg")][2] == 0
    assert ("C", "req_kw") in bad_props
    assert ("C", "ok_prop") not in bad_props

    # 3. Zero-arg Doc(): ignore custom class Doc, catch typing_extensions.Doc / Annotated[..., Doc()], diff by count
    custom_doc_src = "class Doc:\n    pass\n\nd = Doc()\n"
    assert class_checks_mod._zero_arg_doc_calls(custom_doc_src, "custom.py") == []

    typing_doc_src = "from typing_extensions import Doc\nx = Doc()\n"
    assert class_checks_mod._zero_arg_doc_calls(typing_doc_src, "tdoc.py") == [2]

    # Shifting line numbers of an existing Doc() must NOT falsely report a new Doc()
    ws = tmp_path / "repo_f7_doc"
    ws.mkdir()
    _init_git_repo(ws)
    (ws / "api.py").write_text("from typing_extensions import Doc\nx = Doc()\n", encoding="utf-8")
    _commit_all(ws)
    (ws / "api.py").write_text("# comment shifting lines\nfrom typing_extensions import Doc\nx = Doc()\n", encoding="utf-8")
    warns = symtable_checks_mod.check_newly_introduced_undefined_names(ws, "api.py")
    assert not any("Doc()" in w for w in warns), warns


# ---------------------------------------------------------------------------
# Finding 8: jit_playbook.py & baseline.py discovery / noop fixes
# ---------------------------------------------------------------------------


def test_jit_playbook_canonical_rel_containment_content_hash_whitespace_and_dispatcher(tmp_path: Path) -> None:
    ws = tmp_path / "myrepo"
    (ws / "pkg" / "modules").mkdir(parents=True)
    (ws / "docs_src" / "demo").mkdir(parents=True)
    (ws / "tests" / "test_tutorial" / "test_demo").mkdir(parents=True)
    (ws / "docs" / "en").mkdir(parents=True)

    # 1. Canonicalize `../myrepo/pkg/runner.py` -> scans `pkg/` cleanly & preserves whitespace in error templates
    (ws / "pkg" / "runner.py").write_text(
        "def run():\n"
        "    try:\n"
        "        raise ValueError('keep   multiple   spaces')\n"
        "    except Exception:\n"
        "        return None\n",
        encoding="utf-8",
    )
    plugin_p = ws / "pkg" / "modules" / "plug.py"
    plugin_p.write_text("def handle():\n    return aaa_missing()\n", encoding="utf-8")

    pb = jit_playbook_mod.extract_jit_ast_playbook(ws, [f"../{ws.name}/pkg/runner.py:1-5"])
    assert "CRITICAL_SILENT_IMPORT_ROOT_CAUSE" in pb
    assert any("keep   multiple   spaces" in t for t in pb.get("neighbor_error_templates_in_file", []))

    # 2. Same-size + same-mtime edit invalidates plugin cache via content hash, and hints resolve on demand!
    st_before = plugin_p.stat()
    new_plug_src = "def handle():\n    return bbb_missing()\n"
    assert len(new_plug_src) == len("def handle():\n    return aaa_missing()\n")
    plugin_p.write_text(new_plug_src, encoding="utf-8")
    os.utime(plugin_p, ns=(st_before.st_atime_ns, st_before.st_mtime_ns))

    pb2 = jit_playbook_mod.extract_jit_ast_playbook(ws, ["pkg/runner.py:1-5"])
    assert "bbb_missing" in str(pb2.get("CRITICAL_SILENT_IMPORT_ROOT_CAUSE", ""))

    # Add repo module `bbb_missing.py` -> on-demand hint resolution surfaces it even on cached plugin scan!
    (ws / "pkg" / "bbb_missing.py").write_text("pass\n", encoding="utf-8")
    pb3 = jit_playbook_mod.extract_jit_ast_playbook(ws, ["pkg/runner.py:1-5"])
    assert "from pkg import bbb_missing" in str(pb3.get("CRITICAL_SILENT_IMPORT_ROOT_CAUSE", ""))

    # 3. Standalone file WITHOUT broad `except` must NOT emit CRITICAL_SILENT_IMPORT_ROOT_CAUSE
    (ws / "pkg" / "standalone.py").write_text("def solo():\n    return solo_missing()\n", encoding="utf-8")
    pb_solo = jit_playbook_mod.extract_jit_ast_playbook(ws, ["pkg/standalone.py:1-2"])
    assert "CRITICAL_SILENT_IMPORT_ROOT_CAUSE" not in pb_solo
    assert any("solo_missing" in g for g in pb_solo.get("jit_ast_guards", []))

    # 4. Tutorial test & docs/en/*.md symlinks escaping repo root are rejected
    outside_test = tmp_path / "outside_tut_test.py"
    outside_test.write_text("assert 'secret   token' == 'x'\n", encoding="utf-8")
    outside_md = tmp_path / "outside_doc.md"
    outside_md.write_text("include docs_src/demo/tut001.py\n", encoding="utf-8")

    (ws / "docs_src" / "demo" / "tut001.py").write_text("X = 1\n", encoding="utf-8")
    (ws / "tests" / "test_tutorial" / "test_demo" / "test_tut001.py").symlink_to(outside_test)
    (ws / "docs" / "en" / "guide.md").symlink_to(outside_md)

    pb_tut = jit_playbook_mod.extract_jit_ast_playbook(ws, ["docs_src/demo/tut001.py"])
    assert "linked_tutorial_tests" not in pb_tut
    assert "linked_en_docs" not in pb_tut


def test_baseline_lib_src_deps_cache_symlink_twin_and_noop_classification(tmp_path: Path) -> None:
    ws = tmp_path / "repo_f8_base"
    (ws / "lib" / "mylibpkg").mkdir(parents=True)
    (ws / "src").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "lib" / "mylibpkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "lib" / "flatlib.py").write_text("X = 1\n", encoding="utf-8")
    (ws / "src" / "flatsrc.py").write_text("Y = 2\n", encoding="utf-8")
    (ws / "tests" / "test_ok_layout.py").write_text(
        "import mylibpkg\nimport flatlib\nimport flatsrc\n", encoding="utf-8"
    )
    assert baseline_mod._test_file_has_missing_external_deps(ws, "tests/test_ok_layout.py") is False

    # Negative find_spec must NOT be permanently cached as False in _EXT_MOD_SPEC_CACHE
    bogus_pkg = "_symwal_never_installed_pkg_xyz123"
    baseline_mod._EXT_MOD_SPEC_CACHE.pop(bogus_pkg, None)
    (ws / "tests" / "test_missing_dep.py").write_text(f"import {bogus_pkg}\n", encoding="utf-8")
    assert baseline_mod._test_file_has_missing_external_deps(ws, "tests/test_missing_dep.py") is True
    assert bogus_pkg not in baseline_mod._EXT_MOD_SPEC_CACHE

    # Uncontained test symlink rejected BEFORE dependency evaluation in _discover_coupled_regression_tests
    outside_t = tmp_path / "outside_test_widget.py"
    outside_t.write_text("def test_widget():\n    assert True\n", encoding="utf-8")
    (ws / "tests" / "test_widget.py").symlink_to(outside_t)
    (ws / "src" / "widget.py").write_text("def widget():\n    return 1\n", encoding="utf-8")
    discovered = baseline_mod._discover_coupled_regression_tests(ws, ["src/widget.py"], "+def widget():\n")
    assert "tests/test_widget.py" not in discovered

    # `_find_same_file_twin_unedited_lines` keys edited functions by qualified span (sl, el, fn_nm)
    ws_twin = tmp_path / "repo_f8_twin"
    ws_twin.mkdir()
    _init_git_repo(ws_twin)
    twin_base = (
        "class A:\n"
        "    def process(self, items):\n"
        "        return normalize_input_value(items, strict=False)\n\n"
        "class B:\n"
        "    def process(self, items):\n"
        "        return normalize_input_value(items, strict=False)\n"
    )
    (ws_twin / "dup.py").write_text(twin_base, encoding="utf-8")
    _commit_all(ws_twin)
    twin_cur = twin_base.replace("strict=False", "strict=True", 1)
    (ws_twin / "dup.py").write_text(twin_cur, encoding="utf-8")
    twin_warns = baseline_mod._find_same_file_twin_unedited_lines(ws_twin, ["dup.py"], "_swegemma_baseline")
    assert any("dup.py:7" in w and "process" in w for w in twin_warns), twin_warns

    # `_classify_runtime_noop_py_edit`:
    # 1. Reordering duplicate-alias imports is NOT a no-op!
    imp_b = "from mod_a import foo\nfrom mod_b import foo\nprint(foo)\n"
    imp_c = "from mod_b import foo\nfrom mod_a import foo\nprint(foo)\n"
    assert baseline_mod._classify_runtime_noop_py_edit(imp_b, imp_c, "mod.py") == ""

    # 2. KW_ONLY and stringified ClassVar/InitVar/KW_ONLY are runtime-significant!
    dc_b = "from dataclasses import dataclass\n@dataclass\nclass C:\n    x: int = 1\n"
    for runtime_ann in ("'ClassVar[int]'", "'InitVar[int]'", "'KW_ONLY'", "KW_ONLY"):
        dc_c = f"from dataclasses import dataclass\n@dataclass\nclass C:\n    x: {runtime_ann} = 1\n"
        assert baseline_mod._classify_runtime_noop_py_edit(dc_b, dc_c, "dc.py") == "", runtime_ann

    # Plain non-runtime dataclass annotation change is STILL detected as no-op
    dc_noop = "from dataclasses import dataclass\n@dataclass\nclass C:\n    x: float = 1\n"
    assert "DataclassAnnotationNoOpWarning" in baseline_mod._classify_runtime_noop_py_edit(dc_b, dc_noop, "dc.py")
