"""Regression tests for Dual-Audit R01 Lens 3 P0/P1 fixes (`symwal/audit/*`)."""

from __future__ import annotations

import ast
import os
import signal
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from symwal.audit import (
    _did_pytest_pass_at_baseline_detailed,
    _extract_pytest_fail_node_id,
    _find_baseline_regression_nodes_detailed,
)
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
    deep_expr = " + ".join(["1"] * 400)
    deep_add = " + ".join(["1"] * 450)
    deep_src = f"def f(x):\n    y = {deep_add}\n    raise ValueError({deep_expr})\n"
    assert ast.parse(deep_src, filename="deep.py") is not None

    # Force RecursionError inside ast.unparse cleanly on valid parseable deep binary-op AST
    ws = tmp_path / "repo_f4"
    (ws / "pkg").mkdir(parents=True)
    surr_name = os.fsdecode(b"mod_\xff.py")
    (ws / "pkg" / surr_name).write_text(deep_src, encoding="utf-8")

    # Surrogate-escaped filename must not raise UnicodeEncodeError
    pb = jit_playbook_mod.extract_jit_ast_playbook(ws, [f"pkg/{surr_name}:1-3"])
    assert isinstance(pb, dict)

    # Simulate RecursionError inside ast.unparse and assert mock was actually invoked
    orig_unparse = jit_playbook_mod.ast.unparse
    unparse_calls = 0

    def _boom_unparse(_node):
        nonlocal unparse_calls
        unparse_calls += 1
        raise RecursionError("deep")

    monkeypatch.setattr(jit_playbook_mod.ast, "unparse", _boom_unparse)
    ast_cache._JIT_FILE_SUMMARY_CACHE.clear()
    pb2 = jit_playbook_mod.extract_jit_ast_playbook(ws, [f"pkg/{surr_name}:1-3"])
    assert isinstance(pb2, dict)
    assert unparse_calls > 0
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

    # Module export inventory: tuple/starred targets, exclude bare AnnAssign (unconditional 3.10-3.14), plus PEP 695 TypeAlias (3.12+)
    helper_p = ws / "src" / "mypkg" / "helper.py"
    helper_p.write_text(
        "first, *rest = [1, 2, 3]\n"
        "bare_only: int\n"
        "old_fn = lambda: 1\n",
        encoding="utf-8",
    )
    exports = symtable_checks_mod._module_exported_names(helper_p)
    assert exports is not None
    assert {"first", "rest", "old_fn"} <= exports
    assert "bare_only" not in exports
    if sys.version_info >= (3, 12):
        alias_p = ws / "src" / "mypkg" / "aliases.py"
        alias_p.write_text("type MyAlias = list[int]\n", encoding="utf-8")
        alias_exports = symtable_checks_mod._module_exported_names(alias_p)
        assert alias_exports is not None and "MyAlias" in alias_exports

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
    helper_p.write_text("first, *rest = [1, 2, 3]\n", encoding="utf-8")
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


def test_jit_playbook_canonical_rel_containment_content_hash_whitespace_and_dispatcher(
    tmp_path: Path, monkeypatch
) -> None:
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

    # Add hint provider OUTSIDE scanned `pkg/` package -> confirms `_PLUG_SCAN_CACHE` HIT while resolving hint on demand!
    (ws / "shared_hints").mkdir(parents=True)
    (ws / "shared_hints" / "bbb_missing.py").write_text("pass\n", encoding="utf-8")
    plug_undef_calls: list[str] = []
    orig_undef = jit_playbook_mod._unresolved_globals_with_scope_lines

    def _spy_undef(src_arg: str, rel_arg: str, **kw):
        plug_undef_calls.append(rel_arg)
        return orig_undef(src_arg, rel_arg, **kw)

    monkeypatch.setattr(jit_playbook_mod, "_unresolved_globals_with_scope_lines", _spy_undef)
    pb3 = jit_playbook_mod.extract_jit_ast_playbook(ws, ["pkg/runner.py:1-5"])
    assert "pkg/modules/plug.py" not in plug_undef_calls, "Expected plugin scan cache hit!"
    assert "from shared_hints import bbb_missing" in str(pb3.get("CRITICAL_SILENT_IMPORT_ROOT_CAUSE", ""))
    monkeypatch.setattr(jit_playbook_mod, "_unresolved_globals_with_scope_lines", orig_undef)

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


# ---------------------------------------------------------------------------
# Dual-Audit R02 Lens 3 Regression Tests
# ---------------------------------------------------------------------------


def test_r02_baseline_atomic_swap_premutation_restore_error_and_git_modes(tmp_path: Path, monkeypatch) -> None:
    # 1. `_atomic_write_bytes` never truncates existing file on write/replace OSError and cleans up temp file
    target_f = tmp_path / "atomic_target.py"
    target_f.write_bytes(b"ORIGINAL_INTACT = True\n")
    orig_replace = os.replace

    def _boom_replace(src, dst):
        if Path(dst) == target_f:
            raise OSError("simulated atomic replace failure")
        return orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", _boom_replace)
    with pytest.raises(OSError, match="simulated atomic replace failure"):
        baseline_mod._atomic_write_bytes(target_f, b"TRUNCATED", mode=0o644)
    assert target_f.read_bytes() == b"ORIGINAL_INTACT = True\n"
    assert list(tmp_path.glob(".symwal_tmp_*")) == []
    monkeypatch.setattr(os, "replace", orig_replace)

    # 2. Baseline `120000` symlink + `100755` executable mode materialization & exact worktree restoration
    ws = tmp_path / "repo_r02_modes"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    _init_git_repo(ws)

    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "real_mod.py").write_text("VALUE = 7\n", encoding="utf-8")
    (ws / "pkg" / "link_mod.py").symlink_to("real_mod.py")
    exec_p = ws / "pkg" / "tool_exec.py"
    exec_p.write_text("#!/usr/bin/env python3\nEXEC_VAL = 1\n", encoding="utf-8")
    os.chmod(exec_p, 0o755)
    (ws / "tests" / "test_modes.py").write_text(
        "import os, stat\n"
        "from pathlib import Path\n"
        "from pkg.link_mod import VALUE\n"
        "from pkg.tool_exec import EXEC_VAL\n\n"
        "def test_baseline_modes():\n"
        "    root = Path(__file__).resolve().parents[1]\n"
        "    lp = root / 'pkg' / 'link_mod.py'\n"
        "    ep = root / 'pkg' / 'tool_exec.py'\n"
        "    assert lp.is_symlink() and os.readlink(lp) == 'real_mod.py'\n"
        "    assert stat.S_IMODE(ep.stat().st_mode) == 0o755\n"
        "    assert VALUE == 7 and EXEC_VAL == 1\n",
        encoding="utf-8",
    )
    _commit_all(ws)

    # Worktree replaces symlink with regular file and removes exec bit from tool_exec.py
    (ws / "pkg" / "link_mod.py").unlink()
    (ws / "pkg" / "link_mod.py").write_text("VALUE = 999\n", encoding="utf-8")
    os.chmod(ws / "pkg" / "link_mod.py", 0o640)
    exec_p.write_text("EXEC_VAL = 2\n", encoding="utf-8")
    os.chmod(exec_p, 0o644)

    pt_env = {**os.environ, "PYTHONPATH": str(ws)}
    pt_cache = str(tmp_path / "pt_cache_r02_modes")
    assert (
        baseline_mod._did_pytest_pass_at_baseline(
            ws,
            "_swegemma_baseline",
            ["pkg/link_mod.py", "pkg/tool_exec.py"],
            [],
            ["tests/test_modes.py"],
            pt_env,
            pt_cache,
            clean_scratch=False,
        )
        is True
    )
    # Worktree restored exactly (regular file with 0o640 + regular file with 0o644; real_mod.py untouched)
    assert not (ws / "pkg" / "link_mod.py").is_symlink()
    assert (ws / "pkg" / "link_mod.py").read_text(encoding="utf-8") == "VALUE = 999\n"
    assert stat.S_IMODE((ws / "pkg" / "link_mod.py").stat().st_mode) == 0o640
    assert exec_p.read_text(encoding="utf-8") == "EXEC_VAL = 2\n"
    assert stat.S_IMODE(exec_p.stat().st_mode) == 0o644
    assert (ws / "pkg" / "real_mod.py").read_text(encoding="utf-8") == "VALUE = 7\n"

    # 3. Mid-swap OSError during atomic symlink creation still records pre-mutation ownership and restores cleanly
    orig_symlink = os.symlink

    def _boom_symlink(src, dst, *a, **kw):
        if Path(dst).parent == (ws / "pkg").resolve():
            raise OSError("simulated symlink creation failure")
        return orig_symlink(src, dst, *a, **kw)

    monkeypatch.setattr(os, "symlink", _boom_symlink)
    ok_sw, root_res, saved_e, del_t, sw_state = baseline_mod._snapshot_and_swap_to_baseline(
        ws, "_swegemma_baseline", ["pkg/tool_exec.py", "pkg/link_mod.py"], []
    )
    assert ok_sw is False
    assert "pkg/link_mod.py" in sw_state and sw_state["pkg/link_mod.py"] == ("symlink", None)
    monkeypatch.setattr(os, "symlink", orig_symlink)
    baseline_mod._restore_worktree_snapshot(root_res, saved_e, del_t, sw_state)
    assert (ws / "pkg" / "link_mod.py").read_text(encoding="utf-8") == "VALUE = 999\n"
    assert exec_p.read_text(encoding="utf-8") == "EXEC_VAL = 2\n"

    # 4. Restore failure on one file still restores remaining files independently AND propagates OSError (never returns PASS!)
    orig_atomic = baseline_mod._atomic_write_bytes
    in_restore_phase = False

    def _fail_restore_first(path: Path, data: bytes, mode: int | None = None) -> None:
        if in_restore_phase and path.name == "link_mod.py":
            raise OSError("disk read-only during restore")
        orig_atomic(path, data, mode=mode)

    orig_restore = baseline_mod._restore_worktree_snapshot

    def _wrap_restore(*args, **kwargs):
        nonlocal in_restore_phase
        in_restore_phase = True
        try:
            return orig_restore(*args, **kwargs)
        finally:
            in_restore_phase = False

    monkeypatch.setattr(baseline_mod, "_atomic_write_bytes", _fail_restore_first)
    monkeypatch.setattr(baseline_mod, "_restore_worktree_snapshot", _wrap_restore)
    with pytest.raises(OSError, match="Failed to restore baseline worktree snapshot"):
        baseline_mod._did_pytest_pass_at_baseline(
            ws,
            "_swegemma_baseline",
            ["pkg/link_mod.py", "pkg/tool_exec.py"],
            [],
            ["tests/test_modes.py"],
            pt_env,
            pt_cache,
            clean_scratch=False,
        )
    # Despite `link_mod.py` failing restore, `tool_exec.py` was STILL restored independently!
    assert exec_p.read_text(encoding="utf-8") == "EXEC_VAL = 2\n"


def test_r02_pytest_node_id_parser_parent_param_and_detailed_inconclusive(tmp_path: Path, monkeypatch) -> None:
    # 1. Shared `_extract_pytest_fail_node_id` handles balanced brackets with ` - ` and spaces
    assert (
        _extract_pytest_fail_node_id("FAILED tests/test_hyph.py::test_expr[1 - 2] - AssertionError: assert 1 == 2")
        == "tests/test_hyph.py::test_expr[1 - 2]"
    )
    assert _extract_pytest_fail_node_id("FAILED t.py::test[a b] - AssertionError") == "t.py::test[a b]"
    assert (
        _extract_pytest_fail_node_id("ERROR tests/test_e.py::test_x[k - v] - RuntimeError: boom")
        == "tests/test_e.py::test_x[k - v]"
    )
    assert _extract_pytest_fail_node_id("FAILED tests/test_plain.py::test_ok") == "tests/test_plain.py::test_ok"
    assert _extract_pytest_fail_node_id("ERROR collecting tests/test_e.py") is None
    assert _extract_pytest_fail_node_id("1 failed in 0.02s") is None

    # 2. Parent function node matches parametrized baseline failure + explicit inconclusive status
    ws = tmp_path / "repo_r02_nodes"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    _init_git_repo(ws)

    (ws / "pkg" / "m.py").write_text("X = 1\n", encoding="utf-8")
    (ws / "tests" / "test_hyph.py").write_text(
        "import pytest\n"
        "from pkg.m import X\n\n"
        "@pytest.mark.parametrize('expr', ['1 - 2', '3 - 4'])\n"
        "def test_expr(expr):\n"
        "    if expr == '1 - 2':\n"
        "        assert False, 'preexisting hyphen failure'\n"
        "    assert X == 1\n\n"
        "@pytest.mark.skip(reason='skipped only')\n"
        "def test_skip():\n"
        "    assert True\n",
        encoding="utf-8",
    )
    _commit_all(ws)
    (ws / "pkg" / "m.py").write_text("X = 2\n", encoding="utf-8")

    pt_env = {**os.environ, "PYTHONPATH": str(ws)}
    pt_cache = str(tmp_path / "pt_cache_r02_nodes")

    # Hyphenated parametrized ID + unparametrized parent node both recognized as pre-existing baseline failures
    regs_det, inc_det = _find_baseline_regression_nodes_detailed(
        ws,
        "_swegemma_baseline",
        ["pkg/m.py"],
        [],
        [
            "tests/test_hyph.py::test_expr[1 - 2]",
            "tests/test_hyph.py::test_expr[3 - 4]",
            "tests/test_hyph.py::test_expr",
        ],
        pt_env,
        pt_cache,
        clean_scratch=False,
    )
    assert inc_det is False
    assert regs_det == ["tests/test_hyph.py::test_expr[3 - 4]"]

    # Detailed pass/fail/inconclusive statuses
    assert (
        _did_pytest_pass_at_baseline_detailed(
            ws,
            "_swegemma_baseline",
            ["pkg/m.py"],
            [],
            ["tests/test_hyph.py::test_expr[3 - 4]"],
            pt_env,
            pt_cache,
            clean_scratch=False,
        )
        == "passed"
    )
    assert (
        _did_pytest_pass_at_baseline_detailed(
            ws,
            "_swegemma_baseline",
            ["pkg/m.py"],
            [],
            ["tests/test_hyph.py::test_expr[1 - 2]"],
            pt_env,
            pt_cache,
            clean_scratch=False,
        )
        == "failed"
    )
    assert (
        _did_pytest_pass_at_baseline_detailed(
            ws,
            "_swegemma_baseline",
            ["pkg/m.py"],
            [],
            ["tests/test_hyph.py::test_skip"],
            pt_env,
            pt_cache,
            clean_scratch=False,
        )
        == "inconclusive"
    )
    # Skipped-only baseline is inconclusive in `_find_baseline_regression_nodes_detailed`
    regs_skip, inc_skip = _find_baseline_regression_nodes_detailed(
        ws,
        "_swegemma_baseline",
        ["pkg/m.py"],
        [],
        ["tests/test_hyph.py::test_skip"],
        pt_env,
        pt_cache,
        clean_scratch=False,
    )
    assert (regs_skip, inc_skip) == ([], True)

    # Timeout -> inconclusive
    orig_run = subprocess.run

    def _timeout_pt(cmd, *args, **kwargs):
        if isinstance(cmd, list) and "pytest" in cmd:
            raise subprocess.TimeoutExpired(cmd, 16)
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _timeout_pt)
    assert _find_baseline_regression_nodes_detailed(
        ws, "_swegemma_baseline", ["pkg/m.py"], [], ["tests/test_hyph.py::test_expr[1 - 2]"], pt_env, pt_cache, clean_scratch=False
    ) == ([], True)
    assert (
        _did_pytest_pass_at_baseline_detailed(
            ws, "_swegemma_baseline", ["pkg/m.py"], [], ["tests/test_hyph.py::test_expr[3 - 4]"], pt_env, pt_cache, clean_scratch=False
        )
        == "inconclusive"
    )


def test_r02_noop_import_relative_to_use_ordering() -> None:
    # Moving `from math import cos as f` from AFTER `x = f(0)` to BEFORE `x = f(0)` changes runtime result!
    base_src = (
        "from math import sin as f\n"
        "x = f(0)\n"
        "from math import cos as f\n"
    )
    cur_src = (
        "from math import sin as f\n"
        "from math import cos as f\n"
        "x = f(0)\n"
    )
    assert baseline_mod._classify_runtime_noop_py_edit(base_src, cur_src, "trig.py") == ""

    # Duplicate import inside the SAME contiguous import segment is STILL a no-op
    dup_base = "import os\nx = os.getcwd()\n"
    dup_cur = "import os\nimport os\nx = os.getcwd()\n"
    assert "ImportOnlyNoOpWarning" in baseline_mod._classify_runtime_noop_py_edit(dup_base, dup_cur, "dup.py")


def test_r02_contracts_param_transitions_variadic_overload_and_format_grammar(tmp_path: Path) -> None:
    # 1. Check 1: Both directions of parameter-kind transitions
    # pos_or_kw -> posonly (no **kwargs) breaks keyword callers
    d_posonly = contracts_mod._check_api_and_template_contracts(
        "def f(x):\n    return x\n", "def f(x, /):\n    return x\n", "m.py"
    )
    assert any("positional-only" in d for d in d_posonly), d_posonly

    # optional pos_or_kw -> posonly WITH **kwargs is safe
    assert (
        contracts_mod._check_api_and_template_contracts(
            "def f(x=1):\n    return x\n", "def f(x=1, /, **kwargs):\n    return x\n", "m.py"
        )
        == []
    )

    # posonly -> kwonly (no *args) breaks positional callers
    d_kwonly = contracts_mod._check_api_and_template_contracts(
        "def f(x=1, /):\n    return x\n", "def f(*, x=1):\n    return x\n", "m.py"
    )
    assert any("keyword-only" in d for d in d_kwonly), d_kwonly

    # optional posonly -> kwonly WITH *args is safe
    assert (
        contracts_mod._check_api_and_template_contracts(
            "def f(x=1, /):\n    return x\n", "def f(*args, x=1):\n    return x\n", "m.py"
        )
        == []
    )

    # 2. Check 2: Replacing `def f(*args)` with `def f()` or `def f(**kwargs)` on pos-only overload IS caught!
    ov_base = (
        "from typing import overload\n"
        "@overload\n"
        "def f(x: int, /) -> int: ...\n"
        "def f(*args):\n"
        "    return args[0]\n"
    )
    ov_empty = ov_base.replace("def f(*args):\n    return args[0]", "def f():\n    return 0")
    ov_kwonly = ov_base.replace("def f(*args):\n    return args[0]", "def f(**kwargs):\n    return 0")
    d_ov_empty = contracts_mod._check_api_and_template_contracts(ov_base, ov_empty, "ov.py")
    d_ov_kw = contracts_mod._check_api_and_template_contracts(ov_base, ov_kwonly, "ov.py")
    assert any("@overload" in d and "x" in d for d in d_ov_empty), d_ov_empty
    assert any("@overload" in d and "x" in d for d in d_ov_kw), d_ov_kw

    # 3. Check 3: Format grammar accepts `{0[first name]}`, `{[name]}`, `{}`, `{name:{width}}`, rejects CSS/broken braces,
    # ignores empty positional root `""`, and evaluates matching `.format(...)` call sites independently!
    ws = tmp_path / "repo_r02_fmt"
    (ws / "pkg").mkdir(parents=True)

    # Valid space-in-index `{0[first name]}` and automatic positional `{[name]}` -> zero warnings (no spurious `""` root!)
    b_idx = 'TPL = "hi {0}"\ndef r():\n    return TPL.format({"first name": "A", "name": "B"})\n'
    c_idx = 'TPL = "hi {0[first name]} {[name]}"\ndef r():\n    return TPL.format({"first name": "A", "name": "B"})\n'
    (ws / "pkg" / "idx.py").write_text(c_idx, encoding="utf-8")
    assert contracts_mod._check_api_and_template_contracts(b_idx, c_idx, "pkg/idx.py", repo_root=ws) == []

    # Unescaped CSS braces still flagged
    d_css = contracts_mod._check_api_and_template_contracts(
        'CSS = "<style>.a {{ color: {fg}; }}</style>"\n',
        'CSS = "<style>.a { color: {fg}; }</style>"\n',
        "pkg/css.py",
    )
    assert any("unescaped" in d for d in d_css), d_css
    d_css_tight = contracts_mod._check_api_and_template_contracts(
        'CSS = "<style>.a {{color:{fg};}}</style>"\n',
        'CSS = "<style>.a {color:red;}</style>"\n',
        "pkg/css.py",
    )
    assert any("unescaped" in d for d in d_css_tight), d_css_tight

    # Unrelated `'other {}'.format(2)` in same file does NOT trigger spurious missing-key warning for `UNREL_TPL`
    b_unrel = 'UNREL_TPL = "hello {name}"\ndef r():\n    _ = UNREL_TPL\n    return "other {}".format(2)\n'
    c_unrel = 'UNREL_TPL = "hello {name} {extra}"\ndef r():\n    _ = UNREL_TPL\n    return "other {}".format(2)\n'
    (ws / "pkg" / "unrel.py").write_text(c_unrel, encoding="utf-8")
    assert contracts_mod._check_api_and_template_contracts(b_unrel, c_unrel, "pkg/unrel.py", repo_root=ws) == []

    # Per-call-site independence: one valid call (or **splat call) must NOT hide a second broken call site!
    b_two = (
        'TWO_TPL = "hello {name}"\n'
        "def ok_caller(d):\n"
        '    _ = TWO_TPL.format(**d)\n'
        '    return TWO_TPL.format(name="a", extra=1)\n'
        "def broken_caller():\n"
        '    return TWO_TPL.format(name="b")\n'
    )
    c_two = b_two.replace('"hello {name}"', '"hello {name} {extra}"')
    (ws / "pkg" / "two.py").write_text(c_two, encoding="utf-8")
    d_two = contracts_mod._check_api_and_template_contracts(b_two, c_two, "pkg/two.py", repo_root=ws)
    assert any("extra" in d and "KeyError" in d for d in d_two), d_two


def test_r02_symtable_iterative_tc_global_rbw_annotate_submod_evict_hasattr_and_wildcard_cache(
    tmp_path: Path, monkeypatch
) -> None:
    # 1. 1,200-term TYPE_CHECKING expression never raises RecursionError & catches runtime load
    deep_tc = (
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    import thing\n\n"
        f"def f():\n    return {' + '.join(['1'] * 1200)} + thing.val\n"
    )
    u_deep = symtable_checks_mod._unresolved_globals_with_scope_lines(deep_tc, "deep_tc.py")
    assert "thing" in u_deep, u_deep

    # 2. Module-level, class-body, and wrapper nodes (`withitem`, `match_case`, `comprehension`) catch TYPE_CHECKING runtime loads
    mod_tc = (
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    import thing\n"
        "thing.run()\n"
    )
    assert "thing" in symtable_checks_mod._unresolved_globals_with_scope_lines(mod_tc, "mod_tc.py")

    cls_tc = (
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    import thing\n"
        "class C:\n"
        "    val = thing.run()\n"
    )
    assert "thing" in symtable_checks_mod._unresolved_globals_with_scope_lines(cls_tc, "cls_tc.py")

    cls_ann_ok = (
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    import thing\n"
        "class C:\n"
        "    x: thing.T\n"
    )
    assert symtable_checks_mod._unresolved_globals_with_scope_lines(cls_ann_ok, "cls_ann.py") == {}

    wrap_tc = (
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    import thing_with\n"
        "    import thing_match\n"
        "    import thing_comp\n\n"
        "def f(x):\n"
        "    with thing_with.open():\n"
        "        pass\n"
        "    match x:\n"
        "        case _ if thing_match.ok(x):\n"
        "            pass\n"
        "    return [y for y in thing_comp.items()]\n"
    )
    u_wrap = symtable_checks_mod._unresolved_globals_with_scope_lines(wrap_tc, "wrap_tc.py")
    assert {"thing_with", "thing_match", "thing_comp"} <= set(u_wrap), u_wrap

    # 3. Explicit `global x` read-before-write and augmented assignment caught; write-before-read clean
    glob_rbw = (
        "def bad_rbw():\n"
        "    global gx\n"
        "    print(gx)\n"
        "    gx = 3\n\n"
        "def bad_aug():\n"
        "    global gy\n"
        "    gy += 1\n\n"
        "def ok_wbr():\n"
        "    global gz\n"
        "    gz = 3\n"
        "    return gz\n"
    )
    u_glob = symtable_checks_mod._unresolved_globals_with_scope_lines(glob_rbw, "glob_rbw.py")
    assert "gx" in u_glob and "gy" in u_glob and "gz" not in u_glob, u_glob

    # 4. Explicit `__annotate__` IS caught while PEP 649 annotations remain clean
    ann_src = "def f():\n    return __annotate__\n"
    assert "__annotate__" in symtable_checks_mod._unresolved_globals_with_scope_lines(ann_src, "ann.py")

    # 5. Bound submodules, import rebinding eviction, class-body isolation, hasattr probes/guards, and baseline dep git timeout
    ws = tmp_path / "repo_r02_sym"
    (ws / "pkg").mkdir(parents=True)
    _init_git_repo(ws)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "helper.py").write_text("EXPORTED = 1\n", encoding="utf-8")
    (ws / "pkg" / "consumer.py").write_text(
        "import pkg\n"
        "import pkg.helper\n"
        "from pkg import helper as h\n\n"
        "mod = pkg.helper\n\n"
        "def ok_hasattr():\n"
        "    if hasattr(h, 'maybe_opt'):\n"
        "        return h.maybe_opt\n"
        "    return h.EXPORTED\n\n"
        "def ok_evict():\n"
        "    from external_pkg import h\n"
        "    return h.anything_goes\n\n"
        "class Isolated:\n"
        "    h = object()\n"
        "    x = h.cls_only_ok\n"
        "    def m(self):\n"
        "        return h.missing_in_method\n",
        encoding="utf-8",
    )
    _commit_all(ws)

    loc_bad = symtable_checks_mod._unresolved_local_module_attrs(
        ws, (ws / "pkg" / "consumer.py").read_text(encoding="utf-8"), "pkg/consumer.py"
    )
    assert ("pkg", "helper") not in loc_bad
    assert ("h", "maybe_opt") not in loc_bad
    assert ("h", "anything_goes") not in loc_bad
    assert ("h", "cls_only_ok") not in loc_bad
    assert ("h", "missing_in_method") in loc_bad

    # Baseline git timeout on dependency `pkg/helper.py` suppresses unreliable counterfactual local-module findings!
    (ws / "pkg" / "consumer.py").write_text(
        (ws / "pkg" / "consumer.py").read_text(encoding="utf-8") + "\n# touch\n", encoding="utf-8"
    )
    orig_run = subprocess.run

    def _timeout_dep_git_show(cmd, *args, **kwargs):
        if isinstance(cmd, list) and cmd[:2] == ["git", "show"] and any("helper.py" in str(a) for a in cmd):
            raise subprocess.TimeoutExpired(cmd, 15)
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _timeout_dep_git_show)
    dep_warns = symtable_checks_mod.check_newly_introduced_undefined_names(ws, "pkg/consumer.py")
    assert not any("missing_in_method" in w for w in dep_warns), dep_warns
    monkeypatch.setattr(subprocess, "run", orig_run)

    # Stdlib: `hasattr(types, 'TypeAliasType')` probe exempt, `import datetime as os` evicts `os`, class-body isolation
    std_src = (
        "import os\n"
        "import types\n\n"
        "def ok_probe():\n"
        "    if hasattr(types, 'TypeAliasType'):\n"
        "        return types.TypeAliasType\n"
        "    return None\n\n"
        "def ok_rebind():\n"
        "    import datetime as os\n"
        "    return os.date(2025, 1, 1)\n\n"
        "class C:\n"
        "    os = object()\n"
        "    x = os.custom_cls_attr\n"
        "    def m(self):\n"
        "        return os.bad_in_method\n\n"
        "class D:\n"
        "    import types as t_cls\n"
        "    def m(self):\n"
        "        return t_cls.not_in_method_scope\n"
    )
    std_bad = symtable_checks_mod._unresolved_stdlib_module_attrs(std_src, "std_r02.py")
    assert ("types", "TypeAliasType") not in std_bad
    assert ("os", "date") not in std_bad
    assert ("os", "custom_cls_attr") not in std_bad
    assert ("t_cls", "not_in_method_scope") not in std_bad
    assert ("os", "bad_in_method") in std_bad

    # 6. Local wildcard import in `jit_playbook.py`: passes `repo_root` and bypasses persistent cache when `helper.py` drops export
    ws_wild = tmp_path / "repo_r02_wild"
    (ws_wild / "pkg").mkdir(parents=True)
    (ws_wild / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws_wild / "pkg" / "helper.py").write_text("KEEP = 1\nDROP_ME = 2\n", encoding="utf-8")
    (ws_wild / "pkg" / "use_wild.py").write_text(
        "from .helper import *\n\ndef run():\n    return KEEP + DROP_ME\n",
        encoding="utf-8",
    )
    ast_cache._UNDEF_GLOBALS_CACHE.clear()
    ast_cache._JIT_FILE_SUMMARY_CACHE.clear()
    pb_clean = jit_playbook_mod.extract_jit_ast_playbook(ws_wild, ["pkg/use_wild.py:1-4"])
    assert not any("DROP_ME" in g for g in pb_clean.get("jit_ast_guards", []))

    # Remove `DROP_ME` from `helper.py` WITHOUT editing `use_wild.py` -> must NOT be masked by cached clean result!
    (ws_wild / "pkg" / "helper.py").write_text("KEEP = 1\n", encoding="utf-8")
    pb_broken = jit_playbook_mod.extract_jit_ast_playbook(ws_wild, ["pkg/use_wild.py:1-4"])
    assert any("DROP_ME" in g for g in pb_broken.get("jit_ast_guards", [])), pb_broken


def test_r02_class_checks_short_circuit_matchas_lambda_targets_try_finally_and_doc_scopes() -> None:
    src = (
        "def sc_walrus_ok(v):\n"
        "    if v and (x := v.strip()):\n"
        "        return x\n"
        "    return ''\n\n"
        "def sc_walrus_bad(v):\n"
        "    if v and (x := v.strip()):\n"
        "        return ''\n"
        "    return x\n\n"
        "def sc_not_walrus_ok(v):\n"
        "    if not (v and (x := v.strip())):\n"
        "        return ''\n"
        "    return x\n\n"
        "def match_as_wild(v):\n"
        "    match v:\n"
        "        case _ as x:\n"
        "            res = x\n"
        "    return res\n\n"
        "def deferred_lambda_ok():\n"
        "    cb = lambda: late_val\n"
        "    late_val = 42\n"
        "    return cb()\n\n"
        "def eager_lambda_default_bad():\n"
        "    cb = lambda a=early_val: a\n"
        "    early_val = 42\n"
        "    return cb()\n\n"
        "def assign_sub_target_bad():\n"
        "    arr[0] = 1\n"
        "    arr = [0]\n"
        "    return arr\n\n"
        "def assign_attr_target_bad():\n"
        "    obj.attr = 1\n"
        "    obj = object()\n"
        "    return obj\n\n"
        "def try_term_finally_bad():\n"
        "    try:\n"
        "        res = 1\n"
        "    except ValueError:\n"
        "        return 0\n"
        "    finally:\n"
        "        print(res)\n"
        "    return res\n\n"
        "def except_as_deleted_bad():\n"
        "    err = None\n"
        "    try:\n"
        "        risky()\n"
        "    except ValueError as err:\n"
        "        pass\n"
        "    return err\n"
    )
    prof = class_checks_mod._fn_local_init_profile(src, "r02_flow.py")
    assert "x" in prof["sc_walrus_ok"][0]
    assert "x" not in prof["sc_walrus_bad"][0]
    assert "x" in prof["sc_not_walrus_ok"][0]
    assert "res" in prof["match_as_wild"][0]
    assert "late_val" in prof["deferred_lambda_ok"][0]
    assert "early_val" not in prof["eager_lambda_default_bad"][0]
    assert "arr" not in prof["assign_sub_target_bad"][0]
    assert "obj" not in prof["assign_attr_target_bad"][0]
    assert "res" not in prof["try_term_finally_bad"][0]
    assert "err" not in prof["except_as_deleted_bad"][0]

    # Lexical-scope `Doc()` binding resolution
    doc_scope_src = (
        "from typing_extensions import Doc\n\n"
        "def shadowed_param(Doc):\n"
        "    return Doc()\n\n"
        "def shadowed_local_fn():\n"
        "    def Doc():\n"
        "        return 1\n"
        "    return Doc()\n\n"
        "class C:\n"
        "    Doc = lambda: 1\n"
        "    x = Doc()\n"
        "    def real_bug_in_method(self):\n"
        "        return Doc()\n"
    )
    assert class_checks_mod._zero_arg_doc_calls(doc_scope_src, "doc_scope.py") == [15]

    doc_no_leak_src = (
        "def a():\n"
        "    from typing_extensions import Doc\n"
        "    return Doc('ok')\n\n"
        "def b():\n"
        "    return Doc()\n"
    )
    assert class_checks_mod._zero_arg_doc_calls(doc_no_leak_src, "doc_noleak.py") == []


# ---------------------------------------------------------------------------
# Dual-Audit R03 Lens 3 P0/P1 regression tests (L3-A .. L3-G)
# ---------------------------------------------------------------------------


def test_r03_contracts_datetime_semicolon_specs_receiver_isolation_and_overload_pos_or_kw(
    tmp_path: Path,
) -> None:
    # L3-A: Valid `.format()` specs containing `;` (e.g. datetime.__format__) return []
    assert (
        contracts_mod._check_api_and_template_contracts(
            'FMT = "{when:%Y}"\n',
            'FMT = "{when:%Y;%m}"\n',
            "pkg/dt.py",
        )
        == []
    )
    assert (
        contracts_mod._check_api_and_template_contracts(
            'FMT = "{dt:%Y-%m-%d}"\n',
            'FMT = "{dt:%Y-%m-%d; %H:%M}"\n',
            "pkg/dt.py",
        )
        == []
    )
    # Stripping `{{color:red;}}` -> `{color:red;}` in a baseline template with escaped braces is STILL caught
    d_css_strip = contracts_mod._check_api_and_template_contracts(
        'CSS = "<style>body {{color:red;}} {body}</style>"\n',
        'CSS = "<style>body {color:red;} {body}</style>"\n',
        "pkg/css.py",
    )
    assert any("unescaped" in d for d in d_css_strip), d_css_strip

    # L3-B: Per-call `.format()` validation isolates `A.TPL` from unrelated `B.TPL` / `mod.B.TPL` / `B.self.TPL`
    ws = tmp_path / "repo_r03_recv"
    (ws / "pkg").mkdir(parents=True)

    b_cls_ok = (
        "class A:\n"
        '    TPL = "a {x}"\n'
        "    def render(self):\n"
        '        return self.TPL.format(x=1, extra=2)\n\n'
        "class B:\n"
        '    TPL = "b {x}"\n'
        "    def render(self):\n"
        '        return self.TPL.format(x=1)\n\n'
        "def use_b(mod):\n"
        '    _ = B.TPL.format(x=1)\n'
        '    return mod.B.TPL.format(x=1)\n'
    )
    c_cls_ok = b_cls_ok.replace('TPL = "a {x}"', 'TPL = "a {x} {extra}"')
    (ws / "pkg" / "cls_tpl.py").write_text(c_cls_ok, encoding="utf-8")
    assert contracts_mod._check_api_and_template_contracts(b_cls_ok, c_cls_ok, "pkg/cls_tpl.py", repo_root=ws) == []

    # Broken `A.TPL.format(x=1)` IS still caught
    c_cls_bad = c_cls_ok + "\ndef bad_a():\n    return A.TPL.format(x=1)\n"
    (ws / "pkg" / "cls_tpl.py").write_text(c_cls_bad, encoding="utf-8")
    d_cls_bad = contracts_mod._check_api_and_template_contracts(b_cls_ok, c_cls_bad, "pkg/cls_tpl.py", repo_root=ws)
    assert any("extra" in d and "KeyError" in d for d in d_cls_bad), d_cls_bad

    # Subclass `self.TPL.format(x=1)` missing `extra` IS caught
    c_sub_bad = c_cls_ok + "\nclass SubA(A):\n    def sub_r(self):\n        return self.TPL.format(x=1)\n"
    (ws / "pkg" / "cls_tpl.py").write_text(c_sub_bad, encoding="utf-8")
    d_sub_bad = contracts_mod._check_api_and_template_contracts(b_cls_ok, c_sub_bad, "pkg/cls_tpl.py", repo_root=ws)
    assert any("extra" in d and "KeyError" in d for d in d_sub_bad), d_sub_bad

    # Module constant `TPL` ignores `B.TPL.format(x=1)` and `B`'s own class-body `TPL.format(x=1)`
    b_mod_tpl = (
        'TPL = "m {x}"\n'
        "class B:\n"
        '    TPL = "b {x}"\n'
        '    C = TPL.format(x=1)\n'
        "    def r(self):\n"
        '        return self.TPL.format(x=1)\n'
        "def ok():\n"
        '    _ = B.TPL.format(x=1)\n'
        '    return TPL.format(x=1, extra=2)\n'
    )
    c_mod_tpl = b_mod_tpl.replace('TPL = "m {x}"', 'TPL = "m {x} {extra}"')
    (ws / "pkg" / "mod_tpl.py").write_text(c_mod_tpl, encoding="utf-8")
    assert contracts_mod._check_api_and_template_contracts(b_mod_tpl, c_mod_tpl, "pkg/mod_tpl.py", repo_root=ws) == []

    # L3-C: `@overload def f(x: int)` + `def f(*args, **kwargs)` -> `def f(**kwargs)` IS caught
    ov_pos_kw_base = (
        "from typing import overload\n"
        "@overload\n"
        "def f(x: int) -> int: ...\n"
        "def f(*args, **kwargs):\n"
        "    return 1\n"
    )
    ov_pos_kw_cur = ov_pos_kw_base.replace("def f(*args, **kwargs):", "def f(**kwargs):")
    d_ov_pk = contracts_mod._check_api_and_template_contracts(ov_pos_kw_base, ov_pos_kw_cur, "ov_pk.py")
    assert any("@overload" in d and "x" in d for d in d_ov_pk), d_ov_pk


def test_r03_symtable_pep695_lazy_typealias_and_nospace_wildcard_import(tmp_path: Path) -> None:
    # L3-D (part 1): PEP 695 lazy `type MyAlias = thing.T` under `if TYPE_CHECKING:` returns {}
    if sys.version_info >= (3, 12):
        ta_src = (
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n"
            "    import thing\n\n"
            "type MyAlias = thing.T\n"
        )
        assert symtable_checks_mod._unresolved_globals_with_scope_lines(ta_src, "ta.py") == {}

    # L3-D (part 2): `from .helper import*` (no whitespace before `*`) detected uniformly
    assert symtable_checks_mod._WILDCARD_IMP_STR_RE.search("from .helper import*") is not None
    assert jit_playbook_mod._WILDCARD_IMP_BYTES_RE.search(b"from .helper import*") is not None

    ws = tmp_path / "repo_r03_wild"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "helper.py").write_text("KEEP = 1\nDROP_ME = 2\n", encoding="utf-8")
    (ws / "pkg" / "use_wild.py").write_text(
        "from .helper import*\n\ndef run():\n    return KEEP + DROP_ME\n",
        encoding="utf-8",
    )
    ast_cache._UNDEF_GLOBALS_CACHE.clear()
    ast_cache._JIT_FILE_SUMMARY_CACHE.clear()
    pb_ok = jit_playbook_mod.extract_jit_ast_playbook(ws, ["pkg/use_wild.py:1-4"])
    assert not any("DROP_ME" in g for g in pb_ok.get("jit_ast_guards", []))

    (ws / "pkg" / "helper.py").write_text("KEEP = 1\n", encoding="utf-8")
    pb_bad = jit_playbook_mod.extract_jit_ast_playbook(ws, ["pkg/use_wild.py:1-4"])
    assert any("DROP_ME" in g for g in pb_bad.get("jit_ast_guards", [])), pb_bad


def test_r03_baseline_symlink_interrupt_mixed_outcomes_and_missing_pytest(
    tmp_path: Path, monkeypatch
) -> None:
    ws = tmp_path / "repo_r03_base"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    _init_git_repo(ws)

    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "target.py").write_text("VAL = 1\n", encoding="utf-8")
    (ws / "pkg" / "link_mod.py").symlink_to("target.py")
    (ws / "pkg" / "m.py").write_text("X = 1\n", encoding="utf-8")
    (ws / "tests" / "test_mix.py").write_text(
        "import pytest\n"
        "from pkg.m import X\n\n"
        "def test_pass():\n"
        "    assert X == 1\n\n"
        "@pytest.mark.skip(reason='skip at baseline')\n"
        "def test_skip():\n"
        "    assert True\n",
        encoding="utf-8",
    )
    _commit_all(ws)

    # L3-E: Replace baseline symlink with regular file holding uncommitted edits, then inject KeyboardInterrupt in os.symlink
    link_p = ws / "pkg" / "link_mod.py"
    link_p.unlink()
    link_p.write_text("UNCOMMITTED_EDIT = 999\n", encoding="utf-8")
    (ws / "pkg" / "m.py").write_text("X = 2\n", encoding="utf-8")

    orig_symlink = os.symlink

    def _interrupt_symlink(src, dst, *args, **kwargs):
        raise KeyboardInterrupt("simulated ctrl-c during symlink swap")

    monkeypatch.setattr(os, "symlink", _interrupt_symlink)
    with pytest.raises(KeyboardInterrupt):
        baseline_mod._snapshot_and_swap_to_baseline(
            ws, "_swegemma_baseline", ["pkg/m.py", "pkg/link_mod.py"], []
        )
    monkeypatch.setattr(os, "symlink", orig_symlink)
    # Regular file with uncommitted edits AND earlier swapped file `pkg/m.py` MUST both be restored intact!
    assert not link_p.is_symlink()
    assert link_p.read_text(encoding="utf-8") == "UNCOMMITTED_EDIT = 999\n"
    assert (ws / "pkg" / "m.py").read_text(encoding="utf-8") == "X = 2\n"
    assert not list((ws / "pkg").glob(".symwal_lnk_*"))

    pt_env = {**os.environ, "PYTHONPATH": str(ws)}
    pt_cache = str(tmp_path / "pt_cache_r03")

    # L3-F (part 1): Real pytest with 1 passing + 1 skipped test confirms ONLY the passing test and marks inconclusive=True
    regs_real, inc_real = _find_baseline_regression_nodes_detailed(
        ws,
        "_swegemma_baseline",
        ["pkg/m.py"],
        [],
        ["tests/test_mix.py::test_pass", "tests/test_mix.py::test_skip"],
        pt_env,
        pt_cache,
        clean_scratch=False,
    )
    assert regs_real == ["tests/test_mix.py::test_pass"]
    assert inc_real is True

    # L3-F (part 2): Mocked compact mixed outcomes (`1 passed, 1 skipped` and `1 failed, 1 skipped`) return `([], True)`
    orig_run = subprocess.run

    def _mock_compact_pass_skip(cmd, *args, **kwargs):
        if isinstance(cmd, list) and "pytest" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="1 passed, 1 skipped in 0.01s\n", stderr="")
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _mock_compact_pass_skip)
    assert _find_baseline_regression_nodes_detailed(
        ws,
        "_swegemma_baseline",
        ["pkg/m.py"],
        [],
        ["tests/test_mix.py::test_pass", "tests/test_mix.py::test_skip"],
        pt_env,
        pt_cache,
        clean_scratch=False,
    ) == ([], True)

    def _mock_compact_fail_skip(cmd, *args, **kwargs):
        if isinstance(cmd, list) and "pytest" in cmd:
            return subprocess.CompletedProcess(
                cmd, 1, stdout="FAILED tests/test_mix.py::test_a\n1 failed, 1 skipped in 0.01s\n", stderr=""
            )
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _mock_compact_fail_skip)
    assert _find_baseline_regression_nodes_detailed(
        ws,
        "_swegemma_baseline",
        ["pkg/m.py"],
        [],
        ["tests/test_mix.py::test_a", "tests/test_mix.py::test_skip"],
        pt_env,
        pt_cache,
        clean_scratch=False,
    ) == ([], True)

    # L3-G: Missing pytest (`returncode=1`, `"No module named pytest"`) returns `"inconclusive"` (and `([], True)`)
    def _mock_no_pytest(cmd, *args, **kwargs):
        if isinstance(cmd, list) and "pytest" in cmd:
            return subprocess.CompletedProcess(
                cmd, 1, stdout="", stderr="/usr/bin/python: No module named pytest\n"
            )
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _mock_no_pytest)
    assert (
        _did_pytest_pass_at_baseline_detailed(
            ws,
            "_swegemma_baseline",
            ["pkg/m.py"],
            [],
            ["tests/test_mix.py::test_pass"],
            pt_env,
            pt_cache,
            clean_scratch=False,
        )
        == "inconclusive"
    )
    assert _find_baseline_regression_nodes_detailed(
        ws,
        "_swegemma_baseline",
        ["pkg/m.py"],
        [],
        ["tests/test_mix.py::test_pass"],
        pt_env,
        pt_cache,
        clean_scratch=False,
    ) == ([], True)


# ---------------------------------------------------------------------------
# Dual-Audit R04 Lens 3 P1 regression tests (L3-1 .. L3-4)
# ---------------------------------------------------------------------------


def test_r04_l3_1_restore_worktree_snapshot_interrupt_restores_all_entries(
    tmp_path: Path, monkeypatch
) -> None:
    ws = tmp_path / "repo_r04_l3_1"
    (ws / "pkg").mkdir(parents=True)
    _init_git_repo(ws)

    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "target.py").write_text("VAL = 1\n", encoding="utf-8")
    (ws / "pkg" / "link_mod.py").write_text("BASE_LINK = 1\n", encoding="utf-8")
    (ws / "pkg" / "reg_mod.py").write_text("REG = 1\n", encoding="utf-8")
    _commit_all(ws)

    # Uncommitted symlink + edited regular file
    link_p = ws / "pkg" / "link_mod.py"
    link_p.unlink()
    link_p.symlink_to("target.py")
    reg_p = ws / "pkg" / "reg_mod.py"
    reg_p.write_text("REG = 999\n", encoding="utf-8")

    ok, root_resolved, saved_entries, deleted_touched, swapped_state = (
        baseline_mod._snapshot_and_swap_to_baseline(
            ws, "_swegemma_baseline", ["pkg/link_mod.py", "pkg/reg_mod.py"], []
        )
    )
    assert ok is True
    assert not link_p.is_symlink()
    assert reg_p.read_text(encoding="utf-8") == "REG = 1\n"

    # Inject KeyboardInterrupt on the FIRST os.symlink call inside _restore_worktree_snapshot
    orig_symlink = os.symlink
    calls = 0

    def _interrupt_first_symlink(src, dst, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise KeyboardInterrupt("simulated ctrl-c during symlink restore")
        return orig_symlink(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "symlink", _interrupt_first_symlink)
    with pytest.raises(KeyboardInterrupt):
        baseline_mod._restore_worktree_snapshot(
            root_resolved, saved_entries, deleted_touched, swapped_state
        )

    assert calls == 2
    assert link_p.is_symlink()
    assert os.readlink(link_p) == "target.py"
    assert reg_p.read_text(encoding="utf-8") == "REG = 999\n"
    assert not list((ws / "pkg").glob(".symwal_lnk_*"))


def test_r04_l3_2_format_call_sites_subclass_ctor_and_override(tmp_path: Path) -> None:
    ws = tmp_path / "repo_r04_l3_2"
    (ws / "pkg").mkdir(parents=True)

    base_tpl = (
        "class A:\n"
        '    TPL = "a {x}"\n\n'
        "class B(A):\n"
        "    pass\n\n"
        "class Sub(A):\n"
        '    TPL = "sub {x}"\n'
        "    def render_sub(self):\n"
        "        return self.TPL.format(x=1)\n\n"
        "class C:\n"
        '    TPL = "c {x}"\n'
    )
    cur_override_only = (
        base_tpl.replace('TPL = "a {x}"', 'TPL = "a {x} {extra}"')
        + "\ndef ok_callers():\n"
        "    _ = Sub.TPL.format(x=1)\n"
        "    _ = Sub().TPL.format(x=1)\n"
        "    _ = C.TPL.format(x=1)\n"
        "    return A.TPL.format(x=1, extra=2)\n"
    )
    (ws / "pkg" / "m.py").write_text(cur_override_only, encoding="utf-8")
    assert (
        contracts_mod._check_api_and_template_contracts(
            base_tpl, cur_override_only, "pkg/m.py", repo_root=ws
        )
        == []
    )

    # Subclass B.TPL.format(x=1) inherits A.TPL -> catches missing `extra`
    cur_sub_cls = cur_override_only + "\ndef bad_b():\n    return B.TPL.format(x=1)\n"
    (ws / "pkg" / "m.py").write_text(cur_sub_cls, encoding="utf-8")
    d_b = contracts_mod._check_api_and_template_contracts(
        base_tpl, cur_sub_cls, "pkg/m.py", repo_root=ws
    )
    assert any("extra" in d and "KeyError" in d for d in d_b), d_b

    # Constructor A().TPL.format(x=1), B().TPL.format(x=1), and mod.A().TPL.format(x=1) -> catch missing `extra`
    for snippet in (
        "def bad_ctor_a():\n    return A().TPL.format(x=1)\n",
        "def bad_ctor_b():\n    return B().TPL.format(x=1)\n",
        "def bad_ctor_mod(mod):\n    return mod.A().TPL.format(x=1)\n",
    ):
        cur_ctor = cur_override_only + "\n" + snippet
        (ws / "pkg" / "m.py").write_text(cur_ctor, encoding="utf-8")
        d_c = contracts_mod._check_api_and_template_contracts(
            base_tpl, cur_ctor, "pkg/m.py", repo_root=ws
        )
        assert any("extra" in d and "KeyError" in d for d in d_c), (snippet, d_c)


def test_r04_l3_3_format_semicolon_fspec_with_dropped_unrelated_braces() -> None:
    # Removing an unrelated `{{report}}` must NOT reject valid `{when:%Y;%m}`
    assert (
        contracts_mod._check_api_and_template_contracts(
            'FMT = "{{report}} {when:%Y;%m}"\n',
            'FMT = "{when:%Y;%m}"\n',
            "pkg/dt.py",
        )
        == []
    )
    # Removing wrapping `{{...}}` around `{dt:...}` while adding `; %H:%M` must return []
    assert (
        contracts_mod._check_api_and_template_contracts(
            'DATE_FMT = "{{{dt:%Y-%m-%d}}}"\n',
            'DATE_FMT = "{dt:%Y-%m-%d; %H:%M}"\n',
            "pkg/dt.py",
        )
        == []
    )
    # Plain datetime format spec addition still returns []
    assert (
        contracts_mod._check_api_and_template_contracts(
            'TPL = "{when:%Y}"\n',
            'TPL = "{when:%Y;%m}"\n',
            "pkg/dt.py",
        )
        == []
    )
    # Stripped CSS literal block `{{color: red;}}` -> `{color: red;}` is STILL flagged
    d_css = contracts_mod._check_api_and_template_contracts(
        'CSS = "body {{color: red;}} {title}"\n',
        'CSS = "body {color: red;} {title}"\n',
        "pkg/css.py",
    )
    assert any("unescaped" in d for d in d_css), d_css


def test_r04_l3_4_overload_positional_and_keyword_calling_convention() -> None:
    # 1. `(*args, **kwargs) -> (*, x=None)` drops positional calling convention for `ov(x: int)` -> flagged
    base_kwonly = (
        "from typing import overload\n"
        "@overload\n"
        "def f(x: int) -> int: ...\n"
        "def f(*args, **kwargs):\n"
        "    return 1\n"
    )
    cur_kwonly = base_kwonly.replace("def f(*args, **kwargs):", "def f(*, x=None):")
    d_kwonly = contracts_mod._check_api_and_template_contracts(base_kwonly, cur_kwonly, "ov_kw.py")
    assert any("@overload" in d and "x" in d for d in d_kwonly), d_kwonly

    # 2. `(value=None, /, *args, **kw) -> (value=None, /, **kw)` still accepts both `f(1)` and `f(x=1)` -> []
    base_posonly_opt = (
        "from typing import overload\n"
        "@overload\n"
        "def f(x: int) -> int: ...\n"
        "def f(value=None, /, *args, **kw):\n"
        "    return 1\n"
    )
    cur_posonly_opt = base_posonly_opt.replace(
        "def f(value=None, /, *args, **kw):", "def f(value=None, /, **kw):"
    )
    assert (
        contracts_mod._check_api_and_template_contracts(
            base_posonly_opt, cur_posonly_opt, "ov_po.py"
        )
        == []
    )

    # 3. `ov(x: int, /)` + `(*args, **kwargs) -> (**kwargs)` drops positional calling convention -> flagged
    base_po_ov = (
        "from typing import overload\n"
        "@overload\n"
        "def f(x: int, /) -> int: ...\n"
        "def f(*args, **kwargs):\n"
        "    return 1\n"
    )
    cur_po_ov = base_po_ov.replace("def f(*args, **kwargs):", "def f(**kwargs):")
    d_po_ov = contracts_mod._check_api_and_template_contracts(base_po_ov, cur_po_ov, "ov_po2.py")
    assert any("@overload" in d and "x" in d for d in d_po_ov), d_po_ov


# ---------------------------------------------------------------------------
# Dual-Audit R05 Lens 3 P1 regression tests (L3-1 .. L3-4)
# ---------------------------------------------------------------------------


def test_r05_l3_1_restore_worktree_snapshot_loop_header_interrupt(tmp_path: Path) -> None:
    import linecache

    ws = tmp_path / "repo_r05_l3_1"
    (ws / "pkg").mkdir(parents=True)
    _init_git_repo(ws)

    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    for idx in (1, 2, 3):
        (ws / "pkg" / f"f{idx}.py").write_text(f"VAL = {idx}\n", encoding="utf-8")
    _commit_all(ws)

    for idx in (1, 2, 3):
        (ws / "pkg" / f"f{idx}.py").write_text(f"VAL = {idx * 100}\n", encoding="utf-8")

    ok, root_resolved, saved_entries, deleted_touched, swapped_state = (
        baseline_mod._snapshot_and_swap_to_baseline(
            ws, "_swegemma_baseline", ["pkg/f1.py", "pkg/f2.py", "pkg/f3.py"], []
        )
    )
    assert ok is True
    for idx in (1, 2, 3):
        assert (ws / "pkg" / f"f{idx}.py").read_text(encoding="utf-8") == f"VAL = {idx}\n"

    fired = False

    def _trace(frame, event, _arg):
        nonlocal fired
        if (
            not fired
            and event == "line"
            and frame.f_code.co_name in {"_restore_worktree_snapshot", "_restore_worktree_snapshot_inner"}
            and frame.f_locals.get("idx") == 1
        ):
            src_line = linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip()
            if src_line.startswith("while idx < len(items):"):
                fired = True
                raise KeyboardInterrupt("loop-header interrupt after file 1")
        return _trace

    old_trace = sys.gettrace()
    sys.settrace(_trace)
    try:
        with pytest.raises(KeyboardInterrupt, match="loop-header interrupt"):
            baseline_mod._restore_worktree_snapshot(
                root_resolved, saved_entries, deleted_touched, swapped_state
            )
    finally:
        sys.settrace(old_trace)

    assert fired is True
    for idx in (1, 2, 3):
        assert (ws / "pkg" / f"f{idx}.py").read_text(encoding="utf-8") == f"VAL = {idx * 100}\n"


def test_r05_l3_2_overload_positional_and_keyword_slot_collision() -> None:
    # 1. `ov(value: int, /, *, scale: int = 1)` with `(*args, **kwargs) -> (scale=1)` collides at slot 0 -> flags `'scale'`
    base_scale = (
        "from typing import overload\n"
        "@overload\n"
        "def f(value: int, /, *, scale: int = 1) -> int: ...\n"
        "def f(*args, **kwargs):\n"
        "    return 1\n"
    )
    cur_scale = base_scale.replace("def f(*args, **kwargs):", "def f(scale=1):")
    d_scale = contracts_mod._check_api_and_template_contracts(base_scale, cur_scale, "ov_scale.py")
    assert any("@overload" in d and "scale" in d for d in d_scale), d_scale

    # 2. `ov(x: int)` with `(value=None, /, *args, **kw) -> (value=None, /, **kw)` still returns []
    base_po_kw = (
        "from typing import overload\n"
        "@overload\n"
        "def f(x: int) -> int: ...\n"
        "def f(value=None, /, *args, **kw):\n"
        "    return 1\n"
    )
    cur_po_kw = base_po_kw.replace("def f(value=None, /, *args, **kw):", "def f(value=None, /, **kw):")
    assert contracts_mod._check_api_and_template_contracts(base_po_kw, cur_po_kw, "ov_pokw.py") == []

    # 3. `ov(a: int, b: int)` with `(a=1, b=2) -> (b=1, a=2)` collides on `f(1, b=2)` -> flags `'b'`
    base_swap = (
        "from typing import overload\n"
        "@overload\n"
        "def f(a: int, b: int) -> int: ...\n"
        "def f(a=1, b=2):\n"
        "    return a + b\n"
    )
    cur_swap = base_swap.replace("def f(a=1, b=2):", "def f(b=1, a=2):")
    d_swap = contracts_mod._check_api_and_template_contracts(base_swap, cur_swap, "ov_swap.py")
    assert any("@overload" in d and "'b'" in d for d in d_swap), d_swap


def test_r05_l3_3_annotation_only_annassign_does_not_override_template(tmp_path: Path) -> None:
    ws = tmp_path / "repo_r05_l3_3"
    (ws / "pkg").mkdir(parents=True)

    base_tpl = (
        "class A:\n"
        '    TPL = "a {x}"\n\n'
        "class B(A):\n"
        "    TPL: str\n\n"
        "class Mid(A):\n"
        "    TPL: str\n\n"
        "class Leaf(Mid):\n"
        "    pass\n\n"
        "class Assigned(A):\n"
        '    TPL: str = "{x}"\n'
        "    def render_assigned(self):\n"
        "        return self.TPL.format(x=1)\n"
    )
    cur_base = (
        base_tpl.replace('TPL = "a {x}"', 'TPL = "a {x} {extra}"')
        + "\ndef ok_callers():\n"
        "    _ = Assigned.TPL.format(x=1)\n"
        "    return A.TPL.format(x=1, extra=2)\n"
    )
    (ws / "pkg" / "m.py").write_text(cur_base, encoding="utf-8")
    # Assigned `TPL: str = "{x}"` overrides A.TPL -> no warning
    assert (
        contracts_mod._check_api_and_template_contracts(
            base_tpl, cur_base, "pkg/m.py", repo_root=ws
        )
        == []
    )

    # Annotation-only `class B(A): TPL: str` and intermediate `Mid(A): TPL: str` still inherit A.TPL!
    for snippet in (
        "def bad_b_cls():\n    return B.TPL.format(x=1)\n",
        "class BSub(B):\n    def render(self):\n        return self.TPL.format(x=1)\n",
        "def bad_leaf():\n    return Leaf.TPL.format(x=1)\n",
    ):
        cur_bad = cur_base + "\n" + snippet
        (ws / "pkg" / "m.py").write_text(cur_bad, encoding="utf-8")
        diags = contracts_mod._check_api_and_template_contracts(
            base_tpl, cur_bad, "pkg/m.py", repo_root=ws
        )
        assert any("extra" in d and "KeyError" in d for d in diags), (snippet, diags)


def test_r05_l3_4_jit_playbook_colon_and_surrogate_filenames(tmp_path: Path) -> None:
    import types

    from symwal.text import sqlite_safe_text

    ws = tmp_path / "repo_r05_l3_4"
    ws.mkdir(parents=True)
    (ws / "a.py").write_text("OK = 1\n", encoding="utf-8")
    colon_p = ws / "a.py:b.py"
    colon_p.write_text("def run():\n    return MISSING_COLON_SYM\n", encoding="utf-8")

    fake_mod = types.SimpleNamespace(extract_jit_ast_playbook=jit_playbook_mod.extract_jit_ast_playbook)
    ast_cache._install_sw_core_ast_caches(fake_mod)
    ast_cache._JIT_PLAYBOOK_CACHE.clear()
    ast_cache._JIT_FILE_SUMMARY_CACHE.clear()

    pb1 = fake_mod.extract_jit_ast_playbook(ws, ["a.py:b.py:1-2"])
    guards1 = pb1.get("jit_ast_guards") or []
    assert any("MISSING_COLON_SYM" in g for g in guards1), pb1

    # Editing `a.py:b.py` must invalidate the wrapped cache and reflect the updated source
    colon_p.write_text("def run():\n    return MISSING_COLON_SYM_V2\n", encoding="utf-8")
    pb2 = fake_mod.extract_jit_ast_playbook(ws, ["a.py:b.py:1-2"])
    guards2 = pb2.get("jit_ast_guards") or []
    assert any("MISSING_COLON_SYM_V2" in g for g in guards2), pb2
    assert not any("MISSING_COLON_SYM@" in g for g in guards2), pb2

    # Canonical `_SURR_PREFIX`-encoded non-UTF-8 path also resolves cleanly
    surr_name = os.fsdecode(b"surr_\xff.py")
    (ws / surr_name).write_text("def f():\n    return MISSING_SURR_SYM\n", encoding="utf-8")
    surr_key = sqlite_safe_text(surr_name)
    pb_surr = fake_mod.extract_jit_ast_playbook(ws, [f"{surr_key}:1-2"])
    guards_surr = pb_surr.get("jit_ast_guards") or []
    assert any("MISSING_SURR_SYM" in g for g in guards_surr), pb_surr


# ---------------------------------------------------------------------------
# Dual-Audit R06 Lens 3 P1 regression tests (L3-1 .. L3-2)
# ---------------------------------------------------------------------------


def test_r06_l3_1_restore_worktree_snapshot_survives_sigint_during_init_and_replays_custom_handler(
    tmp_path: Path, monkeypatch
) -> None:
    import linecache

    ws = tmp_path / "repo_r06_l3_1"
    (ws / "pkg").mkdir(parents=True)
    _init_git_repo(ws)

    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    for idx in (1, 2, 3):
        (ws / "pkg" / f"f{idx}.py").write_text(f"VAL = {idx}\n", encoding="utf-8")
    _commit_all(ws)

    for idx in (1, 2, 3):
        (ws / "pkg" / f"f{idx}.py").write_text(f"VAL = {idx * 100}\n", encoding="utf-8")

    # Part 1: Inject SIGINT during `signal.getsignal` / handler installation via `sys.settrace`
    ok, root_resolved, saved_entries, deleted_touched, swapped_state = (
        baseline_mod._snapshot_and_swap_to_baseline(
            ws, "_swegemma_baseline", ["pkg/f1.py", "pkg/f2.py", "pkg/f3.py"], []
        )
    )
    assert ok is True
    for idx in (1, 2, 3):
        assert (ws / "pkg" / f"f{idx}.py").read_text(encoding="utf-8") == f"VAL = {idx}\n"

    orig_handler = signal.getsignal(signal.SIGINT)
    fired = False

    def _trace_init(frame, event, _arg):
        nonlocal fired
        if (
            not fired
            and event == "line"
            and frame.f_code.co_name in {"_restore_worktree_snapshot", "_restore_worktree_snapshot_inner"}
        ):
            src_line = linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip()
            if "signal.getsignal(signal.SIGINT)" in src_line:
                fired = True
                signal.raise_signal(signal.SIGINT)
        return _trace_init

    signal.signal(signal.SIGINT, signal.default_int_handler)
    old_trace = sys.gettrace()
    try:
        sys.settrace(_trace_init)
        try:
            with pytest.raises(KeyboardInterrupt):
                baseline_mod._restore_worktree_snapshot(
                    root_resolved, saved_entries, deleted_touched, swapped_state
                )
        finally:
            sys.settrace(old_trace)
        assert fired is True
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
        for idx in (1, 2, 3):
            assert (ws / "pkg" / f"f{idx}.py").read_text(encoding="utf-8") == f"VAL = {idx * 100}\n"

        # Part 2: Custom callable SIGINT handler that records calls and returns normally
        ok2, root_resolved2, saved_entries2, deleted_touched2, swapped_state2 = (
            baseline_mod._snapshot_and_swap_to_baseline(
                ws, "_swegemma_baseline", ["pkg/f1.py", "pkg/f2.py", "pkg/f3.py"], []
            )
        )
        assert ok2 is True
        for idx in (1, 2, 3):
            assert (ws / "pkg" / f"f{idx}.py").read_text(encoding="utf-8") == f"VAL = {idx}\n"

        custom_calls: list[tuple[int, object]] = []

        def _custom_sigint(signum: int, frame: object) -> None:
            custom_calls.append((signum, frame))

        signal.signal(signal.SIGINT, _custom_sigint)
        orig_atomic_write = baseline_mod._atomic_write_bytes
        injected = False

        def _write_with_mid_sigint(path: Path, data: bytes, mode: int | None = None) -> None:
            nonlocal injected
            if not injected:
                injected = True
                signal.raise_signal(signal.SIGINT)
            orig_atomic_write(path, data, mode=mode)

        monkeypatch.setattr(baseline_mod, "_atomic_write_bytes", _write_with_mid_sigint)
        # Must NOT raise a spurious KeyboardInterrupt; custom handler runs once and returns normally
        baseline_mod._restore_worktree_snapshot(
            root_resolved2, saved_entries2, deleted_touched2, swapped_state2
        )
        assert injected is True
        assert len(custom_calls) == 1
        assert custom_calls[0][0] == signal.SIGINT
        assert signal.getsignal(signal.SIGINT) is _custom_sigint
        for idx in (1, 2, 3):
            assert (ws / "pkg" / f"f{idx}.py").read_text(encoding="utf-8") == f"VAL = {idx * 100}\n"
    finally:
        signal.signal(signal.SIGINT, orig_handler)


def test_r06_l3_2_overload_vararg_and_varkwarg_slot_collisions() -> None:
    # 1. `@overload def f(*args: int, scale: int = 1)`
    base_vararg = (
        "from typing import overload\n"
        "@overload\n"
        "def f(*args: int, scale: int = 1) -> int: ...\n"
        "def f(*args, **kwargs):\n"
        "    return 1\n"
    )
    # `(*args, **kwargs)` -> `(scale=1, *args)` collides when `f(1, scale=2)` is called -> flagged
    cur_scale_slot = base_vararg.replace("def f(*args, **kwargs):", "def f(scale=1, *args):")
    d_scale_slot = contracts_mod._check_api_and_template_contracts(
        base_vararg, cur_scale_slot, "ov_vararg1.py"
    )
    assert any("@overload" in d and "scale" in d for d in d_scale_slot), d_scale_slot

    # `(*args, **kwargs)` -> `(x=0, scale=1, *args)` also collides on `scale` -> flagged
    cur_x_scale = base_vararg.replace("def f(*args, **kwargs):", "def f(x=0, scale=1, *args):")
    d_x_scale = contracts_mod._check_api_and_template_contracts(
        base_vararg, cur_x_scale, "ov_vararg2.py"
    )
    assert any("@overload" in d and "scale" in d for d in d_x_scale), d_x_scale

    # `(*args, **kwargs)` -> `(*args, scale=1)` keeps `scale` keyword-only -> clean
    cur_kwonly_ok = base_vararg.replace("def f(*args, **kwargs):", "def f(*args, scale=1):")
    assert (
        contracts_mod._check_api_and_template_contracts(
            base_vararg, cur_kwonly_ok, "ov_vararg_ok1.py"
        )
        == []
    )

    # `(*args, **kwargs)` -> `(scale=1, /, *args, **kwargs)` accepts `scale` via `**kwargs` -> clean
    cur_posonly_ok = base_vararg.replace(
        "def f(*args, **kwargs):", "def f(scale=1, /, *args, **kwargs):"
    )
    assert (
        contracts_mod._check_api_and_template_contracts(
            base_vararg, cur_posonly_ok, "ov_vararg_ok2.py"
        )
        == []
    )

    # 2. `@overload def f(a: int, /, **kwargs: int)`
    base_varkw = (
        "from typing import overload\n"
        "@overload\n"
        "def f(a: int, /, **kwargs: int) -> int: ...\n"
        "def f(a, /, **kwargs):\n"
        "    return 1\n"
    )
    # `(a, /, **kwargs)` -> `(a, **kwargs)` collides on `f(1, a=2)` -> flagged
    cur_varkw_bad = base_varkw.replace("def f(a, /, **kwargs):", "def f(a, **kwargs):")
    d_varkw_bad = contracts_mod._check_api_and_template_contracts(
        base_varkw, cur_varkw_bad, "ov_varkw_bad.py"
    )
    assert any("@overload" in d and "'a'" in d for d in d_varkw_bad), d_varkw_bad

    # `(a, /, *args, **kwargs)` -> `(a, /, **kwargs)` keeps `a` positional-only -> clean
    base_varkw_po = (
        "from typing import overload\n"
        "@overload\n"
        "def f(a: int, /, **kwargs: int) -> int: ...\n"
        "def f(a, /, *args, **kwargs):\n"
        "    return 1\n"
    )
    cur_varkw_po = base_varkw_po.replace("def f(a, /, *args, **kwargs):", "def f(a, /, **kwargs):")
    assert (
        contracts_mod._check_api_and_template_contracts(
            base_varkw_po, cur_varkw_po, "ov_varkw_ok1.py"
        )
        == []
    )

    # `(a, /, **kwargs)` -> `(*args, a=None, **kwargs)` has no positional slot collision -> clean
    cur_varkw_star = base_varkw.replace("def f(a, /, **kwargs):", "def f(*args, a=None, **kwargs):")
    assert (
        contracts_mod._check_api_and_template_contracts(
            base_varkw, cur_varkw_star, "ov_varkw_ok2.py"
        )
        == []
    )

    # `@overload def f(a: int, **kwargs)` + `def f(*args, a, **kwargs)` -> `def f(a, **kwargs)` (`a` is named kw in overload) -> clean
    base_named_kw = (
        "from typing import overload\n"
        "@overload\n"
        "def f(a: int, **kwargs: int) -> int: ...\n"
        "def f(*args, a, **kwargs):\n"
        "    return 1\n"
    )
    cur_named_kw = base_named_kw.replace("def f(*args, a, **kwargs):", "def f(a, **kwargs):")
    assert (
        contracts_mod._check_api_and_template_contracts(
            base_named_kw, cur_named_kw, "ov_varkw_ok3.py"
        )
        == []
    )

    # `@overload def f(**kwargs)` + `def f(*, a=None, **kwargs)` -> `def f(a=None, **kwargs)` (0 positional args in overload) -> clean
    base_kw_only_ov = (
        "from typing import overload\n"
        "@overload\n"
        "def f(**kwargs: int) -> int: ...\n"
        "def f(*, a=None, **kwargs):\n"
        "    return 1\n"
    )
    cur_kw_only_ov = base_kw_only_ov.replace("def f(*, a=None, **kwargs):", "def f(a=None, **kwargs):")
    assert (
        contracts_mod._check_api_and_template_contracts(
            base_kw_only_ov, cur_kw_only_ov, "ov_varkw_ok4.py"
        )
        == []
    )


# ---------------------------------------------------------------------------
# Dual-Audit R07 Lens 3 P1 regression tests (L3-1)
# ---------------------------------------------------------------------------


def test_r07_l3_1_restore_worktree_snapshot_survives_sigint_on_every_preamble_line(
    tmp_path: Path,
) -> None:
    import inspect
    import linecache

    # Verify `_restore_worktree_snapshot` has zero preamble statements before its outer `try:`
    fn_tree = ast.parse(inspect.getsource(baseline_mod._restore_worktree_snapshot))
    fn_def = fn_tree.body[0]
    assert isinstance(fn_def, ast.FunctionDef)
    non_doc_stmts = [
        stmt
        for stmt in fn_def.body
        if not (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        )
    ]
    assert non_doc_stmts and isinstance(non_doc_stmts[0], ast.Try)

    ws = tmp_path / "repo_r07_l3_1"
    (ws / "pkg").mkdir(parents=True)
    _init_git_repo(ws)

    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    for idx in (1, 2, 3):
        (ws / "pkg" / f"f{idx}.py").write_text(f"VAL = {idx}\n", encoding="utf-8")
    _commit_all(ws)

    for idx in (1, 2, 3):
        (ws / "pkg" / f"f{idx}.py").write_text(f"VAL = {idx * 100}\n", encoding="utf-8")

    ok, root_resolved, saved_entries, deleted_touched, swapped_state = (
        baseline_mod._snapshot_and_swap_to_baseline(
            ws, "_swegemma_baseline", ["pkg/f1.py", "pkg/f2.py", "pkg/f3.py"], []
        )
    )
    assert ok is True

    target_fns = {"_restore_worktree_snapshot", "_restore_worktree_snapshot_inner"}
    orig_handler = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    old_trace = sys.gettrace()
    try:
        # 1. Discover every executed line from function entry through the restore loop
        seen_lines: list[tuple[str, int, str]] = []
        seen_set: set[tuple[str, int]] = set()

        def _discover(frame, event, _arg):
            if event == "line" and frame.f_code.co_name in target_fns:
                key = (frame.f_code.co_name, frame.f_lineno)
                if key not in seen_set:
                    seen_set.add(key)
                    src = linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip()
                    seen_lines.append((frame.f_code.co_name, frame.f_lineno, src))
            return _discover

        sys.settrace(_discover)
        try:
            baseline_mod._restore_worktree_snapshot(
                root_resolved, saved_entries, deleted_touched, swapped_state
            )
        finally:
            sys.settrace(old_trace)

        assert seen_lines[0][0] == "_restore_worktree_snapshot"
        # Python 3.12+ emits a debugger-only `NOP` line event for the outer `try:` keyword
        # before the exception table starts (it performs no work and never checks signals);
        # every other line in `_restore_worktree_snapshot` and EVERY line (including preamble
        # and inner `try:` lines) of `_restore_worktree_snapshot_inner` must survive SIGINT.
        inject_targets = [
            entry
            for idx_line, entry in enumerate(seen_lines)
            if not (idx_line == 0 and entry[0] == "_restore_worktree_snapshot" and entry[2] == "try:")
        ]

        assert any(fn == "_restore_worktree_snapshot" for fn, _, _ in inject_targets)
        assert any(fn == "_restore_worktree_snapshot_inner" for fn, _, _ in inject_targets)
        assert any("restore_errors:" in src for _, _, src in inject_targets)
        assert any("while not done:" in src for _, _, src in inject_targets)
        assert any("while idx < len(items):" in src for _, _, src in inject_targets)
        assert len(inject_targets) >= 20

        # 2. Inject a real SIGINT on every single discovered line and verify full restoration
        for target_fn, target_lineno, target_src in inject_targets:
            for idx in (1, 2, 3):
                (ws / "pkg" / f"f{idx}.py").write_text(f"VAL = {idx}\n", encoding="utf-8")

            fired = False

            def _inject(frame, event, _arg, _fn=target_fn, _ln=target_lineno):
                nonlocal fired
                if (
                    not fired
                    and event == "line"
                    and frame.f_code.co_name == _fn
                    and frame.f_lineno == _ln
                ):
                    fired = True
                    signal.raise_signal(signal.SIGINT)
                return _inject

            sys.settrace(_inject)
            try:
                with pytest.raises(KeyboardInterrupt):
                    baseline_mod._restore_worktree_snapshot(
                        root_resolved, saved_entries, deleted_touched, swapped_state
                    )
            finally:
                sys.settrace(old_trace)

            assert fired is True, f"trace never fired on {target_fn}:{target_lineno} ({target_src})"
            assert (
                signal.getsignal(signal.SIGINT) is signal.default_int_handler
            ), f"SIGINT handler leaked on {target_fn}:{target_lineno} ({target_src})"
            for idx in (1, 2, 3):
                assert (
                    (ws / "pkg" / f"f{idx}.py").read_text(encoding="utf-8") == f"VAL = {idx * 100}\n"
                ), f"pkg/f{idx}.py not restored on {target_fn}:{target_lineno} ({target_src})"
    finally:
        sys.settrace(old_trace)
        signal.signal(signal.SIGINT, orig_handler)


# ---------------------------------------------------------------------------
# Dual-Audit R08 Lens 3 P1 regression tests (L3-1)
# ---------------------------------------------------------------------------


def test_r08_l3_1_restore_worktree_snapshot_survives_custom_systemexit_sigint_on_preamble(
    tmp_path: Path,
) -> None:
    import linecache

    ws = tmp_path / "repo_r08_l3_1"
    (ws / "pkg").mkdir(parents=True)
    _init_git_repo(ws)

    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    for idx in (1, 2, 3):
        (ws / "pkg" / f"f{idx}.py").write_text(f"VAL = {idx}\n", encoding="utf-8")
    _commit_all(ws)

    for idx in (1, 2, 3):
        (ws / "pkg" / f"f{idx}.py").write_text(f"VAL = {idx * 100}\n", encoding="utf-8")

    ok, root_resolved, saved_entries, deleted_touched, swapped_state = (
        baseline_mod._snapshot_and_swap_to_baseline(
            ws, "_swegemma_baseline", ["pkg/f1.py", "pkg/f2.py", "pkg/f3.py"], []
        )
    )
    assert ok is True

    def _exit_handler(sig: int, frame: object) -> None:
        raise SystemExit(130)

    orig_handler = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, _exit_handler)
    try:
        # Inject SIGINT raising SystemExit(130) on:
        # 1. Pre-try preamble line (`restore_errors:`) -> exercises outer `_restore_worktree_snapshot` catch
        # 2. Inner preamble line (`threading.current_thread()`) before `signal.signal` -> exercises inner catch
        # 3. Mid-restore line (`_restore_one(`) -> exercises deferred SIGINT replay via `_exit_handler`
        targets = (
            ("outer_preamble", "restore_errors:"),
            ("inner_preamble", "threading.current_thread()"),
            ("mid_restore", "_restore_one("),
        )
        for label, needle in targets:
            for idx in (1, 2, 3):
                (ws / "pkg" / f"f{idx}.py").write_text(f"VAL = {idx}\n", encoding="utf-8")

            fired = False

            def _trace_inject(frame, event, _arg, _needle=needle):
                nonlocal fired
                if (
                    not fired
                    and event == "line"
                    and frame.f_code.co_name == "_restore_worktree_snapshot_inner"
                ):
                    src_line = linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip()
                    if _needle in src_line:
                        fired = True
                        signal.raise_signal(signal.SIGINT)
                return _trace_inject

            sys.settrace(_trace_inject)
            try:
                with pytest.raises(SystemExit) as exc_info:
                    baseline_mod._restore_worktree_snapshot(
                        root_resolved, saved_entries, deleted_touched, swapped_state
                    )
            finally:
                sys.settrace(None)

            assert fired is True, f"trace never fired for {label} ({needle!r})"
            assert exc_info.value.code == 130, f"unexpected exit code for {label}: {exc_info.value.code!r}"
            assert (
                signal.getsignal(signal.SIGINT) is _exit_handler
            ), f"SIGINT handler not restored after {label}"
            for idx in (1, 2, 3):
                assert (
                    (ws / "pkg" / f"f{idx}.py").read_text(encoding="utf-8") == f"VAL = {idx * 100}\n"
                ), f"pkg/f{idx}.py not restored after {label}"
    finally:
        sys.settrace(None)
        signal.signal(signal.SIGINT, orig_handler)
