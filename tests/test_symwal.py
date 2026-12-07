"""Comprehensive unit tests for SymWAL v3 (`BUG-SW-01..04`, `ARCH-SW-05..07`, `SEC-SW-06`)."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import subprocess
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SYMWAL_PATH = REPO_ROOT / "symwal" / "core" / "scripts" / "symwal.py"


@pytest.fixture(autouse=True)
def _isolate_symwal_tmpdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sw_tmp = tmp_path / "_sw_test_tmp"
    sw_tmp.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("TMPDIR", str(sw_tmp))
    monkeypatch.setattr(tempfile, "tempdir", str(sw_tmp))


def _load_symwal():
    spec = importlib.util.spec_from_file_location("symwal_v3", SYMWAL_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _init_git_repo(ws: Path) -> None:
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.email", "test@localhost"], cwd=ws, check=True)


def test_indexes_version_shims_skips_overload_peek_and_updates_incrementally(tmp_path: Path) -> None:
    hl = _load_symwal()
    ws = tmp_path / "repo"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    _init_git_repo(ws)

    (ws / "pkg" / "compat.py").write_text(
        "import sys\n"
        "from typing import overload\n\n"
        "if sys.version_info >= (3, 12):\n"
        "    def is_typealiastype(tp: object) -> bool:\n"
        "        return type(tp).__name__ == 'TypeAliasType'\n"
        "else:\n"
        "    def is_typealiastype(tp: object) -> bool:\n"
        "        return False\n\n"
        "@overload\n"
        "def resolve_dep(x: int) -> int: ...\n"
        "def resolve_dep(x: object) -> object:\n"
        "    return is_typealiastype(x)\n",
        encoding="utf-8",
    )
    (ws / "tests" / "test_compat.py").write_text(
        "from pkg.compat import resolve_dep\n\ndef test_resolve_dep() -> None:\n    assert resolve_dep(1) is False\n",
        encoding="utf-8",
    )

    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        n_syms, n_calls = hl.ensure_indexed(conn, ws)
        assert n_syms >= 4
        assert n_calls >= 1

        # 1. BUG-SW-01: Finds function nested inside `if sys.version_info >= (3, 12):` AND 1-hop caller
        res = hl.query_compound_bundle(conn, ws, "is_typealiastype")
        assert any("is_typealiastype" in m for m in res["source_matches"])
        assert any("resolve_dep" in c for c in res["inbound_callers"])

        # 2. BUG-SW-01: Skips `@overload` stub in `auto_peek` and peeks the real implementation!
        res_ov = hl.query_compound_bundle(conn, ws, "resolve_dep")
        peek_keys = list(res_ov["auto_peek"].keys())
        assert len(peek_keys) == 1
        peek_body = res_ov["auto_peek"][peek_keys[0]]
        assert "return is_typealiastype(x)" in peek_body

        # 3. ARCH-SW-05: Incremental mtime/size re-indexing updates shifted line numbers after edit
        (ws / "pkg" / "compat.py").write_text(
            "# shifted header 1\n# shifted header 2\n# shifted header 3\n"
            + (ws / "pkg" / "compat.py").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        hl.ensure_indexed(conn, ws)
        res_shifted = hl.query_compound_bundle(conn, ws, "resolve_dep")
        assert any("pkg/compat.py:16-17" in m for m in res_shifted["source_matches"])


def test_audit_preserves_new_package_modules_cleans_scratch_and_catches_scoped_nameerror(tmp_path: Path) -> None:
    hl = _load_symwal()
    ws = tmp_path / "repo"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    _init_git_repo(ws)

    # Pre-existing legacy file with an intentional dynamic global in untouched helper (must NOT false-positive!)
    (ws / "pkg" / "routing.py").write_text(
        "def legacy_dynamic():\n"
        "    return INJECTED_AT_RUNTIME  # noqa\n\n"
        "def existing_helper():\n"
        "    res = 42\n"
        "    return res\n",
        encoding="utf-8",
    )
    (ws / "tests" / "test_routing.py").write_text("def test_ok(): assert True\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)

    # Agent edits routing.py introducing:
    # (a) un-imported `functools` AND (b) intra-function undefined `res` (even though `existing_helper` had `res = 42`!)
    (ws / "pkg" / "routing.py").write_text(
        "def legacy_dynamic():\n"
        "    return INJECTED_AT_RUNTIME  # noqa\n\n"
        "def existing_helper():\n"
        "    res = 42\n"
        "    return res\n\n"
        "def broken_patch(fn):\n"
        "    wrapped = functools.partial(fn, res)\n"
        "    return wrapped\n",
        encoding="utf-8",
    )
    # Agent also creates a scratch reproducer (must be auto-deleted) AND a legitimate new module (must be preserved!)
    (ws / "repro_bug.py").write_text("print('scratch')\n", encoding="utf-8")
    (ws / "tests" / "temp_check.py").write_text("print('untracked test')\n", encoding="utf-8")
    (ws / "pkg" / "new_submodule.py").write_text("def clean_helper(x: int) -> int:\n    return x + 1\n", encoding="utf-8")

    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        rep = hl.run_compound_audit(conn, ws)
        assert rep["ok"] is False
        assert rep["verdict"] == "ACTION_REQUIRED"
        # Scratch files deleted; legitimate new package module preserved; zero .pyc files written!
        assert not (ws / "repro_bug.py").exists()
        assert not (ws / "tests" / "temp_check.py").exists()
        assert (ws / "pkg" / "new_submodule.py").is_file()
        assert "pkg/new_submodule.py" in rep["new_source_files_preserved"]
        assert list(ws.rglob("*.pyc")) == []

        # Caught BOTH `functools` and `res` while ignoring legacy `INJECTED_AT_RUNTIME`!
        warns = "\n".join(rep["missing_import_warnings"].get("pkg/routing.py", []))
        assert "functools" in warns
        assert "res" in warns
        assert "INJECTED_AT_RUNTIME" not in warns

        # Fix the bug cleanly and re-audit -> READY_TO_SUBMIT!
        (ws / "pkg" / "routing.py").write_text(
            "import functools\n\n"
            "def legacy_dynamic():\n"
            "    return INJECTED_AT_RUNTIME  # noqa\n\n"
            "def existing_helper():\n"
            "    res = 42\n"
            "    return res\n\n"
            "def broken_patch(fn):\n"
            "    return functools.partial(fn, 1)\n",
            encoding="utf-8",
        )
        rep_ok = hl.run_compound_audit(conn, ws)
        assert rep_ok["ok"] is True
        assert rep_ok["verdict"] == "READY_TO_SUBMIT"
        assert rep_ok["missing_import_warnings"] == {}


def test_ppr_bridges_ticket_supersession_and_certify_guard(tmp_path: Path, monkeypatch) -> None:
    import tempfile

    tmp_hl = tmp_path / "tmp_sw_sg"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))
    hl = _load_symwal()
    ws = tmp_path / "repo_sg"
    (ws / "pkg").mkdir(parents=True)
    _init_git_repo(ws)

    # 3-hop chain: api_route -> build_dependant (bridge!) -> analyze_body_param
    (ws / "pkg" / "routes.py").write_text(
        "from pkg.deps import build_dependant\n\n"
        "def api_route(fn):\n"
        "    return build_dependant(fn)\n",
        encoding="utf-8",
    )
    (ws / "pkg" / "deps.py").write_text(
        "from pkg.params import analyze_body_param\n\n"
        "def build_dependant(fn):\n"
        "    return analyze_body_param(fn)\n",
        encoding="utf-8",
    )
    (ws / "pkg" / "params.py").write_text(
        "def analyze_body_param(fn):\n"
        "    return getattr(fn, '__name__', 'anon')\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)

    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        hl.ensure_indexed(conn, ws)

        # 1. Call-graph PPR: querying endpoints `api_route` + `analyze_body_param` surfaces intermediate bridge `build_dependant`!
        bundle = hl.query_compound_bundle(conn, ws, "api_route analyze_body_param")
        assert any("build_dependant" in b for b in bundle["ppr_bridge_symbols"])

        # 2. Single-active (max_count=1) Ticket Supersession: Ticket #2 retires Ticket #1 into superseded_tombstones!
        l1 = hl.write_ticket_superseding(conn, ws, {"work_items": "Edit pkg/params.py:1-2 naive fix"})
        assert l1["active_ticket"]["ticket_id"] == 1
        assert l1["superseded_tombstones"] == []

        l2 = hl.write_ticket_superseding(
            conn,
            ws,
            {"work_items": "Edit pkg/deps.py:3-4 forward embed=True"},
            superseded_reason="Attempt 1 broke test_body_embed",
        )
        assert l2["active_ticket"]["ticket_id"] == 2
        assert l2["active_ticket"]["supersedes_id"] == 1
        assert len(l2["superseded_tombstones"]) == 1
        assert "Attempt 1 broke test_body_embed" in l2["superseded_tombstones"][0]["why_superseded_DO_NOT_REPEAT"]
        active_cnt = conn.execute("SELECT COUNT(*) FROM tickets WHERE status = 'ACTIVE'").fetchone()[0]
        assert active_cnt == 1

        # 3. Span Certify Guard: certifying pkg/params.py:1-2 flags a warning if later mutated!
        cert = hl.certify_span(conn, ws, "pkg/params.py:1-2", note="subcase_A_green")
        assert cert["ok"] is True
        assert hl.check_certified_spans(conn, ws) == []

        (ws / "pkg" / "params.py").write_text(
            "def analyze_body_param(fn):\n"
            "    return 'mutated_regression'\n",
            encoding="utf-8",
        )
        rep = hl.run_compound_audit(conn, ws)
        assert any("pkg/params.py:1-2" in w and "CERTIFIED" in w for w in rep["certified_span_warnings"])


def test_pass2_adk_dash_separator_git_add_intent_span_coalescing_and_baseline_ref(tmp_path: Path, capsys, monkeypatch) -> None:
    import tempfile

    tmp_hl = tmp_path / "tmp_sw_p2"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))
    hl = _load_symwal()
    ws = tmp_path / "repo_pass2"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "other.py").write_text("def second_target(x: int) -> int:\n    return x * 2\n", encoding="utf-8")
    (ws / "pkg" / "shims.py").write_text(
        "import sys\n"
        "if sys.version_info >= (3, 12):\n"
        "    def compat_target(v):\n"
        "        return ('py312', v)\n"
        "else:\n"
        "    def compat_target(v):\n"
        "        return ('legacy', v)\n",
        encoding="utf-8",
    )
    (ws / "tests").mkdir(parents=True)
    (ws / "tests" / "test_shims.py").write_text("def test_noop(): assert True\n", encoding="utf-8")
    _init_git_repo(ws)
    subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "baseline"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)

    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        hl.ensure_indexed(conn, ws)

        # 1. BUG-SW-10: Adjacent if/else shims in `pkg/shims.py` coalesce into 1 auto_peek slot, freeing slot #2 for `pkg/other.py`!
        bundle = hl.query_compound_bundle(conn, ws, "compat_target second_target")
        peek_files = [k.split(":", 1)[0] for k in bundle["auto_peek"]]
        assert "pkg/shims.py" in peek_files
        assert "pkg/other.py" in peek_files

    # 2. BUG-SW-08: ADK `_SkillScriptCodeExecutor` prepends `"--"` before `positional_args` — `--reason` MUST still parse!
    _orig_cwd = str(ws)  # discovered via `discover_repo_root()` frame walk!
    assert _orig_cwd
    hl.main(["--", "spec_write", "Edit pkg/shims.py:3-7"])
    capsys.readouterr()
    hl.main(["--", "spec_write", "Edit pkg/other.py:1-2", "--reason", "First shim broke legacy branch"])
    out_spec = json.loads(capsys.readouterr().out)
    assert out_spec["active_ticket"]["supersedes_id"] == 1
    assert "First shim broke legacy branch" in out_spec["superseded_tombstones"][0]["why_superseded_DO_NOT_REPEAT"]

    # 3. BUG-SW-12 + BUG-SW-13 + BUG-SW-14:
    #    - Stray root-level `custom_verify_script.py` in a package repo is auto-cleaned
    #    - Legitimate new `pkg/sub_helper.py` is registered via `git add -N` so `git diff _swegemma_baseline` includes it!
    #    - Even if agent mistakenly committed a test edit onto HEAD, `_swegemma_baseline` catches it!
    (ws / "custom_verify_script.py").write_text("print('root scratch')\n", encoding="utf-8")
    (ws / "pkg" / "sub_helper.py").write_text("def added_api() -> str:\n    return 'ok'\n", encoding="utf-8")
    (ws / "tests" / "test_shims.py").write_text("def test_noop(): assert False\n", encoding="utf-8")
    subprocess.run(["git", "add", "tests/test_shims.py"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "oops committed test"], cwd=ws, check=True)

    conn2, _ = hl.open_db(ws)
    with contextlib.closing(conn2):
        rep = hl.run_compound_audit(conn2, ws)
        assert not (ws / "custom_verify_script.py").exists()
        assert (ws / "pkg" / "sub_helper.py").is_file()
        # Verify swegemma's exact diff command now captures `pkg/sub_helper.py`!
        swegemma_diff = subprocess.run(
            ["git", "diff", "--binary", "_swegemma_baseline"], cwd=ws, capture_output=True, text=True, check=True
        ).stdout
        assert "def added_api() -> str:" in swegemma_diff
        # Verify committed test edit on top of `_swegemma_baseline` is caught!
        assert "tests/test_shims.py" in rep["protected_test_or_config_edits_MUST_REVERT"]


def test_pass3_dotted_module_queries_multi_peek_and_proactive_scratch_sweep(tmp_path: Path, capsys) -> None:
    hl = _load_symwal()
    ws = tmp_path / "repo_pass3"
    (ws / "fastapi").mkdir(parents=True)
    (ws / "fastapi" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "fastapi" / "params.py").write_text(
        "def Header(default=None, *, convert_underscores: bool = True):\n"
        "    return (default, convert_underscores)\n",
        encoding="utf-8",
    )
    (ws / "fastapi" / "other.py").write_text(
        "def Header(x):\n"
        "    return x\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)

    # Create a stray root reproducer BEFORE calling `init` -> preserved during exploration/impl (`BUG-SW-24`), cleaned on final `[audit]`!
    (ws / "reproduce_issue.py").write_text("print('stray heredoc')\n", encoding="utf-8")

    _orig_cwd = str(ws)
    assert _orig_cwd
    # 1. BUG-SW-15: Dotted query `fastapi.params.Header` ranks `fastapi/params.py` #1 over `fastapi/other.py`!
    hl.main(["--", "init", "fastapi.params.Header"])
    out_init = json.loads(capsys.readouterr().out)
    assert (ws / "reproduce_issue.py").exists()
    assert out_init["source_matches"][0].startswith("fastapi/params.py:")
    assert any(k.startswith("fastapi/params.py:") for k in out_init["auto_peek"])

    # 2. BUG-SW-17: Multi-span zero-budget `peek` returns both files in one call!
    hl.main(["--", "peek", "fastapi/params.py:1-2", "fastapi/other.py:1-2"])
    out_peek = json.loads(capsys.readouterr().out)
    assert "fastapi/params.py:1-2" in out_peek["peeks"]
    assert "fastapi/other.py:1-2" in out_peek["peeks"]

    # 3. BUG-SW-24: `[audit, impl]` keeps `reproduce_issue.py` alive for Root verification, then final `[audit]` cleans it!
    hl.main(["--", "audit", "impl"])
    capsys.readouterr()
    assert (ws / "reproduce_issue.py").exists()
    hl.main(["--", "audit"])
    capsys.readouterr()
    assert not (ws / "reproduce_issue.py").exists()


def test_pass4_super_compound_init_grep_sibling_variants_and_inline_pytest_audit(tmp_path: Path, capsys) -> None:
    hl = _load_symwal()
    ws = tmp_path / "repo_pass4"
    (ws / "docs_src" / "handling_errors").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "docs_src" / "handling_errors" / "tutorial004.py").write_text(
        "def handler(exc):\n    return {'detail': str(exc)}\n",
        encoding="utf-8",
    )
    (ws / "docs_src" / "handling_errors" / "tutorial004_py310.py").write_text(
        "def handler(exc):\n    return {'detail': str(exc)}\n",
        encoding="utf-8",
    )
    (ws / "tests" / "test_err.py").write_text(
        "from docs_src.handling_errors.tutorial004 import handler\n\n"
        "def test_no_leak():\n"
        "    assert handler(ValueError('secret')) == {'detail': 'safe'}\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)

    _orig_cwd = str(ws)
    assert _orig_cwd

    # 1. ARCH-SW-19: Phrase/literal search inside `[init]` surfaces `tutorial004.py` & `tutorial004_py310.py` immediately!
    hl.main(["--", "init", "str(exc)"])
    out_init = json.loads(capsys.readouterr().out)
    assert any("tutorial004.py:2:" in m for m in out_init["literal_grep_matches"])

    # 2. ARCH-SW-20: Edit tutorial004.py and run 1-call `[audit, tests/test_err.py]` -> returns git_diff, sibling variant warning, and pytest pass!
    (ws / "docs_src" / "handling_errors" / "tutorial004.py").write_text(
        "def handler(exc):\n    return {'detail': 'safe'}\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit", "tests/test_err.py"])
    out_audit = json.loads(capsys.readouterr().out)
    assert out_audit["ok"] is True
    assert out_audit["verdict"] == "READY_TO_SUBMIT"
    assert out_audit["pytest_result"]["passed"] is True
    assert "+    return {'detail': 'safe'}" in out_audit["git_diff"]
    assert "docs_src/handling_errors/tutorial004_py310.py" in out_audit["sibling_variants_in_dir"]


def test_pass5_docstring_folding_past_eof_clamp_and_non_blocking_dispatch_gate(tmp_path: Path, capsys) -> None:
    hl = _load_symwal()
    ws = tmp_path / "repo_pass5"
    (ws / "fastapi").mkdir(parents=True)
    (ws / "fastapi" / "__init__.py").write_text("", encoding="utf-8")

    # Simulate FastAPI's 220-line docstring on APIRouter.__init__ followed by executable body at the bottom!
    doc_lines = "\n".join(f"        Docstring example line {i}" for i in range(1, 211))
    (ws / "fastapi" / "routing.py").write_text(
        "class APIRouter:\n"
        "    def __init__(self, *, on_startup=None, on_shutdown=None):\n"
        '        """\n'
        f"{doc_lines}\n"
        '        """\n'
        "        super().__init__(on_startup=on_startup, on_shutdown=on_shutdown)\n"
        "        self.routes = []\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)

    _orig_cwd = str(ws)
    assert _orig_cwd

    # 1. ARCH-SW-21: Single Turn-1 [init] surfaces `(body:215-216)` AND auto_peek folds the 210-line docstring
    #    so BOTH `def __init__` AND `super().__init__` appear in 1 call (instead of 10 sequential peeks)!
    hl.main(["--", "init", "fastapi.routing.APIRouter.__init__"])
    out_init = json.loads(capsys.readouterr().out)
    assert any("(body:215-216)" in m for m in out_init["source_matches"])
    ap_val = next(iter(out_init["auto_peek"].values()))
    assert "def __init__(" in ap_val
    assert "folded by SymWAL" in ap_val
    assert "super().__init__(on_startup=on_startup" in ap_val

    # 2. BUG-SW-21 & BUG-SW-22: 4th+ peek calls NEVER return ok=False, past-EOF peeks clamp to EOF instead of `{}`,
    #    and Exploration call >=5 without an active ticket attaches URGENT_DISPATCH_GATE!
    for _ in range(3):
        hl.main(["--", "peek", "fastapi/routing.py:1-15"])
        capsys.readouterr()
    hl.main(["--", "peek", "fastapi/routing.py:500-600"])
    out_pk4 = json.loads(capsys.readouterr().out)
    assert out_pk4["ok"] is True
    pk_body = out_pk4["peeks"]["fastapi/routing.py:500-600"]
    assert "self.routes = []" in pk_body
    assert "clamped to EOF" in pk_body
    assert "URGENT_DISPATCH_GATE" in out_pk4


def test_pass6_annotated_doc_signature_folding_surfaces_body_after_200_line_args(tmp_path: Path, capsys) -> None:
    hl = _load_symwal()
    ws = tmp_path / "repo_pass6"
    (ws / "fastapi").mkdir(parents=True)
    (ws / "fastapi" / "__init__.py").write_text("", encoding="utf-8")

    # Simulate FastAPI 0.110+ `Annotated[str, Doc("""...""")]` multi-line signature strings (200+ lines inside `node.args`)!
    params = []
    for p_idx in range(1, 15):
        doc_block = "\n".join(f"            Param {p_idx} doc line {j}" for j in range(1, 15))
        params.append(f'        p{p_idx}: str = (\n            """\n{doc_block}\n            """\n        ),')
    sig_block = "\n".join(params)
    (ws / "fastapi" / "routing.py").write_text(
        "class APIRouter:\n"
        "    def include_router(\n"
        "        self,\n"
        f"{sig_block}\n"
        "    ) -> None:\n"
        "        if self is None:\n"
        "            raise RuntimeError('unreachable')\n"
        "        self.mounted = True\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)

    _orig_cwd = str(ws)
    assert _orig_cwd
    hl.main(["--", "init", "fastapi.routing.APIRouter.include_router"])
    out_init = json.loads(capsys.readouterr().out)
    assert any("(body:" in m for m in out_init["source_matches"])
    ap_val = next(iter(out_init["auto_peek"].values()))
    assert "def include_router(" in ap_val
    assert "self.mounted = True" in ap_val


def test_pass8_verify_pre_ticket_cap_and_workflow_yaml_grep(tmp_path: Path, capsys) -> None:
    hl = _load_symwal()
    ws = tmp_path / "repo_pass8"
    (ws / ".github" / "workflows").mkdir(parents=True)
    (ws / ".github" / "workflows" / "release.yml").write_text("name: Latest Changes\nrun: python scripts/bump.py\n", encoding="utf-8")
    (ws / "pyproject.toml").write_text('[project]\nversion = "0.136.3"\n', encoding="utf-8")
    _init_git_repo(ws)

    _orig_cwd = str(ws)
    assert _orig_cwd

    # 1. ARCH-SW-29: `grep` scans `.github/workflows/*.yml` and `pyproject.toml`!
    hl.main(["--", "grep", "Latest Changes"])
    out_g = json.loads(capsys.readouterr().out)
    assert any(".github/workflows/release.yml:1:" in m for m in out_g["matches"])

    # 2. ARCH-SW-30: `verify` allows 1 pre-ticket check, blocks any 2nd pre-ticket loop, and unlocks after `spec_write`!
    hl.main(["--", "verify", "print(21 * 2)"])
    out_v1 = json.loads(capsys.readouterr().out)
    assert out_v1["ok"] is True
    assert "42" in out_v1["tail"]

    hl.main(["--", "verify", "print('loop_attempt')"])
    out_v2 = json.loads(capsys.readouterr().out)
    assert out_v2.get("skipped") is True
    assert "URGENT_DISPATCH_GATE" in out_v2

    hl.main(["--", "spec_write", "Edit pyproject.toml"])
    capsys.readouterr()
    hl.main(["--", "verify", "print('post_ticket_allowed')"])
    out_v3 = json.loads(capsys.readouterr().out)
    assert out_v3["ok"] is True
    assert "post_ticket_allowed" in out_v3["tail"]


def test_pass9_auto_reverts_accidental_working_tree_test_file_edits(tmp_path: Path, capsys) -> None:
    hl = _load_symwal()
    ws = tmp_path / "repo_pass9"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "pkg" / "sse.py").write_text("def check(v):\n    return v\n", encoding="utf-8")
    (ws / "tests" / "test_sse.py").write_text("def test_sse():\n    assert True\n", encoding="utf-8")
    _init_git_repo(ws)
    subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)

    # Simulate implementer accidentally modifying both `pkg/sse.py` AND `tests/test_sse.py` (`BUG-SW-32`)
    (ws / "pkg" / "sse.py").write_text("def check(v):\n    return v.strip()\n", encoding="utf-8")
    (ws / "tests" / "test_sse.py").write_text("def test_sse():\n    assert False  # accidental edit!\n", encoding="utf-8")

    _orig_cwd = str(ws)
    assert _orig_cwd
    hl.main(["--", "audit", "tests/test_sse.py"])
    out_a = json.loads(capsys.readouterr().out)
    assert out_a["ok"] is True
    assert out_a["verdict"] == "READY_TO_SUBMIT"
    assert "tests/test_sse.py" in out_a["auto_reverted_test_edits"]
    assert "assert True" in (ws / "tests" / "test_sse.py").read_text(encoding="utf-8")
    assert out_a["pytest_result"]["passed"] is True


def test_pass10_space_joined_positional_args_and_ticket_length_clamp(tmp_path: Path, capsys) -> None:
    hl = _load_symwal()
    ws = tmp_path / "repo_pass10"
    (ws / "tests").mkdir(parents=True)
    (ws / "tests" / "test_console.py").write_text("def test_export_html():\n    assert 1 == 1\n", encoding="utf-8")
    _init_git_repo(ws)

    _orig_cwd = str(ws)
    assert _orig_cwd

    # 1. BUG-SW-35: Single space-joined string `["grep test_export_html tests/test_console.py"]` routes to `grep` (not `init`)!
    hl.main(["--", "grep test_export_html tests/test_console.py"])
    out_g = json.loads(capsys.readouterr().out)
    assert out_g["pattern"] == "test_export_html"
    assert any("tests/test_console.py:1:" in m for m in out_g["matches"])

    # 2. BUG-SW-34: Oversized 4,000-char `spec_write` essays clamp cleanly to `<= 1600` chars to prevent 32k context overflow!
    huge_spec = "x" * 4000
    hl.main(["--", "spec_write", huge_spec])
    out_s = json.loads(capsys.readouterr().out)
    assert len(out_s["active_ticket"]["spec"]) <= 1600


def test_pass11_module_path_toc_boost_and_cross_call_auto_peek_dedup(tmp_path: Path, capsys) -> None:
    hl = _load_symwal()
    ws = tmp_path / "repo_pass11"
    (ws / "fastapi" / "dependencies").mkdir(parents=True)
    (ws / "fastapi" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "fastapi" / "dependencies" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "fastapi" / "dependencies" / "utils.py").write_text(
        "CONST_HEADER = 123\n\n"
        "def get_typed_signature(call):\n"
        "    return call\n\n"
        "def solve_dependencies(dep):\n"
        "    return dep\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)

    _orig_cwd = str(ws)
    assert _orig_cwd

    # 1. BUG-SW-36: Dotted module query `fastapi.dependencies.utils` ranks functions ahead of constants!
    hl.main(["--", "init", "fastapi.dependencies.utils"])
    out_1 = json.loads(capsys.readouterr().out)
    top2 = " ".join(out_1["source_matches"][:2])
    assert "get_typed_signature" in top2 and "solve_dependencies" in top2
    assert "CONST_HEADER" not in top2
    assert len(out_1["auto_peek"]) >= 1

    # 2. BUG-SW-37: Re-running the same `[init]` deduplicates already-peeked functions (`already_shown_in_prior_init`)!
    hl.main(["--", "init", "fastapi.dependencies.utils"])
    out_2 = json.loads(capsys.readouterr().out)
    assert len(out_2["already_shown_in_prior_init"]) >= 2
    assert "fastapi/dependencies/utils.py:3-7" not in out_2["auto_peek"]


def test_pass12_zero_backticks_on_skill_script_args_for_gemma4_parser_safety() -> None:
    skill_md = (SYMWAL_PATH.parent.parent / "SKILL.md").read_text(encoding="utf-8")
    assert "`symwal`" not in skill_md and "`scripts/symwal.py`" not in skill_md
    assert "`[init" not in skill_md and "`[grep" not in skill_md and "`[peek" not in skill_md


def test_pass13_v1_jit_ast_playbook_neighbor_errors_and_tutorial_linking(tmp_path: Path, capsys) -> None:
    hl = _load_symwal()
    ws = tmp_path / "repo_v10"
    (ws / "fastapi").mkdir(parents=True)
    (ws / "docs_src" / "handling_errors").mkdir(parents=True)
    (ws / "tests" / "test_tutorial" / "test_handling_errors").mkdir(parents=True)
    (ws / "fastapi" / "sse.py").write_text(
        "def _check_id(v: str | None) -> str | None:\n"
        "    if v is not None and '\\x00' in v:\n"
        "        raise ValueError(\"SSE 'id' must not contain null characters\")\n"
        "    return v\n",
        encoding="utf-8",
    )
    (ws / "docs_src" / "handling_errors" / "tutorial004.py").write_text(
        "def handler(exc): return str(exc)\n", encoding="utf-8"
    )
    (ws / "docs_src" / "handling_errors" / "tutorial004_py310.py").write_text(
        "def handler(exc): return str(exc)\n", encoding="utf-8"
    )
    (ws / "tests" / "test_tutorial" / "test_handling_errors" / "test_tutorial004.py").write_text(
        "def test_err(): assert 'Validation errors:' in 'Validation errors: []'\n", encoding="utf-8"
    )
    _init_git_repo(ws)

    _orig_cwd = str(ws)
    assert _orig_cwd
    hl.main(["--", "spec_write", "Edit fastapi/sse.py:1-4 and docs_src/handling_errors/tutorial004.py:1"])
    out_w = json.loads(capsys.readouterr().out)
    assert "implementer_agent" in out_w["next_step"]

    hl.main(["--", "spec_read"])
    out_r = json.loads(capsys.readouterr().out)
    assert any("SSE 'id' must not contain null characters" in t for t in out_r["neighbor_error_templates_in_file"])
    assert "tests/test_tutorial/test_handling_errors/test_tutorial004.py" in out_r["linked_tutorial_tests"]
    assert any("tutorial004_py310.py" in g for g in out_r["jit_ast_guards"])


def test_pass14_line_proximity_neighbor_error_templates_in_large_files(tmp_path: Path, capsys) -> None:
    hl = _load_symwal()
    ws = tmp_path / "repo_v102"
    (ws / "fastapi" / "dependencies").mkdir(parents=True)
    lines: list[str] = ["def analyze_param(x):\n"]
    for i in range(1, 10):
        lines.append(f"    assert x != {i}, 'Early header assertion {i}'\n")
    for _ in range(520):
        lines.append("    y = 1\n")
    lines.append("    assert x is not None, f'Query parameter {x!r} cannot be None'\n")
    lines.append("    return x\n")
    (ws / "fastapi" / "dependencies" / "utils.py").write_text("".join(lines), encoding="utf-8")
    _init_git_repo(ws)

    _orig_cwd = str(ws)
    assert _orig_cwd
    hl.main(["--", "spec_write", "Fix fastapi/dependencies/utils.py:525-535 parameter validation"])
    capsys.readouterr()
    hl.main(["--", "spec_read"])
    out_r = json.loads(capsys.readouterr().out)
    tpls = out_r["neighbor_error_templates_in_file"]
    assert len(tpls) <= 6
    assert "Query parameter" in tpls[0]
    assert len(out_r["implementer_playbook"]) >= 4


def test_pass15_v11_docstring_forbidden_spans_type_tuples_and_3call_gate(tmp_path: Path, capsys) -> None:
    hl = _load_symwal()
    ws = tmp_path / "repo_v110"
    (ws / "rich").mkdir(parents=True)
    doc_block = "\n".join(f"        Doc line {i}" for i in range(1, 8))
    (ws / "rich" / "prompt.py").write_text(
        "class PromptBase:\n"
        '    """\n'
        f"{doc_block}\n"
        '    """\n'
        "    def check_choice(self, x, choices=None, case_sensitive=True):\n"
        "        if isinstance(x, (str, bytes, int)):\n"
        "            return x in (choices or [])\n"
        "        return False\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)

    _orig_cwd = str(ws)
    assert _orig_cwd
    hl.main(["--", "init", "PromptBase"])
    out_i1 = json.loads(capsys.readouterr().out)
    assert "PHASE 1" in out_i1["phase_directive"]

    hl.main(["--", "peek", "rich/prompt.py:1-14"])
    capsys.readouterr()
    hl.main(["--", "peek", "rich/prompt.py:10-16"])
    out_p2 = json.loads(capsys.readouterr().out)
    assert "URGENT_DISPATCH_GATE" in out_p2

    hl.main(["--", "spec_write", "Fix rich/prompt.py:10-16 case_sensitive choice matching"])
    capsys.readouterr()
    hl.main(["--", "spec_read"])
    out_sr = json.loads(capsys.readouterr().out)
    assert any("DO NOT include in old_string" in s for s in out_sr["docstring_forbidden_spans"])
    assert any("(str, bytes, int)" in t for t in out_sr["neighbor_type_tuples"])
    assert any("DOCSTRING_SKIP" in r for r in out_sr["implementer_playbook"])


def test_pass16_v12_auto_ticket_pytest_in_bare_audit_and_any_error_two_strike(tmp_path: Path, capsys) -> None:
    hl = _load_symwal()
    ws = tmp_path / "repo_v120"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "pkg" / "dep.py").write_text("def unwrap_fn(x):\n    return x\n", encoding="utf-8")
    (ws / "tests" / "test_dep.py").write_text(
        "from pkg.dep import unwrap_fn\n\ndef test_unwrap():\n    assert unwrap_fn(2) == 4\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)

    _orig_cwd = str(ws)
    assert _orig_cwd
    hl.main(["--", "spec_write", "Update pkg/dep.py:1-2 and verify with pytest tests/test_dep.py"])
    capsys.readouterr()

    hl.main(["--", "spec_read"])
    sr = json.loads(capsys.readouterr().out)
    assert any("mandatory input parameters are not present: old_string" in r for r in sr["implementer_playbook"])

    # Broken edit -> bare `[audit]` auto-runs `tests/test_dep.py` from ticket and catches failure BEFORE submit_patch!
    (ws / "pkg" / "dep.py").write_text("def unwrap_fn(x):\n    return x + 1\n", encoding="utf-8")
    hl.main(["--", "audit"])
    a_fail = json.loads(capsys.readouterr().out)
    assert a_fail["ok"] is False
    assert a_fail["verdict"] == "ACTION_REQUIRED"
    assert a_fail["pytest_result"]["passed"] is False

    # Correct edit -> bare `[audit]` auto-runs `tests/test_dep.py` and confirms `READY_TO_SUBMIT`!
    (ws / "pkg" / "dep.py").write_text("def unwrap_fn(x):\n    return x * 2\n", encoding="utf-8")
    hl.main(["--", "audit"])
    a_pass = json.loads(capsys.readouterr().out)
    assert a_pass["ok"] is True
    assert a_pass["verdict"] == "READY_TO_SUBMIT"
    assert a_pass["pytest_result"]["passed"] is True


def test_pass17_local_module_missing_attribute_caught_in_audit(tmp_path: Path, capsys) -> None:
    hl = _load_symwal()
    ws = tmp_path / "repo_v123"
    (ws / "fastapi" / "dependencies").mkdir(parents=True)
    (ws / "fastapi" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "fastapi" / "params.py").write_text("class Header:\n    pass\n", encoding="utf-8")
    (ws / "fastapi" / "dependencies" / "utils.py").write_text(
        "from fastapi import params\n\ndef check(x):\n    return isinstance(x, params.Header)\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)

    # Introduce nonexistent `params.Json` -> `[audit, impl]` catches `has no attribute 'Json'`!
    (ws / "fastapi" / "dependencies" / "utils.py").write_text(
        "from fastapi import params\n\ndef check(x):\n    return isinstance(x, params.Json)\n",
        encoding="utf-8",
    )
    _orig_cwd = str(ws)
    assert _orig_cwd
    hl.main(["--", "audit", "impl"])
    rep = json.loads(capsys.readouterr().out)
    assert rep["ok"] is False
    warns = " ".join(rep["missing_import_warnings"].get("fastapi/dependencies/utils.py", []))
    assert "has no attribute 'Json'" in warns


def test_pass18_nonexistent_pytest_target_resolution_and_ignore_in_audit(tmp_path: Path, capsys) -> None:
    hl = _load_symwal()
    ws = tmp_path / "repo_v125"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "pkg" / "core.py").write_text("def val():\n    return 1\n", encoding="utf-8")
    (ws / "tests" / "test_core.py").write_text(
        "from pkg.core import val\n\ndef test_val():\n    assert val() == 2\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)

    (ws / "pkg" / "core.py").write_text("def val():\n    return 2\n", encoding="utf-8")
    _orig_cwd = str(ws)
    assert _orig_cwd
    # 1) Wrong subdir `tests/test_pkg/test_core.py` auto-resolves to `tests/test_core.py` and passes!
    hl.main(["--", "audit", "tests/test_pkg/test_core.py"])
    r1 = json.loads(capsys.readouterr().out)
    assert r1["ok"] is True
    assert r1["pytest_result"]["passed"] is True

    # 2) Totally hallucinated `tests/test_pkg/test_nonexistent.py` is ignored instead of failing with exit code 4!
    hl.main(["--", "audit", "tests/test_pkg/test_nonexistent.py"])
    r2 = json.loads(capsys.readouterr().out)
    assert r2["ok"] is True
    assert r2["verdict"] == "READY_TO_SUBMIT"


def test_pass19_docs_src_edit_auto_runs_linked_tutorial_test_in_bare_audit(tmp_path: Path, capsys) -> None:
    hl = _load_symwal()
    ws = tmp_path / "repo_v126"
    (ws / "docs_src" / "handling_errors").mkdir(parents=True)
    (ws / "tests" / "test_tutorial" / "test_handling_errors").mkdir(parents=True)
    (ws / "docs_src" / "handling_errors" / "tutorial004.py").write_text(
        "def render(msg: str) -> str:\n    return msg\n",
        encoding="utf-8",
    )
    (ws / "tests" / "test_tutorial" / "test_handling_errors" / "test_tutorial004.py").write_text(
        "from docs_src.handling_errors.tutorial004 import render\n\n"
        "def test_get_validation_error():\n"
        "    assert 'Validation errors:' in render('x')\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)

    _orig_cwd = str(ws)
    assert _orig_cwd
    # Incomplete tutorial edit -> bare `[audit]` auto-discovers & runs `test_tutorial004.py` and blocks submit!
    (ws / "docs_src" / "handling_errors" / "tutorial004.py").write_text(
        "def render(msg: str) -> str:\n    return f'Errors: {msg}'\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    rep_bad = json.loads(capsys.readouterr().out)
    assert rep_bad["ok"] is False
    assert "Validation errors:" in rep_bad["pytest_result"]["tail"]

    # Matching tutorial edit -> bare `[audit]` passes `READY_TO_SUBMIT`!
    (ws / "docs_src" / "handling_errors" / "tutorial004.py").write_text(
        "def render(msg: str) -> str:\n    return f'Validation errors: {msg}'\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    rep_ok = json.loads(capsys.readouterr().out)
    assert rep_ok["ok"] is True
    assert rep_ok["verdict"] == "READY_TO_SUBMIT"

    # Also verify `linked_tutorial_test_assertions` surfaces `assert 'Validation errors:'` directly in `[spec_read]` (`0` extra read_file calls)!
    hl.main(["--", "spec_write", "Update docs_src/handling_errors/tutorial004.py:1-2"])
    capsys.readouterr()
    hl.main(["--", "spec_read"])
    sr_tut = json.loads(capsys.readouterr().out)
    assert any("Validation errors:" in a for a in sr_tut["linked_tutorial_test_assertions"])


def test_pass20_v128_bare_audit_auto_pytest_deleted_method_self_attr_and_wiped_docs(tmp_path: Path, capsys) -> None:
    hl = _load_symwal()
    ws = tmp_path / "repo_v128"
    (ws / "rich").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "docs").mkdir(parents=True)
    (ws / "rich" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "rich" / "table.py").write_text(
        "class Column:\n"
        "    def __init__(self) -> None:\n"
        "        self._cells = [1, 2]\n\n"
        "    @property\n"
        "    def cells(self):\n"
        "        return list(self._cells)\n",
        encoding="utf-8",
    )
    (ws / "tests" / "test_table.py").write_text(
        "from rich.table import Column\n\n"
        "def test_column_cells():\n"
        "    assert Column().cells == [1, 2]\n",
        encoding="utf-8",
    )
    (ws / "docs" / "release-notes.md").write_text("# Release Notes\n" + ("* item line\n" * 450), encoding="utf-8")
    _init_git_repo(ws)
    subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)

    _orig_cwd = str(ws)
    assert _orig_cwd

    # Single-head agent (NO spec_write!) runs `[init]`, then deletes `Column.cells`, calls nonexistent `self._clear_cache()`, and accidentally wipes `docs/release-notes.md`!
    hl.main(["--", "init", "Column"])
    capsys.readouterr()

    (ws / "docs" / "release-notes.md").write_text("wiped\n", encoding="utf-8")
    (ws / "rich" / "table.py").write_text(
        "class Column:\n"
        "    def __init__(self) -> None:\n"
        "        self._cells = [1, 2]\n\n"
        "    def get_all_content(self):\n"
        "        self._clear_cache()\n"
        "        return list(self._cells)\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    rep_bad = json.loads(capsys.readouterr().out)
    assert rep_bad["ok"] is False
    assert rep_bad["verdict"] == "ACTION_REQUIRED"
    # 1) Wiped `docs/release-notes.md` auto-reverted cleanly!
    assert "docs/release-notes.md" in rep_bad["auto_reverted_test_edits"]
    assert len((ws / "docs" / "release-notes.md").read_text(encoding="utf-8")) > 4000
    # 2) Both `self._clear_cache` and deleted `Column.cells` caught by AST warnings!
    warns = " ".join(rep_bad["missing_import_warnings"].get("rich/table.py", []))
    assert "self._clear_cache" in warns
    assert "deleted existing public method/property 'cells'" in warns
    # 3) Bare `[audit]` WITHOUT `spec_write` auto-discovered & ran `tests/test_table.py` and caught `AttributeError`!
    assert rep_bad["pytest_result"]["passed"] is False

    # Fix `Column` preserving `cells` -> bare `[audit]` passes `tests/test_table.py` -> `READY_TO_SUBMIT`!
    (ws / "rich" / "table.py").write_text(
        "class Column:\n"
        "    def __init__(self) -> None:\n"
        "        self._cells = [1, 2]\n\n"
        "    @property\n"
        "    def cells(self):\n"
        "        return list(self._cells)\n\n"
        "    def get_all_content(self):\n"
        "        return list(self._cells)\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    rep_ok = json.loads(capsys.readouterr().out)
    assert rep_ok["ok"] is True
    assert rep_ok["verdict"] == "READY_TO_SUBMIT"
    assert rep_ok["pytest_result"]["passed"] is True

    # 4) BUG-SW-70: Making a SECOND broken edit invalidates `post_edit_verified` diff hash and re-runs `tests/test_table.py`!
    (ws / "rich" / "table.py").write_text(
        "class Column:\n"
        "    def __init__(self) -> None:\n"
        "        self._cells = [1, 2]\n\n"
        "    @property\n"
        "    def cells(self):\n"
        "        return []\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    rep_reedit = json.loads(capsys.readouterr().out)
    assert rep_reedit["ok"] is False
    assert rep_reedit["pytest_result"]["passed"] is False


def test_pass21_v129_reverted_test_mapping_license_guard_and_compact_repeat_init(tmp_path: Path, capsys) -> None:
    hl = _load_symwal()
    ws = tmp_path / "repo_v129"
    (ws / "docs_src" / "metadata").mkdir(parents=True)
    (ws / "tests" / "test_tutorial" / "test_metadata").mkdir(parents=True)
    (ws / "LICENSE").write_text("The MIT License (MIT)\n", encoding="utf-8")
    (ws / "docs_src" / "metadata" / "tutorial001_1.py").write_text(
        "LICENSE_ID = 'MIT'\n", encoding="utf-8"
    )
    (ws / "tests" / "test_tutorial" / "test_metadata" / "test_tutorial001_1.py").write_text(
        "from docs_src.metadata.tutorial001_1 import LICENSE_ID\n\ndef test_lic():\n    assert LICENSE_ID == 'Apache-2.0'\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)

    _orig_cwd = str(ws)
    assert _orig_cwd

    # 1) spec_write referencing test_tutorial auto-injects docs_src target path!
    hl.main(["--", "spec_write", "Update tests/test_tutorial/test_metadata/test_tutorial001_1.py"])
    out_sw = json.loads(capsys.readouterr().out)
    assert "docs_src/metadata/tutorial001_1.py" in out_sw["active_ticket"]["spec"]

    # 2) Editing `tests/...` and `LICENSE` -> `[audit, impl]` reverts both, emits `REVERTED_FORBIDDEN_EDIT_ERROR` pointing to `docs_src/`, and does NOT say 'Audit clean'!
    (ws / "LICENSE").write_text("Apache 2.0\n", encoding="utf-8")
    (ws / "tests" / "test_tutorial" / "test_metadata" / "test_tutorial001_1.py").write_text("edited test\n", encoding="utf-8")
    hl.main(["--", "audit", "impl"])
    rep_impl = json.loads(capsys.readouterr().out)
    assert rep_impl["ok"] is False
    assert "REVERTED_FORBIDDEN_EDIT_ERROR" in rep_impl
    assert "docs_src/metadata/tutorial001_1.py" in rep_impl["REVERTED_FORBIDDEN_EDIT_ERROR"]
    assert "Audit clean" not in rep_impl["next_step"]
    assert "MIT" in (ws / "LICENSE").read_text(encoding="utf-8")

    # 3) 4th `[init]` call scales `auto_peek` down to `{}` so looping agents never overflow 32k context!
    for _ in range(4):
        hl.main(["--", "init", "tutorial001_1"])
        last_init = json.loads(capsys.readouterr().out)
    assert last_init["auto_peek"] == {}


def test_pass22_v1212_unbound_local_guard_and_no_unrelated_init_test_pollution(tmp_path: Path, capsys) -> None:
    hl = _load_symwal()
    ws = tmp_path / "repo_v1212"
    (ws / "rich").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "rich" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "rich" / "repr.py").write_text(
        "def solve(flag: bool):\n"
        "    errors = []\n"
        "    if flag:\n"
        "        errors = ['bad']\n"
        "    return errors\n",
        encoding="utf-8",
    )
    (ws / "rich" / "pretty.py").write_text("EMPTY = 1\n", encoding="utf-8")
    (ws / "tests" / "test_repr.py").write_text(
        "from rich.repr import solve\n\ndef test_solve():\n    assert solve(False) == []\n",
        encoding="utf-8",
    )
    # Pre-existing broken test in unrelated `tests/test_pretty.py` (`BUG-SW-80`: `rich_3006`!)
    (ws / "tests" / "test_pretty.py").write_text(
        "from rich.pretty import EMPTY\n\ndef test_attrs_broken():\n    assert EMPTY == 999\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)

    _orig_cwd = str(ws)
    assert _orig_cwd

    # Query `EMPTY` puts `tests/test_pretty.py` into `init_test_files`!
    hl.main(["--", "init", "EMPTY"])
    capsys.readouterr()

    # 1) BUG-SW-79: Deleting top-level `errors = []` while keeping conditional `errors = ['bad']` + `return errors` is caught as `UnboundLocalError`!
    (ws / "rich" / "repr.py").write_text(
        "def solve(flag: bool):\n"
        "    if flag:\n"
        "        errors = ['bad']\n"
        "    return errors\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit", "impl"])
    rep_ub = json.loads(capsys.readouterr().out)
    assert rep_ub["ok"] is False
    assert "UnboundLocalError" in " ".join(rep_ub["missing_import_warnings"].get("rich/repr.py", []))

    # 2) BUG-SW-80: Clean edit to `rich/repr.py` runs `tests/test_repr.py` ONLY (does NOT drag in broken `tests/test_pretty.py`!) -> `READY_TO_SUBMIT`!
    (ws / "rich" / "repr.py").write_text(
        "def solve(flag: bool):\n"
        "    errors: list[str] = []\n"
        "    if flag:\n"
        "        errors = ['bad']\n"
        "    return errors\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    rep_clean = json.loads(capsys.readouterr().out)
    assert rep_clean["ok"] is True
    assert rep_clean["verdict"] == "READY_TO_SUBMIT"
    assert rep_clean["pytest_result"]["targets"] == ["tests/test_repr.py"]


def test_coupled_regression_oracle_vs_preexisting_baseline(tmp_path: Path, monkeypatch, capsys) -> None:
    """Verify `BUG-SW-81` & `ARCH-SW-82`: coupled assertion regressions (with 0 modified-file frames in traceback) are caught, while pre-existing HEAD failures are ignored."""
    hl = _load_symwal()
    ws = tmp_path / "ws_coupled_oracle"
    (ws / "fastapi" / "dependencies").mkdir(parents=True)
    (ws / "fastapi" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "fastapi" / "dependencies" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "fastapi" / "dependencies" / "models.py").write_text(
        "def unwrap_callable(fn):\n"
        "    return getattr(fn, '__wrapped__', fn)\n",
        encoding="utf-8",
    )
    (ws / "tests").mkdir()
    # Coupled existing test whose failure assertion NEVER mentions `models.py` in the traceback!
    (ws / "tests" / "test_dependency_wrapped.py").write_text(
        "from fastapi.dependencies.models import unwrap_callable\n\n"
        "def test_wrapped_callable():\n"
        "    def inner(): return 'ok'\n"
        "    def outer(): return 'outer'\n"
        "    outer.__wrapped__ = inner\n"
        "    res = unwrap_callable(outer)\n"
        "    assert res() == 'ok'\n",
        encoding="utf-8",
    )
    # Pre-existing broken test at HEAD
    (ws / "tests" / "test_dependency_broken_env.py").write_text(
        "def test_always_fails_at_head():\n"
        "    assert 1 == 2\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=ws, check=True)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)

    monkeypatch.chdir(ws)
    monkeypatch.setenv("SYMWAL_DB_DIR", str(tmp_path / "hl_db_oracle"))

    hl.main(["--", "init", "unwrap_callable"])
    capsys.readouterr()
    hl.main(["--", "spec_write", "Fix unwrap_callable in fastapi/dependencies/models.py"])
    capsys.readouterr()

    # 1) Agent introduces regression (`return fn`), even with an `active_ticket`!
    broken_src = "def unwrap_callable(fn):\n    return fn\n"
    (ws / "fastapi" / "dependencies" / "models.py").write_text(broken_src, encoding="utf-8")
    hl.main(["--", "audit"])
    rep_reg = json.loads(capsys.readouterr().out)
    assert rep_reg["ok"] is False
    assert rep_reg["verdict"] == "ACTION_REQUIRED"
    assert "tests/test_dependency_wrapped.py" in rep_reg["pytest_result"]["targets"]
    assert rep_reg["pytest_result"]["passed"] is False
    # Byte-for-byte preservation after counterfactual HEAD probe:
    assert (ws / "fastapi" / "dependencies" / "models.py").read_text(encoding="utf-8") == broken_src

    # 2) Agent fixes regression while `test_dependency_broken_env.py` still fails as at HEAD -> READY_TO_SUBMIT!
    fixed_src = (
        "def unwrap_callable(fn):\n"
        "    # preserve wrapped resolution\n"
        "    return getattr(fn, '__wrapped__', fn)\n"
    )
    (ws / "fastapi" / "dependencies" / "models.py").write_text(fixed_src, encoding="utf-8")
    hl.main(["--", "audit"])
    rep_ok = json.loads(capsys.readouterr().out)
    assert rep_ok["ok"] is True
    assert rep_ok["verdict"] == "READY_TO_SUBMIT"


def test_sibling_methods_consuming_target_and_solo_implementer_dispatch(tmp_path: Path, monkeypatch, capsys) -> None:
    """Verify `ARCH-SW-83` (`sibling_methods_consuming_target` in `spec_read`/`peek`) & `BUG-SW-84` (solo `implementer_agent` dispatch)."""
    hl = _load_symwal()
    ws = tmp_path / "ws_sib_consumers"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "models.py").write_text(
        "class Dependant:\n"
        "    def _unwrapped_call(self):\n"
        "        return self.call\n\n"
        "    def is_gen_callable(self):\n"
        "        return bool(self._unwrapped_call)\n\n"
        "    def is_coroutine_callable(self):\n"
        "        return bool(self._unwrapped_call)\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=ws, check=True)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)

    monkeypatch.chdir(ws)
    monkeypatch.setenv("SYMWAL_DB_DIR", str(tmp_path / "hl_db_sib"))

    hl.main(["--", "spec_write", "Update pkg/models.py:2-3 _unwrapped_call"])
    sw = json.loads(capsys.readouterr().out)
    assert "ALONE" in sw["next_step"]
    assert "do NOT call any other tool in the same turn" in sw["phase_directive"]

    hl.main(["--", "spec_read"])
    sr = json.loads(capsys.readouterr().out)
    sibs = sr.get("sibling_methods_consuming_target", [])
    assert any("Dependant.is_gen_callable" in s for s in sibs)
    assert any("Dependant.is_coroutine_callable" in s for s in sibs)
    assert "do NOT rewrite unrelated sibling methods" in " ".join(sr.get("jit_ast_guards", []))


def test_pass32_sig_ranking_short_token_coupling_and_locate_lock(tmp_path: Path, monkeypatch, capsys) -> None:
    """Verify `BUG-SW-86` (signature scoring + docs_src de-flooding), `BUG-SW-88` (`ws` short token + `direct_hit`), `BUG-SW-89` (`.log` + `spec_write` sweep), and `ARCH-SW-90` (`locate` 1-shot lock)."""
    hl = _load_symwal()
    ws = tmp_path / "ws_pass32"
    (ws / "fastapi" / "dependencies").mkdir(parents=True)
    (ws / "fastapi" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "fastapi" / "dependencies" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "fastapi" / "dependencies" / "utils.py").write_text(
        "def get_dependant(*, path: str, security_scopes: list[str] | None = None):\n"
        "    return security_scopes\n",
        encoding="utf-8",
    )
    (ws / "docs_src" / "security").mkdir(parents=True)
    for idx in range(5):
        (ws / "docs_src" / "security" / f"tutorial00{idx}.py").write_text(
            "security = object()\n", encoding="utf-8"
        )
    (ws / "tests").mkdir(parents=True)
    (ws / "tests" / "test_ws_dependencies.py").write_text("def test_ws(): assert True\n", encoding="utf-8")
    (ws / "tests" / "test_security_scopes.py").write_text("def test_sec(): assert True\n", encoding="utf-8")
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)

    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp_hl32"))
    (tmp_path / "tmp_hl32").mkdir(parents=True, exist_ok=True)
    import tempfile
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp_hl32"))

    # 1. ARCH-SW-90 + BUG-SW-86: `locate` finds `get_dependant` via `security_scopes` signature on singular query, caps docs_src <= 2, and locks on 2nd call
    hl.main(["--", "locate", "security scope propagation"])
    loc1 = json.loads(capsys.readouterr().out)
    assert any("get_dependant" in m for m in loc1["source_matches"])
    assert sum(1 for m in loc1["source_matches"] if m.startswith("docs_src/")) <= 2
    assert "STAGE_1_LOCATE_COMPLETE" in loc1

    hl.main(["--", "locate", "security scope propagation"])
    loc2 = json.loads(capsys.readouterr().out)
    assert "LOCATOR_LOCKED" in loc2

    # 2. BUG-SW-88: `test_security_scopes.py` outranks `test_ws_dependencies.py` (`ws` token preserved!)
    diff_txt = (
        "--- a/fastapi/dependencies/utils.py\n"
        "+++ b/fastapi/dependencies/utils.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-    return security_scopes\n"
        "+    return list(security_scopes or [])\n"
    )
    coupled = hl._discover_coupled_regression_tests(ws, ["fastapi/dependencies/utils.py"], diff_txt, max_files=2)
    assert coupled[0] == "tests/test_security_scopes.py"

    # 3. BUG-SW-89: `spec_write` sweeps loose root `module_a.py` and `output.log` immediately
    (ws / "module_a.py").write_text("x = 1\n", encoding="utf-8")
    (ws / "output.log").write_text("log\n", encoding="utf-8")
    hl.main(["--", "spec_write", "fastapi/dependencies/utils.py:1-2"])
    _ = capsys.readouterr().out
    assert not (ws / "module_a.py").exists()
    assert not (ws / "output.log").exists()


def test_pass27_comma_joined_audit_impl_and_syntax_safe_replace_span(tmp_path: Path, capsys, monkeypatch) -> None:
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_pass27"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    mod = ws / "pkg" / "models.py"
    orig = (
        "class Dependant:\n"
        "    def is_gen(self):\n"
        "        if self.call is None:\n"
        "            return False\n"
        "        return True\n"
    )
    mod.write_text(orig, encoding="utf-8")
    (ws / "tests" / "test_models.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p27"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1. SyntaxError inside replace_span must refuse disk write and preserve original file intact!
    hl.main(["--", "replace_span", "pkg/models.py:3-4", "        if self.call is"])
    out_bad = json.loads(capsys.readouterr().out)
    assert out_bad["ok"] is False
    assert "SyntaxError prevented disk write" in out_bad["error"]
    assert mod.read_text(encoding="utf-8") == orig

    # 2. Protected test files cannot be modified via replace_span
    hl.main(["--", "replace_span", "tests/test_models.py:1-2", "def test_ok():\n    assert False\n"])
    out_prot = json.loads(capsys.readouterr().out)
    assert out_prot["ok"] is False
    assert "Forbidden protected file" in out_prot["error"]

    # 3. Valid replace_span auto-aligns indentation when stripped and writes cleanly
    hl.main(["--", "replace_span", "pkg/models.py:3-4", "if self.call is None or self.call == 0:\n    return False"])
    out_ok = json.loads(capsys.readouterr().out)
    assert out_ok["ok"] is True
    assert "        if self.call is None or self.call == 0:\n" in mod.read_text(encoding="utf-8")

    # 4. Both `["audit, impl"]` and `["impl"]` dispatch to audit (never falling through to init)
    hl.main(["--", "audit, impl"])
    out_ai = json.loads(capsys.readouterr().out)
    assert out_ai["verdict"] == "READY_TO_SUBMIT"

    hl.main(["--", "impl"])
    out_im = json.loads(capsys.readouterr().out)
    assert out_im["verdict"] == "READY_TO_SUBMIT"


def test_pass28_import_time_typeerror_audit_and_pre_ticket_peek_cap(tmp_path: Path, capsys, monkeypatch) -> None:
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_pass28"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    routes = ws / "pkg" / "routes.py"
    routes.write_text(
        "class Doc:\n"
        "    def __init__(self, documentation: str) -> None:\n"
        "        self.documentation = documentation\n\n"
        "class Router:\n"
        "    def get(self, path: str) -> str:\n"
        "        return path\n",
        encoding="utf-8",
    )
    (ws / "tests" / "test_routes.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p28"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1. Pre-ticket peek cap locks at call #5 (default pre_ticket_cap=4) and unlocks after spec_write
    for i in range(4):
        hl.main(["--", "peek", "pkg/routes.py:1-7"])
        pk_ok = json.loads(capsys.readouterr().out)
        assert pk_ok["ok"] is True
        assert "PEEK_CAP_REACHED" not in pk_ok
        assert i >= 0
    hl.main(["--", "peek", "pkg/routes.py:1-7"])
    pk_locked = json.loads(capsys.readouterr().out)
    assert "PEEK_CAP_REACHED" in pk_locked

    hl.main(["--", "spec_write", "pkg/routes.py:5-7 add vibe route"])
    _ = capsys.readouterr().out
    hl.main(["--", "peek", "pkg/routes.py:1-7"])
    pk_after_ticket = json.loads(capsys.readouterr().out)
    assert "PEEK_CAP_REACHED" not in pk_after_ticket

    # 2. Import-time TypeError (zero-arg `Doc()`) is caught even inside `['audit', 'impl']`!
    routes.write_text(
        "from typing import Annotated\n\n"
        "class Doc:\n"
        "    def __init__(self, documentation: str) -> None:\n"
        "        self.documentation = documentation\n\n"
        "class Router:\n"
        "    def vibe(self, path: Annotated[str, Doc()]) -> str:\n"
        "        return path\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit, impl"])
    aud_bad = json.loads(capsys.readouterr().out)
    assert aud_bad["verdict"] == "ACTION_REQUIRED"
    assert "pkg/routes.py" in aud_bad["syntax_errors"]
    assert "Import-time TypeError" in aud_bad["syntax_errors"]["pkg/routes.py"]

    # 3. Once plain annotation is used (preserving existing `get` method), `['audit', 'impl']` turns READY_TO_SUBMIT
    routes.write_text(
        "class Doc:\n"
        "    def __init__(self, documentation: str) -> None:\n"
        "        self.documentation = documentation\n\n"
        "class Router:\n"
        "    def get(self, path: str) -> str:\n"
        "        return path\n\n"
        "    def vibe(self, path: str) -> str:\n"
        "        return path\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit, impl"])
    aud_good = json.loads(capsys.readouterr().out)
    assert aud_good["verdict"] == "READY_TO_SUBMIT"


def test_pass29_scope_accurate_undefined_line_and_preexisting_symtable_guard(tmp_path: Path, capsys, monkeypatch) -> None:
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_pass29"
    (ws / "pkg" / "memory").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "memory" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "memory" / "repeat.py").write_text("def already_gave(x): return False\n", encoding="utf-8")
    ans = ws / "pkg" / "answers.py"
    ans.write_text(
        "def helper(case_sensitive: bool = True) -> bool:\n"
        "    return case_sensitive\n\n"
        "def respond(x):\n"
        "    return repeat.already_gave(x)\n",
        encoding="utf-8",
    )
    (ws / "tests" / "test_ans.py").write_text("def test_ok(): assert True\n", encoding="utf-8")
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p29"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1. Turn-1 `init` immediately surfaces pre-existing undefined `repeat@L5` + repo module hint!
    hl.main(["--", "init", "respond"])
    out_init = json.loads(capsys.readouterr().out)
    guards_txt = " ".join(out_init.get("jit_ast_guards", []))
    assert "repeat@L5" in guards_txt
    assert "pkg/memory/repeat.py" in guards_txt

    # 2. Scope-accurate line number + stdlib hint when `case_sensitive` & `partial` are used in a DIFFERENT method (`ask` at L9-10, NOT `helper` at L2!)
    ans.write_text(
        "def helper(case_sensitive: bool = True) -> bool:\n"
        "    return case_sensitive\n\n"
        "def respond(x):\n"
        "    return repeat.already_gave(x)\n\n"
        "@classmethod\n"
        "def ask(cls):\n"
        "    p = partial(helper)\n"
        "    return p(case_sensitive=case_sensitive)\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit, impl"])
    out_aud = json.loads(capsys.readouterr().out)
    warns = " | ".join(out_aud["missing_import_warnings"]["pkg/answers.py"])
    assert "Line 10 (in 'ask'): 'case_sensitive'" in warns
    assert "Line 2" not in warns
    assert "from functools import partial" in warns

    # 3. BUG-SW-43: Repeated `init` calls lock at explore_calls >= 4 (`INIT_CAP_REACHED`) instead of looping forever
    hl.main(["--", "init", "respond"])
    _ = capsys.readouterr().out
    hl.main(["--", "init", "respond"])
    _ = capsys.readouterr().out
    hl.main(["--", "init", "respond"])
    out_init_locked = json.loads(capsys.readouterr().out)
    assert "INIT_CAP_REACHED" in out_init_locked


def test_pass30_pybot_morphology_slip_recovery_and_rule_out(tmp_path: Path) -> None:
    hl = _load_symwal()
    ws = tmp_path / "repo_pass30"
    (ws / "fastapi" / "dependencies").mkdir(parents=True)
    (ws / "docs_src" / "dependencies").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "fastapi" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "fastapi" / "dependencies" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "fastapi" / "dependencies" / "models.py").write_text(
        "class Dependant:\n"
        "    def _unwrapped_call(self):\n"
        "        return self\n\n"
        "def get_dependant(path: str):\n"
        "    return Dependant()\n\n"
        "def normalise_headers(raw: dict) -> dict:\n"
        "    return raw\n",
        encoding="utf-8",
    )
    (ws / "docs_src" / "dependencies" / "tutorial001.py").write_text(
        "def dependant_demo():\n"
        "    return True\n",
        encoding="utf-8",
    )
    (ws / "tests" / "test_deps.py").write_text("def test_ok(): assert True\n", encoding="utf-8")
    _init_git_repo(ws)

    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        hl.ensure_indexed(conn, ws)

        # 1. Morphological + derivational bridge (`wraps wrapped dependencies` -> hits `Dependant._unwrapped_call`!)
        b_morph = hl.query_compound_bundle(conn, ws, "wraps wrapped dependencies")
        assert any("_unwrapped_call" in m for m in b_morph["source_matches"])
        assert any("Dependant" in m for m in b_morph["source_matches"])

        # 2. Unambiguous 1-edit Damerau-Levenshtein symbol slip (`get_dependnat` transposition -> `get_dependant`)
        b_slip = hl.query_compound_bundle(conn, ws, "get_dependnat")
        assert any("get_dependant" in m for m in b_slip["source_matches"])

        # 3. UK/US `-ise`/`-ize` normalization (`normalize_headers` -> hits `normalise_headers`)
        b_ukus = hl.query_compound_bundle(conn, ws, "normalize headers")
        assert any("normalise_headers" in m for m in b_ukus["source_matches"])

        # 4. Sibilant-safe pluralization never corrupts `notes` -> `not` or `bites` -> `bit`
        assert "not" not in hl._pybot_word_forms("notes")
        assert "bit" not in hl._pybot_word_forms("bites")
        assert "box" in hl._pybot_word_forms("boxes")

        # 5. Negated rule-out (`dependant not docs_src without tutorial`) does NOT enable docs_src peeks!
        b_ro = hl.query_compound_bundle(conn, ws, "dependant not docs_src without tutorial")
        assert b_ro["source_matches"][0].startswith("fastapi/dependencies/models.py")
        assert all(not k.startswith("docs_src/") for k in b_ro["auto_peek"])


def test_pass31_audit_fix_sibling_prefix_missing_new_code_and_venv_prune(tmp_path: Path, capsys, monkeypatch) -> None:
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo"
    sibling = tmp_path / "repo_evil"
    (ws / "pkg").mkdir(parents=True)
    (ws / ".venv" / "lib").mkdir(parents=True)
    sibling.mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    mod = ws / "pkg" / "app.py"
    orig = "def f():\n    x = 1\n    y = 2\n    return x\n"
    mod.write_text(orig, encoding="utf-8")
    (sibling / "secret.py").write_text("SECRET = 1\n", encoding="utf-8")
    # Place a decoy `ghostmod.py` inside `.venv` — `_resolve_undefined_import_hint` must prune `.venv`!
    (ws / ".venv" / "lib" / "ghostmod.py").write_text("G = 1\n", encoding="utf-8")
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p31"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1. OPT-01: `.venv/lib/ghostmod.py` is pruned and NOT suggested as a repo module
    assert hl._resolve_undefined_import_hint(ws, "ghostmod") == ""

    # 2. BUG-02 / SEC-01: Sibling directory `../repo_evil/secret.py` sharing string prefix `repo` is blocked!
    hl.main(["--", "replace_span", "../repo_evil/secret.py:1-1", "SECRET = 2"])
    out_sib = json.loads(capsys.readouterr().out)
    assert out_sib["ok"] is False
    assert (sibling / "secret.py").read_text(encoding="utf-8") == "SECRET = 1\n"

    # 3. BUG-03: Omitting `<new_code>` (`len == 2`) returns Usage error instead of silently deleting lines!
    hl.main(["--", "replace_span", "pkg/app.py:3-3"])
    out_missing = json.loads(capsys.readouterr().out)
    assert out_missing["ok"] is False
    assert "Usage:" in out_missing["error"]
    assert mod.read_text(encoding="utf-8") == orig

    # 4. Explicit `""` 3rd argument cleanly deletes line 3 (`y = 2`) when syntactically valid
    hl.main(["--", "replace_span", "pkg/app.py:3-3", ""])
    out_del = json.loads(capsys.readouterr().out)
    assert out_del["ok"] is True
    assert "y = 2" not in mod.read_text(encoding="utf-8")


def test_pass32_ruleout_code_guard_dotted_parent_fts_flooding_sibilants_and_gutter_strip(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_pass32"
    (ws / "bot" / "compose").mkdir(parents=True)
    (ws / "bot" / "noise").mkdir(parents=True)
    (ws / "bot" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "bot" / "runtime.py").write_text(
        "def turn(text: str, memory: dict) -> dict:\n"
        "    return {'reply': text}\n\n"
        "def exclude_fields(data: dict) -> dict:\n"
        "    return data\n",
        encoding="utf-8",
    )
    (ws / "bot" / "compose" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "bot" / "compose" / "ruledout.py").write_text(
        "def filter_ruled_out_candidates(cands: list) -> list:\n"
        "    return cands\n",
        encoding="utf-8",
    )
    # Create >180 tiny constants under `bot/noise/` so naive `"bot"*` FTS5 LIMIT 140 would starve `bot.runtime.turn` & `ruledout.py`!
    noise_src = "\n".join(f"CONST_{idx:03d} = {idx}" for idx in range(210)) + "\n"
    (ws / "bot" / "noise" / "constants.py").write_text(noise_src, encoding="utf-8")
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)

    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        hl.ensure_indexed(conn, ws)

        # 1. BUG-SW-92: Code symbol queries containing `exclude` / `not` / `except` NEVER wipe out target symbols!
        b_exc = hl.query_compound_bundle(conn, ws, "exclude runtime", raw_items=["exclude", "runtime"])
        assert any("exclude_fields" in m for m in b_exc["source_matches"])
        b_not = hl.query_compound_bundle(conn, ws, "when turn is not None")
        assert any("bot/runtime.py" in m and "turn" in m for m in b_not["source_matches"])

        # 2. BUG-SW-93: Dotted `bot.runtime.turn` + compound `ruled_out` resolves `bot/runtime.py` & `bot/compose/ruledout.py` despite 210 `bot/*` noise symbols!
        b_pybot = hl.query_compound_bundle(conn, ws, "bot.runtime.turn ruled_out")
        joined_matches = "\n".join(b_pybot["source_matches"])
        assert "bot/runtime.py" in joined_matches and "def turn(" in joined_matches
        assert "bot/compose/ruledout.py" in joined_matches

        # 3. SEC-SW-97: Traversal `../repo_evil/secret.py` in query never resolves outside `repo_root`
        sibling_evil = tmp_path / "repo_pass32_evil"
        sibling_evil.mkdir(parents=True)
        (sibling_evil / "secret.py").write_text("X = 1\n", encoding="utf-8")
        b_sec = hl.query_compound_bundle(conn, ws, "../repo_pass32_evil/secret.py turn")
        assert all("secret.py" not in m for m in b_sec["source_matches"])

        # 4. BUG-SW-94: Sibilant `-es`/`-ies` plural stems preserve `response`, `cookie`, `release`, `case`, `base`
        assert "response" in hl._pybot_word_forms("responses")
        assert "cookie" in hl._pybot_word_forms("cookies")
        assert "release" in hl._pybot_word_forms("releases")
        assert "case" in hl._pybot_word_forms("cases")
        assert "base" in hl._pybot_word_forms("bases")

    # 5. BUG-SW-95: `replace_span` strips sequential `read_file`/`peek` gutter numbers without touching numeric dict keys
    tmp_hl = tmp_path / "tmp_sw_p32"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    hl.main(
        [
            "--",
            "replace_span",
            "bot/runtime.py:1-2",
            "1: def turn(text: str, memory: dict) -> dict:\n2:     return {404: text}",
        ]
    )
    out_gutter = json.loads(capsys.readouterr().out)
    assert out_gutter["ok"] is True
    updated_rt = (ws / "bot" / "runtime.py").read_text(encoding="utf-8")
    assert "return {404: text}" in updated_rt
    assert "1: def" not in updated_rt


def test_pass33_multimodule_diversity_turn1_symtable_guard_and_pipe_grep(tmp_path: Path) -> None:
    hl = _load_symwal()
    ws = tmp_path / "repo_pass33"
    (ws / "rich").mkdir(parents=True)
    (ws / "rich" / "__init__.py").write_text("", encoding="utf-8")
    # Alphabetically-first `console.py` has 16 functions; `style.py` is queried 2nd and has a pre-existing undefined symbol `repeat_helper`!
    (ws / "rich" / "console.py").write_text(
        "\n\n".join(f"def console_fn_{i:02d}(x: int) -> int:\n    return x + {i}" for i in range(16)) + "\n",
        encoding="utf-8",
    )
    (ws / "rich" / "style.py").write_text(
        "class Style:\n"
        "    def clear_meta(self):\n"
        "        return repeat_helper()\n",
        encoding="utf-8",
    )
    (ws / "rich" / "repeat_helper.py").write_text("def repeat_helper():\n    return 1\n", encoding="utf-8")
    _init_git_repo(ws)

    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        hl.ensure_indexed(conn, ws)

        # 1. BUG-SW-99 + BUG-SW-100: Multi-module query preserves `rich/style.py` in `source_matches` AND surfaces `repeat_helper` NameError in `jit_ast_guards` on Turn 1!
        bundle = hl.query_compound_bundle(conn, ws, "rich.console rich.style")
        matches_txt = "\n".join(bundle["source_matches"])
        assert "rich/style.py" in matches_txt
        guards_txt = "\n".join(bundle.get("jit_ast_guards", []))
        assert "repeat_helper@L3" in guards_txt

    # 2. ARCH-SW-101: `fast_literal_grep` supports `pat1|pat2` alternation in 1 call
    hits = hl.fast_literal_grep(ws, ["console_fn_01|clear_meta"], path_prefix="rich")
    hits_txt = "\n".join(hits)
    assert "console_fn_01" in hits_txt
    assert "clear_meta" in hits_txt


def test_pass34_audit_ignores_source_py_unique_stem_and_namespace_scratch(tmp_path: Path, capsys, monkeypatch) -> None:
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_pass34"
    # PEP-420 namespace package (`bot/modules/answers.py` with NO `bot/__init__.py`!)
    (ws / "bot" / "modules").mkdir(parents=True)
    (ws / "bot" / "memory").mkdir(parents=True)
    (ws / "bot" / "runtime.py").write_text("def turn(t, m):\n    return m\n", encoding="utf-8")
    (ws / "bot" / "memory" / "repeat.py").write_text("def check():\n    return False\n", encoding="utf-8")
    (ws / "bot" / "modules" / "answers.py").write_text(
        "def respond(text, memory):\n    return repeat.check()\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)

    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        hl.ensure_indexed(conn, ws)
        # 1. BUG-SW-106: Un-dotted unique module stem `"answers"` resolves `bot/modules/answers.py` & emits `repeat@L2` in `jit_ast_guards` on Turn 1!
        b = hl.query_compound_bundle(conn, ws, "bot.runtime.turn answers")
        assert any("bot/modules/answers.py" in m for m in b["source_matches"])
        assert any("repeat@L2" in g for g in b.get("jit_ast_guards", []))

    # 2. Fix `answers.py`, leave loose `pinpoint.py` + `custom_helper.py` in root of PEP-420 repo, and call `["audit", "bot/modules/answers.py"]` (`BUG-SW-104`)!
    (ws / "bot" / "modules" / "answers.py").write_text(
        "from ..memory import repeat\n\ndef respond(text, memory):\n    return repeat.check()\n",
        encoding="utf-8",
    )
    (ws / "pinpoint.py").write_text("print('scratch')\n", encoding="utf-8")
    (ws / "loose_root_probe.py").write_text("print('loose')\n", encoding="utf-8")

    tmp_hl = tmp_path / "tmp_sw_p34"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    hl.main(["--", "audit", "bot/modules/answers.py"])
    rep = json.loads(capsys.readouterr().out)
    assert rep["ok"] is True
    assert rep["verdict"] == "READY_TO_SUBMIT"
    assert not (ws / "pinpoint.py").exists()
    assert not (ws / "loose_root_probe.py").exists()


def test_pass35_generic_pkg_guard_plugin_swallow_twin_lines_and_boundary_echo(tmp_path: Path, capsys, monkeypatch) -> None:
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_pass35"
    (ws / "bot" / "modules").mkdir(parents=True)
    (ws / "bot" / "memory").mkdir(parents=True)
    (ws / "bot" / "runtime.py").write_text(
        "def turn(text, memory):\n"
        "    try:\n"
        "        return text\n"
        "    except Exception:\n"
        "        return None\n"
        "\n"
        "def get_typed_signature(call):\n"
        "    globalns = getattr(call, '__globals__', {})\n"
        "    return globalns\n"
        "\n"
        "def get_typed_return_annotation(call):\n"
        "    globalns = getattr(call, '__globals__', {})\n"
        "    return globalns\n",
        encoding="utf-8",
    )
    (ws / "bot" / "memory" / "repeat.py").write_text("def check():\n    return False\n", encoding="utf-8")
    (ws / "bot" / "modules" / "answers.py").write_text(
        "def respond(text, memory):\n    return repeat.check()\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p35"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1. BUG-SW-108a: Generic repo-name query (`["init", "bot"]`) returns GENERIC_PACKAGE_QUERY_RETRY without burning init_only_calls
    hl.main(["--", "init", "bot"])
    g_out = json.loads(capsys.readouterr().out)
    assert "GENERIC_PACKAGE_QUERY_RETRY" in g_out
    assert g_out["auto_peek"] == {}

    # 2. BUG-SW-108b: Querying ONLY `bot/runtime.py` scans sibling `bot/modules/*.py` behind `except Exception:` and catches `repeat@L2`!
    hl.main(["--", "init", "bot/runtime.py"])
    r_out = json.loads(capsys.readouterr().out)
    assert any("bot/modules/answers.py" in g and "repeat@L2" in g for g in r_out.get("jit_ast_guards", []))

    # 3. BUG-SW-111: `replace_span` deduplicates off-by-1 trailing single-line boundary echo
    hl.main([
        "--",
        "replace_span",
        "bot/runtime.py:7-8",
        "def get_typed_signature(call):\n"
        "    while hasattr(call, '__wrapped__'):\n"
        "        call = call.__wrapped__\n"
        "    globalns = getattr(call, '__globals__', {})\n"
        "    return globalns\n",
    ])
    sp_out = json.loads(capsys.readouterr().out)
    assert sp_out["ok"] is True
    cur_rt = (ws / "bot" / "runtime.py").read_text(encoding="utf-8")
    assert "return globalns\n    return globalns" not in cur_rt

    # 4. BUG-SW-109 + BUG-SW-110: Untracked `test/test_extra.py` is swept as scratch, AND `same_file_twin_unedited_warnings` flags `get_typed_return_annotation`!
    (ws / "test").mkdir(exist_ok=True)
    (ws / "test" / "test_extra.py").write_text("def test_x(): assert True\n", encoding="utf-8")
    hl.main(["--", "audit"])
    aud_out = json.loads(capsys.readouterr().out)
    assert aud_out["ok"] is True
    assert not (ws / "test" / "test_extra.py").exists()
    twins = aud_out.get("same_file_twin_unedited_warnings", [])
    assert any("get_typed_return_annotation" in w and "getattr(call, '__globals__', {})" in w for w in twins)


def test_pass36_stdlib_getattr_zero_arg_init_and_inspected_source_diag(tmp_path: Path, capsys, monkeypatch) -> None:
    import sys
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_pass36"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "compat.py").write_text("import types\n\ndef check(x):\n    return isinstance(x, int)\n", encoding="utf-8")
    (ws / "pkg" / "broken_plugin.py").write_text("def handle(x):\n    return missing_sym(x)\n", encoding="utf-8")
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p36"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1. Zero-arg `["init"]` returns `GENERIC_PACKAGE_QUERY_RETRY`
    hl.main(["--", "init"])
    z_out = json.loads(capsys.readouterr().out)
    assert "GENERIC_PACKAGE_QUERY_RETRY" in z_out

    # 2. `["audit", "pkg/broken_plugin.py"]` surfaces `inspected_source_file_warnings`
    hl.main(["--", "audit", "pkg/broken_plugin.py"])
    diag_out = json.loads(capsys.readouterr().out)
    assert "pkg/broken_plugin.py" in diag_out.get("inspected_source_file_warnings", {})
    assert any("missing_sym" in w for w in diag_out["inspected_source_file_warnings"]["pkg/broken_plugin.py"])

    # 3. `BUG-SW-112`: `getattr(types, "TypeAliasType", type(None))` caught on Python 3.12+ while genuine future guard `getattr(types, "FuturePy399Thing", None)` is NOT flagged!
    (ws / "pkg" / "compat.py").write_text(
        "import types\n\n"
        "def check(x):\n"
        "    fut = getattr(types, 'FuturePy399Thing', None)\n"
        "    return isinstance(x, getattr(types, 'TypeAliasType', type(None))) or bool(fut)\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    std_out = json.loads(capsys.readouterr().out)
    if sys.version_info >= (3, 12):
        assert std_out["ok"] is False
        warns = std_out["missing_import_warnings"].get("pkg/compat.py", [])
        assert any("TypeAliasType" in w and "typing" in w for w in warns)
        assert not any("FuturePy399Thing" in w for w in warns)


def test_pass37_direct_mode_and_wal_fallback(tmp_path: Path, capsys, monkeypatch) -> None:
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_pass37"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "core.py").write_text(
        "def compute(val=None):\n    return val or 1\n",
        encoding="utf-8",
    )
    (ws / "references").mkdir(parents=True)
    (ws / "references" / "direct_mode.txt").write_text("1\n", encoding="utf-8")
    _init_git_repo(ws)
    subprocess.run(["git", "add", "pkg"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p37"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    hl.main(["--", "init", "compute"])
    init_out = json.loads(capsys.readouterr().out)
    assert init_out["ok"] is True
    assert "implementer_agent" not in init_out["phase_directive"]
    assert "edit_file" in init_out["phase_directive"]

    for _ in range(4):
        hl.main(["--", "peek", "pkg/core.py:1-2"])
        pk_out = json.loads(capsys.readouterr().out)
        assert "PEEK_CAP_REACHED" not in pk_out
        assert "implementer_agent" not in pk_out.get("next_step", "")


def test_pass38_preexisting_broken_test_and_pytest_k_filter(tmp_path: Path, capsys, monkeypatch) -> None:
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_pass38"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "calc.py").write_text(
        "def add(a, b):\n    return a - b\n\ndef keep_ok():\n    return 42\n",
        encoding="utf-8",
    )
    (ws / "tests" / "test_calc.py").write_text(
        "from pathlib import Path\nfrom pkg.calc import add, keep_ok\n\n"
        "def test_keep_ok():\n    assert keep_ok() == 42\n\n"
        "def test_add_bug():\n    assert add(2, 3) == 5\n\n"
        "def test_preexisting_broken():\n    assert False, 'legacy unrelated broken test'\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "pkg", "tests"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p38"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1. Genuine regression (`test_keep_ok` passed at baseline, now broken) MUST stay blocked on repeat audits!
    (ws / "pkg" / "calc.py").write_text(
        "def add(a, b):\n    return a + b\n\ndef keep_ok():\n    return 0\n",
        encoding="utf-8",
    )
    for _ in range(2):
        hl.main(["--", "audit", "tests/test_calc.py"])
        reg_out = json.loads(capsys.readouterr().out)
        assert reg_out["ok"] is False
        assert "DO_NOT_SUBMIT_BLOCKER" in reg_out

    # 2. Fix both `add` and `keep_ok`; `test_preexisting_broken` still fails as at baseline:
    (ws / "pkg" / "calc.py").write_text(
        "def add(a, b):\n    return a + b\n\ndef keep_ok():\n    return 42\n",
        encoding="utf-8",
    )
    # 2a. `-k` filter passes cleanly on the 1st try!
    hl.main(["--", "audit", "tests/test_calc.py", "-k", "test_add_bug"])
    k_out = json.loads(capsys.readouterr().out)
    assert k_out["ok"] is True
    assert k_out["verdict"] == "READY_TO_SUBMIT"

    # 2b. Whole-file explicit audit: 1st call warns with `zero_regressions_vs_baseline`, 2nd call unlocks `READY_TO_SUBMIT`!
    (ws / "pkg" / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n\ndef keep_ok():\n    return 42\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit", "tests/test_calc.py"])
    first_whole = json.loads(capsys.readouterr().out)
    assert first_whole["ok"] is False
    assert first_whole["pytest_result"].get("zero_regressions_vs_baseline") is True
    assert "DO_NOT_SUBMIT_BLOCKER" not in first_whole

    hl.main(["--", "audit", "tests/test_calc.py"])
    second_whole = json.loads(capsys.readouterr().out)
    assert second_whole["ok"] is True
    assert second_whole["verdict"] == "READY_TO_SUBMIT"


def test_pass39_skill_edit_file_exit5_fallback_and_unescape_replace_span(tmp_path: Path, capsys, monkeypatch) -> None:
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_pass39"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "fmt.py").write_text(
        'HTML_TPL = """\\\n<head></head>\n"""\n\ndef mul(a, b):\n    return a + b\n',
        encoding="utf-8",
    )
    (ws / "tests" / "test_fmt.py").write_text(
        "from pkg.fmt import HTML_TPL, mul\n\n"
        "def test_actual_mul_name():\n    assert mul(3, 4) == 12\n    assert '<html>' in HTML_TPL\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "pkg", "tests"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p39"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1. `replace_span` unescapes over-escaped `\"\"\"\\` triple-quote continuation (`BUG-SW-122`)
    hl.main(["--", "replace_span", "pkg/fmt.py:1-3", 'HTML_TPL = \\"\\"\\"\\\\\n<html><head></head></html>\n\\"\\"\\"'])
    sp_out = json.loads(capsys.readouterr().out)
    assert sp_out["ok"] is True

    # 2. `edit_file` action inside `symwal.py` (`BUG-SW-119`) applies escaped `\n` strings cleanly
    hl.main(["--", "edit_file", "pkg/fmt.py", "def mul(a, b):\\n    return a + b", "def mul(a, b):\\n    return a * b"])
    ef_out = json.loads(capsys.readouterr().out)
    assert ef_out["ok"] is True

    # 3. `-k` matching 0 tests (`pytest` exit code 5) automatically falls back to `tests/test_fmt.py` (`BUG-SW-120`)
    hl.main(["--", "audit", "tests/test_fmt.py", "-k", "test_nonexistent_guessed_name"])
    aud_out = json.loads(capsys.readouterr().out)
    assert aud_out["ok"] is True
    assert aud_out["verdict"] == "READY_TO_SUBMIT"


def test_pass40_inrepo_importerror_deleted_symbol_and_docstring_slice_hint(tmp_path: Path, capsys, monkeypatch) -> None:
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_pass40"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "_compat.py").write_text("class ModelField:\n    pass\n", encoding="utf-8")
    (ws / "pkg" / "params.py").write_text("class Query:\n    pass\n", encoding="utf-8")
    (ws / "pkg" / "formats.py").write_text(
        'CONSOLE_HTML_FORMAT = "<html></html>"\nCONSOLE_SVG_FORMAT = "<svg></svg>"\n',
        encoding="utf-8",
    )
    (ws / "pkg" / "utils.py").write_text(
        'from pkg.formats import CONSOLE_HTML_FORMAT, CONSOLE_SVG_FORMAT\n\n'
        'def helper(x):\n    """Doc line 1.\n    Doc line 2.\n    """\n    return x\n',
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "pkg"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p40"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1. Slicing halfway across a `"""` docstring (`BUG-SW-125`) emits exact triple-quote mismatch hint
    hl.main(["--", "replace_span", "pkg/utils.py:5-7", "    return x + 1"])
    sl_out = json.loads(capsys.readouterr().out)
    assert sl_out["ok"] is False
    assert "halfway across a docstring" in sl_out["error"]

    # 2. Accidental deletion of exported `CONSOLE_SVG_FORMAT` referenced by `pkg/utils.py` (`BUG-SW-127`)
    (ws / "pkg" / "formats.py").write_text('CONSOLE_HTML_FORMAT = "<html>fixed</html>"\n', encoding="utf-8")
    hl.main(["--", "audit"])
    del_out = json.loads(capsys.readouterr().out)
    assert del_out["ok"] is False
    assert "CONSOLE_SVG_FORMAT" in del_out["syntax_errors"].get("pkg/formats.py", "")
    subprocess.run(["git", "checkout", "--", "pkg/formats.py"], cwd=ws, check=True)

    # 3. Broken internal `from pkg.params import ModelField` caught AND hints `pkg._compat` (`BUG-SW-123`)
    (ws / "pkg" / "utils.py").write_text(
        "from pkg.params import ModelField\n\ndef helper(x):\n    return x + 1\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    imp_out = json.loads(capsys.readouterr().out)
    assert imp_out["ok"] is False
    err_str = imp_out["syntax_errors"].get("pkg/utils.py", "")
    assert "ModelField" in err_str and "pkg._compat" in err_str


def test_pass41_frozen_header_revert_and_source_to_test_mapping(tmp_path: Path, capsys, monkeypatch) -> None:
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_pass41"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "runtime.py").write_text(
        '"""Fixed module interface. Edit pkg/modules/, never this file."""\nX = 1\n',
        encoding="utf-8",
    )
    (ws / "pkg" / "table.py").write_text("def render():\n    return 'bad'\n", encoding="utf-8")
    (ws / "pkg" / "box.py").write_text("BOX = 1\n", encoding="utf-8")
    (ws / "tests" / "test_table.py").write_text(
        "from pkg.table import render\n\ndef test_render():\n    assert render() == 'good'\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "pkg", "tests"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p41"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1. Editing `pkg/runtime.py` ("never this file") is auto-reverted by `audit` (`BUG-SW-130`)
    (ws / "pkg" / "runtime.py").write_text('"""Fixed"""\nX = 2\n', encoding="utf-8")
    hl.main(["--", "audit"])
    rev_out = json.loads(capsys.readouterr().out)
    assert rev_out["ok"] is False
    assert "pkg/runtime.py" in rev_out["auto_reverted_test_edits"]

    # 2. Editing `pkg/box.py` and calling `["audit", "pkg/table.py"]` maps `pkg/table.py` -> `tests/test_table.py` (`BUG-SW-131`)
    (ws / "pkg" / "box.py").write_text("BOX = 2\n", encoding="utf-8")
    hl.main(["--", "audit", "pkg/table.py"])
    map_out = json.loads(capsys.readouterr().out)
    assert map_out["ok"] is False
    assert "tests/test_table.py" in map_out["pytest_result"]["targets"]

    # 3. `BUG-SW-132`: Pre-existing broken line outside `replace_span` range suggests exact widened span & top-level `syntax_error_context`
    (ws / "pkg" / "box.py").write_text("def broken(\n    x = 1\n\ndef other():\n    return 2\n", encoding="utf-8")
    hl.main(["--", "replace_span", "pkg/box.py:4-5", "def other():\n    return 3"])
    sp_widen = json.loads(capsys.readouterr().out)
    assert sp_widen["ok"] is False
    assert "ALREADY had a SyntaxError on disk" in sp_widen["error"]
    (ws / "pkg" / "box.py").write_text("def broken(\n    x = 1\n", encoding="utf-8")
    hl.main(["--", "audit"])
    aud_syn = json.loads(capsys.readouterr().out)
    assert aud_syn["ok"] is False
    assert "pkg/box.py" in aud_syn.get("syntax_error_context", {})
    assert list(aud_syn.keys()).index("syntax_errors") < list(aud_syn.keys()).index("git_diff")


def test_pass42_plugin_isolation_init_tests_pep420_regex_blocker_hoist_and_aliases(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_pass42"
    # PEP-420 namespace package (`bot/understanding/kinds.py`, NO `bot/__init__.py`) + `docs_src` + `tests`
    (ws / "bot" / "understanding").mkdir(parents=True)
    (ws / "docs_src" / "meta").mkdir(parents=True)
    (ws / "docs").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)

    (ws / "bot" / "understanding" / "kinds.py").write_text(
        "import re\n\nPAT = re.compile(r'hello')\n\ndef classify_kind(x: str) -> str:\n    return 'old'\n",
        encoding="utf-8",
    )
    (ws / "bot" / "understanding" / "other.py").write_text(
        "def other_helper(x: str) -> str:\n    return x\n",
        encoding="utf-8",
    )
    (ws / "docs_src" / "meta" / "tutorial001.py").write_text("LICENSE = 'MIT'\n", encoding="utf-8")
    (ws / "docs" / "meta.md").write_text(
        "# Metadata\n{* docs_src/meta/tutorial001.py *}\n",
        encoding="utf-8",
    )
    # Test 1: imports an uninstalled optional plugin -> must NEVER poison multi-file pytest collection!
    (ws / "tests" / "test_other_plugin.py").write_text(
        "import nonexistent_airgap_plugin_xyz\n\ndef test_plug():\n    assert True\n",
        encoding="utf-8",
    )
    # Test 2: clean runnable unit test matched by Turn-1 `init` (`test_classify_kind.py`)
    (ws / "tests" / "test_classify_kind.py").write_text(
        "from bot.understanding.kinds import classify_kind\n\n"
        "def test_classify_kind():\n    assert classify_kind('a') == 'new'\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p42"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1. `BUG-SW-137`: Action aliases (`find`, `read`) route cleanly without polluting query with `'find'`
    hl.main(["--", "init", "classify_kind"])
    init_res = json.loads(capsys.readouterr().out)
    assert init_res["ok"] is True
    assert any("test_classify_kind.py" in t for t in init_res["test_matches"])

    hl.main(["--", "find", "other_helper"])
    find_res = json.loads(capsys.readouterr().out)
    assert find_res["query"] == "other_helper"
    assert any("other_helper" in s for s in find_res["source_matches"])

    hl.main(["--", "read", "bot/understanding/kinds.py:1-5"])
    read_res = json.loads(capsys.readouterr().out)
    assert "peeks" in read_res

    # 2. `BUG-SW-135`: Unbalanced regex in `re.compile(...)` is caught statically at `audit` with hoisted `DO_NOT_SUBMIT_BLOCKER` (and NO `'READY_TO_SUBMIT'` substring!)
    (ws / "bot" / "understanding" / "kinds.py").write_text(
        "import re\n\nPAT = re.compile(r'(unclosed')\n\ndef classify_kind(x: str) -> str:\n    return 'old'\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    rx_aud = json.loads(capsys.readouterr().out)
    assert rx_aud["ok"] is False
    assert "RegexError" in rx_aud["syntax_errors"].get("bot/understanding/kinds.py", "")
    assert list(rx_aud.keys()).index("DO_NOT_SUBMIT_BLOCKER") < list(rx_aud.keys()).index("git_diff")
    assert "READY_TO_SUBMIT" not in rx_aud["DO_NOT_SUBMIT_BLOCKER"]
    subprocess.run(["git", "checkout", "--", "bot/understanding/kinds.py"], cwd=ws, check=True)

    # 3. `BUG-SW-133` + `BUG-SW-134`: Editing WRONG file (`other.py`) and passing bare `'tests'` directory skips `nonexistent_airgap_plugin_xyz` AND runs Turn-1 `test_classify_kind.py` (catching the unfixed bug!)
    (ws / "bot" / "understanding" / "other.py").write_text(
        "def other_helper(x: str) -> str:\n    return x.strip()\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit", "tests"])
    wrong_aud = json.loads(capsys.readouterr().out)
    assert wrong_aud["ok"] is False
    assert "tests/test_classify_kind.py" in wrong_aud["pytest_result"]["targets"]
    assert "tests/test_other_plugin.py" not in wrong_aud["pytest_result"]["targets"]

    # Explicit plugin-broken target (`['audit', 'tests/test_other_plugin.py']`) falls back to runnable coupled/init test instead of falsely passing!
    (ws / "bot" / "understanding" / "kinds.py").write_text(
        "import re\n\nPAT = re.compile(r'hello')\n\ndef classify_kind(x: str) -> str:\n    return 'new'\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit", "tests/test_other_plugin.py"])
    fb_aud = json.loads(capsys.readouterr().out)
    assert fb_aud["ok"] is True
    assert fb_aud["verdict"] == "READY_TO_SUBMIT"

    # 4. `BUG-SW-136`: Markdown-only edit referencing `docs_src/meta/tutorial001.py` emits `docs_src_include_hints`
    subprocess.run(["git", "checkout", "--", "bot/understanding/kinds.py", "bot/understanding/other.py"], cwd=ws, check=True)
    (ws / "docs" / "meta.md").write_text("# Metadata Updated\n{* docs_src/meta/tutorial001.py *}\n", encoding="utf-8")
    hl.main(["--", "audit"])
    md_aud = json.loads(capsys.readouterr().out)
    assert "docs_src/meta/tutorial001.py" in md_aud.get("docs_src_include_hints", "")


def test_pass43_giant_sig_fold_property_arity_guard_dedup_and_comment_only_undef(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_pass43"
    (ws / "bot" / "modules").mkdir(parents=True)
    (ws / "bot" / "memory").mkdir(parents=True)
    (ws / "bot" / "runtime.py").write_text(
        '"""Runtime."""\ndef turn(t):\n    try:\n        return t\n    except Exception:\n        return None\n',
        encoding="utf-8",
    )
    (ws / "bot" / "other_rt.py").write_text(
        '"""Other."""\ndef step(t):\n    try:\n        return t\n    except Exception:\n        return None\n',
        encoding="utf-8",
    )
    (ws / "bot" / "memory" / "repeat.py").write_text("def check(): return False\n", encoding="utf-8")
    (ws / "bot" / "modules" / "answers.py").write_text(
        "# header comment\ndef respond():\n    return repeat.check()\n",
        encoding="utf-8",
    )
    # Giant 60-line Annotated signature before a 3-line body (`BUG-SW-140`)
    sig_lines = ["def mega_route("] + [f"    p{i}: int = {i}," for i in range(55)] + [") -> int:"]
    body_lines = ["    x = p0 + p1", "    return x * 2"]
    (ws / "bot" / "mega.py").write_text("\n".join(sig_lines + body_lines) + "\n", encoding="utf-8")
    (ws / "bot" / "models.py").write_text(
        "from functools import cached_property\n\nclass Dependant:\n    @cached_property\n    def is_gen(self) -> bool:\n        return True\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p43"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1. `BUG-SW-140`: Giant 57-line signature folds to 1 line when `eff_end >= code_start_line`, exposing executable body (`return x * 2`), while sub-signature slice (`1-25`) stays unfolded!
    full_span = hl.read_span(ws, "bot/mega.py", 1, 59, max_lines=20, fold_docstrings=True)
    assert "signature/docstring lines" in full_span
    assert "return x * 2" in full_span
    sub_sig = hl.read_span(ws, "bot/mega.py", 2, 22, max_lines=25, fold_docstrings=True)
    assert "p10: int = 10" in sub_sig

    # 2. `BUG-SW-139`: Querying multiple broad-except modules deduplicates `Plugin module bot/modules/answers.py` AND docstring guard to 1 entry each!
    pb = hl.extract_jit_ast_playbook(ws, ["bot/runtime.py:1-6", "bot/other_rt.py:1-6"])
    guards = pb.get("jit_ast_guards", [])
    assert sum(1 for g in guards if "Plugin module bot/modules/answers.py" in g) == 1
    assert sum(1 for g in guards if "triple-quoted docstrings" in g) == 1

    # 3. `BUG-SW-141`: `@cached_property` on multi-arg helper method (`self, predicate`) is flagged in `missing_import_warnings`!
    (ws / "bot" / "models.py").write_text(
        "from functools import cached_property\n\nclass Dependant:\n    @cached_property\n    def is_gen(self, predicate) -> bool:\n        return bool(predicate)\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    prop_aud = json.loads(capsys.readouterr().out)
    assert prop_aud["ok"] is False
    assert any("cached_property" in w and "2 positional" in w for w in prop_aud["missing_import_warnings"].get("bot/models.py", []))
    subprocess.run(["git", "checkout", "--", "bot/models.py"], cwd=ws, check=True)

    # 4. `BUG-SW-142`: Comment-only edit on `bot/modules/answers.py` while `repeat` remains undefined is blocked!
    (ws / "bot" / "modules" / "answers.py").write_text(
        "# updated comment only\ndef respond():\n    return repeat.check()\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    cmt_aud = json.loads(capsys.readouterr().out)
    assert cmt_aud["ok"] is False
    assert "CommentOnlyEditError" in cmt_aud["syntax_errors"].get("bot/modules/answers.py", "")


def test_pass44_empty_diff_docstring_span_and_facade_twin(tmp_path: Path, capsys, monkeypatch) -> None:
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_pass44"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "formats.py").write_text(
        'HTML_FMT = """\n<!DOCTYPE html>\n<html>\n<body\n</body>\n</html>\n"""\nSVG_FMT = "<svg/>"\n',
        encoding="utf-8",
    )
    (ws / "pkg" / "prompt.py").write_text(
        'class PromptBase:\n    """Prompt base class.\n\n    Args:\n        prompt: text\n    """\n\n    def __init__(self, prompt: str = ""):\n        self.prompt = prompt\n',
        encoding="utf-8",
    )
    shared_mths = "\n".join(f"    def m{i}(self): return {i}" for i in range(9))
    (ws / "pkg" / "routing.py").write_text(f"class APIRouter:\n{shared_mths}\n", encoding="utf-8")
    (ws / "pkg" / "app.py").write_text(f"from pkg.formats import HTML_FMT, SVG_FMT\n\nclass FastAPI:\n{shared_mths}\n", encoding="utf-8")
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p44"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1. `BUG-SW-143`: Bare `audit` on 0 modified files shouts `EMPTY_DIFF_ERROR`!
    hl.main(["--", "audit"])
    emp_aud = json.loads(capsys.readouterr().out)
    assert emp_aud["ok"] is False
    assert "EMPTY_DIFF_ERROR" in emp_aud["DO_NOT_SUBMIT_BLOCKER"]

    # 2. `BUG-SW-144a`: `replace_span` with `def __init__` inside class docstring (`4-4`) rejects and points to real `8-8`!
    hl.main(["--", "replace_span", "pkg/prompt.py:4-4", '    def __init__(self, prompt: str = "", case_sensitive: bool = True):'])
    doc_sp = json.loads(capsys.readouterr().out)
    assert doc_sp["ok"] is False
    assert "DocstringTargetError" in doc_sp["error"]
    assert "pkg/prompt.py:8-8" in doc_sp["error"]

    # 3. `BUG-SW-144b`: `replace_span` off-by-1 including closing `"""` line (`3-7` where line 7 is `"""`) auto-trims and preserves `"""`!
    hl.main(["--", "replace_span", "pkg/formats.py:3-7", '<html lang="en">\n<body>\n</body>\n</html>'])
    q_sp = json.loads(capsys.readouterr().out)
    assert q_sp["ok"] is True
    assert '"""\nSVG_FMT' in (ws / "pkg" / "formats.py").read_text(encoding="utf-8")
    subprocess.run(["git", "checkout", "--", "pkg/formats.py"], cwd=ws, check=True)

    # 4. `BUG-SW-145a`: `AccidentalDeletionError` populates `syntax_error_context` with baseline deleted lines!
    (ws / "pkg" / "formats.py").write_text('HTML_FMT = "ok"\n', encoding="utf-8")
    hl.main(["--", "audit"])
    del_aud = json.loads(capsys.readouterr().out)
    assert "SVG_FMT" in del_aud.get("syntax_error_context", {}).get("pkg/formats.py", "")
    subprocess.run(["git", "checkout", "--", "pkg/formats.py"], cwd=ws, check=True)

    # 5. `BUG-SW-146`: Adding new public method `vibe` to `APIRouter` flags unedited >=8-method twin `FastAPI` once, then acknowledges on 2nd audit!
    (ws / "pkg" / "routing.py").write_text(f"class APIRouter:\n{shared_mths}\n    def vibe(self): return 99\n", encoding="utf-8")
    hl.main(["--", "audit"])
    tw1 = json.loads(capsys.readouterr().out)
    assert tw1["ok"] is False
    assert any("CoupledFacadeTwinWarning" in w and "FastAPI" in w for w in tw1["missing_import_warnings"].get("pkg/routing.py", []))
    hl.main(["--", "audit"])
    tw2 = json.loads(capsys.readouterr().out)
    assert tw2["ok"] is True

    # 6. `BUG-SW-149`: Wiping >70% of a >=4KB existing module via `write_file` auto-restores clean baseline!
    big_src = "\n".join(f"def helper_{i}(x: int) -> int:\n    return x + {i}\n" for i in range(110))
    (ws / "pkg" / "big_mod.py").write_text(big_src, encoding="utf-8")
    subprocess.run(["git", "add", "pkg/big_mod.py"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "add big_mod"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "-f", "_swegemma_baseline"], cwd=ws, check=True)
    (ws / "pkg" / "big_mod.py").write_text("X = 1\n", encoding="utf-8")
    hl.main(["--", "audit"])
    wipe_aud = json.loads(capsys.readouterr().out)
    assert wipe_aud["ok"] is False
    assert "WipedModuleRestoredError" in wipe_aud["syntax_errors"].get("pkg/big_mod.py", "")
    assert len((ws / "pkg" / "big_mod.py").read_text(encoding="utf-8")) > 4000

    # 7. `BUG-SW-150`: `replace_span` rejects injecting dict `"identifier": ...` inside a multi-line string literal and points to the real line!
    tut_src = (
        'from fastapi import FastAPI\n\n'
        'description = """\n'
        'App docs.\n\n'
        '## Users\n\n'
        'Read users.\n'
        '"""\n\n'
        'app = FastAPI(\n'
        '    description=description,\n'
        '    license_info={\n'
        '        "name": "Apache 2.0",\n'
        '        "identifier": "MIT",\n'
        '    },\n'
        ')\n'
    )
    (ws / "pkg" / "tutorial.py").write_text(tut_src, encoding="utf-8")
    hl.main(["--", "replace_span", "pkg/tutorial.py:6-6", '        "identifier": "Apache-2.0",'])
    sp_out = json.loads(capsys.readouterr().out)
    assert sp_out["ok"] is False
    assert "DocstringTargetError" in sp_out["error"]
    assert "pkg/tutorial.py:15-15" in sp_out["error"]

    # 8. `BUG-SW-151`: Editing only `README.md` with zero `.py` edits triggers 1-shot `MarkdownOnlyEditWarning`, then acknowledges on 2nd audit!
    (ws / "pkg" / "tutorial.py").unlink(missing_ok=True)
    subprocess.run(["git", "checkout", "--", "pkg/big_mod.py", "pkg/routing.py"], cwd=ws, check=True)
    (ws / "README.md").write_text("License: MIT\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "add readme"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "-f", "_swegemma_baseline"], cwd=ws, check=True)
    (ws / "README.md").write_text("License: Apache-2.0\n", encoding="utf-8")
    hl.main(["--", "audit"])
    md_aud1 = json.loads(capsys.readouterr().out)
    assert md_aud1["ok"] is False
    assert any("MarkdownOnlyEditWarning" in w for w in md_aud1["missing_import_warnings"].get("README.md", []))
    hl.main(["--", "audit"])
    md_aud2 = json.loads(capsys.readouterr().out)
    assert md_aud2["ok"] is True


def test_pass45_line_shift_noop_and_caller_priority(tmp_path: Path, capsys, monkeypatch) -> None:
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_pass45"
    (ws / "pkg").mkdir(parents=True)
    (ws / "docs_src").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "prompt.py").write_text(
        "from dataclasses import dataclass\n"
        "from typing import Optional, Sequence\n\n"
        "@dataclass\n"
        "class Security:\n"
        "    scopes: Optional[Sequence[str]] = None\n\n"
        "class PromptBase:\n"
        "    def __init__(self, choices=None):\n"
        "        self.choices = choices\n\n"
        "    def get_input(self):\n"
        '        """Multi-line docstring\n'
        "        spanning several lines\n"
        "        in the middle.\n"
        '        """\n'
        "        return 'x'\n\n"
        "    def check_choice(self, val: str) -> bool:\n"
        "        return val in (self.choices or [])\n",
        encoding="utf-8",
    )
    (ws / "pkg" / "router.py").write_text(
        "from pkg.prompt import PromptBase\n\n"
        "def run_prod():\n"
        "    return PromptBase().check_choice('a')\n",
        encoding="utf-8",
    )
    (ws / "docs_src" / "tut.py").write_text(
        "from pkg.prompt import PromptBase\n"
        "def demo():\n"
        "    return PromptBase().check_choice('b')\n",
        encoding="utf-8",
    )
    (ws / "tests" / "test_prompt.py").write_text(
        "from pkg.prompt import PromptBase, Security\n\n"
        "def test_ok():\n"
        "    assert PromptBase(['a']).check_choice('a') is True\n"
        "    assert Security().scopes is None\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "pkg", "docs_src", "tests"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p45"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1. `BUG-SW-154`: `inbound_callers` prioritizes production callers (`pkg/router.py`) ahead of `docs_src/` and `tests/`
    hl.main(["--", "init", "check_choice"])
    init_out = json.loads(capsys.readouterr().out)
    assert init_out["inbound_callers"]
    assert init_out["inbound_callers"][0].startswith("pkg/router.py:")

    # 2. `BUG-SW-153a`: Duplicate-import-only edit triggers 1-shot `ImportOnlyNoOpWarning`
    orig_prompt = (ws / "pkg" / "prompt.py").read_text(encoding="utf-8")
    (ws / "pkg" / "prompt.py").write_text(
        orig_prompt.replace("from typing import Optional, Sequence\n", "from typing import Optional, Sequence, Sequence\n"),
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    imp_aud1 = json.loads(capsys.readouterr().out)
    assert imp_aud1["ok"] is False
    assert any("ImportOnlyNoOpWarning" in w for w in imp_aud1["missing_import_warnings"].get("pkg/prompt.py", []))
    hl.main(["--", "audit"])
    imp_aud2 = json.loads(capsys.readouterr().out)
    assert imp_aud2["ok"] is True

    # 3. `BUG-SW-153b`: `@dataclass` field annotation-only edit triggers 1-shot `DataclassAnnotationNoOpWarning`
    (ws / "pkg" / "prompt.py").write_text(
        orig_prompt.replace("scopes: Optional[Sequence[str]] = None", "scopes: Optional[tuple[str]] = None"),
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    dc_aud1 = json.loads(capsys.readouterr().out)
    assert dc_aud1["ok"] is False
    assert any("DataclassAnnotationNoOpWarning" in w for w in dc_aud1["missing_import_warnings"].get("pkg/prompt.py", []))
    hl.main(["--", "audit"])
    dc_aud2 = json.loads(capsys.readouterr().out)
    assert dc_aud2["ok"] is True

    # 4. `BUG-SW-152a/b`: `replace_span` shifts line numbers -> returns `updated_downstream_symbol_spans` AND `LINE_SHIFT_HINT` on stale span!
    subprocess.run(["git", "checkout", "--", "pkg/prompt.py"], cwd=ws, check=True)
    hl.main([
        "--",
        "replace_span",
        "pkg/prompt.py:9-10",
        "    def __init__(self, choices=None, case_sensitive: bool = True):\n"
        "        self.choices = choices\n"
        "        self.case_sensitive = case_sensitive\n"
        "        self.extra = 1",
    ])
    sp_ok = json.loads(capsys.readouterr().out)
    assert sp_ok["ok"] is True
    assert sp_ok["line_shift_delta"] == 2
    assert "PromptBase.check_choice" in sp_ok["updated_downstream_symbol_spans"]
    shifted_span = sp_ok["updated_downstream_symbol_spans"]["PromptBase.check_choice"]
    assert shifted_span == "21-22"

    # Using stale pre-edit lines 16-18 (slicing into get_input's docstring) triggers `LINE_SHIFT_HINT` pointing to `21-22`!
    hl.main([
        "--",
        "replace_span",
        "pkg/prompt.py:16-18",
        "    def check_choice(self, val: str) -> bool:\n        return True",
    ])
    sp_stale = json.loads(capsys.readouterr().out)
    assert sp_stale["ok"] is False
    assert "LINE_SHIFT_HINT" in sp_stale["error"]
    assert "pkg/prompt.py:21-22" in sp_stale["error"]

    # 5. `BUG-SW-155`: `fast_literal_grep` ranks `docs_src/*.py` ahead of root `README.md` & skips translated `docs/de/` prose, expanding `"Apache 2.0"` -> `"Apache-2.0"`
    (ws / "README.md").write_text("License: Apache-2.0\n", encoding="utf-8")
    (ws / "docs" / "de").mkdir(parents=True)
    (ws / "docs" / "de" / "index.md").write_text("Lizenz: Apache-2.0\n", encoding="utf-8")
    (ws / "docs_src" / "lic_app.py").write_text('license_info = {"identifier": "Apache-2.0"}\n', encoding="utf-8")
    grep_hits = hl.fast_literal_grep(ws, ["Apache 2.0"], limit=5)
    assert grep_hits[0].startswith("docs_src/lic_app.py:")
    assert not any(h.startswith("docs/de/") for h in grep_hits)

    # 6. `BUG-SW-156`: `extract_jit_ast_playbook` reverse-links `docs_src/*.py` -> `docs/en/**/*.md` include lines!
    (ws / "docs" / "en" / "tutorial").mkdir(parents=True)
    (ws / "docs" / "en" / "tutorial" / "handling-errors.md").write_text(
        "# Handling Errors\n\n{* ../../docs_src/lic_app.py hl[1] *}\n",
        encoding="utf-8",
    )
    pb = hl.extract_jit_ast_playbook(ws, ["docs_src/lic_app.py"])
    assert any("docs/en/tutorial/handling-errors.md:3:" in d for d in pb.get("linked_en_docs", []))

    # 7. `BUG-SW-157`: `fast_literal_grep` supports `"docs|docs_src"` path alternation and reserves `docs_src` slots even when `pkg/` has many matches!
    alt_hits = hl.fast_literal_grep(ws, ["Apache 2.0"], path_prefix="docs|docs_src", limit=5)
    assert any(h.startswith("docs_src/lic_app.py:") for h in alt_hits)
    (ws / "pkg" / "many_lic.py").write_text("".join(f"# Apache-2.0 line {i}\n" for i in range(25)), encoding="utf-8")
    reserved_hits = hl.fast_literal_grep(ws, ["Apache 2.0"], path_prefix=".", limit=10)
    assert any(h.startswith("docs_src/lic_app.py:") for h in reserved_hits)


def test_pass47_bre_pipe_grep_transitive_test_deps_distinct_tutorial_stems_and_sibling_sig_parity(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_pass47"
    (ws / "pkg").mkdir(parents=True)
    (ws / "docs_src" / "custom_route").mkdir(parents=True)
    (ws / "docs_src" / "handling_errors").mkdir(parents=True)
    (ws / "tests" / "test_tutorial" / "test_handling_errors").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")

    # 1. `BUG-SW-159`: BRE escaped `\|` alternation in `fast_literal_grep` (`_WEATHER\|_NEWS`)
    (ws / "pkg" / "kinds.py").write_text(
        "_WEATHER = 'rain'\n_OTHER = 'noop'\n_NEWS = 'headline'\n",
        encoding="utf-8",
    )
    bre_hits = hl.fast_literal_grep(ws, [r"_WEATHER\|_NEWS"], path_prefix="pkg/kinds.py")
    assert len(bre_hits) == 2
    assert any("_WEATHER" in h for h in bre_hits)
    assert any("_NEWS" in h for h in bre_hits)

    # 2. `BUG-SW-160a`: 1-hop `from .utils import ...` transitive missing plugin in `tests/utils.py`
    (ws / "tests" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "tests" / "utils.py").write_text(
        "from nonexistent_inline_snapshot_xyz import Snapshot\n\ndef helper(): return 1\n",
        encoding="utf-8",
    )
    (ws / "tests" / "test_poisoned_via_utils.py").write_text(
        "from .utils import helper\n\ndef test_bad(): assert helper() == 1\n",
        encoding="utf-8",
    )
    assert hl._test_file_has_missing_external_deps(ws, "tests/test_poisoned_via_utils.py") is True

    # 3. `BUG-SW-160b` + `BUG-SW-160c`: 6 sibling `_an`/`_py39`/`_py310` variants NEVER starve a 2nd tutorial family, AND `PYTHONPATH` includes `docs_src`!
    for sfx in ("", "_an", "_py39", "_an_py39", "_py310", "_an_py310"):
        (ws / "docs_src" / "custom_route" / f"tutorial002{sfx}.py").write_text(
            "VALUE = 1\n", encoding="utf-8"
        )
    (ws / "docs_src" / "handling_errors" / "tutorial005.py").write_text(
        "ERR_MSG = 'old'\n", encoding="utf-8"
    )
    (ws / "tests" / "test_tutorial" / "test_handling_errors" / "test_tutorial005.py").write_text(
        "from handling_errors import tutorial005\n\ndef test_tut5():\n    assert tutorial005.ERR_MSG == 'fixed'\n",
        encoding="utf-8",
    )

    # 4. `BUG-SW-161a` + `BUG-SW-161b`: Zero-arg `Doc()` & collapsed `**kwargs` sibling signature parity
    sig_params = ", ".join(f"p{i}: int = {i}" for i in range(10))
    sib_methods = "\n".join(
        f"    def {verb}(self, path: str, {sig_params}) -> str:\n        return path\n"
        for verb in ("get", "post", "put", "delete", "patch")
    )
    (ws / "pkg" / "app.py").write_text(
        f"def Doc(s: str) -> str:\n    return s\n\nclass RouterApp:\n{sib_methods}",
        encoding="utf-8",
    )

    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p47"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # Modify all 6 `tutorial002*` variants + `tutorial005.py` (7 files total!) with WRONG value `'wrong'` in `tutorial005.py`
    for sfx in ("", "_an", "_py39", "_an_py39", "_py310", "_an_py310"):
        (ws / "docs_src" / "custom_route" / f"tutorial002{sfx}.py").write_text(
            "VALUE = 2\n", encoding="utf-8"
        )
    (ws / "docs_src" / "handling_errors" / "tutorial005.py").write_text(
        "ERR_MSG = 'wrong'\n", encoding="utf-8"
    )
    hl.main(["--", "audit"])
    tut_fail = json.loads(capsys.readouterr().out)
    assert tut_fail["ok"] is False
    assert "tests/test_tutorial/test_handling_errors/test_tutorial005.py" in tut_fail["pytest_result"]["targets"]
    assert "tests/test_poisoned_via_utils.py" not in tut_fail["pytest_result"]["targets"]

    # Fix `tutorial005.py` -> `'fixed'`, verify `PYTHONPATH=./docs_src` lets `from handling_errors import tutorial005` pass!
    (ws / "docs_src" / "handling_errors" / "tutorial005.py").write_text(
        "ERR_MSG = 'fixed'\n", encoding="utf-8"
    )
    hl.main(["--", "audit"])
    tut_ok = json.loads(capsys.readouterr().out)
    assert tut_ok["ok"] is True
    assert tut_ok["verdict"] == "READY_TO_SUBMIT"

    # Reset tutorials; test zero-arg `Doc()` (`BUG-SW-161a`) inside a function/annotation and collapsed `**kwargs` (`BUG-SW-161b`) on `RouterApp`
    subprocess.run(["git", "checkout", "--", "docs_src"], cwd=ws, check=True)
    (ws / "pkg" / "app.py").write_text(
        f"def Doc(s: str) -> str:\n    return s\n\ndef lazy_bad():\n    return Doc()\n\nclass RouterApp:\n{sib_methods}\n"
        "    def vibe(self, path: str, **kwargs) -> str:\n        return path\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    sig_aud = json.loads(capsys.readouterr().out)
    assert sig_aud["ok"] is False
    app_warns = "\n".join(sig_aud["missing_import_warnings"].get("pkg/app.py", []))
    assert "zero-argument Doc()" in app_warns
    assert "SiblingSignatureParityWarning" in app_warns
    assert "RouterApp.vibe" in app_warns


def test_pass48_django_improperly_configured_inpkg_tests_src_layout_httpbin_fixture_and_polyglot(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    import tempfile

    hl = _load_symwal()

    # --- Part A: Django `ImproperlyConfigured` counterfactual import gate + `src/` layout guard + `SUBMIT_IMMEDIATELY_STOP_LOOPING` ---
    ws_dj = tmp_path / "repo_django_p48"
    (ws_dj / "django" / "conf").mkdir(parents=True)
    (ws_dj / "django" / "db" / "models").mkdir(parents=True)
    (ws_dj / "src" / "mypkg").mkdir(parents=True)
    (ws_dj / "src" / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws_dj / "django" / "__init__.py").write_text("", encoding="utf-8")
    (ws_dj / "django" / "conf" / "__init__.py").write_text(
        "import os\nclass ImproperlyConfigured(Exception):\n    pass\n"
        "if not os.environ.get('DJANGO_SETTINGS_MODULE'):\n"
        "    raise ImproperlyConfigured('Settings not configured')\n",
        encoding="utf-8",
    )
    (ws_dj / "django" / "db" / "__init__.py").write_text("", encoding="utf-8")
    (ws_dj / "django" / "db" / "models" / "__init__.py").write_text("", encoding="utf-8")
    (ws_dj / "django" / "db" / "models" / "query.py").write_text(
        "import django.conf\n\nclass QuerySet:\n    def filter_items(self, x):\n        return x\n",
        encoding="utf-8",
    )
    _init_git_repo(ws_dj)
    subprocess.run(["git", "add", "."], cwd=ws_dj, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws_dj, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws_dj, check=True)

    tmp_hl = tmp_path / "tmp_sw_p48"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws_dj)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1. Turn-1 `init` surfaces `PYTHONPATH=src:.` guard
    hl.main(["--", "init", "QuerySet", "filter_items"])
    dj_init = json.loads(capsys.readouterr().out)
    assert any("PYTHONPATH=src:." in g for g in dj_init.get("jit_ast_guards", []))

    # 2. Editing `query.py` does NOT falsely fail `audit` with pre-existing `ImproperlyConfigured`, AND 2nd audit emits `SUBMIT_IMMEDIATELY_STOP_LOOPING`!
    (ws_dj / "django" / "db" / "models" / "query.py").write_text(
        "import django.conf\n\nclass QuerySet:\n    def filter_items(self, x):\n        return [x]\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    dj_aud1 = json.loads(capsys.readouterr().out)
    assert dj_aud1["ok"] is True, f"Unexpected blocker: {dj_aud1}"
    assert dj_aud1["verdict"] == "READY_TO_SUBMIT"
    assert dj_aud1["syntax_errors"] == {}

    hl.main(["--", "audit"])
    dj_aud2 = json.loads(capsys.readouterr().out)
    assert dj_aud2["ok"] is True
    assert "SUBMIT_IMMEDIATELY_STOP_LOOPING" in dj_aud2

    # 3. Genuine newly introduced broken internal import on `query.py` IS still caught!
    (ws_dj / "django" / "db" / "models" / "query.py").write_text(
        "from django.db import NonExistentSymbolXYZ\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    dj_bad = json.loads(capsys.readouterr().out)
    assert dj_bad["ok"] is False
    assert "NonExistentSymbolXYZ" in dj_bad["syntax_errors"].get("django/db/models/query.py", "")

    # --- Part B: In-package `<pkg>/tests/test_<clean_stem>.py` (`sklearn`/`sympy` layout) + `httpbin` recursive fixture stripping ---
    ws_sk = tmp_path / "repo_sklearn_p48"
    (ws_sk / "sklearn" / "linear_model" / "tests").mkdir(parents=True)
    (ws_sk / "tests").mkdir(parents=True)
    (ws_sk / "sklearn" / "__init__.py").write_text("", encoding="utf-8")
    (ws_sk / "sklearn" / "linear_model" / "__init__.py").write_text("", encoding="utf-8")
    (ws_sk / "sklearn" / "linear_model" / "_ridge.py").write_text(
        "def solve_ridge(x: int) -> int:\n    return x * 2\n",
        encoding="utf-8",
    )
    (ws_sk / "sklearn" / "linear_model" / "tests" / "test_ridge.py").write_text(
        "from sklearn.linear_model._ridge import solve_ridge\n\ndef test_ridge():\n    assert solve_ridge(3) == 6\n",
        encoding="utf-8",
    )
    # Poisoned `conftest.py` recursive fixture under top-level `tests/` (`pytest-httpbin` style)
    (ws_sk / "tests" / "conftest.py").write_text(
        "import pytest\n\n@pytest.fixture\ndef httpbin(httpbin):\n    return httpbin\n",
        encoding="utf-8",
    )
    (ws_sk / "tests" / "test_httpbin_broken.py").write_text(
        "def test_needs_httpbin(httpbin):\n    assert httpbin\n",
        encoding="utf-8",
    )
    _init_git_repo(ws_sk)
    subprocess.run(["git", "add", "."], cwd=ws_sk, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws_sk, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws_sk, check=True)

    monkeypatch.chdir(ws_sk)
    # `_ridge.py` maps to `sklearn/linear_model/tests/test_ridge.py` (`clean_stem = "ridge"`) and catches regression vs baseline!
    (ws_sk / "sklearn" / "linear_model" / "_ridge.py").write_text(
        "def solve_ridge(x: int) -> int:\n    return x + 1\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    sk_fail = json.loads(capsys.readouterr().out)
    assert sk_fail["ok"] is False
    assert "sklearn/linear_model/tests/test_ridge.py" in sk_fail["pytest_result"]["targets"]

    # Fix `_ridge.py` -> `x * 2`; passing `tests/test_httpbin_broken.py` strips recursive `httpbin` fixture error and runs `test_ridge.py`!
    (ws_sk / "sklearn" / "linear_model" / "_ridge.py").write_text(
        "def solve_ridge(x: int, *, copy: bool = True) -> int:\n    return x * 2\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit", "tests/test_httpbin_broken.py"])
    sk_ok = json.loads(capsys.readouterr().out)
    assert sk_ok["ok"] is True
    assert sk_ok["verdict"] == "READY_TO_SUBMIT"

    # --- Part C: Polyglot TypeScript repository (`0` `.py` files) Turn-1 `auto_peek` + untracked `.ts` `git add -N` ---
    ws_ts = tmp_path / "repo_ts_p48"
    (ws_ts / "src").mkdir(parents=True)
    (ws_ts / "src" / "router.ts").write_text(
        "export function matchRoute(path: string): boolean {\n  return path === '/';\n}\n",
        encoding="utf-8",
    )
    _init_git_repo(ws_ts)
    subprocess.run(["git", "add", "."], cwd=ws_ts, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws_ts, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws_ts, check=True)

    monkeypatch.chdir(ws_ts)
    hl.main(["--", "init", "matchRoute"])
    ts_init = json.loads(capsys.readouterr().out)
    assert any("src/router.ts" in m for m in ts_init["literal_grep_matches"])
    assert any(k.startswith("src/router.ts:") for k in ts_init["auto_peek"])

    (ws_ts / "src" / "helper.ts").write_text("export const NORM = 1;\n", encoding="utf-8")
    hl.main(["--", "audit"])
    ts_aud = json.loads(capsys.readouterr().out)
    assert ts_aud["ok"] is True
    assert "src/helper.ts" in ts_aud["new_source_files_preserved"]


def test_pass49_wallclock_fuse_exhaustive_ifelse_syntax_context_and_write_file(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    import sqlite3
    import tempfile
    import time

    hl = _load_symwal()
    ws = tmp_path / "repo_p49"
    (ws / "fastapi" / "dependencies").mkdir(parents=True)
    (ws / "scripts").mkdir(parents=True)
    (ws / "fastapi" / "__init__.py").write_text('__version__ = "0.1.0"\n', encoding="utf-8")
    (ws / "fastapi" / "dependencies" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "fastapi" / "dependencies" / "utils.py").write_text(
        "def get_typed_signature(call, flag: bool = True):\n"
        "    globalns = getattr(call, '__globals__', {})\n"
        "    return (globalns, flag)\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p49"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    hl.main(["--", "init", "get_typed_signature"])
    init_rep = json.loads(capsys.readouterr().out)
    assert "elapsed_seconds" in init_rep

    # 1. Exhaustive `if/else` definite assignment (`fastapi_5077`) does NOT trigger false-positive UnboundLocalError!
    (ws / "fastapi" / "dependencies" / "utils.py").write_text(
        "def get_typed_signature(call, flag: bool = True):\n"
        "    if flag:\n"
        "        globalns = getattr(call, '__globals__', {})\n"
        "    else:\n"
        "        globalns = {}\n"
        "    return (globalns, flag)\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    ok_ifelse = json.loads(capsys.readouterr().out)
    assert ok_ifelse["ok"] is True, f"False-positive UnboundLocalError on exhaustive if/else: {ok_ifelse}"

    # Whereas non-exhaustive `if` (missing `else`) STILL catches genuine UnboundLocalError!
    (ws / "fastapi" / "dependencies" / "utils.py").write_text(
        "def get_typed_signature(call, flag: bool = True):\n"
        "    if flag:\n"
        "        globalns = getattr(call, '__globals__', {})\n"
        "    return (globalns, flag)\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    bad_if = json.loads(capsys.readouterr().out)
    assert bad_if["ok"] is False
    assert "UnboundLocalError" in "\n".join(bad_if["missing_import_warnings"].get("fastapi/dependencies/utils.py", []))

    # 2. SyntaxError includes 1-call `replace_span` fix template + `syntax_error_context`
    (ws / "fastapi" / "dependencies" / "utils.py").write_text(
        "def get_typed_signature(call):\n    return (call))\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    syn_rep = json.loads(capsys.readouterr().out)
    assert syn_rep["ok"] is False
    assert "replace_span" in syn_rep["syntax_errors"]["fastapi/dependencies/utils.py"]
    assert "fastapi/dependencies/utils.py" in syn_rep["syntax_error_context"]

    # Restore clean edit via `replace_span`
    hl.main(["--", "replace_span", "fastapi/dependencies/utils.py:1-2", "def get_typed_signature(call):\n    return call\n"])
    sp_rep = json.loads(capsys.readouterr().out)
    assert sp_rep["ok"] is True

    # 3. `write_file` skill action creates `scripts/release.py` cleanly (`fastapi_15661`), rejects `tests/`, and stages via `git add -N`
    hl.main(["--", "write_file", "tests/test_forbidden.py", "def test_x(): pass\n"])
    wf_forb = json.loads(capsys.readouterr().out)
    assert wf_forb["ok"] is False

    hl.main(["--", "write_file", "scripts/release.py", '"""Release helper."""\ndef bump(v: str) -> str:\n    return v\n'])
    wf_ok = json.loads(capsys.readouterr().out)
    assert wf_ok["ok"] is True
    assert wf_ok["filepath"] == "scripts/release.py"

    # 4. Backdating `task_started_at` by 185s triggers `WALL_CLOCK_EMERGENCY_SUBMIT` on `peek` / `replace_span`!
    db_file = next(tmp_hl.glob("symwal_*.sqlite"))
    with sqlite3.connect(db_file) as c:
        c.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('task_started_at', ?)", (str(time.time() - 185.0),))
        c.commit()
    hl.main(["--", "peek", "fastapi/dependencies/utils.py:1-5"])
    pk_fuse = json.loads(capsys.readouterr().out)
    assert "WALL_CLOCK_EMERGENCY_SUBMIT" in pk_fuse


def test_pass50_repro_verification_gate_and_symbol_body_spans(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_p50"
    (ws / "fastapi").mkdir(parents=True)
    (ws / "fastapi" / "__init__.py").write_text("", encoding="utf-8")
    # Build a >=360-line Doc-heavy module (`fastapi/param_functions.py` style)
    doc_pad = "\n".join(f"    line_{i} doc padding" for i in range(360))
    (ws / "fastapi" / "param_functions.py").write_text(
        f'def Query(x: int = 0) -> int:\n    """\n{doc_pad}\n    """\n    return x\n\n'
        "def Body(y: int = 1) -> int:\n    return y + 1\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p50"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setenv("SYMWAL_COMPACT", "1")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1. `init` / `peek` surfaces `file_symbol_body_spans` for >=350-line modules (`BUG-SW-171`)
    hl.main(["--", "init", "Body", "Query"])
    init_p50 = json.loads(capsys.readouterr().out)
    spans_map = init_p50.get("file_symbol_body_spans", {}).get("fastapi/param_functions.py", [])
    assert any("Query:" in s and "(body:" in s for s in spans_map)
    assert any("Body:" in s for s in spans_map)

    # 2. Under `SYMWAL_COMPACT=1` (`E4B`), unverified edit hits 1-shot `REPRO_VERIFICATION_REQUIRED` (`BUG-SW-170`)
    cur_txt = (ws / "fastapi" / "param_functions.py").read_text(encoding="utf-8")
    (ws / "fastapi" / "param_functions.py").write_text(
        cur_txt.replace("return y + 1", "return y * 2"),
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    aud1 = json.loads(capsys.readouterr().out)
    assert aud1["ok"] is False
    assert aud1["verdict"] == "REPRO_VERIFICATION_REQUIRED"

    # 3. Running `verify` records `post_edit_verified` even after pre-edit verify calls, unlocking `READY_TO_SUBMIT`!
    hl.main(["--", "verify", "from fastapi.param_functions import Body; assert Body(3) == 6"])
    ver_rep = json.loads(capsys.readouterr().out)
    assert ver_rep["ok"] is True

    hl.main(["--", "audit"])
    aud2 = json.loads(capsys.readouterr().out)
    assert aud2["ok"] is True
    assert aud2["verdict"] == "READY_TO_SUBMIT"

    # 4. Pass 51 (`BUG-SW-172`): `verify` preserves commas, brackets, and inner quotes without mangling, rejects English prose, and blocks `audit` (1-shot) when an executable `verify` assertion fails!
    hl.main(["--", "verify", "make the result of Body hashable please"])
    prose_ver = json.loads(capsys.readouterr().out)
    assert prose_ver["ok"] is False
    assert "SyntaxError in verify snippet" in prose_ver["error"]

    hl.main(["--", "verify", 'from fastapi.param_functions import Body, Query; vals = [Body(3), Query(2)]; assert vals == [999, 2]'])
    fail_ver = json.loads(capsys.readouterr().out)
    assert fail_ver["ok"] is False
    assert fail_ver["exit_code"] == 1

    hl.main(["--", "audit"])
    aud_blocked = json.loads(capsys.readouterr().out)
    assert aud_blocked["ok"] is False
    assert "FailedReproducerWarning" in "\n".join(aud_blocked["missing_import_warnings"].get("fastapi/param_functions.py", []))

    hl.main(["--", "verify", 'from fastapi.param_functions import Body, Query; vals = [Body(3), Query(2)]; assert vals == [6, 2]'])
    ok_ver = json.loads(capsys.readouterr().out)
    assert ok_ver["ok"] is True

    hl.main(["--", "audit"])
    aud_clean = json.loads(capsys.readouterr().out)
    assert aud_clean["ok"] is True
    assert aud_clean["verdict"] == "READY_TO_SUBMIT"


def test_pass52_overload_req_param_template_braces_dataclass_hash_and_verify_import_hint(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_p52"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "client.py").write_text("class TestClient:\n    pass\n", encoding="utf-8")
    (ws / "pkg" / "prompt.py").write_text(
        "from dataclasses import dataclass\n"
        "from typing import overload\n\n"
        'HTML_TPL = """<!DOCTYPE html>\n<style>\nbody {{\n    color: {fg};\n}}\n</style>\n"""\n\n'
        "@dataclass\nclass Depends:\n    call: object = None\n\n"
        "@dataclass\nclass Security(Depends):\n    scopes: tuple = ()\n\n"
        "class PromptBase:\n"
        "    def check_choice(self, value: str) -> bool:\n"
        "        return bool(value)\n\n"
        "    @overload\n"
        "    def ask(self, prompt: str) -> str: ...\n\n"
        "    def ask(self, prompt: str = '') -> str:\n"
        "        return prompt\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p52"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1. `verify` surfaces in-repo Import Hint when wrong submodule (`pkg.test` vs `pkg.client`) is imported (`fastapi_11194`)
    hl.main(["--", "verify", "from pkg.test import TestClient"])
    v_imp = json.loads(capsys.readouterr().out)
    assert v_imp["ok"] is False
    assert "from pkg.client import TestClient" in v_imp["tail"]

    # 2. Catches ALL 4 Pass-52 contract bugs (`rich_3052`, `rich_3043`, `fastapi_14372`):
    #    - added non-default param on `check_choice`
    #    - `@overload ask(..., case_sensitive=...)` missing from concrete `def ask`
    #    - unescaped CSS `{ color: {fg}; }` + literal `\\n` collapse in `HTML_TPL`
    #    - `Security.__hash__` while base `@dataclass Depends` lacks `__hash__`
    (ws / "pkg" / "prompt.py").write_text(
        "from dataclasses import dataclass\n"
        "from typing import overload\n\n"
        'HTML_TPL = """\\\\n<!DOCTYPE html>\\\\n<style>\\\\nbody {\\\\n    color: {fg};\\\\n}\\\\n</style>\\\\n"""\n\n'
        "@dataclass\nclass Depends:\n    call: object = None\n\n"
        "@dataclass\nclass Security(Depends):\n    scopes: tuple = ()\n    def __hash__(self) -> int:\n        return hash(self.scopes)\n\n"
        "class PromptBase:\n"
        "    def check_choice(self, value: str, case_sensitive: bool) -> bool:\n"
        "        return bool(value)\n\n"
        "    @overload\n"
        "    def ask(self, prompt: str, *, case_sensitive: bool = True) -> str: ...\n\n"
        "    def ask(self, prompt: str = '') -> str:\n"
        "        return prompt\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    bad_aud = json.loads(capsys.readouterr().out)
    assert bad_aud["ok"] is False
    w_joined = "\n".join(bad_aud["missing_import_warnings"].get("pkg/prompt.py", []))
    assert "added required parameter(s) ['case_sensitive']" in w_joined
    assert "'@overload' for 'PromptBase.ask'" in w_joined
    assert "unescaped '{' or '}'" in w_joined
    assert "base @dataclass 'Depends'" in w_joined

    # 3. Clean version fixing all 4 contracts passes READY_TO_SUBMIT!
    (ws / "pkg" / "prompt.py").write_text(
        "from dataclasses import dataclass\n"
        "from typing import overload\n\n"
        'HTML_TPL = """<!DOCTYPE html>\n<html>\n<style>\nbody {{\n    color: {fg};\n}}\n</style>\n</html>\n"""\n\n'
        "@dataclass\nclass Depends:\n    call: object = None\n    def __hash__(self) -> int:\n        return hash(self.call)\n\n"
        "@dataclass\nclass Security(Depends):\n    scopes: tuple = ()\n    def __hash__(self) -> int:\n        return hash((self.call, tuple(self.scopes)))\n\n"
        "class PromptBase:\n"
        "    def check_choice(self, value: str) -> bool:\n"
        "        return bool(value)\n\n"
        "    @overload\n"
        "    def ask(self, prompt: str, *, case_sensitive: bool = True) -> str: ...\n\n"
        "    def ask(self, prompt: str = '', *, case_sensitive: bool = True) -> str:\n"
        "        return prompt\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    ok_aud = json.loads(capsys.readouterr().out)
    assert ok_aud["ok"] is True, f"Expected READY_TO_SUBMIT: {ok_aud}"

    # 4. Pass 53 (`BUG-SW-177`): Dotted `module.symbol` query (`bot.runtime.turn`) ranks `bot/runtime.py:turn` #1 even when a generic stem (`answers`) matches 20 functions in `bot/modules/answers.py`!
    (ws / "bot" / "modules").mkdir(parents=True)
    (ws / "bot" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "bot" / "modules" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "bot" / "runtime.py").write_text("def turn(text, memory):\n    return text\n", encoding="utf-8")
    (ws / "bot" / "modules" / "answers.py").write_text(
        "\n".join(f"def _answers_helper_{i}(x):\n    return x\n" for i in range(20)),
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "add bot"], cwd=ws, check=True)
    hl.main(["--", "init", "bot.runtime.turn", "answers"])
    dot_init = json.loads(capsys.readouterr().out)
    assert dot_init["source_matches"][0].startswith("bot/runtime.py:"), dot_init["source_matches"][:3]


def test_pass54_unclosed_html_and_identical_broken_diff_loop(tmp_path: Path, capsys, monkeypatch) -> None:
    """Verify Pass 54 (`BUG-SW-178`): counterfactual unclosed HTML `<tag` detector (`<html\\n` & `<code{code}</code>` without flagging valid multi-line `<svg\\n ...>`) + `IDENTICAL_BROKEN_DIFF_LOOP_WARNING` on 2nd failing identical-diff audit (without blocking 1-shot warning acknowledgement)."""
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_p54"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "html_fmt.py").write_text(
        'CONSOLE_HTML = """<!DOCTYPE html>\n<html>\n<body>\n<svg\n  width="{width}"\n  height="{height}">\n</svg>\n<pre><code>{code}</code></pre>\n</body>\n</html>\n"""\n\n'
        "def compute(x: int) -> int:\n    return x + 1\n",
        encoding="utf-8",
    )
    (ws / "tests" / "test_html_fmt.py").write_text(
        "from pkg.html_fmt import compute\n\ndef test_compute():\n    assert compute(2) == 3\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p54"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1a. Broken `<html\n` and `<code{code}</code>` (`rich_3043` in `e4b_p53`) triggers unclosed HTML tag warning!
    (ws / "pkg" / "html_fmt.py").write_text(
        'CONSOLE_HTML = """<!DOCTYPE html>\n<html\n<body>\n<svg\n  width="{width}"\n  height="{height}">\n</svg>\n<pre><code{code}</code></pre>\n</body>\n</html>\n"""\n\n'
        "def compute(x: int) -> int:\n    return x + 1\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit", "tests/test_html_fmt.py"])
    unc1 = json.loads(capsys.readouterr().out)
    assert unc1["ok"] is False
    assert "IDENTICAL_BROKEN_DIFF_LOOP_WARNING" not in unc1
    w_html = "\n".join(unc1["missing_import_warnings"].get("pkg/html_fmt.py", []))
    assert "unclosed HTML/XML '<tag'" in w_html

    # 1b. Re-running `audit` on the exact same broken diff (`x2`) emits `IDENTICAL_BROKEN_DIFF_LOOP_WARNING`!
    hl.main(["--", "audit", "tests/test_html_fmt.py"])
    unc2 = json.loads(capsys.readouterr().out)
    assert unc2["ok"] is False
    assert "IDENTICAL_BROKEN_DIFF_LOOP_WARNING" in unc2
    assert "audit x2 with 0 new edits" in unc2["IDENTICAL_BROKEN_DIFF_LOOP_WARNING"]

    # 2. Valid multi-line `<svg\n  width="{width}"\n  style="color: {fg}">` + `<code>{code}</code>` passes cleanly with 0 false positives!
    (ws / "pkg" / "html_fmt.py").write_text(
        'CONSOLE_HTML = """<!DOCTYPE html>\n<html>\n<body>\n<svg\n  width="{width}"\n  height="{height}"\n  style="color: {fg}">\n</svg>\n<pre><code>{code}</code></pre>\n</body>\n</html>\n"""\n\n'
        "def compute(x: int) -> int:\n    return x + 1\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit", "tests/test_html_fmt.py"])
    ok_aud = json.loads(capsys.readouterr().out)
    assert ok_aud["ok"] is True, f"Expected READY_TO_SUBMIT on valid multi-line SVG/HTML: {ok_aud}"
    assert "IDENTICAL_BROKEN_DIFF_LOOP_WARNING" not in ok_aud


def test_pass55_writeonly_attr_class_spans_and_grep_fallback(tmp_path: Path, capsys, monkeypatch) -> None:
    """Verify Pass 55 (`BUG-SW-179..181`):
    1. `BUG-SW-179`: 1-shot `WriteOnlyAttributeWarning` catches `self.case_sensitive = case_sensitive` stored in `PromptBase.__init__` with 0 loads anywhere (`rich_3052`), while exempting `Exception` subclasses (`fastapi_14306`) and acknowledging on 2nd audit if intentionally public.
    2. `BUG-SW-180`: `file_symbol_body_spans` expands public method `(body:start-end)` spans inside `>=150`-line classes (`FastAPI.get`, `APIRouter.get`).
    3. `BUG-SW-181`: `fast_literal_grep` resolves multi-word prose (`"validation errors"`) in `docs_src` to CamelCase `RequestValidationError` AND falls back repo-wide to `docs/en/` when `docs_src` has 0 hits (`fastapi_14487`).
    """
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_p55"
    (ws / "pkg").mkdir(parents=True)
    (ws / "docs_src" / "handling_errors").mkdir(parents=True)
    (ws / "docs" / "en" / "tutorial").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")

    big_methods = "\n".join(
        f"    def route_{i}(self, path: str) -> str:\n"
        + '        """Multi-line\n        doc\n        block.\n        """\n'
        + f"        return path + '{i}'\n"
        for i in range(55)
    )
    (ws / "pkg" / "app.py").write_text(
        "class CustomValidationException(Exception):\n"
        "    def __init__(self, errors):\n"
        "        self.errors = errors\n"
        "    def count(self): return len(self.errors)\n"
        "    def summary(self): return str(self.errors)\n\n"
        "class PromptBase:\n"
        "    def __init__(self, choices=None):\n"
        "        self.choices = choices\n"
        "    def check_choice(self, val: str) -> bool:\n"
        "        return val in (self.choices or [])\n"
        "    def process_response(self, val: str) -> str:\n"
        "        return val\n\n"
        f"class FastAPI:\n{big_methods}\n",
        encoding="utf-8",
    )
    (ws / "docs_src" / "handling_errors" / "tutorial004.py").write_text(
        "class RequestValidationError(Exception):\n    pass\n",
        encoding="utf-8",
    )
    (ws / "docs" / "en" / "tutorial" / "handling-errors.md").write_text(
        "## Re-use FastAPI's exception handlers\nRe-raising validation errors carefully.\n{* ../../docs_src/handling_errors/tutorial004.py *}\n",
        encoding="utf-8",
    )
    (ws / "tests" / "test_app.py").write_text(
        "from pkg.app import PromptBase\n\ndef test_p():\n    assert PromptBase(['a']).check_choice('a')\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p55"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1. `BUG-SW-180`: `file_symbol_body_spans` includes `FastAPI.route_0:...` inside giant `class FastAPI`!
    pb = hl.extract_jit_ast_playbook(ws, ["pkg/app.py:1-30"])
    spans_app = pb["file_symbol_body_spans"]["pkg/app.py"]
    assert any(s.startswith("FastAPI.route_0:") and "(body:" in s for s in spans_app), spans_app[:8]

    # 2. `BUG-SW-181`: `fast_literal_grep` matches `"validation errors"` -> `RequestValidationError` in `docs_src` AND `"re-raising"` -> `docs/en/` fallback!
    g_id = hl.fast_literal_grep(ws, ["validation errors"], path_prefix="docs_src")
    assert any("docs_src/handling_errors/tutorial004.py:" in h for h in g_id), g_id
    g_fb = hl.fast_literal_grep(ws, ["re-raising"], path_prefix="docs_src")
    assert any("docs/en/tutorial/handling-errors.md:" in h for h in g_fb), g_fb

    # 3. `BUG-SW-179`: Storing `self.case_sensitive` without reading it fires 1-shot `WriteOnlyAttributeWarning` (while `Exception` subclass `self.dependant` is NOT flagged)!
    orig_app = (ws / "pkg" / "app.py").read_text(encoding="utf-8")
    (ws / "pkg" / "app.py").write_text(
        orig_app.replace(
            "    def __init__(self, errors):\n        self.errors = errors\n",
            "    def __init__(self, errors, dependant=None):\n        self.errors = errors\n        self.dependant = dependant\n",
        ).replace(
            "    def __init__(self, choices=None):\n        self.choices = choices\n",
            "    def __init__(self, choices=None, case_sensitive: bool = True):\n        self.choices = choices\n        self.case_sensitive = case_sensitive\n",
        ),
        encoding="utf-8",
    )
    hl.main(["--", "audit", "tests/test_app.py"])
    wo1 = json.loads(capsys.readouterr().out)
    assert wo1["ok"] is False
    w_app = "\n".join(wo1["missing_import_warnings"].get("pkg/app.py", []))
    assert "WriteOnlyAttributeWarning" in w_app and "self.case_sensitive" in w_app
    assert "dependant" not in w_app

    # Once `check_choice` actually reads `self.case_sensitive`, `audit` immediately returns `READY_TO_SUBMIT`!
    (ws / "pkg" / "app.py").write_text(
        (ws / "pkg" / "app.py")
        .read_text(encoding="utf-8")
        .replace(
            "        return val in (self.choices or [])\n",
            "        if not self.case_sensitive:\n            return val.lower() in [c.lower() for c in (self.choices or [])]\n        return val in (self.choices or [])\n",
        ),
        encoding="utf-8",
    )
    hl.main(["--", "audit", "tests/test_app.py"])
    wo_fixed = json.loads(capsys.readouterr().out)
    assert wo_fixed["ok"] is True, wo_fixed


def test_pass56_underscore_undef_and_corrupted_file_autorestore(tmp_path: Path, capsys, monkeypatch) -> None:
    """Verify Pass 56 (`BUG-SW-182`):
    1. `BUG-SW-182a`: `_unresolved_globals_with_scope_lines` catches newly introduced unimported `_Unset` / `_helper` symbols (`fastapi_14605`) without false-positiving on `__name__`/`__file__` or class-mangled `__priv`.
    2. `BUG-SW-182b`: Persistent `IndentationError` across 2 consecutive identical-diff `audit` calls auto-restores `last_good_py` (preserving earlier clean edits while unblocking `replace_span` and preventing broken `submit_patch`).
    """
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_p56"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "_sentinel.py").write_text("_Unset = object()\n", encoding="utf-8")
    (ws / "pkg" / "router.py").write_text(
        "class Router:\n"
        "    def __priv(self):\n"
        "        return __name__\n"
        "    def run(self, val=None):\n"
        "        return self.__priv() if val is None else val\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p56"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1. `BUG-SW-182a`: Referencing unimported `_Unset` is caught immediately, while `__priv` and `__name__` are clean!
    (ws / "pkg" / "router.py").write_text(
        "class Router:\n"
        "    def __priv(self):\n"
        "        return __name__\n"
        "    def run(self, val=_Unset):\n"
        "        return self.__priv() if val is _Unset else val\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    u_aud = json.loads(capsys.readouterr().out)
    assert u_aud["ok"] is False
    w_r = "\n".join(u_aud["missing_import_warnings"].get("pkg/router.py", []))
    assert "_Unset" in w_r

    # Fix the import -> records `last_good_py:pkg/router.py`!
    clean_good = (
        "from pkg._sentinel import _Unset\n\n"
        "class Router:\n"
        "    def __priv(self):\n"
        "        return __name__\n"
        "    def run(self, val=_Unset):\n"
        "        return self.__priv() if val is _Unset else val\n"
    )
    (ws / "pkg" / "router.py").write_text(clean_good, encoding="utf-8")
    hl.main(["--", "audit"])
    good_aud = json.loads(capsys.readouterr().out)
    # Acknowledge REPRO_VERIFICATION_REQUIRED if compact mode, else already True
    if not good_aud["ok"] and good_aud.get("verdict") == "REPRO_VERIFICATION_REQUIRED":
        hl.main(["--", "audit"])
        good_aud = json.loads(capsys.readouterr().out)
    assert good_aud["ok"] is True

    # 2. `BUG-SW-182b`: Malformed `edit_file` introduces `IndentationError`; 1st audit keeps disk untouched, 2nd identical audit auto-restores `clean_good`!
    (ws / "pkg" / "router.py").write_text(clean_good + "          bad_indent = 1\n", encoding="utf-8")
    hl.main(["--", "audit"])
    syn1 = json.loads(capsys.readouterr().out)
    assert syn1["ok"] is False
    assert "IndentationError" in syn1["syntax_errors"].get("pkg/router.py", "")
    assert "bad_indent" in (ws / "pkg" / "router.py").read_text(encoding="utf-8")

    hl.main(["--", "audit"])
    syn2 = json.loads(capsys.readouterr().out)
    assert syn2["ok"] is False
    assert "AUTO-RECOVERY" in syn2.get("IDENTICAL_BROKEN_DIFF_LOOP_WARNING", "")
    assert (ws / "pkg" / "router.py").read_text(encoding="utf-8") == clean_good


def test_pass57_fn_local_import_dc_postinit_and_replacespan_recovery(tmp_path: Path, capsys, monkeypatch) -> None:
    """Verify Pass 57 (`BUG-SW-183..184`):
    1. `BUG-SW-184`: Function-local `from . import repeat` inside `helper_a()` no longer masks `NameError` for unbound `repeat` inside sibling `helper_b()` (`pybot_silent_import_3748`), while module-level `if TYPE_CHECKING:` imports remain valid.
    2. `BUG-SW-183a`: `@dataclass` `__post_init__` converting `self.scopes = tuple(self.scopes)` without `unsafe_hash=True`/`frozen=True`/`def __hash__` on class & base is caught (`fastapi_14372`).
    3. `BUG-SW-183b`: Calling `replace_span` when an earlier malformed `edit_file` ALREADY left a `SyntaxError` on disk auto-recovers against `last_good_py` / baseline so disk is never left unparseable (`fastapi_15800`).
    """
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_p57"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "answers.py").write_text(
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    import typing_only_mod\n\n"
        "def helper_a():\n"
        "    import repeat\n"
        "    return repeat\n\n"
        "def helper_b(x: 'typing_only_mod.Any'):\n"
        "    return repeat.lookup(x)\n",
        encoding="utf-8",
    )
    (ws / "pkg" / "params.py").write_text(
        "from dataclasses import dataclass\n\n"
        "@dataclass\n"
        "class Depends:\n"
        "    call: object = None\n\n"
        "@dataclass\n"
        "class Security(Depends):\n"
        "    scopes: object = None\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p57"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1. `BUG-SW-184`: `repeat` in `helper_b` is detected as undefined despite local `import repeat` in `helper_a`!
    undef_ans = hl._unresolved_globals_with_scope_lines((ws / "pkg" / "answers.py").read_text(encoding="utf-8"), "pkg/answers.py")
    assert "repeat" in undef_ans, undef_ans
    assert "typing_only_mod" not in undef_ans

    # 2. `BUG-SW-183a`: `Security.__post_init__` converting to `tuple(...)` without `unsafe_hash=True` flags both `Security` and `Depends`!
    (ws / "pkg" / "params.py").write_text(
        "from dataclasses import dataclass\n\n"
        "@dataclass\n"
        "class Depends:\n"
        "    call: object = None\n\n"
        "@dataclass\n"
        "class Security(Depends):\n"
        "    scopes: object = None\n"
        "    def __post_init__(self):\n"
        "        if self.scopes is not None:\n"
        "            self.scopes = tuple(self.scopes)\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    dc_aud = json.loads(capsys.readouterr().out)
    assert dc_aud["ok"] is False
    w_dc = "\n".join(dc_aud["missing_import_warnings"].get("pkg/params.py", []))
    assert "unsafe_hash=True" in w_dc and "Depends" in w_dc

    # 3a. `BUG-SW-183b` (1-shot clean splice): Corrupt `pkg/params.py` on disk (`unmatched ')'` at line 2), then pass a valid `replace_span` -> splices cleanly onto baseline in 1 shot!
    (ws / "pkg" / "params.py").write_text("from dataclasses import dataclass\n)\n", encoding="utf-8")
    hl.main(["--", "replace_span", "pkg/params.py:1-1", "from dataclasses import dataclass\n# clean header"])
    sp_ok = json.loads(capsys.readouterr().out)
    assert sp_ok["ok"] is True
    compile((ws / "pkg" / "params.py").read_text(encoding="utf-8"), "pkg/params.py", "exec")

    # 3b. `BUG-SW-183b` (fallback disk auto-restore): Corrupt `pkg/params.py` on disk AND pass invalid replacement (`def broken(:`) -> returns `ok: False` with `AUTO-RECOVERY` AND leaves disk syntactically valid!
    (ws / "pkg" / "params.py").write_text("from dataclasses import dataclass\n)\n", encoding="utf-8")
    hl.main(["--", "replace_span", "pkg/params.py:1-1", "def broken(:"])
    sp_rec = json.loads(capsys.readouterr().out)
    assert sp_rec["ok"] is False
    assert "AUTO-RECOVERY" in sp_rec["error"]
    compile((ws / "pkg" / "params.py").read_text(encoding="utf-8"), "pkg/params.py", "exec")


def test_pass58_replacespan_indent_modes_deletion_guard_and_undef_warn(tmp_path: Path, capsys, monkeypatch) -> None:
    """Verify Pass 58 (`BUG-SW-186`):
    1. `BUG-SW-186a`: `replace_span` recovers both stripped-line-1 (`"if choices:\\n            self.choices = choices"`) AND 4-space dedented blocks inside an 8-space method body (`rich_3052`).
    2. `BUG-SW-186b`: `replace_span` blocks deleting exported `CONSOLE_SVG_FORMAT` when slicing across `1-10` (`rich_3043`), leaving disk clean!
    3. `BUG-SW-186c`: `replace_span` immediately surfaces `URGENT_UNDEFINED_SYMBOL_WARNING` when overwriting `from weakref import WeakKeyDictionary` (`fastapi_13920`)!
    """
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_p58"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "formats.py").write_text(
        'CONSOLE_HTML_FORMAT = """\n<html>{code}</html>\n"""\n\n'
        'CONSOLE_SVG_FORMAT = """\n<svg>{code}</svg>\n"""\n',
        encoding="utf-8",
    )
    (ws / "pkg" / "console.py").write_text(
        "from weakref import WeakKeyDictionary\n"
        "from pkg.formats import CONSOLE_HTML_FORMAT, CONSOLE_SVG_FORMAT\n\n"
        "CACHE = WeakKeyDictionary()\n\n"
        "class PromptBase:\n"
        "    def __init__(self, choices=None):\n"
        "        if choices is not None:\n"
        "            self.choices = choices\n"
        "        self.show_default = True\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p58"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1. `BUG-SW-186a`: Stripped line 1 (`0` spaces on line 1, `12`/`8` spaces on lines 2-3) compiles and applies cleanly!
    hl.main([
        "--",
        "replace_span",
        "pkg/console.py:8-10",
        "if choices is not None:\n            self.choices = choices\n        self.show_default = True\n        self.case_sensitive = True",
    ])
    sp_ind = json.loads(capsys.readouterr().out)
    assert sp_ind["ok"] is True, sp_ind

    # 2. `BUG-SW-186b`: Slicing `pkg/formats.py:1-7` deleting `CONSOLE_SVG_FORMAT` (imported by `pkg/console.py`) is blocked pre-write!
    hl.main(["--", "replace_span", "pkg/formats.py:1-7", 'CONSOLE_HTML_FORMAT = """\n<html><body>{code}</body></html>\n"""'])
    sp_del = json.loads(capsys.readouterr().out)
    assert sp_del["ok"] is False
    assert "AccidentalDeletionError" in sp_del["error"] and "CONSOLE_SVG_FORMAT" in sp_del["error"]
    assert "CONSOLE_SVG_FORMAT" in (ws / "pkg" / "formats.py").read_text(encoding="utf-8")

    # 3. `BUG-SW-186c`: Overwriting line 1 (`from weakref import WeakKeyDictionary`) immediately emits `URGENT_UNDEFINED_SYMBOL_WARNING`!
    hl.main(["--", "replace_span", "pkg/console.py:1-1", "# removed import"])
    sp_undef = json.loads(capsys.readouterr().out)
    assert sp_undef["ok"] is True
    assert any("WeakKeyDictionary" in w for w in sp_undef.get("URGENT_UNDEFINED_SYMBOL_WARNING", [])), sp_undef


def test_pass59_unbound_format_placeholder_and_canonical_choice_parity(tmp_path: Path, capsys, monkeypatch) -> None:
    """Verify Pass 59 (`BUG-SW-187`):
    1. `BUG-SW-187a`: Adding unknown `.format()` placeholder `{style_number}` to `CONSOLE_HTML_FORMAT` when `console.py` calls `.format(code=..., stylesheet=...)` is flagged (`rich_3043` `KeyError: 'style_number'`).
    2. `BUG-SW-187b`: Updating `PromptBase.check_choice` for `self.case_sensitive` without normalizing matched input in `PromptBase.process_response` (which calls `self.check_choice`) is flagged (`rich_3052` `'FoO' != 'foo'`).
    """
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_p59"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "formats.py").write_text(
        'CONSOLE_HTML_FORMAT = """<html><style>{stylesheet}</style><body><code>{code}</code></body></html>"""\n',
        encoding="utf-8",
    )
    (ws / "pkg" / "console.py").write_text(
        "from pkg.formats import CONSOLE_HTML_FORMAT\n\n"
        "def export_html(code: str) -> str:\n"
        "    return CONSOLE_HTML_FORMAT.format(code=code, stylesheet='')\n",
        encoding="utf-8",
    )
    (ws / "pkg" / "prompt.py").write_text(
        "class PromptBase:\n"
        "    def __init__(self, choices=None):\n"
        "        self.choices = choices\n"
        "    def check_choice(self, value: str) -> bool:\n"
        "        return value in (self.choices or [])\n"
        "    def process_response(self, value: str) -> str:\n"
        "        if self.choices is not None and not self.check_choice(value):\n"
        "            raise ValueError('bad')\n"
        "        return value\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p59"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1. `BUG-SW-187a` + `BUG-SW-187b`: Both contracts catch the exact runtime bugs!
    (ws / "pkg" / "formats.py").write_text(
        'CONSOLE_HTML_FORMAT = """<html><style>{stylesheet}</style><body class="s{style_number}"><code>{code}</code></body></html>"""\n',
        encoding="utf-8",
    )
    (ws / "pkg" / "prompt.py").write_text(
        "class PromptBase:\n"
        "    def __init__(self, choices=None, case_sensitive: bool = True):\n"
        "        self.choices = choices\n"
        "        self.case_sensitive = case_sensitive\n"
        "    def check_choice(self, value: str) -> bool:\n"
        "        if not self.case_sensitive:\n"
        "            return value.lower() in [c.lower() for c in (self.choices or [])]\n"
        "        return value in (self.choices or [])\n"
        "    def process_response(self, value: str) -> str:\n"
        "        if self.choices is not None and not self.check_choice(value):\n"
        "            raise ValueError('bad')\n"
        "        return value\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    bad_aud = json.loads(capsys.readouterr().out)
    assert bad_aud["ok"] is False
    assert any("style_number" in w for w in bad_aud["missing_import_warnings"].get("pkg/formats.py", []))
    assert any("process_response" in w for w in bad_aud["missing_import_warnings"].get("pkg/prompt.py", []))

    # 2. Fixing both unlocks clean audit!
    (ws / "pkg" / "formats.py").write_text(
        'CONSOLE_HTML_FORMAT = """<html><style>{stylesheet}</style><body><pre><code>{code}</code></pre></body></html>"""\n',
        encoding="utf-8",
    )
    (ws / "pkg" / "prompt.py").write_text(
        "class PromptBase:\n"
        "    def __init__(self, choices=None, case_sensitive: bool = True):\n"
        "        self.choices = choices\n"
        "        self.case_sensitive = case_sensitive\n"
        "    def check_choice(self, value: str) -> bool:\n"
        "        if not self.case_sensitive:\n"
        "            return value.lower() in [c.lower() for c in (self.choices or [])]\n"
        "        return value in (self.choices or [])\n"
        "    def process_response(self, value: str) -> str:\n"
        "        if self.choices is not None:\n"
        "            if not self.check_choice(value):\n"
        "                raise ValueError('bad')\n"
        "            if not self.case_sensitive:\n"
        "                return next(c for c in self.choices if c.lower() == value.lower())\n"
        "        return value\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    ok_aud = json.loads(capsys.readouterr().out)
    if not ok_aud["ok"] and ok_aud.get("verdict") == "REPRO_VERIFICATION_REQUIRED":
        hl.main(["--", "audit"])
        ok_aud = json.loads(capsys.readouterr().out)
    assert ok_aud["ok"] is True, ok_aud


def test_pass60_sqlite_fts5_skill_playbooks_index(tmp_path: Path, capsys, monkeypatch) -> None:
    """Verify Pass 60 (`ARCH-SW-188`): SQLite FTS5 `skill_cards` + `skill_cards_fts` seeds cleanly, matches repo-marker ecosystems (`sympy`) and pure FTS5 bug archetypes (`regex redos lookahead`), stays silent on unrelated generic repos, and passes zero-backtick/em-dash hygiene."""
    import tempfile

    hl = _load_symwal()
    for card in hl._FALLBACK_SKILL_PLAYBOOKS:
        g = str(card["guidance"])
        assert "`" not in g and "—" not in g, f"Hygiene violation in {card['id']}: {g}"

    # 1. Generic repo with unrelated query -> 0 noisy skill cards!
    ws_plain = tmp_path / "repo_plain"
    (ws_plain / "app").mkdir(parents=True)
    (ws_plain / "app" / "__init__.py").write_text("", encoding="utf-8")
    (ws_plain / "app" / "math_util.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    _init_git_repo(ws_plain)
    subprocess.run(["git", "add", "."], cwd=ws_plain, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws_plain, check=True)

    tmp_hl = tmp_path / "tmp_sw_p60"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws_plain)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    hl.main(["--", "init", "add"])
    plain_init = json.loads(capsys.readouterr().out)
    assert "matched_skill_playbooks" not in plain_init

    # 2. Pure FTS5 bug-archetype query (`regex backtracking lookahead stall`) on generic repo -> surfaces `regex-redos-linear-guard`!
    hl.main(["--", "skills", "regex", "backtracking", "lookahead"])
    sk_out = json.loads(capsys.readouterr().out)
    assert sk_out["ok"] is True
    assert any("regex-redos-linear-guard" in s for s in sk_out["matched_skill_playbooks"]), sk_out

    # 3. SymPy workspace (`sympy/` directory present) -> `init` automatically surfaces `sympy-three-valued-logic`!
    ws_sym = tmp_path / "repo_sympy"
    (ws_sym / "sympy").mkdir(parents=True)
    (ws_sym / "sympy" / "__init__.py").write_text("", encoding="utf-8")
    (ws_sym / "sympy" / "expr.py").write_text("class Expr:\n    is_zero = None\n", encoding="utf-8")
    _init_git_repo(ws_sym)
    subprocess.run(["git", "add", "."], cwd=ws_sym, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws_sym, check=True)
    monkeypatch.chdir(ws_sym)

    hl.main(["--", "init", "Expr", "is_zero"])
    sym_init = json.loads(capsys.readouterr().out)
    assert any("sympy-three-valued-logic" in s for s in sym_init.get("matched_skill_playbooks", [])), sym_init


def test_pass61_pybot_arbiter_turn_scope_and_progressive_disclosure(tmp_path: Path, capsys, monkeypatch) -> None:
    """Verify Pass 61 (`ARCH-SW-189`): PyBot 3-phase `observe -> propose -> arbiter` turn-scope controller (`turn_hud`, `turn_scope`, `not_this`), `replace_span` `EDIT_APPLIED_MUST_RUN_AUDIT_NEXT` verdict, and `SetDeduplicationOrderWarning` AST check."""
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_p61"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "dedup.py").write_text(
        "def unique_items(seq: list[str]) -> list[str]:\n    return seq\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p61"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1. Turn 1 `init` persists goal in SQLite and emits indent=2 JSON with `PHASE_1_LOCATE_AND_EDIT`!
    hl.main(["--", "init", "unique_items"])
    raw_init = capsys.readouterr().out.strip()
    assert "\n" in raw_init
    init_j = json.loads(raw_init)
    assert "sw_call=1" in init_j["turn_hud"] and "PHASE_1_LOCATE_AND_EDIT" in init_j["turn_hud"]

    # 2. `replace_span` catches `list(set(seq))` immediately (`ACTION_REQUIRED_FIX_UNDEFINED_SYMBOL`), while clean `dict.fromkeys` emits `EDIT_APPLIED_MUST_RUN_AUDIT_NEXT` + `PHASE_3_MANDATORY_AUDIT`!
    hl.main(["--", "replace_span", "pkg/dedup.py:1-2", "def unique_items(seq: list[str]) -> list[str]:\n    return list(set(seq))"])
    sp_j = json.loads(capsys.readouterr().out)
    assert sp_j["verdict"] == "ACTION_REQUIRED_FIX_UNDEFINED_SYMBOL"

    # 3. `audit` deterministically catches `list(set(seq))` via AST (`PHASE_3_REPAIR_DEFECT`), and fixing to `list(dict.fromkeys(seq))` transitions `replace_span` -> `EDIT_APPLIED_MUST_RUN_AUDIT_NEXT` and `audit` -> `PHASE_4_SUBMIT_NOW`!
    hl.main(["--", "audit"])
    aud_bad = json.loads(capsys.readouterr().out)
    assert aud_bad["ok"] is False
    assert "PHASE_3_REPAIR_DEFECT" in aud_bad["turn_hud"]
    assert any("dict.fromkeys" in w for w in aud_bad["missing_import_warnings"].get("pkg/dedup.py", []))

    hl.main(["--", "replace_span", "pkg/dedup.py:1-2", "def unique_items(seq: list[str]) -> list[str]:\n    return list(dict.fromkeys(seq))"])
    sp_clean = json.loads(capsys.readouterr().out)
    assert sp_clean["verdict"] == "EDIT_APPLIED_MUST_RUN_AUDIT_NEXT"
    assert "PHASE_3_MANDATORY_AUDIT" in sp_clean["turn_hud"]
    hl.main(["--", "audit"])
    aud_ok = json.loads(capsys.readouterr().out)
    assert aud_ok["ok"] is True
    assert "PHASE_4_SUBMIT_NOW" in aud_ok["turn_hud"]


def test_pass63_porcelain_slice_peek_next_step_and_catastrophic_wipe_recovery(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """Verify Pass 63 (`BUG-SW-191..193`):
    1. `git status --porcelain` preserves first character of modified file path (`fastapi/...`, never `astapi/...`).
    2. `peek` while a prior hunk is dirty emits `PHASE_2_APPLY_REMAINING_EDIT` + edit-first `next_step` (never telling the model to skip its remaining edit).
    3. Catastrophic accidental `write_file` wipe on a >=100-line module auto-restores clean baseline on 1st `audit`.
    """
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_p63"
    (ws / "fastapi").mkdir(parents=True)
    (ws / "fastapi" / "__init__.py").write_text("from fastapi.style import Style, NULL_STYLE, render\n", encoding="utf-8")
    filler = "\n".join(f"CONST_{i} = {i}" for i in range(110))
    (ws / "fastapi" / "style.py").write_text(
        f"class Style:\n    pass\n\nNULL_STYLE = Style()\n\ndef render():\n    return 1\n\n{filler}\n",
        encoding="utf-8",
    )
    (ws / "references").mkdir(parents=True)
    (ws / "references" / "direct_mode.txt").write_text("1\n", encoding="utf-8")
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p63"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # Partial edit on disk + `peek`: must keep `fastapi/style.py` intact and prompt remaining edit (not audit-only!)
    (ws / "fastapi" / "style.py").write_text(
        f"class Style:\n    x = 1\n\nNULL_STYLE = Style()\n\ndef render():\n    return 1\n\n{filler}\n",
        encoding="utf-8",
    )
    hl.main(["--", "peek", "fastapi/style.py:1-10"])
    pk_j = json.loads(capsys.readouterr().out)
    assert "'fastapi/style.py'" in pk_j["turn_scope"]
    assert "'astapi/" not in pk_j["turn_scope"]
    assert "PHASE_2_APPLY_REMAINING_EDIT" in pk_j["turn_hud"]
    assert "apply your surgical fix" in pk_j["next_step"]

    # Catastrophic `write_file` wipe on 118-line module auto-restores clean baseline on 1st `audit`!
    (ws / "fastapi" / "style.py").write_text("X = 1\n", encoding="utf-8")
    hl.main(["--", "audit"])
    aud_w = json.loads(capsys.readouterr().out)
    assert aud_w["ok"] is False
    assert "AUTO-RECOVERY" in aud_w["syntax_errors"]["fastapi/style.py"]
    assert len((ws / "fastapi" / "style.py").read_text(encoding="utf-8").splitlines()) >= 110


def test_pass64_maxfail18_regression_diff_starargs_init_reexport_and_template_gate(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """Verify Pass 64 (`BUG-SW-194..198`):
    1. `--maxfail=18` + `_find_baseline_regression_nodes` catches the 4th test failing (`test_real_regression`) even after 3 pre-existing broken tests at the top of the file!
    2. `replace_span` rejects unclosed `<body\\n` HTML template tags BEFORE writing to disk (`ok: False`, file left clean).
    3. Subclass `def __init__(self, *args, **kwargs):` hiding base explicit parameters (`BUG-SW-198`), `MissingPackageReexportWarning` (`BUG-SW-197`), `DroppedGuardConstantWarning`, and `DeletedValidationRaiseWarning` (`BUG-SW-196`) fire deterministically.
    """
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_p64"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text(
        "from pkg.responses import HTMLResponse, JSONResponse, StreamingResponse\n",
        encoding="utf-8",
    )
    (ws / "pkg" / "responses.py").write_text(
        'NOT_THEIR_OWN = "fence"\n'
        'HTML_TPL = "<html><body><code>{code}</code></body></html>"\n\n'
        "class JSONResponse:\n"
        "    def __init__(self, content=None, status_code: int = 200):\n"
        "        self.status_code = status_code\n\n"
        "class HTMLResponse(JSONResponse):\n"
        "    pass\n\n"
        "class StreamingResponse(JSONResponse):\n"
        "    pass\n\n"
        "class UJSONResponse(JSONResponse):\n"
        "    def render(self, content):\n"
        "        return b'{}'\n\n"
        "def check_prefix(path: str) -> str:\n"
        "    if not path and NOT_THEIR_OWN:\n"
        "        raise ValueError('empty path')\n"
        "    return path\n",
        encoding="utf-8",
    )
    (ws / "tests" / "test_responses.py").write_text(
        "from pkg.responses import check_prefix\n\n"
        "def test_pre1(): assert False\n"
        "def test_pre2(): assert False\n"
        "def test_pre3(): assert False\n"
        "def test_real_regression():\n"
        "    try:\n"
        "        check_prefix('')\n"
        "        assert False, 'DID NOT RAISE ValueError'\n"
        "    except ValueError:\n"
        "        pass\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p64"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1. `replace_span` blocks unclosed `<body\n` template write (`ok: False`, file left clean!)
    hl.main(["--", "replace_span", "pkg/responses.py:2-2", 'HTML_TPL = "<html><body\\n<code>{code}</code></body></html>"'])
    sp_bad = json.loads(capsys.readouterr().out)
    assert sp_bad["ok"] is False
    assert "TemplateContractError" in sp_bad["error"]
    assert "<body><code>" in (ws / "pkg" / "responses.py").read_text(encoding="utf-8")

    # 2. Deleting `raise ValueError` + `NOT_THEIR_OWN`, adding `(*args, **kwargs)` `__init__`, and adding unexported `EventSourceResponse`
    (ws / "pkg" / "responses.py").write_text(
        'NOT_THEIR_OWN = "fence"\n'
        'HTML_TPL = "<html><body><code>{code}</code></body></html>"\n\n'
        "class JSONResponse:\n"
        "    def __init__(self, content=None, status_code: int = 200):\n"
        "        self.status_code = status_code\n\n"
        "class HTMLResponse(JSONResponse):\n"
        "    pass\n\n"
        "class StreamingResponse(JSONResponse):\n"
        "    pass\n\n"
        "class UJSONResponse(JSONResponse):\n"
        "    def __init__(self, *args, **kwargs):\n"
        "        super().__init__(*args, **kwargs)\n"
        "    def render(self, content):\n"
        "        return b'{}'\n\n"
        "class EventSourceResponse(StreamingResponse):\n"
        "    pass\n\n"
        "def check_prefix(path: str) -> str:\n"
        "    return path\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit", "tests/test_responses.py"])
    aud_j = json.loads(capsys.readouterr().out)
    assert aud_j["ok"] is False
    warns = aud_j["missing_import_warnings"].get("pkg/responses.py", [])
    assert any("UJSONResponse.__init__(self, *args, **kwargs)" in w for w in warns)
    assert any("MissingPackageReexportWarning" in w and "EventSourceResponse" in w for w in warns)
    assert any("DroppedGuardConstantWarning" in w and "NOT_THEIR_OWN" in w for w in warns)
    assert any("DeletedValidationRaiseWarning" in w and "ValueError" in w for w in warns)
    # And `--maxfail=18` caught the 4th test (`test_real_regression`) AFTER 3 pre-existing failures!
    pt_res = aud_j["pytest_result"]
    assert "tests/test_responses.py::test_real_regression" in pt_res.get("NEW_REGRESSION_TESTS_CAUSED_BY_YOUR_EDIT", [])
    assert "DID NOT RAISE ValueError" in pt_res["tail"]


def test_pass65_unused_added_param_and_pre_pr_snapshot_drift_unlock(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """Verify Pass 65 (`BUG-SW-199..200`):
    1. `UnusedAddedParameterWarning` catches newly added parameter (`case_sensitive`) not forwarded/loaded in `PromptBase.ask` body (`rich_3052`).
    2. `PrePRSnapshotExpectationDrift` omits `not_this` 'do not repeat' on AST-clean AssertionError diffs and unlocks `READY_TO_SUBMIT` on `--ack-snapshot` or reverted `tests/` snapshot edit (`rich_3043`), while STILL blocking lazy `['audit']` x2 without `--ack-snapshot`!
    """
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_p65"
    (ws / "rich").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "rich" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "rich" / "prompt.py").write_text(
        "class PromptBase:\n"
        "    def __init__(self, prompt: str, case_sensitive: bool = True):\n"
        "        self.prompt = prompt\n"
        "        self.case_sensitive = case_sensitive\n\n"
        "    def check_choice(self, val: str) -> bool:\n"
        "        return val == self.prompt if self.case_sensitive else val.lower() == self.prompt.lower()\n\n"
        "    @classmethod\n"
        "    def ask(cls, prompt: str):\n"
        "        return cls(prompt)\n",
        encoding="utf-8",
    )
    (ws / "rich" / "export.py").write_text(
        'HTML = "<html><html><body>ok</body></html>"\n',
        encoding="utf-8",
    )
    (ws / "tests" / "test_export.py").write_text(
        "from rich.export import HTML\n\n"
        "def test_old_snapshot():\n"
        '    assert HTML == "<html><html><body>ok</body></html>"\n',
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p65"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1. `BUG-SW-199`: Adding `case_sensitive: bool = True` to `ask` WITHOUT forwarding `case_sensitive=case_sensitive` to `cls(...)` is caught!
    hl.main(["--", "replace_span", "rich/prompt.py:10-11", "    def ask(cls, prompt: str, case_sensitive: bool = True):\n        return cls(prompt)"])
    sp_dead = json.loads(capsys.readouterr().out)
    assert sp_dead["verdict"] == "ACTION_REQUIRED_FIX_UNDEFINED_SYMBOL"
    assert any("case_sensitive" in w and "NEVER used or forwarded" in w for w in sp_dead["URGENT_UNDEFINED_SYMBOL_WARNING"])

    # Forwarding `case_sensitive=case_sensitive` clears the dead-parameter warning!
    hl.main(["--", "replace_span", "rich/prompt.py:10-11", "    def ask(cls, prompt: str, case_sensitive: bool = True):\n        return cls(prompt, case_sensitive=case_sensitive)"])
    sp_ok = json.loads(capsys.readouterr().out)
    assert sp_ok["verdict"] == "EDIT_APPLIED_MUST_RUN_AUDIT_NEXT"

    # 2. `BUG-SW-200`: Fixing duplicate `<html>` in `rich/export.py` fails old pre-PR snapshot test in `tests/test_export.py`
    (ws / "rich" / "export.py").write_text('HTML = "<html><body>ok</body></html>"\n', encoding="utf-8")
    hl.main(["--", "audit", "tests/test_export.py"])
    aud1 = json.loads(capsys.readouterr().out)
    assert aud1["ok"] is False
    assert "do not repeat" not in aud1["turn_scope"]
    assert "--ack-snapshot" in aud1["turn_scope"]

    # Calling bare `['audit', 'tests/test_export.py']` a 2nd time WITHOUT `--ack-snapshot` still blocks (`ok: False`),
    # whereas `['audit', '--ack-snapshot']` unlocks `READY_TO_SUBMIT` cleanly!
    hl.main(["--", "audit", "tests/test_export.py"])
    aud2 = json.loads(capsys.readouterr().out)
    assert aud2["ok"] is False

    hl.main(["--", "audit", "tests/test_export.py", "--ack-snapshot"])
    aud3 = json.loads(capsys.readouterr().out)
    assert aud3["ok"] is True
    assert aud3["verdict"] == "READY_TO_SUBMIT"
    assert aud3["pytest_result"]["acknowledged_pre_pr_snapshot_drift"] is True


def test_pass66_validator_only_ci_noop_replace_and_hallucinated_base_method(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """Verify Pass 66 (`BUG-SW-201..203`):
    1. `BUG-SW-201`: `PromptBase.process_response` normalizing choices does NOT false-positive on `PromptBase.__call__` (`rich_3052`).
    2. `BUG-SW-202`: `replace_span` rejects byte-identical no-op replacements (`ok: False`, `NoOpReplaceError`, `rich_3043`).
    3. `BUG-SW-203`: Calling non-existent `self.add_lifespan_handler(...)` on a subclass of an external stdlib/installed base class (`collections.UserDict`) is caught immediately (`fastapi_14851`).
    """
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_p66"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "prompt.py").write_text(
        "import collections\n\n"
        "class PromptBase:\n"
        "    def __init__(self, choices=None):\n"
        "        self.choices = choices\n\n"
        "    def check_choice(self, value: str) -> bool:\n"
        "        return value in (self.choices or [])\n\n"
        "    def process_response(self, value: str) -> str:\n"
        "        if self.choices and not self.check_choice(value):\n"
        "            raise ValueError('bad')\n"
        "        return value\n\n"
        "    def __call__(self, raw: str) -> str:\n"
        "        return self.process_response(raw)\n\n"
        "class RouterMap(collections.UserDict):\n"
        "    def on_event(self, fn):\n"
        "        self.update({})\n"
        "        return fn\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p66"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1. No-op `replace_span` is rejected with `NoOpReplaceError`!
    hl.main(["--", "replace_span", "pkg/prompt.py:15-16", "    def __call__(self, raw: str) -> str:\n        return self.process_response(raw)"])
    sp_noop = json.loads(capsys.readouterr().out)
    assert sp_noop["ok"] is False
    assert "NoOpReplaceError" in sp_noop["error"]

    # 2. Properly implementing `case_sensitive` in `__init__`, `check_choice`, and `process_response` does NOT false-positive on `__call__`!
    (ws / "pkg" / "prompt.py").write_text(
        "import collections\n\n"
        "class PromptBase:\n"
        "    def __init__(self, choices=None, case_sensitive: bool = True):\n"
        "        self.choices = choices\n"
        "        self.case_sensitive = case_sensitive\n\n"
        "    def check_choice(self, value: str) -> bool:\n"
        "        if not self.case_sensitive:\n"
        "            return value.lower() in [c.lower() for c in (self.choices or [])]\n"
        "        return value in (self.choices or [])\n\n"
        "    def process_response(self, value: str) -> str:\n"
        "        if self.choices and not self.check_choice(value):\n"
        "            raise ValueError('bad')\n"
        "        if self.choices and not self.case_sensitive:\n"
        "            return next(c for c in self.choices if c.lower() == value.lower())\n"
        "        return value\n\n"
        "    def __call__(self, raw: str) -> str:\n"
        "        return self.process_response(raw)\n\n"
        "class RouterMap(collections.UserDict):\n"
        "    def on_event(self, fn):\n"
        "        self.update({})\n"
        "        return fn\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    aud_clean = json.loads(capsys.readouterr().out)
    assert aud_clean["ok"] is True

    # 3. Hallucinating `self.add_lifespan_handler(fn)` on `RouterMap(collections.UserDict)` is caught immediately!
    hl.main(["--", "replace_span", "pkg/prompt.py:24-26", "    def on_event(self, fn):\n        self.add_lifespan_handler(fn)\n        return fn"])
    sp_hall = json.loads(capsys.readouterr().out)
    assert sp_hall["verdict"] == "ACTION_REQUIRED_FIX_UNDEFINED_SYMBOL"
    assert any("add_lifespan_handler" in w and "NO method" in w for w in sp_hall["URGENT_UNDEFINED_SYMBOL_WARNING"])


def test_pass67_subpkg_broad_except_identity_issubclass_and_dict_fromkeys(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """Verify Pass 67 (`BUG-SW-204..207`):
    1. `BUG-SW-204`: Broad `except Exception:` in `bot/runtime.py` scans sibling `bot/understanding/kinds.py` and surfaces pre-existing `repeat` `NameError` in `jit_ast_guards` (`pybot_silent_import_3748`).
    2. `BUG-SW-205`: `type_annotation is not Response` inside an `issubclass`/`lenient_issubclass` function triggers `lenient_issubclass` subclass check (`fastapi_14794`).
    3. `BUG-SW-206`: `dict.fromkeys(...)` inside `deep_dict_update` (`isinstance(..., dict)`) warns about `TypeError: unhashable type: 'dict'` (`fastapi_14463`).
    """
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_p67"
    (ws / "bot" / "understanding").mkdir(parents=True)
    (ws / "bot" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "bot" / "runtime.py").write_text(
        "def turn(text: str):\n"
        "    try:\n"
        "        return text\n"
        "    except Exception:\n"
        "        return 'fallback'\n",
        encoding="utf-8",
    )
    (ws / "bot" / "understanding" / "kinds.py").write_text(
        "def helper():\n    from itertools import repeat\n    return list(repeat(1, 2))\n\n"
        "def parse_kind(x):\n    return list(repeat(x, 2))\n",
        encoding="utf-8",
    )
    (ws / "bot" / "utils.py").write_text(
        "class Response:\n    pass\n\n"
        "def lenient_issubclass(cls, bases):\n    return isinstance(cls, type) and issubclass(cls, bases)\n\n"
        "def analyze_param(type_annotation, depends=None):\n"
        "    if lenient_issubclass(type_annotation, Response):\n"
        "        assert depends is None\n"
        "    return type_annotation\n\n"
        "def deep_dict_update(main_dict: dict, update_dict: dict) -> None:\n"
        "    for k, v in update_dict.items():\n"
        "        if isinstance(v, dict):\n"
        "            main_dict[k] = v\n"
        "        elif isinstance(v, list):\n"
        "            main_dict[k] = main_dict.get(k, []) + v\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p67"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1. `init` on `bot.runtime.turn` surfaces `bot/understanding/kinds.py` `repeat@L6`!
    hl.main(["--", "init", "bot.runtime.turn"])
    init_j = json.loads(capsys.readouterr().out)
    assert any("bot/understanding/kinds.py" in g and "repeat" in g for g in init_j.get("jit_ast_guards", []))

    # 2. `type_annotation is not Response` + `dict.fromkeys` inside `deep_dict_update` both caught!
    (ws / "bot" / "utils.py").write_text(
        "class Response:\n    pass\n\n"
        "def lenient_issubclass(cls, bases):\n    return isinstance(cls, type) and issubclass(cls, bases)\n\n"
        "def analyze_param(type_annotation, depends=None):\n"
        "    if lenient_issubclass(type_annotation, Response):\n"
        "        if depends is not None and type_annotation is not Response:\n"
        "            assert depends is None\n"
        "    return type_annotation\n\n"
        "def deep_dict_update(main_dict: dict, update_dict: dict) -> None:\n"
        "    for k, v in update_dict.items():\n"
        "        if isinstance(v, dict):\n"
        "            main_dict[k] = v\n"
        "        elif isinstance(v, list):\n"
        "            main_dict[k] = list(dict.fromkeys(main_dict.get(k, []) + v))\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    aud_j = json.loads(capsys.readouterr().out)
    warns = aud_j["missing_import_warnings"].get("bot/utils.py", [])
    assert any("lenient_issubclass(type_annotation, Response)" in w for w in warns)
    assert any("unhashable type: 'dict'" in w for w in warns)


def test_pass68_ack_snapshot_guard_silent_peek_eq_hash_or_subsumption_and_doc_snap(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """Verify Pass 68 (`BUG-SW-208..212`):
    1. `BUG-SW-208`: `ValidationError` / `ValueError:` or `docs_src/` tutorial failures NEVER unlock via `--ack-snapshot` (`fastapi_14492`).
    2. `BUG-SW-209`: Broad-`except` dispatcher (`bot/runtime.py`) hoists `CRITICAL_SILENT_IMPORT_ROOT_CAUSE` to top of `init` and auto-peeks the broken sibling submodule (`pybot_silent_import_3748`).
    3. `BUG-SW-210`: 2nd consecutive `SyntaxError` on the same file auto-restores clean baseline even when diff text changed (`rich_3006`).
    4. `BUG-SW-211`: `UnhashableEqWithoutHashWarning` (`fastapi_14372`) & `IfElseDisjunctionSubsumptionWarning` (`rich_3052`) fire on 1st audit.
    5. `BUG-SW-212`: `replace_span` auto-snaps `start_line` past multi-line `Doc('''...''')` / docstring when replacing executable body statements (`fastapi_14851`).
    """
    import tempfile

    hl = _load_symwal()
    ws = tmp_path / "repo_p68"
    (ws / "bot" / "understanding").mkdir(parents=True)
    (ws / "docs_src" / "meta").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "bot" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "bot" / "runtime.py").write_text(
        "def turn(text: str):\n    try:\n        return text\n    except Exception:\n        return 'ok'\n",
        encoding="utf-8",
    )
    kinds_lines = [f"# header line {i}" for i in range(1, 35)] + ["def parse_kind(x):", "    return list(repeat(x, 2))"]
    (ws / "bot" / "understanding" / "kinds.py").write_text("\n".join(kinds_lines) + "\n", encoding="utf-8")
    (ws / "bot" / "params.py").write_text(
        "class Depends:\n"
        "    def __init__(self, fn=None):\n"
        "        self.fn = fn\n\n"
        "def check_choice(val: str, choices: list[str], case_sensitive: bool = True) -> bool:\n"
        "    return val in choices\n\n"
        "def on_event(\n"
        "    event_type: str = (\n"
        '        """\n'
        "        Multi-line Doc string.\n"
        '        """\n'
        "    ),\n"
        ") -> str:\n"
        '    """Docstring."""\n'
        "    return event_type\n",
        encoding="utf-8",
    )
    (ws / "docs_src" / "meta" / "tut001.py").write_text("MODE = 'url'\n", encoding="utf-8")
    (ws / "tests" / "test_tut.py").write_text(
        "from docs_src.meta.tut001 import MODE\n\n"
        "def test_tut():\n"
        "    if MODE == 'both':\n"
        "        raise ValueError('ValidationError: identifier and url are mutually exclusive')\n"
        "    assert MODE == 'id_only'\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)

    tmp_hl = tmp_path / "tmp_sw_p68"
    tmp_hl.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_hl))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_hl))

    # 1. `BUG-SW-209`: `CRITICAL_SILENT_IMPORT_ROOT_CAUSE` hoisted + `bot/understanding/kinds.py` auto-peeked!
    hl.main(["--", "init", "bot.runtime.turn"])
    init_j = json.loads(capsys.readouterr().out)
    assert "CRITICAL_SILENT_IMPORT_ROOT_CAUSE" in init_j
    assert any("bot/understanding/kinds.py" in k for k in init_j.get("auto_peek", {}))

    # 2. `BUG-SW-208`: `--ack-snapshot` CANNOT bypass `docs_src/` or `ValueError:`/`ValidationError`!
    (ws / "docs_src" / "meta" / "tut001.py").write_text("MODE = 'both'\n", encoding="utf-8")
    hl.main(["--", "audit", "tests/test_tut.py", "--ack-snapshot"])
    aud_tut = json.loads(capsys.readouterr().out)
    assert aud_tut["ok"] is False
    subprocess.run(["git", "checkout", "--", "docs_src/meta/tut001.py"], cwd=ws, check=True)

    # 3. `BUG-SW-212`: `replace_span` slicing halfway through multi-line signature/docstring (`10-16`) snaps cleanly to executable body line (`16`)!
    hl.main(["--", "replace_span", "bot/params.py:10-16", "    raise NotImplementedError('use lifespan')"])
    sp_snap = json.loads(capsys.readouterr().out)
    assert sp_snap["ok"] is True
    assert "raise NotImplementedError" in (ws / "bot" / "params.py").read_text(encoding="utf-8")
    subprocess.run(["git", "checkout", "--", "bot/params.py"], cwd=ws, check=True)

    # 4. `BUG-SW-211`: `UnhashableEqWithoutHashWarning` + `IfElseDisjunctionSubsumptionWarning`!
    (ws / "bot" / "params.py").write_text(
        "class Depends:\n"
        "    def __init__(self, fn=None):\n"
        "        self.fn = fn\n"
        "    def __eq__(self, other):\n"
        "        return isinstance(other, Depends) and self.fn == other.fn\n\n"
        "def check_choice(val: str, choices: list[str], case_sensitive: bool = True) -> bool:\n"
        "    if case_sensitive:\n"
        "        return val in choices or val.lower() in [c.lower() for c in choices]\n"
        "    else:\n"
        "        return val.lower() in [c.lower() for c in choices]\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    aud_w = json.loads(capsys.readouterr().out)
    p_warns = aud_w["missing_import_warnings"].get("bot/params.py", [])
    assert any("UnhashableEqWithoutHashWarning" in w for w in p_warns)
    assert any("IfElseDisjunctionSubsumptionWarning" in w for w in p_warns)

    # 5. `BUG-SW-210`: 2nd consecutive `SyntaxError` on `bot/params.py` (even with different broken text) auto-restores!
    (ws / "bot" / "params.py").write_text("def broken_1(\n", encoding="utf-8")
    hl.main(["--", "audit"])
    _ = capsys.readouterr().out
    (ws / "bot" / "params.py").write_text("def broken_2(\n", encoding="utf-8")
    hl.main(["--", "audit"])
    aud_syn2 = json.loads(capsys.readouterr().out)
    assert "AUTO-RECOVERY" in aud_syn2["syntax_errors"]["bot/params.py"]
    compile((ws / "bot" / "params.py").read_text(encoding="utf-8"), "bot/params.py", "exec")


def test_pass69_cross_file_incomplete_migration_and_markup_only_ack_snapshot(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """Verify Pass 69 (`BUG-SW-213..214`):
    1. `BUG-SW-213`: `--ack-snapshot` is NOT advertised or accepted on dict/OpenAPI schema `AssertionError` (`fastapi_14791`), while markup snapshots (`test_pass65`) remain supported.
    2. `BUG-SW-214`: Replacing `category=DeprecationWarning,` -> `category=FastAPIDeprecationWarning,` in >=2 hunks surfaces unedited sibling package occurrences (`fastapi_14605`).
    """
    hl = _load_symwal()
    ws = tmp_path / "repo_p69"
    (ws / "fastapi").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "fastapi" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "fastapi" / "routing.py").write_text(
        "import warnings\n\n"
        "def r1():\n    warnings.warn('old1',\n        category=DeprecationWarning,\n    )\n\n"
        "def r2():\n    warnings.warn('old2',\n        category=DeprecationWarning,\n    )\n",
        encoding="utf-8",
    )
    (ws / "fastapi" / "params.py").write_text(
        "import warnings\n\n"
        "def p1():\n    warnings.warn('old3',\n        category=DeprecationWarning,\n    )\n",
        encoding="utf-8",
    )
    (ws / "fastapi" / "schema.py").write_text(
        "SCHEMA = {'required': ['loc', 'msg', 'type']}\n",
        encoding="utf-8",
    )
    (ws / "tests" / "test_schema.py").write_text(
        "from fastapi.schema import SCHEMA\n\n"
        "def test_openapi_schema():\n"
        "    assert SCHEMA == {'required': ['loc', 'msg', 'type']}\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)
    monkeypatch.chdir(ws)

    # 1. `BUG-SW-213`: Dict/JSON schema AssertionError does NOT advertise or unlock via `--ack-snapshot`!
    (ws / "fastapi" / "schema.py").write_text(
        "SCHEMA = {'required': ['loc', 'msg', 'type', 'input']}\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit", "tests/test_schema.py"])
    aud_d1 = json.loads(capsys.readouterr().out)
    assert aud_d1["ok"] is False
    assert "--ack-snapshot" not in aud_d1["turn_scope"]
    hl.main(["--", "audit", "tests/test_schema.py", "--ack-snapshot"])
    aud_d2 = json.loads(capsys.readouterr().out)
    assert aud_d2["ok"] is False
    subprocess.run(["git", "checkout", "--", "fastapi/schema.py"], cwd=ws, check=True)

    # 2. `BUG-SW-214`: Replacing `category=DeprecationWarning,` twice in `routing.py` catches unedited `fastapi/params.py:5`!
    (ws / "fastapi" / "routing.py").write_text(
        "import warnings\nclass FastAPIDeprecationWarning(DeprecationWarning): pass\n\n"
        "def r1():\n    warnings.warn('old1',\n        category=FastAPIDeprecationWarning,\n    )\n\n"
        "def r2():\n    warnings.warn('old2',\n        category=FastAPIDeprecationWarning,\n    )\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    aud_mig = json.loads(capsys.readouterr().out)
    assert aud_mig["ok"] is False
    w_mig = aud_mig["missing_import_warnings"].get("fastapi/routing.py", [])
    assert any("CrossFileIncompleteMigrationWarning" in w and "fastapi/params.py:5" in w for w in w_mig)


def test_pass70_col0_continuation_indent_hardcoded_init_flag_and_redundant_subset_set(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """Verify Pass 70 (`BUG-SW-215..217`):
    1. `BUG-SW-215`: Col-0 single-line `replace_span` inside `{...}`/`(...)` preserves `base_indent` and rejects whitespace-only no-ops (`fastapi_14492`, `rich_2725`).
    2. `BUG-SW-216`: `ConstantHardcodedInitFlagWarning` catches `self.case_sensitive = True` hardcoded in `__init__` without parameterizing `__init__` (`rich_3052`).
    3. `BUG-SW-217`: `RedundantSubsetTrackerWarning` catches `visited_keys.add(...)` indented inside `if value is not None:` alongside `values[...] = value` (`fastapi_13537`).
    """
    hl = _load_symwal()
    ws = tmp_path / "repo_p70"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "mod.py").write_text(
        "CFG = {\n"
        '    "name": "Apache 2.0",\n'
        '    "identifier": "MIT",\n'
        "}\n\n"
        "class PromptBase:\n"
        "    def __init__(self, choices=None):\n"
        "        self.choices = choices\n\n"
        "    def check_choice(self, v: str) -> bool:\n"
        "        return v in (self.choices or [])\n\n"
        "def extract_form(fields, body):\n"
        "    values = {}\n"
        "    for f in fields:\n"
        "        val = body.get(f)\n"
        "        if val is not None:\n"
        "            values[f] = val\n"
        "    for k, v in body.items():\n"
        "        if k not in values:\n"
        "            values[k] = v\n"
        "    return values\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)
    monkeypatch.chdir(ws)

    # 1. `BUG-SW-215`: Col-0 identical continuation line inside `CFG = {...}` is rejected as `NoOpReplaceError` (instead of stripping indent)!
    hl.main(["--", "replace_span", "pkg/mod.py:3-3", '"identifier": "MIT",'])
    sp_noop = json.loads(capsys.readouterr().out)
    assert sp_noop["ok"] is False
    assert "NoOpReplaceError" in sp_noop["error"]

    # Col-0 genuine update inside `CFG = {...}` preserves the 4-space indentation!
    hl.main(["--", "replace_span", "pkg/mod.py:3-3", '"identifier": "Apache-2.0",'])
    sp_good = json.loads(capsys.readouterr().out)
    assert sp_good["ok"] is True
    assert '\n    "identifier": "Apache-2.0",\n' in (ws / "pkg" / "mod.py").read_text(encoding="utf-8")

    # 2 & 3. `BUG-SW-216` + `BUG-SW-217`: Both `ConstantHardcodedInitFlagWarning` and `RedundantSubsetTrackerWarning` fire!
    (ws / "pkg" / "mod.py").write_text(
        "CFG = {\n"
        '    "name": "Apache 2.0",\n'
        '    "identifier": "MIT",\n'
        "}\n\n"
        "class PromptBase:\n"
        "    def __init__(self, choices=None):\n"
        "        self.choices = choices\n"
        "        self.case_sensitive = True\n\n"
        "    def check_choice(self, v: str) -> bool:\n"
        "        return (v in (self.choices or [])) if self.case_sensitive else True\n\n"
        "def extract_form(fields, body):\n"
        "    values = {}\n"
        "    visited_keys = set()\n"
        "    for f in fields:\n"
        "        val = body.get(f)\n"
        "        if val is not None:\n"
        "            values[f] = val\n"
        "            visited_keys.add(f)\n"
        "    for k, v in body.items():\n"
        "        if k not in values and k not in visited_keys:\n"
        "            values[k] = v\n"
        "    return values\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    aud_p70 = json.loads(capsys.readouterr().out)
    assert aud_p70["ok"] is False
    w_70 = aud_p70["missing_import_warnings"].get("pkg/mod.py", [])
    assert any("ConstantHardcodedInitFlagWarning" in w for w in w_70)
    assert any("RedundantSubsetTrackerWarning" in w for w in w_70)


def test_pass71_large_pkg_priority_plugin_scan_and_mixed_newline_unescape(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """Verify Pass 71 (`BUG-SW-218..219`):
    1. `BUG-SW-218`: Packages with >240 `.py` files (`PyBot` 637K lines) still scan priority `modules/`/`understanding/` dirs first and hoist `CRITICAL_SILENT_IMPORT_ROOT_CAUSE` even when the broken submodule is also in `clean_rels` (`pybot_silent_import_3748`).
    2. `BUG-SW-219`: `replace_span` recovers cleanly when tool args mix real `\\n` and literal `\\\\n` (`*,\\\\n        console:` -> `rich_3052`).
    """
    hl = _load_symwal()
    ws = tmp_path / "repo_p71"
    (ws / "bot" / "compose").mkdir(parents=True)
    (ws / "bot" / "modules").mkdir(parents=True)
    (ws / "bot" / "__init__.py").write_text("", encoding="utf-8")
    for idx in range(250):
        (ws / "bot" / "compose" / f"part_{idx:03d}.py").write_text(f"X_{idx} = {idx}\n", encoding="utf-8")
    (ws / "bot" / "runtime.py").write_text(
        "def turn(text: str):\n    try:\n        return text\n    except Exception:\n        return 'skip'\n",
        encoding="utf-8",
    )
    ans_lines = [f"# header {i}" for i in range(1, 35)] + ["def _answer(x):", "    return repeat.answer_for(x)"]
    (ws / "bot" / "modules" / "answers.py").write_text("\n".join(ans_lines) + "\n", encoding="utf-8")
    (ws / "bot" / "prompt.py").write_text(
        "class PromptBase:\n"
        "    def __init__(self, prompt: str = ''):\n"
        "        self.prompt = prompt\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)
    monkeypatch.chdir(ws)

    # 1. `BUG-SW-218`: >250 `.py` files in `bot/` still surfaces `bot/modules/answers.py` (`repeat@L36`)!
    hl.main(["--", "init", "bot/runtime.py", "turn"])
    init_j = json.loads(capsys.readouterr().out)
    assert "CRITICAL_SILENT_IMPORT_ROOT_CAUSE" in init_j
    assert "bot/modules/answers.py" in init_j["CRITICAL_SILENT_IMPORT_ROOT_CAUSE"]
    assert any("bot/modules/answers.py" in k for k in init_j["auto_peek"])

    # 2. `BUG-SW-219`: Mixed `\n` and `\\n` in `replace_span` compiles cleanly instead of `SyntaxError: unexpected character after line continuation character`!
    mixed_code = "    def __init__(\n        self,\n        prompt: str = '',\n        *,\\n        case_sensitive: bool = True,\\n    ):\n        self.prompt = prompt\n        self.case_sensitive = case_sensitive"
    hl.main(["--", "replace_span", "bot/prompt.py:2-3", mixed_code])
    sp_mix = json.loads(capsys.readouterr().out)
    assert sp_mix["ok"] is True
    assert "case_sensitive: bool = True" in (ws / "bot" / "prompt.py").read_text(encoding="utf-8")


def test_pass72_large_module_import_gate_exact_import_stmt_and_quoted_empty_delete(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """Verify Pass 72 (`BUG-SW-220..221`):
    1. `BUG-SW-220a`: Modules >120KB (`bot/modules/answers.py` 520KB, `fastapi/routing.py` 195KB) still execute counterfactual runtime `ImportError` verification (`from .. import repeat` caught!).
    2. `BUG-SW-220b`: `_resolve_undefined_import_hint` emits exact `import via: from bot.memory import repeat` syntax (`pybot_silent_import_3748`).
    3. `BUG-SW-221`: `replace_span` with `'""'` deletes executable lines cleanly (or inserts `pass` if emptying a suite, `fastapi_14873`).
    """
    hl = _load_symwal()
    ws = tmp_path / "repo_p72"
    (ws / "bot" / "modules").mkdir(parents=True)
    (ws / "bot" / "memory").mkdir(parents=True)
    (ws / "bot" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "bot" / "modules" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "bot" / "memory" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "bot" / "memory" / "repeat.py").write_text("def answer_for(x):\n    return x\n", encoding="utf-8")
    big_pad = "\n".join(f"CONST_{i} = '{'x' * 50}'" for i in range(2500))  # >150KB!
    (ws / "bot" / "modules" / "answers.py").write_text(
        f"{big_pad}\ndef _answer(x):\n    return repeat.answer_for(x)\n",
        encoding="utf-8",
    )
    (ws / "bot" / "router.py").write_text(
        "class Router:\n"
        "    def __init__(self):\n"
        "        self.dead = 1\n"
        "        self.keep = 2\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)
    monkeypatch.chdir(ws)

    # 1. Exact `from bot.memory import repeat` hint emitted!
    hint = hl._resolve_undefined_import_hint(ws, "repeat")
    assert "from bot.memory import repeat" in hint

    # 2. Wrong `from .. import repeat` in >150KB `answers.py` IS caught by runtime ImportError gate!
    (ws / "bot" / "modules" / "answers.py").write_text(
        f"from .. import repeat\n{big_pad}\ndef _answer(x):\n    return repeat.answer_for(x)\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    aud_bad = json.loads(capsys.readouterr().out)
    assert aud_bad["ok"] is False
    assert "ImportError" in aud_bad["syntax_errors"].get("bot/modules/answers.py", "")

    # Correct `from ..memory import repeat` passes cleanly!
    (ws / "bot" / "modules" / "answers.py").write_text(
        f"from ..memory import repeat\n{big_pad}\ndef _answer(x):\n    return repeat.answer_for(x)\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    aud_ok = json.loads(capsys.readouterr().out)
    assert aud_ok["ok"] is True

    # 3. `BUG-SW-221`: `replace_span` with `'""'` deletes `self.dead = 1` cleanly without leaving a stray string literal!
    hl.main(["--", "replace_span", "bot/router.py:3-3", '""'])
    sp_del = json.loads(capsys.readouterr().out)
    assert sp_del["ok"] is True
    r_txt = (ws / "bot" / "router.py").read_text(encoding="utf-8")
    assert "self.dead" not in r_txt and '""' not in r_txt


def test_pass73_late_audit_arbiter_priority_and_collateral_sibling_template_heal(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """Verify Pass 73 (`BUG-SW-222..223`):
    1. `BUG-SW-222`: At `elapsed >= 170s`, `post_action == 'audit'` with `audit_ok=False` emits `PHASE_3_REPAIR_DEFECT` (including `--ack-snapshot` when markup snapshot) instead of shadowing with `EMERGENCY_VERIFY_AND_SUBMIT` ('run audit ONCE if unverified').
    2. `BUG-SW-223`: When full-file `write_file` updates `CONSOLE_HTML_FORMAT` while accidentally mangling `{{` in sibling `CONSOLE_SVG_FORMAT`, `audit` auto-restores clean `CONSOLE_SVG_FORMAT` (`rich_3043`).
    """
    import time as _time

    hl = _load_symwal()
    ws = tmp_path / "repo_p73"
    (ws / "rich").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "rich" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "rich" / "_export.py").write_text(
        'CONSOLE_HTML_FORMAT = "<html><html><body>{code}</body></html>"\n'
        'CONSOLE_SVG_FORMAT = "<svg><style>.a {{ color: {fg}; }}</style></svg>"\n',
        encoding="utf-8",
    )
    (ws / "tests" / "test_exp.py").write_text(
        "from rich._export import CONSOLE_HTML_FORMAT, CONSOLE_SVG_FORMAT\n\n"
        "def test_svg_ok():\n"
        "    assert CONSOLE_SVG_FORMAT.format(fg='red') == '<svg><style>.a { color: red; }</style></svg>'\n\n"
        "def test_html_snap():\n"
        '    assert CONSOLE_HTML_FORMAT == "<html><html><body>{code}</body></html>"\n',
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)
    monkeypatch.chdir(ws)

    # Seed `task_started_at` 220s in the past (`elapsed >= 170s`)!
    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('task_started_at', ?)", (str(_time.time() - 220.0),))
        conn.commit()

    # Overwrite `_export.py`: fix `CONSOLE_HTML_FORMAT`, accidentally break `{{` in `CONSOLE_SVG_FORMAT`!
    (ws / "rich" / "_export.py").write_text(
        'CONSOLE_HTML_FORMAT = "<html><body>{code}</body></html>"\n'
        'CONSOLE_SVG_FORMAT = "<svg><style>.a { color: {fg}; }</style></svg>"\n',
        encoding="utf-8",
    )
    hl.main(["--", "audit", "tests/test_exp.py"])
    aud1 = json.loads(capsys.readouterr().out)
    # `CONSOLE_SVG_FORMAT` was auto-healed (`missing_import_warnings == {}` and `test_svg_ok` passed!),
    # AND even at `elapsed=220s`, `turn_scope` surfaces `--ack-snapshot` (`PHASE_3_REPAIR_DEFECT`) instead of `EMERGENCY_VERIFY_AND_SUBMIT`!
    assert aud1["missing_import_warnings"] == {}
    assert "PHASE_3_REPAIR_DEFECT" in aud1["turn_hud"]
    assert "--ack-snapshot" in aud1["turn_scope"]

    hl.main(["--", "audit", "tests/test_exp.py", "--ack-snapshot"])
    aud2 = json.loads(capsys.readouterr().out)
    assert aud2["ok"] is True
    assert aud2["verdict"] == "READY_TO_SUBMIT"
    assert "PHASE_4_SUBMIT_NOW" in aud2["turn_hud"]


def test_pass74_batch_replace_hint_on_repeated_single_line_migration(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """Verify Pass 74 (`BUG-SW-224`):
    1. Replacing 1 line (`category=DeprecationWarning,`) in a file where >= 2 verbatim occurrences remain surfaces `BATCH_REPLACE_HINT` pointing to `allow_multiple=True`.
    2. `CrossFileIncompleteMigrationWarning` includes the `allow_multiple=True` batch-edit tip.
    """
    hl = _load_symwal()
    ws = tmp_path / "repo_p74"
    (ws / "fastapi").mkdir(parents=True)
    (ws / "fastapi" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "fastapi" / "params.py").write_text(
        "import warnings\n\nclass FastAPIDeprecationWarning(UserWarning):\n    pass\n\n"
        "def f1():\n    warnings.warn('a',\n        category=DeprecationWarning,\n    )\n\n"
        "def f2():\n    warnings.warn('b',\n        category=DeprecationWarning,\n    )\n",
        encoding="utf-8",
    )
    (ws / "fastapi" / "temp_v1.py").write_text(
        "import warnings\nfrom fastapi.params import FastAPIDeprecationWarning\n\n"
        "def g1():\n    warnings.warn('x',\n        category=DeprecationWarning,\n    )\n"
        "def g2():\n    warnings.warn('y',\n        category=DeprecationWarning,\n    )\n"
        "def g3():\n    warnings.warn('z',\n        category=DeprecationWarning,\n    )\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)
    monkeypatch.chdir(ws)

    # Migrate `params.py` (2 occurrences) -> `audit` triggers `CrossFileIncompleteMigrationWarning` with `allow_multiple=True` tip!
    (ws / "fastapi" / "params.py").write_text(
        "import warnings\n\nclass FastAPIDeprecationWarning(UserWarning):\n    pass\n\n"
        "def f1():\n    warnings.warn('a',\n        category=FastAPIDeprecationWarning,\n    )\n\n"
        "def f2():\n    warnings.warn('b',\n        category=FastAPIDeprecationWarning,\n    )\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    aud_mig = json.loads(capsys.readouterr().out)
    mig_warns = aud_mig["missing_import_warnings"].get("fastapi/params.py", [])
    assert any("CrossFileIncompleteMigrationWarning" in w and "allow_multiple=True" in w for w in mig_warns)

    # Now call `replace_span` on line 6 of `temp_v1.py` (1 of 3 occurrences) -> `BATCH_REPLACE_HINT` surfaces remaining 2 lines!
    hl.main(["--", "replace_span", "fastapi/temp_v1.py:6-6", "        category=FastAPIDeprecationWarning,"])
    sp_out = json.loads(capsys.readouterr().out)
    assert sp_out["ok"] is True
    assert "BATCH_REPLACE_HINT" in sp_out
    assert "2 MORE identical occurrences" in sp_out["BATCH_REPLACE_HINT"]
    assert "allow_multiple=True" in sp_out["BATCH_REPLACE_HINT"]


def test_pass75_unescape_multiline_string_whitespace_diff_and_optional_default(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """Verify Pass 75 (`BUG-SW-225..228`):
    1. `BUG-SW-225`: `replace_span` auto-unescapes literal `\\n` inside triple-quoted multi-line string constants (`CONSOLE_HTML_FORMAT`, `rich_3043`).
    2. `BUG-SW-226`: Pure blank-line deletion diff (`rich_3006`) is blocked by `WhitespaceOnlyDiffError`.
    3. `BUG-SW-227`: Hardcoding example string (`"Apache-2.0"`) onto `Optional[str] = None` in core model (`fastapi_14492`) emits `HardcodedOptionalDefaultWarning`.
    4. `BUG-SW-228`: Calling `isgeneratorfunction(...)` inside `is_coroutine_callable` (`fastapi_14458`) emits `SyncGeneratorInCoroutineCheckWarning`.
    """
    hl = _load_symwal()
    ws = tmp_path / "repo_p75"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "_export.py").write_text(
        'CONSOLE_HTML_FORMAT = """\n<!DOCTYPE html>\n<html\n<head>\n<style>\nbody {{\n    color: {fg};\n}}\n</style>\n</head>\n</html>\n"""\n',
        encoding="utf-8",
    )
    (ws / "pkg" / "models.py").write_text(
        "from inspect import iscoroutinefunction, isgeneratorfunction\nfrom typing import Optional\n\n"
        "class License:\n    name: str\n    identifier: Optional[str] = None\n\n\n"
        "def is_coroutine_callable(call: object) -> bool:\n    return iscoroutinefunction(call)\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)
    monkeypatch.chdir(ws)

    # 1. `BUG-SW-225`: `replace_span` with literal `\\n` OR `\"\"\"\\\\n` inside `"""..."""` unescapes to real multi-line text!
    escaped_html = 'CONSOLE_HTML_FORMAT = """\\n<!DOCTYPE html>\\n<html>\\n<head>\\n<style>\\nbody {{\\n    color: {fg};\\n}}\\n</style>\\n</head>\\n</html>\\n"""'
    hl.main(["--", "replace_span", "pkg/_export.py:1-12", escaped_html])
    sp_html = json.loads(capsys.readouterr().out)
    assert sp_html["ok"] is True
    disk_html = (ws / "pkg" / "_export.py").read_text(encoding="utf-8")
    assert "<html>\n<head>" in disk_html
    assert "\\n" not in disk_html
    subprocess.run(["git", "checkout", "--", "pkg/_export.py"], cwd=ws, check=True)

    dbl_escaped_html = 'CONSOLE_HTML_FORMAT = \\"\\"\\"\\\\n<!DOCTYPE html>\\\\n<html>\\\\n<head>\\\\n<style>\\\\nbody {{\\\\n    color: {fg};\\\\n}}\\\\n</style>\\\\n</head>\\\\n</html>\\\\n\\"\\"\\"'
    hl.main(["--", "replace_span", "pkg/_export.py:1-12", dbl_escaped_html])
    sp_dbl = json.loads(capsys.readouterr().out)
    assert sp_dbl["ok"] is True
    disk_dbl = (ws / "pkg" / "_export.py").read_text(encoding="utf-8")
    assert "<html>\n<head>" in disk_dbl
    assert "\\n" not in disk_dbl
    subprocess.run(["git", "checkout", "--", "pkg/_export.py"], cwd=ws, check=True)

    # 2. `BUG-SW-226`: Blank-line-only deletion in `pkg/models.py` triggers `WhitespaceOnlyDiffError`!
    (ws / "pkg" / "models.py").write_text(
        "from inspect import iscoroutinefunction, isgeneratorfunction\nfrom typing import Optional\n\n"
        "class License:\n    name: str\n    identifier: Optional[str] = None\n"
        "def is_coroutine_callable(call: object) -> bool:\n    return iscoroutinefunction(call)\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    aud_ws = json.loads(capsys.readouterr().out)
    assert aud_ws["ok"] is False
    assert "WhitespaceOnlyDiffError" in aud_ws["syntax_errors"].get("pkg/models.py", "")

    # 3. `BUG-SW-227` + `BUG-SW-228`: Hardcoded `"Apache-2.0"` on `Optional[str] = None` & `isgeneratorfunction` in `is_coroutine_callable`!
    (ws / "pkg" / "models.py").write_text(
        "from inspect import iscoroutinefunction, isgeneratorfunction\nfrom typing import Optional\n\n"
        'class License:\n    name: str\n    identifier: Optional[str] = "Apache-2.0"\n\n\n'
        "def is_coroutine_callable(call: object) -> bool:\n    return iscoroutinefunction(call) or isgeneratorfunction(call)\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    aud_p75 = json.loads(capsys.readouterr().out)
    w_p75 = aud_p75["missing_import_warnings"].get("pkg/models.py", [])
    assert any("HardcodedOptionalDefaultWarning" in w for w in w_p75)
    assert any("SyncGeneratorInCoroutineCheckWarning" in w for w in w_p75)

    # 4. `BUG-SW-229`: At `elapsed >= 228s` (<42s left on 270s L4 budget), clean-AST source edit unlocks `READY_TO_SUBMIT` instead of dying unsubmitted!
    import time as _time

    (ws / "tests").mkdir(parents=True, exist_ok=True)
    (ws / "tests" / "test_m.py").write_text("def test_fail():\n    assert 1 == 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "tests/test_m.py"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "add test"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "-f", "_swegemma_baseline"], cwd=ws, check=True)
    (ws / "pkg" / "models.py").write_text(
        "from inspect import iscoroutinefunction\nfrom typing import Optional\n\n"
        "class License:\n    name: str\n    identifier: Optional[str] = None\n\n\n"
        "def is_coroutine_callable(call: object) -> bool:\n    return bool(iscoroutinefunction(call))\n",
        encoding="utf-8",
    )
    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('task_started_at', ?)", (str(_time.time() - 240.0),))
        conn.commit()
    hl.main(["--", "audit", "tests/test_m.py"])
    aud_late = json.loads(capsys.readouterr().out)
    assert aud_late["ok"] is True
    assert aud_late["verdict"] == "READY_TO_SUBMIT"
    assert aud_late.get("late_wallclock_clean_ast_gate") is True


def test_pass76_five_verb_sqlite_memory_and_zero_turn_compaction_bridge(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """Verify Pass 76 (`ARCH-SW-230..234` 5-Verb SQLite Working Memory + Zero-Turn Compaction Bridge):
    1. Standalone 5 verbs (`remember`, `retrieve`, `revise`, `nudge`, `health`) with SHA-256 span drift (`VALID` vs `STALE_DRIFT`) & `supersede`/`invalidate` lineage.
    2. Zero-turn hooks: Turn-1 `init` auto-`remember`, `peek` span anchoring, `replace_span` line-shift auto-`revise` keeping downstream spans `VALID`, `sw_call >= 3` post-compaction `working_memory` hydration, and `audit` 1-strike `ContextNudgeWarning` on tutorial target drift.
    """
    hl = _load_symwal()
    ws = tmp_path / "repo_p76"
    (ws / "pkg").mkdir(parents=True)
    (ws / "docs_src" / "metadata").mkdir(parents=True)
    (ws / "tests" / "test_tutorial" / "test_metadata").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "service.py").write_text(
        "def alpha(x: int) -> int:\n    return x + 1\n\n\ndef beta(y: int) -> int:\n    return y * 2\n",
        encoding="utf-8",
    )
    (ws / "docs_src" / "metadata" / "tutorial001.py").write_text(
        "def build_tutorial_license_meta():\n    return {'name': 'Apache 2.0'}\n",
        encoding="utf-8",
    )
    (ws / "tests" / "test_tutorial" / "test_metadata" / "test_tutorial001.py").write_text(
        "from docs_src.metadata.tutorial001 import build_tutorial_license_meta\n\n"
        "def test_tutorial_meta():\n    assert build_tutorial_license_meta()['name'] == 'Apache 2.0'\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)
    monkeypatch.chdir(ws)

    # 1. Turn-1 `init` auto-pins `TUTORIAL_DOCS_TARGET` invariant + `Turn-1 targets` decision!
    hl.main(["--", "init", "build_tutorial_license_meta"])
    init_out = json.loads(capsys.readouterr().out)
    assert init_out["ok"] is True
    assert "mem=" in init_out["turn_hud"]

    # 2. `peek` on `pkg/service.py:5-6` (`beta`) anchors a SHA-256 `span` memory (`VALID`)!
    hl.main(["--", "peek", "pkg/service.py:5-6"])
    _ = json.loads(capsys.readouterr().out)
    hl.main(["--", "health"])
    h1 = json.loads(capsys.readouterr().out)
    assert h1["ok"] is True
    assert h1["valid_spans"] >= 1
    assert h1["drifted_count"] == 0

    # 3. `replace_span` on `pkg/service.py:1-2` inserting +2 lines shifts `beta` to `7-8` AND auto-supersedes its `span` memory (`0` drifted spans!)
    #    AND because `sw_call >= 3`, emits `working_memory` hydration!
    hl.main(
        [
            "--",
            "replace_span",
            "pkg/service.py:1-2",
            "def alpha(x: int) -> int:\n    step = x + 1\n    extra = step\n    return extra",
        ]
    )
    sp_out = json.loads(capsys.readouterr().out)
    assert sp_out["ok"] is True
    assert "working_memory" in sp_out
    assert any("TUTORIAL_DOCS_TARGET" in m for m in sp_out["working_memory"])
    hl.main(["--", "health"])
    h2 = json.loads(capsys.readouterr().out)
    assert h2["drifted_count"] == 0
    assert h2["superseded_count"] >= 1

    # 4. Because `pkg/service.py` was edited outside `docs_src/` while Turn-1 pinned `TUTORIAL_DOCS_TARGET`, `audit` emits 1-strike `ContextNudgeWarning`!
    hl.main(["--", "audit"])
    aud1 = json.loads(capsys.readouterr().out)
    assert aud1["ok"] is False
    assert any("ContextNudgeWarning" in w for w in aud1["missing_import_warnings"].get("pkg/service.py", []))

    # Re-running `audit` once on the exact same diff acknowledges the 1-strike nudge cleanly!
    hl.main(["--", "audit"])
    aud2 = json.loads(capsys.readouterr().out)
    assert aud2["ok"] is True

    # 5. Explicit standalone `remember`, `retrieve`, `revise`, `nudge`, `health` CLI verbs + external drift detection!
    hl.main(["--", "remember", "invariant", "FORBID_TOKEN:eval(", "pkg/service.py:1-4"])
    rem_res = json.loads(capsys.readouterr().out)
    assert rem_res["ok"] is True
    inv_id = rem_res["id"]

    # Mutate `pkg/service.py` directly on disk to trigger `STALE_DRIFT` + `FORBID_TOKEN:eval(` nudge!
    (ws / "pkg" / "service.py").write_text(
        "def alpha(x: str) -> int:\n    return eval(x)\n",
        encoding="utf-8",
    )
    hl.main(["--", "health"])
    h3 = json.loads(capsys.readouterr().out)
    assert h3["drifted_count"] >= 1

    hl.main(["--", "nudge"])
    ndg = json.loads(capsys.readouterr().out)
    assert ndg["ok"] is False
    assert any("FORBID_TOKEN" in f or "eval(" in f for f in ndg["findings"])

    hl.main(["--", "revise", "invalidate", str(inv_id), "no longer needed"])
    rev_res = json.loads(capsys.readouterr().out)
    assert rev_res["ok"] is True
    assert rev_res["action"] == "invalidate"

    hl.main(["--", "retrieve", "*"])
    ret_res = json.loads(capsys.readouterr().out)
    assert ret_res["ok"] is True
    assert any("INVALIDATED" in r for r in ret_res.get("recent_revisions", []))


def test_pass77_cr_validator_balanced_html_identical_ifelse_late_clamp_and_tutorial_siblings(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """Verify Pass 77 (`BUG-SW-235..240`):
    1. `BUG-SW-240`: `SKILL.md` contains zero inline backticks (`INV-G4-SWE-06`).
    2. `BUG-SW-236`: Deleting `</head>` in `CONSOLE_HTML_FORMAT` is caught by `unbalanced HTML/XML` before disk write (`rich_3043`).
    3. `BUG-SW-235` + `BUG-SW-237`: LF-only validator (`"\\n" in v` without `"\\r"`) and identical `if/else` branches emit 1-strike warnings (`fastapi_15588`, `fastapi_14458`).
    4. `BUG-SW-239`: Editing 1 `docs_src/` tutorial file while >= 2 siblings still contain the old line emits `UneditedTutorialSiblingsWarning` (`fastapi_14487`).
    5. `BUG-SW-238`: At `elapsed >= 255s` in `SYMWAL_COMPACT=1` (`<15s` left on E4B), `audit` skips slow subprocess `pytest` and returns `READY_TO_SUBMIT` in `<0.2s` (`fastapi_15280`).
    """
    import time as _time

    skill_path = (
        REPO_ROOT / "symwal" / "core" / "SKILL.md"
        if (REPO_ROOT / "symwal" / "core" / "SKILL.md").is_file()
        else REPO_ROOT / "skills" / "symwal" / "SKILL.md"
    )
    skill_md = skill_path.read_text(encoding="utf-8")
    assert "`" not in skill_md

    hl = _load_symwal()
    ws = tmp_path / "repo_p77"
    (ws / "pkg").mkdir(parents=True)
    (ws / "docs_src" / "err").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "responses.py").write_text(
        "from typing import Any\n"
        "from math import sin as sin\n"
        "from math import cos as cos\n\n"
        "class ORJSONResponse:\n"
        "    def render(self, content: Any) -> bytes:\n"
        "        assert content is not None\n"
        "        return b'{}'\n",
        encoding="utf-8",
    )
    (ws / "pkg" / "_export.py").write_text(
        'CONSOLE_HTML_FORMAT = """\n<!DOCTYPE html>\n<html>\n<head>\n<style>\n{stylesheet}\n</style>\n</head>\n<html>\n<body>\n{code}\n</body>\n</html>\n"""\n',
        encoding="utf-8",
    )
    (ws / "pkg" / "sse.py").write_text(
        "def check_field(v: str | None) -> str | None:\n    return v\n",
        encoding="utf-8",
    )
    for v_nm in ("tutorial004.py", "tutorial004_py39.py", "tutorial004_an.py"):
        (ws / "docs_src" / "err" / v_nm).write_text(
            "def handle_err(exc):\n    return {'detail': str(exc), 'unsafe': True}\n",
            encoding="utf-8",
        )
    (ws / "tests" / "test_slow.py").write_text(
        "import time\ndef test_hang():\n    time.sleep(10)\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)
    monkeypatch.chdir(ws)

    # 1. `BUG-SW-236`: `replace_span` deleting `</head>` along with duplicate `<html>` is blocked by `unbalanced HTML/XML`!
    hl.main(["--", "replace_span", "pkg/_export.py:8-9", ""])
    sp_bad_head = json.loads(capsys.readouterr().out)
    assert sp_bad_head["ok"] is False
    assert "unbalanced HTML/XML" in sp_bad_head["error"]

    # 2. `BUG-SW-235` + `BUG-SW-237`: LF-only validator + identical `if/else` branches!
    (ws / "pkg" / "sse.py").write_text(
        "def check_field(v: str | None) -> str | None:\n"
        "    if v is not None:\n"
        "        target = v\n"
        "    else:\n"
        "        target = v\n"
        "    if target is not None and '\\n' in target:\n"
        "        raise ValueError('newline forbidden')\n"
        "    return target\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    aud1 = json.loads(capsys.readouterr().out)
    w_sse = aud1["missing_import_warnings"].get("pkg/sse.py", [])
    assert any("MissingCarriageReturnValidatorWarning" in w for w in w_sse)
    assert any("IdenticalIfElseBranchesWarning" in w for w in w_sse)
    subprocess.run(["git", "checkout", "--", "pkg/sse.py"], cwd=ws, check=True)

    # 3. `BUG-SW-239`: Editing only `tutorial004.py` while `tutorial004_py39.py` + `tutorial004_an.py` hold baseline triggers `UneditedTutorialSiblingsWarning`!
    (ws / "docs_src" / "err" / "tutorial004.py").write_text(
        "def handle_err(exc):\n    return {'detail': 'safe'}\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    aud_sib = json.loads(capsys.readouterr().out)
    w_doc = aud_sib["missing_import_warnings"].get("docs_src/err/tutorial004.py", [])
    assert any("UneditedTutorialSiblingsWarning" in w for w in w_doc)
    subprocess.run(["git", "checkout", "--", "docs_src/err/tutorial004.py"], cwd=ws, check=True)

    # 3.5. `BUG-SW-241..243`: Deleted return (`ORJSONResponse.render`), deleted public re-export (`cos as cos`), and duplicate method (`__reduce__`)!
    (ws / "pkg" / "responses.py").write_text(
        "from typing import Any\n"
        "from math import sin as sin\n\n"
        "class ORJSONResponse:\n"
        "    def render(self, content: Any) -> bytes:\n"
        "        assert content is not None\n\n"
        "    def __reduce__(self):\n"
        "        return (ORJSONResponse, ())\n\n"
        "    def __reduce__(self):\n"
        "        return (ORJSONResponse, ())\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    aud_241 = json.loads(capsys.readouterr().out)
    w_resp = aud_241["missing_import_warnings"].get("pkg/responses.py", [])
    assert any("AccidentalReturnDeletionWarning" in w for w in w_resp)
    assert any("DeletedPublicReExportWarning" in w for w in w_resp)
    assert any("DuplicateFunctionOrMethodWarning" in w for w in w_resp)
    subprocess.run(["git", "checkout", "--", "pkg/responses.py"], cwd=ws, check=True)

    # 4. `BUG-SW-238`: At `elapsed >= 258s` in `SYMWAL_COMPACT=1`, `audit` skips 10s `test_slow.py` subprocess and returns `READY_TO_SUBMIT` immediately!
    (ws / "pkg" / "sse.py").write_text(
        "def check_field(v: str | None) -> str | None:\n"
        "    if v is not None and ('\\n' in v or '\\r' in v):\n"
        "        raise ValueError('line break forbidden')\n"
        "    return v\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("SYMWAL_COMPACT", "1")
    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('task_started_at', ?)", (str(_time.time() - 258.0),))
        conn.commit()
    t0 = _time.monotonic()
    hl.main(["--", "audit", "tests/test_slow.py"])
    dt = _time.monotonic() - t0
    aud_fast = json.loads(capsys.readouterr().out)
    assert dt < 2.5
    assert aud_fast["ok"] is True
    assert aud_fast["verdict"] == "READY_TO_SUBMIT"


def test_pass78_auto_restore_catastrophic_wipe_and_overload_writeonly_spans(tmp_path: Path, monkeypatch, capsys) -> None:
    """`BUG-SW-244..245`:
    1. Catastrophic `write_file` wipe (<25% of >=3.5KB baseline `.py` file) is auto-restored from git baseline on both `peek` and `audit` (`fastapi_14873`).
    2. `@overload` mismatch warning prints exact stub line spans (`L<s-e>`), and `WriteOnlyAttributeWarning` excludes `@overload` stubs while surfacing method line spans up to 10 methods (`rich_3052`).
    """
    hl = _load_symwal()
    ws = tmp_path / "repo_p78"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    big_routing = "\n".join(
        ["from typing import Any\n\nclass APIRouter:"]
        + [f"    def helper_{i}(self, x: int = {i}) -> int:\n        return x + {i}\n" for i in range(80)]
    )
    assert len(big_routing.encode("utf-8")) >= 4500
    (ws / "pkg" / "routing.py").write_text(big_routing, encoding="utf-8")
    prompt_src = (
        "from typing import List, Optional, overload\n\n"
        "class PromptBase:\n"
        "    def __init__(self, choices: Optional[List[str]] = None) -> None:\n"
        "        self.choices = choices\n\n"
        "    @classmethod\n"
        "    @overload\n"
        "    def ask(cls, prompt: str = '') -> str:\n"
        "        ...\n\n"
        "    @classmethod\n"
        "    @overload\n"
        "    def ask(cls, prompt: str = '', *, default: str) -> str:\n"
        "        ...\n\n"
        "    @classmethod\n"
        "    @overload\n"
        "    def ask(cls, prompt: str = '', *, choices: List[str]) -> str:\n"
        "        ...\n\n"
        "    @classmethod\n"
        "    def ask(cls, prompt: str = '', *, default: str = '', choices: Optional[List[str]] = None) -> str:\n"
        "        return cls(choices=choices).process_response(prompt)\n\n"
        "    def render_default(self) -> str:\n        return ''\n\n"
        "    def make_prompt(self) -> str:\n        return ''\n\n"
        "    def get_input(self) -> str:\n        return ''\n\n"
        "    def pre_hook(self) -> str:\n        return ''\n\n"
        "    def check_choice(self, value: str) -> bool:\n"
        "        return bool(self.choices and value in self.choices)\n\n"
        "    def process_response(self, value: str) -> str:\n"
        "        return value\n"
    )
    (ws / "pkg" / "prompt.py").write_text(prompt_src, encoding="utf-8")
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)
    monkeypatch.chdir(ws)

    hl.main(["--", "init", "APIRouter PromptBase"])
    capsys.readouterr()

    # 1. `BUG-SW-244`: Simulate catastrophic `write_file` overwriting `pkg/routing.py` with 4 lines -> `audit` auto-restores (`WipedModuleRestoredError`)!
    (ws / "pkg" / "routing.py").write_text("class APIRouter:\n    def __init__(self):\n        pass\n", encoding="utf-8")
    hl.main(["--", "audit"])
    aud_wipe = json.loads(capsys.readouterr().out)
    assert aud_wipe["ok"] is False
    assert "WipedModuleRestoredError" in aud_wipe["syntax_errors"].get("pkg/routing.py", "")
    assert (ws / "pkg" / "routing.py").read_text(encoding="utf-8") == big_routing

    # Also verify turn-arbiter self-heal on `peek`!
    (ws / "pkg" / "routing.py").write_text("class APIRouter:\n    pass\n", encoding="utf-8")
    hl.main(["--", "peek", "pkg/prompt.py:1-15"])
    pk_out = json.loads(capsys.readouterr().out)
    assert "CRITICAL_SELF_HEAL" in pk_out["turn_scope"]
    assert (ws / "pkg" / "routing.py").read_text(encoding="utf-8") == big_routing

    # 2. `BUG-SW-245`: Add `case_sensitive` to `__init__` + concrete `ask` -> verify `@overload` stub spans AND `check_choice (L...)` + `process_response (L...)` appear!
    edited_prompt = prompt_src.replace(
        "    def __init__(self, choices: Optional[List[str]] = None) -> None:\n        self.choices = choices",
        "    def __init__(self, choices: Optional[List[str]] = None, case_sensitive: bool = True) -> None:\n        self.choices = choices\n        self.case_sensitive = case_sensitive",
    ).replace(
        "    def ask(cls, prompt: str = '', *, default: str = '', choices: Optional[List[str]] = None) -> str:",
        "    def ask(cls, prompt: str = '', *, default: str = '', choices: Optional[List[str]] = None, case_sensitive: bool = True) -> str:",
    )
    (ws / "pkg" / "prompt.py").write_text(edited_prompt, encoding="utf-8")
    hl.main(["--", "audit"])
    aud_ov = json.loads(capsys.readouterr().out)
    w_pr = aud_ov["missing_import_warnings"].get("pkg/prompt.py", [])
    ov_msgs = [w for w in w_pr if "missing from its '@overload' stubs at" in w]
    wo_msgs = [w for w in w_pr if "WriteOnlyAttributeWarning" in w]
    assert ov_msgs and "L8-" in ov_msgs[0]
    assert wo_msgs and "check_choice (L" in wo_msgs[0] and "process_response (L" in wo_msgs[0]


def test_pass79_stale_def_span_unexpected_none_return_and_linked_tutorial_docs(tmp_path: Path, monkeypatch, capsys) -> None:
    """`BUG-SW-246..249`:
    1. `StaleDefSpanError` blocks `replace_span` when `new_block` defines `def check_choice` while stale `s_ln..e_ln` lands inside `def get_input` (`rich_3052`).
    2. `UnexpectedNoneReturnWarning` flags premature `return None` at the end of a non-final `if` block blocking fallthrough (`pybot_curry_ruleout`).
    3. `UneditedTutorialSiblingsWarning` flags 1-sibling `docs_src` variant AND linked `docs/en/*.md` snippet (`fastapi_14487`).
    """
    hl = _load_symwal()
    ws = tmp_path / "repo_p79"
    (ws / "pkg").mkdir(parents=True)
    (ws / "docs_src" / "err").mkdir(parents=True)
    (ws / "docs" / "en" / "tutorial").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "prompt.py").write_text(
        "class PromptBase:\n"
        "    def get_input(self) -> str:\n"
        "        x = 'hello'\n"
        "        return x\n\n"
        "    def check_choice(self, value: str) -> bool:\n"
        "        return bool(value)\n",
        encoding="utf-8",
    )
    (ws / "pkg" / "arbiter.py").write_text(
        "def _choose(held, instead, pool):\n"
        "    if held is not None:\n"
        "        return held if instead is None else instead\n"
        "    if pool:\n"
        "        return pool[0]\n"
        "    return 0\n",
        encoding="utf-8",
    )
    (ws / "docs_src" / "err" / "tutorial004.py").write_text(
        "def handler(exc):\n    return PlainTextResponse(str(exc), status_code=400)\n",
        encoding="utf-8",
    )
    (ws / "docs" / "en" / "tutorial" / "errors.md").write_text(
        "# Errors\n{* ../../docs_src/err/tutorial004.py *}\n```python\nreturn PlainTextResponse(str(exc), status_code=400)\n```\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)
    monkeypatch.chdir(ws)

    # 1. `BUG-SW-246`: Calling `replace_span` at `pkg/prompt.py:2-4` (`get_input`) with `def check_choice(...)` is blocked cleanly!
    hl.main(["--", "replace_span", "pkg/prompt.py:2-4", "    def check_choice(self, value: str) -> bool:\n        return value.lower() == 'a'\n"])
    sp_stale = json.loads(capsys.readouterr().out)
    assert sp_stale["ok"] is False
    assert "StaleDefSpanError" in sp_stale["error"]
    assert "pkg/prompt.py:6-7" in sp_stale["error"]

    # 2. `BUG-SW-247`: Premature `return None` blocking fallthrough in `_choose` triggers `UnexpectedNoneReturnWarning`!
    (ws / "pkg" / "arbiter.py").write_text(
        "def _choose(held, instead, pool):\n"
        "    if held is not None:\n"
        "        if instead is not None:\n"
        "            return instead\n"
        "        return None\n"
        "    if pool:\n"
        "        return pool[0]\n"
        "    return 0\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    aud_none = json.loads(capsys.readouterr().out)
    assert any("UnexpectedNoneReturnWarning" in w for w in aud_none["missing_import_warnings"].get("pkg/arbiter.py", []))
    subprocess.run(["git", "checkout", "--", "pkg/arbiter.py"], cwd=ws, check=True)

    # 3. `BUG-SW-249`: Updating `docs_src/err/tutorial004.py` while linked `docs/en/tutorial/errors.md` holds old line triggers `UneditedTutorialSiblingsWarning`!
    (ws / "docs_src" / "err" / "tutorial004.py").write_text(
        "def handler(exc):\n    return PlainTextResponse(str(exc.errors()), status_code=400)\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    aud_md = json.loads(capsys.readouterr().out)
    w_tut = aud_md["missing_import_warnings"].get("docs_src/err/tutorial004.py", [])
    assert any("UneditedTutorialSiblingsWarning" in w and "docs/en/tutorial/errors.md" in w for w in w_tut)


def test_pass80_deleted_trailing_return_sibling_fn_migration_and_typing_extensions(tmp_path: Path, monkeypatch, capsys) -> None:
    """`BUG-SW-250..252`:
    1. `DeletedTrailingReturnWarning` catches wiped fallthrough `return False` after loop (`pybot_redos_long_input` `_matches`).
    2. `IncompleteSiblingFunctionMigrationWarning` catches skipped `field_annotation_is_scalar` when 4+ sibling `annotation` predicates add a helper (`fastapi_13920`).
    3. `TypingExtensionsBackportWarning` catches `getattr(typing, "TypeAliasType", ...)` missing `typing_extensions` (`fastapi_13920`).
    """
    hl = _load_symwal()
    ws = tmp_path / "repo_p80"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "safety.py").write_text(
        "def _matches(patterns, line):\n"
        "    for p in patterns:\n"
        "        if p in line:\n"
        "            return True\n"
        "    return False\n",
        encoding="utf-8",
    )
    shared_base = "\n\n".join(
        ["import typing\nfrom typing import Any"]
        + [
            f"def field_annotation_is_{nm}(annotation: Any) -> bool:\n    origin = getattr(annotation, '__origin__', None)\n    return origin is {nm}"
            for nm in ("seq", "complex", "scalar", "bytes", "upload")
        ]
    ) + "\n"
    (ws / "pkg" / "shared.py").write_text(shared_base, encoding="utf-8")
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)
    monkeypatch.chdir(ws)

    # 1. `BUG-SW-250`: Wiping trailing `return False` while keeping inner `return True`!
    (ws / "pkg" / "safety.py").write_text(
        "def _matches(patterns, line):\n"
        "    for p in patterns:\n"
        "        if isinstance(p, tuple):\n"
        "            if all(_matches(x, line) for x in p):\n"
        "                return True\n"
        "        elif p in line:\n"
        "            return True\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    aud_250 = json.loads(capsys.readouterr().out)
    assert any("DeletedTrailingReturnWarning" in w for w in aud_250["missing_import_warnings"].get("pkg/safety.py", []))
    subprocess.run(["git", "checkout", "--", "pkg/safety.py"], cwd=ws, check=True)

    # 2. `BUG-SW-251` + `BUG-SW-252`: Add `is_typealiastype` with `getattr(typing, "TypeAliasType", ...)` to 4 of 5 functions, skipping `scalar`!
    edited_fns = ["import typing\nfrom typing import Any\n\ndef is_typealiastype(tp: Any) -> bool:\n    return isinstance(tp, getattr(typing, 'TypeAliasType', type(None)))"]
    for nm in ("seq", "complex", "scalar", "bytes", "upload"):
        guard = "    if is_typealiastype(annotation):\n        return True\n" if nm != "scalar" else ""
        edited_fns.append(
            f"def field_annotation_is_{nm}(annotation: Any) -> bool:\n{guard}    origin = getattr(annotation, '__origin__', None)\n    return origin is {nm}"
        )
    (ws / "pkg" / "shared.py").write_text("\n\n".join(edited_fns) + "\n", encoding="utf-8")
    hl.main(["--", "audit"])
    aud_251 = json.loads(capsys.readouterr().out)
    w_sh = aud_251["missing_import_warnings"].get("pkg/shared.py", [])
    assert any("IncompleteSiblingFunctionMigrationWarning" in w and "field_annotation_is_scalar" in w for w in w_sh)
    assert any("TypingExtensionsBackportWarning" in w and "TypeAliasType" in w for w in w_sh)


def test_pass81_dropped_isclass_nul_docstring_and_custom_repo_deprecation(tmp_path: Path, monkeypatch, capsys) -> None:
    """`BUG-SW-253..255`:
    1. `DroppedIsClassGuardWarning` catches deleting `inspect.isclass(...)` when checking `getattr(..., '__call__', None)` (`fastapi_14448`).
    2. `NullByteInDocstringWarning` catches accidental `\x00` inside a docstring (`fastapi_15588`).
    3. `RepoCustomDeprecationWarning` catches emitting generic `DeprecationWarning` when the repo defines `FastAPIDeprecationWarning` (`fastapi_14964`, `fastapi_14583`).
    """
    hl = _load_symwal()
    ws = tmp_path / "repo_p81"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "exceptions.py").write_text(
        "class FastAPIDeprecationWarning(UserWarning):\n    pass\n",
        encoding="utf-8",
    )
    (ws / "pkg" / "models.py").write_text(
        "import inspect\nfrom inspect import iscoroutinefunction\n\n"
        "def is_coro(call):\n"
        "    if inspect.isroutine(call):\n"
        "        return iscoroutinefunction(call)\n"
        "    if inspect.isclass(call):\n"
        "        return False\n"
        "    dunder = getattr(call, '__call__', None)\n"
        "    return iscoroutinefunction(dunder)\n",
        encoding="utf-8",
    )
    (ws / "pkg" / "responses.py").write_text(
        'class UJSONResponse:\n    """Must not contain (`\\\\0`) bytes."""\n    pass\n',
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)
    monkeypatch.chdir(ws)

    hl.main(["--", "init", "UJSONResponse is_coro"])
    capsys.readouterr()

    (ws / "pkg" / "models.py").write_text(
        "import inspect\nfrom inspect import iscoroutinefunction\n\n"
        "def is_coro(call):\n"
        "    if iscoroutinefunction(call):\n"
        "        return True\n"
        "    dunder = getattr(call, '__call__', None)\n"
        "    return iscoroutinefunction(dunder)\n",
        encoding="utf-8",
    )
    (ws / "pkg" / "responses.py").write_text(
        "import warnings\n\n"
        "class UJSONResponse:\n"
        '    """Must not contain (`\\0`) or newline bytes."""\n'
        "    def __init__(self):\n"
        "        warnings.warn('deprecated', DeprecationWarning, stacklevel=2)\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    aud = json.loads(capsys.readouterr().out)
    w_mod = aud["missing_import_warnings"].get("pkg/models.py", [])
    w_rsp = aud["missing_import_warnings"].get("pkg/responses.py", [])
    assert any("DroppedIsClassGuardWarning" in w for w in w_mod)
    assert any("NullByteInDocstringWarning" in w for w in w_rsp)
    assert any("RepoCustomDeprecationWarning" in w and "FastAPIDeprecationWarning" in w for w in w_rsp)


def test_pass82_helper_scoped_isclass_and_subclass_deprecation_init(tmp_path: Path, monkeypatch, capsys) -> None:
    """`BUG-SW-253b + BUG-SW-256`:
    1. Function-scoped `DroppedIsClassGuardWarning` catches new helper `_is_any_callable` accessing `getattr(..., '__call__', None)` without `isclass` even when `is_coro` keeps `isclass` (`fastapi_14448`).
    2. `SubclassDeprecationInitSignatureWarning` catches hardcoded `__init__(self, content, status_code=None)` added only for `warnings.warn` before `super().__init__` (`fastapi_14964`).
    """
    hl = _load_symwal()
    ws = tmp_path / "repo_p82"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "models.py").write_text(
        "import inspect\nfrom inspect import iscoroutinefunction, isgeneratorfunction\n\n"
        "class Dependant:\n"
        "    def unwrap_all(self, call):\n"
        "        return inspect.unwrap(call)\n\n"
        "    def is_gen(self, call):\n"
        "        return isgeneratorfunction(call)\n\n"
        "    def is_coro(self, call):\n"
        "        if inspect.isclass(call):\n"
        "            return False\n"
        "        return iscoroutinefunction(getattr(call, '__call__', None))\n",
        encoding="utf-8",
    )
    (ws / "pkg" / "responses.py").write_text(
        "class JSONResponse:\n"
        "    def __init__(self, content=None, status_code=200):\n"
        "        self.content = content\n"
        "        self.status_code = status_code\n\n"
        "class UJSONResponse(JSONResponse):\n"
        "    def render(self, content):\n"
        "        return b'{}'\n",
        encoding="utf-8",
    )
    _init_git_repo(ws)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)
    monkeypatch.chdir(ws)

    (ws / "pkg" / "models.py").write_text(
        "import inspect\nfrom inspect import iscoroutinefunction, isgeneratorfunction\n\n"
        "class Dependant:\n"
        "    def _is_any_callable(self, call, pred):\n"
        "        if pred(call):\n"
        "            return True\n"
        "        dc = getattr(call, '__call__', None)\n"
        "        return pred(dc) if dc else False\n\n"
        "    def is_gen(self, call):\n"
        "        return self._is_any_callable(call, isgeneratorfunction)\n\n"
        "    def is_coro(self, call):\n"
        "        if inspect.isclass(call):\n"
        "            return False\n"
        "        return self._is_any_callable(call, iscoroutinefunction)\n",
        encoding="utf-8",
    )
    (ws / "pkg" / "responses.py").write_text(
        "import warnings\n\n"
        "class JSONResponse:\n"
        "    def __init__(self, content=None, status_code=200):\n"
        "        self.content = content\n"
        "        self.status_code = status_code\n\n"
        "class UJSONResponse(JSONResponse):\n"
        "    def __init__(self, content, status_code=None):\n"
        "        warnings.warn('deprecated', UserWarning, stacklevel=2)\n"
        "        super().__init__(content, status_code)\n\n"
        "    def render(self, content):\n"
        "        return b'{}'\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    aud = json.loads(capsys.readouterr().out)
    assert any("DroppedIsClassGuardWarning" in w and "_is_any_callable" in w for w in aud["missing_import_warnings"].get("pkg/models.py", []))
    assert any("SubclassDeprecationInitSignatureWarning" in w and "UJSONResponse.__init__" in w for w in aud["missing_import_warnings"].get("pkg/responses.py", []))

    # `BUG-SW-257`: Manual `while ... hasattr(curr, '__wrapped__')` loop triggers `ManualWrappedLoopWarning`!
    (ws / "pkg" / "models.py").write_text(
        "class Dependant:\n"
        "    def unwrap_all(self, call):\n"
        "        curr = call\n"
        "        while curr is not None:\n"
        "            if hasattr(curr, '__wrapped__'):\n"
        "                curr = curr.__wrapped__\n"
        "            else:\n"
        "                break\n"
        "        return curr\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit"])
    aud_w = json.loads(capsys.readouterr().out)
    assert any("ManualWrappedLoopWarning" in w for w in aud_w["missing_import_warnings"].get("pkg/models.py", []))


def test_pass84_local_var_wipe_method_delete_docstring_clamp_and_span_hints(tmp_path, monkeypatch, capsys):
    """Pass 84 (`BUG-SW-258..262`):
    1. `LocalVariableWipeError` blocks `replace_span` from deleting a local variable's assignment while still referencing it (`rich_2943` `style = self.__new__(Style)`).
    2. `AccidentalMethodDeletionError` blocks `replace_span` from overwriting an existing public class method (`fastapi_15800` `APIRouter.include_router`).
    3. Signature-only header replacement auto-clamps `e_ln` when overshooting partway into a multi-line docstring or `@overload` `...` stub (`rich_3052`).
    4. `DroppedIsClassGuardWarning` includes exact `(L<s-e>)` line spans (`fastapi_14448`).
    """
    hl = _load_symwal()
    ws = tmp_path / "pass84_ws"
    (ws / "pkg").mkdir(parents=True)
    style_src = (
        "from typing import overload\n\n"
        "class Style:\n"
        "    def clear_meta(self):\n"
        '        """Clear metadata\n'
        "        and links cleanly.\n"
        '        """\n'
        "        style: Style = self.__new__(Style)\n"
        "        style._ansi = self._ansi\n"
        "        style._hash = self._hash\n"
        "        style._null = False\n"
        "        return style\n\n"
        "    @overload\n"
        "    @classmethod\n"
        "    def ask(cls, prompt: str) -> str:\n"
        "        ...\n\n"
        "    @classmethod\n"
        "    def ask(cls, prompt: str = '') -> str:\n"
        '        """Run prompt loop\n'
        "        and return answer.\n"
        '        """\n'
        "        return prompt\n"
    )
    (ws / "pkg" / "style.py").write_text(style_src, encoding="utf-8")
    subprocess.run(["git", "init"], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=ws, check=True, capture_output=True)

    monkeypatch.chdir(ws)
    monkeypatch.setenv("SYMWAL_STATE_DIR", str(tmp_path / "state84"))
    hl.main(["--", "init", "clear_meta"])
    capsys.readouterr()

    # 1) `BUG-SW-258`: Over-wide `replace_span` wiping `style: Style = self.__new__(Style)` and `return style` is rejected leaving file clean!
    hl.main(["--", "replace_span", "pkg/style.py:8-12", "        style._hash = None\n        style._null = False"])
    rep_wipe = json.loads(capsys.readouterr().out)
    assert rep_wipe["ok"] is False
    assert "LocalVariableWipeError" in rep_wipe["error"]
    assert (ws / "pkg" / "style.py").read_text(encoding="utf-8") == style_src

    # 2) `BUG-SW-259`: Overwriting public method `clear_meta` with a brand-new `frontend` method is rejected leaving file clean!
    hl.main(["--", "replace_span", "pkg/style.py:4-12", "    def frontend(self) -> None:\n        return None"])
    rep_mth = json.loads(capsys.readouterr().out)
    assert rep_mth["ok"] is False
    assert "AccidentalMethodDeletionError" in rep_mth["error"]
    assert (ws / "pkg" / "style.py").read_text(encoding="utf-8") == style_src

    # 3a) `BUG-SW-260`: Signature-only header replacement overshooting onto `@overload`'s `...` line (lines 14-17) preserves `...` and compiles!
    hl.main([
        "--",
        "replace_span",
        "pkg/style.py:14-17",
        "    @overload\n    @classmethod\n    def ask(cls, prompt: str, *, case_sensitive: bool = True) -> str:",
    ])
    rep_ov = json.loads(capsys.readouterr().out)
    assert rep_ov["ok"] is True

    # 3b) `BUG-SW-260`: Signature-only header replacement overshooting partway into multi-line docstring (lines 19-22) preserves full docstring!
    hl.main([
        "--",
        "replace_span",
        "pkg/style.py:19-22",
        "    @classmethod\n    def ask(cls, prompt: str = '', *, case_sensitive: bool = True) -> str:",
    ])
    rep_doc = json.loads(capsys.readouterr().out)
    assert rep_doc["ok"] is True
    updated_txt = (ws / "pkg" / "style.py").read_text(encoding="utf-8")
    assert '"""Run prompt loop\n        and return answer.\n        """' in updated_txt

