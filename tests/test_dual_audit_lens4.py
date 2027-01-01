"""Regression tests for Dual-Audit R01 Lens 4 P0/P1 fixes in `symwal/core/scripts/symwal.py`."""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest


def _load_symwal():
    script_path = Path(__file__).resolve().parents[1] / "symwal" / "core" / "scripts" / "symwal.py"
    spec = importlib.util.spec_from_file_location("symwal_lens4_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _init_repo(ws: Path, files: dict[str, str | bytes] | None = None, *, tag_baseline: bool = True) -> None:
    ws.mkdir(parents=True, exist_ok=True)
    for rel, content in (files or {}).items():
        p = ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            p.write_bytes(content)
        else:
            p.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=ws, check=True)
    subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)
    if tag_baseline:
        subprocess.run(["git", "tag", "_swegemma_baseline"], cwd=ws, check=True)


def _setup_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, files: dict[str, str | bytes]) -> Path:
    ws = tmp_path / name
    _init_repo(ws, files)
    tmp_dir = tmp_path / f"tmp_{name}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_dir))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_dir))
    return ws


# ---------------------------------------------------------------------------
# Finding 1: Scratch cleanup symlink/root/directory safety & --keep-scratch/--impl
# ---------------------------------------------------------------------------


def test_scratch_symlink_and_directory_safety(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_symlink_scratch",
        {
            "pkg/__init__.py": "",
            "pkg/real.py": "VALUE = 1\n",
        },
    )
    # Valid source edit
    (ws / "pkg" / "real.py").write_text("VALUE = 2\n", encoding="utf-8")
    # Untracked scratch symlink pointing to tracked file & tracked directory
    (ws / "repro.py").symlink_to(ws / "pkg" / "real.py")
    (ws / "tmp_link").symlink_to(ws / "pkg")
    # Non-.adk_exec_* directory containing a non-scratch file alongside a scratch file
    (ws / "tmp").mkdir()
    (ws / "tmp" / "keep_notes.txt").write_text("do not delete dir\n", encoding="utf-8")
    (ws / "tmp" / "debug_one.py").write_text("print(1)\n", encoding="utf-8")
    # Owned .adk_exec_* scratch directory SHOULD be cleaned
    adk_dir = ws / ".adk_exec_999"
    adk_dir.mkdir()
    (adk_dir / "runner.py").write_text("x = 1\n", encoding="utf-8")

    # Pass a symlinked repo_root path to verify resolved_root normalization
    ws_link = tmp_path / "ws_symlink_root"
    ws_link.symlink_to(ws)

    conn, _ = hl.open_db(ws_link)
    with contextlib.closing(conn):
        rep = hl.run_compound_audit(conn, ws_link, clean_scratch=True)

    # Tracked target MUST remain intact; symlink unlinked
    assert (ws / "pkg" / "real.py").is_file()
    assert (ws / "pkg" / "real.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    assert not (ws / "repro.py").exists() and not (ws / "repro.py").is_symlink()
    assert not (ws / "tmp_link").is_symlink()
    assert (ws / "pkg").is_dir()
    # Non-scratch file in tmp/ preserved; scratch file inside tmp/ cleaned individually
    assert (ws / "tmp" / "keep_notes.txt").is_file()
    assert not (ws / "tmp" / "debug_one.py").exists()
    # Owned .adk_exec_* dir cleaned
    assert not (adk_dir / "runner.py").exists()
    assert rep["ok"] is True


def test_audit_keep_scratch_and_impl_flags_preserve_scratch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_keep_scratch",
        {"pkg/__init__.py": "", "pkg/app.py": "def f():\n    return 1\n"},
    )
    (ws / "pkg" / "app.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    scratch = ws / "repro.py"
    scratch.write_text("print('hi')\n", encoding="utf-8")

    hl.main(["--", "audit", "--keep-scratch"])
    out1 = json.loads(capsys.readouterr().out)
    assert out1["ok"] is True
    assert scratch.is_file(), "--keep-scratch must preserve scratch files"

    hl.main(["--", "audit", "--impl"])
    out2 = json.loads(capsys.readouterr().out)
    assert out2["ok"] is True
    assert scratch.is_file(), "--impl must preserve scratch files"

    hl.main(["--", "audit"])
    out3 = json.loads(capsys.readouterr().out)
    assert out3["ok"] is True
    assert not scratch.exists(), "normal audit should clean scratch files"


# ---------------------------------------------------------------------------
# Finding 2: Bounded UTF-8 git helper, --literal-pathspecs, decoding, RecursionError
# ---------------------------------------------------------------------------


def test_git_run_timeout_and_index_lock_block_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_git_errors",
        {"pkg/__init__.py": "", "pkg/app.py": "X = 1\n"},
    )

    # 1. Verify _git_run catches TimeoutExpired cleanly
    def _boom_timeout(*_a, **_kw):
        raise subprocess.TimeoutExpired(cmd=["git", "status"], timeout=1.0)

    monkeypatch.setattr(subprocess, "run", _boom_timeout)
    t_res = hl._git_run(["status"], cwd=ws, timeout=1.0)
    assert t_res.timed_out is True
    assert t_res.failed is True
    assert t_res.returncode == -1
    assert "timed out" in t_res.stderr
    monkeypatch.undo()

    # 2. Simulate locked .git/index.lock preventing `git add -N` on a new file
    (ws / "pkg" / "new_mod.py").write_text("Y = 2\n", encoding="utf-8")
    lock_file = ws / ".git" / "index.lock"
    lock_file.write_text("locked", encoding="utf-8")
    try:
        conn, _ = hl.open_db(ws)
        with contextlib.closing(conn):
            rep = hl.run_compound_audit(conn, ws)
        assert rep["ok"] is False
        assert rep["verdict"] == "ACTION_REQUIRED"
        assert rep.get("git_errors"), rep
        assert any("git add -N failed" in e for e in rep["git_errors"])
    finally:
        lock_file.unlink(missing_ok=True)


def test_literal_pathspecs_checkout_does_not_clobber_glob_siblings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_literal_pathspecs",
        {
            "pkg/__init__.py": "",
            "pkg/mod_[ab].py": "# DO NOT EDIT THIS FILE\nX = 1\n",
            "pkg/mod_a.py": "Y = 1\n",
        },
    )
    # Edit both the protected glob-metacharacter file and the normal sibling `pkg/mod_a.py`
    (ws / "pkg" / "mod_[ab].py").write_text("# DO NOT EDIT THIS FILE\nX = 999\n", encoding="utf-8")
    (ws / "pkg" / "mod_a.py").write_text("Y = 2\n", encoding="utf-8")

    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        rep = hl.run_compound_audit(conn, ws)

    assert "pkg/mod_[ab].py" in rep["auto_reverted_test_edits"]
    assert (ws / "pkg" / "mod_[ab].py").read_text(encoding="utf-8") == "# DO NOT EDIT THIS FILE\nX = 1\n"
    # Without `--literal-pathspecs`, `git checkout base -- pkg/mod_[ab].py` would ALSO revert `pkg/mod_a.py`!
    assert (ws / "pkg" / "mod_a.py").read_text(encoding="utf-8") == "Y = 2\n"


def test_ast_unparse_recursion_error_returns_structured_diagnostic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_rec_err",
        {"pkg/__init__.py": "", "pkg/app.py": "def f(x):\n    return x\n"},
    )
    (ws / "pkg" / "app.py").write_text("def f(x):\n    return x + 1\n", encoding="utf-8")

    def _raise_rec(_node):
        raise RecursionError("simulated deep AST")

    monkeypatch.setattr(ast, "unparse", _raise_rec)
    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        rep = hl.run_compound_audit(conn, ws)

    assert rep["ok"] is True
    assert rep.get("ast_diagnostics"), rep
    assert any(d.get("error", "").startswith("RecursionError") for d in rep["ast_diagnostics"])


def test_non_utf8_pytest_output_does_not_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_non_utf8_stdout",
        {
            "pkg/__init__.py": "",
            "pkg/app.py": "def val():\n    return 1\n",
            "tests/test_bin.py": (
                "import sys\n"
                "def test_emit_invalid_utf8():\n"
                "    sys.stdout.buffer.write(b'bad:\\xff\\xfe\\n')\n"
                "    assert True\n"
            ),
        },
    )
    (ws / "pkg" / "app.py").write_text("def val():\n    return 2\n", encoding="utf-8")

    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        rep = hl.run_compound_audit(conn, ws, pytest_targets=["tests/test_bin.py"])
    assert rep["ok"] is True
    assert rep["pytest_result"]["passed"] is True


# ---------------------------------------------------------------------------
# Finding 3: Baseline-bound last_good_py, encoding/CRLF, safe syntax recovery
# ---------------------------------------------------------------------------


def test_last_good_py_bound_to_base_sha_and_legacy_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_last_good_sha",
        {"pkg/__init__.py": "", "pkg/app.py": "V = 1\n"},
    )
    sha_v1 = hl._baseline_blob_sha(ws, "HEAD", "pkg/app.py")
    encoded_v1 = hl._encode_last_good_py(sha_v1, "V = 100\n", encoding="utf-8")
    assert hl._decode_last_good_py(encoded_v1, sha_v1) == ("V = 100\n", "utf-8")
    # Legacy plain string MUST be rejected
    assert hl._decode_last_good_py("V = 100\n", sha_v1) is None

    # Advance HEAD + baseline tag to V = 2
    (ws / "pkg" / "app.py").write_text("V = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "pkg/app.py"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "v2"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "-f", "_swegemma_baseline"], cwd=ws, check=True)
    sha_v2 = hl._baseline_blob_sha(ws, "_swegemma_baseline", "pkg/app.py")
    assert sha_v2 != sha_v1
    assert hl._decode_last_good_py(encoded_v1, sha_v2) is None

    # Store stale v1 snapshot in meta, break disk file, run 2 audits -> must restore v2 baseline, NOT stale v1!
    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", ("last_good_py:pkg/app.py", encoded_v1))
        conn.commit()
        (ws / "pkg" / "app.py").write_text("def broken(:\n", encoding="utf-8")
        hl.run_compound_audit(conn, ws)
        hl.run_compound_audit(conn, ws)
    assert (ws / "pkg" / "app.py").read_text(encoding="utf-8") == "V = 2\n"


def test_legacy_editors_preserve_latin1_crlf_and_reject_invalid_bytes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    latin1_bytes = b"# -*- coding: latin-1 -*-\r\nLABEL = 'caf\xe9'\r\nVAL = 1\r\n"
    bad_utf8_bytes = b"\xff\xfeinvalid_utf8\n"
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_enc_crlf",
        {
            "pkg/__init__.py": "",
            "pkg/latin.py": latin1_bytes,
            "pkg/data.txt": bad_utf8_bytes,
        },
    )

    # 1. replace_span preserves latin-1 + CRLF
    hl.main(["--", "replace_span", "pkg/latin.py:3-3", "VAL = 2"])
    r1 = json.loads(capsys.readouterr().out)
    assert r1["ok"] is True, r1
    raw1 = (ws / "pkg" / "latin.py").read_bytes()
    assert b"caf\xe9" in raw1
    assert b"\r\nVAL = 2\r\n" in raw1

    # 2. edit_file preserves latin-1 + CRLF (even when LLM passes LF strings)
    hl.main(["--", "edit_file", "pkg/latin.py", "VAL = 2\n", "VAL = 3\n"])
    r2 = json.loads(capsys.readouterr().out)
    assert r2["ok"] is True, r2
    raw2 = (ws / "pkg" / "latin.py").read_bytes()
    assert b"caf\xe9" in raw2
    assert b"\r\nVAL = 3\r\n" in raw2

    # 3. write_file on existing latin-1 CRLF file preserves encoding & CRLF
    hl.main(["--", "write_file", "pkg/latin.py", "# -*- coding: latin-1 -*-\nLABEL = 'café'\nVAL = 4\n"])
    r3 = json.loads(capsys.readouterr().out)
    assert r3["ok"] is True, r3
    raw3 = (ws / "pkg" / "latin.py").read_bytes()
    assert b"caf\xe9" in raw3
    assert b"\r\nVAL = 4\r\n" in raw3

    # 4. Strict UTF-8 rejection on non-.py binary/invalid-UTF-8 file BEFORE any write
    for cmd in (
        ["--", "replace_span", "pkg/data.txt:1-1", "clean"],
        ["--", "edit_file", "pkg/data.txt", "invalid", "clean"],
        ["--", "write_file", "pkg/data.txt", "clean"],
    ):
        hl.main(cmd)
        err_r = json.loads(capsys.readouterr().out)
        assert err_r["ok"] is False
        assert "Cannot decode" in err_r["error"]
        assert (ws / "pkg" / "data.txt").read_bytes() == bad_utf8_bytes


def test_syntax_auto_recovery_refuses_to_clobber_unrelated_working_edits(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_safe_recovery",
        {
            "pkg/__init__.py": "",
            "pkg/app.py": (
                "KEEP = 'baseline'\n"
                "OTHER = 1\n"
                "\n"
                "\n"
                "def target():\n"
                "    return 1\n"
            ),
        },
    )
    # Working file has BOTH an unrelated valid edit on line 1 AND a syntax error on line 6
    dirty_with_edit = (
        "KEEP = 'precious_user_edit'\n"
        "OTHER = 1\n"
        "\n"
        "\n"
        "def target():\n"
        "    return (\n"
    )
    (ws / "pkg" / "app.py").write_text(dirty_with_edit, encoding="utf-8")

    # Attempting replace_span with invalid replacement must NOT overwrite line 1 with baseline!
    hl.main(["--", "replace_span", "pkg/app.py:5-6", "def target(:\n    return 2"])
    res = json.loads(capsys.readouterr().out)
    assert res["ok"] is False
    assert "RECOVERY_REFUSED" in res["error"]
    assert (ws / "pkg" / "app.py").read_text(encoding="utf-8") == dirty_with_edit


# ---------------------------------------------------------------------------
# Finding 4: Staged/add -N new files, rename protection, full-set import baseline, baseline completeness
# ---------------------------------------------------------------------------


def test_staged_and_intent_to_add_new_files_remain_in_new_src_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_staged_new",
        {"pkg/__init__.py": "", "pkg/base.py": "X = 1\n"},
    )
    (ws / "pkg" / "added_intent.py").write_text("A = 1\n", encoding="utf-8")
    (ws / "pkg" / "added_staged.py").write_text("B = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "-N", "pkg/added_intent.py"], cwd=ws, check=True)
    subprocess.run(["git", "add", "pkg/added_staged.py"], cwd=ws, check=True)

    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        rep = hl.run_compound_audit(conn, ws)

    assert "pkg/added_intent.py" in rep["new_source_files_preserved"]
    assert "pkg/added_staged.py" in rep["new_source_files_preserved"]
    assert "pkg/added_intent.py" in rep["modified_source_files"]
    assert "pkg/added_staged.py" in rep["modified_source_files"]


def test_rename_protected_file_caught_on_source_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_rename_prot",
        {"pkg/__init__.py": "", "tests/test_old.py": "def test_ok():\n    assert True\n"},
    )
    subprocess.run(["git", "mv", "tests/test_old.py", "pkg/helper.py"], cwd=ws, check=True)

    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        rep = hl.run_compound_audit(conn, ws)

    assert rep["ok"] is False
    assert "tests/test_old.py" in rep["protected_test_or_config_edits_MUST_REVERT"]


def test_counterfactual_import_baseline_reverts_all_modified_and_unlinks_new(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_full_imp_base",
        {
            "pkg/__init__.py": "",
            "pkg/a.py": "from pkg import c\nVAL = c.OK\n",
            "pkg/c.py": "OK = 1\n",
        },
    )
    # New file + multi-file broken import: pkg/a imports pkg/c which now raises RuntimeError,
    # AND pkg/a also imports new pkg/b_new. Baseline imports cleanly!
    (ws / "pkg" / "b_new.py").write_text("EXTRA = 2\n", encoding="utf-8")
    (ws / "pkg" / "c.py").write_text("raise RuntimeError('broken_edit')\n", encoding="utf-8")
    (ws / "pkg" / "a.py").write_text("from pkg import b_new, c\nVAL = c.OK + b_new.EXTRA\n", encoding="utf-8")

    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        rep = hl.run_compound_audit(conn, ws)

    assert rep["ok"] is False
    assert "pkg/a.py" in rep["syntax_errors"] or "pkg/c.py" in rep["syntax_errors"]
    # All working files MUST still be intact on disk after counterfactual probe
    assert (ws / "pkg" / "b_new.py").read_text(encoding="utf-8") == "EXTRA = 2\n"
    assert (ws / "pkg" / "c.py").read_text(encoding="utf-8") == "raise RuntimeError('broken_edit')\n"
    assert "b_new" in (ws / "pkg" / "a.py").read_text(encoding="utf-8")


def test_non_py_and_deleted_tracked_edits_never_claim_zero_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_nonpy_del",
        {
            "pkg/__init__.py": "",
            "pkg/helper.py": "ANSWER = 42\n",
            "pkg/config.json": '{"answer": 42}\n',
            "tests/test_cfg.py": (
                "import json\n"
                "from pathlib import Path\n"
                "from pkg.helper import ANSWER\n"
                "def test_cfg():\n"
                "    data = json.loads((Path(__file__).parents[1] / 'pkg' / 'config.json').read_text())\n"
                "    assert data['answer'] == ANSWER == 42\n"
            ),
        },
    )
    # 1. Modify ONLY non-Python tracked file `pkg/config.json`
    (ws / "pkg" / "config.json").write_text('{"answer": 0}\n', encoding="utf-8")
    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        rep1 = hl.run_compound_audit(conn, ws, pytest_targets=["tests/test_cfg.py"])
    assert rep1["ok"] is False
    assert rep1["pytest_result"]["passed"] is False
    assert not rep1["pytest_result"].get("zero_regressions_vs_baseline")
    assert not rep1["pytest_result"].get("ignored_preexisting_baseline_failure")

    # 2. Restore JSON and delete tracked `pkg/helper.py`
    (ws / "pkg" / "config.json").write_text('{"answer": 42}\n', encoding="utf-8")
    (ws / "pkg" / "helper.py").unlink()
    conn2, _ = hl.open_db(ws)
    with contextlib.closing(conn2):
        rep2 = hl.run_compound_audit(conn2, ws, pytest_targets=["tests/test_cfg.py"])
    assert rep2["ok"] is False
    assert rep2["pytest_result"]["passed"] is False
    assert not rep2["pytest_result"].get("zero_regressions_vs_baseline")
    assert not rep2["pytest_result"].get("ignored_preexisting_baseline_failure")


# ---------------------------------------------------------------------------
# Finding 5: Pytest containment, env_plugin_err, re.VERBOSE, >12 failures,
# timeout, unittest 0-tests, Django routing, wallclock/ack/attempts, verify,
# argparse, AST deleted exports, shared path guard, JIT registration, SQLite tx
# ---------------------------------------------------------------------------


def test_pytest_target_containment_in_audit_and_verify(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    outside = tmp_path / "test_outside.py"
    outside.write_text("def test_evil():\n    assert False\n", encoding="utf-8")
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_pt_contain",
        {"pkg/__init__.py": "", "pkg/a.py": "X = 1\n", "tests/test_ok.py": "def test_ok():\n    assert True\n"},
    )
    (ws / "pkg" / "a.py").write_text("X = 2\n", encoding="utf-8")
    (ws / "tests" / "test_escape_link.py").symlink_to(outside)

    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        rep = hl.run_compound_audit(
            conn,
            ws,
            pytest_targets=[str(outside), "../test_outside.py", "tests/test_escape_link.py"],
            clean_scratch=False,
        )
    # None of the escaped targets should execute!
    assert rep.get("pytest_result") is None

    for bad_t in (str(outside), "../test_outside.py", "tests/test_escape_link.py"):
        hl.main(["--", "verify", bad_t])
        vr = json.loads(capsys.readouterr().out)
        assert vr["ok"] is False
        assert "escapes workspace" in vr["error"]


def test_env_plugin_err_guards_failed_and_src_lib_modules(tmp_path: Path) -> None:
    hl = _load_symwal()
    ws = tmp_path / "repo_env_err"
    (ws / "src" / "myproj").mkdir(parents=True)
    (ws / "lib" / "mylib").mkdir(parents=True)

    # Must NEVER mask genuine FAILED assertions
    out_with_fail = "FAILED tests/test_a.py::test_x\nModuleNotFoundError: No module named 'optional_plugin'\n"
    assert hl._is_env_plugin_error(ws, 1, out_with_fail, "") is False

    # Must NEVER mask missing modules that exist under src/ or lib/
    assert hl._is_env_plugin_error(ws, 2, "ModuleNotFoundError: No module named 'myproj'", "") is False
    assert hl._is_env_plugin_error(ws, 2, "ModuleNotFoundError: No module named 'mylib'", "") is False

    # Genuine airgap missing third-party collection error without FAILED still detected
    assert hl._is_env_plugin_error(ws, 2, "ERROR collecting tests/test_a.py\nNo module named 'dirty_equals'", "") is True


def test_static_regex_check_honors_re_verbose_and_dynamic_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_re_verbose",
        {"pkg/__init__.py": "", "pkg/rx.py": "import re\nPAT = re.compile(r'a')\n"},
    )
    # Valid VERBOSE regex with `# [unclosed` comment AND dynamic flags
    (ws / "pkg" / "rx.py").write_text(
        "import re\n"
        "DYN_FLAGS = re.VERBOSE\n"
        "PAT1 = re.compile(r'''\n"
        "    foo   # comment with [unclosed bracket\n"
        "    bar\n"
        "''', re.VERBOSE | re.IGNORECASE)\n"
        "PAT2 = re.compile(r'foo # [unclosed_in_verbose_comment', flags=DYN_FLAGS)\n",
        encoding="utf-8",
    )
    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        rep_ok = hl.run_compound_audit(conn, ws)
    assert rep_ok["syntax_errors"] == {}
    assert rep_ok["ok"] is True

    # Truly invalid regex without VERBOSE is still caught
    (ws / "pkg" / "rx.py").write_text("import re\nPAT = re.compile(r'[unclosed')\n", encoding="utf-8")
    conn2, _ = hl.open_db(ws)
    with contextlib.closing(conn2):
        rep_bad = hl.run_compound_audit(conn2, ws)
    assert "RegexError" in rep_bad["syntax_errors"].get("pkg/rx.py", "")


def test_more_than_12_failing_nodes_checks_all_for_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    # 13 pre-existing failing tests + 14th test that PASSES at baseline and REGRESSES after edit!
    pre_fails = "\n".join(f"def test_{i:02d}_pre():\n    assert False\n" for i in range(1, 14))
    test_src = (
        "from pkg.calc import get_val\n"
        f"{pre_fails}\n"
        "def test_14_regression():\n"
        "    assert get_val() == 1\n"
    )
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_gt12_fails",
        {"pkg/__init__.py": "", "pkg/calc.py": "def get_val():\n    return 1\n", "tests/test_many.py": test_src},
    )
    (ws / "pkg" / "calc.py").write_text("def get_val():\n    return 2\n", encoding="utf-8")

    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        rep = hl.run_compound_audit(conn, ws, pytest_targets=["tests/test_many.py"])

    assert rep["ok"] is False
    pt = rep["pytest_result"]
    assert pt["passed"] is False
    assert not pt.get("zero_regressions_vs_baseline")
    assert any("test_14_regression" in n for n in pt.get("NEW_REGRESSION_TESTS_CAUSED_BY_YOUR_EDIT", []))


def test_auto_pytest_timeout_reports_incomplete_and_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_auto_timeout",
        {
            "pkg/__init__.py": "",
            "pkg/calc.py": "def add(a, b):\n    return a + b\n",
            "tests/test_calc.py": "from pkg.calc import add\ndef test_add():\n    assert add(1, 2) == 3\n",
        },
    )
    (ws / "pkg" / "calc.py").write_text("def add(a, b):\n    return a + b + 0\n", encoding="utf-8")

    real_run = subprocess.run

    def _timeout_pytest(cmd, *a, **kw):
        if isinstance(cmd, list) and "-m" in cmd and "pytest" in cmd:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=25)
        return real_run(cmd, *a, **kw)

    monkeypatch.setattr(subprocess, "run", _timeout_pytest)
    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        rep = hl.run_compound_audit(conn, ws)

    assert rep["ok"] is False
    pt = rep["pytest_result"]
    assert pt["passed"] is False
    assert pt["timed_out"] is True
    assert pt["incomplete"] is True
    assert pt["exit_code"] == -1


def test_unittest_fallback_ran_zero_tests_not_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_ut_zero",
        {
            "pkg/__init__.py": "",
            "pkg/calc.py": "X = 1\n",
            "tests/test_calc.py": "def test_only_pytest_style():\n    assert True\n",
        },
    )
    (ws / "pkg" / "calc.py").write_text("X = 2\n", encoding="utf-8")

    real_run = subprocess.run

    def _fake_no_pytest(cmd, *a, **kw):
        if isinstance(cmd, list) and "-m" in cmd and "pytest" in cmd:
            return subprocess.CompletedProcess(cmd, 1, "", "No module named pytest\n")
        if isinstance(cmd, list) and "-m" in cmd and "unittest" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "", "\n----------------------------------------------------------------------\nRan 0 tests in 0.000s\n\nOK\n")
        return real_run(cmd, *a, **kw)

    monkeypatch.setattr(subprocess, "run", _fake_no_pytest)
    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        rep = hl.run_compound_audit(conn, ws, pytest_targets=["tests/test_calc.py"])
        pv = conn.execute("SELECT value FROM meta WHERE key='post_edit_verified'").fetchone()

    assert rep["ok"] is False
    assert rep["pytest_result"]["passed"] is False
    assert rep["pytest_result"].get("ran_zero_tests") is True
    assert rep["pytest_result"].get("incomplete") is True
    assert pv is None


def test_django_mixed_targets_and_k_filter_not_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    marker_file = "dj_args.json"
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_django_mix",
        {
            "pkg/__init__.py": "",
            "pkg/app.py": "V = 1\n",
            "tests/runtests.py": (
                "import json, pathlib, sys\n"
                f"pathlib.Path({marker_file!r}).write_text(json.dumps(sys.argv[1:]))\n"
                "sys.exit(0)\n"
            ),
            "tests/app1/tests.py": "def test_dj():\n    assert True\n",
            "tests/test_plain.py": (
                "def test_ok():\n    assert True\n"
                "def test_fail_other():\n    assert False\n"
            ),
        },
    )
    (ws / "pkg" / "app.py").write_text("V = 2\n", encoding="utf-8")

    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        rep = hl.run_compound_audit(
            conn,
            ws,
            pytest_targets=["tests/app1/tests.py", "tests/test_plain.py", "-k", "test_ok"],
            clean_scratch=False,
        )

    assert rep["ok"] is True, rep
    dj_args = json.loads((ws / marker_file).read_text(encoding="utf-8"))
    assert "app1" in dj_args
    assert "-k" in dj_args and "test_ok" in dj_args
    pt = rep["pytest_result"]
    assert pt["executed_targets"] == ["tests/app1/tests.py", "tests/test_plain.py"]
    assert pt["executed_filters"] == ["-k", "test_ok"]


def test_late_wallclock_gate_blocks_regression_ack_requires_flag_and_attempts_sync(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_gates_sync",
        {
            "pkg/__init__.py": "",
            "pkg/exp.py": 'HTML = "<html><body>old</body></html>"\nVAL = 1\n',
            "tests/test_exp.py": (
                "from pkg.exp import HTML, VAL\n"
                "def test_snap():\n"
                "    assert HTML == '<html><body>old</body></html>'\n"
                "    assert VAL == 1\n"
            ),
        },
    )

    # 1. Late wallclock (>= 228s) MUST NOT promote a confirmed baseline regression!
    (ws / "pkg" / "exp.py").write_text('HTML = "<html><body>old</body></html>"\nVAL = 99\n', encoding="utf-8")
    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('task_started_at', ?)", (str(time.time() - 240.0),))
        conn.commit()
    hl.main(["--", "audit", "tests/test_exp.py"])
    late_reg = json.loads(capsys.readouterr().out)
    assert late_reg["ok"] is False
    assert late_reg["verdict"] == "ACTION_REQUIRED"
    assert not late_reg.get("late_wallclock_clean_ast_gate")

    # 2. Reverted test edit WITHOUT --ack-snapshot MUST NOT auto-acknowledge assertion failure!
    conn2, _ = hl.open_db(ws)
    with contextlib.closing(conn2):
        conn2.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('task_started_at', ?)", (str(time.time() - 5.0),))
        conn2.commit()
    (ws / "tests" / "test_exp.py").write_text("def test_snap():\n    assert True\n", encoding="utf-8")
    hl.main(["--", "audit", "tests/test_exp.py"])
    rev_no_ack = json.loads(capsys.readouterr().out)
    assert rev_no_ack["ok"] is False
    assert "tests/test_exp.py" in rev_no_ack["auto_reverted_test_edits"]

    # 3. Explicit --ack-snapshot promotes AND syncs persisted `attempts` row!
    (ws / "pkg" / "exp.py").write_text('HTML = "<html><body>new</body></html>"\nVAL = 1\n', encoding="utf-8")
    hl.main(["--", "audit", "tests/test_exp.py", "--ack-snapshot"])
    acked = json.loads(capsys.readouterr().out)
    assert acked["ok"] is True
    assert acked["verdict"] == "READY_TO_SUBMIT"
    assert acked["attempt_history"][0]["outcome"] == "READY_TO_SUBMIT"
    conn3, _ = hl.open_db(ws)
    with contextlib.closing(conn3):
        row = conn3.execute("SELECT outcome FROM attempts ORDER BY id DESC LIMIT 1").fetchone()
    assert row is not None and row[0] == "READY_TO_SUBMIT"


def test_verify_empty_multiarg_pytest_and_post_edit_verified_invalidation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_verify_fixes",
        {
            "pkg/__init__.py": "",
            "pkg/m.py": "V = 1\n",
            "tests/test_m.py": (
                "from pkg.m import V\n"
                "def test_good():\n    assert V == 2\n"
                "def test_bad():\n    assert V == 999\n"
            ),
        },
    )
    (ws / "pkg" / "m.py").write_text("V = 2\n", encoding="utf-8")

    # 1. Empty / whitespace-only verify rejected cleanly without setting post_edit_verified
    for empty_argv in (["--", "verify"], ["--", "verify", "   "]):
        hl.main(empty_argv)
        ev = json.loads(capsys.readouterr().out)
        assert ev["ok"] is False
        assert ev["exit_code"] == 2
    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        assert conn.execute("SELECT value FROM meta WHERE key='post_edit_verified'").fetchone() is None

    # 2. Multi-arg pytest invocation `verify tests/test_m.py -k test_good` passes & sets post_edit_verified
    hl.main(["--", "verify", "tests/test_m.py", "-k", "test_good"])
    vg = json.loads(capsys.readouterr().out)
    assert vg["ok"] is True, vg
    assert vg["mode"] == "pytest"
    conn2, _ = hl.open_db(ws)
    with contextlib.closing(conn2):
        assert conn2.execute("SELECT value FROM meta WHERE key='post_edit_verified'").fetchone() is not None

    # 3. Subsequent failing verify invalidates post_edit_verified
    hl.main(["--", "verify", "tests/test_m.py", "-k", "test_bad"])
    vb = json.loads(capsys.readouterr().out)
    assert vb["ok"] is False
    conn3, _ = hl.open_db(ws)
    with contextlib.closing(conn3):
        assert conn3.execute("SELECT value FROM meta WHERE key='post_edit_verified'").fetchone() is None

    # 4. Re-verify passing, then failing audit also invalidates post_edit_verified
    hl.main(["--", "verify", "tests/test_m.py", "-k", "test_good"])
    assert json.loads(capsys.readouterr().out)["ok"] is True
    hl.main(["--", "audit", "tests/test_m.py", "-k", "test_bad"])
    ab = json.loads(capsys.readouterr().out)
    assert ab["ok"] is False
    conn4, _ = hl.open_db(ws)
    with contextlib.closing(conn4):
        assert conn4.execute("SELECT value FROM meta WHERE key='post_edit_verified'").fetchone() is None


def test_argparse_parametrized_node_ids_interspersed_k_and_named_action_payloads(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_argparse_fixes",
        {
            "pkg/__init__.py": "",
            "pkg/ind.py": 'def f():\n    x = "old"\n    return x\n',
            "tests/test_param.py": (
                "import pytest\n"
                "@pytest.mark.parametrize('pair', ['a,b', '5'])\n"
                "def test_x(pair):\n"
                "    assert pair in ('a,b', '5')\n"
                "def test_one():\n"
                "    assert True\n"
                "def test_two_fail():\n"
                "    assert False\n"
            ),
        },
    )

    # 1. --action edit_file preserves indentation and quotes verbatim
    hl.main(["--action", "edit_file", "pkg/ind.py", '    x = "old"', '    x = "new"'])
    ef_r = json.loads(capsys.readouterr().out)
    assert ef_r["ok"] is True, ef_r
    assert '    x = "new"\n' in (ws / "pkg" / "ind.py").read_text(encoding="utf-8")

    # 2. --action write_file preserves leading spaces / quotes verbatim
    hl.main(["--action", "write_file", "pkg/quoted.py", 'MSG = "hello"\n'])
    wf_r = json.loads(capsys.readouterr().out)
    assert wf_r["ok"] is True, wf_r
    assert (ws / "pkg" / "quoted.py").read_text(encoding="utf-8") == 'MSG = "hello"\n'

    # 3. Parametrized node IDs with commas and brackets preserved verbatim
    hl.main(["--", "audit", "tests/test_param.py::test_x[a,b]", "tests/test_param.py::test_x[5]"])
    ap = json.loads(capsys.readouterr().out)
    assert ap["ok"] is True, ap
    assert "tests/test_param.py::test_x[a,b]" in ap["pytest_result"]["targets"]
    assert "tests/test_param.py::test_x[5]" in ap["pytest_result"]["targets"]

    # 4. Interspersed `-k one tests/test_param.py` does NOT drop `tests/test_param.py`!
    hl.main(["--", "audit", "-k", "test_one", "tests/test_param.py"])
    ak = json.loads(capsys.readouterr().out)
    assert ak["ok"] is True, ak
    assert ak["pytest_result"]["targets"] == ["tests/test_param.py", "-k", "test_one"]


def test_deleted_export_requires_ast_evidence_not_comments_or_locals(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_ast_del",
        {
            "pkg/__init__.py": "",
            "pkg/mod.py": (
                "def UNUSED_HELPER():\n    return 1\n\n"
                "def REAL_HELPER():\n    return 2\n"
            ),
            "pkg/other.py": (
                "# UNUSED_HELPER in comment\n"
                'DOC = "UNUSED_HELPER in string"\n'
                "from pkg.mod import REAL_HELPER\n"
                "def local_only():\n"
                "    UNUSED_HELPER = 123\n"
                "    return UNUSED_HELPER + REAL_HELPER()\n"
            ),
        },
    )
    # Deleting UNUSED_HELPER must NOT trigger AccidentalDeletionError
    hl.main(["--", "replace_span", "pkg/mod.py:1-2", "# removed unused"])
    r_ok = json.loads(capsys.readouterr().out)
    assert r_ok["ok"] is True, r_ok

    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        aud_ok = hl.run_compound_audit(conn, ws)
    assert "AccidentalDeletionError" not in str(aud_ok["syntax_errors"])

    # Deleting REAL_HELPER (imported in pkg/other.py) MUST trigger AccidentalDeletionError
    hl.main(["--", "replace_span", "pkg/mod.py:3-4", "# removed real"])
    r_bad = json.loads(capsys.readouterr().out)
    assert r_bad["ok"] is False
    assert "AccidentalDeletionError" in r_bad["error"]


def test_shared_mutable_path_validation_across_legacy_editors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_path_guard",
        {
            "pkg/__init__.py": "",
            "pkg/mod.py": "X = 1\n",
            "test/helper.py": "H = 1\n",
            "tests/test_a.py": "def test_a():\n    assert True\n",
            "PyProject.toml": "[project]\nname='x'\n",
            "LICENSE.txt": "MIT\n",
        },
    )
    (ws / "pkg" / "link.py").symlink_to(ws / "pkg" / "mod.py")

    bad_targets = [
        ("pkg/link.py", "symlink"),
        (".git/config", "VCS"),
        ("pkg/../.git/HEAD", "VCS"),
        ("pkg", "directory"),
        ("test/helper.py", "protected"),
        ("pkg/../tests/test_a.py", "protected"),
        ("PyProject.toml", "protected"),
        ("LICENSE.txt", "protected"),
    ]
    for path_arg, _kind in bad_targets:
        hl.main(["--", "replace_span", f"{path_arg}:1-1", "X = 2"])
        r_sp = json.loads(capsys.readouterr().out)
        assert r_sp["ok"] is False, (path_arg, r_sp)

        hl.main(["--", "edit_file", path_arg, "X = 1", "X = 2"])
        r_ef = json.loads(capsys.readouterr().out)
        assert r_ef["ok"] is False, (path_arg, r_ef)

        hl.main(["--", "write_file", path_arg, "X = 2\n"])
        r_wf = json.loads(capsys.readouterr().out)
        assert r_wf["ok"] is False, (path_arg, r_wf)


def test_jit_playbook_registration_order_and_sqlite_tx_closed_before_subprocs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script_path = Path(__file__).resolve().parents[1] / "symwal" / "core" / "scripts" / "symwal.py"
    src = script_path.read_text(encoding="utf-8")
    reg_pos = src.rfind("_register_jit_playbook_extractor(")
    main_pos = src.rfind('if __name__ == "__main__":')
    assert 0 < reg_pos < main_pos, "_register_jit_playbook_extractor must run before __main__ guard"

    # Verify direct script execution registers JIT playbook extractor
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_jit_tx",
        {
            "pkg/__init__.py": "",
            "pkg/app.py": "def compute(x: int) -> int:\n    return x + 1\n",
            "tests/test_app.py": "from pkg.app import compute\ndef test_c():\n    assert compute(1) == 2\n",
        },
    )
    env = os.environ.copy()
    env["TMPDIR"] = str(tmp_path / "tmp_repo_jit_tx")
    proc = subprocess.run(
        [sys.executable, str(script_path), "--", "init", "compute"],
        cwd=ws,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
        check=True,
    )
    init_out = json.loads(proc.stdout)
    assert init_out["ok"] is True

    # Verify SQLite conn.in_transaction is False whenever git, import-probe, or pytest subprocesses run
    hl = _load_symwal()
    (ws / "pkg" / "app.py").write_text("def compute(x: int) -> int:\n    return x + 1\n# ok\n", encoding="utf-8")
    conn, _ = hl.open_db(ws)
    real_run = subprocess.run
    observed_py_tx_states: list[bool] = []
    observed_git_tx_states: list[bool] = []

    def _spy_run(cmd, *a, **kw):
        if isinstance(cmd, list) and cmd:
            if cmd[0] == sys.executable:
                observed_py_tx_states.append(conn.in_transaction)
            elif cmd[0] == "git":
                observed_git_tx_states.append(conn.in_transaction)
        return real_run(cmd, *a, **kw)

    monkeypatch.setattr(subprocess, "run", _spy_run)
    with contextlib.closing(conn):
        rep = hl.run_compound_audit(conn, ws, pytest_targets=["tests/test_app.py"])
    assert rep["ok"] is True
    assert observed_py_tx_states, "expected python/pytest subprocess calls"
    assert observed_git_tx_states, "expected git subprocess calls"
    assert all(st is False for st in observed_py_tx_states), f"open SQLite tx during python subprocess: {observed_py_tx_states}"
    assert all(st is False for st in observed_git_tx_states), f"open SQLite tx during git subprocess: {observed_git_tx_states}"


# ===========================================================================
# Dual-Audit R02 Lens 4 P0/P1 Regression Tests
# ===========================================================================


def test_r02_pass64_ast_dump_recursion_error_guarded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r02_ast_dump_rec",
        {
            "pkg/__init__.py": "",
            "pkg/app.py": (
                "import inspect\n"
                "import typing\n"
                "GUARD = 1\n"
                "def check(v, flag):\n"
                "    if flag:\n"
                "        return v == GUARD\n"
                "    else:\n"
                "        return False\n"
                "def validate(v: str):\n"
                "    return v\n"
                "def is_call(obj):\n"
                "    if inspect.isclass(obj):\n"
                "        return False\n"
                "    return inspect.iscoroutinefunction(obj)\n"
            ),
        },
    )
    (ws / "pkg" / "app.py").write_text(
        "import inspect\n"
        "import typing\n"
        "GUARD = 1\n"
        "def check(v, flag):\n"
        "    if flag:\n"
        "        return v == 2 or v == 3\n"
        "    else:\n"
        "        return v == 3\n"
        "def validate(v: str):\n"
        "    if '\\n' in v:\n"
        "        raise ValueError('bad')\n"
        "    return v\n"
        "def is_call(obj):\n"
        "    if inspect.isclass(obj):\n"
        "        return False\n"
        "    fn = getattr(obj, '__call__', None)\n"
        "    return inspect.iscoroutinefunction(fn)\n"
        "def check_alias(x):\n"
        "    return isinstance(x, getattr(typing, 'TypeAliasType', object))\n",
        encoding="utf-8",
    )

    def _boom_dump(*_a, **_kw):
        raise RecursionError("simulated deep AST dump")

    with monkeypatch.context() as mp:
        mp.setattr(ast, "dump", _boom_dump)
        conn, _ = hl.open_db(ws)
        with contextlib.closing(conn):
            rep = hl.run_compound_audit(conn, ws)

    assert rep["ok"] is True, rep
    diags = rep.get("ast_diagnostics") or []
    assert any("RecursionError during ast.dump" in d.get("error", "") for d in diags), diags
    diag_checks = {d.get("check") for d in diags}
    assert {"pass64_fn_diff", "cr_validator", "identical_ifelse", "typing_backport", "isclass_guard"} <= diag_checks, diag_checks


def test_r02_adk_exec_scratch_cleanup_preserves_tracked_siblings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r02_adk_tracked",
        {
            "pkg/__init__.py": "",
            "pkg/app.py": "X = 1\n",
            ".adk_exec_keep/tracked.py": "TRACKED = True\n",
        },
    )
    (ws / "pkg" / "app.py").write_text("X = 2\n", encoding="utf-8")
    # Untracked scratch sibling inside a `.adk_exec_*` dir that ALSO contains a tracked file
    (ws / ".adk_exec_keep" / "sub").mkdir(parents=True)
    (ws / ".adk_exec_keep" / "sub" / "runner.py").write_text("print(1)\n", encoding="utf-8")
    # Purely untracked `.adk_exec_*` dir with nested scratch file
    (ws / ".adk_exec_ephemeral" / "nested").mkdir(parents=True)
    (ws / ".adk_exec_ephemeral" / "nested" / "tmp.py").write_text("print(2)\n", encoding="utf-8")

    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        rep = hl.run_compound_audit(conn, ws, clean_scratch=True)

    assert rep["ok"] is True, rep
    assert (ws / ".adk_exec_keep" / "tracked.py").read_text(encoding="utf-8") == "TRACKED = True\n"
    assert not (ws / ".adk_exec_keep" / "sub" / "runner.py").exists()
    assert not (ws / ".adk_exec_keep" / "sub").exists()
    assert (ws / ".adk_exec_keep").is_dir()
    assert not (ws / ".adk_exec_ephemeral").exists()


def test_r02_strict_recovery_guard_in_replace_span_and_audit_branches(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r02_recovery_strict",
        {
            "pkg/__init__.py": "",
            "pkg/app.py": "KEEP = 0\nX = 1\nY = 2\nZ = 3\nW = 4\nTAIL = 5\n",
        },
    )
    dirty_adj = "KEEP = 200\nX = (\nY = 2\nZ = 3\nW = 4\nTAIL = 5\n"
    (ws / "pkg" / "app.py").write_text(dirty_adj, encoding="utf-8")

    # 1. replace_span near AND far from `X = (` MUST refuse recovery rather than clobbering `KEEP = 200`!
    for spec, repl in (
        ("pkg/app.py:2-2", "X = ("),
        ("pkg/app.py:1-2", "KEEP = 200\nX = ("),
        ("pkg/app.py:6-6", "TAIL = 99"),
    ):
        hl.main(["--", "replace_span", spec, repl])
        res = json.loads(capsys.readouterr().out)
        assert res["ok"] is False
        assert "RECOVERY_REFUSED" in res["error"], (spec, res)
        assert (ws / "pkg" / "app.py").read_text(encoding="utf-8") == dirty_adj

    # 2. Audit BUG-SW-182b (2nd identical broken diff) MUST refuse recovery when `KEEP = 200` differs from baseline!
    hl.main(["--", "audit"])
    _ = capsys.readouterr().out
    hl.main(["--", "audit"])
    aud_same = json.loads(capsys.readouterr().out)
    assert aud_same["ok"] is False
    assert "RECOVERY_REFUSED" in aud_same["syntax_errors"].get("pkg/app.py", ""), aud_same
    assert (ws / "pkg" / "app.py").read_text(encoding="utf-8") == dirty_adj

    # 3. Audit BUG-SW-210 (2nd consecutive SyntaxError with changed diff) MUST also refuse recovery!
    dirty_adj_2 = "KEEP = 200\nX = [\nY = 2\nZ = 3\nW = 4\nTAIL = 5\n"
    (ws / "pkg" / "app.py").write_text(dirty_adj_2, encoding="utf-8")
    hl.main(["--", "audit"])
    aud_diff2 = json.loads(capsys.readouterr().out)
    assert aud_diff2["ok"] is False
    assert "RECOVERY_REFUSED" in aud_diff2["syntax_errors"].get("pkg/app.py", ""), aud_diff2
    assert (ws / "pkg" / "app.py").read_text(encoding="utf-8") == dirty_adj_2


def test_r02_import_baseline_swap_symlink_mode_and_incomplete_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r02_imp_swap",
        {
            "pkg/__init__.py": "",
            "pkg/target.py": "HELPER = 1\n",
            "pkg/cfg.json": '{"ok": true}\n',
            "pkg/app.py": (
                "import json\n"
                "from pathlib import Path\n"
                "from pkg.target import HELPER\n"
                "DATA = json.loads((Path(__file__).parent / 'cfg.json').read_text())\n"
                "raise RuntimeError('preexisting_framework_guard')\n"
            ),
        },
    )
    # Create a tracked executable script and a tracked symlink, commit & move baseline tag
    exec_p = ws / "pkg" / "tool.py"
    exec_p.write_text("RUN = 1\n", encoding="utf-8")
    os.chmod(exec_p, 0o755)
    link_p = ws / "pkg" / "alias.py"
    link_p.symlink_to("target.py")
    subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "add exec and symlink"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "-f", "_swegemma_baseline"], cwd=ws, check=True)

    # 1. Pre-existing RuntimeError at baseline + modified executable preserved across import swap!
    (ws / "pkg" / "app.py").write_text(
        "import json\n"
        "from pathlib import Path\n"
        "from pkg.target import HELPER\n"
        "DATA = json.loads((Path(__file__).parent / 'cfg.json').read_text())\n"
        "EXTRA = 2\n"
        "raise RuntimeError('preexisting_framework_guard')\n",
        encoding="utf-8",
    )
    exec_p.write_text("RUN = 2\n", encoding="utf-8")
    os.chmod(exec_p, 0o755)

    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        rep_ok = hl.run_compound_audit(conn, ws)
    assert rep_ok["ok"] is True, rep_ok
    assert link_p.is_symlink() and os.readlink(link_p) == "target.py"
    assert (exec_p.stat().st_mode & 0o777) == 0o755
    assert exec_p.read_text(encoding="utf-8") == "RUN = 2\n"

    # 1b. Modifying tracked symlink `pkg/alias.py` classifies it as modified_non_py_tracked (L4-F) -> preserved untouched & baseline incomplete!
    link_p.unlink()
    link_p.symlink_to("tool.py")
    conn_sym, _ = hl.open_db(ws)
    with contextlib.closing(conn_sym):
        rep_sym = hl.run_compound_audit(conn_sym, ws)
    assert rep_sym["ok"] is False
    assert link_p.is_symlink() and os.readlink(link_p) == "tool.py"
    assert "pkg/alias.py" not in rep_sym["modified_source_files"]
    link_p.unlink()
    link_p.symlink_to("target.py")

    # 2. If non-Python tracked file `pkg/cfg.json` is ALSO modified, baseline is incomplete -> import error NOT suppressed!
    (ws / "pkg" / "cfg.json").write_text('{"ok": false}\n', encoding="utf-8")
    conn2, _ = hl.open_db(ws)
    with contextlib.closing(conn2):
        rep_nonpy = hl.run_compound_audit(conn2, ws)
    assert rep_nonpy["ok"] is False
    assert "pkg/app.py" in rep_nonpy["syntax_errors"]

    # 3. Restore cfg.json, delete tracked `pkg/target.py` -> baseline is incomplete -> import error NOT suppressed!
    (ws / "pkg" / "cfg.json").write_text('{"ok": true}\n', encoding="utf-8")
    (ws / "pkg" / "target.py").unlink()
    conn3, _ = hl.open_db(ws)
    with contextlib.closing(conn3):
        rep_del = hl.run_compound_audit(conn3, ws)
    assert rep_del["ok"] is False
    assert "pkg/app.py" in rep_del["syntax_errors"]


def test_r02_sqlite_safe_text_and_surrogate_escaped_posix_filename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    from symwal.text import sqlite_safe_text

    # Unit checks for _sqlite_safe_text and parity with symwal.text.sqlite_safe_text
    assert hl._sqlite_safe_text("pkg/café.py") == "pkg/café.py"
    assert hl._sqlite_safe_text("pkg/café.py") == sqlite_safe_text("pkg/café.py")
    surr_a = os.fsdecode(b"pkg/bad_\xff.py")
    surr_b = os.fsdecode(b"pkg/bad_\xfe.py")
    safe_a = hl._sqlite_safe_text(surr_a)
    safe_b = hl._sqlite_safe_text(surr_b)
    assert safe_a == sqlite_safe_text(surr_a)
    assert safe_b == sqlite_safe_text(surr_b)
    assert safe_a != safe_b
    safe_a.encode("utf-8")  # strictly UTF-8 encodable for SQLite
    assert safe_a == hl._sqlite_safe_text(surr_a)  # deterministic

    # End-to-end audit with a non-UTF-8 POSIX filename exercising real ensure_indexed
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r02_surr_path",
        {"pkg/__init__.py": "", "pkg/clean.py": "OK = 1\n"},
    )
    raw_surr_path = ws / "pkg" / os.fsdecode(b"mod_\xff.py")
    try:
        raw_surr_path.write_bytes(b"VAL = 1\n")
    except OSError:
        pytest.skip("Filesystem does not permit non-UTF-8 filenames")
    subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "add non-utf8 file"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "-f", "_swegemma_baseline"], cwd=ws, check=True)

    # 1. Valid edit writes last_good_py & attempts row cleanly with real ensure_indexed
    raw_surr_path.write_bytes(b"VAL = 2\n")
    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        rep_ok = hl.run_compound_audit(conn, ws)
        assert rep_ok["ok"] is True, rep_ok
        json.dumps(rep_ok).encode("utf-8")
        # 2. Broken syntax writes syn_streak:* and diagnostic keys cleanly without UnicodeEncodeError
        raw_surr_path.write_bytes(b"def broken(:\n")
        rep_bad = hl.run_compound_audit(conn, ws)
        assert rep_bad["ok"] is False
        json.dumps(rep_bad).encode("utf-8")
        surr_rel = "pkg/" + os.fsdecode(b"mod_\xff.py")
        assert hl._sqlite_safe_text(surr_rel) in rep_bad["syntax_errors"]


def test_r02_git_errors_vs_absence_and_compiled_encoded_bytes_in_editors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    latin1_bytes = b"# -*- coding: latin-1 -*-\nLABEL = 'caf\xe9'\nVAL = 1\n"
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r02_git_and_enc",
        {"pkg/__init__.py": "", "pkg/latin.py": latin1_bytes, "pkg/app.py": "A = 1\n"},
    )

    # 1. Removing `# -*- coding: latin-1 -*-` via replace_span / edit_file / write_file MUST fail BEFORE disk write!
    for cmd in (
        ["--", "replace_span", "pkg/latin.py:1-1", "# no coding cookie"],
        ["--", "edit_file", "pkg/latin.py", "# -*- coding: latin-1 -*-", "# no coding cookie"],
        ["--", "write_file", "pkg/latin.py", "LABEL = 'café'\nVAL = 1\n"],
    ):
        hl.main(cmd)
        err_out = json.loads(capsys.readouterr().out)
        assert err_out["ok"] is False, (cmd, err_out)
        assert "SyntaxError" in err_out["error"], (cmd, err_out)
        assert (ws / "pkg" / "latin.py").read_bytes() == latin1_bytes

    # 2. Timeout / execution error on `git cat-file -e` or `git show` MUST record git_errors & block READY_TO_SUBMIT!
    (ws / "pkg" / "app.py").write_text("A = 2\n", encoding="utf-8")
    (ws / "pkg" / "staged_new.py").write_text("B = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "pkg/staged_new.py"], cwd=ws, check=True)

    real_git_run = hl._git_run

    def _fail_git_reads(args, cwd, *, text=True, timeout=15.0):
        if args and args[0] in ("cat-file", "show"):
            return hl._GitResult(
                returncode=-1,
                stdout="" if text else b"",
                stderr="git timed out" if text else b"git timed out",
                timed_out=True,
                failed=True,
            )
        return real_git_run(args, cwd, text=text, timeout=timeout)

    monkeypatch.setattr(hl, "_git_run", _fail_git_reads)
    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        rep_err = hl.run_compound_audit(conn, ws)
    assert rep_err["ok"] is False
    assert rep_err["verdict"] == "ACTION_REQUIRED"
    assert rep_err.get("git_errors"), rep_err
    assert any("cat-file" in e for e in rep_err["git_errors"])
    assert any("git show" in e for e in rep_err["git_errors"])


def test_r02_renames_parametrized_nodes_inconclusive_cb10_and_mixed_django(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()

    # 1. Non-protected staged rename records orig_rel as deleted (baseline incomplete) & new dest as new source
    ws_ren = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r02_renames",
        {
            "pkg/__init__.py": "",
            "pkg/old.py": "V = 1\n",
            "tests/test_old.py": "from pkg.old import V\ndef test_v():\n    assert V == 1\n",
        },
    )
    subprocess.run(["git", "mv", "pkg/old.py", "pkg/new.py"], cwd=ws_ren, check=True)
    conn_r, _ = hl.open_db(ws_ren)
    with contextlib.closing(conn_r):
        rep_ren = hl.run_compound_audit(conn_r, ws_ren, pytest_targets=["tests/test_old.py"])
    assert "pkg/new.py" in rep_ren["new_source_files_preserved"]
    assert rep_ren["ok"] is False
    assert not rep_ren["pytest_result"].get("zero_regressions_vs_baseline")

    # 2. Committed rename of a protected test file above `_swegemma_baseline` catches source endpoint!
    subprocess.run(["git", "reset", "--hard", "_swegemma_baseline"], cwd=ws_ren, check=True)
    subprocess.run(["git", "mv", "tests/test_old.py", "pkg/sneaky.py"], cwd=ws_ren, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "committed protected rename"], cwd=ws_ren, check=True)
    conn_r2, _ = hl.open_db(ws_ren)
    with contextlib.closing(conn_r2):
        rep_cren = hl.run_compound_audit(conn_r2, ws_ren)
    assert rep_cren["ok"] is False
    assert "tests/test_old.py" in rep_cren["protected_test_or_config_edits_MUST_REVERT"]

    # 3. Parametrized node IDs with spaces and ` - ` are NOT truncated, AND inconclusive baseline != confirmed regression
    ws_p = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r02_param_inconc",
        {
            "pkg/__init__.py": "",
            "pkg/calc.py": "VAL = 1\n",
            "tests/test_p.py": (
                "import pytest\n"
                "from pkg.calc import VAL\n"
                "@pytest.mark.parametrize('lbl', ['a b - c'])\n"
                "def test_param(lbl):\n"
                "    assert VAL == 1 and lbl == 'a b - c'\n"
            ),
        },
    )
    (ws_p / "pkg" / "calc.py").write_text("VAL = 99\n", encoding="utf-8")

    # 3a. Inconclusive baseline run: sets baseline_inconclusive=True, confirmed_baseline_regression=False, never claims zero_regressions
    with monkeypatch.context() as mp:
        mp.setattr(hl, "_find_baseline_regression_nodes_detailed", lambda *_a, **_kw: ([], True))
        conn_p, _ = hl.open_db(ws_p)
        with contextlib.closing(conn_p):
            rep_inc = hl.run_compound_audit(conn_p, ws_p, pytest_targets=["tests/test_p.py"])
        pt_inc = rep_inc["pytest_result"]
        assert pt_inc["passed"] is False
        assert pt_inc["failing_nodes"] == ["tests/test_p.py::test_param[a b - c]"]
        assert pt_inc.get("baseline_inconclusive") is True
        assert pt_inc.get("confirmed_baseline_regression") is False
        assert not pt_inc.get("zero_regressions_vs_baseline")
        assert not pt_inc.get("ignored_preexisting_baseline_failure")

        # CB-10: Late wallclock (>=228s) STILL unlocks when confirmed_baseline_regression is False (inconclusive)
        conn_p2, _ = hl.open_db(ws_p)
        with contextlib.closing(conn_p2):
            conn_p2.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('task_started_at', ?)", (str(time.time() - 240.0),))
            conn_p2.commit()
        hl.main(["--", "audit", "tests/test_p.py"])
        late_inc = json.loads(capsys.readouterr().out)
        assert late_inc["ok"] is True
        assert late_inc.get("late_wallclock_clean_ast_gate") is True

    # 3b. Branch 2 (no parsed fail_nodes) confirmed regression via _did_pytest_pass_at_baseline_detailed == 'passed' MUST block CB-10!
    real_sub_p = subprocess.run

    def _fail_without_node_lines(cmd, *a, **kw):
        if isinstance(cmd, list) and "-m" in cmd and "pytest" in cmd:
            return subprocess.CompletedProcess(cmd, 1, "1 failed in 0.01s\n", "")
        return real_sub_p(cmd, *a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(subprocess, "run", _fail_without_node_lines)
        mp.setattr(hl, "_did_pytest_pass_at_baseline_detailed", lambda *_a, **_kw: "passed")
        hl.main(["--", "audit", "tests/test_p.py"])
        late_br2 = json.loads(capsys.readouterr().out)
    assert late_br2["ok"] is False
    assert late_br2["pytest_result"]["confirmed_baseline_regression"] is True
    assert not late_br2.get("late_wallclock_clean_ast_gate")

    # 4. Mixed Django + plain pytest: pre-existing plain pytest failure MUST NOT mask Django failure,
    #    and missing pytest fallback MUST NOT discard plain targets!
    ws_dj = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r02_django_mix_acc",
        {
            "pkg/__init__.py": "",
            "pkg/app.py": "V = 1\n",
            "tests/runtests.py": "import os, sys\nsys.exit(int(os.environ.get('SYMWAL_TEST_DJ_RC', '1')))\n",
            "tests/app1/tests.py": "def test_dj():\n    assert False\n",
            "tests/test_plain.py": (
                "import unittest\n"
                "class T(unittest.TestCase):\n"
                "    def test_preexisting(self):\n"
                "        self.assertEqual(1, 2)\n"
            ),
        },
    )
    (ws_dj / "pkg" / "app.py").write_text("V = 2\n", encoding="utf-8")
    conn_dj, _ = hl.open_db(ws_dj)
    with contextlib.closing(conn_dj):
        # Run twice so plain pre-existing failure hits seen_same_diff_nonreg (would set unrelated_preexisting_err on plain)
        hl.run_compound_audit(conn_dj, ws_dj, pytest_targets=["tests/app1/tests.py", "tests/test_plain.py"], clean_scratch=False)
        rep_dj = hl.run_compound_audit(conn_dj, ws_dj, pytest_targets=["tests/app1/tests.py", "tests/test_plain.py"], clean_scratch=False)
    assert rep_dj["ok"] is False
    pt_dj = rep_dj["pytest_result"]
    assert pt_dj["passed"] is False
    assert pt_dj["runner_outcomes"]["django"]["passed"] is False
    assert not pt_dj.get("ignored_preexisting_baseline_failure")

    # Now make Django pass (rc=0) and simulate missing pytest -> plain unittest fallback MUST still run & fail!
    real_sub_run = subprocess.run

    def _no_pytest_run(cmd, *a, **kw):
        if isinstance(cmd, list) and "-m" in cmd and "pytest" in cmd:
            return subprocess.CompletedProcess(cmd, 1, "", "No module named pytest\n")
        return real_sub_run(cmd, *a, **kw)

    with monkeypatch.context() as mp:
        mp.setenv("SYMWAL_TEST_DJ_RC", "0")
        mp.setattr(subprocess, "run", _no_pytest_run)
        conn_dj2, _ = hl.open_db(ws_dj)
        with contextlib.closing(conn_dj2):
            rep_dj_fb = hl.run_compound_audit(conn_dj2, ws_dj, pytest_targets=["tests/app1/tests.py", "tests/test_plain.py"], clean_scratch=False)
    assert rep_dj_fb["ok"] is False
    assert rep_dj_fb["pytest_result"]["runner_outcomes"]["django"]["passed"] is True
    assert rep_dj_fb["pytest_result"]["runner_outcomes"]["pytest"]["passed"] is False


def test_r02_ack_snapshot_lastrowid_verify_raw_payload_and_ast_target_module(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r02_cli_and_ast",
        {
            "pkg/__init__.py": "",
            "pkg/a.py": "VALUE = 1\nKEEP = 2\n",
            "pkg/b.py": "VALUE = 10\n",
            "pkg/z.py": (
                "from pkg.b import VALUE\n"
                "from .b import VALUE as B_VAL\n"
                "import pkg.b as a\n"
                "RES = VALUE + B_VAL + a.VALUE\n"
            ),
            "pkg/exp.py": 'HTML = "<html>old</html>"\n',
            "pkg/kv.py": "query=old\n",
            "tests/test_exp.py": (
                "from pkg.exp import HTML\n"
                "def test_ack_snapshot():\n"
                "    assert HTML == '<html>old</html>'\n"
                "def test_slow():\n"
                "    assert True\n"
            ),
        },
    )

    # 1. Target-module AST matching: deleting VALUE in pkg/a.py MUST NOT match `from pkg.b import VALUE` / `.b` / `import pkg.b as a`!
    assert hl._find_ast_referenced_deleted_exports(ws, "pkg/a.py", ["VALUE"]) == []
    # Adding a genuine relative or aliased import of pkg.a DOES match!
    (ws / "pkg" / "z.py").write_text("from . import a as mod_a\nRES = mod_a.VALUE\n", encoding="utf-8")
    assert hl._find_ast_referenced_deleted_exports(ws, "pkg/a.py", ["VALUE"]) == ["VALUE"]
    (ws / "pkg" / "z.py").write_text("from .a import VALUE\nRES = VALUE\n", encoding="utf-8")
    assert hl._find_ast_referenced_deleted_exports(ws, "pkg/a.py", ["VALUE"]) == ["VALUE"]
    # Restore pkg/z.py clean
    subprocess.run(["git", "checkout", "--", "pkg/z.py"], cwd=ws, check=True)

    # 2. `-k ack_snapshot` MUST NOT trigger `--ack-snapshot`!
    (ws / "pkg" / "exp.py").write_text('HTML = "<html>new</html>"\n', encoding="utf-8")
    hl.main(["--", "audit", "tests/test_exp.py", "-k", "ack_snapshot"])
    no_ack = json.loads(capsys.readouterr().out)
    assert no_ack["ok"] is False, no_ack
    assert not no_ack.get("pytest_result", {}).get("acknowledged_pre_pr_snapshot_drift")

    # 3. `attempt_row_id` (lastrowid) updates ONLY our own row even if a concurrent row is inserted before UPDATE!
    orig_audit_fn = hl.run_compound_audit

    def _audit_with_concurrent_row(conn, *a, **kw):
        res = orig_audit_fn(conn, *a, **kw)
        conn.execute(
            "INSERT INTO attempts(target, outcome, note, created_at) VALUES (?, ?, ?, ?)",
            ("other_worker", "ACTION_REQUIRED", "concurrent", time.time()),
        )
        conn.commit()
        return res

    with monkeypatch.context() as mp:
        mp.setattr(hl, "run_compound_audit", _audit_with_concurrent_row)
        hl.main(["--", "audit", "tests/test_exp.py", "--ack-snapshot"])
        acked = json.loads(capsys.readouterr().out)
    assert acked["ok"] is True

    conn_a, _ = hl.open_db(ws)
    with contextlib.closing(conn_a):
        rows = conn_a.execute("SELECT target, outcome FROM attempts ORDER BY id DESC LIMIT 2").fetchall()
    # Most recent row is concurrent worker (MUST stay ACTION_REQUIRED); our earlier row is READY_TO_SUBMIT!
    assert rows[0] == ("other_worker", "ACTION_REQUIRED"), rows
    assert rows[1][1] == "READY_TO_SUBMIT", rows

    # 4. `verify` flag-first `-k slow tests/test_exp.py`, pre-ticket cap preservation on invalid calls, & post_edit_verified invalidation
    hl.main(["--", "verify", "-k", "slow", "tests/test_exp.py"])
    v_kf = json.loads(capsys.readouterr().out)
    assert v_kf["ok"] is True, v_kf
    assert v_kf["mode"] == "pytest"
    conn_v, _ = hl.open_db(ws)
    with contextlib.closing(conn_v):
        assert conn_v.execute("SELECT value FROM meta WHERE key='post_edit_verified'").fetchone() is not None

    # Rejected verify (empty / invalid syntax / escaped path) MUST clear post_edit_verified!
    hl.main(["--", "verify", "def broken(:"])
    v_bad = json.loads(capsys.readouterr().out)
    assert v_bad["ok"] is False
    conn_v2, _ = hl.open_db(ws)
    with contextlib.closing(conn_v2):
        assert conn_v2.execute("SELECT value FROM meta WHERE key='post_edit_verified'").fetchone() is None

    # Pre-ticket cap check on clean workspace (no edits): invalid verify MUST NOT increment `pre_verify_calls`!
    ws_cap = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r02_ver_cap",
        {"pkg/__init__.py": "", "pkg/a.py": "X = 1\n", "tests/test_a.py": "def test_ok():\n    assert True\n"},
    )
    hl.main(["--", "verify"])
    assert json.loads(capsys.readouterr().out)["ok"] is False
    hl.main(["--", "verify", "def broken(:"])
    assert json.loads(capsys.readouterr().out)["ok"] is False
    conn_c, _ = hl.open_db(ws_cap)
    with contextlib.closing(conn_c):
        assert conn_c.execute("SELECT value FROM meta WHERE key='pre_verify_calls'").fetchone() is None
    # Subsequent valid verify still runs (not skipped by cap)!
    hl.main(["--", "verify", "-k", "ok", "tests/test_a.py"])
    v_ok_cap = json.loads(capsys.readouterr().out)
    assert v_ok_cap["ok"] is True and not v_ok_cap.get("skipped")

    # 5. `--action` raw payload preservation for bare `key=` and `--impl` tokens!
    monkeypatch.chdir(ws)
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp_repo_r02_cli_and_ast"))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp_repo_r02_cli_and_ast"))
    (ws / "pkg" / "kv.py").write_text("query=1\naction=2\n# --impl\n", encoding="utf-8")

    hl.main(["--action", "edit_file", "pkg/kv.py", "query=1", "action=10"])
    ef_kv = json.loads(capsys.readouterr().out)
    assert ef_kv["ok"] is True, ef_kv
    assert (ws / "pkg" / "kv.py").read_text(encoding="utf-8") == "action=10\naction=2\n# --impl\n"

    # Also test bare `--impl` token as raw payload in edit_file (on a text file)
    (ws / "pkg" / "flags.txt").write_text("--impl\n", encoding="utf-8")
    hl.main(["--action", "edit_file", "pkg/flags.txt", "--impl", "peek=done"])
    ef_fl = json.loads(capsys.readouterr().out)
    assert ef_fl["ok"] is True, ef_fl
    assert (ws / "pkg" / "flags.txt").read_text(encoding="utf-8") == "peek=done\n"

    hl.main(["--action", "replace_span", "pkg/kv.py:1-1", "note=99"])
    sp_kv = json.loads(capsys.readouterr().out)
    assert sp_kv["ok"] is True, sp_kv
    assert (ws / "pkg" / "kv.py").read_text(encoding="utf-8") == "note=99\naction=2\n# --impl\n"

    hl.main(["--action", "write_file", "pkg/kv_new.py", "query='x'\nreason='--impl'\n"])
    wf_kv = json.loads(capsys.readouterr().out)
    assert wf_kv["ok"] is True, wf_kv
    assert (ws / "pkg" / "kv_new.py").read_text(encoding="utf-8") == "query='x'\nreason='--impl'\n"

    hl.main(["--action", "verify", "query=1; action=2; assert query + action == 3"])
    ver_kv = json.loads(capsys.readouterr().out)
    assert ver_kv["ok"] is True, ver_kv
    assert ver_kv["mode"] == "python_c"


# =============================================================================
# R03 Lens 4 Regression Tests (L4-B through L4-I; L4-A tested above)
# =============================================================================


def test_r03_l4b_template_auto_heal_guard_no_false_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """L4-B: Valid datetime format `{dt:%Y-%m-%d; %H:%M}` + sibling constant edit is NOT reverted on disk."""
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r03_l4b",
        {
            "pkg/__init__.py": "",
            "pkg/tpl.py": (
                'DATE_FMT = "{dt:%Y-%m-%d}"\n'
                'SVG_FMT = "body {{ color: red; }} {title}"\n'
                "OTHER = 1\n"
            ),
        },
    )
    edited_dt = (
        'DATE_FMT = "{dt:%Y-%m-%d; %H:%M}"\n'
        'SVG_FMT = "body {{ color: red; }} {title}"\n'
        "OTHER = 2\n"
    )
    (ws / "pkg" / "tpl.py").write_text(edited_dt, encoding="utf-8")

    # 1. Real run_compound_audit keeps edited DATE_FMT intact on disk
    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        rep = hl.run_compound_audit(conn, ws)
    assert rep["ok"] is True, rep
    assert (ws / "pkg" / "tpl.py").read_text(encoding="utf-8") == edited_dt

    # 2. Even if an unescaped-braces warning fires for DATE_FMT (no `{{`/`}}` dropped), BUG-SW-223 MUST NOT overwrite disk!
    with monkeypatch.context() as mp:
        mp.setattr(
            hl,
            "check_newly_introduced_undefined_names",
            lambda *_a, **_kw: ["Line 1: String template 'DATE_FMT' has unescaped '{' or '}' braces breaking .format()!"],
        )
        conn2, _ = hl.open_db(ws)
        with contextlib.closing(conn2):
            hl.run_compound_audit(conn2, ws)
    assert (ws / "pkg" / "tpl.py").read_text(encoding="utf-8") == edited_dt

    # 3. Genuine `{{`/`}}` brace stripping on SVG_FMT alongside sibling edit STILL auto-heals!
    corrupted_svg = (
        'DATE_FMT = "{dt:%Y-%m-%d; %H:%M}"\n'
        'SVG_FMT = "body { color: red; } {title}"\n'
        "OTHER = 2\n"
    )
    (ws / "pkg" / "tpl.py").write_text(corrupted_svg, encoding="utf-8")
    conn3, _ = hl.open_db(ws)
    with contextlib.closing(conn3):
        rep3 = hl.run_compound_audit(conn3, ws)
    assert rep3["ok"] is True, rep3
    healed_txt = (ws / "pkg" / "tpl.py").read_text(encoding="utf-8")
    assert 'SVG_FMT = "body {{ color: red; }} {title}"' in healed_txt
    assert 'DATE_FMT = "{dt:%Y-%m-%d; %H:%M}"' in healed_txt
    assert "OTHER = 2" in healed_txt


def test_r03_l4c_replace_span_u2028_preserves_downstream_memory_anchor(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """L4-C: Inserting U+2028 on line 1 via replace_span computes physical line_delta == 0 and preserves line 3 anchor."""
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r03_l4c",
        {
            "pkg/__init__.py": "",
            "pkg/u2028.py": 'header = "a"\nbody = "b"\nfooter = "c"\n',
        },
    )
    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        rem = hl.hl_context_remember(
            conn, ws, category="invariant", content="keep footer intact", anchor_spec="pkg/u2028.py:3-3"
        )
        assert rem["ok"] is True, rem

    hl.main(["--", "replace_span", "pkg/u2028.py:1-1", "header = 'a\u2028b'"])
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True, out
    assert "line_shift_delta" not in out

    conn2, _ = hl.open_db(ws)
    with contextlib.closing(conn2):
        row = conn2.execute(
            "SELECT start_line, end_line FROM memories WHERE status='ACTIVE' AND anchor_path='pkg/u2028.py'"
        ).fetchone()
    assert row == (3, 3), row


def test_r03_l4d_raw_cli_payload_flag_tokens_never_override_or_exit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """L4-D: Flag-like payload tokens after raw-payload actions stay raw positionals and never crash argparse."""
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r03_l4d",
        {
            "pkg/__init__.py": "",
            "pkg/flags.txt": "--action=write_file\n",
            "pkg/a.py": "X = '--action'\n",
        },
    )

    # 1. --action=write_file inside edit_file payload MUST run edit_file, NOT write_file
    hl.main(["--action", "edit_file", "pkg/flags.txt", "--action=write_file", "changed"])
    r1 = json.loads(capsys.readouterr().out)
    assert r1["ok"] is True, r1
    assert "bytes_written" not in r1
    assert (ws / "pkg" / "flags.txt").read_text(encoding="utf-8") == "changed\n"

    # 2. --action inside named edit_file payload
    hl.main(["--action", "edit_file", "pkg/a.py", "--action", "new"])
    r2 = json.loads(capsys.readouterr().out)
    assert r2["ok"] is True, r2
    assert (ws / "pkg" / "a.py").read_text(encoding="utf-8") == "X = 'new'\n"

    # 3. --action inside positional edit_file payload
    (ws / "pkg" / "a.py").write_text("X = '--action'\n", encoding="utf-8")
    hl.main(["edit_file", "pkg/a.py", "--action", "new"])
    r3 = json.loads(capsys.readouterr().out)
    assert r3["ok"] is True, r3
    assert (ws / "pkg" / "a.py").read_text(encoding="utf-8") == "X = 'new'\n"

    # 4. --note as replacement payload (no SystemExit(2))
    (ws / "pkg" / "a.py").write_text("X = 'old'\n", encoding="utf-8")
    hl.main(["--action", "edit_file", "pkg/a.py", "old", "--note"])
    r4 = json.loads(capsys.readouterr().out)
    assert r4["ok"] is True, r4
    assert (ws / "pkg" / "a.py").read_text(encoding="utf-8") == "X = '--note'\n"

    # 5. --target-id with non-integer value as payload (no SystemExit(2))
    (ws / "pkg" / "a.py").write_text("X = '--target-id'\n", encoding="utf-8")
    hl.main(["--action", "edit_file", "pkg/a.py", "--target-id", "abc"])
    r5 = json.loads(capsys.readouterr().out)
    assert r5["ok"] is True, r5
    assert (ws / "pkg" / "a.py").read_text(encoding="utf-8") == "X = 'abc'\n"


def test_r03_l4e_recovery_refuses_reordered_or_duplicated_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """L4-E: Deleting an export AND reordering/duplicating surviving lines triggers RECOVERY_REFUSED."""
    hl = _load_symwal()
    clean_src = "EXPORTED = 1\nMODE = 1\nMODE = 2\n"
    assert hl._audit_recovery_has_unrelated_edits("MODE = 2\nMODE = 1\n", clean_src, "pkg/mod.py") is True
    assert hl._audit_recovery_has_unrelated_edits("MODE = 1\nMODE = 1\n", clean_src, "pkg/mod.py") is True
    assert hl._audit_recovery_has_unrelated_edits("MODE = 1\nMODE = 2\n", clean_src, "pkg/mod.py") is False

    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r03_l4e",
        {
            "pkg/__init__.py": "",
            "pkg/mod.py": clean_src,
            "pkg/caller.py": "from pkg.mod import EXPORTED\nVAL = EXPORTED\n",
        },
    )
    reordered_src = "MODE = 2\nMODE = 1\n"
    (ws / "pkg" / "mod.py").write_text(reordered_src, encoding="utf-8")

    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        rep1 = hl.run_compound_audit(conn, ws)
        assert rep1["ok"] is False
        assert "AccidentalDeletionError" in rep1["syntax_errors"].get("pkg/mod.py", "")
        rep2 = hl.run_compound_audit(conn, ws)
    assert rep2["ok"] is False
    assert "RECOVERY_REFUSED" in rep2["syntax_errors"].get("pkg/mod.py", ""), rep2
    assert (ws / "pkg" / "mod.py").read_text(encoding="utf-8") == reordered_src


def test_r03_l4f_symlink_replacement_never_overwrites_sibling_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """L4-F: Replacing a tracked 4,506-byte .py module with a symlink to a sibling never overwrites the sibling."""
    hl = _load_symwal()
    big_src = "".join(f"LINE_{i:03d} = {i}\n" for i in range(320))
    assert len(big_src.encode("utf-8")) >= 4506
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r03_l4f",
        {
            "pkg/__init__.py": "",
            "pkg/big.py": big_src,
            "pkg/sibling.py": "SIBLING = 'untouched'\n",
        },
    )
    big_p = ws / "pkg" / "big.py"
    sib_p = ws / "pkg" / "sibling.py"
    big_p.unlink()
    big_p.symlink_to("sibling.py")

    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        rep = hl.run_compound_audit(conn, ws)
    assert sib_p.read_text(encoding="utf-8") == "SIBLING = 'untouched'\n"
    assert big_p.is_symlink() and os.readlink(big_p) == "sibling.py"
    assert "pkg/big.py" not in rep["modified_source_files"]

    with pytest.raises(OSError, match="symlink"):
        hl._atomic_write_bytes_core(big_p, b"CORRUPTED = 1\n")
    assert sib_p.read_text(encoding="utf-8") == "SIBLING = 'untouched'\n"


def test_r03_l4g_unittest_fallback_regression_never_passes_ready_to_submit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """L4-G: Missing pytest + failing unittest fallback stays failed/inconclusive even on 2nd audit."""
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r03_l4g",
        {
            "pkg/__init__.py": "",
            "pkg/math_ops.py": "def add(a, b):\n    return a + b\n",
            "tests/test_math.py": (
                "import unittest\n"
                "from pkg.math_ops import add\n"
                "class TestMath(unittest.TestCase):\n"
                "    def test_add(self):\n"
                "        self.assertEqual(add(1, 2), 3)\n"
            ),
        },
    )
    (ws / "pkg" / "math_ops.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")

    real_sub = subprocess.run

    def _missing_pytest(cmd, *a, **kw):
        if isinstance(cmd, list) and "-m" in cmd and "pytest" in cmd:
            return subprocess.CompletedProcess(cmd, 1, "", "No module named pytest\n")
        return real_sub(cmd, *a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(subprocess, "run", _missing_pytest)
        conn, _ = hl.open_db(ws)
        with contextlib.closing(conn):
            rep1 = hl.run_compound_audit(conn, ws, pytest_targets=["tests/test_math.py"], clean_scratch=False)
            rep2 = hl.run_compound_audit(conn, ws, pytest_targets=["tests/test_math.py"], clean_scratch=False)

    for rep in (rep1, rep2):
        assert rep["ok"] is False, rep
        assert rep["verdict"] != "READY_TO_SUBMIT", rep
        pt = rep["pytest_result"]
        assert pt["passed"] is False, pt
        assert pt.get("baseline_inconclusive") is True, pt
        assert not pt.get("zero_regressions_vs_baseline"), pt
        assert not pt.get("ignored_preexisting_baseline_failure"), pt


def test_r03_l4h_ack_snapshot_does_not_mask_independent_failing_django_runner(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """L4-H: Mixed Django (failing) + pytest HTML snapshot assertion + --ack-snapshot stays ok=False."""
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r03_l4h",
        {
            "pkg/__init__.py": "",
            "pkg/view.py": 'HTML = "<html>old</html>"\n',
            "tests/runtests.py": "import sys\nprint('FAIL: django_app_test')\nsys.exit(1)\n",
            "tests/app1/tests.py": "def test_dj():\n    assert False\n",
            "tests/test_html.py": (
                "from pkg.view import HTML\n"
                "def test_html_snapshot():\n"
                "    assert HTML == '<html>old</html>'\n"
            ),
        },
    )
    (ws / "pkg" / "view.py").write_text('HTML = "<html>new</html>"\n', encoding="utf-8")

    hl.main(["--", "audit", "tests/app1/tests.py", "tests/test_html.py", "--ack-snapshot"])
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False, out
    assert out["verdict"] != "READY_TO_SUBMIT", out
    pt = out["pytest_result"]
    assert pt["runner_outcomes"]["django"]["passed"] is False, pt
    assert not pt.get("acknowledged_pre_pr_snapshot_drift"), pt


def test_r03_l4i_wildcard_relative_exports_pass_repo_root_in_comment_and_ignored_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """L4-I: Comment-only edit & ignored source target pass repo_root so local wildcard exports do not false-positive."""
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r03_l4i",
        {
            "pkg/__init__.py": "",
            "pkg/_helpers.py": "__all__ = ['LOCAL_EXPORT']\nLOCAL_EXPORT = 42\n",
            "pkg/consumer.py": "from ._helpers import *\n\ndef compute():\n    return LOCAL_EXPORT\n",
        },
    )
    (ws / "pkg" / "consumer.py").write_text(
        "# benign comment\nfrom ._helpers import *\n\ndef compute():\n    return LOCAL_EXPORT\n",
        encoding="utf-8",
    )
    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        rep = hl.run_compound_audit(conn, ws, pytest_targets=["pkg/consumer.py"])
    assert rep["ok"] is True, rep
    assert "pkg/consumer.py" not in rep["syntax_errors"], rep
    assert "pkg/consumer.py" not in rep.get("inspected_source_file_warnings", {}), rep


# =============================================================================
# R04 Lens 4 Regression Tests (L4-1 through L4-6)
# =============================================================================


def test_r04_l4_1_symlink_component_and_committed_deletion_guards(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """L4-1: Path-component symlink & committed-deletion guards protect sibling files in audit and turn arbitration."""
    hl = _load_symwal()
    big_src = "".join(f"ITEM_{i:03d} = {i}\n" for i in range(320))
    assert len(big_src.encode("utf-8")) >= 4500
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r04_l4_1_turn",
        {
            "pkg/__init__.py": "",
            "pkg/big.py": big_src,
            "pkg/sibling.py": "SIBLING = 'keep'\n",
            "pkg/other.py": "OTHER = 1\n",
        },
    )
    big_p = ws / "pkg" / "big.py"
    sib_p = ws / "pkg" / "sibling.py"

    # 1a. WITHOUT last_good_py in meta: replace big.py with symlink -> grep, peek, unrelated replace_span leave symlink intact!
    big_p.unlink()
    big_p.symlink_to("sibling.py")
    for argv in (
        ["--", "grep", "OTHER"],
        ["--", "peek", "pkg/other.py:1-1"],
        ["--", "replace_span", "pkg/other.py:1-1", "OTHER = 2"],
    ):
        hl.main(argv)
        out = json.loads(capsys.readouterr().out)
        assert out["ok"] is True, (argv, out)
        assert big_p.is_symlink() and os.readlink(big_p) == "sibling.py"
        assert sib_p.read_text(encoding="utf-8") == "SIBLING = 'keep'\n"

    # 1b. WITH last_good_py in meta: grep, peek, unrelated replace_span do NOT raise OSError or overwrite symlink!
    base_sha = hl._baseline_blob_sha(ws, "_swegemma_baseline", "pkg/big.py")
    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
            ("last_good_py:pkg/big.py", hl._encode_last_good_py(base_sha, big_src, encoding="utf-8")),
        )
        conn.commit()
    for argv in (
        ["--", "grep", "OTHER"],
        ["--", "peek", "pkg/other.py:1-1"],
        ["--", "replace_span", "pkg/other.py:1-1", "OTHER = 3"],
    ):
        hl.main(argv)
        out = json.loads(capsys.readouterr().out)
        assert out["ok"] is True, (argv, out)
        assert big_p.is_symlink() and os.readlink(big_p) == "sibling.py"
        assert sib_p.read_text(encoding="utf-8") == "SIBLING = 'keep'\n"

    # 2. Committed edit above _swegemma_baseline + directory symlink pkg/ -> sibling_pkg/ MUST NOT classify or overwrite!
    ws2 = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r04_l4_1_dirlink",
        {
            "pkg/__init__.py": "",
            "pkg/big.py": big_src,
            "sibling_pkg/__init__.py": "",
            "sibling_pkg/big.py": "SHORT = 'untouched'\n",
        },
    )
    (ws2 / "pkg" / "big.py").write_text(big_src + "EXTRA = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "pkg/big.py"], cwd=ws2, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "committed big edit"], cwd=ws2, check=True)
    # Replace pkg/ directory with symlink to sibling_pkg/
    (ws2 / "pkg" / "__init__.py").unlink()
    (ws2 / "pkg" / "big.py").unlink()
    (ws2 / "pkg").rmdir()
    (ws2 / "pkg").symlink_to("sibling_pkg")

    conn2, _ = hl.open_db(ws2)
    with contextlib.closing(conn2):
        rep = hl.run_compound_audit(conn2, ws2)
    assert "pkg/big.py" not in rep["modified_source_files"], rep
    assert (ws2 / "pkg").is_symlink() and os.readlink(ws2 / "pkg") == "sibling_pkg"
    assert (ws2 / "sibling_pkg" / "big.py").read_text(encoding="utf-8") == "SHORT = 'untouched'\n"
    assert hl._path_has_symlink_component(ws2.resolve(), "pkg/big.py") is True
    with pytest.raises(OSError, match="symlink"):
        hl._atomic_write_bytes_core(ws2 / "pkg" / "big.py", b"OVERWRITTEN = 1\n", root_resolved=ws2.resolve())
    assert (ws2 / "sibling_pkg" / "big.py").read_text(encoding="utf-8") == "SHORT = 'untouched'\n"


def test_r04_l4_2_template_auto_heal_requires_exclusive_brace_removal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """L4-2: Intentional template edits that also reduce `{{`/`}}` count are never reverted by BUG-SW-223."""
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r04_l4_2",
        {
            "pkg/__init__.py": "",
            "pkg/tpl.py": (
                'DATE_FMT = "{{{dt:%Y-%m-%d}}}"\n'
                'REPORT_FMT = "{{report}} {when:%Y;%m}"\n'
                "OTHER = 1\n"
            ),
        },
    )
    edited_src = (
        'DATE_FMT = "{dt:%Y-%m-%d; %H:%M}"\n'
        'REPORT_FMT = "{when:%Y;%m}"\n'
        "OTHER = 2\n"
    )
    (ws / "pkg" / "tpl.py").write_text(edited_src, encoding="utf-8")

    # 1. Real run_compound_audit passes cleanly without reverting DATE_FMT or REPORT_FMT
    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        rep = hl.run_compound_audit(conn, ws)
    assert rep["ok"] is True, rep
    assert (ws / "pkg" / "tpl.py").read_text(encoding="utf-8") == edited_src

    # 2. Even if an unescaped-brace warning fires, exclusive brace-removal guard MUST refuse auto-restore!
    with monkeypatch.context() as mp:
        mp.setattr(
            hl,
            "check_newly_introduced_undefined_names",
            lambda *_a, **_kw: [
                "Line 1: String template 'DATE_FMT' has unescaped '{' or '}' braces breaking .format()!",
                "Line 2: String template 'REPORT_FMT' has unescaped '{' or '}' braces breaking .format()!",
            ],
        )
        conn2, _ = hl.open_db(ws)
        with contextlib.closing(conn2):
            hl.run_compound_audit(conn2, ws)
    assert (ws / "pkg" / "tpl.py").read_text(encoding="utf-8") == edited_src


def test_r04_l4_3_early_accidental_deletion_recovery_refuses_unrelated_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """L4-3: Early `<50%` truncation recovery refuses auto-restore when working copy has reordered/unrelated edits."""
    hl = _load_symwal()
    filler = "".join(f"X{i} = {i}\n" for i in range(96))
    base_src = f"A = 1\nB = 2\nMODE = 1\nMODE = 2\n{filler}"
    assert len(base_src.splitlines()) >= 100
    assert len(base_src.encode("utf-8")) < 4000  # below CB-13 4000-byte Branch 1 threshold
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r04_l4_3",
        {
            "pkg/__init__.py": "",
            "pkg/mod.py": base_src,
            "pkg/caller.py": "from pkg.mod import A, B\nTOTAL = A + B\n",
        },
    )
    edited_truncated = "MODE = 2\nMODE = 1\n"
    (ws / "pkg" / "mod.py").write_text(edited_truncated, encoding="utf-8")

    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        rep = hl.run_compound_audit(conn, ws)
    assert rep["ok"] is False, rep
    err_msg = rep["syntax_errors"].get("pkg/mod.py", "")
    assert "AccidentalDeletionError" in err_msg, err_msg
    assert "RECOVERY_REFUSED" in err_msg, err_msg
    assert (ws / "pkg" / "mod.py").read_text(encoding="utf-8") == edited_truncated


def test_r04_l4_4_positional_raw_payload_guard_after_leading_cli_options(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """L4-4: Leading CLI options before positional `edit_file` still activate raw-payload guard & verbatim extraction."""
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r04_l4_4",
        {
            "pkg/__init__.py": "",
            "pkg/flags.txt": "--action=write_file\n",
            "pkg/ind.py": 'def f():\n    x = "old"\n    return x\n',
        },
    )

    hl.main(["--note", "review", "edit_file", "pkg/flags.txt", "--action=write_file", "changed"])
    r1 = json.loads(capsys.readouterr().out)
    assert r1["ok"] is True, r1
    assert "bytes_written" not in r1
    assert not (ws / "edit_file").exists()
    assert (ws / "pkg" / "flags.txt").read_text(encoding="utf-8") == "changed\n"

    # Also verify verbatim indentation & quotes preserved when leading option precedes positional edit_file
    hl.main(["--note", "review", "edit_file", "pkg/ind.py", '    x = "old"', '    x = "new"'])
    r2 = json.loads(capsys.readouterr().out)
    assert r2["ok"] is True, r2
    assert '    x = "new"\n' in (ws / "pkg" / "ind.py").read_text(encoding="utf-8")


def test_r04_l4_5_ack_snapshot_verifies_every_failing_pytest_node(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """L4-5: `--ack-snapshot` refuses mixed HTML snapshot + non-snapshot assertion failures, while allowing pure snapshot failure."""
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r04_l4_5",
        {
            "pkg/__init__.py": "",
            "pkg/mix.py": 'HTML = "<html><body>old</body></html>"\nVAL = 1\n',
            "tests/test_mix.py": (
                "from pkg.mix import HTML, VAL\n"
                "def test_html():\n"
                "    assert HTML == '<html><body>old</body></html>'\n"
                "def test_val():\n"
                "    assert VAL == 1\n"
            ),
        },
    )
    # 1. Both HTML snapshot AND unrelated numeric assertion fail -> --ack-snapshot MUST stay ok=False!
    (ws / "pkg" / "mix.py").write_text('HTML = "<html><body>new</body></html>"\nVAL = 99\n', encoding="utf-8")
    hl.main(["--", "audit", "tests/test_mix.py", "--ack-snapshot"])
    mixed_out = json.loads(capsys.readouterr().out)
    assert mixed_out["ok"] is False, mixed_out
    assert mixed_out["verdict"] != "READY_TO_SUBMIT", mixed_out
    assert not mixed_out.get("pytest_result", {}).get("acknowledged_pre_pr_snapshot_drift"), mixed_out

    # 2. Only HTML snapshot test fails (VAL restored) -> --ack-snapshot unlocks READY_TO_SUBMIT!
    (ws / "pkg" / "mix.py").write_text('HTML = "<html><body>new</body></html>"\nVAL = 1\n', encoding="utf-8")
    hl.main(["--", "audit", "tests/test_mix.py", "--ack-snapshot"])
    pure_out = json.loads(capsys.readouterr().out)
    assert pure_out["ok"] is True, pure_out
    assert pure_out["verdict"] == "READY_TO_SUBMIT", pure_out
    assert pure_out.get("pytest_result", {}).get("acknowledged_pre_pr_snapshot_drift") is True, pure_out


def test_r04_l4_6_injective_surr_prefix_and_replace_span_non_utf8_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """L4-6: `__symwal_surr__/` injective encoding matches symwal.text and replace_span accepts both encoded and raw non-UTF-8 paths."""
    hl = _load_symwal()
    from symwal.text import decode_sqlite_safe_text, sqlite_safe_text

    raw_surr = os.fsdecode(b"pkg/mod_\xff.py")
    enc_surr = hl._sqlite_safe_text(raw_surr)
    assert enc_surr == "__symwal_surr__/pkg/mod_%FF.py"
    assert enc_surr == sqlite_safe_text(raw_surr)
    assert hl._decode_sqlite_safe_text(enc_surr) == raw_surr
    assert hl._decode_sqlite_safe_text(enc_surr) == decode_sqlite_safe_text(enc_surr)

    lit_pref = "__symwal_surr__/literal.py"
    enc_lit = hl._sqlite_safe_text(lit_pref)
    assert enc_lit == sqlite_safe_text(lit_pref)
    assert hl._decode_sqlite_safe_text(enc_lit) == lit_pref

    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r04_l4_6",
        {"pkg/__init__.py": "", "pkg/clean.py": "OK = 1\n"},
    )
    raw_file = ws / "pkg" / os.fsdecode(b"mod_\xff.py")
    try:
        raw_file.write_bytes(b"VAL = 1\nOTHER = 10\n")
    except OSError:
        pytest.skip("Filesystem does not permit non-UTF-8 filenames")
    subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "add non-utf8 mod"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "-f", "_swegemma_baseline"], cwd=ws, check=True)

    # 1. replace_span with encoded `__symwal_surr__/pkg/mod_%FF.py:1-1`
    hl.main(["--", "replace_span", "__symwal_surr__/pkg/mod_%FF.py:1-1", "VAL = 2"])
    r_enc = json.loads(capsys.readouterr().out)
    assert r_enc["ok"] is True, r_enc
    assert r_enc["filepath"] == "__symwal_surr__/pkg/mod_%FF.py"
    json.dumps(r_enc).encode("utf-8")
    assert raw_file.read_bytes() == b"VAL = 2\nOTHER = 10\n"

    # 2. replace_span with raw os.fsdecode(b"pkg/mod_\xff.py") + ":1-1"
    hl.main(["--", "replace_span", f"{raw_surr}:1-1", "VAL = 3"])
    r_raw = json.loads(capsys.readouterr().out)
    assert r_raw["ok"] is True, r_raw
    assert r_raw["filepath"] == "__symwal_surr__/pkg/mod_%FF.py"
    json.dumps(r_raw).encode("utf-8")
    assert raw_file.read_bytes() == b"VAL = 3\nOTHER = 10\n"


# =============================================================================
# R05 Lens 4 Regression Tests (L4-1 through L4-3)
# =============================================================================


def test_r05_l4_1_ack_snapshot_verifies_reverted_tests_and_full_pytest_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """L4-1: `--ack-snapshot` verifies every failing node (even in auto-reverted test files) against full pytest output."""
    hl = _load_symwal()

    # 1. Mixed HTML + numeric assertion in an auto-reverted test file stays ok=False with --ack-snapshot
    ws1 = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r05_l4_1_mix",
        {
            "pkg/__init__.py": "",
            "pkg/mix.py": 'HTML = "<html><body>old</body></html>"\nVAL = 1\n',
            "tests/test_mix.py": (
                "from pkg.mix import HTML, VAL\n"
                "def test_html():\n"
                "    assert HTML == '<html><body>old</body></html>'\n"
                "def test_val():\n"
                "    assert VAL == 1\n"
            ),
        },
    )
    (ws1 / "pkg" / "mix.py").write_text('HTML = "<html><body>new</body></html>"\nVAL = 99\n', encoding="utf-8")
    (ws1 / "tests" / "test_mix.py").write_text(
        "def test_html():\n    assert True\ndef test_val():\n    assert True\n",
        encoding="utf-8",
    )
    hl.main(["--", "audit", "tests/test_mix.py", "--ack-snapshot"])
    rev_mix = json.loads(capsys.readouterr().out)
    assert "tests/test_mix.py" in rev_mix.get("auto_reverted_test_edits", []), rev_mix
    assert rev_mix["ok"] is False, rev_mix
    assert rev_mix["verdict"] != "READY_TO_SUBMIT", rev_mix
    assert not rev_mix.get("pytest_result", {}).get("acknowledged_pre_pr_snapshot_drift"), rev_mix

    # 2. Auto-reverted test file with 1 preexisting fail + 3 HTML regressions + 1 TypeError regression
    #    (where test_4_crash is omitted from the 3-node pt_tail_chk) stays ok=False with --ack-snapshot!
    ws2 = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r05_l4_1_crash",
        {
            "pkg/__init__.py": "",
            "pkg/render.py": (
                'H1 = "<html><body>a1</body></html>"\n'
                'H2 = "<html><body>a2</body></html>"\n'
                'H3 = "<html><body>a3</body></html>"\n'
                "def render_item():\n"
                '    return "<html><body>ok</body></html>"\n'
            ),
            "tests/test_crash.py": (
                "from pkg.render import H1, H2, H3, render_item\n"
                "def test_0_pre():\n"
                "    assert '<html>pre</html>' == '<html>baseline_broken</html>'\n"
                "def test_1_html():\n"
                "    assert H1 == '<html><body>a1</body></html>'\n"
                "def test_2_html():\n"
                "    assert H2 == '<html><body>a2</body></html>'\n"
                "def test_3_html():\n"
                "    assert H3 == '<html><body>a3</body></html>'\n"
                "def test_4_crash():\n"
                "    assert render_item() == '<html><body>ok</body></html>'\n"
            ),
        },
    )
    (ws2 / "pkg" / "render.py").write_text(
        'H1 = "<html><body>b1</body></html>"\n'
        'H2 = "<html><body>b2</body></html>"\n'
        'H3 = "<html><body>b3</body></html>"\n'
        "def render_item():\n"
        '    return "<html>" + 1\n',
        encoding="utf-8",
    )
    (ws2 / "tests" / "test_crash.py").write_text("def test_0_pre():\n    assert True\n", encoding="utf-8")
    hl.main(["--", "audit", "tests/test_crash.py", "--ack-snapshot"])
    rev_crash = json.loads(capsys.readouterr().out)
    assert "tests/test_crash.py" in rev_crash.get("auto_reverted_test_edits", []), rev_crash
    assert "TypeError:" not in rev_crash.get("pytest_result", {}).get("tail", ""), rev_crash
    assert rev_crash["ok"] is False, rev_crash
    assert rev_crash["verdict"] != "READY_TO_SUBMIT", rev_crash
    assert not rev_crash.get("pytest_result", {}).get("acknowledged_pre_pr_snapshot_drift"), rev_crash


def test_r05_l4_2_template_auto_heal_skips_same_line_sibling_statements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """L4-2: BUG-SW-223 template recovery must not overwrite unrelated same-line statements."""
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r05_l4_2",
        {
            "pkg/__init__.py": "",
            "pkg/inline_tpl.py": 'SVG_FMT = "body {{ color: red; }} {title}"; OTHER = 1\n',
        },
    )
    edited_src = 'SVG_FMT = "body { color: red; } {title}"; OTHER = 2\n'
    (ws / "pkg" / "inline_tpl.py").write_text(edited_src, encoding="utf-8")

    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        rep = hl.run_compound_audit(conn, ws)

    assert (ws / "pkg" / "inline_tpl.py").read_text(encoding="utf-8") == edited_src
    assert rep["ok"] is False, rep
    warns = rep["missing_import_warnings"].get("pkg/inline_tpl.py", [])
    assert any("unescaped '{' or '}' braces" in w for w in warns), rep


def test_r05_l4_3_canonical_surr_prefix_resolution_and_response_serialization(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """L4-3: Canonical `_SURR_PREFIX` resolution never redirects literal prefixed files and all 3 editors serialize `_sqlite_safe_text(rel)`."""
    hl = _load_symwal()
    from symwal.text import is_canonical_sqlite_safe_path

    for sample, expected in (
        ("pkg/a.txt", False),
        ("__symwal_surr__/pkg/a.txt", False),
        ("__symwal_surr__/__symwal_surr__/pkg/a.txt", True),
        ("__symwal_surr__/pkg/mod_%FF.py", True),
        ("__symwal_surr__/pkg/mod_%ff.py", False),
    ):
        assert hl._is_canonical_sqlite_safe_path(sample) is expected, sample
        assert hl._is_canonical_sqlite_safe_path(sample) is is_canonical_sqlite_safe_path(sample), sample

    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r05_l4_3",
        {
            "pkg/__init__.py": "",
            "pkg/a.txt": "real_a\n",
            "__symwal_surr__/pkg/a.txt": "prefixed_a\n",
            "__symwal_surr__/pkg/missing_%FF.txt": "literal_only\n",
        },
    )
    real_p = ws / "pkg" / "a.txt"
    pref_p = ws / "__symwal_surr__" / "pkg" / "a.txt"
    canon_key = "__symwal_surr__/__symwal_surr__/pkg/a.txt"

    # 1. replace_span via canonical key returns canonical key, and reusing it edits prefixed_a (never pkg/a.txt)
    hl.main(["--", "replace_span", f"{canon_key}:1-1", "sp_1"])
    r1 = json.loads(capsys.readouterr().out)
    assert r1["ok"] is True, r1
    assert r1["filepath"] == canon_key
    assert pref_p.read_text(encoding="utf-8") == "sp_1\n"
    assert real_p.read_text(encoding="utf-8") == "real_a\n"

    hl.main(["--", "replace_span", f"{r1['filepath']}:1-1", "sp_2"])
    r2 = json.loads(capsys.readouterr().out)
    assert r2["ok"] is True, r2
    assert r2["filepath"] == canon_key
    assert pref_p.read_text(encoding="utf-8") == "sp_2\n"
    assert real_p.read_text(encoding="utf-8") == "real_a\n"

    # 2. replace_span via literal `__symwal_surr__/pkg/a.txt:1-1` ALSO edits prefixed_a (never pkg/a.txt)
    hl.main(["--", "replace_span", "__symwal_surr__/pkg/a.txt:1-1", "sp_lit"])
    r_lit = json.loads(capsys.readouterr().out)
    assert r_lit["ok"] is True, r_lit
    assert r_lit["filepath"] == canon_key
    assert pref_p.read_text(encoding="utf-8") == "sp_lit\n"
    assert real_p.read_text(encoding="utf-8") == "real_a\n"

    # 3. edit_file round-trip with returned canonical key and literal prefixed path
    hl.main(["--", "edit_file", r_lit["filepath"], "sp_lit", "ef_1"])
    r_ef1 = json.loads(capsys.readouterr().out)
    assert r_ef1["ok"] is True, r_ef1
    assert r_ef1["filepath"] == canon_key
    assert pref_p.read_text(encoding="utf-8") == "ef_1\n"
    assert real_p.read_text(encoding="utf-8") == "real_a\n"

    hl.main(["--", "edit_file", "__symwal_surr__/pkg/a.txt", "ef_1", "ef_lit"])
    r_ef2 = json.loads(capsys.readouterr().out)
    assert r_ef2["ok"] is True, r_ef2
    assert r_ef2["filepath"] == canon_key
    assert pref_p.read_text(encoding="utf-8") == "ef_lit\n"
    assert real_p.read_text(encoding="utf-8") == "real_a\n"

    # 4. write_file round-trip with returned canonical key and literal prefixed path
    hl.main(["--", "write_file", r_ef2["filepath"], "wf_1\n"])
    r_wf1 = json.loads(capsys.readouterr().out)
    assert r_wf1["ok"] is True, r_wf1
    assert r_wf1["filepath"] == canon_key
    assert pref_p.read_text(encoding="utf-8") == "wf_1\n"
    assert real_p.read_text(encoding="utf-8") == "real_a\n"

    hl.main(["--", "write_file", "__symwal_surr__/pkg/a.txt", "wf_lit\n"])
    r_wf2 = json.loads(capsys.readouterr().out)
    assert r_wf2["ok"] is True, r_wf2
    assert r_wf2["filepath"] == canon_key
    assert pref_p.read_text(encoding="utf-8") == "wf_lit\n"
    assert real_p.read_text(encoding="utf-8") == "real_a\n"

    # 5. Canonical key whose decoded surrogate target is missing MUST NOT fall back to literal file
    hl.main(["--", "edit_file", "__symwal_surr__/pkg/missing_%FF.txt", "literal_only", "hijacked"])
    r_miss = json.loads(capsys.readouterr().out)
    assert r_miss["ok"] is False, r_miss
    assert (ws / "__symwal_surr__" / "pkg" / "missing_%FF.txt").read_text(encoding="utf-8") == "literal_only\n"


# =============================================================================
# R06 Lens 4 Regression Tests (L4-1 through L4-3)
# =============================================================================


def test_r06_l4_1_canonical_surr_workspace_no_redirect_and_trailing_space_preserved(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """L4-1: Canonical `__symwal_surr__/` paths never strip `workspace/` or trailing spaces."""
    hl = _load_symwal()
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r06_l4_1",
        {"pkg/__init__.py": ""},
    )
    pkg_a_txt = ws / "pkg" / os.fsdecode(b"a_\xff.txt")
    pkg_a_bare = ws / "pkg" / os.fsdecode(b"a_\xff")
    pkg_a_space = ws / "pkg" / os.fsdecode(b"a_\xff ")
    try:
        pkg_a_txt.write_bytes(b"real_pkg_txt\n")
        pkg_a_bare.write_bytes(b"bare_target\n")
        pkg_a_space.write_bytes(b"trailing_space_target\n")
    except OSError:
        pytest.skip("Filesystem does not permit non-UTF-8 filenames")
    subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "add non-utf8 files"], cwd=ws, check=True)
    subprocess.run(["git", "tag", "-f", "_swegemma_baseline"], cwd=ws, check=True)

    # 1. `__symwal_surr__/workspace/pkg/a_%FF.txt` MUST NOT redirect to `pkg/a_\xff.txt`
    hl.main(["--", "edit_file", "__symwal_surr__/workspace/pkg/a_%FF.txt", "real_pkg_txt", "hijacked"])
    r_edit_ws = json.loads(capsys.readouterr().out)
    assert r_edit_ws["ok"] is False, r_edit_ws
    assert pkg_a_txt.read_bytes() == b"real_pkg_txt\n"

    hl.main(["--", "replace_span", "__symwal_surr__/workspace/pkg/a_%FF.txt:1-1", "hijacked"])
    r_sp_ws = json.loads(capsys.readouterr().out)
    assert r_sp_ws["ok"] is False, r_sp_ws
    assert pkg_a_txt.read_bytes() == b"real_pkg_txt\n"

    hl.main(["--", "write_file", "__symwal_surr__/workspace/pkg/a_%FF.txt", "ws_scoped\n"])
    r_wf_ws = json.loads(capsys.readouterr().out)
    assert r_wf_ws["ok"] is True, r_wf_ws
    assert r_wf_ws["filepath"] == "__symwal_surr__/workspace/pkg/a_%FF.txt"
    assert pkg_a_txt.read_bytes() == b"real_pkg_txt\n"
    assert (ws / "workspace" / "pkg" / os.fsdecode(b"a_\xff.txt")).read_bytes() == b"ws_scoped\n"

    # 2. Canonical trailing-space key `__symwal_surr__/pkg/a_%FF ` edits exact trailing-space file, never `pkg/a_\xff`
    trail_key = "__symwal_surr__/pkg/a_%FF "
    hl.main(["--", "edit_file", trail_key, "trailing_space_target", "edited_space_1"])
    r_ts1 = json.loads(capsys.readouterr().out)
    assert r_ts1["ok"] is True, r_ts1
    assert r_ts1["filepath"] == trail_key
    assert pkg_a_space.read_bytes() == b"edited_space_1\n"
    assert pkg_a_bare.read_bytes() == b"bare_target\n"

    hl.main(["--", "replace_span", f"{trail_key}:1-1", "edited_space_2"])
    r_ts2 = json.loads(capsys.readouterr().out)
    assert r_ts2["ok"] is True, r_ts2
    assert r_ts2["filepath"] == trail_key
    assert pkg_a_space.read_bytes() == b"edited_space_2\n"
    assert pkg_a_bare.read_bytes() == b"bare_target\n"

    hl.main(["--", "write_file", trail_key, "edited_space_3\n"])
    r_ts3 = json.loads(capsys.readouterr().out)
    assert r_ts3["ok"] is True, r_ts3
    assert r_ts3["filepath"] == trail_key
    assert pkg_a_space.read_bytes() == b"edited_space_3\n"
    assert pkg_a_bare.read_bytes() == b"bare_target\n"


def test_r06_l4_2_template_auto_heal_skips_standalone_cr_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """L4-2: BUG-SW-223 template auto-heal must skip files with standalone CR so sibling edits are never clobbered."""
    hl = _load_symwal()
    base_bytes = b'SVG_FMT = "body {{ color: red; }} {title}"\rOTHER = 1\n'
    edited_bytes = b'SVG_FMT = "body { color: red; } {title}"\rOTHER = 2\n'
    ws = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r06_l4_2",
        {
            "pkg/__init__.py": "",
            "pkg/cr_tpl.py": base_bytes,
        },
    )
    (ws / "pkg" / "cr_tpl.py").write_bytes(edited_bytes)

    conn, _ = hl.open_db(ws)
    with contextlib.closing(conn):
        rep = hl.run_compound_audit(conn, ws)

    assert (ws / "pkg" / "cr_tpl.py").read_bytes() == edited_bytes
    assert rep["ok"] is False, rep
    warns = rep["missing_import_warnings"].get("pkg/cr_tpl.py", [])
    assert any("unescaped '{' or '}' braces" in w for w in warns), rep


def test_r06_l4_3_ack_snapshot_rejects_passing_html_context_and_unlisted_exceptions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """L4-3: `--ack-snapshot` requires markup on failure-evidence lines, positive AssertionError proof, and zero non-AssertionError exceptions."""
    hl = _load_symwal()

    # (a) Passing `assert HTML == "<html>..."` above failing `assert VAL == 1` with `VAL = 99`
    #     must stay ok=False and MUST NOT advertise `--ack-snapshot`!
    ws_ctx = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r06_l4_3_ctx",
        {
            "pkg/__init__.py": "",
            "pkg/view.py": 'HTML = "<html><body>ok</body></html>"\nVAL = 1\n',
            "tests/test_view.py": (
                "from pkg.view import HTML, VAL\n"
                "def test_view():\n"
                '    assert HTML == "<html><body>ok</body></html>"\n'
                "    assert VAL == 1\n"
            ),
        },
    )
    (ws_ctx / "pkg" / "view.py").write_text('HTML = "<html><body>ok</body></html>"\nVAL = 99\n', encoding="utf-8")

    hl.main(["--", "audit", "tests/test_view.py"])
    ctx_no_ack = json.loads(capsys.readouterr().out)
    assert ctx_no_ack["ok"] is False, ctx_no_ack
    assert "--ack-snapshot" not in json.dumps(ctx_no_ack), ctx_no_ack

    hl.main(["--", "audit", "tests/test_view.py", "--ack-snapshot"])
    ctx_ack = json.loads(capsys.readouterr().out)
    assert ctx_ack["ok"] is False, ctx_ack
    assert ctx_ack["verdict"] != "READY_TO_SUBMIT", ctx_ack
    assert not ctx_ack.get("pytest_result", {}).get("acknowledged_pre_pr_snapshot_drift"), ctx_ack
    assert "--ack-snapshot" not in json.dumps(ctx_ack), ctx_ack

    # (b) `FileNotFoundError` raised inside `assert Path("missing").read_text() == "<html></html>"` stays ok=False
    ws_fnf = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r06_l4_3_fnf",
        {
            "pkg/__init__.py": "",
            "pkg/loader.py": 'TARGET = "present.html"\n',
            "present.html": "<html></html>",
            "tests/test_loader.py": (
                "from pathlib import Path\n"
                "from pkg.loader import TARGET\n"
                "def test_load():\n"
                '    assert Path(TARGET).read_text() == "<html></html>"\n'
            ),
        },
    )
    (ws_fnf / "pkg" / "loader.py").write_text('TARGET = "missing"\n', encoding="utf-8")

    hl.main(["--", "audit", "tests/test_loader.py", "--ack-snapshot"])
    fnf_ack = json.loads(capsys.readouterr().out)
    assert fnf_ack["ok"] is False, fnf_ack
    assert fnf_ack["verdict"] != "READY_TO_SUBMIT", fnf_ack
    assert not fnf_ack.get("pytest_result", {}).get("acknowledged_pre_pr_snapshot_drift"), fnf_ack
    assert "--ack-snapshot" not in json.dumps(fnf_ack), fnf_ack

    # (c) Genuine HTML assertion failure still unlocks `READY_TO_SUBMIT` on `--ack-snapshot`
    monkeypatch.chdir(ws_ctx)
    tmp_ctx = tmp_path / "tmp_repo_r06_l4_3_ctx"
    monkeypatch.setenv("TMPDIR", str(tmp_ctx))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_ctx))
    (ws_ctx / "pkg" / "view.py").write_text('HTML = "<html><body>updated</body></html>"\nVAL = 1\n', encoding="utf-8")
    hl.main(["--", "audit", "tests/test_view.py", "--ack-snapshot"])
    good_ack = json.loads(capsys.readouterr().out)
    assert good_ack["ok"] is True, good_ack
    assert good_ack["verdict"] == "READY_TO_SUBMIT", good_ack
    assert good_ack.get("pytest_result", {}).get("acknowledged_pre_pr_snapshot_drift") is True, good_ack


# =============================================================================
# R07 Lens 4 Regression Tests (L4-1)
# =============================================================================


def test_r07_l4_1_ack_snapshot_fails_closed_on_empty_nodes_param_markup_id_and_stopiteration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """L4-1: `--ack-snapshot` fails closed when failing nodes are empty, ignores markup in param node IDs, and rejects non-suffix exceptions like StopIteration."""
    hl = _load_symwal()

    # (a) `pytest.ini` with `addopts = -rN` suppresses summary lines -> `all_fail_nodes` is empty
    #     Passing HTML assert above failing `assert VAL == 1` (`VAL = 99`) must stay ok=False on `--ack-snapshot`
    #     even when `confirmed_baseline_regression` is False (e.g. non-py tracked file also modified).
    ws_empty = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r07_l4_1_empty_nodes",
        {
            "pytest.ini": "[pytest]\naddopts = -rN\n",
            "pkg/__init__.py": "",
            "pkg/view.py": 'HTML = "<html><body>ok</body></html>"\nVAL = 1\n',
            "pkg/data.txt": "v1\n",
            "tests/test_view.py": (
                "from pkg.view import HTML, VAL\n"
                "def test_view():\n"
                '    assert HTML == "<html><body>ok</body></html>"\n'
                "    assert VAL == 1\n"
            ),
        },
    )
    (ws_empty / "pkg" / "view.py").write_text('HTML = "<html><body>ok</body></html>"\nVAL = 99\n', encoding="utf-8")
    (ws_empty / "pkg" / "data.txt").write_text("v2\n", encoding="utf-8")

    hl.main(["--", "audit", "tests/test_view.py", "--ack-snapshot"])
    empty_ack = json.loads(capsys.readouterr().out)
    assert empty_ack["ok"] is False, empty_ack
    assert empty_ack["verdict"] != "READY_TO_SUBMIT", empty_ack
    assert not empty_ack.get("pytest_result", {}).get("acknowledged_pre_pr_snapshot_drift"), empty_ack
    assert not empty_ack.get("pytest_result", {}).get("confirmed_baseline_regression"), empty_ack
    assert not empty_ack.get("pytest_result", {}).get("failing_nodes"), empty_ack
    assert "--ack-snapshot" not in json.dumps(empty_ack), empty_ack

    # (b) Parameterized node ID containing markup (`test_val[<html>]`) with numeric failure `assert VAL == 1`
    #     must stay ok=False on `--ack-snapshot` and MUST NOT advertise `--ack-snapshot`.
    ws_param = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r07_l4_1_param_id",
        {
            "pkg/__init__.py": "",
            "pkg/val.py": "VAL = 1\n",
            "tests/test_param.py": (
                "import pytest\n"
                "from pkg.val import VAL\n"
                '@pytest.mark.parametrize("tag", ["<html>"])\n'
                "def test_val(tag):\n"
                "    assert VAL == 1\n"
            ),
        },
    )
    (ws_param / "pkg" / "val.py").write_text("VAL = 99\n", encoding="utf-8")

    hl.main(["--", "audit", "tests/test_param.py"])
    param_no_ack = json.loads(capsys.readouterr().out)
    assert param_no_ack["ok"] is False, param_no_ack
    assert "--ack-snapshot" not in json.dumps(param_no_ack), param_no_ack

    hl.main(["--", "audit", "tests/test_param.py", "--ack-snapshot"])
    param_ack = json.loads(capsys.readouterr().out)
    assert param_ack["ok"] is False, param_ack
    assert param_ack["verdict"] != "READY_TO_SUBMIT", param_ack
    assert not param_ack.get("pytest_result", {}).get("acknowledged_pre_pr_snapshot_drift"), param_ack
    assert "--ack-snapshot" not in json.dumps(param_ack), param_ack

    # (c) Chained `StopIteration` before `AssertionError("<html> fallback failed")` stays ok=False on `--ack-snapshot`.
    ws_stop = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r07_l4_1_stopiter",
        {
            "pkg/__init__.py": "",
            "pkg/iter_mod.py": "ITEMS = [1]\n",
            "tests/test_stop.py": (
                "from pkg.iter_mod import ITEMS\n"
                "def test_chain():\n"
                "    try:\n"
                "        next(iter(ITEMS))\n"
                "    except StopIteration:\n"
                '        raise AssertionError("<html> fallback failed")\n'
            ),
        },
    )
    (ws_stop / "pkg" / "iter_mod.py").write_text("ITEMS = []\n", encoding="utf-8")

    hl.main(["--", "audit", "tests/test_stop.py", "--ack-snapshot"])
    stop_ack = json.loads(capsys.readouterr().out)
    assert stop_ack["ok"] is False, stop_ack
    assert stop_ack["verdict"] != "READY_TO_SUBMIT", stop_ack
    assert not stop_ack.get("pytest_result", {}).get("acknowledged_pre_pr_snapshot_drift"), stop_ack
    assert "--ack-snapshot" not in json.dumps(stop_ack), stop_ack

    # (d) Genuine HTML snapshot assertion failure (normal pytest run) still unlocks `READY_TO_SUBMIT` on `--ack-snapshot`.
    ws_good = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r07_l4_1_good_snap",
        {
            "pkg/__init__.py": "",
            "pkg/snap.py": 'HTML = "<html><body>old</body></html>"\n',
            "tests/test_snap.py": (
                "from pkg.snap import HTML\n"
                "def test_snap():\n"
                '    assert HTML == "<html><body>old</body></html>"\n'
            ),
        },
    )
    (ws_good / "pkg" / "snap.py").write_text('HTML = "<html><body>new</body></html>"\n', encoding="utf-8")

    hl.main(["--", "audit", "tests/test_snap.py", "--ack-snapshot"])
    good_ack = json.loads(capsys.readouterr().out)
    assert good_ack["ok"] is True, good_ack
    assert good_ack["verdict"] == "READY_TO_SUBMIT", good_ack
    assert good_ack.get("pytest_result", {}).get("acknowledged_pre_pr_snapshot_drift") is True, good_ack


# =============================================================================
# R08 Lens 4 Regression Tests (L4-1)
# =============================================================================


def test_r08_l4_1_ack_snapshot_allows_multiline_html_ndiff_and_rejects_private_chained_exc(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """L4-1: `--ack-snapshot` allows multiline HTML ndiff context & multiline AssertionError messages, and rejects private chained exceptions."""
    hl = _load_symwal()

    # (a) Multiline HTML snapshot diff containing `Welcome` and `Title: My Page` as unchanged `ndiff` context lines
    #     -> `--ack-snapshot` returns ok=True, verdict="READY_TO_SUBMIT", acknowledged_pre_pr_snapshot_drift=True.
    old_html = "<html>\nWelcome\nTitle: My Page\n<body>old</body>\n</html>\n"
    new_html = "<html>\nWelcome\nTitle: My Page\n<body>new</body>\n</html>\n"
    ws_ndiff = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r08_l4_1_ndiff",
        {
            "pkg/__init__.py": "",
            "pkg/page.py": f"HTML = {old_html!r}\n",
            "tests/test_page.py": (
                "from pkg.page import HTML\n"
                f"EXPECTED = {old_html!r}\n"
                "def test_page_snapshot():\n"
                "    assert HTML == EXPECTED\n"
            ),
        },
    )
    (ws_ndiff / "pkg" / "page.py").write_text(f"HTML = {new_html!r}\n", encoding="utf-8")

    hl.main(["--", "audit", "tests/test_page.py", "--ack-snapshot"])
    ndiff_ack = json.loads(capsys.readouterr().out)
    assert ndiff_ack["ok"] is True, ndiff_ack
    assert ndiff_ack["verdict"] == "READY_TO_SUBMIT", ndiff_ack
    assert ndiff_ack.get("pytest_result", {}).get("acknowledged_pre_pr_snapshot_drift") is True, ndiff_ack
    ndiff_tail = str(ndiff_ack.get("pytest_result", {}).get("tail") or "")
    assert "Welcome" in ndiff_tail and "Title: My Page" in ndiff_tail, ndiff_ack

    # (b) Multiline `AssertionError` message (`"Snapshot mismatch\nExpected:\n<html><body>old</body></html>"`)
    #     -> `--ack-snapshot` returns ok=True, verdict="READY_TO_SUBMIT".
    ws_multi_msg = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r08_l4_1_multi_msg",
        {
            "pkg/__init__.py": "",
            "pkg/render.py": 'BODY = "old"\n',
            "tests/test_render.py": (
                "from pkg.render import BODY\n"
                "def test_render_snapshot():\n"
                '    if BODY != "old":\n'
                '        raise AssertionError("Snapshot mismatch\\nExpected:\\n<html><body>old</body></html>")\n'
            ),
        },
    )
    (ws_multi_msg / "pkg" / "render.py").write_text('BODY = "new"\n', encoding="utf-8")

    hl.main(["--", "audit", "tests/test_render.py", "--ack-snapshot"])
    multi_ack = json.loads(capsys.readouterr().out)
    assert multi_ack["ok"] is True, multi_ack
    assert multi_ack["verdict"] == "READY_TO_SUBMIT", multi_ack
    assert multi_ack.get("pytest_result", {}).get("acknowledged_pre_pr_snapshot_drift") is True, multi_ack

    # (c) Chained private exception `class _ParseError(Exception): pass` raised before
    #     `AssertionError("<html> fallback failed")` -> `--ack-snapshot` stays ok=False and MUST NOT advertise `--ack-snapshot`.
    ws_priv = _setup_workspace(
        tmp_path,
        monkeypatch,
        "repo_r08_l4_1_priv_exc",
        {
            "pkg/__init__.py": "",
            "pkg/parser.py": "RAW = 'ok'\n",
            "tests/test_parser.py": (
                "from pkg.parser import RAW\n"
                "class _ParseError(Exception):\n"
                "    pass\n"
                "def test_parse_chain():\n"
                "    try:\n"
                "        if RAW != 'ok':\n"
                "            raise _ParseError('bad token')\n"
                "    except _ParseError:\n"
                '        raise AssertionError("<html> fallback failed")\n'
            ),
        },
    )
    (ws_priv / "pkg" / "parser.py").write_text("RAW = 'broken'\n", encoding="utf-8")

    hl.main(["--", "audit", "tests/test_parser.py"])
    priv_no_ack = json.loads(capsys.readouterr().out)
    assert priv_no_ack["ok"] is False, priv_no_ack
    assert "--ack-snapshot" not in json.dumps(priv_no_ack), priv_no_ack

    hl.main(["--", "audit", "tests/test_parser.py", "--ack-snapshot"])
    priv_ack = json.loads(capsys.readouterr().out)
    assert priv_ack["ok"] is False, priv_ack
    assert priv_ack["verdict"] != "READY_TO_SUBMIT", priv_ack
    assert not priv_ack.get("pytest_result", {}).get("acknowledged_pre_pr_snapshot_drift"), priv_ack
    assert "--ack-snapshot" not in json.dumps(priv_ack), priv_ack
