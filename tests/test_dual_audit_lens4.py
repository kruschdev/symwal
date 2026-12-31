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

    # Verify SQLite conn.in_transaction is False whenever import-probe or pytest subprocesses run
    hl = _load_symwal()
    (ws / "pkg" / "app.py").write_text("def compute(x: int) -> int:\n    return x + 1\n# ok\n", encoding="utf-8")
    conn, _ = hl.open_db(ws)
    real_run = subprocess.run
    observed_tx_states: list[bool] = []

    def _spy_run(cmd, *a, **kw):
        if isinstance(cmd, list) and cmd and cmd[0] == sys.executable:
            observed_tx_states.append(conn.in_transaction)
        return real_run(cmd, *a, **kw)

    monkeypatch.setattr(subprocess, "run", _spy_run)
    with contextlib.closing(conn):
        rep = hl.run_compound_audit(conn, ws, pytest_targets=["tests/test_app.py"])
    assert rep["ok"] is True
    assert observed_tx_states, "expected python/pytest subprocess calls"
    assert all(st is False for st in observed_tx_states), f"open SQLite tx during subprocess: {observed_tx_states}"
