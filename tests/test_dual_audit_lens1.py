"""Regression tests for R01 Dual-Family Audit Lens 1 P0/P1 fixes."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import subprocess
import types
from pathlib import Path

import pytest

from symwal.config import _baseline_ref, _run_git, sanitize_model_slug, workspace_hash
from symwal.db import _ensure_memories_table, _ensure_skill_cards_seeded, open_db
from symwal.graph import ast_cache
from symwal.graph import bundle as bundle_mod
from symwal.graph.indexer import (
    _ensure_symwal_repo_indexed,
    _parse_js_ts_index_rows,
    ensure_indexed,
)
from symwal.graph.ppr import compute_ppr_bridges
from symwal.graph.spans import fast_literal_grep, read_span
from symwal.memory.context import (
    hl_context_health,
    hl_context_nudge,
    hl_context_remember,
    hl_context_retrieve,
    hl_context_revise,
    hl_shift_span_memories,
)
from symwal.memory.tickets import certify_span, write_ticket_superseding
from symwal.text import (
    BUILTIN_NAMES,
    SCRATCH_NAME_RE,
    _compute_span_sha256,
    _hash_file_span,
    _parse_anchor_spec,
    _strip_gutter_line_numbers,
    _strip_span_key,
)


def _git_init(ws: Path) -> None:
    ws.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=ws, check=True)


def test_finding01_git_non_utf8_timeouts_and_failure_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    iso_tmp = tmp_path / "tmp_f1"
    iso_tmp.mkdir()
    monkeypatch.setattr("symwal.db.tempfile.gettempdir", lambda: str(iso_tmp))

    repo = tmp_path / "repo_f1"
    _git_init(repo)
    f = repo / "data.txt"
    f.write_bytes(b"line1\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

    # 1. Non-UTF-8 bytes in git diff must not raise UnicodeDecodeError
    f.write_bytes(b"line1\n\xff\xfe\xfd non-utf8 payload\n")
    ok, out = _run_git(["diff", "HEAD", "--"], repo, timeout=5.0)
    assert ok is True
    assert "non-utf8 payload" in out

    # 2. _baseline_ref, write_ticket_superseding, and hl_context_nudge route through _run_git with `--` & bounded timeouts
    calls: list[tuple[list[str], float]] = []
    real_run_git = _run_git

    def tracked_run_git(args: list[str], cwd: Path, *, timeout: float = 5.0) -> tuple[bool, str]:
        calls.append((list(args), timeout))
        return real_run_git(args, cwd, timeout=timeout)

    monkeypatch.setattr("symwal.config._run_git", tracked_run_git)
    monkeypatch.setattr("symwal.memory.tickets._run_git", tracked_run_git)
    monkeypatch.setattr("symwal.memory.context._run_git", tracked_run_git)

    assert _baseline_ref(repo) == "HEAD"
    assert calls[-1][1] == 5.0

    conn, _ = open_db(repo)
    with contextlib.closing(conn):
        write_ticket_superseding(conn, repo, {"work_items": "Edit data.txt"})
        assert any(args[:2] == ["diff", "--stat"] and "--" in args and t == 15.0 for args, t in calls)

        hl_context_remember(conn, repo, category="invariant", content="FORBID_TOKEN:bad_tok")
        hl_context_nudge(conn, repo)
        assert any(args[:1] == ["diff"] and "--" in args and t == 15.0 for args, t in calls)

        # 3. Failed git commands never masquerade as empty diffs
        monkeypatch.setattr("symwal.memory.context._run_git", lambda *_a, **_kw: (False, ""))
        findings = hl_context_nudge(conn, repo)
        assert findings and any("git diff inspection failed" in msg for msg in findings)

        monkeypatch.setattr("symwal.memory.tickets._run_git", lambda *_a, **_kw: (False, ""))
        write_ticket_superseding(conn, repo, {"work_items": "Second ticket after git fail"})
        diff_stat_row = conn.execute(
            "SELECT git_diff_stat FROM tickets WHERE status = 'ACTIVE'"
        ).fetchone()
        assert diff_stat_row and diff_stat_row[0] == "(git diff unavailable)"

        # 4. Rollback pending ticket transaction on failure
        before_spec = dict(conn.execute("SELECT key, value FROM spec_state").fetchall())
        conn.execute("DROP TABLE tickets")
        conn.commit()
        with pytest.raises(sqlite3.OperationalError):
            write_ticket_superseding(conn, repo, {"work_items": "SHOULD_ROLLBACK"})
        assert not conn.in_transaction
        after_spec = dict(conn.execute("SELECT key, value FROM spec_state").fetchall())
        assert after_spec == before_spec


def test_finding02_configured_model_slug_collision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profiles_file = tmp_path / "profiles.json"
    profiles_file.write_text(
        json.dumps(
            {
                "models": {
                    "team/model": {"context_tokens": 16384},
                    "team:model": {"context_tokens": 16384},
                    "Org/Alpha": {"context_tokens": 16384},
                    "org:alpha": {"context_tokens": 16384},
                    "custom-architect:32b": {"context_tokens": 32768},
                },
                "aliases": {"arch32": "custom-architect:32b"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SYMWAL_PROFILES_FILE", str(profiles_file))

    slug_slash = sanitize_model_slug("team/model")
    slug_colon = sanitize_model_slug("team:model")
    assert slug_slash != slug_colon
    assert slug_slash.startswith("team_model_") and len(slug_slash) == len("team_model_") + 8
    assert slug_colon.startswith("team_model_") and len(slug_colon) == len("team_model_") + 8

    # Case-insensitive collision between Org/Alpha and org:alpha
    slug_ci_a = sanitize_model_slug("Org/Alpha")
    slug_ci_b = sanitize_model_slug("org:alpha")
    assert slug_ci_a.lower() != slug_ci_b.lower()
    assert slug_ci_a.startswith("Org_Alpha_") and slug_ci_b.startswith("org_alpha_")

    # Unique configured profile preserves clean unsuffixed slug
    assert sanitize_model_slug("arch32") == "custom-architect_32b"


def test_finding03_workspace_hash_relative_and_open_db_leak_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    iso_tmp = tmp_path / "tmp_f3"
    iso_tmp.mkdir()
    monkeypatch.setattr("symwal.db.tempfile.gettempdir", lambda: str(iso_tmp))

    repo = tmp_path / "rel_repo"
    repo.mkdir()
    monkeypatch.chdir(repo)

    assert workspace_hash(Path(".")) == workspace_hash(repo.resolve())
    c1, p1 = open_db(Path("."))
    c2, p2 = open_db(repo.resolve())
    try:
        assert p1 == p2
    finally:
        c1.close()
        c2.close()

    # Simulate failure mid-bootstrap and verify connection is rolled back and closed
    closed_flag = {"closed": False}
    real_connect = sqlite3.connect

    class _TrackedConn:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

        def close(self) -> None:
            closed_flag["closed"] = True
            self._inner.close()

    def fake_connect(*args, **kwargs):
        return _TrackedConn(real_connect(*args, **kwargs))

    def boom(_conn) -> None:
        raise RuntimeError("seed failure")

    monkeypatch.setattr("symwal.db.sqlite3.connect", fake_connect)
    monkeypatch.setattr("symwal.db._ensure_skill_cards_seeded", boom)
    with pytest.raises(RuntimeError, match="seed failure"):
        open_db(tmp_path / "leak_repo")
    assert closed_flag["closed"] is True


def test_finding04_gutter_stripping_safety() -> None:
    # Dict literal slices must NOT be stripped into sets
    dict_slice = "1: 'one',\n2: 'two',"
    assert _strip_gutter_line_numbers(dict_slice) == dict_slice
    assert _strip_gutter_line_numbers(dict_slice, target_start_line=1) == dict_slice

    indented_dict = "    1: 'one',\n    2: 'two'"
    assert _strip_gutter_line_numbers(indented_dict) == indented_dict

    # Bitwise expressions must NOT be stripped
    assert _strip_gutter_line_numbers("1 | WRITE,") == "1 | WRITE,"
    assert _strip_gutter_line_numbers("1 | WRITE,", target_start_line=1) == "1 | WRITE,"
    bitwise_multi = "1 | WRITE,\n2 | READ,"
    assert _strip_gutter_line_numbers(bitwise_multi) == bitwise_multi

    # BUG-SW-95 preserved: code gutter stripped while keeping dict inside return
    code_colon = "1: def turn(text: str, memory: dict) -> dict:\n2:     return {404: text}"
    stripped = _strip_gutter_line_numbers(code_colon, target_start_line=1)
    assert stripped == "def turn(text: str, memory: dict) -> dict:\n    return {404: text}"

    # Sequential pipe gutter stripped for real code
    code_pipe = "10 | def compute(x):\n11 |     return x + 1"
    assert _strip_gutter_line_numbers(code_pipe) == "def compute(x):\n    return x + 1"
    assert _strip_gutter_line_numbers("10 | return x + 1", target_start_line=10) == "return x + 1"


def test_finding05_06_scratch_regex_and_type_checking_builtin() -> None:
    for should_match in (
        "repro.py",
        "repro_bug.py",
        "repro_tmp.py",
        "scratch_repro.py",
        "tmp1.py",
        "temp-check.py",
        "debug2.py",
        "_tmp.py",
        "verify_fix.py",
        "check_1.py",
        "poc.py",
        "test_repro_9.py",
        "pinpoint_err.py",
        "bisect_1.py",
    ):
        assert SCRATCH_NAME_RE.match(should_match), f"Expected match for {should_match}"

    for must_not_match in (
        "templates",
        "templates.py",
        "checksum.py",
        "verification.py",
        "debugger.py",
        "pocket.py",
    ):
        assert not SCRATCH_NAME_RE.match(must_not_match), f"Unexpected match for {must_not_match}"

    assert "TYPE_CHECKING" not in BUILTIN_NAMES
    from symwal.audit.symtable_checks import _unresolved_globals_with_scope_lines

    undef = _unresolved_globals_with_scope_lines("if TYPE_CHECKING:\n    x = 1\n", "mod.py")
    assert "TYPE_CHECKING" in undef


def test_finding07_physical_newlines_safe_spans_anchor_and_strip_key(tmp_path: Path) -> None:
    repo = tmp_path / "repo_f7"
    (repo / "pkg").mkdir(parents=True)
    # Line 1 has embedded \x0c and \u2028; line 2 is `def target(): return 1`
    src = "HEADER = 'a\x0cb\u2028c'\ndef target():\n    return 1\n"
    (repo / "pkg" / "lines.py").write_text(src, encoding="utf-8")

    span_out = read_span(repo, "pkg/lines.py", 2, 3, fold_docstrings=False)
    assert "2: def target():" in span_out
    assert "3:     return 1" in span_out
    h1 = _compute_span_sha256(repo, "pkg/lines.py", 2, 3)
    h2 = _hash_file_span(repo, "pkg/lines.py", 2, 3)
    assert h1 and h1 == h2

    # Safe error handling on invalid paths / outside-root traversal
    assert _compute_span_sha256(repo, "bad\x00path.py", 1, 2) == ""
    assert _hash_file_span(repo, "bad\x00path.py", 1, 2) == ""
    assert read_span(repo, "bad\x00path.py", 1, 2) == ""
    assert _parse_anchor_spec(repo, "../../etc/passwd:1-3") == ("", 0, 0, "")
    assert _parse_anchor_spec(repo, "bad\x00path.py:1-2") == ("", 0, 0, "")

    # Canonicalization & conditional `workspace/` prefix stripping
    rel_c, s_c, e_c, _ = _parse_anchor_spec(repo, "./pkg/../pkg/lines.py:2-3")
    assert (rel_c, s_c, e_c) == ("pkg/lines.py", 2, 3)

    # `workspace/pkg/lines.py` does NOT exist -> strips `workspace/`
    rel_s, _, _, _ = _parse_anchor_spec(repo, "workspace/pkg/lines.py:2-3")
    assert rel_s == "pkg/lines.py"

    # When `workspace/real.py` DOES exist -> preserves `workspace/real.py`
    (repo / "workspace").mkdir()
    (repo / "workspace" / "real.py").write_text("X = 1\n", encoding="utf-8")
    rel_keep, _, _, sh_keep = _parse_anchor_spec(repo, "workspace/real.py:1-1")
    assert rel_keep == "workspace/real.py"
    assert sh_keep

    # `_strip_span_key` preserves spaces inside filenames
    assert _strip_span_key("my app/pkg/a.py:10-20 | foo -> def foo()") == "my app/pkg/a.py:10-20"
    assert _strip_span_key("my app/pkg/a.py:10-20 (body:15-20) | foo -> def foo()") == "my app/pkg/a.py:10-20"
    assert _strip_span_key("my app/pkg/a.py:10 (note) | label") == "my app/pkg/a.py:10"


def test_finding08_sqlite_tx_fts5_and_indexer_correctness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    iso_tmp = tmp_path / "tmp_f8"
    iso_tmp.mkdir()
    monkeypatch.setattr("symwal.db.tempfile.gettempdir", lambda: str(iso_tmp))

    repo = tmp_path / "repo_f8"
    (repo / "pkg").mkdir(parents=True)
    (repo / "test").mkdir(parents=True)

    # UTF-8 BOM + match/case + nested scopes
    (repo / "pkg" / "bom_mod.py").write_bytes(
        b"\xef\xbb\xbf"
        b"MODE = 1\n"
        b"match MODE:\n"
        b"    case 1:\n"
        b"        def matched_handler():\n"
        b"            def inner_fn():\n"
        b"                nested_secret_call()\n"
        b"            class InnerCls:\n"
        b"                x = class_secret_call()\n"
        b"            fn = lambda: lambda_secret_call()\n"
        b"            return direct_callee()\n"
    )
    # PEP 263 latin-1 file
    (repo / "pkg" / "latin1_mod.py").write_bytes(
        b"# -*- coding: latin-1 -*-\n"
        b"LABEL = 'caf\xe9'\n"
        b"def latin_func():\n"
        b"    return LABEL\n"
    )
    # Deeply nested base expression triggering RecursionError in ast.unparse
    (repo / "pkg" / "deep_base.py").write_text(
        "class DeepSub(BaseA):\n    def run(self):\n        return 1\n",
        encoding="utf-8",
    )
    # Test files via `test/` and `conftest.py`
    (repo / "test" / "helper_case.py").write_text("def test_helper():\n    return 1\n", encoding="utf-8")
    (repo / "conftest.py").write_text("def shared_fixture():\n    return 1\n", encoding="utf-8")

    # JS/TS balanced brace body + strings/comments with `}`
    js_file = repo / "pkg" / "app.js"
    js_file.write_text(
        'export function alpha() {\n'
        '  const s = "}"; // }\n'
        '  /* } */\n'
        '  return innerCall();\n'
        '}\n\n'
        'bootstrapApp();\n',
        encoding="utf-8",
    )

    conn, db_path = open_db(repo)
    try:
        # 1. _ensure_skill_cards_seeded commits when it starts a tx
        conn.execute("DELETE FROM skill_cards")
        conn.commit()
        _ensure_skill_cards_seeded(conn)
        assert not conn.in_transaction

        # 2. _ensure_memories_table fast-path does NOT implicitly commit caller tx
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('tx_probe', 'uncommitted')")
        assert conn.in_transaction
        _ensure_memories_table(conn)
        assert conn.in_transaction
        conn.rollback()
        assert conn.execute("SELECT value FROM meta WHERE key='tx_probe'").fetchone() is None

        # 3. RecursionError in ast.unparse(base) handled cleanly
        orig_unparse = __import__("ast").unparse

        def flaky_unparse(node):
            if getattr(node, "id", "") == "BaseA":
                raise RecursionError("too deep")
            return orig_unparse(node)

        monkeypatch.setattr("symwal.graph.indexer.ast.unparse", flaky_unparse)
        ensure_indexed(conn, repo, force=True)
        monkeypatch.setattr("symwal.graph.indexer.ast.unparse", orig_unparse)

        syms = {
            (r[0], r[1], r[2])
            for r in conn.execute("SELECT filepath, qualname, is_test FROM symbols").fetchall()
        }
        assert ("pkg/bom_mod.py", "matched_handler", 0) in syms
        assert ("pkg/latin1_mod.py", "latin_func", 0) in syms
        assert ("pkg/deep_base.py", "DeepSub", 0) in syms
        assert ("test/helper_case.py", "test_helper", 1) in syms
        assert ("conftest.py", "shared_fixture", 1) in syms

        # Nested calls must NOT leak into matched_handler
        callees = {
            r[0]
            for r in conn.execute(
                "SELECT callee_name FROM calls WHERE caller_file='pkg/bom_mod.py' AND caller_qual='matched_handler'"
            ).fetchall()
        }
        assert "direct_callee" in callees
        assert "nested_secret_call" not in callees
        assert "class_secret_call" not in callees
        assert "lambda_secret_call" not in callees

        # JS/TS balanced brace call bounding
        _, js_calls = _parse_js_ts_index_rows(js_file, "pkg/app.js")
        js_callees = {c[3] for c in js_calls if c[1] == "alpha"}
        assert "innerCall" in js_callees
        assert "bootstrapApp" not in js_callees

        # 4. FTS5 backfill on reopen / ensure_indexed when symbols > 0 and symbols_fts == 0
        conn.execute("DELETE FROM symbols_fts")
        conn.commit()
        assert conn.execute("SELECT COUNT(*) FROM symbols_fts").fetchone()[0] == 0
        conn.close()
        conn, _ = open_db(repo)
        assert conn.execute("SELECT COUNT(*) FROM symbols_fts").fetchone()[0] > 0

        # 5. Unreadable file skipped in `files` so transient errors retry
        flaky_py = repo / "pkg" / "flaky.py"
        flaky_py.write_text("def recovered_fn():\n    return 42\n", encoding="utf-8")
        real_read_bytes = Path.read_bytes

        def fail_flaky(self: Path) -> bytes:
            if self.name == "flaky.py":
                raise OSError("transient read error")
            return real_read_bytes(self)

        monkeypatch.setattr(Path, "read_bytes", fail_flaky)
        ensure_indexed(conn, repo)
        assert conn.execute("SELECT 1 FROM files WHERE filepath='pkg/flaky.py'").fetchone() is None
        monkeypatch.setattr(Path, "read_bytes", real_read_bytes)
        ensure_indexed(conn, repo)
        assert conn.execute("SELECT 1 FROM files WHERE filepath='pkg/flaky.py'").fetchone() is not None
        assert conn.execute("SELECT 1 FROM symbols WHERE qualname='recovered_fn'").fetchone() is not None

        # 6. Stale seen_peeks / repo_seen_peeks invalidated when file changes
        conn.execute(
            "CREATE TABLE IF NOT EXISTS repo_seen_peeks (session_id TEXT NOT NULL, span_key TEXT NOT NULL, created_at REAL NOT NULL, PRIMARY KEY (session_id, span_key))"
        )
        conn.execute("INSERT INTO repo_seen_peeks VALUES ('s1', 'pkg/flaky.py:1-2', 1.0)")
        conn.execute("INSERT INTO repo_seen_peeks VALUES ('s1', 'pkg/latin1_mod.py:1-4', 1.0)")
        conn.commit()
        flaky_py.write_text("def recovered_fn():\n    return 99\n\n# updated\n", encoding="utf-8")
        ensure_indexed(conn, repo)
        rem_peeks = {r[0] for r in conn.execute("SELECT span_key FROM repo_seen_peeks").fetchall()}
        assert "pkg/flaky.py:1-2" not in rem_peeks
        assert "pkg/latin1_mod.py:1-4" in rem_peeks

        # 7. force=True on empty repo still commits DELETE FROM symbols
        empty_repo = tmp_path / "empty_f8"
        empty_repo.mkdir()
        _ensure_symwal_repo_indexed(conn, empty_repo, force=True)
        assert not conn.in_transaction
        verify_conn = sqlite3.connect(str(db_path))
        try:
            assert verify_conn.execute("SELECT COUNT(*) FROM symbols").fetchone()[0] == 0
        finally:
            verify_conn.close()
    finally:
        conn.close()

    # 8. Bulk-index deferred call extraction (>120 files + >80KB Python file)
    mega_repo = tmp_path / "mega_f8"
    (mega_repo / "pkg").mkdir(parents=True)
    for i in range(125):
        (mega_repo / "pkg" / f"m_{i:03d}.py").write_text(f"def f_{i}():\n    return {i}\n", encoding="utf-8")
    big_lines = ["def big_entry():\n    return deferred_target()\n"] + [
        f"# padding line {i:04d} " + ("x" * 70) + "\n" for i in range(1100)
    ]
    (mega_repo / "pkg" / "big_mod.py").write_text("".join(big_lines), encoding="utf-8")
    assert (mega_repo / "pkg" / "big_mod.py").stat().st_size > 80_000

    m_conn, _ = open_db(mega_repo)
    with contextlib.closing(m_conn):
        ensure_indexed(m_conn, mega_repo, force=True)
        # First bulk pass defers calls on >80KB file
        c_before = m_conn.execute(
            "SELECT COUNT(*) FROM calls WHERE caller_file='pkg/big_mod.py' AND callee_name='deferred_target'"
        ).fetchone()[0]
        assert c_before == 0
        # Subsequent warm index completes deferred calls
        ensure_indexed(m_conn, mega_repo, force=False)
        c_after = m_conn.execute(
            "SELECT COUNT(*) FROM calls WHERE caller_file='pkg/big_mod.py' AND callee_name='deferred_target'"
        ).fetchone()[0]
        assert c_after >= 1


def test_finding09_cold_start_jit_playbook_and_ast_cache_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    iso_tmp = tmp_path / "tmp_f9"
    iso_tmp.mkdir()
    monkeypatch.setattr("symwal.db.tempfile.gettempdir", lambda: str(iso_tmp))

    repo = tmp_path / "repo_f9"
    (repo / "mypkg" / "plugins").mkdir(parents=True)
    (repo / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "mypkg" / "plugins" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "mypkg" / "dispatcher.py").write_text(
        "class Dispatch:\n"
        "    def helper(self):\n"
        "        return 1\n"
        "    def run(self):\n"
        "        try:\n"
        "            return self.helper()\n"
        "        except Exception:\n"
        "            return 0\n",
        encoding="utf-8",
    )
    plugin_f = repo / "mypkg" / "plugins" / "worker.py"
    plugin_f.write_text("def work():\n    return 1\n", encoding="utf-8")

    # 1. Cold-start lazy JIT playbook import inside query_compound_bundle when _jit_playbook_extractor is None
    orig_ext = bundle_mod._jit_playbook_extractor
    try:
        bundle_mod.register_jit_playbook_extractor(None)
        conn, _ = open_db(repo)
        with contextlib.closing(conn):
            ensure_indexed(conn, repo, force=True)
            b = bundle_mod.query_compound_bundle(conn, repo, "Dispatch helper")
            assert bundle_mod._jit_playbook_extractor is not None
            assert "sibling_methods_consuming_target" in b
    finally:
        bundle_mod.register_jit_playbook_extractor(orig_ext)

    # 2. ast_cache: leading `/` strip, sweep-mode span preservation, and broad-except sibling invalidation
    from symwal.audit.jit_playbook import extract_jit_ast_playbook

    fake_mod = types.SimpleNamespace(extract_jit_ast_playbook=extract_jit_ast_playbook)
    ast_cache._install_sw_core_ast_caches(fake_mod)
    ast_cache._JIT_PLAYBOOK_CACHE.clear()

    # Sweep mode preserves `:start-end` so sibling_methods_consuming_target runs
    tok = ast_cache._SWEEP_NORMALIZE_JIT_PATHS.set(True)
    try:
        pb_sweep = fake_mod.extract_jit_ast_playbook(repo, ["/mypkg/dispatcher.py:2-3"])
        assert any("Dispatch.run" in s for s in pb_sweep.get("sibling_methods_consuming_target", []))
        assert "CRITICAL_SILENT_IMPORT_ROOT_CAUSE" not in pb_sweep

        # Mutate sibling plugin to introduce undefined symbol -> must invalidate immediately (clean -> broken)
        plugin_f.write_text("def work():\n    return undefined_plug_sym()\n", encoding="utf-8")
        pb_broken = fake_mod.extract_jit_ast_playbook(repo, ["/mypkg/dispatcher.py:2-3"])
        assert "CRITICAL_SILENT_IMPORT_ROOT_CAUSE" in pb_broken
        assert "undefined_plug_sym" in str(pb_broken["CRITICAL_SILENT_IMPORT_ROOT_CAUSE"])

        # Fix sibling plugin -> must invalidate immediately (broken -> clean)
        plugin_f.write_text("def work():\n    return 2\n", encoding="utf-8")
        pb_fixed = fake_mod.extract_jit_ast_playbook(repo, ["/mypkg/dispatcher.py:2-3"])
        assert "CRITICAL_SILENT_IMPORT_ROOT_CAUSE" not in pb_fixed
    finally:
        ast_cache._SWEEP_NORMALIZE_JIT_PATHS.reset(tok)


def test_finding10_fast_literal_grep_github_symlink_and_docs_pruning(tmp_path: Path) -> None:
    outside = tmp_path / "outside_wf"
    outside.mkdir()
    (outside / "secret.yml").write_text("name: SECRET_WORKFLOW_TOKEN\n", encoding="utf-8")

    repo = tmp_path / "repo_f10"
    (repo / ".github").mkdir(parents=True)
    (repo / ".github" / "workflows").symlink_to(outside)

    (repo / "docs" / "en").mkdir(parents=True)
    (repo / "docs" / "api").mkdir(parents=True)
    (repo / "docs" / "guides").mkdir(parents=True)
    (repo / "docs" / "de").mkdir(parents=True)
    (repo / "docs" / "zh-hans").mkdir(parents=True)
    (repo / "docs" / "node_modules").mkdir(parents=True)

    (repo / "docs" / "en" / "page.md").write_text("UNIQUE_DOC_NEEDLE en\n", encoding="utf-8")
    (repo / "docs" / "api" / "ref.md").write_text("UNIQUE_DOC_NEEDLE api\n", encoding="utf-8")
    (repo / "docs" / "guides" / "intro.md").write_text("UNIQUE_DOC_NEEDLE guides\n", encoding="utf-8")
    (repo / "docs" / "de" / "page.md").write_text("UNIQUE_DOC_NEEDLE de\n", encoding="utf-8")
    (repo / "docs" / "zh-hans" / "page.md").write_text("UNIQUE_DOC_NEEDLE zh\n", encoding="utf-8")
    (repo / "docs" / "node_modules" / "pkg.md").write_text("UNIQUE_DOC_NEEDLE nm\n", encoding="utf-8")

    wf_hits = fast_literal_grep(repo, ["SECRET_WORKFLOW_TOKEN"])
    assert wf_hits == []

    doc_hits = fast_literal_grep(repo, ["UNIQUE_DOC_NEEDLE"], limit=20)
    joined = "\n".join(doc_hits)
    assert "docs/en/page.md" in joined
    assert "docs/api/ref.md" in joined
    assert "docs/guides/intro.md" in joined
    assert "docs/de/page.md" not in joined
    assert "docs/zh-hans/page.md" not in joined
    assert "docs/node_modules/pkg.md" not in joined


def test_finding11_bundle_budget_exclusions_and_large_repo_ppr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    iso_tmp = tmp_path / "tmp_f11"
    iso_tmp.mkdir()
    monkeypatch.setattr("symwal.db.tempfile.gettempdir", lambda: str(iso_tmp))

    repo = tmp_path / "repo_f11"
    (repo / "pkg" / "plugins").mkdir(parents=True)
    (repo / "legacy").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg" / "plugins" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "legacy" / "__init__.py").write_text("", encoding="utf-8")

    # Long function for tight char-budget truncation check
    long_body = "\n".join(f"    val_{i} = {i} + 1  # line padding for budget test" for i in range(1, 50))
    (repo / "pkg" / "core.py").write_text(
        f"def big_handler(x):\n{long_body}\n    return val_49\n\n"
        "def exclude_fields(data):\n    return data\n",
        encoding="utf-8",
    )
    (repo / "legacy" / "old.py").write_text(
        "def big_handler_legacy():\n    return big_handler(1)\n",
        encoding="utf-8",
    )
    (repo / "pkg" / "dispatcher.py").write_text(
        "def dispatch_req():\n    try:\n        return big_handler(1)\n    except Exception:\n        return None\n",
        encoding="utf-8",
    )
    (repo / "pkg" / "plugins" / "broken.py").write_text(
        "def run_broken():\n    return missing_sym_f11()\n",
        encoding="utf-8",
    )

    conn, _ = open_db(repo)
    with contextlib.closing(conn):
        ensure_indexed(conn, repo, force=True)

        # 1. Truncated auto_peek records only actually emitted line range in seen_auto_peeks
        b_tight = bundle_mod.query_compound_bundle(conn, repo, "big_handler", max_peek_chars=260)
        assert sum(len(v) for v in b_tight["auto_peek"].values()) <= 260
        seen_raw = json.loads(
            conn.execute("SELECT value FROM meta WHERE key='seen_auto_peeks'").fetchone()[0]
        )
        core_seen = [s for s in seen_raw if s.startswith("pkg/core.py:")]
        assert core_seen
        _, _, rng = core_seen[0].partition(":")
        end_seen = int(rng.split("-")[1])
        assert end_seen < 45  # truncated early; full 1-51 range was NOT marked seen

        # 2. Silent-import diagnostic peeks obey shared remaining budget and deduplicate on repeat call
        conn.execute("DELETE FROM meta WHERE key='seen_auto_peeks'")
        conn.commit()
        b_s1 = bundle_mod.query_compound_bundle(conn, repo, "dispatch_req", max_peek_chars=500)
        assert "CRITICAL_SILENT_IMPORT_ROOT_CAUSE" in b_s1
        assert sum(len(v) for v in b_s1["auto_peek"].values()) <= 500
        assert any("pkg/plugins/broken.py" in k for k in b_s1["auto_peek"])
        b_s2 = bundle_mod.query_compound_bundle(conn, repo, "dispatch_req", max_peek_chars=500)
        assert not any("pkg/plugins/broken.py" in k for k in b_s2["auto_peek"])

        # 3. Hard --exclude=<path> filters source, callers, bridges, and literals; plain `exclude` (BUG-SW-92) preserved
        b_ex = bundle_mod.query_compound_bundle(
            conn, repo, "big_handler --exclude=legacy/", raw_items=["big_handler"]
        )
        assert all("legacy/" not in m for m in b_ex["source_matches"])
        assert all("legacy/" not in m for m in b_ex["inbound_callers"])
        assert all("legacy/" not in m for m in b_ex["ppr_bridge_symbols"])
        assert all("legacy/" not in m for m in b_ex["literal_grep_matches"])

        b_plain = bundle_mod.query_compound_bundle(conn, repo, "exclude core")
        assert any("exclude_fields" in m for m in b_plain["source_matches"])

    # 4. Large-repo PPR (>10,000 calls) expands BOTH inbound & outbound edges and excludes docs_src/
    ppr_repo = tmp_path / "ppr_big"
    ppr_repo.mkdir()
    p_conn, _ = open_db(ppr_repo)
    with contextlib.closing(p_conn):
        p_conn.executemany(
            "INSERT INTO symbols(filepath, is_test, is_overload, kind, qualname, tokens, start_line, code_start_line, end_line, signature) VALUES (?, 0, 0, 'function', ?, ?, 1, 1, 5, ?)",
            [
                ("app/entry.py", "api_entry", "api entry", "def api_entry()"),
                ("app/mid.py", "outbound_bridge", "outbound bridge", "def outbound_bridge()"),
                ("app/caller.py", "inbound_caller", "inbound caller", "def inbound_caller()"),
                ("docs_src/tut.py", "tutorial_fn", "tutorial fn", "def tutorial_fn()"),
            ],
        )
        bulk_calls = [("app/noise.py", f"noise_{i}", i, "noop_fn") for i in range(10_050)]
        bulk_calls.extend(
            [
                ("app/entry.py", "api_entry", 2, "outbound_bridge"),
                ("app/caller.py", "inbound_caller", 2, "api_entry"),
                ("docs_src/tut.py", "tutorial_fn", 2, "api_entry"),
            ]
        )
        p_conn.executemany(
            "INSERT INTO calls(caller_file, caller_qual, caller_line, callee_name) VALUES (?, ?, ?, ?)",
            bulk_calls,
        )
        p_conn.commit()
        bridges = compute_ppr_bridges(p_conn, ["api_entry"], set(), limit=6)
        joined_b = "\n".join(bridges)
        assert "outbound_bridge" in joined_b
        assert "inbound_caller" in joined_b
        assert "docs_src/" not in joined_b


def test_finding12_memory_fts_concurrency_retrieve_shift_nudge_and_tickets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    iso_tmp = tmp_path / "tmp_f12"
    iso_tmp.mkdir()
    monkeypatch.setattr("symwal.db.tempfile.gettempdir", lambda: str(iso_tmp))

    repo = tmp_path / "repo_f12"
    _git_init(repo)
    (repo / "pkg").mkdir()
    (repo / "pkg" / "a.py").write_text(
        "\n".join(f"line_{i} = {i}" for i in range(1, 25)) + "\n",
        encoding="utf-8",
    )
    (repo / "pkg" / "b.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

    conn, _ = open_db(repo)
    with contextlib.closing(conn):
        # 1. Distinct spans with identical content do NOT collide
        r1 = hl_context_remember(conn, repo, category="invariant", content="MUST_CONTAIN:guard", anchor_spec="pkg/a.py:1-2")
        r2 = hl_context_remember(conn, repo, category="invariant", content="MUST_CONTAIN:guard", anchor_spec="pkg/b.py:1-2")
        assert r1["id"] != r2["id"]

        # 2. Span update syncs memories_fts
        sp = hl_context_remember(conn, repo, category="span", content="original_alpha_token pkg/a.py:10-12 and pkg/a.py:1-2", anchor_spec="pkg/a.py:10-12")
        sp_upd = hl_context_remember(conn, repo, category="span", content="updated_zeta_token pkg/a.py:10-12 and pkg/a.py:1-2", anchor_spec="pkg/a.py:10-12")
        assert sp_upd["id"] == sp["id"]
        fts_hits_new = conn.execute(
            "SELECT mem_id FROM memories_fts WHERE memories_fts MATCH 'zeta'"
        ).fetchall()
        fts_hits_old = conn.execute(
            "SELECT mem_id FROM memories_fts WHERE memories_fts MATCH 'alpha'"
        ).fetchall()
        assert fts_hits_new and not fts_hits_old

        # 3. hl_shift_span_memories rewrites ONLY exact original anchor ref & syncs FTS on overlapping edit
        hl_shift_span_memories(conn, repo, "pkg/a.py", edit_start=11, edit_end=11, line_delta=2)
        shifted_row = conn.execute("SELECT content, start_line, end_line FROM memories WHERE id = ?", (sp["id"],)).fetchone()
        assert shifted_row is not None
        assert "pkg/a.py:10-14" in shifted_row[0]
        assert "pkg/a.py:1-2" in shifted_row[0]  # unrelated span ref untouched!

        # 4. Atomic hl_context_revise rejects repeated supersession/invalidation & cleans memories_fts
        d1 = hl_context_remember(conn, repo, category="decision", content="use_old_strategy_xyz")
        rev1 = hl_context_revise(conn, repo, action_kind="supersede", target_id=int(d1["id"]), reason="better", new_content="use_new_strategy_abc")
        assert rev1["ok"] is True
        rev_repeat = hl_context_revise(conn, repo, action_kind="supersede", target_id=int(d1["id"]), reason="dup", new_content="dup")
        assert rev_repeat["ok"] is False
        assert not conn.execute("SELECT mem_id FROM memories_fts WHERE mem_id = ?", (str(d1["id"]),)).fetchall()

        inv_res = hl_context_revise(conn, repo, action_kind="invalidate", target_id=int(rev1["new_id"]), reason="obsolete")
        assert inv_res["ok"] is True
        assert hl_context_revise(conn, repo, action_kind="invalidate", target_id=int(rev1["new_id"]), reason="again")["ok"] is False
        assert not conn.execute("SELECT mem_id FROM memories_fts WHERE mem_id = ?", (str(rev1["new_id"]),)).fetchall()

        # 5. OUT_OF_RANGE & empty span_hash treated as STALE_DRIFT in both health and retrieve
        oor = hl_context_remember(conn, repo, category="span", content="past eof span", anchor_spec="pkg/b.py:99-105")
        assert oor["span_hash"] == "OUT_OF_RANGE"
        empty_sh = hl_context_remember(conn, repo, category="span", content="missing file span", anchor_spec="pkg/missing.py:1-2")
        assert empty_sh["span_hash"] == ""
        h_out = hl_context_health(conn, repo)
        drifted_ids = {d["id"] for d in h_out["drifted_spans"]}
        assert oor["id"] in drifted_ids
        assert empty_sh["id"] in drifted_ids
        ret_oor = hl_context_retrieve(conn, repo, query="past eof missing", limit_tokens=400)
        items_by_id = {it["id"]: it for it in ret_oor["items"]}
        assert items_by_id[oor["id"]]["drift_status"] == "STALE_DRIFT"
        assert items_by_id[empty_sh["id"]]["drift_status"] == "STALE_DRIFT"

        # 6. hl_context_retrieve finds older invariants & FTS matches past 32 newer rows, and strictly caps limit_tokens
        old_fts = hl_context_remember(conn, repo, category="decision", content="needle_ancient_quantum_decision")
        for i in range(40):
            hl_context_remember(conn, repo, category="lesson", content=f"filler lesson number {i}")
        ret_old = hl_context_retrieve(conn, repo, query="quantum", limit_tokens=200)
        ret_ids = {it["id"] for it in ret_old["items"]}
        assert old_fts["id"] in ret_ids
        assert r1["id"] in ret_ids  # older invariant preserved past 40 newer rows

        ret_budget = hl_context_retrieve(conn, repo, query="*", include_state=True, limit_tokens=15)
        total_chars = sum(len(s) for s in ret_budget["briefing"]) + sum(
            len(r) for r in ret_budget.get("recent_revisions", [])
        )
        assert total_chars <= 15 * 4

        # 7. hl_context_nudge: independent MUST_CONTAIN & MUST_NOT_CONTAIN, file-scoped anchors, deletion-only diffs
        conn.execute("DELETE FROM memories")
        conn.commit()
        hl_context_remember(
            conn,
            repo,
            category="invariant",
            content="MUST_CONTAIN:sanitize MUST_NOT_CONTAIN:eval(",
            anchor_spec="pkg/a.py:1-5",
        )
        diff_both = (
            "diff --git a/pkg/a.py b/pkg/a.py\n"
            "--- a/pkg/a.py\n"
            "+++ b/pkg/a.py\n"
            "@@ -1 +1 @@\n"
            "-line_1 = 1\n"
            "+line_1 = eval(x)\n"
            "diff --git a/pkg/b.py b/pkg/b.py\n"
            "--- a/pkg/b.py\n"
            "+++ b/pkg/b.py\n"
            "@@ -1 +1 @@\n"
            "-x = 1\n"
            "+x = sanitize(1)\n"
        )
        f_both = hl_context_nudge(conn, repo, diff_text=diff_both, modified_files=["pkg/a.py", "pkg/b.py"])
        assert any("eval(" in f for f in f_both)
        assert any("sanitize" in f for f in f_both)  # sanitize in pkg/b.py does NOT satisfy pkg/a.py invariant!

        diff_del_only = (
            "diff --git a/pkg/a.py b/pkg/a.py\n"
            "--- a/pkg/a.py\n"
            "+++ b/pkg/a.py\n"
            "@@ -1 +0,0 @@\n"
            "-line_1 = 1\n"
        )
        f_del = hl_context_nudge(conn, repo, diff_text=diff_del_only, modified_files=["pkg/a.py"])
        assert any("sanitize" in f for f in f_del)

        # 8. certify_span rejects out-of-range & malformed syntax, clamps end_line
        assert certify_span(conn, repo, "pkg/b.py:99-105")["ok"] is False
        assert certify_span(conn, repo, "pkg/b.py:abc")["ok"] is False
        assert certify_span(conn, repo, "pkg/b.py:1-xyz")["ok"] is False
        assert certify_span(conn, repo, "pkg/b.py:-1-2")["ok"] is False
        c_clamp = certify_span(conn, repo, "pkg/b.py:1-999")
        assert c_clamp["ok"] is True and c_clamp["certified"] == "pkg/b.py:1-2"

        # 9. write_ticket_superseding compares full-spec SHA-256 digest beyond 900/1200/1600 chars
        long_prefix = "A" * 1700
        t1 = write_ticket_superseding(conn, repo, {"work_items": long_prefix + "_V1"})
        assert t1["active_ticket"]["ticket_id"] == 1
        assert len(t1["active_ticket"]["spec"]) <= 1600
        t2 = write_ticket_superseding(conn, repo, {"work_items": long_prefix + "_V2"}, superseded_reason="tail changed")
        assert t2["active_ticket"]["ticket_id"] == 2
        assert t2["active_ticket"]["supersedes_id"] == 1
        # Exact same long spec does NOT supersede again
        t2_dup = write_ticket_superseding(conn, repo, {"work_items": long_prefix + "_V2"})
        assert t2_dup["active_ticket"]["ticket_id"] == 2
