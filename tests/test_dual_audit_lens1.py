"""Regression tests for R01 & R02 Dual-Family Audit Lens 1 P0/P1 fixes."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sqlite3
import subprocess
import types
from pathlib import Path

import pytest

from symwal.config import (
    _baseline_ref,
    _run_git,
    normalize_model_id,
    sanitize_model_slug,
    workspace_hash,
)
from symwal.db import _ensure_memories_table, _ensure_skill_cards_seeded, open_db
from symwal.graph import ast_cache
from symwal.graph import bundle as bundle_mod
from symwal.graph.indexer import (
    _ensure_symwal_repo_indexed,
    _find_js_body_end_line,
    _invalidate_stale_seen_peeks,
    _parse_js_ts_index_rows,
    ensure_indexed,
)
from symwal.graph.ppr import compute_ppr_bridges
from symwal.graph.spans import _polyglot_literal_grep, fast_literal_grep, read_span
from symwal.memory.context import (
    _parse_diff_added_by_file,
    _replace_exact_anchor_ref,
    _unquote_git_path,
    hl_context_health,
    hl_context_nudge,
    hl_context_remember,
    hl_context_retrieve,
    hl_context_revise,
    hl_shift_span_memories,
)
from symwal.memory.tickets import certify_span, check_certified_spans, write_ticket_superseding
from symwal.text import (
    BUILTIN_NAMES,
    SCRATCH_NAME_RE,
    _compute_span_sha256,
    _hash_file_span,
    _parse_anchor_spec,
    _resolve_repo_path,
    _split_physical_lines,
    _strip_gutter_line_numbers,
    _strip_span_key,
    decode_sqlite_safe_text,
    is_canonical_sqlite_safe_path,
    span_key_filepath,
    sqlite_safe_text,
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


# ---------------------------------------------------------------------------
# R02 P0/P1 Regression Tests (Lens 1)
# ---------------------------------------------------------------------------


def test_r02_01_exact_key_before_case_fold_and_fsencode_workspace_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profiles_file = tmp_path / "profiles_r02.json"
    profiles_file.write_text(
        json.dumps(
            {
                "models": {
                    "Team/Model": {"context_tokens": 16384},
                    "team/model": {"context_tokens": 32768},
                    "Unique/Solo": {"context_tokens": 16384},
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SYMWAL_PROFILES_FILE", str(profiles_file))

    # Exact match beats case-folding
    assert normalize_model_id("Team/Model") == "Team/Model"
    assert normalize_model_id("team/model") == "team/model"
    # Distinct colliding configured profiles get distinct suffixed slugs
    s_upper = sanitize_model_slug("Team/Model")
    s_lower = sanitize_model_slug("team/model")
    assert s_upper != s_lower
    assert s_upper.lower() != s_lower.lower()
    # Non-ambiguous case-fold still works & unique configured profile stays unsuffixed
    assert normalize_model_id("unique/solo") == "Unique/Solo"
    assert sanitize_model_slug("unique/solo") == "Unique_Solo"
    # Ambiguous case-folded lookup raises ValueError instead of silently collapsing
    with pytest.raises(ValueError, match="Ambiguous"):
        normalize_model_id("TEAM/MODEL")

    # Surrogate-escaped POSIX path never raises UnicodeEncodeError in workspace_hash
    raw_dir_bytes = os.fsencode(tmp_path) + b"/repo_\xff_nonutf8"
    os.makedirs(raw_dir_bytes, exist_ok=True)
    surrogate_path = Path(os.fsdecode(raw_dir_bytes))
    ws_h = workspace_hash(surrogate_path)
    assert len(ws_h) == 12 and all(c in "0123456789abcdef" for c in ws_h)


def test_r02_02_gutter_stripping_dict_and_bitwise_ternary_precedence() -> None:
    # Dict literal using soft keyword `match` must be preserved (not stripped into a set)
    dict_match = "1: match or 'none',\n2: 'other',"
    assert _strip_gutter_line_numbers(dict_match) == dict_match
    assert _strip_gutter_line_numbers(dict_match, target_start_line=1) == dict_match
    assert _strip_gutter_line_numbers("1: match or 'none',", target_start_line=1) == "1: match or 'none',"

    # Bitwise expressions inside conditional expressions must be preserved
    bitwise_ifexp = "1 | READ if active else 0,\n2 | WRITE if active else 0,"
    assert _strip_gutter_line_numbers(bitwise_ifexp) == bitwise_ifexp
    assert _strip_gutter_line_numbers(bitwise_ifexp, target_start_line=1) == bitwise_ifexp
    assert (
        _strip_gutter_line_numbers("1 | match if active else 0,", target_start_line=1)
        == "1 | match if active else 0,"
    )

    # Real statement gutters (including actual `match` statements) still stripped
    real_match_gutter = "1: match status:\n2:     case 200:\n3:         return True"
    assert (
        _strip_gutter_line_numbers(real_match_gutter, target_start_line=1)
        == "match status:\n    case 200:\n        return True"
    )
    real_pipe_gutter = "10 | def compute(x):\n11 |     return x + 1"
    assert _strip_gutter_line_numbers(real_pipe_gutter) == "def compute(x):\n    return x + 1"


def test_r02_03_unified_physical_line_splitter_cr_lf_crlf(tmp_path: Path) -> None:
    # Bare CR splits lines while embedded \x0c and \u2028 stay inside line 1
    assert _split_physical_lines("a\x0cb\u2028c\rdef f():\r    return 1\r") == [
        "a\x0cb\u2028c",
        "def f():",
        "    return 1",
    ]
    assert _split_physical_lines("a\r\nb\r\n") == ["a", "b"]
    assert _split_physical_lines("a\rb") == ["a", "b"]

    repo = tmp_path / "repo_r02_cr"
    (repo / "pkg").mkdir(parents=True)
    # Bare-CR Python file with embedded \x0c and \u2028 on line 1
    py_bytes = "HEADER = 'a\x0cb\u2028c'\rdef cr_target():\r    return 'CR_NEEDLE_TOK'\r".encode()
    (repo / "pkg" / "cr_mod.py").write_bytes(py_bytes)

    span_out = read_span(repo, "pkg/cr_mod.py", 2, 3, fold_docstrings=False)
    assert "2: def cr_target():" in span_out
    assert "3:     return 'CR_NEEDLE_TOK'" in span_out

    grep_hits = fast_literal_grep(repo, ["CR_NEEDLE_TOK"])
    assert grep_hits == ["pkg/cr_mod.py:3: return 'CR_NEEDLE_TOK'"]

    h1 = _compute_span_sha256(repo, "pkg/cr_mod.py", 2, 3)
    h2 = _hash_file_span(repo, "pkg/cr_mod.py", 2, 3)
    assert h1 and h1 == h2

    # JS/TS file with embedded \x0c and \u2028 on line 1 + bare-CR line endings agrees on line 2
    js_path = repo / "pkg" / "cr_js.ts"
    js_path.write_bytes("const hdr = 'a\x0cb\u2028c';\rexport function jsCrTarget() {\r  return 1;\r}\r".encode())
    js_syms, _ = _parse_js_ts_index_rows(js_path, "pkg/cr_js.ts")
    assert any(s[4] == "jsCrTarget" and s[6] == 2 and s[8] == 4 for s in js_syms)


def test_r02_04_fts5_incremental_backfill_and_format_version_upgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    iso_tmp = tmp_path / "tmp_r02_4"
    iso_tmp.mkdir()
    monkeypatch.setattr("symwal.db.tempfile.gettempdir", lambda: str(iso_tmp))

    repo = tmp_path / "repo_r02_4"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "a.py").write_text("def alpha_old():\n    return 1\n", encoding="utf-8")
    (repo / "pkg" / "b.py").write_text("def beta_old():\n    return 2\n", encoding="utf-8")

    conn, _ = open_db(repo)
    with contextlib.closing(conn):
        ensure_indexed(conn, repo, force=True)
        assert conn.execute("SELECT value FROM main.meta WHERE key='index_format_v'").fetchone() == ("3",)

        # 1. Wipe symbols_fts (or leave it partial), add 1 new file, run incremental ensure_indexed:
        # adding the 1 new file must NOT suppress backfilling alpha_old & beta_old!
        conn.execute("DELETE FROM symbols_fts")
        conn.commit()
        (repo / "pkg" / "c.py").write_text("def gamma_new():\n    return 3\n", encoding="utf-8")
        ensure_indexed(conn, repo, force=False)
        fts_quals = {r[0] for r in conn.execute("SELECT qualname FROM symbols_fts").fetchall()}
        assert {"alpha_old", "beta_old", "gamma_new"} <= fts_quals
        assert (
            conn.execute("SELECT COUNT(*) FROM symbols_fts").fetchone()[0]
            == conn.execute("SELECT COUNT(*) FROM symbols").fetchone()[0]
        )

        # Partial FTS5 drift (1 row deleted) also reconciled on incremental _ensure_symwal_repo_indexed
        conn.execute("DELETE FROM symbols_fts WHERE qualname = 'alpha_old'")
        conn.commit()
        (repo / "pkg" / "d.py").write_text("def delta_new():\n    return 4\n", encoding="utf-8")
        _ensure_symwal_repo_indexed(conn, repo, force=False)
        fts_quals2 = {r[0] for r in conn.execute("SELECT qualname FROM symbols_fts").fetchall()}
        assert {"alpha_old", "beta_old", "gamma_new", "delta_new"} <= fts_quals2
        assert (
            conn.execute("SELECT COUNT(*) FROM symbols_fts").fetchone()[0]
            == conn.execute("SELECT COUNT(*) FROM symbols").fetchone()[0]
        )

        # 2. Simulate pre-R01 SQLite index (no index_format_v, stale symbols for BOM+match file)
        bom_p = repo / "pkg" / "bom_upgrade.py"
        bom_p.write_bytes(b"\xef\xbb\xbfmatch 1:\n    case 1:\n        def upgraded_match_fn():\n            return 7\n")
        st = bom_p.stat()
        conn.execute(
            "INSERT OR REPLACE INTO files(filepath, mtime_ns, size) VALUES (?, ?, ?)",
            ("pkg/bom_upgrade.py", st.st_mtime_ns, st.st_size),
        )
        conn.execute("DELETE FROM main.meta WHERE key='index_format_v'")
        conn.commit()
        # Without force=True, ensure_indexed detects missing index_format_v and performs clean one-time rebuild
        ensure_indexed(conn, repo, force=False)
        assert conn.execute("SELECT value FROM main.meta WHERE key='index_format_v'").fetchone() == ("3",)
        assert (
            conn.execute("SELECT 1 FROM symbols WHERE qualname='upgraded_match_fn'").fetchone()
            is not None
        )

        # Same upgrade trigger for _ensure_symwal_repo_indexed when index_format_v == '2'
        conn.execute("INSERT OR REPLACE INTO main.meta(key, value) VALUES ('index_format_v', '2')")
        conn.execute("DELETE FROM symbols WHERE qualname='upgraded_match_fn'")
        conn.commit()
        _, _, parsed_n = _ensure_symwal_repo_indexed(conn, repo, force=False)
        assert parsed_n >= 1
        assert conn.execute("SELECT value FROM main.meta WHERE key='index_format_v'").fetchone() == ("3",)
        assert (
            conn.execute("SELECT 1 FROM symbols WHERE qualname='upgraded_match_fn'").fetchone()
            is not None
        )
        # Second warm call does not re-parse unchanged files
        _, _, parsed_warm = _ensure_symwal_repo_indexed(conn, repo, force=False)
        assert parsed_warm == 0


def test_r02_05_ast_enclosing_call_isolation_and_ts_balanced_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    iso_tmp = tmp_path / "tmp_r02_5"
    iso_tmp.mkdir()
    monkeypatch.setattr("symwal.db.tempfile.gettempdir", lambda: str(iso_tmp))

    repo = tmp_path / "repo_r02_5"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "nested_calls.py").write_text(
        "def outer():\n"
        "    @fn_deco()\n"
        "    def inner(x=fn_default(), *, y=fn_kw_default()):\n"
        "        return hidden_fn_body()\n"
        "    @async_deco()\n"
        "    async def ainner(z=async_default()):\n"
        "        return hidden_async_body()\n"
        "    @cls_deco()\n"
        "    class InnerCls(make_base(), metaclass=make_meta()):\n"
        "        field = hidden_cls_body()\n"
        "    lam = lambda a=lam_default(): hidden_lam_body()\n"
        "    return direct_call()\n",
        encoding="utf-8",
    )

    conn, _ = open_db(repo)
    with contextlib.closing(conn):
        ensure_indexed(conn, repo, force=True)
        callees = {
            r[0]
            for r in conn.execute(
                "SELECT callee_name FROM calls WHERE caller_file='pkg/nested_calls.py' AND caller_qual='outer'"
            ).fetchall()
        }
        for expected in (
            "fn_deco",
            "fn_default",
            "fn_kw_default",
            "async_deco",
            "async_default",
            "cls_deco",
            "make_base",
            "make_meta",
            "lam_default",
            "direct_call",
        ):
            assert expected in callees, f"Expected enclosing call {expected!r} in {callees}"
        for forbidden in (
            "hidden_fn_body",
            "hidden_async_body",
            "hidden_cls_body",
            "hidden_lam_body",
        ):
            assert forbidden not in callees, f"Nested body call {forbidden!r} leaked into outer"

    # TS destructuring params + inline object return type + multiline object return type
    ts_file = repo / "pkg" / "service.ts"
    ts_file.write_text(
        "export function getUser({ id }: { id: number }): { name: string } {\n"
        "  const rec = loadRecord(id);\n"
        "  return { name: rec };\n"
        "}\n"
        "\n"
        "topLevelAfterGetUser();\n"
        "\n"
        "export const formatUser = ({ id }: { id: number }): { name: string } => {\n"
        "  return normalizeName(id);\n"
        "};\n"
        "\n"
        "topLevelAfterArrow();\n"
        "\n"
        "class Repo {\n"
        "  async fetchItem({ id }: { id: number }): { name: string } {\n"
        "    return readStore(id);\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    ts_syms, ts_calls = _parse_js_ts_index_rows(ts_file, "pkg/service.ts")
    sym_bounds = {s[4]: (s[6], s[8]) for s in ts_syms}
    assert sym_bounds["getUser"] == (1, 4)
    assert sym_bounds["formatUser"] == (8, 10)
    assert sym_bounds["fetchItem"] == (15, 17)

    calls_by_caller: dict[str, set[str]] = {}
    for _fp, caller, _ln, callee in ts_calls:
        calls_by_caller.setdefault(caller, set()).add(callee)
    assert "loadRecord" in calls_by_caller.get("getUser", set())
    assert "topLevelAfterGetUser" not in calls_by_caller.get("getUser", set())
    assert "normalizeName" in calls_by_caller.get("formatUser", set())
    assert "topLevelAfterArrow" not in calls_by_caller.get("formatUser", set())
    assert "readStore" in calls_by_caller.get("fetchItem", set())

    # Multi-line params + multi-line object return type containing `;` inside type braces
    ml_lines = [
        "export function buildItem(",
        "  { id }: { id: number },",
        "): {",
        "  name: string;",
        "} {",
        "  return makeItem(id);",
        "}",
        "trailingCall();",
    ]
    assert _find_js_body_end_line(ml_lines, 1, len(ml_lines)) == 7


def test_r02_06_ast_cache_delegation_and_broad_except_invalidation(
    tmp_path: Path,
) -> None:
    # 1. _cached_unresolved_globals delegates directly (passing repo_root) without unversioned undef:<digest> cache
    seen_calls: list[tuple[str, str, Path | None]] = []

    def fake_orig_undef(
        src: str, filename: str = "<module>", repo_root: Path | None = None
    ) -> dict[str, tuple[str, int]]:
        seen_calls.append((src, filename, repo_root))
        return {"missing_sym": ("top", 1)}

    fake_mod = types.SimpleNamespace(_unresolved_globals_with_scope_lines=fake_orig_undef)
    ast_cache._UNDEF_GLOBALS_CACHE.clear()
    ast_cache._install_sw_core_ast_caches(fake_mod)

    res1 = fake_mod._unresolved_globals_with_scope_lines("x = missing_sym\n", "a.py", repo_root=tmp_path)
    res2 = fake_mod._unresolved_globals_with_scope_lines("x = missing_sym\n", "a.py", repo_root=tmp_path)
    assert res1 == {"missing_sym": ("top", 1)}
    assert res2 == {"missing_sym": ("top", 1)}
    assert len(seen_calls) == 2  # delegated directly; not intercepted by unversioned wrapper
    assert seen_calls[0][2] == tmp_path
    assert len(ast_cache._UNDEF_GLOBALS_CACHE) == 0

    # Legacy 2-arg callable without repo_root also works cleanly
    legacy_calls: list[tuple[str, str]] = []

    def legacy_undef(src: str, filename: str = "<module>") -> dict[str, tuple[str, int]]:
        legacy_calls.append((src, filename))
        return {}

    legacy_mod = types.SimpleNamespace(_unresolved_globals_with_scope_lines=legacy_undef)
    ast_cache._install_sw_core_ast_caches(legacy_mod)
    assert legacy_mod._unresolved_globals_with_scope_lines("x = 1\n", "b.py", repo_root=tmp_path) == {}
    assert legacy_calls == [("x = 1\n", "b.py")]

    # 2. _cached_extract_jit_ast_playbook reads digest-qualified versioned _JIT_FILE_SUMMARY_CACHE
    #    and recognizes parenthesized `except (ValueError, Exception):` in fallback regex
    repo = tmp_path / "repo_r02_6"
    (repo / "mypkg").mkdir(parents=True)
    tuple_exc_file = repo / "mypkg" / "disp_tuple.py"
    tuple_exc_file.write_text(
        "def run():\n    try:\n        return 1\n    except (ValueError, Exception):\n        return 0\n",
        encoding="utf-8",
    )
    str_only_file = repo / "mypkg" / "disp_str.py"
    str_only_src = 'MSG = "except Exception: not real"\n'
    str_only_file.write_text(str_only_src, encoding="utf-8")

    jit_call_cnt = {"n": 0}

    def fake_jit(repo_root: Path, rel_paths: list[str], for_implementer: bool = False) -> dict[str, object]:
        jit_call_cnt["n"] += 1
        return {"call_n": jit_call_cnt["n"]}

    jit_mod = types.SimpleNamespace(extract_jit_ast_playbook=fake_jit)
    ast_cache._JIT_PLAYBOOK_CACHE.clear()
    ast_cache._JIT_FILE_SUMMARY_CACHE.clear()
    ast_cache._install_sw_core_ast_caches(jit_mod)

    # Fallback regex catches parenthesized `except (ValueError, Exception):` -> not cached
    r_t1 = jit_mod.extract_jit_ast_playbook(repo, ["mypkg/disp_tuple.py"])
    r_t2 = jit_mod.extract_jit_ast_playbook(repo, ["mypkg/disp_tuple.py"])
    assert r_t1["call_n"] == 1 and r_t2["call_n"] == 2

    # Digest-qualified versioned key with AST `has_broad_except=False` IS trusted & cached
    str_digest = hashlib.blake2b(str_only_src.encode("utf-8"), digest_size=16).digest()
    ast_cache._JIT_FILE_SUMMARY_CACHE[(str_digest, "py3.12:s2:mypkg/disp_str.py")] = {
        "has_broad_except": False
    }
    r_s1 = jit_mod.extract_jit_ast_playbook(repo, ["mypkg/disp_str.py"])
    r_s2 = jit_mod.extract_jit_ast_playbook(repo, ["mypkg/disp_str.py"])
    assert r_s1["call_n"] == r_s2["call_n"]

    # Digest-qualified versioned key with AST `has_broad_except=True` suppresses caching
    ast_cache._JIT_PLAYBOOK_CACHE.clear()
    ast_cache._JIT_FILE_SUMMARY_CACHE[(str_digest, "py3.12:s2:mypkg/disp_str.py")] = {
        "has_broad_except": True
    }
    r_b1 = jit_mod.extract_jit_ast_playbook(repo, ["mypkg/disp_str.py"])
    r_b2 = jit_mod.extract_jit_ast_playbook(repo, ["mypkg/disp_str.py"])
    assert r_b2["call_n"] == r_b1["call_n"] + 1


def test_r02_07_docs_case_insensitive_locale_pruning(tmp_path: Path) -> None:
    repo = tmp_path / "repo_r02_7"
    for d in ("en", "EN", "api", "pt-BR", "zh-Hans", "DE"):
        p = repo / "docs" / d
        p.mkdir(parents=True, exist_ok=True)
        (p / "doc.md").write_text(f"LOCALE_NEEDLE_{d}\n", encoding="utf-8")

    hits = fast_literal_grep(repo, ["LOCALE_NEEDLE_"], limit=20)
    joined = "\n".join(hits)
    assert "docs/en/doc.md" in joined
    assert "docs/EN/doc.md" in joined
    assert "docs/api/doc.md" in joined
    assert "docs/pt-BR/doc.md" not in joined
    assert "docs/zh-Hans/doc.md" not in joined
    assert "docs/DE/doc.md" not in joined


def test_r02_08_emitted_span_single_line_hard_exclude_silent_and_ppr_seed_reserve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. _emitted_span_key returns None on single-line mid-line truncation
    full_2 = "1: def big_handler(x):\n2:     return x"
    assert bundle_mod._emitted_span_key("pkg/a.py", full_2, "1: def big", 1, 2) is None
    assert bundle_mod._emitted_span_key("pkg/a.py", full_2, "1: def big...", 1, 2) is None
    assert bundle_mod._emitted_span_key("pkg/a.py", "1: def big_handler(x):", "1: def big", 1, 1) is None
    assert bundle_mod._emitted_span_key("pkg/a.py", "1: def f():...", "1: def f():...", 1, 1, truncated=True) is None
    # Complete first line before newline IS recorded as 1-1
    assert bundle_mod._emitted_span_key("pkg/a.py", full_2, "1: def big_handler(x):", 1, 2) == "pkg/a.py:1-1"

    # 2. Exported hard-exclude helpers + filtering of silent_targets & JIT diagnostics
    assert bundle_mod._extract_hard_excludes("foo --exclude=pkg/plugins/ --exclude legacy") == {
        "pkg/plugins",
        "legacy",
    }
    assert bundle_mod._is_hard_excluded_path("pkg/plugins/broken.py", {"pkg/plugins"}) is True
    assert bundle_mod._is_hard_excluded_path("pkg/core.py", {"pkg/plugins"}) is False

    iso_tmp = tmp_path / "tmp_r02_8"
    iso_tmp.mkdir()
    monkeypatch.setattr("symwal.db.tempfile.gettempdir", lambda: str(iso_tmp))

    repo = tmp_path / "repo_r02_8"
    (repo / "pkg" / "plugins").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg" / "plugins" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg" / "dispatcher.py").write_text(
        "def dispatch_req_r02():\n"
        "    try:\n"
        "        return 1\n"
        "    except Exception:\n"
        "        return 0\n",
        encoding="utf-8",
    )
    (repo / "pkg" / "plugins" / "broken.py").write_text(
        "def broken_plug():\n    return undef_plug_r02()\n",
        encoding="utf-8",
    )

    conn, _ = open_db(repo)
    with contextlib.closing(conn):
        ensure_indexed(conn, repo, force=True)
        # Tight max_peek_chars=10 cuts line 1 mid-line -> must NOT mark seen_auto_peeks
        b_tiny = bundle_mod.query_compound_bundle(conn, repo, "dispatch_req_r02", max_peek_chars=10)
        assert b_tiny["auto_peek"]
        seen_after_tiny = json.loads(
            conn.execute("SELECT value FROM meta WHERE key='seen_auto_peeks'").fetchone()[0]
        )
        assert not any(s.startswith("pkg/dispatcher.py:") for s in seen_after_tiny)

        # Excluding pkg/plugins suppresses silent_targets auto-peek, CRITICAL_SILENT_IMPORT_ROOT_CAUSE, and plugin guard
        conn.execute("DELETE FROM meta WHERE key='seen_auto_peeks'")
        conn.commit()
        b_ex = bundle_mod.query_compound_bundle(
            conn, repo, "dispatch_req_r02 --exclude=pkg/plugins", max_peek_chars=1200
        )
        assert "CRITICAL_SILENT_IMPORT_ROOT_CAUSE" not in b_ex
        assert not any("pkg/plugins/broken.py" in k for k in b_ex["auto_peek"])
        assert not any("pkg/plugins/broken.py" in str(g) for g in b_ex.get("jit_ast_guards", []))

    # 3. Large-repo PPR reserves seed-definition file (`zzz/seed.py`) ahead of >90 alphabetical neighbor files
    ppr_repo = tmp_path / "ppr_r02_seed"
    ppr_repo.mkdir()
    p_conn, _ = open_db(ppr_repo)
    with contextlib.closing(p_conn):
        sym_rows = [("zzz/seed.py", "z_seed_entry", "z seed entry", "def z_seed_entry()")]
        call_rows: list[tuple[str, str, int, str]] = [
            ("noise/pad.py", f"pad_{i}", i, "noop_fn") for i in range(10_050)
        ]
        for i in range(95):
            fp = f"aaa/caller_{i:03d}.py"
            fn = f"caller_fn_{i:03d}"
            sym_rows.append((fp, fn, fn, f"def {fn}()"))
            call_rows.append((fp, fn, 2, "z_seed_entry"))
        for i in range(10):
            fp = f"bbb/out_{i:03d}.py"
            fn = f"outbound_fn_{i:03d}"
            sym_rows.append((fp, fn, fn, f"def {fn}()"))
            call_rows.append(("zzz/seed.py", "z_seed_entry", 3 + i, fn))
        p_conn.executemany(
            "INSERT INTO symbols(filepath, is_test, is_overload, kind, qualname, tokens, start_line, code_start_line, end_line, signature) "
            "VALUES (?, 0, 0, 'function', ?, ?, 1, 1, 5, ?)",
            sym_rows,
        )
        p_conn.executemany(
            "INSERT INTO calls(caller_file, caller_qual, caller_line, callee_name) VALUES (?, ?, ?, ?)",
            call_rows,
        )
        p_conn.commit()
        bridges = compute_ppr_bridges(p_conn, ["z_seed_entry"], set(), limit=6)
        assert bridges, "Seed zzz/seed.py must not be evicted by >90 alphabetical caller files"
        joined = "\n".join(bridges)
        assert "outbound_fn_" in joined or "caller_fn_" in joined


def test_r02_09_memory_nudge_quoting_shift_retrieve_budget_and_ticket_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    iso_tmp = tmp_path / "tmp_r02_9"
    iso_tmp.mkdir()
    monkeypatch.setattr("symwal.db.tempfile.gettempdir", lambda: str(iso_tmp))

    repo = tmp_path / "repo_r02_9"
    _git_init(repo)
    (repo / "pkg").mkdir()
    (repo / "a.py").write_text("\n".join(f"x_{i} = {i}" for i in range(1, 20)) + "\n", encoding="utf-8")
    (repo / "pkg" / "a.py").write_text("y = 1\n", encoding="utf-8")
    cafe_path = repo / "caf\u00e9.py"
    cafe_path.write_text("val = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

    # 1. _parse_diff_added_by_file decodes Git C-quoted octal UTF-8 filenames
    quoted_diff = (
        'diff --git "a/caf\\303\\251.py" "b/caf\\303\\251.py"\n'
        '--- "a/caf\\303\\251.py"\n'
        '+++ "b/caf\\303\\251.py"\n'
        "@@ -1 +1 @@\n"
        "-val = 1\n"
        "+val = eval(x)\n"
    )
    added_map, touched = _parse_diff_added_by_file(quoted_diff)
    assert "caf\u00e9.py" in touched
    assert "eval(x)" in added_map["caf\u00e9.py"]

    # 2. _replace_exact_anchor_ref enforces left path boundary
    rewritten = _replace_exact_anchor_ref(
        "compare pkg/a.py:10-12 and sub_a.py:10-12 with a.py:10-12",
        "a.py",
        10,
        12,
        "a.py:12-14",
    )
    assert "pkg/a.py:10-12" in rewritten
    assert "sub_a.py:10-12" in rewritten
    assert "with a.py:12-14" in rewritten

    conn, _ = open_db(repo)
    with contextlib.closing(conn):
        # 3. hl_context_nudge with explicit diff_text & modified_files=None derives files from diff (no git calls!)
        hl_context_remember(
            conn,
            repo,
            category="invariant",
            content="FORBID_TOKEN:eval( MUST_TOUCH:required.py",
            anchor_spec="caf\u00e9.py:1-1",
        )
        orig_run_git = _run_git
        monkeypatch.setattr(
            "symwal.memory.context._run_git",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("git must not be called for explicit diff")),
        )
        monkeypatch.setattr(
            "symwal.memory.context._run_git_bytes",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("git bytes must not be called for explicit diff")),
        )
        nudge_res = hl_context_nudge(conn, repo, diff_text=quoted_diff, modified_files=None)
        assert any("eval(" in f for f in nudge_res)
        assert any("required.py" in f for f in nudge_res)

        # Workspace git diff --name-only -z handles UTF-8 filenames (`café.py`) cleanly
        monkeypatch.setattr("symwal.memory.context._run_git", orig_run_git)
        from symwal.config import _run_git_bytes

        monkeypatch.setattr("symwal.memory.context._run_git_bytes", _run_git_bytes)
        cafe_path.write_text("val = eval(99)\n", encoding="utf-8")
        ws_nudge = hl_context_nudge(conn, repo)
        assert any("eval(" in f for f in ws_nudge)
        assert any("required.py" in f for f in ws_nudge)

        # 4. hl_shift_span_memories preserves unrelated path suffix & stays atomic with BEGIN IMMEDIATE
        conn.execute("DELETE FROM memories")
        conn.commit()
        sp_m = hl_context_remember(
            conn,
            repo,
            category="span",
            content="keep pkg/a.py:10-12 and shift a.py:10-12",
            anchor_spec="a.py:10-12",
        )
        shift_trace: list[str] = []
        conn.set_trace_callback(shift_trace.append)
        try:
            hl_shift_span_memories(conn, repo, "a.py", edit_start=11, edit_end=11, line_delta=2)
        finally:
            conn.set_trace_callback(None)
        assert any(q.strip().upper().startswith("BEGIN IMMEDIATE") for q in shift_trace)
        assert any("STATUS='ACTIVE'" in q.upper() and "UPDATE MEMORIES" in q.upper() for q in shift_trace)
        row_sp = conn.execute("SELECT content, start_line, end_line FROM memories WHERE id = ?", (sp_m["id"],)).fetchone()
        assert row_sp is not None
        assert "pkg/a.py:10-12" in row_sp[0]
        assert "shift a.py:10-14" in row_sp[0]
        assert not conn.in_transaction

        # 5. hl_context_retrieve fetches >64 invariants without cap & bounds items[i]["content"] for small limit_tokens
        conn.execute("DELETE FROM memories")
        conn.commit()
        first_inv = hl_context_remember(
            conn, repo, category="invariant", content="OLDEST_INVARIANT_ZERO_CAP_CHECK_NEEDLE"
        )
        for idx in range(70):
            hl_context_remember(conn, repo, category="invariant", content=f"newer invariant number {idx}")
        ret_all = hl_context_retrieve(conn, repo, query="OLDEST_INVARIANT_ZERO_CAP_CHECK_NEEDLE", limit_tokens=500)
        assert any(it["id"] == first_inv["id"] for it in ret_all["items"])
        # Full content preserved when within budget
        matched_it = next(it for it in ret_all["items"] if it["id"] == first_inv["id"])
        assert matched_it["content"] == "OLDEST_INVARIANT_ZERO_CAP_CHECK_NEEDLE"

        # Small limit_tokens=1 bounds BOTH briefing and items[0]["content"] to <= 4 chars
        ret_tiny = hl_context_retrieve(conn, repo, query="*", include_state=False, limit_tokens=1)
        assert ret_tiny["briefing"] and len(ret_tiny["briefing"][0]) <= 4
        assert ret_tiny["items"] and len(str(ret_tiny["items"][0]["content"])) <= 4

        # 6. write_ticket_superseding acquires BEGIN IMMEDIATE BEFORE reading spec_state_hashes
        sql_trace: list[str] = []
        conn.set_trace_callback(sql_trace.append)
        try:
            write_ticket_superseding(conn, repo, {"work_items": "atomic ticket lock test"})
        finally:
            conn.set_trace_callback(None)
        begin_idx = next(i for i, q in enumerate(sql_trace) if q.strip().upper().startswith("BEGIN IMMEDIATE"))
        hash_read_idx = next(i for i, q in enumerate(sql_trace) if "spec_state_hashes" in q and "SELECT" in q.upper())
        assert begin_idx < hash_read_idx


def test_r03_l1a_non_utf8_posix_filenames_indexing_and_read_span(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Round-trip & distinctness of sqlite_safe_text / decode_sqlite_safe_text
    raw_ff = "pkg/" + os.fsdecode(b"mod_\xff.py")
    raw_fe = "pkg/" + os.fsdecode(b"mod_\xfe.py")
    raw_pct = "pkg/" + os.fsdecode(b"mod_100%_\xff.py")
    enc_ff = sqlite_safe_text(raw_ff)
    enc_fe = sqlite_safe_text(raw_fe)
    enc_pct = sqlite_safe_text(raw_pct)
    assert enc_ff != enc_fe
    assert enc_ff == "__symwal_surr__/pkg/mod_%FF.py"
    assert enc_fe == "__symwal_surr__/pkg/mod_%FE.py"
    assert enc_pct == "__symwal_surr__/pkg/mod_100%25_%FF.py"
    assert decode_sqlite_safe_text(enc_ff) == raw_ff
    assert decode_sqlite_safe_text(enc_fe) == raw_fe
    assert decode_sqlite_safe_text(enc_pct) == raw_pct
    assert sqlite_safe_text("pkg/plain_utf8_café.py") == "pkg/plain_utf8_café.py"
    assert decode_sqlite_safe_text("pkg/plain_utf8_café.py") == "pkg/plain_utf8_café.py"
    # Malformed __symwal_surr__/ strings fall back unchanged
    assert decode_sqlite_safe_text("__symwal_surr__/pkg/bad%ZZ.py") == "__symwal_surr__/pkg/bad%ZZ.py"
    assert decode_sqlite_safe_text("__symwal_surr__/pkg/trunc%F") == "__symwal_surr__/pkg/trunc%F"

    # 2. Create real non-UTF-8 POSIX filename on disk
    ws = tmp_path / "ws_r03_l1a"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    bad_name = os.fsdecode(b"mod_\xff.py")
    bad_path = pkg / bad_name
    try:
        bad_path.write_text("def surr_helper():\n    return 42\n", encoding="utf-8")
    except OSError as exc:
        pytest.skip(f"OS does not support non-UTF-8 POSIX filenames: {exc}")

    db_rel = sqlite_safe_text("pkg/" + bad_name)
    assert db_rel == "__symwal_surr__/pkg/mod_%FF.py"

    # 3. ensure_indexed on open_db connection handles non-UTF-8 filename without UnicodeEncodeError
    iso_tmp_1 = tmp_path / "tmp_r03_l1a_1"
    iso_tmp_1.mkdir()
    monkeypatch.setattr("symwal.db.tempfile.gettempdir", lambda: str(iso_tmp_1))
    conn1, _ = open_db(ws)
    with contextlib.closing(conn1):
        n_syms, _ = ensure_indexed(conn1, ws, force=True)
        assert n_syms >= 1
        assert conn1.execute("SELECT 1 FROM files WHERE filepath = ?", (db_rel,)).fetchone() is not None
        assert (
            conn1.execute(
                "SELECT 1 FROM symbols WHERE filepath = ? AND qualname = 'surr_helper'",
                (db_rel,),
            ).fetchone()
            is not None
        )
        # Incremental re-index succeeds cleanly too
        ensure_indexed(conn1, ws, force=False)

    # 4. _ensure_symwal_repo_indexed on repo DB connection handles non-UTF-8 filename without UnicodeEncodeError
    iso_tmp_2 = tmp_path / "tmp_r03_l1a_2"
    iso_tmp_2.mkdir()
    monkeypatch.setattr("symwal.db.tempfile.gettempdir", lambda: str(iso_tmp_2))
    conn2, _ = open_db(ws)
    with contextlib.closing(conn2):
        n_syms2, _, n_parsed2 = _ensure_symwal_repo_indexed(conn2, ws, force=True)
        assert n_syms2 >= 1 and n_parsed2 >= 1
        assert conn2.execute("SELECT 1 FROM files WHERE filepath = ?", (db_rel,)).fetchone() is not None
        assert (
            conn2.execute(
                "SELECT 1 FROM symbols WHERE filepath = ? AND qualname = 'surr_helper'",
                (db_rel,),
            ).fetchone()
            is not None
        )

    # 5. read_span (direct & cached wrapper) resolves encoded db_rel safely and enforces containment
    ast_cache._READ_SPAN_CACHE.clear()
    span = read_span(ws, db_rel, 1, 2)
    assert span == "1: def surr_helper():\n2:     return 42"
    fake_span_mod = types.SimpleNamespace(read_span=read_span)
    ast_cache._install_sw_core_ast_caches(fake_span_mod)
    ast_cache._READ_SPAN_CACHE.clear()
    assert fake_span_mod.read_span(ws, db_rel, 1, 2) == "1: def surr_helper():\n2:     return 42"
    # Containment guard still blocks traversal through __symwal_surr__/ decoding
    assert read_span(ws, "__symwal_surr__/../../etc/passwd", 1, 2) == ""
    assert read_span(ws, "__symwal_surr__//etc/passwd", 1, 2) == ""
    assert read_span(ws, "__symwal_surr__/pkg/null%00.py", 1, 2) == ""


def test_r03_l1b_jit_playbook_cache_skips_wildcard_imports(tmp_path: Path) -> None:
    from symwal.audit.jit_playbook import extract_jit_ast_playbook

    ws = tmp_path / "ws_r03_l1b"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    helper_pkg = pkg / "helper.py"
    helper_pkg.write_text("DROP_ME = 1\nKEEP_ME = 2\n", encoding="utf-8")
    (pkg / "use_wild.py").write_text(
        "from .helper import *\n\ndef f():\n    return DROP_ME\n",
        encoding="utf-8",
    )
    (pkg / "use_wild_nospace.py").write_text(
        "from .helper import*\n\ndef f():\n    return DROP_ME\n",
        encoding="utf-8",
    )
    helper_root = ws / "helper_root.py"
    helper_root.write_text("DROP_ME = 1\nKEEP_ME = 2\n", encoding="utf-8")
    (ws / "use_root_wild.py").write_text(
        "from helper_root import *\n\ndef f():\n    return DROP_ME\n",
        encoding="utf-8",
    )

    fake_mod = types.SimpleNamespace(extract_jit_ast_playbook=extract_jit_ast_playbook)
    ast_cache._install_sw_core_ast_caches(fake_mod)
    ast_cache._JIT_PLAYBOOK_CACHE.clear()
    ast_cache._JIT_FILE_SUMMARY_CACHE.clear()

    # Before edit: all three wildcard-importing files resolve DROP_ME cleanly and must NOT populate _JIT_PLAYBOOK_CACHE
    pb_wild_before = fake_mod.extract_jit_ast_playbook(ws, ["pkg/use_wild.py"])
    assert pb_wild_before == {}
    assert len(ast_cache._JIT_PLAYBOOK_CACHE) == 0

    pb_nospace_before = fake_mod.extract_jit_ast_playbook(ws, ["pkg/use_wild_nospace.py"])
    assert pb_nospace_before == {}
    assert len(ast_cache._JIT_PLAYBOOK_CACHE) == 0

    pb_root_before = fake_mod.extract_jit_ast_playbook(ws, ["use_root_wild.py"])
    assert pb_root_before == {}
    assert len(ast_cache._JIT_PLAYBOOK_CACHE) == 0

    # Non-wildcard clean file still caches normally
    (pkg / "plain.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
    assert fake_mod.extract_jit_ast_playbook(ws, ["pkg/plain.py"]) == {}
    assert len(ast_cache._JIT_PLAYBOOK_CACHE) == 1

    # Remove DROP_ME from helper modules WITHOUT touching the wildcard-importing files
    helper_pkg.write_text("KEEP_ME = 2\n", encoding="utf-8")
    helper_root.write_text("KEEP_ME = 2\n", encoding="utf-8")

    # Wrapped extract_jit_ast_playbook must immediately surface DROP_ME for all three cases
    pb_wild_after = fake_mod.extract_jit_ast_playbook(ws, ["pkg/use_wild.py"])
    assert "DROP_ME" in str(pb_wild_after)

    pb_nospace_after = fake_mod.extract_jit_ast_playbook(ws, ["pkg/use_wild_nospace.py"])
    assert "DROP_ME" in str(pb_nospace_after)

    pb_root_after = fake_mod.extract_jit_ast_playbook(ws, ["use_root_wild.py"])
    assert "DROP_ME" in str(pb_root_after)


# ---------------------------------------------------------------------------
# R04 P1 Regression Tests (Lens 1: L1-1 through L1-4)
# ---------------------------------------------------------------------------


def test_r04_l1_1_injective_surr_prefix_zero_collision_and_span_key_filepath(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Injectivity & colon-free encoding
    assert sqlite_safe_text("pkg/app.py") == "pkg/app.py"
    raw_surr = os.fsdecode(b"mod_\xff.py")
    enc_surr = sqlite_safe_text(raw_surr)
    assert enc_surr == "__symwal_surr__/mod_%FF.py"
    assert ":" not in enc_surr

    lit_prefixed = "__symwal_surr__/mod_%FF.py"
    enc_lit = sqlite_safe_text(lit_prefixed)
    assert enc_lit == "__symwal_surr__/__symwal_surr__/mod_%25FF.py"
    assert enc_lit != enc_surr
    assert ":" not in enc_lit
    assert decode_sqlite_safe_text(enc_surr) == raw_surr
    assert decode_sqlite_safe_text(enc_lit) == lit_prefixed

    raw_colon_surr = os.fsdecode(b"pkg/a:b_\xff.py")
    enc_colon_surr = sqlite_safe_text(raw_colon_surr)
    assert enc_colon_surr == "__symwal_surr__/pkg/a%3Ab_%FF.py"
    assert ":" not in enc_colon_surr
    assert decode_sqlite_safe_text(enc_colon_surr) == raw_colon_surr

    # 2. span_key_filepath preserves colons in filenames & handles __symwal_surr__/
    assert span_key_filepath("pkg/a:b.py:1-5") == "pkg/a:b.py"
    assert span_key_filepath("pkg/a:b.py") == "pkg/a:b.py"
    assert span_key_filepath("__symwal_surr__/pkg/mod_%FF.py:1-5") == "__symwal_surr__/pkg/mod_%FF.py"
    assert span_key_filepath("__symwal_surr__/pkg/mod_%FF.py") == "__symwal_surr__/pkg/mod_%FF.py"

    # 3. _invalidate_stale_seen_peeks evicts both colon-containing and __symwal_surr__/ paths
    iso_tmp_peek = tmp_path / "tmp_r04_peek"
    iso_tmp_peek.mkdir()
    monkeypatch.setattr("symwal.db.tempfile.gettempdir", lambda: str(iso_tmp_peek))
    peek_ws = tmp_path / "ws_r04_peek"
    peek_ws.mkdir()
    p_conn, _ = open_db(peek_ws)
    with contextlib.closing(p_conn):
        p_conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES ('seen_auto_peeks', ?)",
            (
                json.dumps(
                    [
                        "pkg/a:b.py:1-5",
                        "__symwal_surr__/pkg/mod_%FF.py:1-5",
                        "pkg/keep.py:1-5",
                    ]
                ),
            ),
        )
        p_conn.commit()
        _invalidate_stale_seen_peeks(p_conn, {"pkg/a:b.py", "__symwal_surr__/pkg/mod_%FF.py"})
        rem = json.loads(p_conn.execute("SELECT value FROM meta WHERE key='seen_auto_peeks'").fetchone()[0])
        assert rem == ["pkg/keep.py:1-5"]

    # 4. Zero-collision disk test: BOTH b"mod_\xff.py" AND b"__symwal_surr__/mod_%FF.py" on disk
    ws = tmp_path / "ws_r04_collide"
    ws.mkdir()
    try:
        (ws / raw_surr).write_text("def from_bytes():\n    return 1\n", encoding="utf-8")
    except OSError as exc:
        pytest.skip(f"OS does not support non-UTF-8 POSIX filenames: {exc}")
    lit_file = ws / "__symwal_surr__" / "mod_%FF.py"
    lit_file.parent.mkdir(parents=True, exist_ok=True)
    lit_file.write_text("def from_literal():\n    return 2\n", encoding="utf-8")

    iso_tmp_idx = tmp_path / "tmp_r04_collide"
    iso_tmp_idx.mkdir()
    monkeypatch.setattr("symwal.db.tempfile.gettempdir", lambda: str(iso_tmp_idx))
    conn, _ = open_db(ws)
    with contextlib.closing(conn):
        ensure_indexed(conn, ws, force=True)
        file_keys = {r[0] for r in conn.execute("SELECT filepath FROM files").fetchall()}
        assert enc_surr in file_keys
        assert enc_lit in file_keys
        assert len(file_keys) == 2

        sym_map = {
            r[0]: r[1] for r in conn.execute("SELECT filepath, qualname FROM symbols").fetchall()
        }
        assert sym_map[enc_surr] == "from_bytes"
        assert sym_map[enc_lit] == "from_literal"

    # Direct read_span + cached read_span + _hash_file_span each read the exact right file
    ast_cache._READ_SPAN_CACHE.clear()
    assert read_span(ws, enc_surr, 1, 2) == "1: def from_bytes():\n2:     return 1"
    assert read_span(ws, enc_lit, 1, 2) == "1: def from_literal():\n2:     return 2"

    fake_span_mod = types.SimpleNamespace(read_span=read_span)
    ast_cache._install_sw_core_ast_caches(fake_span_mod)
    ast_cache._READ_SPAN_CACHE.clear()
    assert fake_span_mod.read_span(ws, enc_surr, 1, 2) == "1: def from_bytes():\n2:     return 1"
    assert fake_span_mod.read_span(ws, enc_lit, 1, 2) == "1: def from_literal():\n2:     return 2"

    h_bytes = _hash_file_span(ws, enc_surr, 1, 2)
    h_lit = _hash_file_span(ws, enc_lit, 1, 2)
    assert h_bytes and h_lit and h_bytes != h_lit


def test_r04_l1_2_literal_greps_encode_non_utf8_paths(tmp_path: Path) -> None:
    ws = tmp_path / "ws_r04_grep"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    py_name = os.fsdecode(b"mod_\xff.py")
    js_name = os.fsdecode(b"mod_\xff.js")
    try:
        (pkg / py_name).write_text("GREP_SURR_NEEDLE_PY = 1\n", encoding="utf-8")
        (pkg / js_name).write_text("const GREP_SURR_NEEDLE_JS = 2;\n", encoding="utf-8")
    except OSError as exc:
        pytest.skip(f"OS does not support non-UTF-8 POSIX filenames: {exc}")

    fast_hits = fast_literal_grep(ws, ["GREP_SURR_NEEDLE_PY", "GREP_SURR_NEEDLE_JS"], limit=10)
    assert len(fast_hits) == 2
    for hit in fast_hits:
        hit.encode("utf-8")  # must be valid UTF-8 (no lone surrogates)
    assert any(h.startswith("__symwal_surr__/pkg/mod_%FF.py:1:") for h in fast_hits)
    assert any(h.startswith("__symwal_surr__/pkg/mod_%FF.js:1:") for h in fast_hits)

    # Single-file path_prefix in fast_literal_grep also emits valid UTF-8 __symwal_surr__/
    single_hits = fast_literal_grep(
        ws, ["GREP_SURR_NEEDLE_PY"], path_prefix="__symwal_surr__/pkg/mod_%FF.py", limit=5
    )
    assert single_hits == ["__symwal_surr__/pkg/mod_%FF.py:1: GREP_SURR_NEEDLE_PY = 1"]

    poly_hits = _polyglot_literal_grep(ws, ["GREP_SURR_NEEDLE_PY", "GREP_SURR_NEEDLE_JS"], limit=10)
    assert len(poly_hits) == 2
    for hit in poly_hits:
        hit.encode("utf-8")
    assert any(h.startswith("__symwal_surr__/pkg/mod_%FF.py:1:") for h in poly_hits)
    assert any(h.startswith("__symwal_surr__/pkg/mod_%FF.js:1:") for h in poly_hits)


def test_r04_l1_3_hl_shift_span_memories_handles_surrogate_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    iso_tmp = tmp_path / "tmp_r04_shift"
    iso_tmp.mkdir()
    monkeypatch.setattr("symwal.db.tempfile.gettempdir", lambda: str(iso_tmp))

    ws = tmp_path / "ws_r04_shift"
    pkg = ws / "pkg"
    pkg.mkdir(parents=True)
    raw_name = os.fsdecode(b"mod_\xff.py")
    raw_rel = f"pkg/{raw_name}"
    enc_rel = sqlite_safe_text(raw_rel)
    assert enc_rel == "__symwal_surr__/pkg/mod_%FF.py"
    try:
        (pkg / raw_name).write_text(
            "\n".join(f"line_{i} = {i}" for i in range(1, 21)) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        pytest.skip(f"OS does not support non-UTF-8 POSIX filenames: {exc}")

    conn, _ = open_db(ws)
    with contextlib.closing(conn):
        # Remember anchored span using raw surrogate path (stored safely as enc_rel)
        m_overlap = hl_context_remember(
            conn, ws, category="span", content=f"overlap {enc_rel}:2-4", anchor_spec=f"{raw_rel}:2-4"
        )
        m_below = hl_context_remember(
            conn, ws, category="span", content=f"below {enc_rel}:10-12", anchor_spec=f"{enc_rel}:10-12"
        )
        assert m_overlap["ok"] is True and m_overlap["span_hash"]
        assert m_below["ok"] is True and m_below["span_hash"]

        # Shift using RAW os.fsdecode(b"pkg/mod_\xff.py") -> zero UnicodeEncodeError
        shifted_raw = hl_shift_span_memories(conn, ws, raw_rel, edit_start=3, edit_end=3, line_delta=2)
        assert shifted_raw == 1
        row_ov = conn.execute(
            "SELECT content, start_line, end_line, span_hash FROM memories WHERE id = ?",
            (m_overlap["id"],),
        ).fetchone()
        assert row_ov is not None and row_ov[1] == 2 and row_ov[2] == 6 and row_ov[3]
        assert f"{enc_rel}:2-6" in row_ov[0]

        active_below = conn.execute(
            "SELECT content, anchor_path, start_line, end_line, span_hash FROM memories "
            "WHERE status='ACTIVE' AND anchor_path=? AND start_line=12",
            (enc_rel,),
        ).fetchone()
        assert active_below is not None
        assert active_below[1] == enc_rel and active_below[2] == 12 and active_below[3] == 14
        assert active_below[4]
        assert f"{enc_rel}:12-14" in active_below[0]

        # Shift again using ENCODED "__symwal_surr__/pkg/mod_%FF.py" -> also works with zero collision/error
        shifted_enc = hl_shift_span_memories(conn, ws, enc_rel, edit_start=1, edit_end=1, line_delta=1)
        assert shifted_enc >= 1


def test_r04_l1_4_jit_playbook_cache_scans_beyond_first_12_and_colon_paths(tmp_path: Path) -> None:
    from symwal.audit.jit_playbook import extract_jit_ast_playbook

    ws = tmp_path / "ws_r04_l1_4"
    ws.mkdir()
    helper = ws / "helper.py"
    helper.write_text("DROP_ME = 1\nKEEP_ME = 2\n", encoding="utf-8")

    variant_rels: list[str] = []
    for i in range(12):
        v_rel = f"v_py3{i}.py"
        (ws / v_rel).write_text(f"def v_{i}():\n    return {i}\n", encoding="utf-8")
        variant_rels.append(v_rel)

    use_file = ws / "use.py"
    use_file.write_text("from helper import *\n\ndef run():\n    return DROP_ME\n", encoding="utf-8")

    fake_mod = types.SimpleNamespace(extract_jit_ast_playbook=extract_jit_ast_playbook)
    ast_cache._install_sw_core_ast_caches(fake_mod)
    ast_cache._JIT_PLAYBOOK_CACHE.clear()
    ast_cache._JIT_FILE_SUMMARY_CACHE.clear()

    all_13 = [*variant_rels, "use.py"]
    pb_before = fake_mod.extract_jit_ast_playbook(ws, all_13)
    assert pb_before == {}
    assert len(ast_cache._JIT_PLAYBOOK_CACHE) == 0

    # Remove DROP_ME from helper.py WITHOUT touching use.py -> must surface immediately
    helper.write_text("KEEP_ME = 2\n", encoding="utf-8")
    pb_after = fake_mod.extract_jit_ast_playbook(ws, all_13)
    assert "DROP_ME" in str(pb_after)

    # >48 .py files bypasses _JIT_PLAYBOOK_CACHE completely
    many_rels: list[str] = []
    for i in range(50):
        m_rel = f"many_{i:02d}.py"
        (ws / m_rel).write_text(f"X_{i} = {i}\n", encoding="utf-8")
        many_rels.append(m_rel)
    ast_cache._JIT_PLAYBOOK_CACHE.clear()
    fake_mod.extract_jit_ast_playbook(ws, many_rels)
    assert len(ast_cache._JIT_PLAYBOOK_CACHE) == 0

    # Colon-containing filename with trailing span parses without breaking filepath
    colon_file = ws / "a:b.py"
    try:
        colon_file.write_text("def ok_colon():\n    return 1\n", encoding="utf-8")
    except OSError:
        return
    ast_cache._JIT_PLAYBOOK_CACHE.clear()
    assert fake_mod.extract_jit_ast_playbook(ws, ["a:b.py:1-2"]) == {}
    assert len(ast_cache._JIT_PLAYBOOK_CACHE) == 1


def test_r05_l1_1_deleted_surr_no_literal_fallback_and_certify_literal_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    iso_tmp = tmp_path / "tmp_r05_l1_1"
    iso_tmp.mkdir()
    monkeypatch.setattr("symwal.db.tempfile.gettempdir", lambda: str(iso_tmp))

    # 1. Canonical predicate distinguishes canonical keys from non-canonical literal paths
    raw_surr = os.fsdecode(b"mod_\xff.py")
    enc_surr = sqlite_safe_text(raw_surr)
    assert enc_surr == "__symwal_surr__/mod_%FF.py"
    assert is_canonical_sqlite_safe_path(enc_surr) is True
    assert is_canonical_sqlite_safe_path("__symwal_surr__/__symwal_surr__/foo.py") is True
    assert is_canonical_sqlite_safe_path("__symwal_surr__/foo.py") is False
    assert is_canonical_sqlite_safe_path("__symwal_surr__/pkg/mod.py") is False
    assert is_canonical_sqlite_safe_path("pkg/mod.py") is False

    # 2. Deleted b"mod_\xff.py" with surviving literal __symwal_surr__/mod_%FF.py NEVER falls back
    ws_del = tmp_path / "ws_r05_del"
    ws_del.mkdir()
    surr_path = ws_del / raw_surr
    try:
        surr_path.write_text("def from_bytes():\n    return 1\n", encoding="utf-8")
    except OSError as exc:
        pytest.skip(f"OS does not support non-UTF-8 POSIX filenames: {exc}")
    lit_shadow = ws_del / "__symwal_surr__" / "mod_%FF.py"
    lit_shadow.parent.mkdir(parents=True, exist_ok=True)
    # Give identical content so a wrongful fallback would even match the SHA-256 hash!
    lit_shadow.write_text("def from_bytes():\n    return 1\n", encoding="utf-8")

    conn_del, _ = open_db(ws_del)
    with contextlib.closing(conn_del):
        mem = hl_context_remember(
            conn_del, ws_del, category="span", content="surr_span_marker", anchor_spec=f"{raw_surr}:1-2"
        )
        assert mem["ok"] is True
        assert mem["anchor"] == f"{enc_surr}:1-2"
        assert mem["span_hash"]

        # Delete the real non-UTF-8 file while literal __symwal_surr__/mod_%FF.py survives
        surr_path.unlink()
        ast_cache._READ_SPAN_CACHE.clear()
        assert read_span(ws_del, enc_surr, 1, 2) == ""
        fake_mod = types.SimpleNamespace(read_span=read_span)
        ast_cache._install_sw_core_ast_caches(fake_mod)
        assert fake_mod.read_span(ws_del, enc_surr, 1, 2) == ""
        assert _hash_file_span(ws_del, enc_surr, 1, 2) == ""

        ret = hl_context_retrieve(conn_del, ws_del, query="surr_span_marker", limit_tokens=400)
        by_id = {it["id"]: it for it in ret["items"]}
        assert by_id[mem["id"]]["drift_status"] == "STALE_DRIFT"

    # 3. Literal __symwal_surr__/foo.py alongside foo.py: certify_span & check_certified_spans stay isolated
    ws_lit = tmp_path / "ws_r05_lit"
    ws_lit.mkdir()
    plain_foo = ws_lit / "foo.py"
    plain_foo.write_text("PLAIN = 1\nVAL = 2\n", encoding="utf-8")
    lit_foo = ws_lit / "__symwal_surr__" / "foo.py"
    lit_foo.parent.mkdir(parents=True, exist_ok=True)
    lit_foo.write_text("LITERAL = 10\nVAL = 20\n", encoding="utf-8")

    conn_lit, _ = open_db(ws_lit)
    with contextlib.closing(conn_lit):
        cert = certify_span(conn_lit, ws_lit, "__symwal_surr__/foo.py:1-2", note="literal_only")
        assert cert["ok"] is True
        assert cert["certified"] == "__symwal_surr__/__symwal_surr__/foo.py:1-2"
        assert cert["span_hash"] == _hash_file_span(ws_lit, "__symwal_surr__/__symwal_surr__/foo.py", 1, 2)
        assert cert["span_hash"] != _hash_file_span(ws_lit, "foo.py", 1, 2)

        # Mutating plain foo.py must NOT trigger drift on literal __symwal_surr__/foo.py
        plain_foo.write_text("PLAIN = 999\nVAL = 2\n", encoding="utf-8")
        assert check_certified_spans(conn_lit, ws_lit) == []

        # Mutating literal __symwal_surr__/foo.py MUST trigger drift
        lit_foo.write_text("LITERAL = 999\nVAL = 20\n", encoding="utf-8")
        drifted = check_certified_spans(conn_lit, ws_lit)
        assert len(drifted) == 1
        assert "__symwal_surr__/__symwal_surr__/foo.py:1-2" in drifted[0]

        # Colon-containing filename certify_span works & still rejects malformed spans
        colon_f = ws_lit / "a:b.py"
        try:
            colon_f.write_text("C1 = 1\nC2 = 2\n", encoding="utf-8")
        except OSError:
            return
        c_ok = certify_span(conn_lit, ws_lit, "a:b.py:1-2")
        assert c_ok["ok"] is True and c_ok["certified"] == "a:b.py:1-2"
        c_bad = certify_span(conn_lit, ws_lit, "a:b.py:bad")
        assert c_bad["ok"] is False and "Malformed span syntax" in str(c_bad["error"])


def test_r05_l1_2_context_nudge_matches_encoded_anchor_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    iso_tmp = tmp_path / "tmp_r05_l1_2"
    iso_tmp.mkdir()
    monkeypatch.setattr("symwal.db.tempfile.gettempdir", lambda: str(iso_tmp))

    repo = tmp_path / "repo_r05_nudge"
    _git_init(repo)
    (repo / "pkg").mkdir(parents=True)
    raw_surr_name = os.fsdecode(b"mod_\xff.py")
    raw_surr_rel = f"pkg/{raw_surr_name}"
    surr_file = repo / "pkg" / raw_surr_name
    try:
        surr_file.write_text("def safe_a():\n    return 1\n", encoding="utf-8")
    except OSError as exc:
        pytest.skip(f"OS does not support non-UTF-8 POSIX filenames: {exc}")

    lit_app = repo / "__symwal_surr__" / "app.py"
    lit_app.parent.mkdir(parents=True, exist_ok=True)
    lit_app.write_text("def safe_b():\n    return 2\n", encoding="utf-8")

    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

    conn, _ = open_db(repo)
    with contextlib.closing(conn):
        inv_surr = hl_context_remember(
            conn,
            repo,
            category="invariant",
            content="FORBID_TOKEN:DANGEROUS_CALL",
            anchor_spec=f"{raw_surr_rel}:1-2",
        )
        inv_lit = hl_context_remember(
            conn,
            repo,
            category="invariant",
            content="FORBID_TOKEN:DANGEROUS_CALL",
            anchor_spec="__symwal_surr__/app.py:1-2",
        )
        assert inv_surr["ok"] is True
        assert inv_surr["anchor"] == "__symwal_surr__/pkg/mod_%FF.py:1-2"
        assert inv_lit["ok"] is True
        assert inv_lit["anchor"] == "__symwal_surr__/__symwal_surr__/app.py:1-2"

        # 1. Mutate ONLY non-UTF-8 file with DANGEROUS_CALL -> real git diff caught by nudge
        surr_file.write_text("def safe_a():\n    return DANGEROUS_CALL()\n", encoding="utf-8")
        findings_surr = hl_context_nudge(conn, repo)
        assert any("DANGEROUS_CALL" in msg for msg in findings_surr)

        # Restore non-UTF-8 file, mutate ONLY literal __symwal_surr__/app.py -> caught by nudge
        surr_file.write_text("def safe_a():\n    return 1\n", encoding="utf-8")
        lit_app.write_text("def safe_b():\n    return DANGEROUS_CALL()\n", encoding="utf-8")
        findings_lit = hl_context_nudge(conn, repo)
        assert any("DANGEROUS_CALL" in msg for msg in findings_lit)


def test_r05_l1_3_bundle_deduplicates_colon_filename_peeks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    iso_tmp = tmp_path / "tmp_r05_l1_3"
    iso_tmp.mkdir()
    monkeypatch.setattr("symwal.db.tempfile.gettempdir", lambda: str(iso_tmp))

    repo = tmp_path / "repo_r05_colon"
    (repo / "pkg").mkdir(parents=True)
    colon_file = repo / "pkg" / "a:b.py"
    try:
        colon_file.write_text("def colon_unique_target():\n    return 42\n", encoding="utf-8")
    except OSError as exc:
        pytest.skip(f"OS does not support colon filenames: {exc}")

    conn, _ = open_db(repo)
    with contextlib.closing(conn):
        ensure_indexed(conn, repo, force=True)
        b1 = bundle_mod.query_compound_bundle(conn, repo, "colon_unique_target")
        assert any(k == "pkg/a:b.py:1-2" for k in b1["auto_peek"])
        assert "already_shown_in_prior_init" not in b1

        b2 = bundle_mod.query_compound_bundle(conn, repo, "colon_unique_target")
        assert not any(k.startswith("pkg/a:b.py:") for k in b2["auto_peek"])
        assert "pkg/a:b.py:1-2" in b2.get("already_shown_in_prior_init", [])


# ---------------------------------------------------------------------------
# R06 P1 Regression Tests (Lens 1: L1-1 through L1-4)
# ---------------------------------------------------------------------------


def test_r06_l1_1_hl_shift_span_memories_uses_canonical_predicate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    iso_tmp = tmp_path / "tmp_r06_l1_1"
    iso_tmp.mkdir()
    monkeypatch.setattr("symwal.db.tempfile.gettempdir", lambda: str(iso_tmp))

    # 1. Literal __symwal_surr__/foo.py alongside plain foo.py
    ws_lit = tmp_path / "ws_r06_lit"
    ws_lit.mkdir()
    lines_txt = "\n".join(f"line_{i} = {i}" for i in range(1, 21)) + "\n"
    (ws_lit / "foo.py").write_text(lines_txt, encoding="utf-8")
    lit_foo = ws_lit / "__symwal_surr__" / "foo.py"
    lit_foo.parent.mkdir(parents=True, exist_ok=True)
    lit_foo.write_text(lines_txt, encoding="utf-8")

    enc_lit_foo = sqlite_safe_text("__symwal_surr__/foo.py")
    assert enc_lit_foo == "__symwal_surr__/__symwal_surr__/foo.py"

    conn_lit, _ = open_db(ws_lit)
    with contextlib.closing(conn_lit):
        m_plain = hl_context_remember(
            conn_lit, ws_lit, category="span", content="plain span foo.py:10-12", anchor_spec="foo.py:10-12"
        )
        m_lit = hl_context_remember(
            conn_lit,
            ws_lit,
            category="span",
            content=f"literal span {enc_lit_foo}:10-12",
            anchor_spec="__symwal_surr__/foo.py:10-12",
        )
        assert m_plain["ok"] is True and m_lit["ok"] is True
        assert m_lit["anchor"] == f"{enc_lit_foo}:10-12"

        shifted = hl_shift_span_memories(
            conn_lit, ws_lit, "__symwal_surr__/foo.py", edit_start=2, edit_end=2, line_delta=3
        )
        assert shifted == 1

        plain_row = conn_lit.execute(
            "SELECT status, start_line, end_line FROM memories WHERE id = ?", (m_plain["id"],)
        ).fetchone()
        assert plain_row == ("ACTIVE", 10, 12)

        lit_active = conn_lit.execute(
            "SELECT start_line, end_line, content FROM memories WHERE status='ACTIVE' AND anchor_path=?",
            (enc_lit_foo,),
        ).fetchone()
        assert lit_active is not None
        assert (lit_active[0], lit_active[1]) == (13, 15)
        assert f"{enc_lit_foo}:13-15" in lit_active[2]

    # 2. Deleted non-UTF-8 b"mod_\xff.py" alongside surviving literal __symwal_surr__/mod_%FF.py
    ws_del = tmp_path / "ws_r06_del"
    ws_del.mkdir()
    raw_surr = os.fsdecode(b"mod_\xff.py")
    enc_surr = sqlite_safe_text(raw_surr)
    enc_lit_shadow = sqlite_safe_text("__symwal_surr__/mod_%FF.py")
    assert enc_surr == "__symwal_surr__/mod_%FF.py"
    assert enc_lit_shadow == "__symwal_surr__/__symwal_surr__/mod_%25FF.py"

    surr_path = ws_del / raw_surr
    try:
        surr_path.write_text(lines_txt, encoding="utf-8")
    except OSError as exc:
        pytest.skip(f"OS does not support non-UTF-8 POSIX filenames: {exc}")
    lit_shadow = ws_del / "__symwal_surr__" / "mod_%FF.py"
    lit_shadow.parent.mkdir(parents=True, exist_ok=True)
    lit_shadow.write_text(lines_txt, encoding="utf-8")

    conn_del, _ = open_db(ws_del)
    with contextlib.closing(conn_del):
        m_surr = hl_context_remember(
            conn_del, ws_del, category="span", content=f"surr span {enc_surr}:10-12", anchor_spec=f"{raw_surr}:10-12"
        )
        m_shadow = hl_context_remember(
            conn_del,
            ws_del,
            category="span",
            content=f"shadow span {enc_lit_shadow}:10-12",
            anchor_spec=f"{enc_lit_shadow}:10-12",
        )
        assert m_surr["anchor"] == f"{enc_surr}:10-12"
        assert m_shadow["anchor"] == f"{enc_lit_shadow}:10-12"

        # Delete real non-UTF-8 file while literal __symwal_surr__/mod_%FF.py survives
        surr_path.unlink()
        shifted_del = hl_shift_span_memories(conn_del, ws_del, enc_surr, edit_start=2, edit_end=2, line_delta=4)
        assert shifted_del == 1

        # Canonical enc_surr shifted to 14-16; surviving literal shadow untouched at 10-12
        surr_active = conn_del.execute(
            "SELECT start_line, end_line FROM memories WHERE status='ACTIVE' AND anchor_path=?",
            (enc_surr,),
        ).fetchone()
        assert surr_active == (14, 16)

        shadow_row = conn_del.execute(
            "SELECT status, start_line, end_line FROM memories WHERE id = ?", (m_shadow["id"],)
        ).fetchone()
        assert shadow_row == ("ACTIVE", 10, 12)


def test_r06_l1_2_hl_context_nudge_no_raw_key_aliasing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    iso_tmp = tmp_path / "tmp_r06_l1_2"
    iso_tmp.mkdir()
    monkeypatch.setattr("symwal.db.tempfile.gettempdir", lambda: str(iso_tmp))

    repo = tmp_path / "repo_r06_nudge"
    _git_init(repo)
    raw_surr = os.fsdecode(b"mod_\xff.py")
    surr_file = repo / raw_surr
    try:
        surr_file.write_text("def safe_surr():\n    return 1\n", encoding="utf-8")
    except OSError as exc:
        pytest.skip(f"OS does not support non-UTF-8 POSIX filenames: {exc}")

    lit_shadow = repo / "__symwal_surr__" / "mod_%FF.py"
    lit_shadow.parent.mkdir(parents=True, exist_ok=True)
    lit_shadow.write_text("def safe_shadow():\n    return 2\n", encoding="utf-8")

    lit_app = repo / "__symwal_surr__" / "app.py"
    lit_app.write_text("APP = 1\n", encoding="utf-8")

    dbl_app = repo / "__symwal_surr__" / "__symwal_surr__" / "app.py"
    dbl_app.parent.mkdir(parents=True, exist_ok=True)
    dbl_app.write_text("DBL = 1\n", encoding="utf-8")

    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

    conn, _ = open_db(repo)
    with contextlib.closing(conn):
        inv_forbid = hl_context_remember(
            conn,
            repo,
            category="invariant",
            content="FORBID_TOKEN:DANGER",
            anchor_spec=f"{raw_surr}:1-2",
        )
        inv_touch = hl_context_remember(
            conn,
            repo,
            category="invariant",
            content="MUST_TOUCH:__symwal_surr__/app.py",
        )
        assert inv_forbid["ok"] is True and inv_forbid["anchor"] == "__symwal_surr__/mod_%FF.py:1-2"
        assert inv_touch["ok"] is True

        # 1. Editing ONLY literal __symwal_surr__/mod_%FF.py (adding DANGER) and __symwal_surr__/__symwal_surr__/app.py
        #    must NOT trigger FORBID_TOKEN:DANGER for b"mod_\xff.py" AND must NOT satisfy MUST_TOUCH:__symwal_surr__/app.py.
        lit_shadow.write_text("def safe_shadow():\n    return DANGER()\n", encoding="utf-8")
        dbl_app.write_text("DBL = 2\n", encoding="utf-8")
        findings_alias = hl_context_nudge(conn, repo)
        assert not any("DANGER" in msg for msg in findings_alias)
        assert any("__symwal_surr__/app.py" in msg for msg in findings_alias)

        # 2. Restoring shadow/dbl and editing real b"mod_\xff.py" (adding DANGER) + real __symwal_surr__/app.py
        #    MUST catch FORBID_TOKEN:DANGER AND MUST satisfy MUST_TOUCH:__symwal_surr__/app.py.
        lit_shadow.write_text("def safe_shadow():\n    return 2\n", encoding="utf-8")
        dbl_app.write_text("DBL = 1\n", encoding="utf-8")
        surr_file.write_text("def safe_surr():\n    return DANGER()\n", encoding="utf-8")
        lit_app.write_text("APP = 2\n", encoding="utf-8")
        findings_real = hl_context_nudge(conn, repo)
        assert any("DANGER" in msg for msg in findings_real)
        assert not any("__symwal_surr__/app.py" in msg for msg in findings_real)


def test_r06_l1_3_certify_span_accepts_contained_absolute_workspace_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    iso_tmp = tmp_path / "tmp_r06_l1_3"
    iso_tmp.mkdir()
    monkeypatch.setattr("symwal.db.tempfile.gettempdir", lambda: str(iso_tmp))

    root = tmp_path / "ws_r06_abs"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "a.py").write_text("A = 1\nB = 2\nC = 3\n", encoding="utf-8")
    (root / "foo.py").write_text("PLAIN_FOO = 1\n", encoding="utf-8")
    (root / " foo.py").write_text("LEADING_SPACE_FOO = 2\n", encoding="utf-8")

    outside = tmp_path / "outside_r06"
    outside.mkdir()
    (outside / "secret.py").write_text("SECRET = 1\nVAL = 2\n", encoding="utf-8")

    # _resolve_repo_path preserves leading space instead of stripping to "foo.py"
    root_res = root.resolve()
    res_space = _resolve_repo_path(root_res, " foo.py")
    assert res_space is not None
    assert res_space[0] == " foo.py"
    assert res_space[1] == (root_res / " foo.py").resolve()
    assert res_space[1] != (root_res / "foo.py").resolve()
    assert _resolve_repo_path(root_res, "   ") is None

    # _parse_anchor_spec preserves canonical keys ending with a trailing space
    raw_trail_space = os.fsdecode(b"mod_\xff ")
    enc_trail_space = sqlite_safe_text(raw_trail_space)
    try:
        (root / raw_trail_space).write_text("TRAIL_1 = 1\nTRAIL_2 = 2\n", encoding="utf-8")
        ap_ts, sl_ts, el_ts, sh_ts = _parse_anchor_spec(root, f"{enc_trail_space}:1-2")
        assert (ap_ts, sl_ts, el_ts) == (enc_trail_space, 1, 2)
        assert sh_ts
    except OSError:
        pass

    conn, _ = open_db(root)
    with contextlib.closing(conn):
        # Contained absolute path with explicit span
        c_abs = certify_span(conn, root, f"{root}/pkg/a.py:1-2", note="abs_span")
        assert c_abs["ok"] is True
        assert c_abs["certified"] == "pkg/a.py:1-2"

        # Outside absolute path & repo root directory itself are rejected
        c_out = certify_span(conn, root, f"{outside}/secret.py:1-2")
        assert c_out["ok"] is False and "Path outside workspace" in str(c_out["error"])
        c_out_plain = certify_span(conn, root, f"{outside}/secret.py")
        assert c_out_plain["ok"] is False and "Path outside workspace" in str(c_out_plain["error"])
        c_root = certify_span(conn, root, str(root))
        assert c_root["ok"] is False and "Path outside workspace" in str(c_root["error"])

        # Contained absolute path containing a colon without explicit span
        colon_file = root / "pkg" / "a:b.py"
        try:
            colon_file.write_text("COL_1 = 1\nCOL_2 = 2\n", encoding="utf-8")
        except OSError:
            return
        c_colon = certify_span(conn, root, f"{root}/pkg/a:b.py")
        assert c_colon["ok"] is True
        assert c_colon["certified"] == "pkg/a:b.py:1-2"


def test_r06_l1_4_strip_span_key_and_bundle_preserve_numeric_colon_filenames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    iso_tmp = tmp_path / "tmp_r06_l1_4"
    iso_tmp.mkdir()
    monkeypatch.setattr("symwal.db.tempfile.gettempdir", lambda: str(iso_tmp))

    # 1. Direct _strip_span_key unit checks for numeric-colon filenames & parenthesized suffixes
    assert _strip_span_key("pkg/lib:2025 report.py:1-2 | foo") == "pkg/lib:2025 report.py:1-2"
    assert _strip_span_key("pkg/lib:2025 report.py:1-2 (body:2-2) | foo") == "pkg/lib:2025 report.py:1-2"
    assert _strip_span_key("tests/test_case:2025 report.py:1-2 | bar") == "tests/test_case:2025 report.py:1-2"
    assert _strip_span_key("tests/test_case:2025 report.py:1-2 (note)") == "tests/test_case:2025 report.py:1-2"

    # 2. Bundle init_test_files and PPR bridge auto_peek preserve numeric-colon filenames
    repo = tmp_path / "repo_r06_numcolon"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "pkg" / "entry.py").write_text(
        "def launch_quarterly_report():\n    return compute_ledger_bridge()\n",
        encoding="utf-8",
    )
    try:
        (repo / "pkg" / "lib:2025 report.py").write_text(
            "def compute_ledger_bridge():\n    return 2025\n",
            encoding="utf-8",
        )
        (repo / "tests" / "test_case:2025 report.py").write_text(
            "def test_launch_quarterly_report():\n    assert launch_quarterly_report() == 2025\n",
            encoding="utf-8",
        )
    except OSError as exc:
        pytest.skip(f"OS does not support colon/space filenames: {exc}")

    conn, _ = open_db(repo)
    with contextlib.closing(conn):
        ensure_indexed(conn, repo, force=True)
        b = bundle_mod.query_compound_bundle(conn, repo, "launch_quarterly_report")

        # PPR bridge auto-peek must resolve the full filename (not truncated to pkg/lib:2025)
        assert any("pkg/lib:2025 report.py:1-2" in s for s in b["ppr_bridge_symbols"])
        assert "pkg/lib:2025 report.py:1-2" in b["auto_peek"]
        assert "compute_ledger_bridge" in b["auto_peek"]["pkg/lib:2025 report.py:1-2"]

        # init_test_files must preserve the full numeric-colon test filename
        init_tfs = json.loads(
            conn.execute("SELECT value FROM meta WHERE key='init_test_files'").fetchone()[0]
        )
        assert "tests/test_case:2025 report.py" in init_tfs


def test_r07_l1_1_hl_context_nudge_caller_supplied_raw_modified_files_and_percent_must_touch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    iso_tmp = tmp_path / "tmp_r07_l1_1"
    iso_tmp.mkdir()
    monkeypatch.setattr("symwal.db.tempfile.gettempdir", lambda: str(iso_tmp))

    repo = tmp_path / "repo_r07_l1_1"
    _git_init(repo)
    raw_surr = os.fsdecode(b"mod_\xff.py")
    surr_file = repo / raw_surr
    try:
        surr_file.write_text("def handler():\n    return 1\n", encoding="utf-8")
    except OSError as exc:
        pytest.skip(f"OS does not support non-UTF-8 POSIX filenames: {exc}")

    lit_shadow = repo / "__symwal_surr__" / "mod_%FF.py"
    lit_shadow.parent.mkdir(parents=True, exist_ok=True)
    lit_shadow.write_text("SHADOW = 1\n", encoding="utf-8")

    lit_app = repo / "__symwal_surr__" / "app.py"
    lit_app.write_text("APP = 1\n", encoding="utf-8")

    dbl_app = repo / "__symwal_surr__" / "__symwal_surr__" / "app.py"
    dbl_app.parent.mkdir(parents=True, exist_ok=True)
    dbl_app.write_text("DBL = 1\n", encoding="utf-8")

    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

    enc_surr = sqlite_safe_text(raw_surr)
    assert enc_surr == "__symwal_surr__/mod_%FF.py"

    conn, _ = open_db(repo)
    with contextlib.closing(conn):
        inv_guard = hl_context_remember(
            conn,
            repo,
            category="invariant",
            content="MUST_CONTAIN:REQUIRED_GUARD",
            anchor_spec=f"{raw_surr}:1-2",
        )
        inv_touch_app = hl_context_remember(
            conn,
            repo,
            category="invariant",
            content="MUST_TOUCH:__symwal_surr__/app.py",
        )
        inv_touch_surr = hl_context_remember(
            conn,
            repo,
            category="invariant",
            content="MUST_TOUCH:__symwal_surr__/mod_%FF.py",
        )
        assert inv_guard["ok"] is True and inv_guard["anchor"] == "__symwal_surr__/mod_%FF.py:1-2"
        assert inv_touch_app["ok"] is True
        assert inv_touch_surr["ok"] is True

        raw_diff = (
            "diff --git a/__symwal_surr__/mod_%FF.py b/__symwal_surr__/mod_%FF.py\n"
            "--- a/__symwal_surr__/mod_%FF.py\n"
            "+++ b/__symwal_surr__/mod_%FF.py\n"
            "@@ -1 +1 @@\n"
            "-SHADOW = 1\n"
            "+SHADOW = 2\n"
            "diff --git a/__symwal_surr__/__symwal_surr__/app.py b/__symwal_surr__/__symwal_surr__/app.py\n"
            "--- a/__symwal_surr__/__symwal_surr__/app.py\n"
            "+++ b/__symwal_surr__/__symwal_surr__/app.py\n"
            "@@ -1 +1 @@\n"
            "-DBL = 1\n"
            "+DBL = 2\n"
        )
        findings_raw = hl_context_nudge(
            conn,
            repo,
            diff_text=raw_diff,
            modified_files=[
                "__symwal_surr__/mod_%FF.py",
                "__symwal_surr__/__symwal_surr__/app.py",
            ],
        )
        # Missing MUST_TOUCH:__symwal_surr__/app.py and MUST_TOUCH:__symwal_surr__/mod_%FF.py are both flagged
        assert any("'__symwal_surr__/app.py'" in msg for msg in findings_raw)
        assert any("'__symwal_surr__/mod_%FF.py'" in msg for msg in findings_raw)
        # MUST_CONTAIN:REQUIRED_GUARD anchored to untouched b"mod_\xff.py" must NOT false-positive
        assert not any("REQUIRED_GUARD" in msg for msg in findings_raw)

        # Editing real b"mod_\xff.py" (with REQUIRED_GUARD) satisfies MUST_TOUCH:__symwal_surr__/mod_%FF.py
        surr_diff = (
            f"diff --git a/{raw_surr} b/{raw_surr}\n"
            f"--- a/{raw_surr}\n"
            f"+++ b/{raw_surr}\n"
            "@@ -1,2 +1,2 @@\n"
            " def handler():\n"
            "-    return 1\n"
            "+    return REQUIRED_GUARD\n"
        )
        findings_sat = hl_context_nudge(
            conn,
            repo,
            diff_text=surr_diff,
            modified_files=[raw_surr, "__symwal_surr__/app.py"],
        )
        assert not any("'__symwal_surr__/mod_%FF.py'" in msg for msg in findings_sat)
        assert not any("'__symwal_surr__/app.py'" in msg for msg in findings_sat)
        assert not any("REQUIRED_GUARD" in msg for msg in findings_sat)


def test_r07_l1_2_trailing_space_anchors_nudge_certify_and_span_key_filepath(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    iso_tmp = tmp_path / "tmp_r07_l1_2"
    iso_tmp.mkdir()
    monkeypatch.setattr("symwal.db.tempfile.gettempdir", lambda: str(iso_tmp))

    # 1. span_key_filepath preserves leading and trailing spaces in stored span keys
    assert span_key_filepath(" foo.py:1-1") == " foo.py"
    assert span_key_filepath("foo.py :1-1") == "foo.py "

    root = tmp_path / "ws_r07_l1_2"
    _git_init(root)
    (root / "pkg").mkdir(parents=True)
    plain_a = root / "pkg" / "a.py"
    trail_a = root / "pkg" / "a.py "
    plain_a.write_text("PLAIN_A = 1\n", encoding="utf-8")
    try:
        trail_a.write_text("TRAIL_A = 1\n", encoding="utf-8")
    except OSError as exc:
        pytest.skip(f"OS does not support trailing-space filenames: {exc}")

    raw_base = os.fsdecode(b"mod_\xff")
    raw_space = os.fsdecode(b"mod_\xff ")
    base_file = root / raw_base
    space_file = root / raw_space
    try:
        base_file.write_text("BASE_1 = 1\nBASE_2 = 2\n", encoding="utf-8")
        space_file.write_text("SPACE_1 = 1\nSPACE_2 = 2\n", encoding="utf-8")
    except OSError as exc:
        pytest.skip(f"OS does not support non-UTF-8 POSIX filenames: {exc}")

    enc_base = sqlite_safe_text(raw_base)
    enc_space = sqlite_safe_text(raw_space)
    assert enc_base == "__symwal_surr__/mod_%FF"
    assert enc_space == "__symwal_surr__/mod_%FF "

    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=root, check=True)

    # 2. _parse_anchor_spec preserves bare canonical and span trailing-space anchors
    ap_bare, sl_bare, el_bare, sh_bare = _parse_anchor_spec(root, enc_space)
    assert (ap_bare, sl_bare, el_bare, sh_bare) == (enc_space, 0, 0, "")
    ap_span, sl_span, el_span, sh_span = _parse_anchor_spec(root, f"{enc_space}:1-2")
    assert (ap_span, sl_span, el_span) == (enc_space, 1, 2)
    assert sh_span
    _, _, _, sh_base = _parse_anchor_spec(root, f"{enc_base}:1-2")
    assert sh_span != sh_base

    conn, _ = open_db(root)
    with contextlib.closing(conn):
        # 3. certify_span handles bare canonical and span trailing-space canonical targets alongside sibling b"mod_\xff"
        c_bare = certify_span(conn, root, enc_space, note="bare_surr_space")
        assert c_bare["ok"] is True
        assert c_bare["certified"] == f"{enc_space}:1-2"

        c_span = certify_span(conn, root, f"{enc_space}:1-2", note="span_surr_space")
        assert c_span["ok"] is True
        assert c_span["certified"] == f"{enc_space}:1-2"

        # Mutating sibling b"mod_\xff" does NOT trigger drift on b"mod_\xff "
        base_file.write_text("BASE_1 = 99\nBASE_2 = 2\n", encoding="utf-8")
        assert check_certified_spans(conn, root) == []

        # Mutating b"mod_\xff " DOES trigger drift
        space_file.write_text("SPACE_1 = 99\nSPACE_2 = 2\n", encoding="utf-8")
        drifted_surr = check_certified_spans(conn, root)
        assert len(drifted_surr) == 1
        assert drifted_surr[0].startswith(f"{enc_space}:1-2")

        # Restore b"mod_\xff " and clear certified_spans for absolute path test
        space_file.write_text("SPACE_1 = 1\nSPACE_2 = 2\n", encoding="utf-8")
        base_file.write_text("BASE_1 = 1\nBASE_2 = 2\n", encoding="utf-8")
        conn.execute("DELETE FROM certified_spans")
        conn.commit()

        # 4. hl_context_nudge preserves trailing-space anchor_path alongside sibling b"mod_\xff"
        inv_space = hl_context_remember(
            conn,
            root,
            category="invariant",
            content="FORBID_TOKEN:BAD_SPACE_TOK",
            anchor_spec=f"{enc_space}:1-2",
        )
        assert inv_space["ok"] is True and inv_space["anchor"] == f"{enc_space}:1-2"

        # Editing sibling b"mod_\xff" with BAD_SPACE_TOK must NOT trigger invariant anchored to b"mod_\xff "
        base_file.write_text("BASE_1 = BAD_SPACE_TOK\nBASE_2 = 2\n", encoding="utf-8")
        assert not any("BAD_SPACE_TOK" in msg for msg in hl_context_nudge(conn, root))

        # Restoring b"mod_\xff" and editing b"mod_\xff " with BAD_SPACE_TOK MUST trigger
        base_file.write_text("BASE_1 = 1\nBASE_2 = 2\n", encoding="utf-8")
        space_file.write_text("SPACE_1 = BAD_SPACE_TOK\nSPACE_2 = 2\n", encoding="utf-8")
        assert any("BAD_SPACE_TOK" in msg for msg in hl_context_nudge(conn, root))

        # 5. Absolute trailing-space certify_span alongside pkg/a.py
        c_abs_trail = certify_span(conn, root, str(root / "pkg/a.py ") + ":1-1", note="abs_trail")
        assert c_abs_trail["ok"] is True
        assert c_abs_trail["certified"] == "pkg/a.py :1-1"

        # Mutating pkg/a.py must NOT trigger drift on pkg/a.py
        plain_a.write_text("PLAIN_A = 999\n", encoding="utf-8")
        assert check_certified_spans(conn, root) == []

        # Mutating pkg/a.py  MUST trigger drift on pkg/a.py
        trail_a.write_text("TRAIL_A = 999\n", encoding="utf-8")
        drifted_abs = check_certified_spans(conn, root)
        assert len(drifted_abs) == 1
        assert drifted_abs[0].startswith("pkg/a.py :1-1")


def test_r08_l1_1_unquote_git_path_preserves_plain_utf8_trailing_space_in_nudge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    iso_tmp = tmp_path / "tmp_r08_l1_1"
    iso_tmp.mkdir()
    monkeypatch.setattr("symwal.db.tempfile.gettempdir", lambda: str(iso_tmp))

    # Direct _unquote_git_path checks: preserve leading/trailing spaces, strip only tab delimiter / CRLF
    assert _unquote_git_path("b/pkg/a.py \t") == "b/pkg/a.py "
    assert _unquote_git_path("b/pkg/a.py \t2027-01-01 00:00:00\r\n") == "b/pkg/a.py "
    assert _unquote_git_path("b/ foo.py") == "b/ foo.py"
    assert _unquote_git_path('"b/caf\\303\\251.py"\t') == "b/café.py"
    assert _unquote_git_path('"b/a.py "\t') == "b/a.py "

    repo = tmp_path / "repo_r08_l1_1"
    _git_init(repo)
    (repo / "pkg").mkdir(parents=True)
    plain_a = repo / "pkg" / "a.py"
    trail_a = repo / "pkg" / "a.py "
    plain_a.write_text("PLAIN_A = 1\n", encoding="utf-8")
    try:
        trail_a.write_text("TRAIL_A = 1\n", encoding="utf-8")
    except OSError as exc:
        pytest.skip(f"OS does not support trailing-space filenames: {exc}")

    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

    # Edit ONLY "pkg/a.py " to add BAD_TOK
    trail_a.write_text("TRAIL_A = BAD_TOK\n", encoding="utf-8")
    ok_diff, git_diff = _run_git(["diff", "HEAD", "--"], repo, timeout=15.0)
    assert ok_diff and git_diff

    conn, _ = open_db(repo)
    with contextlib.closing(conn):
        # Anchor FORBID_TOKEN:BAD_TOK to untouched "pkg/a.py:1-1" -> no false positive on sibling
        inv_plain = hl_context_remember(
            conn,
            repo,
            category="invariant",
            content="FORBID_TOKEN:BAD_TOK",
            anchor_spec="pkg/a.py:1-1",
        )
        assert inv_plain["ok"] is True and inv_plain["anchor"] == "pkg/a.py:1-1"
        assert hl_context_nudge(conn, repo) == []
        assert hl_context_nudge(conn, repo, modified_files=["pkg/a.py "]) == []
        assert hl_context_nudge(conn, repo, diff_text=git_diff) == []

        # Anchor FORBID_TOKEN:BAD_TOK to edited "pkg/a.py :1-1" -> returns FORBID_TOKEN:BAD_TOK warning
        inv_trail = hl_context_remember(
            conn,
            repo,
            category="invariant",
            content="FORBID_TOKEN:BAD_TOK",
            anchor_spec="pkg/a.py :1-1",
        )
        assert inv_trail["ok"] is True and inv_trail["anchor"] == "pkg/a.py :1-1"

        res_auto = hl_context_nudge(conn, repo, modified_files=None)
        assert len(res_auto) == 1 and "FORBID_TOKEN:BAD_TOK" in res_auto[0]

        res_mf = hl_context_nudge(conn, repo, modified_files=["pkg/a.py "])
        assert len(res_mf) == 1 and "FORBID_TOKEN:BAD_TOK" in res_mf[0]

        res_diff = hl_context_nudge(conn, repo, diff_text=git_diff)
        assert len(res_diff) == 1 and "FORBID_TOKEN:BAD_TOK" in res_diff[0]

    # Mode-only / empty diff --git a/pkg/a.py  b/pkg/a.py  populates touched with "pkg/a.py "
    mode_only_diff = (
        "diff --git a/pkg/a.py  b/pkg/a.py \n"
        "old mode 100644\n"
        "new mode 100755\n"
    )
    added_mode, touched_mode = _parse_diff_added_by_file(mode_only_diff)
    assert touched_mode == {"pkg/a.py "}
    assert added_mode == {"pkg/a.py ": ""}
