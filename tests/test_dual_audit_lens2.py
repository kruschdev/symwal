"""Dual-audit R01 Lens 2 regression tests covering all verified P0/P1 fixes."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from symwal import PyBotSymWALMemory, SymWALStore
from symwal.cli.app import main as cli_main
from symwal.mcp_server import (
    SYMWAL_MCP_TOOLS,
    dispatch_mcp_tool_sync,
    handle_jsonrpc_request,
)


def _init_repo(ws: Path) -> None:
    ws.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=ws, check=True)
    (ws / "pkg").mkdir(exist_ok=True)
    (ws / "tests").mkdir(exist_ok=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "mod.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )
    (ws / "tests" / "test_mod.py").write_text(
        "from pkg.mod import add\n\ndef test_add() -> None:\n    assert add(1, 2) == 3\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)


# ---------------------------------------------------------------------------
# Finding 1: replace_span encoding / CRLF / splitlines / 0-byte / concurrency / MCP presence
# ---------------------------------------------------------------------------


def test_replace_span_encoding_crlf_unicode_sep_empty_file_and_mcp_new_code(tmp_path: Path) -> None:
    store = SymWALStore(tmp_path / "store")
    repo = tmp_path / "repo"
    _init_repo(repo)

    # 1a. PEP 263 latin-1 .py file preserves original encoding on writeback
    latin_py = repo / "pkg" / "latin_mod.py"
    latin_src = '# -*- coding: latin-1 -*-\nLABEL = "caf\xe9"\nVALUE = 1\n'
    latin_py.write_bytes(latin_src.encode("latin-1"))
    store.replace_span(repo_path=repo, target_span="pkg/latin_mod.py:3-3", new_code="VALUE = 2")
    raw_after = latin_py.read_bytes()
    assert raw_after.decode("latin-1") == '# -*- coding: latin-1 -*-\nLABEL = "caf\xe9"\nVALUE = 2\n'
    with pytest.raises(UnicodeDecodeError):
        raw_after.decode("utf-8")

    # 1b. Invalid UTF-8 bytes fail strictly BEFORE writing
    bad_txt = repo / "pkg" / "bad.txt"
    bad_bytes = b"\xff\xfeinvalid"
    bad_txt.write_bytes(bad_bytes)
    with pytest.raises(ValueError, match="UTF-8"):
        store.replace_span(repo_path=repo, target_span="pkg/bad.txt:1-1", new_code="clean")
    assert bad_txt.read_bytes() == bad_bytes

    # 1c. CRLF line endings preserved & form-feed/U+2028 are NOT split as line breaks
    crlf_py = repo / "pkg" / "crlf_mod.py"
    crlf_py.write_bytes(b'TEXT = "a\x0cb"\r\nX = 1\r\n')
    store.replace_span(repo_path=repo, target_span="pkg/crlf_mod.py:2-2", new_code="X = 99")
    assert crlf_py.read_bytes() == b'TEXT = "a\x0cb"\r\nX = 99\r\n'

    # 1d. 0-byte empty file accepts 1-1 insertion cleanly
    empty_py = repo / "pkg" / "empty.py"
    empty_py.write_bytes(b"")
    rep_empty = store.replace_span(repo_path=repo, target_span="pkg/empty.py:1-1", new_code="READY = True\n")
    assert empty_py.read_text(encoding="utf-8") == "READY = True\n"
    assert rep_empty["line_shift_delta"] == 1
    with pytest.raises(ValueError, match="0 lines"):
        empty_py.write_bytes(b"")
        store.replace_span(repo_path=repo, target_span="pkg/empty.py:2-2", new_code="X = 1\n")

    # 1e. MCP replace_span rejects omitted or non-string new_code while preserving explicit ""
    missing_resp = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "symwal_ticket",
                "arguments": {
                    "action": "replace_span",
                    "repo_path": str(repo),
                    "target_span": "pkg/mod.py:1-1",
                },
            },
        },
        store,
    )
    assert missing_resp is not None and missing_resp["result"]["isError"] is True

    non_str_resp = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "symwal_ticket",
                "arguments": {
                    "action": "replace_span",
                    "repo_path": str(repo),
                    "target_span": "pkg/mod.py:1-1",
                    "new_code": 123,
                },
            },
        },
        store,
    )
    assert non_str_resp is not None and non_str_resp["result"]["isError"] is True

    del_py = repo / "pkg" / "deletable.py"
    del_py.write_text("# drop me\nKEEP = 1\n", encoding="utf-8")
    del_resp = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "symwal_ticket",
                "arguments": {
                    "action": "replace_span",
                    "repo_path": str(repo),
                    "target_span": "pkg/deletable.py:1-1",
                    "new_code": "",
                },
            },
        },
        store,
    )
    assert del_resp is not None and not del_resp["result"].get("isError")
    assert del_py.read_text(encoding="utf-8") == "KEEP = 1\n"


def test_replace_span_concurrent_serialization_and_cas_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SymWALStore(tmp_path / "store")
    repo = tmp_path / "repo"
    _init_repo(repo)
    target = repo / "pkg" / "multi.py"
    target.write_text("A = 0\nB = 0\n", encoding="utf-8")

    # Concurrent threads editing disjoint lines of the same file must both survive
    errors: list[BaseException] = []

    def _edit(line_no: int, code: str) -> None:
        try:
            store.replace_span(repo_path=repo, target_span=f"pkg/multi.py:{line_no}-{line_no}", new_code=code)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=_edit, args=(1, "A = 1"))
    t2 = threading.Thread(target=_edit, args=(2, "B = 2"))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert errors == []
    assert target.read_text(encoding="utf-8") == "A = 1\nB = 2\n"

    # External disk mutation between read and write triggers CAS RuntimeError without clobbering
    orig_open_repo = store._open_repo_db

    def _mutating_open_repo(repo_root: Path):
        target.write_text("A = 999\nB = 2\n", encoding="utf-8")
        return orig_open_repo(repo_root)

    monkeypatch.setattr(store, "_open_repo_db", _mutating_open_repo)
    with pytest.raises(RuntimeError, match="Concurrent modification"):
        store.replace_span(repo_path=repo, target_span="pkg/multi.py:2-2", new_code="B = 3")
    assert target.read_text(encoding="utf-8") == "A = 999\nB = 2\n"


# ---------------------------------------------------------------------------
# Finding 2: Model DB ownership collision & profile-addition migration
# ---------------------------------------------------------------------------


def test_model_db_collision_redirect_and_profile_addition_migration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SymWALStore(tmp_path / "store")

    # 2a. Unconfigured model accumulates memory under <low_slug>_<blake2b4>.sqlite, then joins profiles
    monkeypatch.delenv("SYMWAL_PROFILES_FILE", raising=False)
    model_name = "MyCustom:7B"
    store.remember_guardrail(model_name, "keep_me_rule", "Survives profile promotion.")
    _, legacy_db = store.model_db_path(model_name)
    assert legacy_db.is_file()

    profiles_file = tmp_path / "profiles.json"
    profiles_file.write_text(
        json.dumps(
            {
                "models": {
                    model_name: {
                        "node": "local",
                        "context_tokens": 32768,
                        "role": "Promoted Coder",
                        "seed_guardrails": [["promoted_seed", "custom", "Seed rule."]],
                    },
                    "team:alpha": {"node": "local", "context_tokens": 16384, "role": "Alpha"},
                    "team/alpha": {"node": "local", "context_tokens": 16384, "role": "Slash Alpha"},
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SYMWAL_PROFILES_FILE", str(profiles_file))

    m_conn, canonical, migrated_db = store._open_model_db(model_name)
    try:
        assert canonical == model_name
        assert migrated_db != legacy_db
        assert migrated_db.is_file()
        assert not legacy_db.exists()
        keys = {r[0] for r in m_conn.execute("SELECT pattern_key FROM model_guardrails").fetchall()}
        assert "keep_me_rule" in keys
        assert "promoted_seed" in keys
    finally:
        m_conn.close()

    # 2b. Two configured models sanitizing to the same clean slug get distinct DB files without mixing state
    store.remember_guardrail("team:alpha", "only_colon", "Belongs to team:alpha")
    store.remember_guardrail("team/alpha", "only_slash", "Belongs to team/alpha")
    _, db_colon = store.model_db_path("team:alpha")
    _, db_slash = store.model_db_path("team/alpha")
    assert db_colon != db_slash

    c1, _, _ = store._open_model_db("team:alpha")
    c2, _, _ = store._open_model_db("team/alpha")
    try:
        k1 = {r[0] for r in c1.execute("SELECT pattern_key FROM model_guardrails").fetchall()}
        k2 = {r[0] for r in c2.execute("SELECT pattern_key FROM model_guardrails").fetchall()}
        assert "only_colon" in k1 and "only_slash" not in k1
        assert "only_slash" in k2 and "only_colon" not in k2
    finally:
        c1.close()
        c2.close()


# ---------------------------------------------------------------------------
# Finding 3: PyBot session isolation, concurrency, truncation, FTS backfill, rule-out live history
# ---------------------------------------------------------------------------


def test_pybot_isolation_concurrency_no_truncation_fts_backfill_and_ruleout_memory(tmp_path: Path) -> None:
    store_dir = tmp_path / "pybot_store"

    # 3a. Distinct session IDs with punctuation or >80-char shared prefix never collide
    long_prefix = "x" * 90
    s_colon = PyBotSymWALMemory(session_id="team:run", store_dir=store_dir)
    s_slash = PyBotSymWALMemory(session_id="team/run", store_dir=store_dir)
    s_under = PyBotSymWALMemory(session_id="team_run", store_dir=store_dir)
    s_long_a = PyBotSymWALMemory(session_id=f"{long_prefix}_A", store_dir=store_dir)
    s_long_b = PyBotSymWALMemory(session_id=f"{long_prefix}_B", store_dir=store_dir)
    paths = {s_colon.db_path, s_slash.db_path, s_under.db_path, s_long_a.db_path, s_long_b.db_path}
    assert len(paths) == 5

    # 3b. Tampered session ownership check raises ValueError
    with s_colon._db() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO session_state(key, json_val, updated_at) VALUES ('__symwal_session_id__', ?, 1.0)",
            (json.dumps("someone_else"),),
        )
    with pytest.raises(ValueError, match="belongs to session"):
        PyBotSymWALMemory(session_id="team:run", store_dir=store_dir)

    # 3c. Concurrent peers do not clobber each other's untouched keys, while explicit pop still deletes
    p1 = PyBotSymWALMemory(session_id="shared-peers", store_dir=store_dir)
    p2 = PyBotSymWALMemory(session_id="shared-peers", store_dir=store_dir)
    p1.run_turn(lambda _t, m: (m.__setitem__("topic", "plumbing") or {"reply": "ok", "module": "a"}), "set topic")
    p2.run_turn(lambda _t, m: (m.__setitem__("meal", "pasta") or {"reply": "ok", "module": "a"}), "set meal")

    p3 = PyBotSymWALMemory(session_id="shared-peers", store_dir=store_dir)
    assert p3.memory.get("topic") == "plumbing"
    assert p3.memory.get("meal") == "pasta"
    assert p2.memory.get("topic") == "plumbing"

    # Explicit pop in p3 still deletes topic
    p3.run_turn(lambda _t, m: (m.pop("topic", None), {"reply": "cleared", "module": "a"})[1], "clear topic")
    p4 = PyBotSymWALMemory(session_id="shared-peers", store_dir=store_dir)
    assert "topic" not in p4.memory
    assert p4.memory.get("meal") == "pasta"

    # 3d. >64-item lists/dicts are NOT silently truncated by _json_safe
    big_list = [f"item_{i}" for i in range(100)]
    big_dict = {f"k_{i}": i for i in range(100)}
    p4.run_turn(
        lambda _t, m: (m.update({"topics": big_list, "entry_answers": big_dict}), {"reply": "big", "module": "a"})[1],
        "store 100 items",
    )
    p5 = PyBotSymWALMemory(session_id="shared-peers", store_dir=store_dir)
    assert len(p5.memory["topics"]) == 100
    assert len(p5.memory["entry_answers"]) == 100

    # 3e. Rule-out replacement updates live memory['turns'][-1]['bot'] and memory['last_answer']
    s_ro = PyBotSymWALMemory(session_id="ro-live", store_dir=store_dir)
    s_ro.run_turn(lambda _t, _m: {"reply": "No curry noted.", "module": "ruled_out"}, "not curry")

    def _dinner_turn(text: str, mem: dict) -> dict:
        cands = [
            {"module": "answers", "reply": "Try spicy chicken curry."},
            {"module": "answers", "reply": "Try roasted vegetable pasta."},
        ]
        rep = cands[0]["reply"]
        mem.setdefault("turns", []).append({"user": text, "bot": rep, "module": "answers"})
        mem["last_answer"] = rep
        return {"reply": rep, "module": "answers", "candidates": cands}

    res_ro = s_ro.run_turn(_dinner_turn, "dinner idea")
    assert res_ro.get("symwal_filtered_ruleout") is True
    assert "pasta" in res_ro["reply"].lower()
    assert s_ro.memory["turns"][-1]["bot"] == res_ro["reply"]
    assert s_ro.memory["last_answer"] == res_ro["reply"]

    # 3f. Missing turns_fts rows are backfilled automatically on init & FTS write errors are not silently swallowed
    with s_ro._db() as conn:
        conn.execute(
            "INSERT INTO turns(turn_idx, user_text, bot_reply, module, created_at) VALUES (99, 'missing_fts_anchor', 'found it', 'answers', 1.0)"
        )
    s_reopened = PyBotSymWALMemory(session_id="ro-live", store_dir=store_dir)
    recalled = s_reopened.recall_turns("missing_fts_anchor")
    assert any("missing_fts_anchor" in r["user"] for r in recalled)

    with s_reopened._db() as conn:
        conn.execute("DROP TABLE turns_fts")
    with pytest.raises(sqlite3.OperationalError):
        s_reopened.run_turn(lambda _t, _m: {"reply": "boom", "module": "a"}, "should fail fts insert")


# ---------------------------------------------------------------------------
# Finding 4: audit_workspace metadata sync, last_good_py guard, read_only PASS separation,
#            space-safe cert coords, BOM compile, and stale cert pruning
# ---------------------------------------------------------------------------


def test_audit_workspace_meta_delete_last_good_guard_ro_separation_bom_and_stale_prune(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import symwal.store as store_mod

    store = SymWALStore(tmp_path / "store")
    repo = tmp_path / "repo"
    _init_repo(repo)

    # 4a. UTF-8 BOM + PEP 263 files compile cleanly in read_only audit
    (repo / "pkg" / "bom_file.py").write_bytes(b"\xef\xbb\xbfdef bom_ok() -> int:\n    return 1\n")
    (repo / "pkg" / "latin_ro.py").write_bytes(b'# -*- coding: latin-1 -*-\nMSG = "caf\xe9"\n')
    ro_bom = store.audit_workspace(repo_path=repo, model_id="gemma4:e4b", read_only=True)
    assert ro_bom["ok"] is True
    assert ro_bom["syntax_errors"] == {}

    # 4b. read_only=True PASS records CLEAN_READ_ONLY and never credits fixed_count or promotion_candidate
    store.manage_ticket(
        repo_path=repo,
        action="write",
        model_id="gemma4:e4b",
        session_id="s-ro",
        root_cause="Some bug",
        work_items="pkg/mod.py:1-2",
    )
    m_conn, _, _ = store._open_model_db("gemma4:e4b")
    r_conn, ws_hash, _ = store._open_repo_db(repo)
    try:
        m_conn.execute(
            "INSERT INTO ws_attempts(ws_hash, target, outcome, note, created_at) VALUES (?, 'repo', 'ACTION_REQUIRED', 'failed prior', ?)",
            (ws_hash, time.time()),
        )
        m_conn.execute(
            "INSERT OR REPLACE INTO ws_audit_meta(ws_hash, key, value) VALUES (?, 'syn_streak:pkg/mod.py', '2')",
            (ws_hash,),
        )
        m_conn.commit()
        fixes_before = int(
            m_conn.execute("SELECT SUM(fixed_count) FROM model_guardrails").fetchone()[0] or 0
        )
        r_conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES ('last_good_py:pkg/mod.py', 'v1_initial')"
        )
        r_conn.commit()
    finally:
        m_conn.close()
        r_conn.close()

    ro_after_fail = store.audit_workspace(repo_path=repo, model_id="gemma4:e4b", session_id="s-ro", read_only=True)
    assert ro_after_fail["ok"] is True
    assert ro_after_fail["tier1_promotion_candidate"] is None
    m_conn, _, _ = store._open_model_db("gemma4:e4b")
    try:
        fixes_after_ro = int(
            m_conn.execute("SELECT SUM(fixed_count) FROM model_guardrails").fetchone()[0] or 0
        )
        last_outcome = m_conn.execute(
            "SELECT outcome FROM ws_attempts WHERE ws_hash = ? ORDER BY id DESC LIMIT 1", (ws_hash,)
        ).fetchone()[0]
    finally:
        m_conn.close()
    assert fixes_after_ro == fixes_before
    assert last_outcome == "CLEAN_READ_ONLY"

    # 4c. Compound audit deletes cleared ws_audit_meta keys, preserves concurrent main.meta last_good_py,
    #     and parses space-containing drifted_certified_spans cleanly
    def _fake_compound_audit(rc: sqlite3.Connection, _root: Path, **_kw):
        # Clear syn_streak in temp.meta; do NOT modify last_good_py:pkg/mod.py in temp.meta,
        # while a concurrent editor updates main.meta to v2_concurrent!
        rc.execute("DELETE FROM temp.meta WHERE key = 'syn_streak:pkg/mod.py'")
        ext = sqlite3.connect(str(store.repo_db_path(repo)[1]), timeout=5.0)
        try:
            ext.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('last_good_py:pkg/mod.py', 'v2_concurrent')"
            )
            ext.commit()
        finally:
            ext.close()
        return {
            "ok": True,
            "verdict": "CLEAN_PASS",
            "modified_source_files": ["pkg/mod.py"],
            "certified_span_warnings": ["my dir/my file.py:10-20 modified on disk"],
        }

    monkeypatch.setattr(store_mod.sw_core, "run_compound_audit", _fake_compound_audit)
    comp_res = store.audit_workspace(repo_path=repo, model_id="gemma4:e4b", session_id="s-ro", read_only=False)
    assert comp_res["drifted_certified_spans"] == ["my dir/my file.py:10-20"]
    assert comp_res["tier1_promotion_candidate"] is not None

    m_conn, _, _ = store._open_model_db("gemma4:e4b")
    r_conn, _, _ = store._open_repo_db(repo)
    try:
        stale_key = m_conn.execute(
            "SELECT value FROM ws_audit_meta WHERE ws_hash = ? AND key = 'syn_streak:pkg/mod.py'",
            (ws_hash,),
        ).fetchone()
        lg_val = r_conn.execute("SELECT value FROM meta WHERE key = 'last_good_py:pkg/mod.py'").fetchone()[0]
    finally:
        m_conn.close()
        r_conn.close()
    assert stale_key is None
    assert lg_val == "v2_concurrent"

    # 4d. Stale cert pruning matches exact span_hash so a peer's newer valid certification is preserved
    mod_file = repo / "pkg" / "mod.py"
    store.manage_ticket(
        repo_path=repo,
        action="certify",
        model_id="gemma4:e4b",
        session_id="sweep:prune",
        target_span="pkg/mod.py:1-2",
        note="old_v1",
    )
    mod_file.write_text("def add(a: int, b: int) -> int:\n    return a + b + 1\n", encoding="utf-8")
    # Peer model certifies the NEW valid content directly in its own model DB (simulating concurrent race)
    peer_cert = store.manage_ticket(
        repo_path=repo,
        action="certify",
        model_id="qwen3-coder:30b",
        session_id="ordinary-peer",
        target_span="pkg/mod.py:1-2",
        note="valid_v2",
    )
    valid_hash = peer_cert["span_hash"]

    prune_res = store.audit_workspace(
        repo_path=repo, model_id="gemma4:e4b", session_id="sweep:prune", read_only=True
    )
    assert "pkg/mod.py:1-2" in prune_res["stale_certified_spans"]

    p_conn, _, _ = store._open_model_db("qwen3-coder:30b")
    try:
        peer_row = p_conn.execute(
            "SELECT span_hash FROM ws_certified_spans WHERE ws_hash = ? AND filepath = 'pkg/mod.py'",
            (ws_hash,),
        ).fetchone()
    finally:
        p_conn.close()
    assert peer_row == (valid_hash,)


# ---------------------------------------------------------------------------
# Finding 5: Ticket resolution isolation, shared ID, sync-sweep merge/unique index,
#            HUD concurrency/fingerprint/sweep replace_span, manual guardrail protection
# ---------------------------------------------------------------------------


def test_ticket_isolation_shared_id_sync_sweep_hud_and_manual_guardrails(tmp_path: Path) -> None:
    store = SymWALStore(tmp_path / "store")
    repo = tmp_path / "repo"
    _init_repo(repo)

    # 5a. Resolving a shared sweep ticket never closes an unrelated ordinary ticket on a peer model,
    #     and returns shared resolved_ticket_id + local_ticket_id
    store.manage_ticket(
        repo_path=repo,
        action="write",
        model_id="gemma4:e2b",
        session_id="ordinary-task",
        root_cause="Ordinary unrelated task",
        work_items="pkg/mod.py:1-2",
    )
    store.manage_ticket(
        repo_path=repo,
        action="write",
        model_id="gemma4:e4b",
        session_id="sweep:shared1",
        root_cause="Sweep issue 1",
        work_items="pkg/mod.py:1-2",
    )
    store.manage_ticket(
        repo_path=repo,
        action="write",
        model_id="qwen3-coder:30b",
        session_id="sweep:shared1",
        root_cause="Sweep issue 2",
        work_items="pkg/mod.py:1-2",
    )
    resolved = store.manage_ticket(
        repo_path=repo,
        action="resolve",
        model_id="qwen3-coder:30b",
        session_id="sweep:shared1",
        reason="Fixed sweep",
    )
    assert resolved["resolved_ticket_id"] == 2
    assert resolved["local_ticket_id"] == 1

    # Ordinary peer ticket on gemma4:e2b must still be ACTIVE!
    peer_ord = store.manage_ticket(repo_path=repo, action="read", model_id="gemma4:e2b", session_id="ordinary-task")
    assert peer_ord["active_ticket"] is not None
    assert "Ordinary unrelated task" in peer_ord["active_ticket"]["spec"]

    # Matching sweep ticket on gemma4:e4b WAS resolved!
    peer_sw = store.manage_ticket(repo_path=repo, action="read", model_id="gemma4:e4b", session_id="ordinary")
    assert peer_sw["active_ticket"] is None

    # 5b. Partial unique index idx_repo_sweep_one_active + sync_sweep preserves existing shared fields on partial merge
    r_conn, ws_hash, _ = store._open_repo_db(repo)
    try:
        idx_row = r_conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND name='idx_repo_sweep_one_active'"
        ).fetchone()
        assert idx_row is not None
        r_conn.execute(
            "INSERT INTO repo_sweep_tickets(ws_hash, repo_root, owner_model, status, spec_text, created_at) VALUES (?, ?, 'm1', 'ACTIVE', 'invariants: keep-me | root_cause: old | work_items: pkg/mod.py:1-2', 100.0)",
            (ws_hash, str(repo)),
        )
        r_conn.execute(
            "INSERT OR REPLACE INTO repo_sweep_spec(key, value, updated_at) VALUES ('invariants', 'keep-me', 100.0)"
        )
        r_conn.execute(
            "INSERT OR REPLACE INTO repo_sweep_spec(key, value, updated_at) VALUES ('work_items', 'pkg/mod.py:1-2', 100.0)"
        )
        with pytest.raises(sqlite3.IntegrityError):
            r_conn.execute(
                "INSERT INTO repo_sweep_tickets(ws_hash, repo_root, owner_model, status, spec_text, created_at) VALUES (?, ?, 'm2', 'ACTIVE', 'dup', 101.0)",
                (ws_hash, str(repo)),
            )
        r_conn.commit()
    finally:
        r_conn.close()

    # Model writes partial spec (only root_cause); sync_sweep merges invariants & work_items instead of dropping them
    store.manage_ticket(
        repo_path=repo,
        action="write",
        model_id="qwen2.5-coder:7b",
        session_id="partial",
        root_cause="Partial updated cause",
    )
    store.sync_sweep_lineage_from_models()
    r_conn, _, _ = store._open_repo_db(repo)
    try:
        active_spec = r_conn.execute(
            "SELECT spec_text FROM repo_sweep_tickets WHERE status = 'ACTIVE'"
        ).fetchone()[0]
    finally:
        r_conn.close()
    assert "invariants: keep-me" in active_spec
    assert "root_cause: Partial updated cause" in active_spec

    # 5c. HUD: replace_span on a sweep: session sets pending_audit=True + PHASE_3_MANDATORY_AUDIT
    rep_sw = store.replace_span(
        repo_path=repo,
        target_span="pkg/mod.py:2-2",
        new_code="    return a + b + 0",
        model_id="gemma4:e4b",
        session_id="sweep:mut",
    )
    assert rep_sw["pending_audit"] is True
    assert rep_sw["arbitrated_phase"] == "PHASE_3_MANDATORY_AUDIT"

    # 5d. HUD: audit_ok=True binds to git diff fingerprint; new dirty edits invalidate PHASE_4_SUBMIT_NOW
    hud_ok = store.arbitrate_turn_scope(
        repo_path=repo,
        model_id="gemma4:e4b",
        session_id="fp-test",
        post_action="audit",
        audit_ok=True,
    )
    assert hud_ok["arbitrated_phase"] == "PHASE_4_SUBMIT_NOW"

    # Modify tracked file externally (changing diff fingerprint) -> PHASE_4_SUBMIT_NOW must be invalidated!
    (repo / "pkg" / "mod.py").write_text("def add(a: int, b: int) -> int:\n    return a + b + 5\n", encoding="utf-8")
    hud_after = store.arbitrate_turn_scope(
        repo_path=repo,
        model_id="gemma4:e4b",
        session_id="fp-test",
        post_action="peek",
    )
    assert hud_after["arbitrated_phase"] != "PHASE_4_SUBMIT_NOW"
    assert hud_after["pending_audit"] is True

    # 5e. HUD concurrency: parallel peek calls do not lose sw_turn_seq / explore_calls increments
    hud_errs: list[BaseException] = []

    def _bump_hud() -> None:
        try:
            store.arbitrate_turn_scope(
                repo_path=repo, model_id="gemma4:e4b", session_id="conc-hud", post_action="peek"
            )
        except BaseException as exc:  # noqa: BLE001
            hud_errs.append(exc)

    threads = [threading.Thread(target=_bump_hud) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert hud_errs == []
    m_conn, _, _ = store._open_model_db("gemma4:e4b")
    try:
        seq_val, exp_val = m_conn.execute(
            "SELECT sw_turn_seq, explore_calls FROM ws_session_hud WHERE ws_hash = ? AND session_id = 'conc-hud'",
            (ws_hash,),
        ).fetchone()
    finally:
        m_conn.close()
    assert seq_val == 8
    assert exp_val == 8

    # 5f. Manually remembered guardrail on a reserved seed key is tagged source='manual' and survives seed sync
    store.seed_fleet_models()
    store.remember_guardrail(
        "gemma4:e2b",
        "surgical_hunk_bound",
        "Custom user override that must survive fleet seed sync.",
        global_scope=True,
    )
    store.seed_fleet_models()
    m_conn, _, _ = store._open_model_db("gemma4:e2b")
    try:
        row = m_conn.execute(
            "SELECT source, rule_text FROM model_guardrails WHERE pattern_key = 'surgical_hunk_bound' AND ws_scope = '*'"
        ).fetchone()
    finally:
        m_conn.close()
    assert row == ("manual", "Custom user override that must survive fleet seed sync.")


# ---------------------------------------------------------------------------
# Finding 6: Connection leaks, reset_session peer cleanup, compaction busy check,
#            sweep >2000 symbol paging, and peek_spans normalization/delivered-lines/rollback
# ---------------------------------------------------------------------------


def test_reset_peer_cleanup_compact_busy_2000_paging_and_peek_spans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import symwal.store as store_mod

    store = SymWALStore(tmp_path / "store")
    repo = tmp_path / "repo"
    _init_repo(repo)

    # 6a. reset_session for sweep:* clears peer model DBs and includes repo + peer counts in cleared_peeks
    store.peek_spans(repo_path=repo, targets=["pkg/mod.py:1-2"], model_id="gemma4:e4b", session_id="sweep:peers")
    store.peek_spans(repo_path=repo, targets=["pkg/mod.py:1-2"], model_id="qwen3-coder:30b", session_id="sweep:peers")
    reset_res = store.reset_session(model_id="gemma4:e4b", repo_path=repo, session_id="sweep:peers")
    assert reset_res["cleared_peeks"] >= 3  # model + repo + peer

    peer_conn, _, _ = store._open_model_db("qwen3-coder:30b")
    try:
        rem_peer = peer_conn.execute(
            "SELECT COUNT(*) FROM ws_seen_peeks WHERE session_id = 'sweep:peers'"
        ).fetchone()[0]
    finally:
        peer_conn.close()
    assert rem_peer == 0

    # 6b. compact_stores reports busy_dbs / checkpoint_incomplete when WAL checkpoint returns busy != 0
    store.seed_fleet_models()
    _, e4b_db = store.model_db_path("gemma4:e4b")
    blocker = sqlite3.connect(str(e4b_db), isolation_level=None)
    try:
        blocker.execute("BEGIN")
        blocker.execute("SELECT COUNT(*) FROM model_meta").fetchall()
        # Generate a WAL frame while blocker holds an open read snapshot so TRUNCATE checkpoint is busy
        writer = sqlite3.connect(str(e4b_db), timeout=5.0)
        try:
            writer.execute("INSERT OR REPLACE INTO model_meta(key, value) VALUES ('wal_probe', '1')")
            writer.commit()
        finally:
            writer.close()
        comp = store.compact_stores(dry_run=False)
        assert comp["checkpoint_incomplete"] is True
        assert e4b_db.name in comp["busy_dbs"]
        assert e4b_db.name not in comp["compacted_databases"]
    finally:
        blocker.execute("ROLLBACK")
        blocker.close()

    # 6c. Sweep symbol backfill pages past 2000 seen symbols instead of stopping early
    r_conn, ws_hash, _ = store._open_repo_db(repo)
    m_conn, _, _ = store._open_model_db("qwen3-coder:30b")
    try:
        store.ensure_repo_indexed(r_conn, repo, force=True)
        # Insert 2005 synthetic production symbols; mark first 2004 as seen, leave #2005 pointing to real pkg/mod.py
        extra_file = repo / "pkg" / "tail_sym.py"
        extra_file.write_text("def tail_symbol_2005() -> int:\n    return 2005\n", encoding="utf-8")
        now = time.time()
        seen_batch = []
        sym_batch = []
        for i in range(2005):
            fp = f"pkg/gen_{i}.py"
            sym_batch.append((fp, 0, 0, "function", f"gen_fn_{i}", f"gen fn {i}", 1, 1, 2, f"def gen_fn_{i}()"))
            seen_batch.append((ws_hash, "sweep:big", f"{fp}:1-2", now))
        sym_batch.append(("pkg/tail_sym.py", 0, 0, "function", "tail_symbol_2005", "tail symbol", 1, 1, 2, "def tail_symbol_2005()"))
        r_conn.executemany(
            "INSERT INTO symbols(filepath, is_test, is_overload, kind, qualname, tokens, start_line, code_start_line, end_line, signature) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            sym_batch,
        )
        # Also mark existing pkg/mod.py as seen
        seen_batch.append((ws_hash, "sweep:big", "pkg/mod.py:1-2", now))
        m_conn.executemany(
            "INSERT OR IGNORE INTO ws_seen_peeks(ws_hash, session_id, span_key, created_at) VALUES (?, ?, ?, ?)",
            seen_batch,
        )
        r_conn.executemany(
            "INSERT OR IGNORE INTO repo_seen_peeks(session_id, span_key, created_at) VALUES (?, ?, ?)",
            [("sweep:big", sp, now) for _w, _s, sp, _t in seen_batch],
        )
        r_conn.commit()
        m_conn.commit()
    finally:
        r_conn.close()
        m_conn.close()

    monkeypatch.setattr(store, "ensure_repo_indexed", lambda _rc, _rr, force=False: (2010, 0, 0))
    monkeypatch.setattr(
        store_mod.sw_core,
        "query_compound_bundle",
        lambda *_a, **_kw: {
            "source_matches": [],
            "ppr_bridge_symbols": [],
            "inbound_callers": [],
            "test_matches": [],
            "literal_grep_matches": [],
            "auto_peek": {},
        },
    )
    b_paged = store.query_bundle(repo_path=repo, query="tail_symbol_2005", model_id="qwen3-coder:30b", session_id="sweep:big")
    assert any(k.startswith("pkg/tail_sym.py:") for k in b_paged["auto_peek"])

    # 6d. peek_spans normalizes paths, rejects outside escapes, records only delivered lines when truncated,
    #     and rolls back repo_conn on error
    outside = tmp_path / "outside.py"
    outside.write_text("SECRET = 1\n", encoding="utf-8")
    big_file = repo / "pkg" / "long_file.py"
    big_file.write_text("".join(f"X_{i} = {i}\n" for i in range(1, 251)), encoding="utf-8")

    pk_res = store.peek_spans(
        repo_path=repo,
        targets=["./pkg/../pkg/long_file.py:1-250", "../outside.py:1-5"],
        model_id="gemma4:e4b",
        session_id="sweep:trunc",
    )
    assert not any("outside" in k for k in pk_res["peeks"])
    assert "pkg/long_file.py:1-120" in pk_res["peeks"]
    assert "pkg/long_file.py:1-250" not in pk_res["peeks"]

    m_conn, _, _ = store._open_model_db("gemma4:e4b")
    try:
        recorded = [
            r[0]
            for r in m_conn.execute("SELECT span_key FROM ws_seen_peeks WHERE session_id = 'sweep:trunc'").fetchall()
        ]
    finally:
        m_conn.close()
    assert recorded == ["pkg/long_file.py:1-120"]

    def _failing_jit(_root: Path, _targets: list[str]):
        active_conn = store_mod._ACTIVE_REPO_CONN.get()
        assert active_conn is not None
        active_conn.execute(
            "INSERT OR REPLACE INTO repo_jit_cache(cache_key, kind, payload_json, updated_at) VALUES ('peek_rb', 'test', '{}', 1.0)"
        )
        raise RuntimeError("boom in jit")

    monkeypatch.setattr(store_mod.sw_core, "extract_jit_ast_playbook", _failing_jit)
    with pytest.raises(RuntimeError, match="boom in jit"):
        store.peek_spans(repo_path=repo, targets=["pkg/mod.py:1-2"], model_id="gemma4:e4b", session_id="rb-test")
    r_conn, _, _ = store._open_repo_db(repo)
    try:
        assert r_conn.execute("SELECT 1 FROM repo_jit_cache WHERE cache_key = 'peek_rb'").fetchone() is None
    finally:
        r_conn.close()


def test_repo_conn_closed_when_open_model_db_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = SymWALStore(tmp_path / "store")
    repo = tmp_path / "repo"
    _init_repo(repo)
    closed_flags: list[bool] = []
    orig_open_repo = store._open_repo_db

    class _TrackedConn:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def close(self) -> None:
            closed_flags.append(True)
            self._inner.close()

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

    def _wrapped_open_repo(repo_root: Path):
        c, h, p = orig_open_repo(repo_root)
        return _TrackedConn(c), h, p

    monkeypatch.setattr(store, "_open_repo_db", _wrapped_open_repo)
    monkeypatch.setattr(store, "_open_model_db", lambda _mid=None: (_ for _ in ()).throw(RuntimeError("model open failed")))

    for fn in (
        lambda: store.query_bundle(repo_path=repo, query="add"),
        lambda: store.peek_spans(repo_path=repo, targets=["pkg/mod.py:1-2"]),
        lambda: store.replace_span(repo_path=repo, target_span="pkg/mod.py:2-2", new_code="    return a + b"),
        lambda: store.audit_workspace(repo_path=repo, read_only=True),
    ):
        closed_flags.clear()
        with pytest.raises(RuntimeError, match="model open failed"):
            fn()
        assert closed_flags == [True]


# ---------------------------------------------------------------------------
# Finding 7: CLI exit code & MCP defaults, annotations, unknown tool -32602
# ---------------------------------------------------------------------------


def test_cli_audit_exit_code_mcp_defaults_annotations_and_unknown_tool(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    store_dir = tmp_path / "cli_store"
    repo = tmp_path / "cli_repo"
    _init_repo(repo)

    # 7a. `symwal audit` returns exit code 1 when ok is False (still printing JSON)
    monkeypatch.setattr(
        SymWALStore,
        "audit_workspace",
        lambda self, **_kw: {"ok": False, "verdict": "ACTION_REQUIRED", "syntax_errors": {"pkg/mod.py": "err"}},
    )
    rc_fail = cli_main(["--store-dir", str(store_dir), "--repo", str(repo), "audit"])
    out_fail = json.loads(capsys.readouterr().out)
    assert rc_fail == 1
    assert out_fail["ok"] is False

    # 7b. `symwal mcp --repo <path> --model <id>` attaches default_repo & default_model honored by MCP calls
    captured_store: list[SymWALStore] = []

    def _capture_stdio(st: SymWALStore) -> int:
        captured_store.append(st)
        return 0

    rc_mcp = cli_main(
        ["mcp", "--store-dir", str(store_dir), "--repo", str(repo), "--model", "qwen3-coder:30b"],
        run_stdio_fn=_capture_stdio,
    )
    assert rc_mcp == 0
    assert len(captured_store) == 1
    mcp_store = captured_store[0]
    assert mcp_store.default_repo == str(repo)
    assert mcp_store.default_model == "qwen3-coder:30b"

    # Omitting repo_path & model_id in tools/call uses store defaults
    bundle_resp = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 70,
            "method": "tools/call",
            "params": {"name": "symwal_bundle", "arguments": {"query": "add"}},
        },
        mcp_store,
    )
    assert bundle_resp is not None
    bundle_payload = json.loads(bundle_resp["result"]["content"][0]["text"])
    assert bundle_payload["ok"] is True
    assert bundle_payload["data"]["model_id"] == "qwen3-coder:30b"
    assert Path(bundle_payload["data"]["repo_root"]).resolve() == repo.resolve()

    # 7c. Conservative tool annotations & exact 5-tool order (CB-03)
    names = [t["name"] for t in SYMWAL_MCP_TOOLS]
    assert names == ["symwal_bundle", "symwal_peek", "symwal_ticket", "symwal_audit", "symwal_memory"]
    ann_by_name = {t["name"]: t["annotations"] for t in SYMWAL_MCP_TOOLS}
    for ro_tool in ("symwal_bundle", "symwal_peek"):
        assert ann_by_name[ro_tool]["readOnlyHint"] is True
        assert ann_by_name[ro_tool]["destructiveHint"] is False
        assert ann_by_name[ro_tool]["idempotentHint"] is False
        assert ann_by_name[ro_tool]["openWorldHint"] is False
    for mut_tool in ("symwal_ticket", "symwal_audit", "symwal_memory"):
        assert ann_by_name[mut_tool]["readOnlyHint"] is False
        assert ann_by_name[mut_tool]["destructiveHint"] is True
        assert ann_by_name[mut_tool]["idempotentHint"] is False
        assert ann_by_name[mut_tool]["openWorldHint"] is False

    # 7d. Unknown tool returns JSON-RPC -32602 from handle_jsonrpc_request, while dispatch_mcp_tool_sync stays unchanged
    unk_rpc = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 71,
            "method": "tools/call",
            "params": {"name": "nonexistent_tool", "arguments": {}},
        },
        mcp_store,
    )
    assert unk_rpc is not None
    assert unk_rpc["error"]["code"] == -32602
    assert "Unknown tool: nonexistent_tool" in unk_rpc["error"]["message"]

    unk_direct = dispatch_mcp_tool_sync(SYMWAL_MCP_TOOLS, lambda _n, _a: {}, "nonexistent_tool", {})
    assert unk_direct["isError"] is True
    assert json.loads(unk_direct["content"][0]["text"])["error"]["code"] == "UNKNOWN_TOOL"


# ===========================================================================
# R02 Regression Tests (Findings 1–6)
# ===========================================================================


def test_r02_replace_span_bare_cr_cross_process_lock_and_json_last_good_py(tmp_path: Path) -> None:
    import symwal.store as store_mod

    store_dir = tmp_path / "r02_store"
    store = SymWALStore(store_dir)
    repo = tmp_path / "r02_repo"
    _init_repo(repo)

    # 1a. Bare CR (\r) and mixed terminators preserve line endings outside replaced span
    cr_file = repo / "pkg" / "bare_cr.py"
    cr_file.write_bytes(b"a=1\rb=2\r")
    store.replace_span(repo_path=repo, target_span="pkg/bare_cr.py:1-1", new_code="a=10")
    assert cr_file.read_bytes() == b"a=10\rb=2\r"

    mixed_file = repo / "pkg" / "mixed_nl.py"
    mixed_file.write_bytes(b"a=1\r\nb=2\rc=3\n")
    store.replace_span(repo_path=repo, target_span="pkg/mixed_nl.py:2-2", new_code="b=20\nb=21")
    assert mixed_file.read_bytes() == b"a=1\r\nb=20\rb=21\rc=3\n"

    # 1b. Cross-process advisory lock lives in store.repos_dir/.locks (NEVER inside repo)
    shared_file = repo / "pkg" / "proc_multi.py"
    shared_file.write_text("X = 0\nY = 0\n", encoding="utf-8")
    worker_script = (
        "import sys; from symwal import SymWALStore; "
        "s = SymWALStore(sys.argv[1]); "
        "s.replace_span(repo_path=sys.argv[2], target_span=sys.argv[3], new_code=sys.argv[4])"
    )
    p1 = subprocess.Popen(
        [sys.executable, "-c", worker_script, str(store_dir), str(repo), "pkg/proc_multi.py:1-1", "X = 11"]
    )
    p2 = subprocess.Popen(
        [sys.executable, "-c", worker_script, str(store_dir), str(repo), "pkg/proc_multi.py:2-2", "Y = 22"]
    )
    assert p1.wait(timeout=20) == 0
    assert p2.wait(timeout=20) == 0
    assert shared_file.read_text(encoding="utf-8") == "X = 11\nY = 22\n"
    expected_lock = (
        store.repos_dir
        / ".locks"
        / f"{hashlib.blake2b(os.fsencode(shared_file.resolve())).hexdigest()[:16]}.lock"
    )
    assert expected_lock.is_file()
    assert list(repo.rglob("*.lock")) == []

    # 1c. Tracked .py writes JSON last_good_py envelope readable by _decode_last_good_py; untracked skips it
    latin_tracked = repo / "pkg" / "latin_tracked.py"
    latin_tracked.write_bytes('# -*- coding: latin-1 -*-\nTXT = "caf\xe9"\nN = 1\n'.encode("latin-1"))
    subprocess.run(["git", "add", "pkg/latin_tracked.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "add latin_tracked"], cwd=repo, check=True)

    store.replace_span(repo_path=repo, target_span="pkg/mod.py:2-2", new_code="    return a + b + 10")
    store.replace_span(repo_path=repo, target_span="pkg/latin_tracked.py:3-3", new_code="N = 2")
    untracked_py = repo / "pkg" / "untracked_new.py"
    untracked_py.write_text("U = 1\n", encoding="utf-8")
    store.replace_span(repo_path=repo, target_span="pkg/untracked_new.py:1-1", new_code="U = 2")

    sw_core = store_mod.sw_core
    r_conn, _, _ = store._open_repo_db(repo)
    try:
        mod_raw = r_conn.execute("SELECT value FROM meta WHERE key = 'last_good_py:pkg/mod.py'").fetchone()
        lat_raw = r_conn.execute("SELECT value FROM meta WHERE key = 'last_good_py:pkg/latin_tracked.py'").fetchone()
        unt_raw = r_conn.execute("SELECT value FROM meta WHERE key = 'last_good_py:pkg/untracked_new.py'").fetchone()
    finally:
        r_conn.close()

    assert mod_raw is not None
    mod_sha = sw_core._baseline_blob_sha(repo.resolve(), "HEAD", "pkg/mod.py")
    decoded_mod = sw_core._decode_last_good_py(mod_raw[0], mod_sha)
    assert decoded_mod is not None
    assert decoded_mod[1] == "utf-8"
    assert "return a + b + 10" in decoded_mod[0]

    assert lat_raw is not None
    lat_sha = sw_core._baseline_blob_sha(repo.resolve(), "HEAD", "pkg/latin_tracked.py")
    decoded_lat = sw_core._decode_last_good_py(lat_raw[0], lat_sha)
    assert decoded_lat is not None
    assert decoded_lat[1].lower() in ("latin-1", "iso-8859-1")
    assert "N = 2" in decoded_lat[0]

    assert unt_raw is None


def test_r02_model_db_atomic_ownership_collision_migration_busy_defer_and_serialized_alter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SymWALStore(tmp_path / "r02_models_store")
    repo = tmp_path / "r02_models_repo"
    _init_repo(repo)

    # 2a. Atomic model_meta['model_id'] claim redirects racing second model cleanly without corruption
    shared_path = store.models_dir / "race_shared.sqlite"
    orig_model_db_path = store.model_db_path
    monkeypatch.setattr(store, "model_db_path", lambda mid=None: (str(mid), shared_path))
    barrier = threading.Barrier(2)
    results: dict[str, tuple[str, Path]] = {}
    errors: list[BaseException] = []

    def _open_racer(mid: str) -> None:
        try:
            barrier.wait(timeout=5.0)
            c, can, p = store._open_model_db(mid)
            with c:
                owner = c.execute("SELECT value FROM model_meta WHERE key = 'model_id'").fetchone()[0]
                assert owner == mid
            c.close()
            results[mid] = (can, p)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=_open_racer, args=("race:one",))
    t2 = threading.Thread(target=_open_racer, args=("race/one",))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert errors == []
    assert results["race:one"][1] != results["race/one"][1]
    monkeypatch.setattr(store, "model_db_path", orig_model_db_path)

    # 2b. Clean -> digest collision transition migrates previous unsuffixed <base_slug>.sqlite cleanly
    profiles_file = tmp_path / "collision_profiles.json"
    profiles_file.write_text(
        json.dumps(
            {"models": {"team:alpha": {"node": "local", "context_tokens": 16384, "role": "Alpha"}}}
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SYMWAL_PROFILES_FILE", str(profiles_file))
    store.remember_guardrail("team:alpha", "survives_collision_split", "Must migrate from clean slug.")
    _, clean_alpha_db = store.model_db_path("team:alpha")
    assert clean_alpha_db.name == "team_alpha.sqlite"
    assert clean_alpha_db.is_file()

    # Now add colliding team/alpha -> team:alpha switches to digest slug
    profiles_file.write_text(
        json.dumps(
            {
                "models": {
                    "team:alpha": {"node": "local", "context_tokens": 16384, "role": "Alpha"},
                    "team/alpha": {"node": "local", "context_tokens": 16384, "role": "Slash Alpha"},
                }
            }
        ),
        encoding="utf-8",
    )
    # Bump mtime so profile cache reloads cleanly
    os.utime(profiles_file, (time.time() + 2, time.time() + 2))

    # Opening team/alpha first must NOT steal team:alpha's clean DB
    c_slash, _, p_slash = store._open_model_db("team/alpha")
    try:
        slash_keys = {r[0] for r in c_slash.execute("SELECT pattern_key FROM model_guardrails").fetchall()}
        assert "survives_collision_split" not in slash_keys
    finally:
        c_slash.close()
    assert clean_alpha_db.is_file()

    # Opening team:alpha migrates clean team_alpha.sqlite -> digest path preserving accumulated memory
    c_colon, _, p_colon = store._open_model_db("team:alpha")
    try:
        assert p_colon != clean_alpha_db
        assert p_colon != p_slash
        assert not clean_alpha_db.exists()
        colon_keys = {r[0] for r in c_colon.execute("SELECT pattern_key FROM model_guardrails").fetchall()}
        assert "survives_collision_split" in colon_keys
    finally:
        c_colon.close()

    # 2c. Busy legacy model DB defers promotion cleanly (reuses legacy DB without creating divergent target)
    monkeypatch.delenv("SYMWAL_PROFILES_FILE", raising=False)
    busy_model = "BusyPromote:7B"
    store.remember_guardrail(busy_model, "busy_keep_rule", "Must not be stranded or duplicated.")
    _, legacy_busy_db = store.model_db_path(busy_model)
    assert legacy_busy_db.is_file()

    profiles_busy = tmp_path / "busy_profiles.json"
    profiles_busy.write_text(
        json.dumps({"models": {busy_model: {"node": "local", "context_tokens": 16384, "role": "Busy"}}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("SYMWAL_PROFILES_FILE", str(profiles_busy))
    _, target_busy_db = store.model_db_path(busy_model)
    assert target_busy_db != legacy_busy_db

    blocker = sqlite3.connect(str(legacy_busy_db), isolation_level=None)
    try:
        blocker.execute("BEGIN")
        blocker.execute("SELECT COUNT(*) FROM model_meta").fetchall()
        writer = sqlite3.connect(str(legacy_busy_db), timeout=5.0)
        try:
            writer.execute("INSERT OR REPLACE INTO model_meta(key, value) VALUES ('wal_hold', '1')")
            writer.commit()
        finally:
            writer.close()

        c_def, _, p_def = store._open_model_db(busy_model)
        try:
            assert p_def == legacy_busy_db
            assert not target_busy_db.exists()
            def_keys = {r[0] for r in c_def.execute("SELECT pattern_key FROM model_guardrails").fetchall()}
            assert "busy_keep_rule" in def_keys
        finally:
            c_def.close()
    finally:
        blocker.execute("ROLLBACK")
        blocker.close()

    # Once unlocked, next open promotes cleanly
    c_prom, _, p_prom = store._open_model_db(busy_model)
    try:
        assert p_prom == target_busy_db
        assert target_busy_db.is_file()
        assert not legacy_busy_db.exists()
        prom_keys = {r[0] for r in c_prom.execute("SELECT pattern_key FROM model_guardrails").fetchall()}
        assert "busy_keep_rule" in prom_keys
    finally:
        c_prom.close()

    # 2d. Serialized ALTER TABLE under concurrent opens on legacy model & repo DBs
    monkeypatch.delenv("SYMWAL_PROFILES_FILE", raising=False)
    legacy_mod_db = store.models_dir / "gemma4_e2b.sqlite"
    lconn = sqlite3.connect(str(legacy_mod_db))
    lconn.executescript(
        """
        CREATE TABLE model_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT INTO model_meta VALUES ('schema_ready', '1'), ('model_id', 'gemma4:e2b'), ('created_at', '1.0');
        CREATE TABLE model_guardrails (
            pattern_key TEXT NOT NULL, ws_scope TEXT NOT NULL DEFAULT '*',
            category TEXT NOT NULL, rule_text TEXT NOT NULL,
            hit_count INTEGER NOT NULL DEFAULT 1, fixed_count INTEGER NOT NULL DEFAULT 0,
            source TEXT NOT NULL DEFAULT 'seed', updated_at REAL NOT NULL,
            PRIMARY KEY (pattern_key, ws_scope)
        );
        CREATE TABLE ws_tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ws_hash TEXT NOT NULL, repo_root TEXT NOT NULL,
            status TEXT NOT NULL, supersedes_id INTEGER, spec_text TEXT NOT NULL,
            superseded_reason TEXT NOT NULL DEFAULT '', git_diff_stat TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL
        );
        CREATE TABLE ws_session_hud (
            ws_hash TEXT NOT NULL, session_id TEXT NOT NULL, hl_turn_seq INTEGER NOT NULL DEFAULT 0,
            started_at REAL NOT NULL, saved_goal TEXT NOT NULL DEFAULT '',
            explore_calls INTEGER NOT NULL DEFAULT 0, staged_edits INTEGER NOT NULL DEFAULT 0,
            pending_audit INTEGER NOT NULL DEFAULT 0, has_undef INTEGER NOT NULL DEFAULT 0,
            last_audit_ok INTEGER, last_action TEXT NOT NULL DEFAULT '',
            dirty_files_json TEXT NOT NULL DEFAULT '[]', updated_at REAL NOT NULL,
            PRIMARY KEY (ws_hash, session_id)
        );
        CREATE TABLE ws_audit_meta (ws_hash TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL, PRIMARY KEY (ws_hash, key));
        """
    )
    lconn.close()

    alter_errs: list[BaseException] = []
    b_alt = threading.Barrier(6)

    def _open_legacy_mod() -> None:
        try:
            b_alt.wait(timeout=5.0)
            mc, _, _ = store._open_model_db("gemma4:e2b")
            mc.close()
        except BaseException as exc:  # noqa: BLE001
            alter_errs.append(exc)

    th_mods = [threading.Thread(target=_open_legacy_mod) for _ in range(6)]
    for t in th_mods:
        t.start()
    for t in th_mods:
        t.join()
    assert alter_errs == []

    mc, _, _ = store._open_model_db("gemma4:e2b")
    try:
        hud_cols = {str(r[1]) for r in mc.execute("PRAGMA table_info(ws_session_hud)").fetchall()}
        tkt_cols = {str(r[1]) for r in mc.execute("PRAGMA table_info(ws_tickets)").fetchall()}
    finally:
        mc.close()
    assert {"sw_turn_seq", "last_audit_fp"}.issubset(hud_cols)
    assert {"session_scope", "shared_ticket_id"}.issubset(tkt_cols)


def test_r02_pybot_v2_namespace_atomic_init_3way_merge_and_safe_ruleout_rewrite(tmp_path: Path) -> None:
    store_dir = tmp_path / "r02_pybot"
    pybot_dir = store_dir / "pybot"
    pybot_dir.mkdir(parents=True, exist_ok=True)

    # 3a. Distinct pybot_v2_{slug}_{digest}.sqlite prefix never collides with legacy pybot_{slug}.sqlite
    alice_digest = hashlib.blake2b(b"alice", digest_size=4).hexdigest()
    legacy_collision = pybot_dir / f"pybot_alice_{alice_digest}.sqlite"
    lconn = sqlite3.connect(str(legacy_collision))
    lconn.execute("CREATE TABLE session_state (key TEXT PRIMARY KEY, json_val TEXT NOT NULL, updated_at REAL NOT NULL)")
    lconn.execute(
        "INSERT INTO session_state VALUES ('__symwal_session_id__', ?, 1.0)",
        (json.dumps(f"alice_{alice_digest}"),),
    )
    lconn.commit()
    lconn.close()

    s_alice = PyBotSymWALMemory(session_id="alice", store_dir=store_dir)
    assert s_alice.db_path.name == f"pybot_v2_alice_{alice_digest}.sqlite"
    assert s_alice.db_path != legacy_collision

    # 3b. Concurrent fresh-session constructors claim ownership atomically without IntegrityError
    init_errs: list[BaseException] = []
    b_init = threading.Barrier(8)

    def _fresh_ctor() -> None:
        try:
            b_init.wait(timeout=5.0)
            PyBotSymWALMemory(session_id="concurrent-fresh-v2", store_dir=store_dir)
        except BaseException as exc:  # noqa: BLE001
            init_errs.append(exc)

    threads = [threading.Thread(target=_fresh_ctor) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert init_errs == []

    # 3c. Recursive nested dict + append-only list 3-way merge across concurrent peers
    seed_s = PyBotSymWALMemory(session_id="merge-3way", store_dir=store_dir)
    seed_s.run_turn(
        lambda _t, m: (
            m.update(
                {
                    "topic": "initial",
                    "topics": ["home"],
                    "user": {"name": "Sam", "places": ["Leeds"], "allergies": ["dust"], "prefs": {"color": "blue"}},
                    "facts_log": [{"key": "name", "value": "Sam", "turn": 0, "text": "seed"}],
                }
            ),
            {"reply": "seeded", "module": "a"},
        )[1],
        "seed",
    )

    p1 = PyBotSymWALMemory(session_id="merge-3way", store_dir=store_dir)
    p2 = PyBotSymWALMemory(session_id="merge-3way", store_dir=store_dir)

    def _peer1(_t: str, m: dict) -> dict:
        m["topics"].append("cooking")
        m["user"]["places"].append("York")
        m["user"]["allergies"].append("peanuts")
        m["user"]["prefs"]["tea"] = True
        m["facts_log"].append({"key": "city", "value": "York", "turn": 1, "text": "p1"})
        return {"reply": "p1", "module": "a"}

    def _peer2(_t: str, m: dict) -> dict:
        m["topics"].append("gardening")
        m["user"]["places"].append("Bath")
        m["user"]["allergies"].append("shellfish")
        m["user"]["prefs"]["coffee"] = False
        m["facts_log"].append({"key": "pet", "value": "cat", "turn": 2, "text": "p2"})
        return {"reply": "p2", "module": "a"}

    p1.run_turn(_peer1, "p1 update")
    p2.run_turn(_peer2, "p2 update")

    p3 = PyBotSymWALMemory(session_id="merge-3way", store_dir=store_dir)
    assert p3.memory["topics"] == ["home", "cooking", "gardening"]
    assert p3.memory["user"]["places"] == ["Leeds", "York", "Bath"]
    assert p3.memory["user"]["allergies"] == ["dust", "peanuts", "shellfish"]
    assert p3.memory["user"]["prefs"] == {"color": "blue", "tea": True, "coffee": False}
    assert [f["key"] for f in p3.memory["facts_log"]] == ["name", "city", "pet"]

    # Explicit key pop still deletes topic across restart
    p3.run_turn(lambda _t, m: (m.pop("topic", None), {"reply": "popped", "module": "a"})[1], "drop topic")
    p4 = PyBotSymWALMemory(session_id="merge-3way", store_dir=store_dir)
    assert "topic" not in p4.memory

    # 3d. Rule-out live rewrite NEVER overwrites turn N-1 when callback does not append to turns
    s_ro = PyBotSymWALMemory(session_id="ro-no-append", store_dir=store_dir)
    s_ro.run_turn(
        lambda t, m: (
            m.setdefault("turns", []).append({"user": t, "bot": "prior turn answer", "module": "greet"}),
            m.__setitem__("last_answer", "prior turn answer"),
            {"reply": "prior turn answer", "module": "greet"},
        )[2],
        "hello",
    )
    s_ro.run_turn(lambda _t, _m: {"reply": "Noted no curry.", "module": "ruled_out"}, "not curry")

    def _no_append_turn(_t: str, _m: dict) -> dict:
        return {
            "reply": "Try spicy curry.",
            "module": "answers",
            "candidates": [
                {"module": "answers", "reply": "Try spicy curry."},
                {"module": "answers", "reply": "Try lemon pasta."},
            ],
        }

    res = s_ro.run_turn(_no_append_turn, "dinner?")
    assert res["reply"] == "Try lemon pasta."
    assert res.get("symwal_filtered_ruleout") is True
    assert s_ro.memory["turns"][-1]["bot"] == "prior turn answer"
    assert s_ro.memory["last_answer"] == "prior turn answer"


def test_r02_audit_workspace_cas_expected_old_value_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import symwal.store as store_mod

    store = SymWALStore(tmp_path / "r02_cas_store")
    repo = tmp_path / "r02_cas_repo"
    _init_repo(repo)

    r_conn, ws_hash, repo_db = store._open_repo_db(repo)
    m_conn, _, model_db = store._open_model_db("gemma4:e4b")
    try:
        r_conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('last_good_py:pkg/mod.py', 'v1_base')")
        r_conn.commit()
        m_conn.execute(
            "INSERT OR REPLACE INTO ws_audit_meta(ws_hash, key, value) VALUES (?, 'syn_streak:pkg/mod.py', '1')",
            (ws_hash,),
        )
        m_conn.execute(
            "INSERT OR REPLACE INTO ws_audit_meta(ws_hash, key, value) VALUES (?, 'del_key', 'old_del')",
            (ws_hash,),
        )
        m_conn.execute(
            "INSERT OR REPLACE INTO ws_audit_meta(ws_hash, key, value) VALUES (?, 'uncontended_key', 'u1')",
            (ws_hash,),
        )
        m_conn.commit()
    finally:
        r_conn.close()
        m_conn.close()

    def _racy_compound_audit(rc: sqlite3.Connection, _root: Path, **_kw):
        # Audit mutates temp.meta
        rc.execute("INSERT OR REPLACE INTO temp.meta(key, value) VALUES ('last_good_py:pkg/mod.py', 'v1_audit')")
        rc.execute("INSERT OR REPLACE INTO temp.meta(key, value) VALUES ('last_good_py:pkg/new.py', 'new_audit')")
        rc.execute("INSERT OR REPLACE INTO temp.meta(key, value) VALUES ('syn_streak:pkg/mod.py', '2')")
        rc.execute("DELETE FROM temp.meta WHERE key = 'del_key'")
        rc.execute("INSERT OR REPLACE INTO temp.meta(key, value) VALUES ('new_meta_key', 'from_audit')")
        rc.execute("INSERT OR REPLACE INTO temp.meta(key, value) VALUES ('uncontended_key', 'u2')")

        # Meanwhile concurrent writers update main.meta and ws_audit_meta
        ext_r = sqlite3.connect(str(repo_db), timeout=5.0)
        try:
            ext_r.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('last_good_py:pkg/mod.py', 'v2_concurrent')"
            )
            ext_r.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('last_good_py:pkg/new.py', 'new_concurrent')"
            )
            ext_r.commit()
        finally:
            ext_r.close()

        ext_m = sqlite3.connect(str(model_db), timeout=5.0)
        try:
            ext_m.execute(
                "INSERT OR REPLACE INTO ws_audit_meta(ws_hash, key, value) VALUES (?, 'syn_streak:pkg/mod.py', '99')",
                (ws_hash,),
            )
            ext_m.execute(
                "INSERT OR REPLACE INTO ws_audit_meta(ws_hash, key, value) VALUES (?, 'del_key', 'newer_del')",
                (ws_hash,),
            )
            ext_m.execute(
                "INSERT OR REPLACE INTO ws_audit_meta(ws_hash, key, value) VALUES (?, 'new_meta_key', 'from_concurrent')",
                (ws_hash,),
            )
            ext_m.commit()
        finally:
            ext_m.close()

        return {"ok": True, "verdict": "CLEAN_PASS", "modified_source_files": ["pkg/mod.py"]}

    monkeypatch.setattr(store_mod.sw_core, "run_compound_audit", _racy_compound_audit)
    store.audit_workspace(repo_path=repo, model_id="gemma4:e4b", session_id="s-cas", read_only=False)

    r_conn, _, _ = store._open_repo_db(repo)
    m_conn, _, _ = store._open_model_db("gemma4:e4b")
    try:
        lg_mod = r_conn.execute("SELECT value FROM meta WHERE key = 'last_good_py:pkg/mod.py'").fetchone()[0]
        lg_new = r_conn.execute("SELECT value FROM meta WHERE key = 'last_good_py:pkg/new.py'").fetchone()[0]
        amap = dict(
            m_conn.execute("SELECT key, value FROM ws_audit_meta WHERE ws_hash = ?", (ws_hash,)).fetchall()
        )
    finally:
        r_conn.close()
        m_conn.close()

    assert lg_mod == "v2_concurrent"
    assert lg_new == "new_concurrent"
    assert amap["syn_streak:pkg/mod.py"] == "99"
    assert amap["del_key"] == "newer_del"
    assert amap["new_meta_key"] == "from_concurrent"
    assert amap["uncontended_key"] == "u2"


def test_r02_sweep_scope_generation_binding_pipe_spec_merge_and_hud_fingerprints(tmp_path: Path) -> None:
    from symwal.store.guardrails import _parse_spec_fields

    store = SymWALStore(tmp_path / "r02_sweep_store")
    repo = tmp_path / "r02_sweep_repo"
    _init_repo(repo)

    # 5a. Shared sweep resolution binds to (shared_ticket_id, session_scope) and returns None if no shared ticket resolved
    store.manage_ticket(
        repo_path=repo,
        action="write",
        model_id="gemma4:e4b",
        session_id="sweep:alpha",
        root_cause="Alpha issue",
        work_items="pkg/mod.py:1-2",
    )
    store.manage_ticket(
        repo_path=repo,
        action="write",
        model_id="qwen3-coder:30b",
        session_id="sweep:beta",
        root_cause="Beta issue",
        work_items="pkg/mod.py:1-2",
    )

    # Stale sweep:alpha resolve must NOT resolve sweep:beta's active shared ticket and must return None (not local ID)
    stale_res = store.manage_ticket(
        repo_path=repo,
        action="resolve",
        model_id="gemma4:e4b",
        session_id="sweep:alpha",
        reason="Stale alpha resolve",
    )
    assert stale_res["resolved_ticket_id"] is None
    assert stale_res["active_ticket"] is not None
    assert "Beta issue" in stale_res["active_ticket"]["spec"]

    # Peer with a newer generation shared_ticket_id in sweep:beta must not be clobbered when resolving older generation
    p_conn, _, _ = store._open_model_db("gemma4:e2b")
    _, ws_hash = store.resolve_repo_root(repo), store.repo_db_path(repo)[0]
    try:
        p_conn.execute(
            "INSERT INTO ws_tickets(ws_hash, repo_root, status, spec_text, session_scope, shared_ticket_id, created_at) VALUES (?, ?, 'ACTIVE', 'root_cause: Future gen', 'sweep:beta', 99, ?)",
            (ws_hash, str(repo), time.time()),
        )
        p_conn.commit()
    finally:
        p_conn.close()

    beta_res = store.manage_ticket(
        repo_path=repo,
        action="resolve",
        model_id="qwen3-coder:30b",
        session_id="sweep:beta",
        reason="Fixed beta",
    )
    assert beta_res["resolved_ticket_id"] == 2
    # Second resolve finds no active shared ticket -> None
    dup_res = store.manage_ticket(
        repo_path=repo,
        action="resolve",
        model_id="qwen3-coder:30b",
        session_id="sweep:beta",
        reason="Duplicate resolve",
    )
    assert dup_res["resolved_ticket_id"] is None

    # Peer's newer generation (99 > 2) ticket stayed ACTIVE
    peer_read = store.manage_ticket(repo_path=repo, action="read", model_id="gemma4:e2b", session_id="ordinary")
    assert peer_read["active_ticket"] is not None
    assert "Future gen" in peer_read["active_ticket"]["spec"]

    # 5b. Delimiter-safe field parser preserves literal pipes inside values
    parsed = _parse_spec_fields(
        "invariants: a | b | repro_cmd: pytest -q | tail -5 | root_cause: pipe | bug | work_items: pkg/mod.py:1-2"
    )
    assert parsed == {
        "invariants": "a | b",
        "repro_cmd": "pytest -q | tail -5",
        "root_cause": "pipe | bug",
        "work_items": "pkg/mod.py:1-2",
    }

    # 5c. HUD fingerprint invalidates on re-staged edits, new/modified untracked files, and legacy empty last_audit_fp
    mod_py = repo / "pkg" / "mod.py"
    mod_py.write_text("def add(a: int, b: int) -> int:\n    return a + b + 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "pkg/mod.py"], cwd=repo, check=True)
    hud_ok1 = store.arbitrate_turn_scope(
        repo_path=repo, model_id="gemma4:e4b", session_id="fp-r02", post_action="audit", audit_ok=True
    )
    assert hud_ok1["arbitrated_phase"] == "PHASE_4_SUBMIT_NOW"

    # Re-edit AND re-stage pkg/mod.py (unstaged `git diff` is empty, `git status` still says M  pkg/mod.py!)
    mod_py.write_text("def add(a: int, b: int) -> int:\n    return a + b + 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "pkg/mod.py"], cwd=repo, check=True)
    hud_restaged = store.arbitrate_turn_scope(
        repo_path=repo, model_id="gemma4:e4b", session_id="fp-r02", post_action="peek"
    )
    assert hud_restaged["arbitrated_phase"] != "PHASE_4_SUBMIT_NOW"
    assert hud_restaged["pending_audit"] is True

    # Audit passes -> then add untracked non-ignored source file -> invalidates PHASE_4_SUBMIT_NOW
    hud_ok2 = store.arbitrate_turn_scope(
        repo_path=repo, model_id="gemma4:e4b", session_id="fp-r02", post_action="audit", audit_ok=True
    )
    assert hud_ok2["arbitrated_phase"] == "PHASE_4_SUBMIT_NOW"
    untracked = repo / "pkg" / "brand_new.py"
    untracked.write_text("NEW_VAL = 1\n", encoding="utf-8")
    hud_untracked = store.arbitrate_turn_scope(
        repo_path=repo, model_id="gemma4:e4b", session_id="fp-r02", post_action="peek"
    )
    assert hud_untracked["arbitrated_phase"] != "PHASE_4_SUBMIT_NOW"
    assert hud_untracked["pending_audit"] is True

    # Audit passes -> mutate untracked file content -> invalidates PHASE_4_SUBMIT_NOW
    hud_ok3 = store.arbitrate_turn_scope(
        repo_path=repo, model_id="gemma4:e4b", session_id="fp-r02", post_action="audit", audit_ok=True
    )
    assert hud_ok3["arbitrated_phase"] == "PHASE_4_SUBMIT_NOW"
    untracked.write_text("NEW_VAL = 2\n", encoding="utf-8")
    hud_untracked2 = store.arbitrate_turn_scope(
        repo_path=repo, model_id="gemma4:e4b", session_id="fp-r02", post_action="peek"
    )
    assert hud_untracked2["arbitrated_phase"] != "PHASE_4_SUBMIT_NOW"

    # Legacy HUD row with last_audit_ok=1 and empty last_audit_fp must be invalidated
    m_conn, _, _ = store._open_model_db("gemma4:e4b")
    try:
        m_conn.execute(
            """
            INSERT OR REPLACE INTO ws_session_hud(
                ws_hash, session_id, sw_turn_seq, started_at, saved_goal,
                explore_calls, staged_edits, pending_audit, has_undef,
                last_audit_ok, last_action, dirty_files_json, last_audit_fp, updated_at
            ) VALUES (?, 'legacy-hud', 2, ?, '', 1, 1, 0, 0, 1, 'audit', '[]', '', ?)
            """,
            (ws_hash, time.time(), time.time()),
        )
        m_conn.commit()
    finally:
        m_conn.close()
    hud_legacy = store.arbitrate_turn_scope(
        repo_path=repo, model_id="gemma4:e4b", session_id="legacy-hud", post_action="peek"
    )
    assert hud_legacy["arbitrated_phase"] != "PHASE_4_SUBMIT_NOW"


def test_r02_reset_locked_peer_compact_pre_ckpt_busy_peek_paths_rollback_u2028_stale_peeks_and_hard_excludes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import symwal.store as store_mod

    store = SymWALStore(tmp_path / "r02_ret_store")
    repo = tmp_path / "r02_ret_repo"
    _init_repo(repo)

    # 6a. reset_session reports locked_peer_dbs and incomplete_reset=True on peer OperationalError
    store.peek_spans(repo_path=repo, targets=["pkg/mod.py:1-2"], model_id="gemma4:e4b", session_id="sweep:lk")
    store.peek_spans(repo_path=repo, targets=["pkg/mod.py:1-2"], model_id="qwen3-coder:30b", session_id="sweep:lk")
    _, peer_db = store.model_db_path("qwen3-coder:30b")
    locker = sqlite3.connect(str(peer_db), isolation_level=None)
    try:
        locker.execute("BEGIN EXCLUSIVE")
        reset_res = store.reset_session(model_id="gemma4:e4b", repo_path=repo, session_id="sweep:lk")
        assert reset_res["incomplete_reset"] is True
        assert peer_db.name in reset_res["locked_peer_dbs"]
    finally:
        locker.execute("ROLLBACK")
        locker.close()

    # 6b. compact_stores catches pre-checkpoint OperationalError (e.g. locked during JIT-cache cleanup)
    r_conn, ws_hash, repo_db = store._open_repo_db(repo)
    try:
        r_conn.execute(
            "INSERT OR REPLACE INTO repo_jit_cache(cache_key, kind, payload_json, updated_at) VALUES ('old_k', 'doc', '[]', 1.0)"
        )
        r_conn.commit()
    finally:
        r_conn.close()
    repo_locker = sqlite3.connect(str(repo_db), isolation_level=None)
    try:
        repo_locker.execute("BEGIN IMMEDIATE")
        comp = store.compact_stores(dry_run=False)
        assert comp["checkpoint_incomplete"] is True
        assert repo_db.name in comp["busy_dbs"]
    finally:
        repo_locker.execute("ROLLBACK")
        repo_locker.close()

    # 6c. peek_spans normalizes /pkg/mod.py and /workspace/pkg/mod.py, splits LF-only (\u2028 safe),
    #     and defers ws_seen_peeks + repo_seen_peeks commits until after extract_jit_ast_playbook succeeds
    u2028_py = repo / "pkg" / "u2028_mod.py"
    u2028_py.write_text('MSG = "head\u2028999: fake_line"\nTAIL = 2\n', encoding="utf-8")
    pk_norm = store.peek_spans(
        repo_path=repo,
        targets=["/pkg/mod.py:1-2", "/workspace/pkg/u2028_mod.py:1-2", "/etc/passwd:1-2"],
        model_id="gemma4:e4b",
        session_id="sweep:norm",
    )
    assert "pkg/mod.py:1-2" in pk_norm["peeks"]
    assert "pkg/u2028_mod.py:1-2" in pk_norm["peeks"]
    assert not any("passwd" in k for k in pk_norm["peeks"])
    m_conn, _, _ = store._open_model_db("gemma4:e4b")
    try:
        norm_seen = {
            r[0]
            for r in m_conn.execute(
                "SELECT span_key FROM ws_seen_peeks WHERE session_id = 'sweep:norm'"
            ).fetchall()
        }
    finally:
        m_conn.close()
    assert "pkg/u2028_mod.py:1-2" in norm_seen
    assert not any("999" in s for s in norm_seen)

    orig_jit = store_mod.sw_core.extract_jit_ast_playbook

    def _boom_jit(_root: Path, _targets: list[str]):
        raise RuntimeError("jit exploded")

    monkeypatch.setattr(store_mod.sw_core, "extract_jit_ast_playbook", _boom_jit)
    with pytest.raises(RuntimeError, match="jit exploded"):
        store.peek_spans(
            repo_path=repo,
            targets=["pkg/mod.py:1-2"],
            model_id="gemma4:e4b",
            session_id="sweep:defer-rb",
        )
    monkeypatch.setattr(store_mod.sw_core, "extract_jit_ast_playbook", orig_jit)

    m_conn, _, _ = store._open_model_db("gemma4:e4b")
    r_conn, _, _ = store._open_repo_db(repo)
    try:
        ws_cnt = m_conn.execute(
            "SELECT COUNT(*) FROM ws_seen_peeks WHERE session_id = 'sweep:defer-rb'"
        ).fetchone()[0]
        repo_cnt = r_conn.execute(
            "SELECT COUNT(*) FROM repo_seen_peeks WHERE session_id = 'sweep:defer-rb'"
        ).fetchone()[0]
    finally:
        m_conn.close()
        r_conn.close()
    assert ws_cnt == 0
    assert repo_cnt == 0

    # 6d. Stale model-local ws_seen_peeks are invalidated when files.(mtime_ns, size) changes during ensure_repo_indexed
    b1 = store.query_bundle(repo_path=repo, query="add", model_id="gemma4:e4b", session_id="stale-inval")
    assert any(k.startswith("pkg/mod.py:") for k in b1["auto_peek"])
    b2 = store.query_bundle(repo_path=repo, query="add", model_id="gemma4:e4b", session_id="stale-inval")
    assert b2.get("already_shown_in_prior_init")

    mod_py = repo / "pkg" / "mod.py"
    mod_py.write_text(
        "def add(a: int, b: int) -> int:\n    # updated body marker\n    return a + b + 42\n",
        encoding="utf-8",
    )
    os.utime(mod_py, (time.time() + 5, time.time() + 5))
    b3 = store.query_bundle(repo_path=repo, query="add", model_id="gemma4:e4b", session_id="stale-inval")
    assert any(k.startswith("pkg/mod.py:") for k in b3["auto_peek"])
    assert any("updated body marker" in v for v in b3["auto_peek"].values())

    # 6e. Hard --exclude filters fallback literal grep, sweep backfill, and _prioritize_sweep_production_bundle;
    #     sweep backfill uses complete-line delivered bounds (and skips seen on partial single-line truncation)
    (repo / "legacy").mkdir(exist_ok=True)
    (repo / "legacy" / "old_mod.py").write_text(
        "def legacy_fn() -> str:\n    return 'uniq_exclude_tok_777'\n",
        encoding="utf-8",
    )
    (repo / "pkg" / "active_mod.py").write_text(
        "def active_fn() -> str:\n    return 'uniq_exclude_tok_777'\n",
        encoding="utf-8",
    )
    b_ex = store.query_bundle(
        repo_path=repo,
        query="uniq_exclude_tok_777 --exclude=legacy",
        model_id="qwen3-coder:30b",
        session_id="sweep:hard-ex",
    )
    for key in ("source_matches", "ppr_bridge_symbols", "literal_grep_matches"):
        assert not any("legacy/" in str(item) for item in (b_ex.get(key) or []))
    assert not any(k.startswith("legacy/") for k in (b_ex.get("auto_peek") or {}))

    # Sweep backfill partial single-line truncation does NOT consume ws_seen_peeks / repo_seen_peeks
    multi_line = repo / "pkg" / "backfill_trunc.py"
    multi_line.write_text(
        "def backfill_target_fn() -> int:\n" + "".join(f"    v_{i} = {i} * 12345\n" for i in range(1, 20)) + "    return v_1\n",
        encoding="utf-8",
    )
    orig_qcb = store_mod.sw_core.query_compound_bundle
    monkeypatch.setattr(
        store_mod.sw_core,
        "query_compound_bundle",
        lambda *_a, **_kw: {
            "source_matches": ["pkg/backfill_trunc.py:1-21 | backfill_target_fn -> def backfill_target_fn()"],
            "ppr_bridge_symbols": [],
            "inbound_callers": [],
            "test_matches": [],
            "literal_grep_matches": [],
            "auto_peek": {},
        },
    )
    # 12 chars cuts line 1 mid-line -> must NOT mark seen!
    store.query_bundle(
        repo_path=repo,
        query="backfill_target_fn",
        model_id="qwen3-coder:30b",
        session_id="sweep:bf-tiny",
        max_peek_chars=12,
    )
    # 90 chars delivers first ~3 lines completely and cuts next line mid-line -> records ONLY delivered complete lines!
    b_bf_part = store.query_bundle(
        repo_path=repo,
        query="backfill_target_fn",
        model_id="qwen3-coder:30b",
        session_id="sweep:bf-part",
        max_peek_chars=90,
    )
    monkeypatch.setattr(store_mod.sw_core, "query_compound_bundle", orig_qcb)

    m_conn, _, _ = store._open_model_db("qwen3-coder:30b")
    r_conn, _, _ = store._open_repo_db(repo)
    try:
        tiny_ws = m_conn.execute(
            "SELECT span_key FROM ws_seen_peeks WHERE session_id = 'sweep:bf-tiny'"
        ).fetchall()
        tiny_repo = r_conn.execute(
            "SELECT span_key FROM repo_seen_peeks WHERE session_id = 'sweep:bf-tiny'"
        ).fetchall()
        part_ws = [
            r[0]
            for r in m_conn.execute(
                "SELECT span_key FROM ws_seen_peeks WHERE session_id = 'sweep:bf-part'"
            ).fetchall()
        ]
    finally:
        m_conn.close()
        r_conn.close()

    assert tiny_ws == []
    assert tiny_repo == []
    assert part_ws and all(k.startswith("pkg/backfill_trunc.py:1-") and not k.endswith("-21") for k in part_ws)
    assert any(k in b_bf_part["auto_peek"] for k in part_ws)


# ---------------------------------------------------------------------------
# R03 Lens 2 Regression Tests (L2-A through L2-E)
# ---------------------------------------------------------------------------


def test_r03_l2a_replace_span_byte_wipe_blocks_short_line_truncation_and_protects_last_good_py(
    tmp_path: Path,
) -> None:
    store = SymWALStore(tmp_path / "r03_l2a_store")
    repo = tmp_path / "r03_l2a_repo"
    _init_repo(repo)

    wide_py = repo / "pkg" / "wide_one_liner.py"
    orig_src = f'blob = "{"x" * 5000}"\n'
    assert len(orig_src.encode("utf-8")) == 5010
    wide_py.write_text(orig_src, encoding="utf-8")
    subprocess.run(["git", "add", "pkg/wide_one_liner.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "add wide one liner"], cwd=repo, check=True)

    # Seed an authoritative last_good_py snapshot in repo meta before the wipe attempt
    r_conn, _, _ = store._open_repo_db(repo)
    try:
        r_conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES ('last_good_py:pkg/wide_one_liner.py', 'sentinel_good')"
        )
        r_conn.commit()
    finally:
        r_conn.close()

    with pytest.raises(ValueError, match="WipedModuleError"):
        store.replace_span(
            repo_path=repo,
            target_span="pkg/wide_one_liner.py:1-1",
            new_code='blob = ""',
            model_id="gemma4:e4b",
            session_id="r03-l2a",
        )

    assert wide_py.read_text(encoding="utf-8") == orig_src
    r_conn, _, _ = store._open_repo_db(repo)
    try:
        lg_val = r_conn.execute(
            "SELECT value FROM meta WHERE key = 'last_good_py:pkg/wide_one_liner.py'"
        ).fetchone()[0]
    finally:
        r_conn.close()
    assert lg_val == "sentinel_good"


def test_r03_l2b_pybot_legacy_db_migration_and_isolation(tmp_path: Path) -> None:
    store_dir = tmp_path / "r03_l2b_store"
    pybot_dir = store_dir / "pybot"
    pybot_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pre-R02 pybot_{slug}_{digest}.sqlite with matching owner migrates cleanly to pybot_v2_
    session_id = "user:legacy-mig"
    slug = "user_legacy-mig"
    digest = hashlib.blake2b(session_id.encode("utf-8"), digest_size=4).hexdigest()
    legacy_db = pybot_dir / f"pybot_{slug}_{digest}.sqlite"
    target_db = pybot_dir / f"pybot_v2_{slug}_{digest}.sqlite"

    # Populate via a temporary v2 instance then move back to legacy R01 filename
    seed = PyBotSymWALMemory(session_id=session_id, store_dir=store_dir)
    seed.run_turn(
        lambda _t, m: (
            m.update(
                {
                    "user": {"name": "Ada"},
                    "facts_log": [{"key": "city", "value": "Portland", "text": "I live in Portland", "turn": 0}],
                }
            ),
            {"reply": "Nice to meet you Ada in Portland.", "module": "facts"},
        )[1],
        "I am Ada from Portland",
    )
    with seed._db() as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    os.replace(seed.db_path, legacy_db)
    for sc in (Path(f"{seed.db_path}-wal"), Path(f"{seed.db_path}-shm")):
        sc.unlink(missing_ok=True)
    assert legacy_db.is_file() and not target_db.exists()

    migrated = PyBotSymWALMemory(session_id=session_id, store_dir=store_dir)
    assert migrated.db_path == target_db
    assert target_db.is_file()
    assert not legacy_db.exists()
    assert migrated.memory.get("user") == {"name": "Ada"}
    assert migrated.get_facts().get("city") == ["Portland"]
    assert any("Portland" in r["user"] for r in migrated.recall_turns("Portland"))

    # 2. Un-owned legacy pybot_{slug}.sqlite stays isolated (does NOT migrate)
    unowned_sid = "legacy-unowned"
    unowned_legacy = pybot_dir / f"pybot_{unowned_sid}.sqlite"
    conn = sqlite3.connect(str(unowned_legacy))
    try:
        conn.execute(
            "CREATE TABLE session_state (key TEXT PRIMARY KEY, json_val TEXT NOT NULL, updated_at REAL NOT NULL)"
        )
        conn.execute(
            "INSERT INTO session_state(key, json_val, updated_at) VALUES ('topic', '\"secret_unowned\"', 1.0)"
        )
        conn.commit()
    finally:
        conn.close()

    fresh_unowned = PyBotSymWALMemory(session_id=unowned_sid, store_dir=store_dir)
    assert fresh_unowned.db_path.name.startswith("pybot_v2_")
    assert unowned_legacy.is_file()
    assert "topic" not in fresh_unowned.memory

    # 3. Mismatched-owner legacy DB stays isolated (does NOT migrate)
    mismatch_sid = "team/shared"
    mismatch_slug = "team_shared"
    mismatch_digest = hashlib.blake2b(mismatch_sid.encode("utf-8"), digest_size=4).hexdigest()
    mismatch_legacy = pybot_dir / f"pybot_{mismatch_slug}_{mismatch_digest}.sqlite"
    conn = sqlite3.connect(str(mismatch_legacy))
    try:
        conn.execute(
            "CREATE TABLE session_state (key TEXT PRIMARY KEY, json_val TEXT NOT NULL, updated_at REAL NOT NULL)"
        )
        conn.execute(
            "INSERT INTO session_state(key, json_val, updated_at) VALUES ('__symwal_session_id__', ?, 1.0)",
            (json.dumps("team:other"),),
        )
        conn.execute(
            "INSERT INTO session_state(key, json_val, updated_at) VALUES ('topic', '\"other_owner\"', 1.0)"
        )
        conn.commit()
    finally:
        conn.close()

    fresh_mismatch = PyBotSymWALMemory(session_id=mismatch_sid, store_dir=store_dir)
    assert fresh_mismatch.db_path.name.startswith("pybot_v2_")
    assert mismatch_legacy.is_file()
    assert "topic" not in fresh_mismatch.memory

    # 4. Locked legacy DB raises OperationalError instead of silently initializing a divergent target_path
    locked_sid = "locked-legacy"
    locked_digest = hashlib.blake2b(locked_sid.encode("utf-8"), digest_size=4).hexdigest()
    locked_legacy = pybot_dir / f"pybot_{locked_sid}_{locked_digest}.sqlite"
    locked_target = pybot_dir / f"pybot_v2_{locked_sid}_{locked_digest}.sqlite"
    conn = sqlite3.connect(str(locked_legacy))
    try:
        conn.execute(
            "CREATE TABLE session_state (key TEXT PRIMARY KEY, json_val TEXT NOT NULL, updated_at REAL NOT NULL)"
        )
        conn.execute(
            "INSERT INTO session_state(key, json_val, updated_at) VALUES ('__symwal_session_id__', ?, 1.0)",
            (json.dumps(locked_sid),),
        )
        conn.commit()
    finally:
        conn.close()

    locker = sqlite3.connect(str(locked_legacy), isolation_level=None)
    try:
        locker.execute("BEGIN EXCLUSIVE")
        with pytest.raises(sqlite3.OperationalError, match="busy/locked"):
            PyBotSymWALMemory(session_id=locked_sid, store_dir=store_dir)
        assert not locked_target.exists()
    finally:
        locker.execute("ROLLBACK")
        locker.close()


def test_r03_l2c_sync_sweep_normalizes_ordinary_scope_and_keeps_sweep_scope(tmp_path: Path) -> None:
    store = SymWALStore(tmp_path / "r03_l2c_store")
    repo = tmp_path / "r03_l2c_repo"
    _init_repo(repo)

    # Ordinary session ticket synced to shared repo_sweep_tickets normalizes session_scope to ''
    store.manage_ticket(
        repo_path=repo,
        action="write",
        model_id="gemma4:e4b",
        session_id="ordinary",
        root_cause="Ordinary issue to import",
        work_items="pkg/mod.py:1-2",
    )
    sync_res = store.sync_sweep_lineage_from_models()
    assert sync_res["tickets_synced"] >= 1

    r_conn, _, _ = store._open_repo_db(repo)
    try:
        scope_row = r_conn.execute(
            "SELECT session_scope, status FROM repo_sweep_tickets ORDER BY id DESC LIMIT 1"
        ).fetchone()
    finally:
        r_conn.close()
    assert scope_row == ("", "ACTIVE")

    # Resolving under sweep:1 cleanly resolves the imported ordinary ticket
    res_ord = store.manage_ticket(
        repo_path=repo,
        action="resolve",
        model_id="gemma4:e4b",
        session_id="sweep:1",
        reason="Fixed imported ticket",
    )
    assert res_ord["resolved_ticket_id"] is not None
    assert res_ord["active_ticket"] is None

    # Genuine sweep:2 ticket synced from a model stays generation-scoped and cannot be closed by sweep:1
    m_conn, _, _ = store._open_model_db("qwen3-coder:30b")
    try:
        _, ws_hash = store.repo_db_path(repo)[1], None
        r_conn, ws_hash, _ = store._open_repo_db(repo)
        r_conn.close()
        m_conn.execute(
            """
            INSERT INTO ws_tickets(ws_hash, repo_root, status, supersedes_id, spec_text, superseded_reason, git_diff_stat, session_scope, shared_ticket_id, created_at)
            VALUES (?, ?, 'ACTIVE', NULL, 'root_cause: Gen2 only', '', '', 'sweep:2', NULL, ?)
            """,
            (ws_hash, str(repo), time.time() + 10.0),
        )
        m_conn.commit()
    finally:
        m_conn.close()

    store.sync_sweep_lineage_from_models()
    r_conn, _, _ = store._open_repo_db(repo)
    try:
        gen2_row = r_conn.execute(
            "SELECT session_scope, status FROM repo_sweep_tickets WHERE status = 'ACTIVE' ORDER BY id DESC LIMIT 1"
        ).fetchone()
    finally:
        r_conn.close()
    assert gen2_row == ("sweep:2", "ACTIVE")

    # Wrong sweep generation must NOT resolve sweep:2 ticket
    res_wrong = store.manage_ticket(
        repo_path=repo,
        action="resolve",
        model_id="gemma4:e4b",
        session_id="sweep:1",
        reason="Wrong generation",
    )
    assert res_wrong["resolved_ticket_id"] is None
    assert res_wrong["active_ticket"] is not None

    # Matching sweep:2 resolves it cleanly
    res_right = store.manage_ticket(
        repo_path=repo,
        action="resolve",
        model_id="gemma4:e4b",
        session_id="sweep:2",
        reason="Matched generation",
    )
    assert res_right["resolved_ticket_id"] is not None
    assert res_right["active_ticket"] is None


def test_r03_l2d_separate_indexing_invalidates_ws_seen_peeks_and_prevents_resurrection(
    tmp_path: Path,
) -> None:
    store = SymWALStore(tmp_path / "r03_l2d_store")
    repo = tmp_path / "r03_l2d_repo"
    _init_repo(repo)
    (repo / "pkg" / "peer.py").write_text("def peer_helper() -> int:\n    return 7\n", encoding="utf-8")
    (repo / "pkg" / "third.py").write_text("def gamma_widget() -> int:\n    return 9\n", encoding="utf-8")
    mod_py = repo / "pkg" / "mod.py"

    # 1. Single-model: bundle -> same-line-count edit -> audit_workspace (different model indexes repo.sqlite) -> bundle
    b1 = store.query_bundle(repo_path=repo, query="add", model_id="gemma4:e4b", session_id="l2d-single")
    assert any(k.startswith("pkg/mod.py:") for k in b1["auto_peek"])
    assert any("return a + b" in v for v in b1["auto_peek"].values())

    # Same line count (2 lines) edit!
    mod_py.write_text("def add(a: int, b: int) -> int:\n    return a + b + 111\n", encoding="utf-8")
    os.utime(mod_py, (time.time() + 10, time.time() + 10))
    # Separate audit_workspace reindexes repo.sqlite before gemma4:e4b queries again
    store.audit_workspace(repo_path=repo, model_id="qwen3-coder:30b", session_id="l2d-audit", read_only=True)

    b2 = store.query_bundle(repo_path=repo, query="add", model_id="gemma4:e4b", session_id="l2d-single")
    assert any(k.startswith("pkg/mod.py:") for k in b2["auto_peek"])
    assert any("return a + b + 111" in v for v in b2["auto_peek"].values())

    # 2. Multi-model shared sweep: m1 bundle -> edit -> m2 bundle (reindexes repo.sqlite on other file) -> m1 bundle
    m1_b1 = store.query_bundle(repo_path=repo, query="add", model_id="gemma4:e4b", session_id="sweep:l2d-multi")
    assert any(k.startswith("pkg/mod.py:") for k in m1_b1["auto_peek"])
    assert any("return a + b + 111" in v for v in m1_b1["auto_peek"].values())

    # Edit pkg/mod.py with same line count (2 lines)
    mod_py.write_text("def add(a: int, b: int) -> int:\n    return a + b + 222\n", encoding="utf-8")
    os.utime(mod_py, (time.time() + 20, time.time() + 20))

    # m2 runs query_bundle for peer_helper -> reindexes repo.sqlite and clears repo_seen_peeks for pkg/mod.py
    store.query_bundle(repo_path=repo, query="peer_helper", model_id="qwen3-coder:30b", session_id="sweep:l2d-multi")
    r_conn, _, _ = store._open_repo_db(repo)
    try:
        mod_in_repo_before = r_conn.execute(
            "SELECT span_key FROM repo_seen_peeks WHERE session_id = 'sweep:l2d-multi' AND span_key LIKE 'pkg/mod.py:%'"
        ).fetchall()
    finally:
        r_conn.close()
    assert mod_in_repo_before == []

    # When m1 queries an unrelated unseen file (gamma_widget), m1 evicts its stale pkg/mod.py entry
    # and MUST NOT resurrect pkg/mod.py into repo_seen_peeks!
    store.query_bundle(repo_path=repo, query="gamma_widget", model_id="gemma4:e4b", session_id="sweep:l2d-multi")
    r_conn, _, _ = store._open_repo_db(repo)
    try:
        mod_in_repo_after_third = r_conn.execute(
            "SELECT span_key FROM repo_seen_peeks WHERE session_id = 'sweep:l2d-multi' AND span_key LIKE 'pkg/mod.py:%'"
        ).fetchall()
    finally:
        r_conn.close()
    assert mod_in_repo_after_third == []

    # Now m1 queries add -> must show updated source (return a + b + 222) instead of hiding it as already_shown
    m1_b2 = store.query_bundle(repo_path=repo, query="add", model_id="gemma4:e4b", session_id="sweep:l2d-multi")
    assert any(k.startswith("pkg/mod.py:") for k in m1_b2["auto_peek"])
    assert any("return a + b + 222" in v for v in m1_b2["auto_peek"].values())


def test_r03_l2e_busy_clean_slug_migration_raises_instead_of_diverging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SymWALStore(tmp_path / "r03_l2e_store")
    profiles_file = tmp_path / "r03_l2e_profiles.json"

    # Start with a single configured model using clean slug team_alpha.sqlite
    profiles_file.write_text(
        json.dumps(
            {
                "models": {
                    "team:alpha": {
                        "node": "local",
                        "context_tokens": 16384,
                        "role": "Alpha",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SYMWAL_PROFILES_FILE", str(profiles_file))
    store.remember_guardrail("team:alpha", "pre_collision_rule", "Must never diverge on busy migration.")
    _, clean_db = store.model_db_path("team:alpha")
    assert clean_db.name == "team_alpha.sqlite"
    assert clean_db.is_file()

    # Introduce colliding profile team/alpha so team:alpha now targets digest-suffixed DB
    profiles_file.write_text(
        json.dumps(
            {
                "models": {
                    "team:alpha": {"node": "local", "context_tokens": 16384, "role": "Alpha"},
                    "team/alpha": {"node": "local", "context_tokens": 16384, "role": "Slash Alpha"},
                }
            }
        ),
        encoding="utf-8",
    )
    _, digest_target = store.model_db_path("team:alpha")
    assert digest_target != clean_db
    assert not digest_target.exists()

    # 1. Under WAL mode + BEGIN EXCLUSIVE, owner verification succeeds and checkpoint busy defers cleanly to clean_db
    wal_locker = sqlite3.connect(str(clean_db), isolation_level=None)
    try:
        wal_locker.execute("BEGIN EXCLUSIVE")
        deferred_conn, _, deferred_path = store._open_model_db("team:alpha")
        deferred_conn.close()
        assert deferred_path == clean_db
        assert not digest_target.exists()
    finally:
        wal_locker.execute("ROLLBACK")
        wal_locker.close()

    # 2. Under rollback journal (DELETE) mode + BEGIN EXCLUSIVE, owner verification itself hits database-is-locked;
    #    opening team:alpha MUST raise OperationalError instead of silently creating a divergent empty digest DB!
    j_conn = sqlite3.connect(str(clean_db), isolation_level=None)
    try:
        j_conn.execute("PRAGMA journal_mode=DELETE")
    finally:
        j_conn.close()

    locker = sqlite3.connect(str(clean_db), isolation_level=None)
    try:
        locker.execute("BEGIN EXCLUSIVE")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            store._open_model_db("team:alpha")
        assert not digest_target.exists()
        assert clean_db.is_file()
    finally:
        locker.execute("ROLLBACK")
        locker.close()

    # 3. Once unlocked, migration succeeds cleanly and preserves pre_collision_rule
    m_conn, canonical, migrated_db = store._open_model_db("team:alpha")
    try:
        assert canonical == "team:alpha"
        assert migrated_db == digest_target
        assert digest_target.is_file()
        assert not clean_db.exists()
        keys = {r[0] for r in m_conn.execute("SELECT pattern_key FROM model_guardrails").fetchall()}
        assert "pre_collision_rule" in keys
    finally:
        m_conn.close()


# ---------------------------------------------------------------------------
# R04 Lens 2 Regression Tests (L2-1 through L2-5)
# ---------------------------------------------------------------------------


def test_r04_l2_1_deferred_pybot_migration_switches_seamlessly_when_peer_promotes(tmp_path: Path) -> None:
    store_dir = tmp_path / "r04_l2_1_store"
    pybot_dir = store_dir / "pybot"
    pybot_dir.mkdir(parents=True, exist_ok=True)

    session_id = "user:deferred-peer"
    slug = "user_deferred-peer"
    digest = hashlib.blake2b(session_id.encode("utf-8"), digest_size=4).hexdigest()
    legacy_db = pybot_dir / f"pybot_{slug}_{digest}.sqlite"
    target_db = pybot_dir / f"pybot_v2_{slug}_{digest}.sqlite"

    seed = PyBotSymWALMemory(session_id=session_id, store_dir=store_dir)
    seed.run_turn(
        lambda _t, m: (
            m.update(
                {
                    "user": {"name": "Grace"},
                    "facts_log": [{"key": "city", "value": "Seattle", "text": "I live in Seattle", "turn": 0}],
                }
            ),
            {"reply": "Hello Grace in Seattle.", "module": "facts"},
        )[1],
        "I am Grace from Seattle",
    )
    with seed._db() as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    os.replace(seed.db_path, legacy_db)
    for sc in (Path(f"{seed.db_path}-wal"), Path(f"{seed.db_path}-shm")):
        sc.unlink(missing_ok=True)
    assert legacy_db.is_file() and not target_db.exists()

    # Hold a WAL reader snapshot + create a WAL frame so PRAGMA wal_checkpoint(TRUNCATE) returns busy != 0
    blocker = sqlite3.connect(str(legacy_db), isolation_level=None)
    try:
        blocker.execute("PRAGMA journal_mode=WAL")
        blocker.execute("BEGIN")
        blocker.execute("SELECT COUNT(*) FROM session_state").fetchall()
        writer = sqlite3.connect(str(legacy_db), timeout=5.0)
        try:
            writer.execute(
                "INSERT OR REPLACE INTO session_state(key, json_val, updated_at) VALUES ('topic', '\"weather\"', 2.0)"
            )
            writer.commit()
        finally:
            writer.close()

        mem1 = PyBotSymWALMemory(session_id=session_id, store_dir=store_dir)
        assert mem1.db_path == legacy_db
        assert not target_db.exists()
    finally:
        blocker.execute("ROLLBACK")
        blocker.close()

    # Peer mem2 promotes legacy_db -> target_db
    mem2 = PyBotSymWALMemory(session_id=session_id, store_dir=store_dir)
    assert mem2.db_path == target_db
    assert target_db.is_file()
    assert not legacy_db.exists()

    # Live deferred instance mem1 seamlessly switches to target_db without failing or recreating zombie legacy_db
    assert mem1.get_facts().get("city") == ["Seattle"]
    assert mem1.db_path == target_db
    assert not legacy_db.exists()

    mem1.run_turn(
        lambda _t, m: (
            m.setdefault("facts_log", []).append(
                {"key": "hobby", "value": "kayaking", "text": "I love kayaking", "turn": 1}
            ),
            {"reply": "Kayaking sounds great.", "module": "facts"},
        )[1],
        "I love kayaking",
    )
    assert not legacy_db.exists()
    assert mem2.get_facts().get("hobby") == ["kayaking"]


def test_r04_l2_2_sync_sweep_normalizes_preexisting_ordinary_scope_tickets(tmp_path: Path) -> None:
    store = SymWALStore(tmp_path / "r04_l2_2_store")
    repo = tmp_path / "r04_l2_2_repo"
    _init_repo(repo)

    # Seed pre-existing c2643594-style ACTIVE repo_sweep_tickets row with session_scope='ordinary' on already_v10 DB
    r_conn, ws_hash, _ = store._open_repo_db(repo)
    try:
        r_conn.execute(
            """
            INSERT INTO repo_sweep_tickets(
                ws_hash, repo_root, owner_model, status, supersedes_id, spec_text,
                superseded_reason, git_diff_stat, session_scope, created_at
            ) VALUES (?, ?, 'gemma4:e4b', 'ACTIVE', NULL, 'root_cause: Preexisting ordinary', '', '', 'ordinary', 100.0)
            """,
            (ws_hash, str(repo)),
        )
        r_conn.commit()
    finally:
        r_conn.close()

    # Also seed matching model ticket so the deduplication path executes on sync
    m_conn, _, _ = store._open_model_db("gemma4:e4b")
    try:
        m_conn.execute(
            """
            INSERT INTO ws_tickets(
                ws_hash, repo_root, status, supersedes_id, spec_text,
                superseded_reason, git_diff_stat, session_scope, shared_ticket_id, created_at
            ) VALUES (?, ?, 'ACTIVE', NULL, 'root_cause: Preexisting ordinary', '', '', 'ordinary', NULL, 100.0)
            """,
            (ws_hash, str(repo)),
        )
        m_conn.commit()
    finally:
        m_conn.close()

    store.sync_sweep_lineage_from_models()
    r_conn, _, _ = store._open_repo_db(repo)
    try:
        norm_row = r_conn.execute(
            "SELECT session_scope, status FROM repo_sweep_tickets WHERE status = 'ACTIVE' ORDER BY id DESC LIMIT 1"
        ).fetchone()
    finally:
        r_conn.close()
    assert norm_row == ("", "ACTIVE")

    # Resolving under sweep:1 now succeeds cleanly
    res_1 = store.manage_ticket(
        repo_path=repo,
        action="resolve",
        model_id="gemma4:e4b",
        session_id="sweep:1",
        reason="Resolved normalized ticket",
    )
    assert res_1["resolved_ticket_id"] is not None
    assert res_1["active_ticket"] is None

    # Genuine sweep:2 row stays scoped across sync_sweep_lineage_from_models and migration
    r_conn, _, _ = store._open_repo_db(repo)
    try:
        r_conn.execute(
            """
            INSERT INTO repo_sweep_tickets(
                ws_hash, repo_root, owner_model, status, supersedes_id, spec_text,
                superseded_reason, git_diff_stat, session_scope, created_at
            ) VALUES (?, ?, 'qwen3-coder:30b', 'ACTIVE', NULL, 'root_cause: Scoped sweep2', '', '', 'sweep:2', 200.0)
            """,
            (ws_hash, str(repo)),
        )
        r_conn.execute("DELETE FROM meta WHERE key = 'schema_v10'")
        r_conn.commit()
    finally:
        r_conn.close()

    # Re-opening runs _open_repo_db migration block and must preserve sweep:2
    r_conn, _, _ = store._open_repo_db(repo)
    try:
        sw2_row = r_conn.execute(
            "SELECT session_scope, status FROM repo_sweep_tickets WHERE status = 'ACTIVE' ORDER BY id DESC LIMIT 1"
        ).fetchone()
    finally:
        r_conn.close()
    assert sw2_row == ("sweep:2", "ACTIVE")

    store.sync_sweep_lineage_from_models()
    wrong_res = store.manage_ticket(
        repo_path=repo, action="resolve", model_id="gemma4:e4b", session_id="sweep:1", reason="Wrong gen"
    )
    assert wrong_res["resolved_ticket_id"] is None
    right_res = store.manage_ticket(
        repo_path=repo, action="resolve", model_id="gemma4:e4b", session_id="sweep:2", reason="Right gen"
    )
    assert right_res["resolved_ticket_id"] is not None
    assert right_res["active_ticket"] is None


def test_r04_l2_3_legacy_unsigned_ordinary_ws_seen_peeks_evicted_after_cross_model_reindex(tmp_path: Path) -> None:
    store = SymWALStore(tmp_path / "r04_l2_3_store")
    repo = tmp_path / "r04_l2_3_repo"
    _init_repo(repo)
    mod_py = repo / "pkg" / "mod.py"

    b1 = store.query_bundle(repo_path=repo, query="add", model_id="gemma4:e4b", session_id="ord-unsigned")
    assert any(k.startswith("pkg/mod.py:") for k in b1["auto_peek"])

    # Simulate legacy unsigned ws_seen_peeks row (file_sig = '') in ordinary session
    m_conn, _, _ = store._open_model_db("gemma4:e4b")
    try:
        m_conn.execute("UPDATE ws_seen_peeks SET file_sig = '' WHERE session_id = 'ord-unsigned'")
        m_conn.commit()
    finally:
        m_conn.close()

    # Edit pkg/mod.py with same line count, then let a second model reindex repo.sqlite
    mod_py.write_text("def add(a: int, b: int) -> int:\n    return a + b + 333\n", encoding="utf-8")
    os.utime(mod_py, (time.time() + 15, time.time() + 15))
    store.audit_workspace(repo_path=repo, model_id="qwen3-coder:30b", session_id="other-audit", read_only=True)

    # First model queries again -> legacy unsigned row is evicted and updated source is returned
    b2 = store.query_bundle(repo_path=repo, query="add", model_id="gemma4:e4b", session_id="ord-unsigned")
    assert any(k.startswith("pkg/mod.py:") for k in b2["auto_peek"])
    assert any("return a + b + 333" in v for v in b2["auto_peek"].values())

    m_conn, _, _ = store._open_model_db("gemma4:e4b")
    try:
        sigs = [
            str(r[0])
            for r in m_conn.execute(
                "SELECT file_sig FROM ws_seen_peeks WHERE session_id = 'ord-unsigned' AND span_key LIKE 'pkg/mod.py:%'"
            ).fetchall()
        ]
    finally:
        m_conn.close()
    assert sigs and all(sigs)


def test_r04_l2_4_replace_span_baseline_lookup_failure_fails_closed_and_nongit_byte_wipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import symwal.store as store_mod

    store = SymWALStore(tmp_path / "r04_l2_4_store")
    repo = tmp_path / "r04_l2_4_repo"
    _init_repo(repo)

    wide_py = repo / "pkg" / "wide_fail_closed.py"
    orig_src = f'blob = "{"y" * 5000}"\n'
    assert len(orig_src.encode("utf-8")) == 5010
    wide_py.write_text(orig_src, encoding="utf-8")
    subprocess.run(["git", "add", "pkg/wide_fail_closed.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "add wide_fail_closed"], cwd=repo, check=True)

    # 1. Mocked _git_show_baseline timeout/failure -> (False, b"", False) must fail closed with RuntimeError
    def _timeout_baseline(_root: Path, _ref: str, _rel: str, errs: list[str] | None = None, **_kw):
        if errs is not None:
            errs.append("git show timed out")
        return False, b"", False

    monkeypatch.setattr(store_mod.sw_core, "_git_show_baseline", _timeout_baseline)
    with pytest.raises(RuntimeError, match="Failed to verify git baseline"):
        store.replace_span(
            repo_path=repo,
            target_span="pkg/wide_fail_closed.py:1-1",
            new_code='blob = ""',
            model_id="gemma4:e4b",
            session_id="r04-l2-4",
        )
    assert wide_py.read_text(encoding="utf-8") == orig_src

    # 2. Genuinely untracked file -> (False, b"", True) succeeds normally
    untracked_py = repo / "pkg" / "brand_new_untracked.py"
    untracked_py.write_text(orig_src, encoding="utf-8")
    monkeypatch.setattr(
        store_mod.sw_core,
        "_git_show_baseline",
        lambda _root, _ref, _rel, _errs=None, **_kw: (False, b"", True),
    )
    res_untracked = store.replace_span(
        repo_path=repo,
        target_span="pkg/brand_new_untracked.py:1-1",
        new_code='blob = ""',
        model_id="gemma4:e4b",
        session_id="r04-l2-4",
    )
    assert res_untracked["filepath"] == "pkg/brand_new_untracked.py"
    assert untracked_py.read_text(encoding="utf-8") == 'blob = ""\n'

    # 3. Non-git directory still enforces 30% byte-wipe guard against orig_bytes
    nongit_dir = tmp_path / "r04_l2_4_nongit"
    (nongit_dir / "pkg").mkdir(parents=True)
    nongit_py = nongit_dir / "pkg" / "wide_nongit.py"
    nongit_py.write_text(orig_src, encoding="utf-8")
    with pytest.raises(ValueError, match="WipedModuleError"):
        store.replace_span(
            repo_path=nongit_dir,
            target_span="pkg/wide_nongit.py:1-1",
            new_code='blob = ""',
            model_id="gemma4:e4b",
            session_id="r04-l2-4-ng",
        )
    assert nongit_py.read_text(encoding="utf-8") == orig_src


def test_r04_l2_5_surr_and_colon_filenames_peek_spans_and_query_bundle_end_to_end(tmp_path: Path) -> None:
    from symwal.text import sqlite_safe_text

    store = SymWALStore(tmp_path / "r04_l2_5_store")
    repo = tmp_path / "r04_l2_5_repo"
    _init_repo(repo)

    colon_py = repo / "pkg" / "a:b.py"
    colon_py.write_text("def colon_alpha_fn() -> int:\n    return 101\n", encoding="utf-8")

    surr_path = Path(os.fsdecode(os.fsencode(repo / "pkg") + b"/mod_\xff.py"))
    try:
        surr_path.write_text("def surr_beta_fn() -> int:\n    return 202\n", encoding="utf-8")
    except OSError:
        pytest.skip("Filesystem does not support non-UTF-8 filenames")
    surr_rel = sqlite_safe_text(surr_path.relative_to(repo).as_posix())
    assert surr_rel == "__symwal_surr__/pkg/mod_%FF.py"

    # 1. peek_spans handles both literal colon path and __symwal_surr__/ path and persists valid file_sig
    pk = store.peek_spans(
        repo_path=repo,
        targets=["pkg/a:b.py:1-2", f"{surr_rel}:1-2"],
        model_id="gemma4:e4b",
        session_id="l2-5-peek",
    )
    assert "pkg/a:b.py:1-2" in pk["peeks"]
    assert "colon_alpha_fn" in pk["peeks"]["pkg/a:b.py:1-2"]
    assert f"{surr_rel}:1-2" in pk["peeks"]
    assert "surr_beta_fn" in pk["peeks"][f"{surr_rel}:1-2"]

    with pytest.raises(ValueError, match="Malformed line range"):
        store.peek_spans(
            repo_path=repo,
            targets=["pkg/a:b.py:bad"],
            model_id="gemma4:e4b",
            session_id="l2-5-peek",
        )

    m_conn, _, _ = store._open_model_db("gemma4:e4b")
    try:
        peek_sigs = dict(
            m_conn.execute(
                "SELECT span_key, file_sig FROM ws_seen_peeks WHERE session_id = 'l2-5-peek'"
            ).fetchall()
        )
    finally:
        m_conn.close()
    assert peek_sigs.get("pkg/a:b.py:1-2")
    assert peek_sigs.get(f"{surr_rel}:1-2")

    # 2. query_bundle works end-to-end on both paths without evicting valid file_sig on subsequent turns
    b_col1 = store.query_bundle(
        repo_path=repo, query="colon_alpha_fn", model_id="gemma4:e4b", session_id="l2-5-bundle"
    )
    assert any(k.startswith("pkg/a:b.py:") for k in b_col1["auto_peek"])
    m_conn, _, _ = store._open_model_db("gemma4:e4b")
    try:
        col_before = {
            str(r[0]): (float(r[1]), str(r[2]))
            for r in m_conn.execute(
                "SELECT span_key, created_at, file_sig FROM ws_seen_peeks WHERE session_id = 'l2-5-bundle' AND span_key LIKE 'pkg/a:b.py:%'"
            ).fetchall()
        }
    finally:
        m_conn.close()
    assert col_before and all(sig for _ts, sig in col_before.values())

    b_col2 = store.query_bundle(
        repo_path=repo, query="colon_alpha_fn", model_id="gemma4:e4b", session_id="l2-5-bundle"
    )
    assert any("pkg/a:b.py:1-2" in str(x) for x in (b_col2.get("already_shown_in_prior_init") or []))
    assert not any(k.startswith("pkg/a:b.py:") for k in (b_col2.get("auto_peek") or {}))
    m_conn, _, _ = store._open_model_db("gemma4:e4b")
    try:
        col_after = {
            str(r[0]): (float(r[1]), str(r[2]))
            for r in m_conn.execute(
                "SELECT span_key, created_at, file_sig FROM ws_seen_peeks WHERE session_id = 'l2-5-bundle' AND span_key LIKE 'pkg/a:b.py:%'"
            ).fetchall()
        }
    finally:
        m_conn.close()
    assert col_after == col_before

    b_sur1 = store.query_bundle(
        repo_path=repo, query="surr_beta_fn", model_id="gemma4:e4b", session_id="l2-5-bundle"
    )
    assert any(k.startswith(f"{surr_rel}:") for k in b_sur1["auto_peek"])
    b_sur2 = store.query_bundle(
        repo_path=repo, query="surr_beta_fn", model_id="gemma4:e4b", session_id="l2-5-bundle"
    )
    assert b_sur2.get("already_shown_in_prior_init")
    assert not any(k.startswith(f"{surr_rel}:") for k in (b_sur2.get("auto_peek") or {}))

    m_conn, _, _ = store._open_model_db("gemma4:e4b")
    try:
        bundle_sigs = dict(
            m_conn.execute(
                "SELECT span_key, file_sig FROM ws_seen_peeks WHERE session_id = 'l2-5-bundle'"
            ).fetchall()
        )
    finally:
        m_conn.close()
    assert any(k.startswith("pkg/a:b.py:") and v for k, v in bundle_sigs.items())
    assert any(k.startswith(f"{surr_rel}:") and v for k, v in bundle_sigs.items())


# ---------------------------------------------------------------------------
# R05 Lens 2 regression tests (L2-1 through L2-4)
# ---------------------------------------------------------------------------


def test_r05_l2_1_canonical_surr_prefix_replace_span_certify_and_retrieval(tmp_path: Path) -> None:
    from symwal.store.retrieval import _current_file_peek_sig

    store = SymWALStore(tmp_path / "r05_l2_1_store")
    repo = tmp_path / "r05_l2_1_repo"
    _init_repo(repo)

    # 1. Both pkg/mod.py and literal __symwal_surr__/pkg/mod.py exist
    real_mod = repo / "pkg" / "mod.py"
    orig_real_mod = real_mod.read_text(encoding="utf-8")
    lit_surr_mod = repo / "__symwal_surr__" / "pkg" / "mod.py"
    lit_surr_mod.parent.mkdir(parents=True, exist_ok=True)
    lit_surr_mod.write_text("VAL = 1\n", encoding="utf-8")

    # Editing non-canonical __symwal_surr__/pkg/mod.py edits ONLY the literal file & returns canonical filepath
    res1 = store.replace_span(
        repo_path=repo,
        target_span="__symwal_surr__/pkg/mod.py:1-1",
        new_code="VAL = 2",
        model_id="gemma4:e4b",
        session_id="r05-l2-1",
    )
    assert real_mod.read_text(encoding="utf-8") == orig_real_mod
    assert lit_surr_mod.read_text(encoding="utf-8") == "VAL = 2\n"
    assert res1["filepath"] == "__symwal_surr__/__symwal_surr__/pkg/mod.py"
    json.dumps(res1, allow_nan=False).encode("utf-8")

    # Reusing the returned canonical filepath edits __symwal_surr__/pkg/mod.py again
    res2 = store.replace_span(
        repo_path=repo,
        target_span=f"{res1['filepath']}:1-1",
        new_code="VAL = 3",
        model_id="gemma4:e4b",
        session_id="r05-l2-1",
    )
    assert real_mod.read_text(encoding="utf-8") == orig_real_mod
    assert lit_surr_mod.read_text(encoding="utf-8") == "VAL = 3\n"
    assert res2["filepath"] == "__symwal_surr__/__symwal_surr__/pkg/mod.py"

    # Canonical target whose decoded file does NOT exist must NEVER fall back to literal file
    lit_canonical_name = repo / "__symwal_surr__" / "pkg" / "ghost_%FF.py"
    lit_canonical_name.write_text("GHOST = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="File not found"):
        store.replace_span(
            repo_path=repo,
            target_span="__symwal_surr__/pkg/ghost_%FF.py:1-1",
            new_code="GHOST = 2",
            model_id="gemma4:e4b",
            session_id="r05-l2-1",
        )
    assert lit_canonical_name.read_text(encoding="utf-8") == "GHOST = 1\n"
    assert _current_file_peek_sig(repo.resolve(), "__symwal_surr__/pkg/ghost_%FF.py", {}) is None

    # peek_spans targets literal __symwal_surr__/pkg/mod.py (not pkg/mod.py) and skips missing canonical target
    pk = store.peek_spans(
        repo_path=repo,
        targets=["__symwal_surr__/pkg/mod.py:1-1", "__symwal_surr__/pkg/ghost_%FF.py:1-1"],
        model_id="gemma4:e4b",
        session_id="r05-l2-1",
    )
    assert "__symwal_surr__/__symwal_surr__/pkg/mod.py:1-1" in pk["peeks"]
    assert "VAL = 3" in pk["peeks"]["__symwal_surr__/__symwal_surr__/pkg/mod.py:1-1"]
    assert not any("ghost_" in k for k in pk["peeks"])

    # 2. certify on __symwal_surr__/foo.py alongside foo.py hashes __symwal_surr__/foo.py (NOT foo.py)
    foo_plain = repo / "foo.py"
    foo_plain.write_text("PLAIN_FOO = 1\n", encoding="utf-8")
    foo_surr = repo / "__symwal_surr__" / "foo.py"
    foo_surr.write_text("SURR_FOO = 99\n", encoding="utf-8")

    cert = store.manage_ticket(
        repo_path=repo,
        action="certify",
        model_id="gemma4:e4b",
        session_id="sweep:r05-l2-1",
        target_span="__symwal_surr__/foo.py:1-1",
        note="literal surr foo",
    )
    expected_surr_hash = hashlib.sha256(b"SURR_FOO = 99").hexdigest()[:16]
    plain_hash = hashlib.sha256(b"PLAIN_FOO = 1").hexdigest()[:16]
    assert cert["certified"] == "__symwal_surr__/__symwal_surr__/foo.py:1-1"
    assert cert["span_hash"] == expected_surr_hash
    assert cert["span_hash"] != plain_hash

    # Read-only audit verifies the persisted canonical certified span without false drift
    ro_audit = store.audit_workspace(
        repo_path=repo, model_id="gemma4:e4b", session_id="sweep:r05-l2-1", read_only=True
    )
    assert ro_audit["ok"] is True
    assert ro_audit["drifted_certified_spans"] == []

    # Certify handles colon filenames cleanly and still rejects malformed spans
    colon_file = repo / "pkg" / "a:b.py"
    colon_file.write_text("COLON_X = 7\n", encoding="utf-8")
    cert_col = store.manage_ticket(
        repo_path=repo,
        action="certify",
        model_id="gemma4:e4b",
        session_id="r05-l2-1",
        target_span="pkg/a:b.py:1-1",
    )
    assert cert_col["certified"] == "pkg/a:b.py:1-1"
    with pytest.raises(ValueError, match="Malformed line range"):
        store.manage_ticket(
            repo_path=repo,
            action="certify",
            model_id="gemma4:e4b",
            session_id="r05-l2-1",
            target_span="pkg/a:b.py:bad",
        )


def test_r05_l2_2_preexisting_schema_v10_normalizes_non_sweep_scope_on_open_and_resolve(tmp_path: Path) -> None:
    store = SymWALStore(tmp_path / "r05_l2_2_store")
    repo = tmp_path / "r05_l2_2_repo"
    _init_repo(repo)

    # Simulate a pre-existing schema_v10 DB (keep schema_v10='1', remove schema_v11) with non-sweep scope
    r_conn, ws_hash, _ = store._open_repo_db(repo)
    try:
        r_conn.execute(
            """
            INSERT INTO repo_sweep_tickets(
                ws_hash, repo_root, owner_model, status, supersedes_id, spec_text,
                superseded_reason, git_diff_stat, session_scope, created_at
            ) VALUES (?, ?, 'gemma4:e4b', 'ACTIVE', NULL, 'root_cause: Legacy v10 ordinary', '', '', 'ordinary', 100.0)
            """,
            (ws_hash, str(repo)),
        )
        r_conn.execute("DELETE FROM meta WHERE key = 'schema_v11'")
        r_conn.commit()
        v10_present = r_conn.execute("SELECT value FROM meta WHERE key = 'schema_v10'").fetchone()
        assert v10_present == ("1",)
    finally:
        r_conn.close()

    # Without calling sync_sweep_lineage_from_models, resolving under sweep:1 succeeds immediately
    res = store.manage_ticket(
        repo_path=repo,
        action="resolve",
        model_id="gemma4:e4b",
        session_id="sweep:1",
        reason="Resolved legacy v10 ticket",
    )
    assert res["resolved_ticket_id"] is not None
    assert res["active_ticket"] is None

    r_conn, _, _ = store._open_repo_db(repo)
    try:
        v11_row = r_conn.execute("SELECT value FROM meta WHERE key = 'schema_v11'").fetchone()
        scope_row = r_conn.execute(
            "SELECT session_scope, status FROM repo_sweep_tickets ORDER BY id DESC LIMIT 1"
        ).fetchone()
    finally:
        r_conn.close()
    assert v11_row == ("1",)
    assert scope_row == ("", "RESOLVED")


def test_r05_l2_3_replace_span_git_subdirectory_enforces_byte_wipe_and_last_good_py(tmp_path: Path) -> None:
    store = SymWALStore(tmp_path / "r05_l2_3_store")
    ws = tmp_path / "r05_l2_3_repo"
    _init_repo(ws)

    wide_py = ws / "pkg" / "wide.py"
    orig_src = f'blob = "{"z" * 5000}"\n'
    assert len(orig_src.encode("utf-8")) == 5010
    wide_py.write_text(orig_src, encoding="utf-8")
    multi_py = ws / "pkg" / "multi.py"
    multi_py.write_text("X = 1\nY = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "pkg/wide.py", "pkg/multi.py"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "add wide and multi"], cwd=ws, check=True)

    # Running replace_span rooted in subdirectory ws/pkg must resolve git toplevel and block 30% byte wipe
    with pytest.raises(ValueError, match="WipedModuleError"):
        store.replace_span(
            repo_path=str(ws / "pkg"),
            target_span="wide.py:1-1",
            new_code='blob = ""',
            model_id="gemma4:e4b",
            session_id="r05-l2-3",
        )
    assert wide_py.read_text(encoding="utf-8") == orig_src

    # Surgical edit in subdirectory populates last_good_py against the git toplevel baseline
    res_ok = store.replace_span(
        repo_path=str(ws / "pkg"),
        target_span="multi.py:2-2",
        new_code="Y = 20",
        model_id="gemma4:e4b",
        session_id="r05-l2-3",
    )
    assert res_ok["filepath"] == "multi.py"
    assert multi_py.read_text(encoding="utf-8") == "X = 1\nY = 20\n"
    r_conn, _, _ = store._open_repo_db(ws / "pkg")
    try:
        lg_row = r_conn.execute("SELECT value FROM meta WHERE key = 'last_good_py:multi.py'").fetchone()
    finally:
        r_conn.close()
    assert lg_row is not None and lg_row[0]


def test_r05_l2_4_pybot_db_holds_migration_lock_across_legacy_wal_transaction(tmp_path: Path) -> None:
    store_dir = tmp_path / "r05_l2_4_store"
    session_id = "legacy-wal-race"

    # Seed legacy pybot_<slug>_<digest>.sqlite DB owned by session_id
    seed = PyBotSymWALMemory(session_id=session_id, store_dir=store_dir)
    target_path = seed._target_db_path
    legacy_path = seed.db_dir / target_path.name.replace("pybot_v2_", "pybot_", 1)
    ck_conn = sqlite3.connect(str(target_path), timeout=5.0)
    try:
        ck_conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        ck_conn.close()
    os.replace(target_path, legacy_path)
    for sc in (Path(f"{target_path}-wal"), Path(f"{target_path}-shm")):
        sc.unlink(missing_ok=True)

    # Hold an open read transaction while constructing mem1 so mem1 defers migration and stays on legacy_path
    blocker = sqlite3.connect(str(legacy_path), isolation_level=None)
    try:
        blocker.execute("BEGIN")
        blocker.execute("SELECT COUNT(*) FROM session_state").fetchall()
        w_conn = sqlite3.connect(str(legacy_path), timeout=5.0)
        try:
            w_conn.execute(
                "INSERT OR REPLACE INTO session_state(key, json_val, updated_at) VALUES ('seed_k', '\"v0\"', 1.0)"
            )
            w_conn.commit()
        finally:
            w_conn.close()
        mem1 = PyBotSymWALMemory(session_id=session_id, store_dir=store_dir)
        assert mem1.db_path == legacy_path
        assert mem1.db_path != mem1._target_db_path
    finally:
        blocker.execute("ROLLBACK")
        blocker.close()

    in_txn = threading.Event()
    release_txn = threading.Event()
    peer_result: list[PyBotSymWALMemory] = []
    peer_errors: list[BaseException] = []
    peer_finished_while_locked: list[bool] = []

    def _peer_migrate() -> None:
        try:
            peer = PyBotSymWALMemory(session_id=session_id, store_dir=store_dir)
            peer_finished_while_locked.append(not release_txn.is_set())
            peer_result.append(peer)
        except BaseException as exc:  # noqa: BLE001
            peer_errors.append(exc)

    def _mem1_write() -> None:
        with mem1._db(immediate=True) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO session_state(key, json_val, updated_at) VALUES ('topic', '\"survives_migration\"', 2.0)"
            )
            in_txn.set()
            release_txn.wait(timeout=5.0)

    t_write = threading.Thread(target=_mem1_write)
    t_peer = threading.Thread(target=_peer_migrate)
    t_write.start()
    assert in_txn.wait(timeout=5.0)
    t_peer.start()
    time.sleep(0.15)
    # Peer migration must still be blocked on _PYBOT_MIGRATION_LOCK while mem1's legacy transaction is open
    assert not peer_result
    release_txn.set()
    t_write.join(timeout=5.0)
    t_peer.join(timeout=5.0)

    assert peer_errors == []
    assert len(peer_result) == 1
    assert peer_finished_while_locked == [False]
    peer = peer_result[0]
    assert peer.db_path == target_path
    assert peer.memory.get("topic") == "survives_migration"
    assert not legacy_path.exists()
    assert not Path(f"{legacy_path}-wal").exists()


# ---------------------------------------------------------------------------
# R06 Lens 2 regressions: whitespace paths, case-sensitive sweep GLOB/v12,
#                         and git toplevel trailing whitespace CB-13 enforcement
# ---------------------------------------------------------------------------


def test_r06_l2_1_workspace_alias_leading_space_never_overwrites_sibling(tmp_path: Path) -> None:
    from symwal.store.retrieval import _current_file_peek_sig, _split_target_span

    store = SymWALStore(tmp_path / "r06_l2_1_store")
    repo = tmp_path / "r06_l2_1_repo"
    _init_repo(repo)

    lead_foo = repo / " foo.py"
    plain_foo = repo / "foo.py"
    lead_foo.write_text("LEAD = 1\n", encoding="utf-8")
    plain_foo.write_text("PLAIN = 1\n", encoding="utf-8")

    # Editing /workspace/ foo.py:1-1 must modify ONLY " foo.py" and leave "foo.py" untouched
    res = store.replace_span(
        repo_path=repo,
        target_span="/workspace/ foo.py:1-1",
        new_code="LEAD = 2",
        model_id="gemma4:e4b",
        session_id="r06-l2-1",
    )
    assert res["filepath"] == " foo.py"
    assert lead_foo.read_text(encoding="utf-8") == "LEAD = 2\n"
    assert plain_foo.read_text(encoding="utf-8") == "PLAIN = 1\n"

    # certify on /workspace/ foo.py:1-1 hashes " foo.py" (not "foo.py")
    cert = store.manage_ticket(
        repo_path=repo,
        action="certify",
        model_id="gemma4:e4b",
        session_id="sweep:r06-l2-1",
        target_span="/workspace/ foo.py:1-1",
        note="leading space file",
    )
    expected_lead_hash = hashlib.sha256(b"LEAD = 2").hexdigest()[:16]
    plain_hash = hashlib.sha256(b"PLAIN = 1").hexdigest()[:16]
    assert cert["certified"] == " foo.py:1-1"
    assert cert["span_hash"] == expected_lead_hash
    assert cert["span_hash"] != plain_hash

    # _current_file_peek_sig distinguishes " foo.py" from "foo.py" and rejects whitespace-only keys
    root_res = repo.resolve()
    sig_lead = _current_file_peek_sig(root_res, " foo.py", {})
    sig_plain = _current_file_peek_sig(root_res, "foo.py", {})
    assert sig_lead is not None
    assert sig_plain is not None
    assert sig_lead != sig_plain
    assert _current_file_peek_sig(root_res, "   ", {}) is None

    # Canonical key ending with trailing space is preserved by _split_target_span, replace_span, and certify
    trail_dir = repo / "__symwal_surr__"
    trail_dir.mkdir(exist_ok=True)
    trail_file = trail_dir / "trail "
    notrail_file = trail_dir / "trail"
    trail_file.write_text("TRAIL = 1\n", encoding="utf-8")
    notrail_file.write_text("NOTRAIL = 1\n", encoding="utf-8")
    canon_trail = "__symwal_surr__/__symwal_surr__/trail "
    assert _split_target_span(root_res, f"{canon_trail}:1-1") == (canon_trail, "1-1")

    res_trail = store.replace_span(
        repo_path=repo,
        target_span=f"{canon_trail}:1-1",
        new_code="TRAIL = 2",
        model_id="gemma4:e4b",
        session_id="r06-l2-1",
    )
    assert res_trail["filepath"] == canon_trail
    assert trail_file.read_text(encoding="utf-8") == "TRAIL = 2\n"
    assert notrail_file.read_text(encoding="utf-8") == "NOTRAIL = 1\n"

    cert_trail = store.manage_ticket(
        repo_path=repo,
        action="certify",
        model_id="gemma4:e4b",
        session_id="r06-l2-1",
        target_span=f"{canon_trail}:1-1",
    )
    assert cert_trail["certified"] == f"{canon_trail}:1-1"
    assert cert_trail["span_hash"] == hashlib.sha256(b"TRAIL = 2").hexdigest()[:16]


def test_r06_l2_2_mixed_case_sweep_scope_migrates_and_resolves(tmp_path: Path) -> None:
    store = SymWALStore(tmp_path / "r06_l2_2_store")
    repo = tmp_path / "r06_l2_2_repo"
    _init_repo(repo)

    # 1. Seed a schema_v11 DB (without schema_v12) containing ACTIVE session_scope='Sweep:old'
    r_conn, ws_hash, _ = store._open_repo_db(repo)
    try:
        r_conn.execute(
            """
            INSERT INTO repo_sweep_tickets(
                ws_hash, repo_root, owner_model, status, supersedes_id, spec_text,
                superseded_reason, git_diff_stat, session_scope, created_at
            ) VALUES (?, ?, 'gemma4:e4b', 'ACTIVE', NULL, 'root_cause: Mixed-case v11 scope', '', '', 'Sweep:old', 100.0)
            """,
            (ws_hash, str(repo)),
        )
        r_conn.execute("DELETE FROM meta WHERE key = 'schema_v12'")
        r_conn.commit()
    finally:
        r_conn.close()

    # Opening DB triggers schema_v12 migration and normalizes mixed-case 'Sweep:old' -> ''
    r_conn, _, _ = store._open_repo_db(repo)
    try:
        v12_row = r_conn.execute("SELECT value FROM meta WHERE key = 'schema_v12'").fetchone()
        migrated_scope = r_conn.execute(
            "SELECT session_scope, status FROM repo_sweep_tickets ORDER BY id DESC LIMIT 1"
        ).fetchone()
    finally:
        r_conn.close()
    assert v12_row == ("1",)
    assert migrated_scope == ("", "ACTIVE")

    # 2. Directly test resolve with mixed-case 'Sweep:old' (already on schema_v12 so migration is skipped)
    r_conn, _, _ = store._open_repo_db(repo)
    try:
        r_conn.execute("UPDATE repo_sweep_tickets SET session_scope = 'Sweep:old' WHERE status = 'ACTIVE'")
        r_conn.commit()
    finally:
        r_conn.close()

    res_mixed = store.manage_ticket(
        repo_path=repo,
        action="resolve",
        model_id="gemma4:e4b",
        session_id="sweep:1",
        reason="Close mixed-case legacy scope",
    )
    assert res_mixed["resolved_ticket_id"] is not None
    assert res_mixed["active_ticket"] is None

    # 3. Verify resolve under sweep:1 does NOT close an active lowercase 'sweep:other' ticket
    r_conn, _, _ = store._open_repo_db(repo)
    try:
        r_conn.execute(
            """
            INSERT INTO repo_sweep_tickets(
                ws_hash, repo_root, owner_model, status, supersedes_id, spec_text,
                superseded_reason, git_diff_stat, session_scope, created_at
            ) VALUES (?, ?, 'gemma4:e4b', 'ACTIVE', NULL, 'root_cause: Other sweep', '', '', 'sweep:other', 200.0)
            """,
            (ws_hash, str(repo)),
        )
        r_conn.commit()
    finally:
        r_conn.close()

    res_other = store.manage_ticket(
        repo_path=repo,
        action="resolve",
        model_id="gemma4:e4b",
        session_id="sweep:1",
        reason="Should not close sweep:other",
    )
    assert res_other["resolved_ticket_id"] is None
    r_conn, _, _ = store._open_repo_db(repo)
    try:
        other_row = r_conn.execute(
            "SELECT session_scope, status FROM repo_sweep_tickets WHERE session_scope = 'sweep:other'"
        ).fetchone()
    finally:
        r_conn.close()
    assert other_row == ("sweep:other", "ACTIVE")


def test_r06_l2_3_git_root_trailing_space_enforces_cb13_byte_wipe(tmp_path: Path) -> None:
    store = SymWALStore(tmp_path / "r06_l2_3_store")
    ws = tmp_path / "repo "
    _init_repo(ws)

    wide_py = ws / "pkg" / "wide.py"
    orig_src = f'blob = "{"z" * 5000}"\n'
    assert len(orig_src.encode("utf-8")) == 5010
    wide_py.write_text(orig_src, encoding="utf-8")
    subprocess.run(["git", "add", "pkg/wide.py"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "add wide.py"], cwd=ws, check=True)

    # Shrink working copy below 4000 bytes (3505 bytes) so only git HEAD baseline (5010 bytes) catches the byte wipe
    shrunk_src = f'blob = "{"z" * 3495}"\n'
    assert len(shrunk_src.encode("utf-8")) == 3505
    wide_py.write_text(shrunk_src, encoding="utf-8")

    with pytest.raises(ValueError, match="WipedModuleError"):
        store.replace_span(
            repo_path=str(ws / "pkg"),
            target_span="wide.py:1-1",
            new_code="x = 1",
            model_id="gemma4:e4b",
            session_id="r06-l2-3",
        )
    assert wide_py.read_text(encoding="utf-8") == shrunk_src


# ---------------------------------------------------------------------------
# R07 Lens 2: Whitespace-preserving filepath roundtrips & case-sensitive sweep scope sync
# ---------------------------------------------------------------------------


def test_r07_l2_1_whitespace_filepath_roundtrip_replace_certify_and_peek(tmp_path: Path) -> None:
    from symwal.store.retrieval import _current_file_peek_sig

    store = SymWALStore(tmp_path / "r07_l2_1_store")
    repo = tmp_path / "r07_l2_1_repo"
    _init_repo(repo)

    plain_file = repo / "foo.py"
    lead_file = repo / " foo.py"
    trail_file = repo / "foo.py "
    surr_dir = repo / "__symwal_surr__"
    surr_dir.mkdir(exist_ok=True)
    surr_plain = surr_dir / "trail"
    surr_trail = surr_dir / "trail "

    plain_file.write_text("PLAIN = 1\n", encoding="utf-8")
    lead_file.write_text("LEAD = 1\n", encoding="utf-8")
    trail_file.write_text("TRAIL = 1\n", encoding="utf-8")
    surr_plain.write_text("SURR_PLAIN = 1\n", encoding="utf-8")
    surr_trail.write_text("SURR_TRAIL = 1\n", encoding="utf-8")

    # 1. Edit /workspace/ foo.py:1-1 -> returns filepath " foo.py", then reuse " foo.py:1-1" directly
    res_lead1 = store.replace_span(
        repo_path=repo,
        target_span="/workspace/ foo.py:1-1",
        new_code="LEAD = 2",
        model_id="gemma4:e4b",
        session_id="r07-l2-1",
    )
    assert res_lead1["filepath"] == " foo.py"
    assert lead_file.read_text(encoding="utf-8") == "LEAD = 2\n"
    assert plain_file.read_text(encoding="utf-8") == "PLAIN = 1\n"

    res_lead2 = store.replace_span(
        repo_path=repo,
        target_span=f"{res_lead1['filepath']}:1-1",
        new_code="LEAD = 3",
        model_id="gemma4:e4b",
        session_id="r07-l2-1",
    )
    assert res_lead2["filepath"] == " foo.py"
    assert lead_file.read_text(encoding="utf-8") == "LEAD = 3\n"
    assert plain_file.read_text(encoding="utf-8") == "PLAIN = 1\n"

    # 2. Edit /workspace/foo.py :1-1 -> edits "foo.py ", never touches "foo.py"
    res_trail = store.replace_span(
        repo_path=repo,
        target_span="/workspace/foo.py :1-1",
        new_code="TRAIL = 2",
        model_id="gemma4:e4b",
        session_id="r07-l2-1",
    )
    assert res_trail["filepath"] == "foo.py "
    assert trail_file.read_text(encoding="utf-8") == "TRAIL = 2\n"
    assert plain_file.read_text(encoding="utf-8") == "PLAIN = 1\n"

    # 3. Edit /workspace/__symwal_surr__/__symwal_surr__/trail :1-1 -> edits "__symwal_surr__/trail "
    res_surr = store.replace_span(
        repo_path=repo,
        target_span="/workspace/__symwal_surr__/__symwal_surr__/trail :1-1",
        new_code="SURR_TRAIL = 2",
        model_id="gemma4:e4b",
        session_id="r07-l2-1",
    )
    assert res_surr["filepath"] == "__symwal_surr__/__symwal_surr__/trail "
    assert surr_trail.read_text(encoding="utf-8") == "SURR_TRAIL = 2\n"
    assert surr_plain.read_text(encoding="utf-8") == "SURR_PLAIN = 1\n"

    # 4. Certify bare "__symwal_surr__/__symwal_surr__/trail " -> returns "__symwal_surr__/__symwal_surr__/trail :1-1"
    cert_surr = store.manage_ticket(
        repo_path=repo,
        action="certify",
        model_id="gemma4:e4b",
        session_id="r07-l2-1",
        target_span="__symwal_surr__/__symwal_surr__/trail ",
    )
    assert cert_surr["certified"] == "__symwal_surr__/__symwal_surr__/trail :1-1"
    assert cert_surr["span_hash"] == hashlib.sha256(b"SURR_TRAIL = 2").hexdigest()[:16]

    # 5. peek_spans + query_bundle on "/workspace/ foo.py:1-1" records file_sig for " foo.py" (not "foo.py")
    #    and does NOT evict " foo.py:1-1" on subsequent query_bundle
    root_resolved = repo.resolve()
    lead_sig = _current_file_peek_sig(root_resolved, " foo.py", {})
    plain_sig = _current_file_peek_sig(root_resolved, "foo.py", {})
    assert lead_sig and plain_sig and lead_sig != plain_sig

    pk_res = store.peek_spans(
        repo_path=repo,
        targets=["/workspace/ foo.py:1-1"],
        model_id="gemma4:e4b",
        session_id="r07-l2-peek",
    )
    assert " foo.py:1-1" in pk_res["peeks"]
    assert "LEAD = 3" in pk_res["peeks"][" foo.py:1-1"]

    ws_hash, _ = store.repo_db_path(repo)
    m_conn, _, _ = store._open_model_db("gemma4:e4b")
    try:
        row_before = m_conn.execute(
            "SELECT span_key, file_sig FROM ws_seen_peeks WHERE ws_hash = ? AND session_id = 'r07-l2-peek'",
            (ws_hash,),
        ).fetchone()
    finally:
        m_conn.close()
    assert row_before == (" foo.py:1-1", lead_sig)

    store.query_bundle(
        repo_path=repo,
        query="LEAD",
        model_id="gemma4:e4b",
        session_id="r07-l2-peek",
    )
    m_conn, _, _ = store._open_model_db("gemma4:e4b")
    try:
        row_after = m_conn.execute(
            "SELECT span_key, file_sig FROM ws_seen_peeks WHERE ws_hash = ? AND session_id = 'r07-l2-peek' AND span_key = ' foo.py:1-1'",
            (ws_hash,),
        ).fetchone()
    finally:
        m_conn.close()
    assert row_after == (" foo.py:1-1", lead_sig)


def test_r07_l2_2_sync_sweep_lineage_normalizes_mixed_case_sweep_scope(tmp_path: Path) -> None:
    store = SymWALStore(tmp_path / "r07_l2_2_store")
    repo_mixed = tmp_path / "r07_l2_2_repo_mixed"
    repo_valid = tmp_path / "r07_l2_2_repo_valid"
    _init_repo(repo_mixed)
    _init_repo(repo_valid)

    # Seed schema_v11 repo DBs (no schema_v12, no model DBs yet) with ACTIVE 'Sweep:old' and 'sweep:valid'
    r_mixed, ws_mixed, db_mixed = store._open_repo_db(repo_mixed)
    try:
        r_mixed.execute(
            """
            INSERT INTO repo_sweep_tickets(
                ws_hash, repo_root, owner_model, status, supersedes_id, spec_text,
                superseded_reason, git_diff_stat, session_scope, created_at
            ) VALUES (?, ?, 'gemma4:e4b', 'ACTIVE', NULL, 'root_cause: Mixed case', '', '', 'Sweep:old', 100.0)
            """,
            (ws_mixed, str(repo_mixed)),
        )
        r_mixed.execute("DELETE FROM meta WHERE key = 'schema_v12'")
        r_mixed.commit()
    finally:
        r_mixed.close()

    r_valid, ws_valid, db_valid = store._open_repo_db(repo_valid)
    try:
        r_valid.execute(
            """
            INSERT INTO repo_sweep_tickets(
                ws_hash, repo_root, owner_model, status, supersedes_id, spec_text,
                superseded_reason, git_diff_stat, session_scope, created_at
            ) VALUES (?, ?, 'gemma4:e4b', 'ACTIVE', NULL, 'root_cause: Valid lowercase', '', '', 'sweep:valid', 100.0)
            """,
            (ws_valid, str(repo_valid)),
        )
        r_valid.execute("DELETE FROM meta WHERE key = 'schema_v12'")
        r_valid.commit()
    finally:
        r_valid.close()

    assert list(store.models_dir.glob("*.sqlite")) == []

    store.sync_sweep_lineage_from_models()

    # Read directly via sqlite3.connect to confirm sync_sweep_lineage_from_models normalized it without _open_repo_db
    c_mixed = sqlite3.connect(str(db_mixed), timeout=5.0)
    try:
        mixed_row = c_mixed.execute(
            "SELECT session_scope, status FROM repo_sweep_tickets ORDER BY id DESC LIMIT 1"
        ).fetchone()
    finally:
        c_mixed.close()
    assert mixed_row == ("", "ACTIVE")

    c_valid = sqlite3.connect(str(db_valid), timeout=5.0)
    try:
        valid_row = c_valid.execute(
            "SELECT session_scope, status FROM repo_sweep_tickets ORDER BY id DESC LIMIT 1"
        ).fetchone()
    finally:
        c_valid.close()
    assert valid_row == ("sweep:valid", "ACTIVE")
