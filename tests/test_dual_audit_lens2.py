"""Dual-audit R01 Lens 2 regression tests covering all verified P0/P1 fixes."""

from __future__ import annotations

import json
import sqlite3
import subprocess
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
