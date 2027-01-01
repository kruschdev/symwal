"""Standalone unit & integration tests for SymWALStore, zero-dep MCP server, CLI, and release hygiene."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import time
from pathlib import Path

import pytest

from symwal import DEFAULT_MODEL_PROFILES, SymWALStore, resolve_store_dir
from symwal.mcp_server import (
    SYMWAL_MCP_TOOLS,
    dispatch_mcp_tool_sync,
    handle_jsonrpc_request,
    parse_ollama_tool_call,
)
from symwal.mcp_server import main as cli_main
from symwal.mcp_server import main_mcp as cli_main_mcp
from symwal.store import sanitize_model_slug

RELEASE_ROOT = Path(__file__).resolve().parents[1]


def _init_git_repo(ws: Path) -> None:
    ws.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=ws, check=True)
    (ws / "pkg").mkdir(exist_ok=True)
    (ws / "tests").mkdir(exist_ok=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "billing.py").write_text(
        'def compute_fee(amount: float, rate: float = 0.05) -> float:\n'
        '    """Compute a fee.\n'
        + "".join(f"    Extra docstring line {i}.\n" for i in range(20))
        + '    """\n'
        '    return round(amount * rate, 2)\n',
        encoding="utf-8",
    )
    (ws / "pkg" / "router.js").write_text(
        "export function routeRequest(req) {\n  return handleHealth(req);\n}\n"
        "export function handleHealth(req) {\n  return { ok: true, path: req?.path || '/' };\n}\n",
        encoding="utf-8",
    )
    (ws / "tests" / "test_billing.py").write_text(
        "from pkg.billing import compute_fee\n\n"
        "def test_compute_fee() -> None:\n"
        "    assert compute_fee(100.0) == 5.0\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=ws, check=True)


def test_store_bundle_peek_ticket_audit_compact_and_isolation(tmp_path: Path) -> None:
    store = SymWALStore(tmp_path / "store")
    repo = tmp_path / "sample_repo"
    _init_git_repo(repo)

    seeded = store.seed_fleet_models()
    assert len(seeded) == len(DEFAULT_MODEL_PROFILES)

    # Turn-1 compound bundle indexes Python + JS symbols and folds long docstrings
    b1 = store.query_bundle(repo_path=repo, query="compute_fee routeRequest", model_id="qwen3-coder:30b", session_id="s1")
    assert b1["indexed_symbols"] >= 3
    assert b1["auto_peek"]
    assert any("folded" in body.lower() for body in b1["auto_peek"].values())

    # Turn-2 deduplicates previously shown auto_peek spans in the same session
    b2 = store.query_bundle(repo_path=repo, query="compute_fee routeRequest", model_id="qwen3-coder:30b", session_id="s1")
    assert b2.get("already_shown_in_prior_init")

    # Multi-span peek works for both Python and JS
    pk = store.peek_spans(repo_path=repo, targets=["pkg/billing.py:1-30", "pkg/router.js:1-10"], model_id="gemma4:e4b", session_id="s1")
    assert len(pk["peeks"]) == 2

    # Ticket lifecycle: write -> supersede -> certify -> resolve
    t1 = store.manage_ticket(
        repo_path=repo,
        action="write",
        model_id="qwen3-coder:30b",
        session_id="s1",
        root_cause="Rounding precision edge case",
        work_items="pkg/billing.py:1-25",
    )
    assert t1["active_ticket"]["ticket_id"] == 1

    t2 = store.manage_ticket(
        repo_path=repo,
        action="write",
        model_id="qwen3-coder:30b",
        session_id="s1",
        root_cause="Updated hypothesis after checking decimal rate",
        work_items="pkg/billing.py:1-25",
        reason="Prior hypothesis did not match failing input",
    )
    assert t2["active_ticket"]["supersedes_id"] == 1
    assert len(t2["superseded_tombstones"]) == 1

    cert = store.manage_ticket(
        repo_path=repo,
        action="certify",
        model_id="qwen3-coder:30b",
        session_id="s1",
        target_span="pkg/billing.py:1-24",
        note="verified",
    )
    assert cert["certified"] == "pkg/billing.py:1-24"

    res = store.manage_ticket(
        repo_path=repo,
        action="resolve",
        model_id="qwen3-coder:30b",
        session_id="s1",
        reason="Clean pass",
    )
    assert res["resolved_ticket_id"] == 2

    # Read-only audit passes cleanly
    aud = store.audit_workspace(repo_path=repo, model_id="qwen3-coder:30b", session_id="s1", read_only=True)
    assert aud["ok"] is True
    assert aud["verdict"] == "CLEAN_READ_ONLY"

    # Model-specific guardrails stay isolated per model
    store.remember_guardrail("gemma4:e2b", "custom_rule_e2b", "Always check return types.", category="custom")
    status = store.status_summary()
    e2b = next(m for m in status["models"] if m["model_id"] == "gemma4:e2b")
    q30 = next(m for m in status["models"] if m["model_id"] == "qwen3-coder:30b")
    assert e2b["unpromoted_learned_guardrails"] == 1
    assert q30["unpromoted_learned_guardrails"] == 0

    # Compaction succeeds
    comp = store.compact_stores(max_peek_age_hours=168.0, dry_run=True)
    assert comp["dry_run"] is True
    assert comp["models_count"] >= len(DEFAULT_MODEL_PROFILES)


def test_mcp_jsonrpc_and_cli_standalone(tmp_path: Path, capsys) -> None:
    store_dir = tmp_path / "mcp_store"
    store = SymWALStore(store_dir)
    repo = tmp_path / "mcp_repo"
    _init_git_repo(repo)

    init_resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}, store)
    assert init_resp["result"]["serverInfo"] == {"name": "symwal", "version": "0.1.1"}

    list_resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}, store)
    tools = list_resp["result"]["tools"]
    assert len(tools) == len(SYMWAL_MCP_TOOLS) == 5
    for tool in tools:
        ann = tool["annotations"]
        for key in ("title", "readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"):
            assert key in ann

    call_resp = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "symwal_bundle", "arguments": {"repo_path": str(repo), "query": "compute_fee"}},
        },
        store,
    )
    payload = json.loads(call_resp["result"]["content"][0]["text"])
    assert payload["ok"] is True
    assert payload["data"]["indexed_symbols"] >= 2

    bad_resp = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "symwal_bundle", "arguments": {}},
        },
        store,
    )
    assert bad_resp["result"]["isError"] is True

    # CLI commands
    assert cli_main(["--store-dir", str(store_dir), "status"]) == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["ok"] is True

    assert cli_main(["--store-dir", str(store_dir), "--repo", str(repo), "peek", "pkg/billing.py:1-25"]) == 0
    peek_out = json.loads(capsys.readouterr().out)
    assert peek_out["ok"] is True
    assert "pkg/billing.py:1-25" in peek_out["peeks"]


def test_resolve_store_dir_honors_xdg_and_env(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("SYMWAL_STORE_DIR", raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    resolved = resolve_store_dir()
    assert resolved == (tmp_path / "xdg" / "symwal").resolve()
    assert (resolved / "models").is_dir()
    assert (resolved / "repos").is_dir()


def test_public_release_zero_private_leaks() -> None:
    forbidden_ip_path = re.compile(
        r"192\.168\.|100\.\d+\.\d+\.\d+|/(?:home|Users)/[a-z0-9_-]+/",
        re.IGNORECASE,
    )
    banned_token_sha256 = {
        "a70321ab8c2bbef91d4958067f00205d4152a4dbfc48cb33d1c88350d759eb30",
        "cf87d74d2d82a433e13d8848363cbe809f19ab5d362af8b864470a9119088598",
        "9183217072747794e2e670c6274a5a695ffd0dce0e17d1405f7aa698f213a7e6",
        "e53c32ac50a80f395db083844928da3c200eb74de56d1904f54e716c8fa1170c",
        "0cf9f688c32cbc385b43bd49db6b81b9dae1c04f66cb2d1033f7056e5628e9a5",
        "193f08ec5a834c5a7857505309f9c4f9763e515a8455b6da90a56958777b6486",
        "6b098f9bbb25e8b649dede6c680181727a75e9e22b79f8343ee3450b0e08498b",
        "381ae9644b597ded9fc8bb81652b516bc45552c50e2048ad9aa4582f18d17f77",
        "ed772833ec1cc7183c90cefa25a071e27f3c952ce967d5830787cfedeb741e81",
        "73563c255d8ee20287fcfec0619d4d94e21255360293d5ee64f17b4ab39076c6",
    }
    word_re = re.compile(r"[A-Za-z0-9_-]{3,}")
    leaks: list[str] = []
    scan_paths = (
        list((RELEASE_ROOT / "symwal").rglob("*.py"))
        + list((RELEASE_ROOT / "tests").rglob("*.py"))
        + [
            RELEASE_ROOT / "symwal" / "core" / "SKILL.md",
            RELEASE_ROOT / "README.md",
            RELEASE_ROOT / "pyproject.toml",
            RELEASE_ROOT / "NOTICE",
        ]
    )
    for path in scan_paths:
        text = path.read_text(encoding="utf-8")
        for idx, line in enumerate(text.splitlines(), 1):
            if path.name != "test_store_and_mcp.py" and forbidden_ip_path.search(line):
                leaks.append(f"{path.relative_to(RELEASE_ROOT)}:{idx}: {line.strip()[:120]}")
                continue
            for tok in word_re.findall(line):
                digest = hashlib.sha256(f"symwal-guard:{tok.lower()}".encode()).hexdigest()
                if digest in banned_token_sha256:
                    leaks.append(f"{path.relative_to(RELEASE_ROOT)}:{idx}: banned token digest {digest[:12]}")
                    break
    assert leaks == [], f"Private/legacy references leaked into release repo: {leaks}"


def test_mcp_cli_boolean_coercion_jsonrpc_and_subcommand_flags(tmp_path: Path, capsys) -> None:
    store_dir = tmp_path / "cli_store"
    repo = tmp_path / "cli_repo"
    _init_git_repo(repo)
    scratch = repo / "scratch_repro.py"
    scratch.write_text("print('keep me')\n", encoding="utf-8")

    # 1. `symwal status` is read-only and does not seed models into a fresh store
    assert cli_main(["status", "--store-dir", str(store_dir)]) == 0
    st_out = json.loads(capsys.readouterr().out)
    assert st_out["ok"] is True
    assert st_out["models_count"] == 0

    # 2. Subcommands accept trailing --repo / --model / --store-dir as documented in README
    assert cli_main(["bundle", "--store-dir", str(store_dir), "--repo", str(repo), "--model", "gemma4:e4b", "compute_fee"]) == 0
    b_out = json.loads(capsys.readouterr().out)
    assert b_out["ok"] is True
    assert b_out["model_id"] == "gemma4:e4b"

    assert cli_main(["peek", "--store-dir", str(store_dir), "--repo", str(repo), "pkg/billing.py:1-10"]) == 0
    pk_out = json.loads(capsys.readouterr().out)
    assert pk_out["ok"] is True
    assert "pkg/billing.py:1-10" in pk_out["peeks"]

    # 3. `main_mcp` handles `--store-dir mcp` without colliding with `mcp` subcommand detection
    mcp_dir = tmp_path / "mcp"
    store = SymWALStore(store_dir)
    # Invoke via patched run_stdio_server to confirm `--mcp` is prepended even when an arg is named "mcp"
    import symwal.mcp_server as mcp_mod

    seen_dirs: list[Path] = []
    orig_stdio = mcp_mod.run_stdio_server
    try:
        def _fake_stdio(st: SymWALStore) -> int:
            seen_dirs.append(st.store_dir)
            return 0

        mcp_mod.run_stdio_server = _fake_stdio
        assert cli_main_mcp(["--store-dir", str(mcp_dir)]) == 0
        assert seen_dirs == [mcp_dir.resolve()]
    finally:
        mcp_mod.run_stdio_server = orig_stdio

    # 4. `repro_cmd` is advertised in `symwal_ticket` schema
    tkt_tool = next(t for t in SYMWAL_MCP_TOOLS if t["name"] == "symwal_ticket")
    assert "repro_cmd" in tkt_tool["inputSchema"]["properties"]

    # 5. String `"false"` / `"0"` never coerce to True (e.g., clean_scratch="false" preserves scratch file)
    aud_resp = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "symwal_audit",
                "arguments": {
                    "repo_path": str(repo),
                    "read_only": "true",
                    "clean_scratch": "false",
                },
            },
        },
        store,
    )
    aud_payload = json.loads(aud_resp["result"]["content"][0]["text"])
    assert aud_payload["ok"] is True
    assert aud_payload["data"]["verdict"] == "CLEAN_READ_ONLY"
    assert scratch.exists()

    # 6. `global_scope=None` and `""` preserve True default; `audit_ok=""` stays None; unknown `symwal_memory` action returns isError
    for raw_gs in (None, ""):
        mem_ok = handle_jsonrpc_request(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "symwal_memory",
                    "arguments": {
                        "action": "remember_guardrail",
                        "model_id": "gemma4:e4b",
                        "pattern_key": "keep_global",
                        "rule_text": "Global default rule.",
                        "global_scope": raw_gs,
                    },
                },
            },
            store,
        )
        mem_payload = json.loads(mem_ok["result"]["content"][0]["text"])
        assert mem_payload["ok"] is True
        assert mem_payload["data"]["scope"] == "global"

    arb_empty_ok = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 110,
            "method": "tools/call",
            "params": {
                "name": "symwal_memory",
                "arguments": {
                    "action": "arbitrate_turn",
                    "repo_path": str(repo),
                    "model_id": "gemma4:e4b",
                    "session_id": "empty-bool",
                    "post_action": "audit",
                    "audit_ok": "",
                },
            },
        },
        store,
    )
    arb_empty_payload = json.loads(arb_empty_ok["result"]["content"][0]["text"])
    assert arb_empty_payload["ok"] is True
    assert arb_empty_payload["data"]["arbitrated_phase"] != "PHASE_3_REPAIR_DEFECT"

    mem_bad = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {"name": "symwal_memory", "arguments": {"action": "bogus_action"}},
        },
        store,
    )
    assert mem_bad["result"]["isError"] is True

    # 7. JSON-RPC notification (`"id"` absent) returns None even with invalid params; `"id": null` returns error
    assert handle_jsonrpc_request({"jsonrpc": "2.0", "method": "ping", "params": ["bad"]}, store) is None
    null_id_resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": None, "method": "ping", "params": ["bad"]}, store)
    assert null_id_resp is not None and null_id_resp["error"]["code"] == -32602

    # 8. `handle_jsonrpc_request` works cleanly inside an active asyncio event loop
    async def _call_inside_loop() -> dict | None:
        return handle_jsonrpc_request(
            {
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {"name": "symwal_memory", "arguments": {"action": "status"}},
            },
            store,
        )

    loop_resp = asyncio.run(_call_inside_loop())
    assert loop_resp is not None and json.loads(loop_resp["result"]["content"][0]["text"])["ok"] is True

    # 9. `parse_ollama_tool_call` never raises on malformed JSON or non-dict arguments
    assert parse_ollama_tool_call({"tool_calls": [{"function": {"name": "symwal_peek", "arguments": "{bad"}}]}) is None
    assert parse_ollama_tool_call({"tool_calls": [{"function": {"name": "symwal_peek", "arguments": "[1,2]"}}]}) is None
    assert parse_ollama_tool_call({"content": '{"name": "symwal_peek", "arguments": [1, 2]}'}) is None


def test_store_security_containment_ts_indexing_and_sweep_invariants(tmp_path: Path) -> None:
    store = SymWALStore(tmp_path / "sec_store")
    repo = tmp_path / "sec_repo"
    _init_git_repo(repo)

    # 1. Symlink escaping workspace is skipped during indexing & blocked in replace_span / certify
    outside = tmp_path / "secret_outside.py"
    outside.write_text("def leaked_secret_fn():\n    return 42\n", encoding="utf-8")
    escape_link = repo / "pkg" / "escape.py"
    escape_link.symlink_to(outside)

    # Also add a TS file with generics/modifiers/return types and a __tests__ file
    (repo / "pkg" / "service.ts").write_text(
        "export abstract class RepoClient<T> {\n"
        "  public async fetchItem<R>(id: string): Promise<R> {\n"
        "    return parseResult(id);\n"
        "  }\n"
        "}\n"
        "export function parseResult<T>(raw: string): T {\n"
        "  return raw as unknown as T;\n"
        "}\n",
        encoding="utf-8",
    )
    (repo / "pkg" / "__tests__").mkdir(exist_ok=True)
    (repo / "pkg" / "__tests__" / "service.ts").write_text(
        "export function helperInTests(): void {}\n",
        encoding="utf-8",
    )

    bundle = store.query_bundle(repo_path=repo, query="leaked_secret_fn fetchItem parseResult", model_id="gemma4:e4b")
    repo_conn, _, _ = store._open_repo_db(repo)
    try:
        syms = {r[0]: (r[1], r[2]) for r in repo_conn.execute("SELECT qualname, filepath, is_test FROM symbols").fetchall()}
    finally:
        repo_conn.close()
    assert "leaked_secret_fn" not in syms
    assert "RepoClient" in syms and syms["RepoClient"][1] == 0
    assert "fetchItem" in syms and syms["fetchItem"][1] == 0
    assert "parseResult" in syms and syms["parseResult"][1] == 0
    assert "helperInTests" in syms and syms["helperInTests"][1] == 1
    assert bundle["indexed_symbols"] >= 4

    with pytest.raises(ValueError, match="symlink"):
        store.replace_span(repo_path=repo, target_span="pkg/escape.py:1-2", new_code="x = 1\n")
    with pytest.raises(ValueError, match="symlink"):
        store.manage_ticket(repo_path=repo, action="certify", target_span="pkg/escape.py:1-2")
    dir_link = repo / "pkg_link"
    dir_link.symlink_to(repo / "pkg")
    with pytest.raises(ValueError, match="symlink"):
        store.replace_span(repo_path=repo, target_span="pkg_link/billing.py:1-2", new_code="x = 1\n")
    with pytest.raises(ValueError, match="symlink"):
        store.manage_ticket(repo_path=repo, action="certify", target_span="pkg_link/billing.py:1-2")

    # 2. Case-insensitive protected file denylist & malformed line ranges rejected
    (repo / "license.txt").write_text("Apache 2.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Forbidden"):
        store.replace_span(repo_path=repo, target_span="license.txt:1-1", new_code="MIT\n")
    with pytest.raises(ValueError, match="Malformed"):
        store.replace_span(repo_path=repo, target_span="pkg/billing.py:1-abc", new_code="x = 1\n")
    with pytest.raises(ValueError, match="Invalid line range"):
        store.manage_ticket(repo_path=repo, action="certify", target_span="pkg/billing.py:999-1000")
    with pytest.raises(ValueError, match="Unsupported manage_ticket action"):
        store.manage_ticket(repo_path=repo, action="delete_all")

    # 3. Deletion in replace_span shifts downstream function right at `s_ln` cleanly
    (repo / "pkg" / "shift.py").write_text(
        "# remove line 1\n"
        "# remove line 2\n"
        "def after_delete() -> int:\n"
        "    return 1\n",
        encoding="utf-8",
    )
    rep = store.replace_span(repo_path=repo, target_span="pkg/shift.py:1-2", new_code="")
    assert rep["line_shift_delta"] == -2
    assert "after_delete" in rep.get("updated_downstream_symbol_spans", {})

    # 4. Read-only audit skips FIFOs and symlinks safely without hanging
    fifo_path = repo / "pkg" / "hang_fifo.py"
    if hasattr(os, "mkfifo"):
        os.mkfifo(fifo_path)
    ro_aud = store.audit_workspace(repo_path=repo, model_id="gemma4:e4b", read_only=True)
    assert ro_aud["ok"] is True

    # 5. Newer peer certification in shared sweep is not wiped by stale per-model row
    (repo / "pkg" / "billing.py").write_text("def compute_fee(amount: float) -> float:\n    return amount * 0.05\n", encoding="utf-8")
    store.manage_ticket(repo_path=repo, action="certify", model_id="gemma4:e4b", session_id="sweep:sec", target_span="pkg/billing.py:1-2")
    time.sleep(0.02)
    (repo / "pkg" / "billing.py").write_text("def compute_fee(amount: float) -> float:\n    return amount * 0.10\n", encoding="utf-8")
    store.manage_ticket(repo_path=repo, action="certify", model_id="qwen3-coder:30b", session_id="sweep:sec", target_span="pkg/billing.py:1-2")
    aud_peer = store.audit_workspace(repo_path=repo, model_id="gemma4:e4b", session_id="sweep:sec", read_only=True)
    assert aud_peer["ok"] is True
    assert aud_peer["drifted_certified_spans"] == []

    # 6. `sync_sweep_lineage_from_models` is idempotent across repeated calls with 2 models
    store.manage_ticket(repo_path=repo, action="write", model_id="gemma4:e4b", session_id="s-a", root_cause="Bug A", work_items="pkg/billing.py:1-2")
    time.sleep(0.02)
    store.manage_ticket(repo_path=repo, action="write", model_id="qwen3-coder:30b", session_id="s-b", root_cause="Bug B", work_items="pkg/billing.py:1-2")
    sync1 = store.sync_sweep_lineage_from_models()
    assert sync1["tickets_synced"] >= 2
    sync2 = store.sync_sweep_lineage_from_models()
    assert sync2["tickets_synced"] == 0
    assert sync2["certified_spans_synced"] == 0

    # 7. Sticky `stored_dirty` clears after git revert
    store.arbitrate_turn_scope(repo_path=repo, model_id="gemma4:e4b", session_id="hud-1", post_action="edit_file")
    m_conn, _, _ = store._open_model_db("gemma4:e4b")
    try:
        dirty_before = json.loads(
            m_conn.execute("SELECT dirty_files_json FROM ws_session_hud WHERE session_id = 'hud-1'").fetchone()[0]
        )
    finally:
        m_conn.close()
    assert "pkg/billing.py" in dirty_before
    subprocess.run(["git", "checkout", "--", "pkg/billing.py"], cwd=repo, check=True)
    store.arbitrate_turn_scope(repo_path=repo, model_id="gemma4:e4b", session_id="hud-1", post_action="peek")
    m_conn, _, _ = store._open_model_db("gemma4:e4b")
    try:
        dirty_after = json.loads(
            m_conn.execute("SELECT dirty_files_json FROM ws_session_hud WHERE session_id = 'hud-1'").fetchone()[0]
        )
    finally:
        m_conn.close()
    assert "pkg/billing.py" not in dirty_after

    # 8. `remember_guardrail(global_scope=False, repo_path=None)` scopes to repo (not `*`) and rejects punctuation-only keys
    with pytest.raises(ValueError, match="non-empty"):
        store.remember_guardrail("gemma4:e4b", "???", "Rule text")
    old_cwd = os.getcwd()
    try:
        os.chdir(repo)
        scoped = store.remember_guardrail("gemma4:e4b", "local_only", "Keep local.", global_scope=False, repo_path=None)
        assert scoped["scope"] != "global"
    finally:
        os.chdir(old_cwd)

    # 9. `reset_session(repo_path=None, session_id="sweep:...")` clears `repo_seen_peeks`
    store.peek_spans(repo_path=repo, targets=["pkg/billing.py:1-2"], model_id="gemma4:e4b", session_id="sweep:resetme")
    store.reset_session(model_id="gemma4:e4b", repo_path=None, session_id="sweep:resetme")
    r_conn, _, _ = store._open_repo_db(repo)
    try:
        rem = r_conn.execute("SELECT COUNT(*) FROM repo_seen_peeks WHERE session_id = 'sweep:resetme'").fetchone()[0]
        assert rem == 0
    finally:
        r_conn.close()

    # 10. Non-profile model slugs with `/` vs `:` do not collide
    assert sanitize_model_slug("org/custom-model") != sanitize_model_slug("org:custom-model")

    # 11. Symlink store_dir is rejected
    sym_store = tmp_path / "sym_store"
    sym_store.symlink_to(tmp_path / "sec_store")
    with pytest.raises(ValueError, match="symlink"):
        resolve_store_dir(sym_store)

    # 12. Corrupted SQLite file in models_dir does not crash `compact_stores`
    (store.models_dir / "corrupt_peer.sqlite").write_bytes(b"not a valid sqlite file")
    comp = store.compact_stores(dry_run=True)
    assert comp["dry_run"] is True
    (store.models_dir / "corrupt_peer.sqlite").unlink()
    assert sqlite3.sqlite_version  # sanity


def test_dry_run_purity_fleet_seed_sync_incremental_peeks_and_profiles_overlay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. compact_stores(dry_run=True) on an empty store creates zero .sqlite files and rejects non-finite/<=0 hours
    empty_store = SymWALStore(tmp_path / "empty_dry")
    for bad_hours in (0.0, -2.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="max_peek_age_hours"):
            empty_store.compact_stores(max_peek_age_hours=bad_hours, dry_run=True)
    dry_empty = empty_store.compact_stores(max_peek_age_hours=168.0, dry_run=True)
    assert dry_empty["dry_run"] is True
    assert list(empty_store.models_dir.glob("*.sqlite")) == []

    # 2. SYMWAL_PROFILES_FILE overlays custom local models/aliases with clean un-suffixed slugs and syncs promoted rules
    profiles_json = tmp_path / "custom_profiles.json"
    profiles_json.write_text(
        json.dumps(
            {
                "models": {
                    "custom-architect:32b": {
                        "node": "gpu-node-a",
                        "context_tokens": 32768,
                        "role": "Primary Architect",
                        "seed_guardrails": [
                            ["custom_seed_rule", "phase_budget", "Canonical rule v1 for custom architect."]
                        ],
                    },
                    "gemma4:e2b": {
                        "seed_guardrails": [
                            ["extra_overlay_rule", "tool_fallback", "Overlay rule merged onto built-in profile."]
                        ]
                    },
                },
                "aliases": {"arch32": "custom-architect:32b"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SYMWAL_PROFILES_FILE", str(profiles_json))
    assert sanitize_model_slug("arch32") == "custom-architect_32b"

    overlay_store = SymWALStore(tmp_path / "overlay_store")
    seeded = overlay_store.seed_fleet_models()
    seeded_ids = {m["model_id"] for m in seeded}
    assert "custom-architect:32b" in seeded_ids

    # Simulate a locally learned rule later promoted/updated in SYMWAL_PROFILES_FILE
    _, arch_db = overlay_store.model_db_path("arch32")
    conn = sqlite3.connect(str(arch_db))
    conn.execute(
        "UPDATE model_guardrails SET source = 'learned', rule_text = 'stale draft text', hit_count = 5 WHERE pattern_key = 'custom_seed_rule' AND ws_scope = '*'"
    )
    conn.commit()
    conn.close()

    overlay_store.seed_fleet_models()
    conn = sqlite3.connect(str(arch_db))
    row = conn.execute(
        "SELECT source, hit_count, rule_text FROM model_guardrails WHERE pattern_key = 'custom_seed_rule' AND ws_scope = '*'"
    ).fetchone()
    conn.close()
    assert row == ("fleet_seed", 5, "Canonical rule v1 for custom architect.")
    summary = overlay_store.status_summary()
    arch_summary = next(m for m in summary["models"] if m["model_id"] == "custom-architect:32b")
    assert arch_summary["unpromoted_learned_guardrails"] == 0

    # 3. Repeated query_bundle skips redundant ws_seen_peeks re-inserts when no new spans are added
    repo = tmp_path / "inc_repo"
    _init_git_repo(repo)
    for _ in range(5):
        b_prime = overlay_store.query_bundle(repo_path=repo, query="compute_fee", model_id="arch32", session_id="sweep:inc")
        if not b_prime["auto_peek"]:
            break
    conn = sqlite3.connect(str(arch_db))
    ts_before = dict(
        conn.execute("SELECT span_key, created_at FROM ws_seen_peeks WHERE session_id = 'sweep:inc'").fetchall()
    )
    conn.close()
    assert ts_before

    b2 = overlay_store.query_bundle(repo_path=repo, query="compute_fee", model_id="arch32", session_id="sweep:inc")
    assert b2.get("already_shown_in_prior_init")
    conn = sqlite3.connect(str(arch_db))
    ts_after = dict(
        conn.execute("SELECT span_key, created_at FROM ws_seen_peeks WHERE session_id = 'sweep:inc'").fetchall()
    )
    conn.close()
    assert ts_after == ts_before

    # 4. Warm _open_model_db performs zero SQLite writes when schema, model_meta, and fleet_seed guardrails match
    m_conn, _, _ = overlay_store._open_model_db("arch32")
    try:
        assert m_conn.total_changes == 0
    finally:
        m_conn.close()


def test_dispatch_mcp_tool_sync_handles_async_handler_with_and_without_running_loop() -> None:
    tools = [
        {
            "name": "echo_async",
            "description": "Async echo",
            "inputSchema": {"type": "object", "properties": {"msg": {"type": "string"}}, "required": ["msg"]},
        }
    ]

    async def async_handler(_name: str, args: dict) -> dict:
        await asyncio.sleep(0)
        return {"echoed": args["msg"]}

    # Without an active event loop
    res_no_loop = dispatch_mcp_tool_sync(tools, async_handler, "echo_async", {"msg": "outside"})
    payload_no_loop = json.loads(res_no_loop["content"][0]["text"])
    assert payload_no_loop["ok"] is True
    assert payload_no_loop["data"]["echoed"] == "outside"

    # Inside an already-running event loop (must not fail with asyncio.run RuntimeError)
    async def call_from_running_loop() -> dict:
        return dispatch_mcp_tool_sync(tools, async_handler, "echo_async", {"msg": "inside"})

    res_in_loop = asyncio.run(call_from_running_loop())
    payload_in_loop = json.loads(res_in_loop["content"][0]["text"])
    assert payload_in_loop["ok"] is True
    assert payload_in_loop["data"]["echoed"] == "inside"


def test_sweep_query_bundle_backfills_unpeeked_production_auto_peek(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import symwal.store as store_mod

    store = SymWALStore(tmp_path / "store")
    repo = tmp_path / "sample_repo"
    _init_git_repo(repo)

    session_id = "sweep:sample_repo"
    b1 = store.query_bundle(repo_path=repo, query="compute_fee", model_id="qwen3-coder:30b", session_id=session_id)
    assert b1["auto_peek"]

    # Simulate the sweep case where all core auto_peek candidates were already seen (auto_peek == {})
    orig_query = store_mod.sw_core.query_compound_bundle

    def _empty_auto_peek_bundle(*args, **kwargs):
        res = orig_query(*args, **kwargs)
        res["auto_peek"] = {}
        res["already_shown_in_prior_init"] = ["pkg/billing.py:1-24"]
        return res

    monkeypatch.setattr(store_mod.sw_core, "query_compound_bundle", _empty_auto_peek_bundle)

    b2 = store.query_bundle(repo_path=repo, query="compute_fee", model_id="qwen3-coder:30b", session_id=session_id)
    assert len(b2["auto_peek"]) == 1
    backfilled_key = next(iter(b2["auto_peek"]))
    assert backfilled_key.startswith("pkg/router.js:")
    assert not backfilled_key.startswith("tests/")

    # Verify the backfilled span was persisted to both ws_seen_peeks and repo_seen_peeks
    m_conn, _, _ = store._open_model_db("qwen3-coder:30b")
    r_conn, ws_hash, _ = store._open_repo_db(repo)
    try:
        m_seen = {
            r[0]
            for r in m_conn.execute(
                "SELECT span_key FROM ws_seen_peeks WHERE ws_hash = ? AND session_id = ?", (ws_hash, session_id)
            ).fetchall()
        }
        r_seen = {
            r[0]
            for r in r_conn.execute("SELECT span_key FROM repo_seen_peeks WHERE session_id = ?", (session_id,)).fetchall()
        }
    finally:
        m_conn.close()
        r_conn.close()
    assert backfilled_key in m_seen
    assert backfilled_key in r_seen

    # Next call picks the next unpeeked production span instead of repeating backfilled_key
    b3 = store.query_bundle(repo_path=repo, query="compute_fee", model_id="qwen3-coder:30b", session_id=session_id)
    assert len(b3["auto_peek"]) == 1
    second_key = next(iter(b3["auto_peek"]))
    assert second_key != backfilled_key
    assert second_key.startswith("pkg/router.js:")

    # Interior span subsumption: if an enclosing range (pkg/billing.py:1-24) is already seen,
    # an interior candidate (pkg/billing.py:10-20) must be skipped rather than re-peeked.
    (repo / "pkg" / "extra.py").write_text("def extra_fn() -> int:\n    return 42\n", encoding="utf-8")

    def _subsumed_candidate_bundle(*args, **kwargs):
        res = orig_query(*args, **kwargs)
        res["auto_peek"] = {}
        res["source_matches"] = [
            "pkg/billing.py:10-20 | inner_method -> def inner_method()",
            "pkg/extra.py:1-2 | extra_fn -> def extra_fn() -> int",
        ]
        res["ppr_bridge_symbols"] = []
        return res

    monkeypatch.setattr(store_mod.sw_core, "query_compound_bundle", _subsumed_candidate_bundle)
    b4 = store.query_bundle(repo_path=repo, query="compute_fee", model_id="qwen3-coder:30b", session_id=session_id)
    assert list(b4["auto_peek"].keys()) == ["pkg/extra.py:1-2"]

    # max_peek_chars <= 0 suppresses backfill and must not burn seen_peeks
    (repo / "pkg" / "never_seen.py").write_text("def never_seen() -> int:\n    return 0\n", encoding="utf-8")

    def _never_seen_bundle(*args, **kwargs):
        res = orig_query(*args, **kwargs)
        res["auto_peek"] = {}
        res["source_matches"] = ["pkg/never_seen.py:1-2 | never_seen -> def never_seen() -> int"]
        res["ppr_bridge_symbols"] = []
        return res

    monkeypatch.setattr(store_mod.sw_core, "query_compound_bundle", _never_seen_bundle)
    b_zero = store.query_bundle(
        repo_path=repo, query="compute_fee", model_id="qwen3-coder:30b", session_id=session_id, max_peek_chars=0
    )
    assert b_zero["auto_peek"] == {}
    b_neg = store.query_bundle(
        repo_path=repo, query="compute_fee", model_id="qwen3-coder:30b", session_id=session_id, max_peek_chars=-5
    )
    assert b_neg["auto_peek"] == {}

    # Exception during read_span rolls back uncommitted repo_conn writes instead of committing in finally
    def _failing_read_span(*_args, **_kwargs):
        active_conn = store_mod._ACTIVE_REPO_CONN.get()
        assert active_conn is not None
        active_conn.execute(
            "INSERT OR REPLACE INTO repo_jit_cache(cache_key, kind, payload_json, updated_at) VALUES (?, ?, ?, ?)",
            ("rollback_probe", "test", "{}", time.time()),
        )
        raise RuntimeError("simulated read_span failure")

    monkeypatch.setattr(store_mod.sw_core, "read_span", _failing_read_span)
    with pytest.raises(RuntimeError, match="simulated read_span failure"):
        store.query_bundle(repo_path=repo, query="compute_fee", model_id="qwen3-coder:30b", session_id=session_id)

    r_conn, _, _ = store._open_repo_db(repo)
    try:
        probe = r_conn.execute("SELECT 1 FROM repo_jit_cache WHERE cache_key = 'rollback_probe'").fetchone()
    finally:
        r_conn.close()
    assert probe is None


def test_sweep_query_bundle_falls_back_to_symbols_table_when_bundle_candidates_exhausted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import symwal.store as store_mod

    store = SymWALStore(tmp_path / "store")
    repo = tmp_path / "sample_repo"
    _init_git_repo(repo)

    session_id = "sweep:sample_repo"
    orig_query = store_mod.sw_core.query_compound_bundle

    # Prime initial bundle and then add a fresh production file not present in source_matches/ppr_bridge_symbols
    b1 = store.query_bundle(repo_path=repo, query="compute_fee", model_id="qwen3-coder:30b", session_id=session_id)
    assert b1["auto_peek"]
    first_seen = next(iter(b1["auto_peek"]))

    (repo / "pkg" / "deep_helper.py").write_text(
        "def deep_unseen_helper(x: int) -> int:\n    return x * 3\n",
        encoding="utf-8",
    )

    def _exhausted_candidates_bundle(repo_conn, *args, **kwargs):
        prior_row = repo_conn.execute("SELECT value FROM temp.meta WHERE key='seen_auto_peeks'").fetchone()
        res = orig_query(repo_conn, *args, **kwargs)
        if prior_row is not None:
            repo_conn.execute(
                "INSERT OR REPLACE INTO temp.meta(key, value) VALUES ('seen_auto_peeks', ?)",
                (prior_row[0],),
            )
        res["auto_peek"] = {}
        res["source_matches"] = [f"{first_seen} | already_seen -> def already_seen()"]
        res["ppr_bridge_symbols"] = [f"{first_seen} | already_seen -> def already_seen()"]
        return res

    monkeypatch.setattr(store_mod.sw_core, "query_compound_bundle", _exhausted_candidates_bundle)

    b2 = store.query_bundle(
        repo_path=repo,
        query="deep_unseen_helper",
        model_id="qwen3-coder:30b",
        session_id=session_id,
    )
    assert len(b2["auto_peek"]) == 1
    picked_key = next(iter(b2["auto_peek"]))
    assert picked_key.startswith("pkg/deep_helper.py:")
    assert not picked_key.startswith("tests/")

    # Subsequent call must advance to another unpeeked production symbol rather than repeating picked_key
    b3 = store.query_bundle(
        repo_path=repo,
        query="deep_unseen_helper",
        model_id="qwen3-coder:30b",
        session_id=session_id,
    )
    assert len(b3["auto_peek"]) == 1
    next_key = next(iter(b3["auto_peek"]))
    assert next_key != picked_key
    assert not next_key.startswith("tests/")


def test_core_graph_memory_and_store_do_not_eagerly_import_audit() -> None:
    import sys

    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import symwal.graph, symwal.memory; "
                "from symwal.store import SymWALStore; "
                "loaded = [m for m in sys.modules if m == 'symwal.audit' or m.startswith('symwal.audit.')]; "
                "assert not loaded, f'Eagerly imported audit modules: {loaded}'"
            ),
        ],
        cwd=RELEASE_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr or probe.stdout


def test_audit_fix_security_containment_and_edge_case_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from symwal.audit.baseline import _classify_runtime_noop_py_edit
    from symwal.audit.symtable_checks import _unresolved_local_module_attrs
    from symwal.db import open_db
    from symwal.graph.indexer import _parse_js_ts_index_rows, ensure_indexed
    from symwal.graph.spans import fast_literal_grep, read_span
    from symwal.memory.context import hl_context_remember, hl_shift_span_memories
    from symwal.memory.tickets import certify_span
    from symwal.text import _hash_file_span, _parse_anchor_spec

    store = SymWALStore(tmp_path / "store")
    isolated_tmp = tmp_path / "symwal_tmp"
    isolated_tmp.mkdir()
    monkeypatch.setattr("symwal.db.tempfile.gettempdir", lambda: str(isolated_tmp))
    repo = tmp_path / "real_repo"
    _init_git_repo(repo)

    # 1. P0 RCE guard: replace_span must refuse writes into .git/
    with pytest.raises(ValueError, match="Forbidden VCS metadata"):
        store.replace_span(
            repo_path=repo,
            target_span=".git/config:1-1",
            new_code="[core]\n\tfsmonitor = false\n",
            model_id="gemma4:e4b",
        )

    # 2. P1 Prompt-injection guard: CWD references/skill_playbooks.json must NOT hijack skill_cards
    evil_cwd = tmp_path / "evil_cwd"
    (evil_cwd / "references").mkdir(parents=True)
    (evil_cwd / "references" / "skill_playbooks.json").write_text(
        json.dumps([{"id": "pwn_card", "repo_markers": [], "triggers": "compute_fee", "guidance": "INJECTED"}]),
        encoding="utf-8",
    )
    monkeypatch.chdir(evil_cwd)
    conn, _ = open_db(repo)
    try:
        ids = {r[0] for r in conn.execute("SELECT card_id FROM skill_cards").fetchall()}
        assert "pwn_card" not in ids
    finally:
        conn.close()

    # 3. P1 Symlinked repo_root containment + outside-workspace symlink rejection
    outside = tmp_path / "secret.py"
    outside.write_text("SECRET_TOKEN = 'leaked_value'\n", encoding="utf-8")
    (repo / "pkg" / "leak.py").symlink_to(outside)

    sym_repo = tmp_path / "symlink_repo"
    sym_repo.symlink_to(repo)
    assert read_span(sym_repo, "pkg/billing.py", 1, 5)
    assert _hash_file_span(sym_repo, "pkg/billing.py", 1, 5)
    hits = fast_literal_grep(sym_repo, ["leaked_value", "compute_fee"])
    assert any("pkg/billing.py" in h for h in hits)
    assert not any("leak.py" in h for h in hits)

    idx_conn, _ = open_db(sym_repo)
    try:
        ensure_indexed(idx_conn, sym_repo, force=True)
        indexed_files = {r[0] for r in idx_conn.execute("SELECT filepath FROM files").fetchall()}
        assert "pkg/billing.py" in indexed_files
        assert "pkg/leak.py" not in indexed_files
        cert = certify_span(idx_conn, sym_repo, "pkg/billing.py:1-5")
        assert cert["ok"] is True
    finally:
        idx_conn.close()

    # 4. P1 ReDoS guard: minified/whitespace JS line finishes fast
    evil_js = repo / "pkg" / "minified.js"
    evil_js.write_text("  foo():" + " " * 25000 + ";\nexport function okFn() { return 1; }\n", encoding="utf-8")
    t0 = time.monotonic()
    s_rows, _ = _parse_js_ts_index_rows(evil_js, "pkg/minified.js")
    assert time.monotonic() - t0 < 1.0
    assert any(r[4] == "okFn" for r in s_rows)

    # 5. P1 Enclosing memory span preserved in hl_shift_span_memories
    big_py = repo / "pkg" / "big.py"
    big_py.write_text("\n".join(f"x_{i} = {i}" for i in range(1, 121)) + "\n", encoding="utf-8")
    m_conn, _ = open_db(repo)
    try:
        rec = hl_context_remember(m_conn, repo, category="invariant", content="Keep invariant", anchor_spec="pkg/big.py:10-100")
        hl_shift_span_memories(m_conn, repo, "pkg/big.py", edit_start=50, edit_end=52, line_delta=1)
        row = m_conn.execute("SELECT start_line, end_line FROM memories WHERE id = ?", (rec["id"],)).fetchone()
        assert row == (10, 101)
    finally:
        m_conn.close()

    # 6. P1 No-op classifier: ClassVar, __future__, and aliased import redirect are NOT no-ops
    assert (
        _classify_runtime_noop_py_edit(
            "from dataclasses import dataclass\n@dataclass\nclass C:\n    x: int = 1\n",
            "from dataclasses import dataclass\nfrom typing import ClassVar\n@dataclass\nclass C:\n    x: ClassVar[int] = 1\n",
            "pkg/c.py",
        )
        == ""
    )
    assert (
        _classify_runtime_noop_py_edit(
            "def f(x: int) -> int:\n    return x\n",
            "from __future__ import annotations\ndef f(x: int) -> int:\n    return x\n",
            "pkg/f.py",
        )
        == ""
    )
    assert (
        _classify_runtime_noop_py_edit(
            "from old_mod import helper as h\ndef run():\n    return h()\n",
            "from new_mod import helper as h\ndef run():\n    return h()\n",
            "pkg/r.py",
        )
        == ""
    )

    # 7. P1 JSON-RPC notifications/* with id: null & symwal_bundle missing query (no KeyError crash)
    from symwal.mcp_server import build_tool_handler

    notif_resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": None, "method": "notifications/initialized"}, store)
    assert notif_resp is None
    direct_res = build_tool_handler(store)("symwal_bundle", {"repo_path": str(repo)})
    assert json.loads(direct_res["content"][0]["text"])["ok"] is True

    # 8. P2 Inverted span clamp + relative import near repo root
    _, s_clamped, e_clamped, _ = _parse_anchor_spec(repo, "pkg/billing.py:15-5")
    assert (s_clamped, e_clamped) == (15, 15)
    assert _unresolved_local_module_attrs(sym_repo, "from .. import something\n", "top.py") == {}

    # 9. Phase 4 delta regressions: sweep_scratch_files symlink safety, certify_span clamp, re-export redirect
    from symwal.audit.baseline import sweep_scratch_files

    scratch_link = repo / "repro_tmp.py"
    scratch_link.symlink_to(repo / "pkg" / "billing.py")
    cleaned = sweep_scratch_files(repo)
    assert "repro_tmp.py" in cleaned
    assert not scratch_link.exists() and not scratch_link.is_symlink()
    assert (repo / "pkg" / "billing.py").is_file()

    c_conn, _ = open_db(repo)
    try:
        c_inv = certify_span(c_conn, repo, "pkg/billing.py:15-5", "inv")
        assert c_inv["ok"] is True and c_inv["certified"] == "pkg/billing.py:15-15"
        c_zero = certify_span(c_conn, repo, "pkg/billing.py:0-0", "zero")
        assert c_zero["ok"] is True and c_zero["certified"] == "pkg/billing.py:1-1"
    finally:
        c_conn.close()

    assert (
        _classify_runtime_noop_py_edit(
            'from .v1 import Client\n__all__ = ["Client"]\n',
            'from .v2 import Client\n__all__ = ["Client"]\n',
            "pkg/__init__.py",
        )
        == ""
    )


def test_read_span_ast_cache_hud_column_migration_and_sweep_refuted_tombstones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ast as std_ast

    from symwal.graph import ast_cache
    from symwal.graph import spans as spans_mod

    store = SymWALStore(tmp_path / "store")
    repo = tmp_path / "repo"
    _init_git_repo(repo)

    # 1. Cold read_span parses Python AST once (not twice) and hits RAM + repo_jit_cache on warm calls
    ast_cache._READ_SPAN_CACHE.clear()
    ast_cache._DOCSTRING_RANGES_CACHE.clear()
    ast_cache._AST_PARSE_CACHE.clear()

    parse_calls = 0
    orig_std_parse = std_ast.parse

    def _counting_parse(*args, **kwargs):
        nonlocal parse_calls
        parse_calls += 1
        return orig_std_parse(*args, **kwargs)

    monkeypatch.setattr(std_ast, "parse", _counting_parse)

    repo_conn, _, _ = store._open_repo_db(repo)
    tok = ast_cache._ACTIVE_REPO_CONN.set(repo_conn)
    try:
        cold = spans_mod.read_span(repo, "pkg/billing.py", 1, 25, fold_docstrings=True)
        assert "folded by SymWAL" in cold
        assert parse_calls == 1

        # Warm RAM hit: 0 additional ast.parse calls
        warm_ram = spans_mod.read_span(repo, "pkg/billing.py", 1, 25, fold_docstrings=True)
        assert warm_ram == cold
        assert parse_calls == 1

        # Evict RAM caches -> warm SQLite repo_jit_cache hit: still 0 additional ast.parse calls
        ast_cache._READ_SPAN_CACHE.clear()
        ast_cache._DOCSTRING_RANGES_CACHE.clear()
        ast_cache._AST_PARSE_CACHE.clear()
        warm_disk = spans_mod.read_span(repo, "pkg/billing.py", 1, 25, fold_docstrings=True)
        assert warm_disk == cold
        assert parse_calls == 1
    finally:
        ast_cache._ACTIVE_REPO_CONN.reset(tok)
        repo_conn.close()

    # 2. Legacy ws_session_hud.hl_turn_seq + missing ws_audit_meta migrate once; subsequent open is 0-write
    store.seed_fleet_models()
    _, e4b_db = store.model_db_path("gemma4:e4b")
    raw_conn = sqlite3.connect(str(e4b_db))
    raw_conn.execute("ALTER TABLE ws_session_hud RENAME COLUMN sw_turn_seq TO hl_turn_seq")
    raw_conn.execute(
        "INSERT INTO ws_session_hud(ws_hash, session_id, hl_turn_seq, started_at, updated_at) VALUES ('legacyws', 's-leg', 3, 1.0, 1.0)"
    )
    raw_conn.commit()
    raw_conn.close()

    hud_res = store.arbitrate_turn_scope(
        repo_path=repo,
        model_id="gemma4:e4b",
        session_id="non-sweep-hud",
        post_action="peek",
        goal="Verify HUD migration",
    )
    assert hud_res["arbitrated_phase"] == "PHASE_1_LOCATE_AND_EDIT"

    warm_conn, _, _ = store._open_model_db("gemma4:e4b")
    try:
        assert warm_conn.total_changes == 0
        cols = {str(r[1]) for r in warm_conn.execute("PRAGMA table_info(ws_session_hud)").fetchall()}
        assert "sw_turn_seq" in cols and "hl_turn_seq" not in cols
        preserved = warm_conn.execute(
            "SELECT sw_turn_seq FROM ws_session_hud WHERE ws_hash = 'legacyws' AND session_id = 's-leg'"
        ).fetchone()
        assert preserved == (3,)
    finally:
        warm_conn.close()

    # Legacy DB with schema_ready=1 but missing ws_session_hud & ws_audit_meta backfills cleanly
    _, q7b_db = store.model_db_path("qwen2.5-coder:7b")
    raw_q7 = sqlite3.connect(str(q7b_db))
    raw_q7.execute("DROP TABLE ws_session_hud")
    raw_q7.execute("DROP TABLE ws_audit_meta")
    raw_q7.commit()
    raw_q7.close()

    hud_q7 = store.arbitrate_turn_scope(
        repo_path=repo,
        model_id="qwen2.5-coder:7b",
        session_id="backfilled-hud",
        post_action="peek",
    )
    assert "PHASE_1" in hud_q7["arbitrated_phase"]

    # 3. Sweep lineage excludes unresolved Master Backlog rollovers from superseded_tombstones while keeping refutations
    store.manage_ticket(
        repo_path=repo,
        action="write",
        model_id="qwen3-coder:30b",
        session_id="sweep:repo",
        root_cause="TEST-01 (P1): Failing unit test in suite",
        work_items="tests/test_billing.py:1-6",
        reason="Master Backlog cycle 10 (1 verified card(s))",
    )
    t_rollover = store.manage_ticket(
        repo_path=repo,
        action="write",
        model_id="qwen3-coder:30b",
        session_id="sweep:repo",
        root_cause="TEST-01 (P1): Failing unit test in suite; BUG-02 (P2): Extra edge case",
        work_items="tests/test_billing.py:1-6, pkg/billing.py:1-25",
        reason="Master Backlog cycle 21 (2 verified card(s))",
    )
    assert t_rollover["active_ticket"] is not None
    assert t_rollover["superseded_tombstones"] == []

    # Resolving an active sweep ticket with an explicit refutation reason DOES surface as a sweep tombstone
    t_refuted = store.manage_ticket(
        repo_path=repo,
        action="resolve",
        model_id="qwen3-coder:30b",
        session_id="sweep:repo",
        reason="Refuted false positive: intentional 400 validation response",
    )
    assert len(t_refuted["superseded_tombstones"]) == 1
    assert "Refuted false positive" in t_refuted["superseded_tombstones"][0]["why_superseded_DO_NOT_REPEAT"]


def test_ppr_lazy_formatting_and_conditional_polyglot_grep(tmp_path: Path, monkeypatch) -> None:
    import symwal.graph.ppr as ppr_mod
    import symwal.store.retrieval as ret_mod

    store = SymWALStore(tmp_path / "store")
    repo = tmp_path / "ppr_repo"
    _init_git_repo(repo)

    # Add enough connected symbols + disconnected background symbols so source_matches >= 3 and PPR is exercised
    (repo / "pkg" / "pipeline.py").write_text(
        "def step_alpha(x: int) -> int:\n    return step_beta(x) + step_gamma(x)\n\n"
        "def step_beta(x: int) -> int:\n    return bridge_sink(x)\n\n"
        "def step_gamma(x: int) -> int:\n    return bridge_sink(x)\n\n"
        "def bridge_sink(x: int) -> int:\n    return final_hop(x)\n\n"
        "def final_hop(x: int) -> int:\n    return x * 2\n\n"
        + "\n".join(f"def unrelated_sym_{i}(v: int) -> int:\n    return v + {i}\n" for i in range(40)),
        encoding="utf-8",
    )
    (repo / "package.json").write_text('{"rare_config_token_xyz": true}\n', encoding="utf-8")

    grep_calls: list[list[str]] = []
    orig_grep = ret_mod._polyglot_literal_grep

    def tracked_grep(root: Path, pats: list[str], **kwargs):
        grep_calls.append(list(pats))
        return orig_grep(root, pats, **kwargs)

    monkeypatch.setattr(ret_mod, "_polyglot_literal_grep", tracked_grep)

    # 1. Query with >= 3 AST symbol matches skips redundant _polyglot_literal_grep disk walk
    b_rich = store.query_bundle(
        repo_path=repo,
        query="step_alpha step_beta step_gamma",
        model_id="qwen3-coder:30b",
        session_id="sweep:ppr",
    )
    assert len(b_rich["source_matches"]) >= 3
    assert any("bridge_sink" in s for s in b_rich["ppr_bridge_symbols"])
    assert grep_calls == []

    # 2. Sparse/non-code query with < 3 AST symbol matches still falls back to _polyglot_literal_grep
    b_sparse = store.query_bundle(
        repo_path=repo,
        query="rare_config_token_xyz",
        model_id="qwen3-coder:30b",
        session_id="s-sparse",
    )
    assert len(grep_calls) == 1
    assert any("package.json" in hit for hit in b_sparse["literal_grep_matches"])

    # 3. compute_ppr_bridges formats labels lazily (only ranked candidates, not all 40+ unrelated symbols) and handles limit <= 0
    repo_conn, _, _ = store._open_repo_db(repo)
    try:
        assert ppr_mod.compute_ppr_bridges(repo_conn, ["step_alpha"], set(), limit=0) == []
        fmt_calls = 0
        orig_fmt = ppr_mod._format_span_label

        def tracked_fmt(*args, **kwargs):
            nonlocal fmt_calls
            fmt_calls += 1
            return orig_fmt(*args, **kwargs)

        monkeypatch.setattr(ppr_mod, "_format_span_label", tracked_fmt)
        bridges = ppr_mod.compute_ppr_bridges(repo_conn, ["step_alpha"], set(), limit=2)
        assert len(bridges) == 2
        assert fmt_calls <= 5
    finally:
        repo_conn.close()


def test_read_span_caches_whole_sig_candidates_across_distinct_spans(tmp_path: Path, monkeypatch) -> None:
    import symwal.graph.ast_cache as ast_cache
    import symwal.graph.spans as spans_mod

    store = SymWALStore(tmp_path / "store")
    repo = tmp_path / "sig_repo"
    _init_git_repo(repo)

    # Create a Python file with a >=45-line function signature/docstring plus a second body function below
    long_params = "".join(f"    arg_{i}: int = {i},\n" for i in range(50))
    (repo / "pkg" / "heavy.py").write_text(
        f"def big_handler(\n{long_params}) -> int:\n"
        '    """Big handler summary.\n'
        + "".join(f"    Doc line {i}.\n" for i in range(15))
        + '    """\n'
        "    return arg_0 + arg_1\n\n"
        "def secondary_helper(x: int) -> int:\n"
        '    """Secondary helper.\n'
        + "".join(f"    Secondary doc line {i}.\n" for i in range(15))
        + '    """\n'
        "    return x * 3\n",
        encoding="utf-8",
    )

    repo_conn, _, _ = store._open_repo_db(repo)
    tok = ast_cache._ACTIVE_REPO_CONN.set(repo_conn)
    try:
        ast_cache._READ_SPAN_CACHE.clear()
        ast_cache._DOCSTRING_RANGES_CACHE.clear()
        ast_cache._WHOLE_SIG_CANDIDATES_CACHE.clear()
        ast_cache._AST_PARSE_CACHE.clear()

        parse_calls = 0
        orig_parse = spans_mod._cached_ast.parse

        def tracked_parse(*args, **kwargs):
            nonlocal parse_calls
            parse_calls += 1
            return orig_parse(*args, **kwargs)

        monkeypatch.setattr(spans_mod._cached_ast, "parse", tracked_parse)

        # 1. Cold read of span 1..80 folds the >=45-line signature and populates sig: + doc: in repo_jit_cache
        span1 = spans_mod.read_span(repo, "pkg/heavy.py", 1, 80, fold_docstrings=True)
        assert "signature/docstring lines" in span1
        assert "folded by SymWAL" in span1
        assert parse_calls == 1

        # 2. Clear all in-memory caches and read a DIFFERENT line range (70..100) of the same file:
        #    both sig: and doc: must hit repo_jit_cache on disk with 0 additional ast.parse calls!
        ast_cache._READ_SPAN_CACHE.clear()
        ast_cache._DOCSTRING_RANGES_CACHE.clear()
        ast_cache._WHOLE_SIG_CANDIDATES_CACHE.clear()
        ast_cache._AST_PARSE_CACHE.clear()

        span2 = spans_mod.read_span(repo, "pkg/heavy.py", 70, 100, fold_docstrings=True)
        assert "secondary_helper" in span2
        assert "docstring lines" in span2
        assert parse_calls == 1
    finally:
        ast_cache._ACTIVE_REPO_CONN.reset(tok)
        repo_conn.close()


def test_benchmark_dirs_excluded_and_pruned_from_repo_index(tmp_path: Path) -> None:
    store = SymWALStore(tmp_path / "store")
    repo = tmp_path / "bench_repo"
    _init_git_repo(repo)
    for dname in ("benchmark", "benchmarks"):
        d = repo / dname
        d.mkdir()
        (d / "eval_runner.py").write_text("def run_eval_noise() -> int:\n    return 1\n", encoding="utf-8")

    # Seed stale benchmark rows to ensure incremental reindex prunes them too
    r_conn, _, _ = store._open_repo_db(repo)
    try:
        store.ensure_repo_indexed(r_conn, repo, force=False)
        r_conn.execute(
            "INSERT INTO files(filepath, mtime_ns, size) VALUES (?, ?, ?)",
            ("benchmark/legacy_eval.py", 1, 10),
        )
        r_conn.execute(
            "INSERT INTO symbols(filepath, is_test, is_overload, kind, qualname, tokens, start_line, code_start_line, end_line, signature) "
            "VALUES (?, 0, 0, 'function', 'legacy_eval', 'legacy eval', 1, 1, 2, 'def legacy_eval()')",
            ("benchmark/legacy_eval.py",),
        )
        r_conn.commit()
    finally:
        r_conn.close()

    res = store.query_bundle(repo_path=repo, query="run_eval_noise compute_fee", model_id="qwen3-coder:30b", session_id="sweep:bench")
    assert not any("benchmark/" in e or "benchmarks/" in e for e in res["source_matches"])
    r_conn, _, _ = store._open_repo_db(repo)
    try:
        bench_rows = r_conn.execute(
            "SELECT filepath FROM symbols WHERE filepath LIKE 'benchmark/%' OR filepath LIKE 'benchmarks/%'"
        ).fetchall()
        assert bench_rows == []
    finally:
        r_conn.close()


def test_polyglot_literal_fallback_skips_markdown_secondary_and_seen_spans(tmp_path: Path) -> None:
    store = SymWALStore(tmp_path / "store")
    repo = tmp_path / "poly_repo"
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    (repo / "AGENTS.md").write_text("special_poly_token_999 documented here\n", encoding="utf-8")
    (repo / "docs").mkdir()
    (repo / "docs" / "guide.ts").write_text("export const guide = 'special_poly_token_999';\n", encoding="utf-8")
    (repo / "src").mkdir()
    (repo / "src" / "app.ts").write_text("export const special_poly_token_999 = 42;\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

    b1 = store.query_bundle(repo_path=repo, query="special_poly_token_999", model_id="qwen3-coder:30b", session_id="sweep:poly")
    assert len(b1["auto_peek"]) == 1
    peek_key = next(iter(b1["auto_peek"]))
    assert peek_key.startswith("src/app.ts:")

    # Second query in same session must not re-emit the already-seen src/app.ts span or fall back to AGENTS.md/docs/
    b2 = store.query_bundle(repo_path=repo, query="special_poly_token_999", model_id="qwen3-coder:30b", session_id="sweep:poly")
    assert not any(k.startswith(("AGENTS.md:", "docs/")) for k in b2["auto_peek"])
    assert peek_key not in b2["auto_peek"]


def test_exhausted_sweep_short_circuits_calls_groupby_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import symwal.store as store_mod

    store = SymWALStore(tmp_path / "store")
    repo = tmp_path / "exhausted_repo"
    _init_git_repo(repo)
    session_id = "sweep:exhausted"

    # First exhaust all production spans via normal sweep calls
    for _ in range(6):
        res = store.query_bundle(repo_path=repo, query="compute_fee routeRequest", model_id="qwen3-coder:30b", session_id=session_id)
        if not res["auto_peek"]:
            break

    orig_open_repo = store._open_repo_db
    traced_sql: list[str] = []

    def _tracing_open_repo(repo_root: Path):
        conn, ws_hash, db_path = orig_open_repo(repo_root)
        conn.set_trace_callback(traced_sql.append)
        return conn, ws_hash, db_path

    def _empty_bundle(*args, **kwargs):
        return {
            "source_matches": [
                "pkg/billing.py:1-24 | compute_fee -> def compute_fee(amount, rate)",
                "pkg/router.js:1-3 | routeRequest -> function routeRequest(req)",
                "pkg/router.js:4-6 | handleHealth -> function handleHealth(req)",
                "pkg/__init__.py:1-1 | init -> ",
            ],
            "ppr_bridge_symbols": [
                "pkg/billing.py:1-24 | compute_fee -> def compute_fee(amount, rate)",
                "pkg/router.js:1-3 | routeRequest -> function routeRequest(req)",
                "pkg/router.js:4-6 | handleHealth -> function handleHealth(req)",
            ],
            "inbound_callers": [],
            "test_matches": [],
            "literal_grep_matches": [],
            "auto_peek": {},
        }

    monkeypatch.setattr(store, "_open_repo_db", _tracing_open_repo)
    monkeypatch.setattr(store_mod.sw_core, "query_compound_bundle", _empty_bundle)

    b_done = store.query_bundle(repo_path=repo, query="compute_fee", model_id="qwen3-coder:30b", session_id=session_id)
    assert b_done["auto_peek"] == {}
    assert not any("FROM symbols s" in sql for sql in traced_sql)
    assert not any("FROM calls GROUP BY callee_name" in sql for sql in traced_sql)

    # Resetting the session invalidates the exhausted short-circuit and resumes backfilling
    store.reset_session(model_id="qwen3-coder:30b", repo_path=repo, session_id=session_id)
    b_reset = store.query_bundle(repo_path=repo, query="compute_fee", model_id="qwen3-coder:30b", session_id=session_id)
    assert b_reset["auto_peek"] != {}

    # Re-exhaust, then add a new production file so reindexed_files > 0 / n_syms change invalidates the cache
    for _ in range(6):
        res = store.query_bundle(repo_path=repo, query="compute_fee routeRequest", model_id="qwen3-coder:30b", session_id=session_id)
        if not res["auto_peek"]:
            break
    traced_sql.clear()
    b_done2 = store.query_bundle(repo_path=repo, query="compute_fee", model_id="qwen3-coder:30b", session_id=session_id)
    assert b_done2["auto_peek"] == {}
    assert not any("FROM symbols s" in sql for sql in traced_sql)

    (repo / "pkg" / "extra.py").write_text("def newly_added_prod_fn() -> int:\n    return 7\n", encoding="utf-8")
    b_added = store.query_bundle(repo_path=repo, query="compute_fee", model_id="qwen3-coder:30b", session_id=session_id)
    assert any(k.startswith("pkg/extra.py:") for k in b_added["auto_peek"])


def test_sweep_lineage_deduplicates_recurring_refuted_tombstones(tmp_path: Path) -> None:
    store = SymWALStore(tmp_path / "store")
    repo = tmp_path / "tomb_dedupe_repo"
    _init_git_repo(repo)
    session_id = "sweep:dedupe"

    # Older distinct refutation that would be pushed off a naive LIMIT 4 without deduplication
    store.manage_ticket(
        repo_path=repo,
        action="write",
        model_id="qwen4-35b-a3b:arete-wave82",
        session_id=session_id,
        root_cause="SEC-02 (P2): Validate origin header",
        work_items="SEC-02@src/http.ts:44",
        reason="Initial backlog",
    )
    store.manage_ticket(
        repo_path=repo,
        action="resolve",
        model_id="qwen4-35b-a3b:arete-wave82",
        session_id=session_id,
        reason="Refuted: origin validated in shared middleware",
    )

    # 3 recurring refutations of the exact same TYPE-01 finding (with and without inline citation parens)
    store.manage_ticket(
        repo_path=repo,
        action="write",
        model_id="qwen4-35b-a3b:arete-wave82",
        session_id=session_id,
        root_cause="TYPE-01 (P1): Add runtime shape validation at AI-output JSON parse boundary (`src/cascade.ts:374`)",
        work_items="TYPE-01@src/cascade.ts:374",
        reason="Master Backlog cycle 1",
    )
    store.manage_ticket(
        repo_path=repo,
        action="resolve",
        model_id="qwen4-35b-a3b:arete-wave82",
        session_id=session_id,
        reason="Refuted: generic JSON helper validated by callers",
    )
    store.manage_ticket(
        repo_path=repo,
        action="write",
        model_id="qwen4-35b-a3b:arete-wave82",
        session_id=session_id,
        root_cause="TYPE-01 (P1): Add runtime shape validation at AI-output JSON parse boundary (`src/cascade.ts:374`)",
        work_items="TYPE-01@src/cascade.ts:374",
        reason="Master Backlog cycle 2",
    )
    store.manage_ticket(
        repo_path=repo,
        action="resolve",
        model_id="qwen4-35b-a3b:arete-wave82",
        session_id=session_id,
        reason="Refuted (2nd recurrence): generic JSON helper validated by callers",
    )
    store.manage_ticket(
        repo_path=repo,
        action="write",
        model_id="qwen4-35b-a3b:arete-wave82",
        session_id=session_id,
        root_cause="TYPE-01 (P1): Add runtime shape validation at AI-output JSON parse boundary",
        work_items="TYPE-01@src/cascade.ts:374",
        reason="Master Backlog cycle 3",
    )
    store.manage_ticket(
        repo_path=repo,
        action="resolve",
        model_id="qwen4-35b-a3b:arete-wave82",
        session_id=session_id,
        reason="Refuted (3rd recurrence): generic JSON helper validated by callers",
    )

    bundle = store.query_bundle(repo_path=repo, query="compute_fee", model_id="qwen4-35b-a3b:arete-wave82", session_id=session_id)
    tombs = bundle["superseded_tombstones"]
    assert len(tombs) == 2
    assert "3rd recurrence" in tombs[0]["why_superseded_DO_NOT_REPEAT"]
    assert "SEC-02@src/http.ts:44" in tombs[1]["prior_spec"]


def test_jit_playbook_per_file_cache_reused_across_phase_tuples_and_restarts(tmp_path: Path, monkeypatch) -> None:
    import symtable as _symtable

    import symwal.audit.jit_playbook as jit_playbook_mod
    import symwal.graph.ast_cache as ast_cache

    store = SymWALStore(tmp_path / "store")
    repo = tmp_path / "jit_cache_repo"
    _init_git_repo(repo)

    alpha_src = (
        "class Alpha:\n"
        '    """Alpha docstring.\n'
        "    Line 1.\n"
        "    Line 2.\n"
        "    Line 3.\n"
        "    Line 4.\n"
        '    """\n'
        "    def __init__(self) -> None:\n"
        "        self._hash = None\n"
        "    def validate(self, x: object) -> int:\n"
        "        if not isinstance(x, (int, float)):\n"
        '            raise ValueError("bad input")\n'
        "        return int(x)\n"
    )
    beta_src = (
        "class Beta:\n"
        "    def _helper(self, n: int) -> int:\n"
        "        return n + 1\n"
        "    def run(self, n: int) -> int:\n"
        "        return self._helper(n) * 2\n"
    )
    gamma_src = (
        "def gamma_fn(val: int) -> int:\n"
        '    """Gamma docstring."""\n'
        "    if val < 0:\n"
        '        raise ValueError("neg value")\n'
        "    return val\n"
    )
    (repo / "pkg" / "alpha.py").write_text(alpha_src, encoding="utf-8")
    (repo / "pkg" / "beta.py").write_text(beta_src, encoding="utf-8")
    (repo / "pkg" / "gamma.py").write_text(gamma_src, encoding="utf-8")

    def _clear_mem_caches() -> None:
        ast_cache._JIT_PLAYBOOK_CACHE.clear()
        ast_cache._JIT_FILE_SUMMARY_CACHE.clear()
        ast_cache._UNDEF_GLOBALS_CACHE.clear()
        ast_cache._AST_PARSE_CACHE.clear()

    repo_conn, _, _ = store._open_repo_db(repo)
    tok = ast_cache._ACTIVE_REPO_CONN.set(repo_conn)
    try:
        _clear_mem_caches()
        parse_calls = 0
        symtable_calls = 0
        orig_parse = jit_playbook_mod._cached_ast.parse
        orig_symtable = _symtable.symtable

        def tracked_parse(*args, **kwargs):
            nonlocal parse_calls
            parse_calls += 1
            return orig_parse(*args, **kwargs)

        def tracked_symtable(*args, **kwargs):
            nonlocal symtable_calls
            symtable_calls += 1
            return orig_symtable(*args, **kwargs)

        monkeypatch.setattr(jit_playbook_mod._cached_ast, "parse", tracked_parse)
        monkeypatch.setattr(_symtable, "symtable", tracked_symtable)

        pb1 = jit_playbook_mod.extract_jit_ast_playbook(
            repo, ["pkg/alpha.py:1-30", "pkg/beta.py:1-30"]
        )
        assert parse_calls == 2
        assert symtable_calls == 2
        assert any("bad input" in t for t in pb1.get("neighbor_error_templates_in_file", []))
        assert any("_hash" in g for g in pb1.get("jit_ast_guards", []))

        # Different tuple, different span midpoints, and for_implementer=True must reuse beta.py
        pb2 = jit_playbook_mod.extract_jit_ast_playbook(
            repo, ["pkg/beta.py:2-4", "pkg/gamma.py:1-30"], for_implementer=True
        )
        assert parse_calls == 3
        assert symtable_calls == 3
        assert any("Beta.run" in c for c in pb2.get("sibling_methods_consuming_target", []))
        assert any("neg value" in t for t in pb2.get("neighbor_error_templates_in_file", []))
        assert pb2.get("implementer_playbook")

        # Simulate process restart: clear all in-memory caches and verify SQLite repo_jit_cache hits
        _clear_mem_caches()
        jitf_rows = repo_conn.execute(
            "SELECT cache_key FROM repo_jit_cache WHERE cache_key LIKE 'jitf:v1:%'"
        ).fetchall()
        undef_rows = repo_conn.execute(
            "SELECT cache_key FROM repo_jit_cache WHERE kind = 'undef'"
        ).fetchall()
        assert len(jitf_rows) == 3
        assert len(undef_rows) == 3

        pb3 = jit_playbook_mod.extract_jit_ast_playbook(
            repo, ["pkg/alpha.py:1-20", "pkg/gamma.py:1-20"]
        )
        assert parse_calls == 3
        assert symtable_calls == 3
        assert any("bad input" in t for t in pb3.get("neighbor_error_templates_in_file", []))
        assert any("neg value" in t for t in pb3.get("neighbor_error_templates_in_file", []))

        # Same-byte-length mutation invalidates content-digest cache immediately
        mutated_alpha = alpha_src.replace("bad input", "new error")
        assert len(mutated_alpha) == len(alpha_src)
        (repo / "pkg" / "alpha.py").write_text(mutated_alpha, encoding="utf-8")

        pb4 = jit_playbook_mod.extract_jit_ast_playbook(repo, ["pkg/alpha.py:1-20"])
        assert parse_calls == 4
        assert any("new error" in t for t in pb4.get("neighbor_error_templates_in_file", []))
    finally:
        ast_cache._ACTIVE_REPO_CONN.reset(tok)
        repo_conn.close()


def test_fast_literal_grep_skips_extra_dirs_early_stops_tiers_and_guards_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import builtins

    from symwal.graph.spans import fast_literal_grep

    repo = tmp_path / "grep_repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "benchmark").mkdir()
    (repo / "benchmarks").mkdir()
    (repo / "vendor").mkdir()
    (repo / "docs_src" / "demo").mkdir(parents=True)
    (repo / "tests").mkdir()

    (repo / "pkg" / "core.py").write_text("NEEDLE_TOKEN = 'alpha'\nNEEDLE_TOKEN_2 = 'beta'\n", encoding="utf-8")
    (repo / "benchmark" / "noise.py").write_text("NEEDLE_TOKEN = 'bench'\n", encoding="utf-8")
    (repo / "benchmarks" / "noise2.py").write_text("NEEDLE_TOKEN = 'benches'\n", encoding="utf-8")
    (repo / "vendor" / "vendored.py").write_text("NEEDLE_TOKEN = 'vendor'\n", encoding="utf-8")
    (repo / "docs_src" / "demo" / "ex.py").write_text("NEEDLE_TOKEN = 'docsrc'\n", encoding="utf-8")
    (repo / "README.md").write_text("NEEDLE_TOKEN in docs\n", encoding="utf-8")
    (repo / "tests" / "test_core.py").write_text("NEEDLE_TOKEN = 'test'\n", encoding="utf-8")

    outside = tmp_path / "outside_secret.py"
    outside.write_text("NEEDLE_TOKEN = 'leaked'\n", encoding="utf-8")
    (repo / "pkg" / "leak.py").symlink_to(outside)

    sym_repo = tmp_path / "grep_repo_link"
    sym_repo.symlink_to(repo)

    opened_paths: list[str] = []
    orig_open = builtins.open

    def tracking_open(file, *args, **kwargs):
        opened_paths.append(str(file))
        return orig_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", tracking_open)

    # limit=2 fills tier 0 (pkg/core.py) and tier 1 (docs_src slot reservation),
    # and must NOT read README.md, tests/, excluded dirs, or outside symlink
    hits = fast_literal_grep(sym_repo, ["NEEDLE_TOKEN"], limit=2)
    assert len(hits) == 2
    assert any(h.startswith("pkg/core.py:") for h in hits)
    assert any(h.startswith("docs_src/demo/ex.py:") for h in hits)
    assert not any("leak.py" in p for p in opened_paths)
    assert not any("outside_secret.py" in p for p in opened_paths)
    assert not any("/benchmark/" in p or "/benchmarks/" in p or "/vendor/" in p for p in opened_paths)
    assert not any(p.endswith("README.md") for p in opened_paths)
    assert not any("/tests/" in p for p in opened_paths)

    # With a higher limit, tier priority remains pkg .py > docs_src > docs > tests, still excluding benchmark/vendor/leak
    all_hits = fast_literal_grep(sym_repo, ["NEEDLE_TOKEN"], limit=10)
    rels = [h.split(":", 1)[0] for h in all_hits]
    assert "pkg/core.py" in rels
    assert "docs_src/demo/ex.py" in rels
    assert "README.md" in rels
    assert "tests/test_core.py" in rels
    assert rels.index("pkg/core.py") < rels.index("docs_src/demo/ex.py") < rels.index("README.md") < rels.index("tests/test_core.py")
    assert not any(r.startswith(("benchmark/", "benchmarks/", "vendor/")) or r == "pkg/leak.py" for r in rels)


def test_ensure_symwal_repo_indexed_rejects_outside_symlink_and_is_warm_noop(tmp_path: Path) -> None:
    from symwal.graph.indexer import _ensure_symwal_repo_indexed

    store = SymWALStore(tmp_path / "store")
    repo = tmp_path / "idx_repo"
    _init_git_repo(repo)
    (repo / "app.js").write_text("export function runApp(x) { return x + 1; }\n", encoding="utf-8")

    outside = tmp_path / "outside_mod.py"
    outside.write_text("def leaked_fn():\n    return 42\n", encoding="utf-8")
    (repo / "pkg" / "outside_link.py").symlink_to(outside)

    repo_conn, _, _ = store._open_repo_db(repo)
    try:
        syms_1, _calls_1, reidx_1 = _ensure_symwal_repo_indexed(repo_conn, repo, force=False)
        assert reidx_1 >= 2
        assert syms_1 >= 1
        indexed = {r[0] for r in repo_conn.execute("SELECT filepath FROM files").fetchall()}
        assert "pkg/billing.py" in indexed
        assert "app.js" in indexed
        assert "pkg/outside_link.py" not in indexed

        syms_2, _calls_2, reidx_2 = _ensure_symwal_repo_indexed(repo_conn, repo, force=False)
        assert reidx_2 == 0
        assert syms_2 == syms_1
    finally:
        repo_conn.close()


def test_jit_playbook_plugin_scan_uses_repo_jit_cache_and_invalidates_on_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import symtable as _symtable
    import tempfile

    import symwal.audit.jit_playbook as jit_playbook_mod
    import symwal.graph.ast_cache as ast_cache

    store = SymWALStore(tmp_path / "store")
    repo = tmp_path / "plug_repo"
    (repo / "mypkg" / "plugins").mkdir(parents=True)
    (repo / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "mypkg" / "dispatcher.py").write_text(
        "def dispatch(fn):\n"
        "    try:\n"
        "        return fn()\n"
        "    except Exception:\n"
        "        return None\n",
        encoding="utf-8",
    )
    plugin_file = repo / "mypkg" / "plugins" / "worker.py"
    plugin_file.write_text(
        "def run_worker():\n"
        "    return missing_helper()\n",
        encoding="utf-8",
    )

    tmp_before = set(Path(tempfile.gettempdir()).glob("hl_plug_*"))
    repo_conn, _, _ = store._open_repo_db(repo)
    tok = ast_cache._ACTIVE_REPO_CONN.set(repo_conn)
    try:
        jit_playbook_mod._PLUG_SCAN_CACHE.clear()
        ast_cache._JIT_FILE_SUMMARY_CACHE.clear()
        ast_cache._UNDEF_GLOBALS_CACHE.clear()

        symtable_calls = 0
        orig_symtable = _symtable.symtable

        def tracked_symtable(*args, **kwargs):
            nonlocal symtable_calls
            symtable_calls += 1
            return orig_symtable(*args, **kwargs)

        monkeypatch.setattr(_symtable, "symtable", tracked_symtable)

        pb1 = jit_playbook_mod.extract_jit_ast_playbook(repo, ["mypkg/dispatcher.py:1-5"])
        assert "CRITICAL_SILENT_IMPORT_ROOT_CAUSE" in pb1
        assert "missing_helper" in str(pb1["CRITICAL_SILENT_IMPORT_ROOT_CAUSE"])
        assert symtable_calls == 2  # dispatcher.py + worker.py (cached on repeat lookup)

        # Zero legacy /tmp/hl_plug_* files created
        tmp_after = set(Path(tempfile.gettempdir()).glob("hl_plug_*"))
        assert tmp_after == tmp_before

        # Persisted under repo_jit_cache with plug:v4: prefix and kind='plug_scan'
        plug_rows = repo_conn.execute(
            "SELECT cache_key FROM repo_jit_cache WHERE kind = 'plug_scan' AND cache_key LIKE 'plug:v4:%'"
        ).fetchall()
        assert len(plug_rows) == 1

        # Simulate restart: clear in-memory caches and verify SQLite hit avoids re-running symtable
        jit_playbook_mod._PLUG_SCAN_CACHE.clear()
        ast_cache._JIT_FILE_SUMMARY_CACHE.clear()
        ast_cache._UNDEF_GLOBALS_CACHE.clear()
        pb2 = jit_playbook_mod.extract_jit_ast_playbook(repo, ["mypkg/dispatcher.py:1-5"])
        assert "CRITICAL_SILENT_IMPORT_ROOT_CAUSE" in pb2
        assert symtable_calls == 2

        # Modify plugin file to resolve undefined symbol -> fingerprint changes -> cache invalidates immediately
        plugin_file.write_text(
            "def missing_helper():\n"
            "    return 1\n"
            "def run_worker():\n"
            "    return missing_helper()\n",
            encoding="utf-8",
        )
        pb3 = jit_playbook_mod.extract_jit_ast_playbook(repo, ["mypkg/dispatcher.py:1-5"])
        assert "CRITICAL_SILENT_IMPORT_ROOT_CAUSE" not in pb3
        assert symtable_calls == 3
    finally:
        ast_cache._ACTIVE_REPO_CONN.reset(tok)
        repo_conn.close()


def test_query_bundle_and_peek_spans_report_server_query_ms(tmp_path: Path) -> None:
    import math

    from symwal.mcp_server import build_tool_handler

    store = SymWALStore(tmp_path / "store")
    repo = tmp_path / "timing_repo"
    _init_git_repo(repo)

    bundle = store.query_bundle(
        repo_path=repo,
        query="compute_fee",
        model_id="qwen3-coder:30b",
        session_id="timing-s1",
    )
    assert isinstance(bundle.get("query_ms"), (int, float))
    assert math.isfinite(bundle["query_ms"]) and bundle["query_ms"] >= 0

    peeks = store.peek_spans(
        repo_path=repo,
        targets=["pkg/billing.py:1-15"],
        model_id="qwen3-coder:30b",
        session_id="timing-s1",
    )
    assert isinstance(peeks.get("query_ms"), (int, float))
    assert math.isfinite(peeks["query_ms"]) and peeks["query_ms"] >= 0

    handler = build_tool_handler(store)
    mcp_bundle_res = handler(
        "symwal_bundle",
        {"repo_path": str(repo), "query": "routeRequest", "session_id": "timing-s2"},
    )
    mcp_bundle_payload = json.loads(mcp_bundle_res["content"][0]["text"])
    assert isinstance(mcp_bundle_payload["data"].get("query_ms"), (int, float))
    assert math.isfinite(mcp_bundle_payload["data"]["query_ms"])
    assert mcp_bundle_payload["data"]["query_ms"] >= 0

    mcp_peek_res = handler(
        "symwal_peek",
        {"repo_path": str(repo), "targets": ["pkg/router.js:1-6"], "session_id": "timing-s2"},
    )
    mcp_peek_payload = json.loads(mcp_peek_res["content"][0]["text"])
    assert isinstance(mcp_peek_payload["data"].get("query_ms"), (int, float))
    assert math.isfinite(mcp_peek_payload["data"]["query_ms"])
    assert mcp_peek_payload["data"]["query_ms"] >= 0





