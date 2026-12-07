"""SymWAL Standalone Zero-Dependency MCP Server & CLI."""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import contextlib
import inspect as _inspect
import json
import sys
from typing import Any

from symwal.store import SymWALStore


def _coerce_bool(val: Any, default: bool) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if not low:
            return default
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
    raise ValueError(f"Invalid boolean value: {val!r}")


def _coerce_optional_bool(val: Any) -> bool | None:
    if val is None or (isinstance(val, str) and not val.strip()):
        return None
    return _coerce_bool(val, False)


def define_mcp_tool(
    *,
    name: str,
    title: str | None = None,
    description: str = "",
    input_schema: dict[str, Any] | None = None,
    read_only_hint: bool | None = None,
    destructive_hint: bool | None = None,
    idempotent_hint: bool | None = None,
    open_world_hint: bool | None = None,
    annotations: dict[str, Any] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Normalize an MCP tool definition with standard 4-boolean annotations."""
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValueError('[define_mcp_tool] Tool "name" must be a non-empty string.')
    raw_schema = input_schema if input_schema is not None else extra.pop("inputSchema", None)
    schema = (
        {
            **raw_schema,
            "type": str(raw_schema.get("type") or "object"),
            "properties": dict(raw_schema.get("properties") or {})
            if isinstance(raw_schema.get("properties"), dict)
            else {},
        }
        if isinstance(raw_schema, dict)
        else {"type": "object", "properties": {}}
    )
    raw_ann = dict(annotations) if isinstance(annotations, dict) else {}
    return {
        **extra,
        "name": clean_name,
        "description": "" if description is None else str(description),
        "inputSchema": schema,
        "annotations": {
            **raw_ann,
            "title": (title.strip() if isinstance(title, str) and title.strip() else str(raw_ann.get("title") or clean_name)),
            "readOnlyHint": bool(read_only_hint if read_only_hint is not None else raw_ann.get("readOnlyHint", True)),
            "destructiveHint": bool(destructive_hint if destructive_hint is not None else raw_ann.get("destructiveHint", False)),
            "idempotentHint": bool(idempotent_hint if idempotent_hint is not None else raw_ann.get("idempotentHint", True)),
            "openWorldHint": bool(open_world_hint if open_world_hint is not None else raw_ann.get("openWorldHint", False)),
        },
    }


def ok_mcp_result(tool: str, summary: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
    envelope: dict[str, Any] = {"ok": True, "tool": tool or "mcp", "summary": summary}
    if data is not None:
        envelope["data"] = data
    return {"content": [{"type": "text", "text": json.dumps(envelope, default=str)}]}


def _error_mcp_result(tool: str, code: str, message: str, details: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code or "TOOL_ERROR", "message": message}
    if details is not None:
        err["details"] = details
    envelope = {"ok": False, "tool": tool or "mcp", "error": err}
    return {"isError": True, "content": [{"type": "text", "text": json.dumps(envelope, default=str)}]}


def _prepare_tool_call(
    tools: list[dict[str, Any]],
    name: str,
    args: dict[str, Any] | None,
    *,
    validate_args: bool,
) -> tuple[str | None, dict[str, Any] | None]:
    clean_name = name.strip() if isinstance(name, str) else ""
    tool_map = {str(t.get("name", "")).strip(): t for t in tools if isinstance(t, dict)}
    if not clean_name or clean_name not in tool_map:
        return None, _error_mcp_result(clean_name or "mcp", "UNKNOWN_TOOL", f"Unknown tool: {clean_name or '<empty>'}")
    tool_def = tool_map[clean_name]
    if validate_args:
        schema = tool_def.get("inputSchema") or {}
        req = schema.get("required") if isinstance(schema, dict) else None
        if isinstance(req, (list, tuple)) and req:
            safe = args if isinstance(args, dict) else {}
            missing = [str(k) for k in req if k not in safe or safe[k] is None]
            if missing:
                return None, _error_mcp_result(
                    clean_name,
                    "INVALID_ARGUMENTS",
                    f"Missing required argument(s) for {clean_name}: {', '.join(missing)}",
                    {"missing": missing},
                )
    return clean_name, None


def _finalize_tool_result(clean_name: str, res: Any) -> dict[str, Any]:
    if isinstance(res, dict) and isinstance(res.get("content"), list):
        return res
    if isinstance(res, dict) and isinstance(res.get("ok"), bool):
        return {
            "content": [{"type": "text", "text": json.dumps(res, default=str)}],
            **({"isError": True} if res["ok"] is False else {}),
        }
    return ok_mcp_result(clean_name, "Completed", res if isinstance(res, dict) else {"result": res})


def _run_awaitable_sync(awaitable: Any) -> Any:
    async def _await_value() -> Any:
        return await awaitable

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_await_value())

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, _await_value()).result()


def dispatch_mcp_tool_sync(
    tools: list[dict[str, Any]],
    handler: Any,
    name: str,
    args: dict[str, Any] | None = None,
    *,
    validate_args: bool = True,
) -> dict[str, Any]:
    clean_name, err = _prepare_tool_call(tools, name, args, validate_args=validate_args)
    if err is not None or clean_name is None:
        return err or _error_mcp_result("mcp", "UNKNOWN_TOOL", "Unknown tool")
    res: Any = None
    try:
        res = handler(clean_name, dict(args) if isinstance(args, dict) else {})
        if _inspect.isawaitable(res):
            res = _run_awaitable_sync(res)
    except Exception as exc:  # noqa: BLE001
        if _inspect.iscoroutine(res):
            with contextlib.suppress(Exception):
                res.close()
        return _error_mcp_result(clean_name, "TOOL_EXECUTION_ERROR", str(exc) or type(exc).__name__)
    return _finalize_tool_result(clean_name, res)


async def dispatch_mcp_tool(
    tools: list[dict[str, Any]],
    handler: Any,
    name: str,
    args: dict[str, Any] | None = None,
    *,
    validate_args: bool = True,
) -> dict[str, Any]:
    clean_name, err = _prepare_tool_call(tools, name, args, validate_args=validate_args)
    if err is not None or clean_name is None:
        return err or _error_mcp_result("mcp", "UNKNOWN_TOOL", "Unknown tool")
    try:
        res = handler(clean_name, dict(args) if isinstance(args, dict) else {})
        if _inspect.isawaitable(res):
            res = await res
    except Exception as exc:  # noqa: BLE001
        return _error_mcp_result(clean_name, "TOOL_EXECUTION_ERROR", str(exc) or type(exc).__name__)
    return _finalize_tool_result(clean_name, res)

SYMWAL_MCP_TOOLS: list[dict[str, Any]] = [
    define_mcp_tool(
        name="symwal_bundle",
        title="SymWAL Per-Model Compound Bundle",
        description=(
            "Turn-1 compound AST + FTS5 + Personalized PageRank (PPR) bridges + docstring-folded auto_peek "
            "+ JIT AST playbook + persistent per-model failure guardrails and superseded tombstones."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Symbols, dotted paths, or phrases to locate."},
                "repo_path": {"type": "string", "description": "Target repository root path."},
                "model_id": {
                    "type": "string",
                    "description": "Optional caller model identifier (injected automatically by the harness; omit unless overriding).",
                },
                "session_id": {"type": "string", "description": "Session/task ID for auto_peek deduplication."},
            },
            "required": ["query"],
        },
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
    define_mcp_tool(
        name="symwal_peek",
        title="SymWAL Docstring-Folded Multi-Span Peek",
        description=(
            "Read up to 4 file:start-end spans with automatic docstring folding, JIT neighbor error/type "
            "templates, intra-class self.<sym> consumer blast radius, and per-model peek deduplication."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "targets": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Up to 4 file:start-end spans (e.g. ['src/app.py:40-120']).",
                },
                "repo_path": {"type": "string", "description": "Target repository root path."},
                "model_id": {"type": "string", "description": "Model ID owning persistent procedural memory."},
                "session_id": {"type": "string", "description": "Session/task ID."},
            },
            "required": ["targets"],
        },
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
    define_mcp_tool(
        name="symwal_ticket",
        title="SymWAL Superseding Ticket & Span Certifier",
        description=(
            "Manage per-model max_count=1 ACTIVE->SUPERSEDED hypothesis tickets (preserving DO_NOT_REPEAT "
            "tombstones across retries), SHA-256 certify verified code spans, or apply 1-strike replace_span edits."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["read", "write", "certify", "resolve", "replace_span"],
                    "description": "read lineage, write superseding ticket, certify file:start-end, resolve on CLEAN_PASS, or replace_span.",
                },
                "repo_path": {"type": "string", "description": "Target repository root path."},
                "model_id": {"type": "string", "description": "Model ID owning persistent procedural memory."},
                "session_id": {"type": "string", "description": "Optional session/sweep ID (e.g. sweep:<repo>) for cross-Chair lineage sharing."},
                "root_cause": {"type": "string", "description": "Verified root cause for action='write'."},
                "work_items": {"type": "string", "description": "Exact files/lines to edit for action='write'."},
                "invariants": {"type": "string", "description": "Constraints to preserve for action='write'."},
                "repro_cmd": {"type": "string", "description": "Optional repro command for action='write'."},
                "reason": {"type": "string", "description": "Why prior attempt/ticket failed (tombstone reason)."},
                "target_span": {"type": "string", "description": "file:start-end to lock for action='certify' or mutate for action='replace_span'."},
                "new_code": {"type": "string", "description": "Replacement code block for action='replace_span'."},
                "note": {"type": "string", "description": "Optional note."},
            },
        },
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=False,
    ),
    define_mcp_tool(
        name="symwal_audit",
        title="SymWAL Pre-Submit Symtable & Counterfactual Audit",
        description=(
            "Run compile() + baseline symtable undefined-symbol delta + certified-span drift check + "
            "IDF-coupled pytest + counterfactual HEAD oracle, auto-updating the model's persistent guardrails."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "repo_path": {"type": "string", "description": "Target repository root path."},
                "model_id": {"type": "string", "description": "Model ID owning persistent procedural memory."},
                "session_id": {"type": "string", "description": "Optional session/sweep ID (e.g. sweep:<repo>)."},
                "pytest_targets": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional explicit pytest file/node targets.",
                },
                "clean_scratch": {"type": "boolean", "description": "Remove untracked scratch repro files."},
                "read_only": {
                    "type": "boolean",
                    "description": "Non-mutating syntax + certified-span drift check without touching working-tree files.",
                },
                "note": {"type": "string", "description": "Audit pass note."},
            },
        },
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=False,
    ),
    define_mcp_tool(
        name="symwal_memory",
        title="SymWAL Per-Model Persistent Brain Manager",
        description=(
            "Inspect persistent per-model SQLite stores across the fleet ('status'), seed canonical models "
            "('seed_fleet'), record a model-specific guardrail ('remember_guardrail'), clear session state "
            "('reset_session'), arbitrate SQLite turn scope ('arbitrate_turn'), or query FTS5 micro-skill playbooks ('retrieve_playbooks')."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "status",
                        "seed_fleet",
                        "remember_guardrail",
                        "reset_session",
                        "arbitrate_turn",
                        "retrieve_playbooks",
                    ],
                    "description": "Management or SQLite turn-arbiter action.",
                },
                "model_id": {"type": "string", "description": "Target model ID."},
                "pattern_key": {"type": "string", "description": "Guardrail identifier for remember_guardrail."},
                "rule_text": {"type": "string", "description": "Procedural guardrail rule text."},
                "category": {"type": "string", "description": "Guardrail category."},
                "repo_path": {"type": "string", "description": "Optional repo path for repo-scoped rules/reset/arbitrate."},
                "global_scope": {"type": "boolean", "description": "Apply guardrail across all repos for this model."},
                "session_id": {"type": "string", "description": "Session ID for reset_session / arbitrate_turn."},
                "post_action": {"type": "string", "description": "Last completed action for arbitrate_turn (init/peek/edit_file/replace_span/audit/verify)."},
                "goal": {"type": "string", "description": "Task goal or playbook query string."},
                "dirty_files": {"type": "array", "items": {"type": "string"}, "description": "Optional staged/dirty file list for arbitrate_turn."},
                "audit_ok": {"type": "boolean", "description": "Optional verification/audit outcome for arbitrate_turn."},
                "has_undef": {"type": "boolean", "description": "Whether static audit caught undefined symbols/defects."},
            },
        },
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=False,
    ),
]

ALLOWED_RPC_METHODS = frozenset(
    {"initialize", "notifications/initialized", "ping", "tools/list", "tools/call"}
)


def parse_ollama_tool_call(message: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Extract tool (name, arguments) from either structured `tool_calls` or inline JSON `content` (e.g. qwen2.5-coder:7b)."""
    if not isinstance(message, dict):
        return None
    tcalls = message.get("tool_calls") or []
    if isinstance(tcalls, list) and tcalls and isinstance(tcalls[0], dict):
        fn = tcalls[0].get("function")
        if not isinstance(fn, dict):
            return None
        fn_name = fn.get("name")
        if not isinstance(fn_name, str) or not fn_name.strip():
            return None
        raw_args = fn.get("arguments")
        if raw_args is None or raw_args == "":
            args: Any = {}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            try:
                args = json.loads(str(raw_args))
            except (json.JSONDecodeError, TypeError, ValueError):
                return None
        if not isinstance(args, dict):
            return None
        return fn_name.strip(), dict(args)
    content = str(message.get("content") or "").strip()
    if content.startswith("```"):
        content = "\n".join(ln for ln in content.splitlines() if not ln.strip().startswith("```")).strip()
    if content.startswith("{") and '"name"' in content:
        try:
            parsed = json.loads(content)
            if isinstance(parsed, dict) and isinstance(parsed.get("name"), str) and parsed["name"].strip():
                raw_args = parsed.get("arguments")
                if raw_args is None:
                    raw_args = parsed.get("parameters")
                if raw_args is None or raw_args == "":
                    args = {}
                elif isinstance(raw_args, dict):
                    args = raw_args
                else:
                    args = json.loads(str(raw_args))
                if not isinstance(args, dict):
                    return None
                return parsed["name"].strip(), dict(args)
        except (json.JSONDecodeError, TypeError, ValueError):
            return None
    return None


def _ok_indented_mcp(name: str, summary: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
    """Preserve the standard `{ok, tool, summary, data}` MCP envelope while formatting JSON with `indent=2`."""
    base = ok_mcp_result(name, summary, data)
    content = base.get("content")
    if isinstance(content, list) and content and isinstance(content[0], dict):
        raw = content[0].get("text", "")
        if isinstance(raw, str) and raw:
            with contextlib.suppress(json.JSONDecodeError, TypeError, KeyError):
                content[0]["text"] = json.dumps(json.loads(raw), indent=2, default=str)
    return base


def build_tool_handler(store: SymWALStore):
    def _handle(name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "symwal_bundle":
            data = store.query_bundle(
                repo_path=args.get("repo_path"),
                query=str(args["query"]),
                model_id=args.get("model_id"),
                session_id=str(args.get("session_id") or "default"),
            )
            return _ok_indented_mcp(
                name,
                f"SymWAL bundle for {data['model_id']} ({data['indexed_symbols']} symbols, {len(data['persistent_model_guardrails'])} guardrails)",
                data,
            )

        if name == "symwal_peek":
            raw_targets = args.get("targets") or []
            targets = [str(x) for x in raw_targets] if isinstance(raw_targets, list) else [str(raw_targets)]
            data = store.peek_spans(
                repo_path=args.get("repo_path"),
                targets=targets,
                model_id=args.get("model_id"),
                session_id=str(args.get("session_id") or "default"),
            )
            return _ok_indented_mcp(name, f"Peeked {len(data['peeks'])} span(s) for {data['model_id']}", data)

        if name == "symwal_ticket":
            act = str(args.get("action") or "read")
            if act == "replace_span":
                data = store.replace_span(
                    repo_path=args.get("repo_path"),
                    target_span=str(args.get("target_span") or ""),
                    new_code=str(args.get("new_code") if args.get("new_code") is not None else ""),
                    model_id=args.get("model_id"),
                    session_id=str(args.get("session_id") or "default"),
                )
                return _ok_indented_mcp(
                    name,
                    f"Replaced {data['filepath']}:{data['replaced_lines']} (verdict={data['verdict']})",
                    data,
                )
            data = store.manage_ticket(
                repo_path=args.get("repo_path"),
                action=act,
                model_id=args.get("model_id"),
                session_id=str(args.get("session_id") or "default"),
                root_cause=str(args.get("root_cause") or ""),
                work_items=str(args.get("work_items") or ""),
                invariants=str(args.get("invariants") or ""),
                repro_cmd=str(args.get("repro_cmd") or ""),
                reason=str(args.get("reason") or ""),
                target_span=str(args.get("target_span") or ""),
                note=str(args.get("note") or ""),
            )
            return _ok_indented_mcp(name, f"Ticket {act} completed for {data['model_id']}", data)

        if name == "symwal_audit":
            pt_raw = args.get("pytest_targets") or []
            pt_list = [str(x) for x in pt_raw] if isinstance(pt_raw, list) else [str(pt_raw)]
            data = store.audit_workspace(
                repo_path=args.get("repo_path"),
                model_id=args.get("model_id"),
                session_id=str(args.get("session_id") or "default"),
                pytest_targets=pt_list,
                clean_scratch=_coerce_bool(args.get("clean_scratch"), False),
                read_only=_coerce_bool(args.get("read_only"), False),
                note=str(args.get("note") or ""),
            )
            return _ok_indented_mcp(
                name,
                f"Audit verdict={data.get('verdict')} for {data['model_id']}",
                data,
            )

        if name == "symwal_memory":
            act = str(args.get("action") or "status").strip()
            if act == "seed_fleet":
                seeded = store.seed_fleet_models()
                return _ok_indented_mcp(name, f"Seeded {len(seeded)} fleet model stores", {"seeded": seeded, **store.status_summary()})
            if act == "remember_guardrail":
                res = store.remember_guardrail(
                    args.get("model_id"),
                    str(args.get("pattern_key") or ""),
                    str(args.get("rule_text") or ""),
                    category=str(args.get("category") or "custom"),
                    repo_path=args.get("repo_path"),
                    global_scope=_coerce_bool(args.get("global_scope"), True),
                )
                return _ok_indented_mcp(name, f"Saved guardrail {res['pattern_key']} for {res['model_id']}", res)
            if act == "reset_session":
                res = store.reset_session(
                    model_id=args.get("model_id"),
                    repo_path=args.get("repo_path"),
                    session_id=str(args.get("session_id") or "default"),
                )
                return _ok_indented_mcp(name, f"Cleared {res['cleared_peeks']} seen peek(s)", res)
            if act == "arbitrate_turn":
                raw_dirty = args.get("dirty_files")
                dirty_list = (
                    [str(x) for x in raw_dirty]
                    if isinstance(raw_dirty, list)
                    else None
                )
                res = store.arbitrate_turn_scope(
                    repo_path=args.get("repo_path"),
                    model_id=args.get("model_id"),
                    session_id=str(args.get("session_id") or "default"),
                    post_action=str(args.get("post_action") or ""),
                    goal=str(args.get("goal") or ""),
                    dirty_files=dirty_list,
                    audit_ok=_coerce_optional_bool(args.get("audit_ok")),
                    has_undef=_coerce_bool(args.get("has_undef"), False),
                )
                return _ok_indented_mcp(name, f"Arbitrated phase={res['arbitrated_phase']} for {res['model_id']}", res)
            if act == "retrieve_playbooks":
                res = store.retrieve_playbooks(
                    repo_path=args.get("repo_path"),
                    query=str(args.get("goal") or args.get("rule_text") or ""),
                )
                return _ok_indented_mcp(
                    name,
                    f"Matched {len(res['matched_skill_playbooks'])} playbook(s)",
                    res,
                )
            if act == "status":
                status = store.status_summary()
                return _ok_indented_mcp(name, f"{status['models_count']} persistent model brain(s) active", status)
            raise ValueError(f"Unsupported symwal_memory action: {act!r}")

        raise ValueError(f"Unsupported tool: {name}")

    return _handle


def handle_jsonrpc_request(req: Any, store: SymWALStore) -> dict[str, Any] | None:
    if not isinstance(req, dict):
        return {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "Invalid Request: payload must be a JSON object"},
        }

    is_notification = "id" not in req
    req_id = req.get("id")
    method = req.get("method")
    raw_params = req.get("params")

    if not isinstance(method, str) or method not in ALLOWED_RPC_METHODS:
        if is_notification:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: '{method}'"},
        }

    if raw_params is not None and not isinstance(raw_params, dict):
        if is_notification:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32602, "message": "Invalid params: 'params' must be a JSON object"},
        }

    params = raw_params or {}
    if is_notification:
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "symwal", "version": "0.1.0"},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": SYMWAL_MCP_TOOLS}}

    if method == "tools/call":
        tool_name = params.get("name")
        raw_args = params.get("arguments")
        if not isinstance(tool_name, str) or not tool_name.strip():
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: 'name' must be a non-empty string"},
            }
        if raw_args is not None and not isinstance(raw_args, dict):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: 'arguments' must be a JSON object"},
            }
        handler = build_tool_handler(store)
        mcp_res = dispatch_mcp_tool_sync(SYMWAL_MCP_TOOLS, handler, tool_name, raw_args or {})
        return {"jsonrpc": "2.0", "id": req_id, "result": mcp_res}

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: '{method}'"},
    }


def run_stdio_server(store: SymWALStore) -> int:
    store.seed_fleet_models()
    if hasattr(sys.stdin, "reconfigure"):
        with contextlib.suppress(AttributeError, ValueError, OSError):
            sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stdout, "reconfigure"):
        with contextlib.suppress(AttributeError, ValueError, OSError):
            sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()
            continue

        resp = handle_jsonrpc_request(payload, store)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--store-dir", default=argparse.SUPPRESS, help="Explicit persistent SQLite store directory")
    common.add_argument("--model", default=argparse.SUPPRESS, help="Target model ID (e.g. gemma4:e4b, qwen3-coder:30b)")
    common.add_argument("--repo", default=argparse.SUPPRESS, help="Target repository path")

    parser = argparse.ArgumentParser(description="SymWAL AST/PPR Code Graph & Persistent Per-Model Memory MCP Server")
    parser.add_argument("--mcp", action="store_true", help="Run JSON-RPC 2.0 MCP server over stdio")
    parser.add_argument("--store-dir", default=None, help="Explicit persistent SQLite store directory")
    parser.add_argument("--model", default=None, help="Target model ID (e.g. gemma4:e4b, qwen3-coder:30b)")
    parser.add_argument("--repo", default=None, help="Target repository path")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("mcp", parents=[common], help="Run JSON-RPC 2.0 MCP server over stdio")
    sub.add_parser("init-models", parents=[common], help="Seed persistent SQLite brains for default model profiles")
    sub.add_parser("init-fleet", parents=[common], help="Alias for init-models")
    sub.add_parser("sync-sweep", parents=[common], help="Backfill per-model active/superseded tickets and certified spans into shared repo sweep tables")
    sub.add_parser("status", parents=[common], help="Inspect persistent model brains and warm repo caches")

    p_bundle = sub.add_parser("bundle", parents=[common], help="Query Turn-1 compound bundle for a model")
    p_bundle.add_argument("query", nargs="+")
    p_bundle.add_argument("--session", default="default")

    p_peek = sub.add_parser("peek", parents=[common], help="Peek 1-4 docstring-folded file:start-end spans")
    p_peek.add_argument("targets", nargs="+")
    p_peek.add_argument("--session", default="default")

    p_audit = sub.add_parser("audit", parents=[common], help="Run compound audit and update model guardrails")
    p_audit.add_argument("pytest_targets", nargs="*")
    p_audit.add_argument("--clean-scratch", action="store_true")

    p_compact = sub.add_parser("compact", parents=[common], help="Prune stale session peeks and WAL-checkpoint all persistent stores")
    p_compact.add_argument("--max-peek-hours", type=float, default=168.0)
    p_compact.add_argument("--dry-run", action="store_true")

    args = parser.parse_args(argv)
    store = SymWALStore(args.store_dir)

    if args.mcp or args.cmd == "mcp":
        return run_stdio_server(store)

    if args.cmd in ("init-models", "init-fleet"):
        seeded = store.seed_fleet_models()
        print(json.dumps({"ok": True, "seeded": seeded, **store.status_summary()}, indent=2))
        return 0

    if args.cmd == "sync-sweep":
        seeded = store.seed_fleet_models()
        synced = store.sync_sweep_lineage_from_models()
        print(json.dumps({"ok": True, "seeded": seeded, "synced": synced, **store.status_summary()}, indent=2))
        return 0

    if args.cmd == "compact":
        res = store.compact_stores(max_peek_age_hours=args.max_peek_hours, dry_run=args.dry_run)
        print(json.dumps({"ok": True, **res}, indent=2))
        return 0

    if args.cmd == "bundle":
        res = store.query_bundle(
            repo_path=args.repo,
            query=" ".join(args.query),
            model_id=args.model,
            session_id=args.session,
        )
        print(json.dumps({"ok": True, **res}, indent=2))
        return 0

    if args.cmd == "peek":
        res = store.peek_spans(
            repo_path=args.repo,
            targets=args.targets,
            model_id=args.model,
            session_id=args.session,
        )
        print(json.dumps({"ok": True, **res}, indent=2))
        return 0

    if args.cmd == "audit":
        res = store.audit_workspace(
            repo_path=args.repo,
            model_id=args.model,
            pytest_targets=args.pytest_targets,
            clean_scratch=args.clean_scratch,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "status" or args.cmd is None:
        print(json.dumps({"ok": True, **store.status_summary()}, indent=2))
        return 0

    return 0


def main_mcp(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--mcp" not in raw and (not raw or raw[0] != "mcp"):
        raw = ["--mcp", *raw]
    return main(raw)


if __name__ == "__main__":
    raise SystemExit(main())
