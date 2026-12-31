"""Modern `symwal` CLI subcommand router (`status`, `bundle`, `peek`, `audit`, `compact`, `mcp`)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable

from symwal.store import SymWALStore


def main(
    argv: list[str] | None = None,
    *,
    run_stdio_fn: Callable[[SymWALStore], int] | None = None,
) -> int:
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
    sub.add_parser(
        "sync-sweep",
        parents=[common],
        help="Backfill per-model active/superseded tickets and certified spans into shared repo sweep tables",
    )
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

    p_compact = sub.add_parser(
        "compact",
        parents=[common],
        help="Prune stale session peeks and WAL-checkpoint all persistent stores",
    )
    p_compact.add_argument("--max-peek-hours", type=float, default=168.0)
    p_compact.add_argument("--dry-run", action="store_true")

    args = parser.parse_args(argv)
    store = SymWALStore(args.store_dir, default_repo=args.repo, default_model=args.model)

    if args.mcp or args.cmd == "mcp":
        if run_stdio_fn is None:
            raise RuntimeError("MCP stdio runner not configured")
        return run_stdio_fn(store)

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
        return 0 if res.get("ok") is not False else 1

    if args.cmd == "status" or args.cmd is None:
        print(json.dumps({"ok": True, **store.status_summary()}, indent=2))
        return 0

    return 0


def main_mcp(
    argv: list[str] | None = None,
    *,
    run_stdio_fn: Callable[[SymWALStore], int] | None = None,
) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--mcp" not in raw and (not raw or raw[0] != "mcp"):
        raw = ["--mcp", *raw]
    return main(raw, run_stdio_fn=run_stdio_fn)
