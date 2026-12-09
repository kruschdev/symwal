# SymWAL

[![CI](https://github.com/kruschdev/symwal/actions/workflows/ci.yml/badge.svg)](https://github.com/kruschdev/symwal/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

Zero-dependency Python stdlib (`sqlite3` WAL + `FTS5` + `ast` + `symtable`) out-of-context symbol graph, pre-submit AST/import/pytest auditor, and persistent per-model procedural memory MCP server that I built for AI coding agents.

SymWAL solves a practical problem I kept hitting with local and compact-context coding models (16K to 32K context windows): agents burn half their budget re-reading giant docstrings, grepping blind, repeating failed hypotheses, and missing undefined imports until after they submit a patch. SymWAL keeps the symbol graph, docstring-folded spans, ticket tombstones, and model-specific failure guardrails out-of-context in fast local SQLite WAL databases and hands the agent only what it needs in one tool call.

## Why SymWAL?

Most coding agent harnesses treat the LLM context window as both a filesystem cache and a scratchpad. That breaks down fast on local models with 16K to 32K windows, and it still wastes latency, tokens, and accuracy on larger cloud models. I built SymWAL around six recurring failure modes I wanted to eliminate once at the tool layer:

- **Context windows get spent on boilerplate instead of code**: A typical agent burns 5 to 15 turns running blind greps, reading entire files, and pulling in 100-line docstrings before it ever sees the executable body of a function. SymWAL folds oversized docstrings automatically and packs the symbol hits, 2-to-3 hop call bridges, and folded `auto_peek` spans into a single Turn-1 call (`symwal_bundle`), while `ws_seen_peeks` prevents re-injecting the same spans on later turns.
- **Literal grep misses structural blast radius**: Text search finds matching strings, not callers, callees, or intra-class `self.<sym>` consumers. Without a call graph, an agent patches one function and silently breaks a caller two hops away. SymWAL maintains an mtime-incremental AST + FTS5 + Personalized PageRank graph in local SQLite so structural lookups stay around 80 to 130 ms with no external index service.
- **Agents loop on dead hypotheses across turns and compactions**: After a failed test run or a context compaction, models frequently retry the exact fix that already failed or overwrite a span they already verified. SymWAL stores `ACTIVE -> SUPERSEDED` hypothesis tickets (`why_superseded_DO_NOT_REPEAT`) and SHA-256 `certify` locks in SQLite so dead ends persist across compactions without bloating every turn, and verified code cannot drift unnoticed.
- **Avoidable patch defects should be caught before submission**: Coding models regularly introduce missing imports, `NameError` regressions, accidental line-number gutters, or truncated file rewrites. SymWAL guards edits on write (`replace_span` syntax checks, gutter stripping, and module-wipe protection) and runs a single baseline-grounded `symwal_audit` pass (`compile()`, `symtable` undefined-symbol delta, import probes, narrow `pytest`, and counterfactual `HEAD` checks) before the agent declares victory.
- **Different models have different failure patterns**: A compact local model and a frontier cloud model do not make the same mistakes. Dumping every lesson into one shared memory file pollutes strong models with guardrails meant for smaller ones. SymWAL splits the shared repository AST cache (`repos/`) from isolated per-model SQLite WAL brains (`models/<model_slug>.sqlite`), so each model learns procedural guardrails from its own audit history.
- **Zero-dependency, offline-first infrastructure**: I wanted symbol navigation, pre-submit verification, and procedural memory without running Docker containers, vector databases, embedding servers, or cloud APIs. Everything in SymWAL runs on the Python 3.10+ standard library (`sqlite3` WAL + `FTS5`, `ast`, `symtable`).

## What It Does

- **Turn-1 Compound Bundle (`symwal_bundle`)**: Incrementally indexes Python (`.py`) and JS/TS (`.js`, `.mjs`, `.cjs`, `.ts`, `.tsx`, `.jsx`) symbols and call edges into a shared mtime-tracked SQLite FTS5 graph, then returns Personalized PageRank (`ppr_bridge_symbols`), docstring-folded `auto_peek` spans, matched FTS5 skill playbooks, prior `ACTIVE -> SUPERSEDED` tombstones, and model-specific guardrails in a single call.
- **Docstring-Folded Multi-Span Peek (`symwal_peek`)**: Batches up to 4 `file:start-end` reads with automatic large-docstring folding, neighbor error templates, and intra-class `self.<sym>` consumer blast radius while deduplicating spans already shown in the session.
- **Superseding Hypothesis Ledger & Syntax-Checked Patching (`symwal_ticket`)**: Tracks `ACTIVE -> SUPERSEDED` repair hypotheses (`why_superseded_DO_NOT_REPEAT`), SHA-256 `certify` locks on verified code spans, and 1-strike syntax-checked `replace_span` edits with gutter-number stripping and module-wipe protection.
- **Baseline-Grounded Compound Auditor (`symwal_audit`)**: Runs `compile()`, `symtable` undefined-symbol delta checks (Python 3.10 through 3.14 PEP 649 compatible), import-time probes, certified-span drift detection, narrow `pytest` execution, and counterfactual `HEAD` regression checks, then automatically updates per-model procedural guardrails when defects occur.
- **Isolated Per-Model Procedural Memory (`symwal_memory`)**: Every model ID gets its own SQLite WAL file (`models/<model_slug>.sqlite`) under `~/.local/share/symwal` (or `$SYMWAL_STORE_DIR`), separating repo AST caches (`repos/repo_<hash>.sqlite`) from model-specific failure patterns.

## Installation

SymWAL has **zero runtime dependencies** outside the Python 3.10+ standard library.

Install directly from GitHub:

```bash
pip install git+https://github.com/kruschdev/symwal.git
```

Or run directly with `uv` (no global install needed):

```bash
uvx --from git+https://github.com/kruschdev/symwal symwal-mcp
```

For local editable development from a clone:

```bash
pip install -e .
# Optional: include pytest for baseline-grounded symwal_audit verification
pip install -e ".[audit]"
```

## Quickstart: Connect as an MCP Server

### Claude Code

```bash
claude mcp add symwal -- symwal-mcp
```

### Cursor / Antigravity / Generic MCP JSON Config

```json
{
  "mcpServers": {
    "symwal": {
      "command": "symwal-mcp",
      "env": {
        "SYMWAL_STORE_DIR": "~/.local/share/symwal"
      }
    }
  }
}
```

### CLI Usage

```bash
# Inspect persistent model brains and warm repo caches
symwal status

# Seed default local model profiles
symwal init-models

# Run a Turn-1 compound AST + FTS5 + PPR query against a repository
symwal bundle --repo /path/to/repo --model qwen3-coder:30b "Router dispatch"

# Peek docstring-folded spans
symwal peek --repo /path/to/repo src/app.py:1-80

# Run compound compile + symtable + pytest audit
symwal audit --repo /path/to/repo --model qwen3-coder:30b tests/test_app.py

# Prune stale (>168h) session peeks and WAL-checkpoint all SQLite stores
symwal compact --dry-run
```

## Architecture

### Modular Package Layout (`L0` to `L5`, Zero Import Cycles)

```text
symwal/
├── text.py, config.py, db.py            # L0: stdlib text/span hashing, profile config, SQLite WAL + FTS5 schema
├── graph/                               # L1: AST cache, Python + JS/TS indexer, docstring-folded spans, PPR, bundle
├── memory/                              # L2: superseding hypothesis tickets, SHA-256 certify locks, anchored context
├── audit/                               # L3: lazy-loaded compile/symtable/contract/JIT-playbook/baseline auditor
├── store/                               # L4: lifecycle, per-model guardrails, retrieval, guarded editor, audit adapter
├── cli/app.py & mcp_server.py           # L5: zero-dependency CLI and stdio JSON-RPC MCP server
└── core/scripts/symwal.py               # Legacy compound audit & compatibility facade
```

Core bundle, peek, ticket, and memory operations load only layers `L0` to `L2` and `L4`, keeping `symwal.audit` lazy-loaded until `symwal_audit` is invoked.

### On-Disk Store Layout

```text
~/.local/share/symwal/
├── repos/
│   └── repo_<workspace_hash>.sqlite     # Shared mtime-incremental AST + FTS5 + call graph + JIT cache
└── models/
    ├── gemma4_e2b.sqlite                # Isolated per-model guardrails, tickets, certified spans, seen peeks
    ├── gemma4_e4b.sqlite
    ├── qwen3-coder_30b.sqlite
    └── <any_model_slug>.sqlite          # Auto-created on first call for any model_id
```

- **Shared Repo Graph**: Re-indexes only files whose `(mtime_ns, size)` changed, keeping warm queries around 80 to 130 ms on real multi-hundred-file repositories.
- **Per-Model SQLite WAL Brains**: Each model learns its own procedural guardrails (`model_guardrails`), records failed attempts (`ws_attempts`), maintains a single active hypothesis ticket per workspace (`ws_tickets`), and locks verified spans by SHA-256 (`ws_certified_spans`).
- **Session Deduplication**: `ws_seen_peeks` prevents re-injecting identical `auto_peek` spans across turns so context windows stay clean without truncation.

## Running Tests

```bash
pip install -e ".[dev]"
ruff check .
pytest -q
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Portions of `symwal/core/scripts/symwal.py` are derived from `huggingface/pybot` (Apache-2.0).
