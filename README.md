# SymWAL

[![CI](https://github.com/kruschdev/symwal/actions/workflows/ci.yml/badge.svg)](https://github.com/kruschdev/symwal/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

Zero-dependency Python stdlib (`sqlite3` WAL + `FTS5` + `ast` + `symtable`) out-of-context symbol graph, pre-submit AST/import/pytest auditor, and persistent per-model procedural memory MCP server that I built for AI coding agents.

SymWAL solves a practical problem I kept hitting with local and compact-context coding models (16K to 32K context windows): agents burn half their budget re-reading giant docstrings, grepping blind, repeating failed hypotheses, and missing undefined imports until after they submit a patch. SymWAL keeps the symbol graph, docstring-folded spans, ticket tombstones, and model-specific failure guardrails out-of-context in fast local SQLite WAL databases and hands the agent only what it needs in one tool call.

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

- **Shared Repo Graph**: Re-indexes only files whose `(mtime_ns, size)` changed, keeping warm queries around ~80 to 130 ms on real multi-hundred-file repositories.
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
