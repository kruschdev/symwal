---
name: symwal
description: Super-compound SQLite WAL + FTS5 + Personalized PageRank symbol graph indexer, AST docstring-folding auto-peek, literal grep, superseding ticket ledger, and 1-call diff+symtable+pytest auditor.
---

# SymWAL v1.0 Super-Compound Symbol Graph & JIT AST Playbook Engine

Call run_skill_script ONLY with skill_name="symwal" and file_path="scripts/symwal.py" (scripts/symwal.py is the ONLY skill script; run repository scripts via run_command):

1. Turn-1 Super-Compound Init (AST + FTS5 + PPR Bridges + Docstring-Folded Auto-Peek + Literal Grep):
   positional_args: ["init", "<SymbolOrPhrase1>", "<SymbolOrPhrase2>"]
   Supports plain symbols, dotted names, or literal phrases. Automatically folds giant docstrings so auto_peek returns BOTH the function signature and executable body (body:start-end), plus 2-to-3 hop ppr_bridge_symbols, inbound_callers, literal_grep_matches, and test_matches in 1 call!
2. Fast Multi-File Literal Grep across .py, .md, .toml, .yml, and .github/workflows/:
   positional_args: ["grep", "<pattern>", "<optional_dir_prefix>"]
3. Multi-Span Docstring-Folded Peek & Syntax-Checked Span Replace:
   positional_args: ["peek", "pkg/routing.py:740-820", "pkg/app.py:64-140"] | ["replace_span", "pkg/mod.py:40-52", "<new_code>"]
4. Super-Compound Pre-Submit Audit + Git Diff + Sibling/Twin Check + Pytest (1 call!):
   positional_args: ["audit", "<optional_exact_test_file_path>"]
   Cleans scratch files, auto-reverts accidental test edits, runs git add -N on new modules, runs compile() + symtable undefined-import delta vs baseline ref, lists unedited sibling_variants_in_dir (e.g. tutorial004_*.py), returns git_diff, and runs pytest <test_file> -q in a single call!
5. Superseding Ticket Ledger & Span Certify (for multi-attempt repairs):
   positional_args: [spec_write, <ticket>, --reason, <why_prior_failed>] | [spec_read] | [certify, pkg/mod.py:40-65]
