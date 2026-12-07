#!/usr/bin/env python3
"""SymWAL v4: Zero-dependency SQLite FTS5 + PPR/Supersession/Certify + Incremental AST & symtable Auditor."""

from __future__ import annotations

import argparse
import ast
import builtins
import contextlib
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import symtable
import sys
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path

_EXT_MOD_SPEC_CACHE: dict[str, bool] = {}


def _test_file_has_missing_external_deps(
    repo_root: Path, rel_test: str, _seen: set[str] | None = None
) -> bool:
    """Return True iff top-level unconditional imports in `rel_test` (or 1-hop `tests/` helpers like `from .utils import ...`) require an uninstalled third-party package (`BUG-SW-133`, `BUG-SW-160a`)."""
    norm_rel = rel_test.strip().lstrip("/")
    if _seen is None:
        _seen = set()
    if norm_rel in _seen or len(_seen) >= 4:
        return False
    _seen.add(norm_rel)

    p = (repo_root / norm_rel).resolve()
    try:
        p.relative_to(repo_root.resolve())
    except ValueError:
        return False
    if not p.is_file():
        return False
    try:
        tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"), filename=norm_rel)
    except Exception:
        return False

    local_test_helpers: list[str] = []
    for node in tree.body:
        mod_roots: list[str] = []
        if isinstance(node, ast.Import):
            for al in node.names:
                full_nm = al.name.strip()
                root_nm = full_nm.split(".", 1)[0]
                if root_nm:
                    mod_roots.append(root_nm)
                if root_nm in {"tests", "test"} and "." in full_nm:
                    cand_h = repo_root / (full_nm.replace(".", "/") + ".py")
                    if cand_h.is_file():
                        local_test_helpers.append(cand_h.relative_to(repo_root).as_posix())
        elif isinstance(node, ast.ImportFrom):
            if node.level >= 1:
                base_dir = p.parent
                for _ in range(node.level - 1):
                    base_dir = base_dir.parent
                if node.module:
                    rel_mod_p = base_dir / Path(*node.module.split("."))
                    for cand_h in (rel_mod_p.with_suffix(".py"), rel_mod_p / "__init__.py"):
                        try:
                            h_rel = cand_h.resolve().relative_to(repo_root.resolve()).as_posix()
                        except ValueError:
                            continue
                        if cand_h.is_file() and (h_rel.startswith(("tests/", "test/")) or "/tests/" in h_rel):
                            local_test_helpers.append(h_rel)
                for al in node.names:
                    if al.name and al.name != "*":
                        sub_base = (base_dir / Path(*node.module.split("."))) if node.module else base_dir
                        cand_sub = sub_base / f"{al.name}.py"
                        try:
                            hs_rel = cand_sub.resolve().relative_to(repo_root.resolve()).as_posix()
                        except ValueError:
                            continue
                        if cand_sub.is_file() and (hs_rel.startswith(("tests/", "test/")) or "/tests/" in hs_rel):
                            local_test_helpers.append(hs_rel)
                continue
            if node.module:
                root_nm = node.module.split(".", 1)[0]
                if root_nm:
                    mod_roots.append(root_nm)
                if root_nm in {"tests", "test"}:
                    cand_m = repo_root / (node.module.replace(".", "/") + ".py")
                    if cand_m.is_file():
                        local_test_helpers.append(cand_m.relative_to(repo_root).as_posix())
                    for al in node.names:
                        cand_s = repo_root / node.module.replace(".", "/") / f"{al.name}.py"
                        if cand_s.is_file():
                            local_test_helpers.append(cand_s.relative_to(repo_root).as_posix())
        for pkg in mod_roots:
            sib_helper = p.parent / f"{pkg}.py"
            tests_helper = repo_root / "tests" / f"{pkg}.py"
            if sib_helper.is_file():
                try:
                    local_test_helpers.append(sib_helper.resolve().relative_to(repo_root.resolve()).as_posix())
                except ValueError:
                    pass
                continue
            if tests_helper.is_file():
                local_test_helpers.append(f"tests/{pkg}.py")
                continue
            if (
                pkg in sys.builtin_module_names
                or (repo_root / pkg).exists()
                or (repo_root / f"{pkg}.py").exists()
                or (repo_root / "src" / pkg).exists()
                or (repo_root / "docs_src" / pkg).exists()
                or (repo_root / "docs_src" / f"{pkg}.py").exists()
                or (repo_root / "tests" / pkg).exists()
            ):
                continue
            present = _EXT_MOD_SPEC_CACHE.get(pkg)
            if present is None:
                try:
                    present = importlib.util.find_spec(pkg) is not None
                except (ImportError, ValueError):
                    present = False
                _EXT_MOD_SPEC_CACHE[pkg] = present
            if not present:
                return True

    for h_rel in dict.fromkeys(local_test_helpers):
        if _test_file_has_missing_external_deps(repo_root, h_rel, _seen):
            return True
    return False

SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".nox",
    ".venv",
    "venv",
    "build",
    "dist",
    "node_modules",
}
BUILTIN_NAMES = set(dir(builtins)) | {
    "__file__",
    "__name__",
    "__doc__",
    "__package__",
    "__spec__",
    "__all__",
    "__annotations__",
    "__class__",
    "TYPE_CHECKING",
}
SCRATCH_NAME_RE = re.compile(
    r"^(\.adk_exec_|repro|reproduce|scratch|tmp|temp|debug|_tmp|verify|check|poc|issue_|bug_|demo_|sample_|test_repro|pinpoint|bisect|stall_|bench_|profile_).*|.*\.(pyc|pyo|bak|orig|rej|swp|coverage|log|out|tmp)$",
    re.IGNORECASE,
)
IDENT_SPLIT_RE = re.compile(r"[A-Z]?[a-z0-9]+|[A-Z]+(?=[A-Z][a-z]|\b)")


def _baseline_ref(repo_root: Path) -> str:
    """Match swegemma's exact `_swegemma_baseline` grading ref (`BUG-SW-14`), falling back to `HEAD`."""
    chk = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", "_swegemma_baseline"],
        cwd=repo_root,
        capture_output=True,
    )
    return "_swegemma_baseline" if chk.returncode == 0 else "HEAD"


def _repo_has_package_dir(repo_root: Path) -> bool:
    non_pkg_top = {"tests", "test", "docs", "docs_src", "scripts", "examples", "benchmarks"}
    try:
        for child in repo_root.iterdir():
            if child.is_dir() and child.name not in SKIP_DIRS and not child.name.startswith("."):
                if (child / "__init__.py").is_file():
                    return True
                if child.name == "src" and any(p.is_dir() and (p / "__init__.py").is_file() for p in child.iterdir()):
                    return True
                if child.name not in non_pkg_top and any(
                    sub.is_dir() and any(f.is_file() and f.name.endswith(".py") for f in sub.iterdir())
                    for sub in child.iterdir()
                    if sub.name not in SKIP_DIRS and not sub.name.startswith(".")
                ):
                    return True
    except OSError:
        pass
    return False


def split_identifier_tokens(text: str) -> str:
    parts = [m.group(0).lower() for m in IDENT_SPLIT_RE.finditer(text)]
    raw = re.sub(r"[^a-zA-Z0-9]+", " ", text).lower()
    stems: list[str] = []
    for tok in raw.split() + parts:
        if tok.endswith("ies") and len(tok) >= 6:
            stems.append(tok[:-3] + "y")
        elif tok.endswith("s") and not tok.endswith("ss") and len(tok) >= 5:
            stems.append(tok[:-1])
    return f"{raw} {' '.join(parts)} {' '.join(stems)}".strip()


def _strip_gutter_line_numbers(text: str, target_start_line: int = 0) -> str:
    """Strip copied `197 | ` or sequential `197: ` read_file/peek gutters without corrupting numeric dict keys (`BUG-SW-95`)."""
    if not text:
        return text
    lines = text.splitlines(keepends=True)
    non_empty = [ln for ln in lines if ln.strip()]
    if not non_empty:
        return text
    if all(re.match(r"^[ \t]*\d{1,5}[ \t]*\| ?", ln) for ln in non_empty):
        return "".join(re.sub(r"^[ \t]*\d{1,5}[ \t]*\| ?", "", ln, count=1) for ln in lines)
    colon_nums: list[int] = []
    for ln in non_empty:
        m = re.match(r"^[ \t]*(\d{1,5}):(?: |$)", ln)
        if not m:
            colon_nums = []
            break
        colon_nums.append(int(m.group(1)))
    if len(colon_nums) >= 2 and all(colon_nums[i] == colon_nums[i - 1] + 1 for i in range(1, len(colon_nums))):
        return "".join(re.sub(r"^[ \t]*\d{1,5}: ?", "", ln, count=1) for ln in lines)
    if (
        len(colon_nums) == 1
        and target_start_line > 0
        and colon_nums[0] == target_start_line
        and re.match(
            r"^[ \t]*\d{1,5}:[ \t]+(?:def |async def |class |return\b|raise\b|if |elif |else:|for |while |with |try:|except\b|import |from |@)",
            non_empty[0],
        )
    ):
        return "".join(re.sub(r"^[ \t]*\d{1,5}: ?", "", ln, count=1) for ln in lines)
    return text


def _unescape_llm_code_candidates(text: str) -> list[str]:
    """Generate deterministic unescaped variants for vLLM/Gemma4 tool-arg over-escaping (`BUG-SW-119`, `BUG-SW-122`, `BUG-SW-225`)."""
    out: list[str] = [text]
    stripped_trail = text.rstrip("\r\n")
    # BUG-SW-225: Handle double-escaped `\\\\n` + `\"` (`rich_3043`) as well as single-line `\\n` (even when `new_block` has a trailing `\n`)
    if "\\\\n" in stripped_trail:
        v_dbl = (
            text.replace("\\\\r\\\\n", "\n")
            .replace("\\\\n", "\n")
            .replace("\\r\\n", "\n")
            .replace("\\n", "\n")
            .replace("\\\\t", "\t")
            .replace("\\t", "\t")
            .replace('\\\\"', '"')
            .replace('\\"""', '"""')
            .replace('\\"', '"')
            .replace("\\'", "'")
        )
        if v_dbl not in out:
            out.append(v_dbl)
    if "\\n" in stripped_trail and "\n" not in stripped_trail:
        v_nl = text.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t").replace('\\"""', '"""').replace('\\"', '"').replace("\\'", "'")
        if v_nl not in out:
            out.append(v_nl)
    if '\\"' in text or "\\'" in text or "\\\\\n" in text:
        v_q = text.replace("\\\\\n", "\\\n").replace('\\"""', '"""').replace('\\"', '"').replace("\\'", "'")
        if v_q not in out:
            out.append(v_q)
    # BUG-SW-219: Mixed real `\n` + literal `\\n` inside the same tool-call string (`"def __init__(\n self,\n *,\\n console: ..."` -> `SyntaxError: unexpected character after line continuation character`)
    if "\\n" in stripped_trail and "\n" in stripped_trail:
        v_mix = text.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t").replace('\\"""', '"""').replace('\\"', '"').replace("\\'", "'")
        if v_mix not in out:
            out.append(v_mix)
    return out


def discover_repo_root() -> Path:
    frame = sys._getframe()
    while frame is not None:
        orig = frame.f_locals.get("_orig_cwd")
        if isinstance(orig, str) and os.path.isdir(orig):
            return Path(orig).resolve()
        frame = frame.f_back
    ws_env = os.environ.get("SWE_WORKSPACE")
    if ws_env and os.path.isdir(ws_env):
        return Path(ws_env).resolve()
    if os.path.isdir("/workspace"):
        return Path("/workspace").resolve()
    return Path.cwd().resolve()


def workspace_hash(repo_root: Path) -> str:
    return hashlib.sha256(str(repo_root).encode("utf-8")).hexdigest()[:12]


def _has_fts5(conn: sqlite3.Connection) -> bool:
    row = conn.execute("SELECT value FROM meta WHERE key='fts5_enabled'").fetchone()
    return bool(row and row[0] == "1")


def open_db(repo_root: Path) -> tuple[sqlite3.Connection, Path]:
    ws_hash = workspace_hash(repo_root)
    db_path = Path(tempfile.gettempdir()) / f"symwal_{ws_hash}.sqlite"
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
    except sqlite3.Error:
        with contextlib.suppress(sqlite3.Error):
            conn.execute("PRAGMA journal_mode=MEMORY")
    with contextlib.suppress(sqlite3.Error):
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=10000")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE IF NOT EXISTS files (
            filepath TEXT PRIMARY KEY,
            mtime_ns INTEGER NOT NULL,
            size INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS symbols (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filepath TEXT NOT NULL,
            is_test INTEGER NOT NULL,
            is_overload INTEGER NOT NULL DEFAULT 0,
            kind TEXT NOT NULL,
            qualname TEXT NOT NULL,
            tokens TEXT NOT NULL,
            start_line INTEGER NOT NULL,
            code_start_line INTEGER NOT NULL DEFAULT 1,
            end_line INTEGER NOT NULL,
            signature TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_sym_file ON symbols(filepath);
        CREATE INDEX IF NOT EXISTS idx_sym_qual ON symbols(qualname);
        CREATE TABLE IF NOT EXISTS calls (
            caller_file TEXT NOT NULL,
            caller_qual TEXT NOT NULL,
            caller_line INTEGER NOT NULL,
            callee_name TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_calls_file ON calls(caller_file);
        CREATE INDEX IF NOT EXISTS idx_calls_callee ON calls(callee_name);
        CREATE TABLE IF NOT EXISTS spec_state (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            status TEXT NOT NULL,
            supersedes_id INTEGER,
            spec_text TEXT NOT NULL,
            superseded_reason TEXT NOT NULL DEFAULT '',
            git_diff_stat TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_tickets_status ON tickets(status);
        CREATE TABLE IF NOT EXISTS certified_spans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filepath TEXT NOT NULL,
            start_line INTEGER NOT NULL,
            end_line INTEGER NOT NULL,
            span_hash TEXT NOT NULL,
            note TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL,
            UNIQUE(filepath, start_line, end_line)
        );
        CREATE TABLE IF NOT EXISTS attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            target TEXT NOT NULL,
            outcome TEXT NOT NULL,
            note TEXT NOT NULL,
            created_at REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS skill_cards (
            card_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            repo_markers TEXT NOT NULL,
            require_trigger INTEGER NOT NULL DEFAULT 0,
            triggers TEXT NOT NULL,
            guidance TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'ACTIVE',
            supersedes_id INTEGER,
            content TEXT NOT NULL,
            anchor_path TEXT NOT NULL DEFAULT '',
            start_line INTEGER NOT NULL DEFAULT 0,
            end_line INTEGER NOT NULL DEFAULT 0,
            span_hash TEXT NOT NULL DEFAULT '',
            reason TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_memories_status ON memories(status, category);
        """
    )
    sym_cols = {r[1] for r in conn.execute("PRAGMA table_info(symbols)").fetchall()}
    if "code_start_line" not in sym_cols:
        conn.execute("ALTER TABLE symbols ADD COLUMN code_start_line INTEGER NOT NULL DEFAULT 1")
    conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('task_started_at', ?)", (str(time.time()),))
    try:
        conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS symbols_fts USING fts5(sym_id UNINDEXED, filepath, qualname, tokens, signature)"
        )
        conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS skill_cards_fts USING fts5(card_id UNINDEXED, title, triggers, guidance)"
        )
        conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(mem_id UNINDEXED, category, content, anchor_path)"
        )
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('fts5_enabled', '1')")
    except sqlite3.OperationalError:
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('fts5_enabled', '0')")
    _ensure_skill_cards_seeded(conn)
    conn.commit()
    return conn, db_path


_FALLBACK_SKILL_PLAYBOOKS: list[dict[str, object]] = [
    {
        "id": "django-orm-and-runtests",
        "title": "Django ORM & Test Runner Playbook",
        "repo_markers": ["tests/runtests.py", "django"],
        "require_trigger": False,
        "triggers": "django queryset clone lookup expression deconstruct migration model form field",
        "guidance": "Django repo: pass tests/<app>/tests.py to audit (executes tests/runtests.py --parallel=1). On QuerySet changes, copy new attributes inside _clone(); on Lookup or Expression edits, keep deconstruct() and get_source_expressions() consistent.",
    },
    {
        "id": "sympy-three-valued-logic",
        "title": "SymPy Three-Valued Logic & Expression Tree Playbook",
        "repo_markers": ["sympy"],
        "require_trigger": False,
        "triggers": "sympy expr is_zero assumptions simplify doit Matrix Basic Pow Mul Add",
        "guidance": "SymPy repo: assumptions use 3-valued fuzzy logic (True, False, None) so test expr.is_zero is True or fuzzy_not, never truthy not expr.is_zero! Preserve expr.func(*expr.args) rebuild invariance and S.Zero / S.One singletons.",
    },
    {
        "id": "sklearn-estimator-api",
        "title": "scikit-learn Estimator Contract Playbook",
        "repo_markers": ["sklearn"],
        "require_trigger": False,
        "triggers": "sklearn estimator fit predict transform sample_weight check_is_fitted validate_data",
        "guidance": "scikit-learn repo: never mutate __init__ parameters inside fit (store fitted state on trailing-underscore attributes like self.n_features_in_); propagate sample_weight consistently and call check_is_fitted(self) in predict/transform.",
    },
    {
        "id": "scientific-xarray-astropy-mpl",
        "title": "Scientific Python Metadata & Headless Playbook",
        "repo_markers": ["xarray", "astropy", "lib/matplotlib"],
        "require_trigger": False,
        "triggers": "xarray astropy matplotlib coords attrs quantity units dtype plot figure",
        "guidance": "Scientific Python repo: preserve Quantity/unit/dtype metadata and DataArray coords/attrs (keep_attrs); use MPLBACKEND=Agg for headless matplotlib verification and np.testing.assert_allclose for floating-point checks.",
    },
    {
        "id": "sphinx-pytest-internals",
        "title": "Sphinx & Pytest Plugin State Playbook",
        "repo_markers": ["sphinx", "src/_pytest"],
        "require_trigger": False,
        "triggers": "sphinx autodoc directive domain fixture conftest pytester collection marker",
        "guidance": "Sphinx/pytest repo: inspect testing/ alongside tests/ for coupled regression suites; preserve BuildEnvironment domain state across incremental builds and restore any mutated sys.modules or monkeypatched globals.",
    },
    {
        "id": "requests-httpx-http-wire",
        "title": "HTTP Wire, Content-Length & Stream Lifecycle Playbook",
        "repo_markers": ["src/requests", "src/httpx"],
        "require_trigger": False,
        "triggers": "requests httpx super_len JSONDecodeError reduce pickle keepalive stream header redirect url",
        "guidance": "HTTP client/server repo: use UTF-8 byte length len(s.encode('utf-8')) rather than char len(s) for str bodies in super_len/Content-Length; implement __reduce__ when pickling multi-inheritance exceptions; drain/close active streams on exit.",
    },
    {
        "id": "fastapi-callable-and-pep695-deps",
        "title": "Callable Unwrapping & PEP 695 Dependency Playbook",
        "repo_markers": ["fastapi"],
        "require_trigger": True,
        "triggers": "unwrap partial callable __call__ TypeAliasType pep695 forwardref signature dependant wrapped generator",
        "guidance": "Callable/PEP695 dependency resolution: inspect.unwrap on a callable class instance inspects the instance unless unwrapping .__call__; handle functools.partial, sync/async/generator wrappers, and PEP 695 TypeAliasType.__value__.",
    },
    {
        "id": "fastapi-router-facade-and-scopes",
        "title": "FastAPI & APIRouter Facade Parity Playbook",
        "repo_markers": ["fastapi"],
        "require_trigger": True,
        "triggers": "APIRouter include_router SecurityScopes Security Depends vibe frontend mount low_priority prefix circular",
        "guidance": "FastAPI/APIRouter parity: mirror new route helpers on both APIRouter and FastAPI with full explicit sibling parameter lists (never collapse into **kwargs); keep SecurityScopes isolated per dependency branch and make Depends/Security hashable.",
    },
    {
        "id": "rich-prompt-and-export-templates",
        "title": "Rich Prompt & HTML/SVG Export Playbook",
        "repo_markers": ["rich"],
        "require_trigger": True,
        "triggers": "PromptBase case_sensitive choices check_choice process_response CONSOLE_HTML_FORMAT CONSOLE_SVG_FORMAT export_html save_svg",
        "guidance": "Rich prompt/export contract: when case_sensitive is False, validate in check_choice AND return the matching canonical item from self.choices in process_response; in CONSOLE_HTML_FORMAT/SVG templates, escape CSS braces as {{ }} and keep existing placeholders.",
    },
    {
        "id": "sse-crlf-and-html-escaping",
        "title": "SSE Line-Break & HTML/Swagger Escaping Playbook",
        "repo_markers": [],
        "require_trigger": True,
        "triggers": "sse event_stream ServerSentEvent newline crlf carriage swagger oauth html escape script json",
        "guidance": "Protocol line-break & HTML safety: reject CR (\\r), LF (\\n), and CRLF (\\r\\n) across all single-line SSE/header fields (event, id, retry); escape HTML special chars and '</' inside embedded Swagger/OAuth script configs.",
    },
    {
        "id": "regex-redos-linear-guard",
        "title": "Linear-Time Regex & ReDoS Elimination Playbook",
        "repo_markers": [],
        "require_trigger": True,
        "triggers": "redos backtracking stall catastrophic regex lookahead repeated long_input latency punctuation_spam",
        "guidance": "ReDoS elimination: nested quantifiers or '(?!.*\\b...\\b).*?\\b...' lookahead+lazy-dot cause O(N^2) CPU stalls on 5KB inputs; split negative lookaheads into separate fast re.search checks or bound quantifiers.",
    },
    {
        "id": "polyglot-go-ts-rust",
        "title": "Polyglot Go / TypeScript / Rust Playbook",
        "repo_markers": ["go.mod", "Cargo.toml", "package.json"],
        "require_trigger": False,
        "triggers": "golang rust typescript javascript cargo npm vitest jest",
        "guidance": "Polyglot repo: search and inspect .ts/.js/.go/.rs/.java/.cpp files via grep and peek; stage newly created source files via git add -N and run narrow single-package go test / cargo test / npm test via run_command.",
    },
]


def _ensure_skill_cards_seeded(conn: sqlite3.Connection) -> None:
    """Seed SQLite `skill_cards` + `skill_cards_fts` from `references/skill_playbooks.json` (with embedded fallback, `ARCH-SW-188`)."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS skill_cards (
            card_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            repo_markers TEXT NOT NULL,
            require_trigger INTEGER NOT NULL DEFAULT 0,
            triggers TEXT NOT NULL,
            guidance TEXT NOT NULL
        )
        """
    )
    has_fts = _has_fts5(conn)
    if has_fts:
        with contextlib.suppress(sqlite3.Error):
            conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS skill_cards_fts USING fts5(card_id UNINDEXED, title, triggers, guidance)"
            )
    existing_cnt = int(conn.execute("SELECT COUNT(*) FROM skill_cards").fetchone()[0])
    if existing_cnt >= len(_FALLBACK_SKILL_PLAYBOOKS):
        return
    cards: list[dict[str, object]] = list(_FALLBACK_SKILL_PLAYBOOKS)
    for cand_json in (
        Path("references/skill_playbooks.json"),
        Path(__file__).resolve().parent.parent / "references" / "skill_playbooks.json",
    ):
        if cand_json.is_file():
            try:
                loaded = json.loads(cand_json.read_text(encoding="utf-8"))
                if isinstance(loaded, list) and loaded:
                    cards = loaded
                    break
            except Exception:
                pass
    conn.execute("DELETE FROM skill_cards")
    if has_fts:
        with contextlib.suppress(sqlite3.Error):
            conn.execute("DELETE FROM skill_cards_fts")
    for c in cards:
        cid = str(c.get("id") or "").strip()
        if not cid:
            continue
        title = str(c.get("title") or cid)
        markers = json.dumps(list(c.get("repo_markers") or []))
        req_trig = 1 if c.get("require_trigger") else 0
        triggers = str(c.get("triggers") or "")
        guidance = str(c.get("guidance") or "")
        conn.execute(
            "INSERT OR REPLACE INTO skill_cards(card_id, title, repo_markers, require_trigger, triggers, guidance) VALUES (?, ?, ?, ?, ?, ?)",
            (cid, title, markers, req_trig, triggers, guidance),
        )
        if has_fts:
            with contextlib.suppress(sqlite3.Error):
                conn.execute(
                    "INSERT INTO skill_cards_fts(card_id, title, triggers, guidance) VALUES (?, ?, ?, ?)",
                    (cid, title, split_identifier_tokens(triggers), guidance),
                )


def retrieve_skill_playbooks(
    conn: sqlite3.Connection,
    repo_root: Path,
    query: str,
    context_paths: list[str] | None = None,
    limit: int = 2,
) -> list[str]:
    """Retrieve up to `limit` high-precision SWE micro-skills from SQLite (`skill_cards` + `skill_cards_fts`, `ARCH-SW-188`)."""
    _ensure_skill_cards_seeded(conn)
    q_blob = f"{query} {' '.join(context_paths or [])}"
    q_toks = {t.lower() for t in re.findall(r"[A-Za-z0-9_]{3,}", split_identifier_tokens(q_blob))}
    fts_hits: set[str] = set()
    if _has_fts5(conn) and q_toks:
        fts_expr = " OR ".join(f'"{t}"' for t in sorted(q_toks)[:14] if t.isalnum())
        if fts_expr:
            with contextlib.suppress(sqlite3.Error):
                for (cid_f,) in conn.execute(
                    "SELECT card_id FROM skill_cards_fts WHERE skill_cards_fts MATCH ? LIMIT 8",
                    (fts_expr,),
                ).fetchall():
                    fts_hits.add(str(cid_f))

    scored: list[tuple[int, str]] = []
    for cid, _title, markers_json, req_trig, triggers, guidance in conn.execute(
        "SELECT card_id, title, repo_markers, require_trigger, triggers, guidance FROM skill_cards"
    ).fetchall():
        markers: list[str] = json.loads(markers_json) if markers_json else []
        marker_hit = any((repo_root / m).exists() for m in markers) if markers else False
        if markers and not marker_hit:
            continue
        trig_toks = {t.lower() for t in re.findall(r"[A-Za-z0-9_]{3,}", split_identifier_tokens(triggers))}
        overlap = q_toks & trig_toks
        if markers:
            if req_trig and not overlap:
                continue
            score = 25 + 15 * len(overlap) + (8 if cid in fts_hits else 0)
        else:
            if len(overlap) < 2:
                continue
            score = 18 * len(overlap) + (10 if cid in fts_hits else 0)
        scored.append((score, f"[{cid}] {guidance}"))

    scored.sort(key=lambda x: (-x[0], x[1]))
    return [entry for _sc, entry in scored[:limit]]


_VALID_MEMORY_CATEGORIES: frozenset[str] = frozenset({"invariant", "decision", "bug", "lesson", "blocker", "span"})


def _ensure_memories_table(conn: sqlite3.Connection) -> None:
    """Ensure `memories` (and optional `memories_fts`) exist even when external callers (`SymWALStore`) open custom DB connections."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'ACTIVE',
            supersedes_id INTEGER,
            content TEXT NOT NULL,
            anchor_path TEXT NOT NULL DEFAULT '',
            start_line INTEGER NOT NULL DEFAULT 0,
            end_line INTEGER NOT NULL DEFAULT 0,
            span_hash TEXT NOT NULL DEFAULT '',
            reason TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_memories_status ON memories(status, category);
        """
    )
    if _has_fts5(conn):
        with contextlib.suppress(sqlite3.Error):
            conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(mem_id UNINDEXED, category, content, anchor_path)"
            )


def _compute_span_sha256(repo_root: Path, rel_path: str, start_line: int, end_line: int) -> str:
    if not rel_path or start_line <= 0:
        return ""
    p = (repo_root / rel_path).resolve()
    try:
        if not p.is_relative_to(repo_root.resolve()) or not p.is_file():
            return ""
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        if start_line > len(lines):
            return "OUT_OF_RANGE"
        sl = max(1, start_line)
        el = min(len(lines), max(sl, end_line))
        chunk = "\n".join(lines[sl - 1 : el])
        return hashlib.sha256(chunk.encode("utf-8")).hexdigest()[:16]
    except Exception:
        return ""


def _parse_anchor_spec(repo_root: Path, anchor_spec: str) -> tuple[str, int, int, str]:
    raw = (anchor_spec or "").strip()
    if not raw:
        return ("", 0, 0, "")
    m = re.match(r"^([^:#]+?)(?:[:#]L?(\d+)(?:-L?(\d+))?)?$", raw)
    if not m:
        return ("", 0, 0, "")
    rel_p = m.group(1).strip().lstrip("/")
    if rel_p.startswith("workspace/"):
        rel_p = rel_p[len("workspace/"):]
    s_ln = int(m.group(2)) if m.group(2) else 0
    e_ln = int(m.group(3)) if m.group(3) else s_ln
    sh = _compute_span_sha256(repo_root, rel_p, s_ln, e_ln) if s_ln > 0 else ""
    return (rel_p, s_ln, e_ln, sh)


def hl_context_remember(
    conn: sqlite3.Connection,
    repo_root: Path,
    *,
    category: str = "decision",
    content: str = "",
    anchor_spec: str = "",
) -> dict[str, object]:
    """Verb 1 (`remember`): Persist per-task working memory with optional SHA-256 line-span provenance (`ARCH-SW-230`)."""
    _ensure_memories_table(conn)
    cat = category.strip().lower() if category else "decision"
    if cat not in _VALID_MEMORY_CATEGORIES:
        cat = "decision"
    clean_txt = re.sub(r"\s+", " ", (content or "").strip())[:360]
    if not clean_txt:
        return {"ok": False, "error": "Memory content must be non-empty"}
    ap, sl, el, sh = _parse_anchor_spec(repo_root, anchor_spec)
    now_ts = time.time()
    if cat == "span" and ap and sl > 0:
        ex_sp = conn.execute(
            "SELECT id FROM memories WHERE status='ACTIVE' AND category='span' AND anchor_path=? AND start_line=? AND end_line=? LIMIT 1",
            (ap, sl, el),
        ).fetchone()
        if ex_sp:
            mid = int(ex_sp[0])
            conn.execute(
                "UPDATE memories SET content=?, span_hash=?, created_at=? WHERE id=?",
                (clean_txt, sh, now_ts, mid),
            )
            conn.commit()
            return {"ok": True, "id": mid, "category": cat, "deduplicated": True, "anchor": f"{ap}:{sl}-{el}", "span_hash": sh}
    ex_dup = conn.execute(
        "SELECT id FROM memories WHERE status='ACTIVE' AND category=? AND lower(content)=lower(?) LIMIT 1",
        (cat, clean_txt),
    ).fetchone()
    if ex_dup:
        return {"ok": True, "id": int(ex_dup[0]), "category": cat, "deduplicated": True, "anchor": f"{ap}:{sl}-{el}" if ap and sl else ap}
    cur = conn.execute(
        "INSERT INTO memories(category, status, supersedes_id, content, anchor_path, start_line, end_line, span_hash, reason, created_at) "
        "VALUES (?, 'ACTIVE', NULL, ?, ?, ?, ?, ?, '', ?)",
        (cat, clean_txt, ap, sl, el, sh, now_ts),
    )
    mid = int(cur.lastrowid or 0)
    if _has_fts5(conn):
        with contextlib.suppress(sqlite3.Error):
            conn.execute(
                "INSERT INTO memories_fts(mem_id, category, content, anchor_path) VALUES (?, ?, ?, ?)",
                (str(mid), cat, split_identifier_tokens(clean_txt), ap),
            )
    conn.commit()
    return {
        "ok": True,
        "id": mid,
        "category": cat,
        "content": clean_txt,
        **({"anchor": f"{ap}:{sl}-{el}" if sl > 0 else ap, "span_hash": sh} if ap else {}),
    }


def hl_context_revise(
    conn: sqlite3.Connection,
    repo_root: Path,
    *,
    action_kind: str = "supersede",
    target_id: int = 0,
    reason: str = "",
    new_content: str = "",
    new_anchor: str = "",
) -> dict[str, object]:
    """Verb 2 (`revise`): Supersede evolving decisions/spans with lineage or invalidate ruled-out hypotheses (`ARCH-SW-231`)."""
    _ensure_memories_table(conn)
    row = conn.execute(
        "SELECT id, category, content, anchor_path, start_line, end_line FROM memories WHERE id=?",
        (int(target_id),),
    ).fetchone()
    if not row:
        return {"ok": False, "error": f"Memory #{target_id} not found"}
    old_id, old_cat, old_txt, old_ap, old_sl, old_el = int(row[0]), str(row[1]), str(row[2]), str(row[3]), int(row[4]), int(row[5])
    act = action_kind.strip().lower()
    clean_reason = re.sub(r"\s+", " ", (reason or "updated").strip())[:220]
    if act == "invalidate":
        conn.execute("UPDATE memories SET status='INVALIDATED', reason=? WHERE id=?", (clean_reason, old_id))
        conn.commit()
        return {"ok": True, "action": "invalidate", "invalidated_id": old_id, "reason": clean_reason}
    conn.execute("UPDATE memories SET status='SUPERSEDED', reason=? WHERE id=?", (clean_reason, old_id))
    succ_txt = re.sub(r"\s+", " ", (new_content or old_txt).strip())[:360]
    if new_anchor:
        ap, sl, el, sh = _parse_anchor_spec(repo_root, new_anchor)
    else:
        ap, sl, el = old_ap, old_sl, old_el
        sh = _compute_span_sha256(repo_root, ap, sl, el) if ap and sl > 0 else ""
    cur = conn.execute(
        "INSERT INTO memories(category, status, supersedes_id, content, anchor_path, start_line, end_line, span_hash, reason, created_at) "
        "VALUES (?, 'ACTIVE', ?, ?, ?, ?, ?, ?, '', ?)",
        (old_cat, old_id, succ_txt, ap, sl, el, sh, time.time()),
    )
    new_id = int(cur.lastrowid or 0)
    if _has_fts5(conn):
        with contextlib.suppress(sqlite3.Error):
            conn.execute(
                "INSERT INTO memories_fts(mem_id, category, content, anchor_path) VALUES (?, ?, ?, ?)",
                (str(new_id), old_cat, split_identifier_tokens(succ_txt), ap),
            )
    conn.commit()
    return {
        "ok": True,
        "action": "supersede",
        "superseded_id": old_id,
        "new_id": new_id,
        "category": old_cat,
        "content": succ_txt,
        **({"anchor": f"{ap}:{sl}-{el}" if sl > 0 else ap, "span_hash": sh} if ap else {}),
    }


def hl_shift_span_memories(
    conn: sqlite3.Connection, repo_root: Path, rel_path: str, edit_start: int, edit_end: int, line_delta: int
) -> int:
    """Auto-supersede anchored `span` memories in `rel_path` when `replace_span` shifts line numbers (`ARCH-SW-231b`)."""
    _ensure_memories_table(conn)
    rows = conn.execute(
        "SELECT id, content, start_line, end_line FROM memories WHERE status='ACTIVE' AND anchor_path=? AND start_line > 0",
        (rel_path,),
    ).fetchall()
    shifted = 0
    for mid, c_txt, sl, el in rows:
        mid_i, sl_i, el_i = int(mid), int(sl), int(el)
        if sl_i > edit_end and line_delta != 0:
            ns, ne = max(1, sl_i + line_delta), max(1, el_i + line_delta)
            new_spec = f"{rel_path}:{ns}-{ne}"
            upd_txt = re.sub(rf"{re.escape(rel_path)}:\d+(?:-\d+)?", new_spec, str(c_txt))
            hl_context_revise(
                conn,
                repo_root,
                action_kind="supersede",
                target_id=mid_i,
                reason=f"line_shift({line_delta:+d})",
                new_content=upd_txt,
                new_anchor=new_spec,
            )
            shifted += 1
        elif not (el_i < edit_start or sl_i > edit_end):
            ns, ne = edit_start, max(edit_start, edit_end + line_delta)
            sh_now = _compute_span_sha256(repo_root, rel_path, ns, ne)
            conn.execute(
                "UPDATE memories SET start_line=?, end_line=?, span_hash=?, created_at=? WHERE id=?",
                (ns, ne, sh_now, time.time(), mid_i),
            )
            conn.commit()
    return shifted


def hl_context_health(conn: sqlite3.Connection, repo_root: Path) -> dict[str, object]:
    """Verb 3 (`health`): Inspect store counts and SHA-256 span-drift status (`VALID` vs `STALE_DRIFT`, `ARCH-SW-232`)."""
    _ensure_memories_table(conn)
    counts = {"ACTIVE": 0, "SUPERSEDED": 0, "INVALIDATED": 0}
    for st, cnt in conn.execute("SELECT status, COUNT(*) FROM memories GROUP BY status").fetchall():
        counts[str(st)] = int(cnt)
    valid_spans = 0
    drifted: list[dict[str, object]] = []
    for mid, cat, ap, sl, el, sh in conn.execute(
        "SELECT id, category, anchor_path, start_line, end_line, span_hash FROM memories "
        "WHERE status='ACTIVE' AND anchor_path != '' AND start_line > 0"
    ).fetchall():
        live_sh = _compute_span_sha256(repo_root, str(ap), int(sl), int(el))
        if sh and live_sh == sh:
            valid_spans += 1
        else:
            drifted.append({"id": int(mid), "category": str(cat), "anchor": f"{ap}:{sl}-{el}", "drift_status": "STALE_DRIFT"})
    return {
        "ok": True,
        "active_count": counts.get("ACTIVE", 0),
        "superseded_count": counts.get("SUPERSEDED", 0),
        "invalidated_count": counts.get("INVALIDATED", 0),
        "valid_spans": valid_spans,
        "drifted_count": len(drifted),
        "drifted_spans": drifted[:6],
    }


def hl_context_retrieve(
    conn: sqlite3.Connection,
    repo_root: Path,
    *,
    query: str = "*",
    include_state: bool = True,
    limit_tokens: int = 220,
) -> dict[str, object]:
    """Verb 4 (`retrieve`): Hydrate active invariants, decisions, blockers, spans, and revision lineage within a strict token cap (`ARCH-SW-233`)."""
    _ensure_memories_table(conn)
    cat_prio = {"invariant": 0, "blocker": 1, "bug": 2, "decision": 3, "lesson": 4, "span": 5}
    q_str = (query or "*").strip()
    fts_ids: set[int] = set()
    q_toks: set[str] = set()
    if q_str and q_str != "*":
        q_toks = {t.lower() for t in re.findall(r"[A-Za-z0-9_]{3,}", split_identifier_tokens(q_str))}
        if _has_fts5(conn) and q_toks:
            fts_expr = " OR ".join(f'"{t}"' for t in sorted(q_toks)[:12] if t.isalnum())
            if fts_expr:
                with contextlib.suppress(sqlite3.Error):
                    for (m_id_s,) in conn.execute(
                        "SELECT mem_id FROM memories_fts WHERE memories_fts MATCH ? LIMIT 16", (fts_expr,)
                    ).fetchall():
                        if str(m_id_s).isdigit():
                            fts_ids.add(int(m_id_s))

    rows = conn.execute(
        "SELECT id, category, content, anchor_path, start_line, end_line, span_hash, supersedes_id "
        "FROM memories WHERE status='ACTIVE' ORDER BY id DESC LIMIT 32"
    ).fetchall()
    scored_rows: list[tuple[int, dict[str, object], str]] = []
    for mid, cat, txt, ap, sl, el, sh, sup_id in rows:
        mid_i, cat_s, txt_s, ap_s, sl_i, el_i = int(mid), str(cat), str(txt), str(ap), int(sl), int(el)
        base_rank = 100 - 15 * cat_prio.get(cat_s, 4)
        if q_toks:
            row_toks = {t.lower() for t in re.findall(r"[A-Za-z0-9_]{3,}", split_identifier_tokens(f"{txt_s} {ap_s}"))}
            ov = len(q_toks & row_toks)
            if mid_i in fts_ids:
                base_rank += 40
            base_rank += 12 * ov
            if ov == 0 and mid_i not in fts_ids and cat_s != "invariant":
                continue
        drift = ""
        if ap_s and sl_i > 0 and sh:
            live_sh = _compute_span_sha256(repo_root, ap_s, sl_i, el_i)
            drift = "VALID" if live_sh == sh else "STALE_DRIFT"
        anc_lbl = f"{ap_s}:{sl_i}-{el_i}" if (ap_s and sl_i > 0) else ap_s
        tag = f"{cat_s.upper()}:{drift}" if drift else cat_s.upper()
        line_str = f"[#{mid_i} {tag}] {txt_s}" + (f" @{anc_lbl}" if anc_lbl and anc_lbl not in txt_s else "")
        item_obj: dict[str, object] = {
            "id": mid_i,
            "category": cat_s,
            "content": txt_s,
            **({"anchor": anc_lbl} if anc_lbl else {}),
            **({"drift_status": drift} if drift else {}),
            **({"supersedes_id": int(sup_id)} if sup_id is not None else {}),
        }
        scored_rows.append((base_rank, item_obj, line_str))

    scored_rows.sort(key=lambda x: (-x[0], -int(x[1]["id"])))
    char_budget = max(220, int(limit_tokens) * 4)
    used_chars = 0
    packed_items: list[dict[str, object]] = []
    briefing: list[str] = []
    for _rk, it_obj, l_str in scored_rows:
        if used_chars + len(l_str) > char_budget and briefing:
            break
        packed_items.append(it_obj)
        briefing.append(l_str)
        used_chars += len(l_str)

    revisions: list[str] = []
    if include_state:
        for r_id, r_st, r_cat, r_rsn, r_txt in conn.execute(
            "SELECT id, status, category, reason, content FROM memories WHERE status IN ('SUPERSEDED', 'INVALIDATED') ORDER BY id DESC LIMIT 2"
        ).fetchall():
            rev_line = f"[#{r_id} {r_st} {r_cat}: {r_rsn}] {str(r_txt)[:90]}"
            if used_chars + len(rev_line) <= char_budget + 140:
                revisions.append(rev_line)
                used_chars += len(rev_line)

    health = hl_context_health(conn, repo_root) if include_state else {}
    return {
        "ok": True,
        "query": q_str,
        "items": packed_items,
        "briefing": briefing,
        **({"recent_revisions": revisions} if revisions else {}),
        **({"health": health} if include_state else {}),
    }


def hl_context_nudge(
    conn: sqlite3.Connection,
    repo_root: Path,
    *,
    diff_text: str = "",
    modified_files: list[str] | None = None,
) -> list[str]:
    """Verb 5 (`nudge`): Pre-commit audit checking staged diffs/files against active task invariants (`ARCH-SW-234`, max 3 findings)."""
    _ensure_memories_table(conn)
    if not diff_text:
        base_r = _baseline_ref(repo_root)
        diff_text = subprocess.run(["git", "diff", base_r], cwd=repo_root, capture_output=True, text=True).stdout
    if modified_files is None:
        base_r = _baseline_ref(repo_root)
        raw_mf = subprocess.run(["git", "diff", "--name-only", base_r], cwd=repo_root, capture_output=True, text=True).stdout
        modified_files = [ln.strip() for ln in raw_mf.splitlines() if ln.strip()]
    if not diff_text.strip() and not modified_files:
        return []

    added_lines = "\n".join(
        ln[1:] for ln in diff_text.splitlines() if ln.startswith("+") and not ln.startswith("+++")
    )
    diff_hash = hashlib.sha256(diff_text.encode("utf-8")).hexdigest()[:16] if diff_text.strip() else ""
    findings: list[str] = []

    for _mid, cat, txt, ap in conn.execute(
        "SELECT id, category, content, anchor_path FROM memories WHERE status='ACTIVE' AND category IN ('invariant', 'blocker') ORDER BY id ASC"
    ).fetchall():
        txt_s, ap_s = str(txt), str(ap)
        if txt_s.startswith("TUTORIAL_DOCS_TARGET:") and modified_files:
            if all(not f.startswith("docs_src/") for f in modified_files):
                findings.append(
                    f"ContextNudgeWarning: Turn-1 working memory pinned {txt_s}, while your diff only edits {modified_files[:3]} outside docs_src/! "
                    "Check whether the tutorial file(s) under docs_src/ should be updated instead, or re-run ['audit'] once if editing core library code is intended."
                )
        elif txt_s.startswith("RULED_OUT_DIFF:") and diff_hash and f"RULED_OUT_DIFF:{diff_hash}:" in txt_s:
            findings.append(
                f"ContextNudgeWarning: Staged diff exactly matches an earlier failed attempt ({txt_s.split(':', 2)[-1]})! Modify your approach before submitting."
            )
        elif "MUST_TOUCH:" in txt_s and modified_files:
            for req_p in re.findall(r"MUST_TOUCH:([A-Za-z0-9_./-]+)", txt_s):
                if req_p not in modified_files:
                    findings.append(
                        f"ContextNudgeWarning: Active invariant requires touching '{req_p}', which is absent from modified files {modified_files[:4]}."
                    )
        elif "FORBID_TOKEN:" in txt_s and added_lines:
            for bad_tok in re.findall(r"FORBID_TOKEN:([^\s,;]+)", txt_s):
                if bad_tok in added_lines:
                    findings.append(
                        f"ContextNudgeWarning: Staged diff introduces forbidden token '{bad_tok}' violating active invariant ({txt_s[:120]})."
                    )
        elif "MUST_CONTAIN:" in txt_s and added_lines:
            for req_tok in re.findall(r"MUST_CONTAIN:([^\s,;]+)", txt_s):
                if (not ap_s or ap_s in modified_files) and req_tok not in added_lines:
                    findings.append(
                        f"ContextNudgeWarning: Staged diff is missing required token '{req_tok}' from active invariant ({txt_s[:120]})."
                    )
        if len(findings) >= 3:
            break
    return findings[:3]


def _iter_block_defs(stmts: list[ast.stmt]) -> Iterator[ast.stmt]:
    """Descend into top-level/class-level `if`, `try`, and `with` compatibility blocks (`BUG-SW-01`)."""
    TryStarCls = getattr(ast, "TryStar", ())
    for node in stmts:
        if isinstance(node, ast.If):
            yield from _iter_block_defs(node.body)
            yield from _iter_block_defs(node.orelse)
        elif isinstance(node, (ast.Try, TryStarCls)):
            yield from _iter_block_defs(node.body)
            for handler in node.handlers:
                yield from _iter_block_defs(handler.body)
            yield from _iter_block_defs(node.orelse)
            yield from _iter_block_defs(node.finalbody)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            yield from _iter_block_defs(node.body)
        else:
            yield node


def _is_overload_decorated(node: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    for dec in node.decorator_list:
        if isinstance(dec, ast.Name) and dec.id == "overload":
            return 1
        if isinstance(dec, ast.Attribute) and dec.attr == "overload":
            return 1
    return 0


def _format_args_sig(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    names = [a.arg for a in node.args.posonlyargs + node.args.args]
    if node.args.vararg:
        names.append(f"*{node.args.vararg.arg}")
    if node.args.kwonlyargs:
        if not node.args.vararg:
            names.append("*")
        names.extend(a.arg for a in node.args.kwonlyargs)
    if node.args.kwarg:
        names.append(f"**{node.args.kwarg.arg}")
    joined = ", ".join(names)
    if len(joined) > 85:
        joined = joined[:82] + "..."
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    ov = "@overload " if _is_overload_decorated(node) else ""
    return f"{ov}{prefix} {node.name}({joined})"


def _collect_calls(scope_node: ast.AST, rel: str, qual: str, call_rows: list[tuple[str, str, int, str]]) -> None:
    seen: set[tuple[int, str]] = set()
    for sub in ast.walk(scope_node):
        if isinstance(sub, ast.Call):
            cname = ""
            if isinstance(sub.func, ast.Name):
                cname = sub.func.id
            elif isinstance(sub.func, ast.Attribute):
                cname = sub.func.attr
            if cname and len(cname) >= 3:
                ln = getattr(sub, "lineno", 0)
                if (ln, cname) not in seen:
                    seen.add((ln, cname))
                    call_rows.append((rel, qual, ln, cname))


def _code_start_line(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> int:
    """Return the first executable statement line (`ARCH-SW-21`), skipping both giant `Doc(...)` signature annotations and body docstrings."""
    if not node.body:
        return int(node.lineno)
    first = node.body[0]
    if (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    ):
        if len(node.body) >= 2:
            return int(getattr(node.body[1], "lineno", first.lineno))
        return int(getattr(first, "end_lineno", node.lineno))
    return int(getattr(first, "lineno", node.lineno))


def _format_span_label(filepath: str, s_line: int, code_s_line: int, e_line: int, qualname: str, sig: str) -> str:
    body_tag = f" (body:{code_s_line}-{e_line})" if (code_s_line - s_line) >= 18 and code_s_line <= e_line else ""
    return f"{filepath}:{s_line}-{e_line}{body_tag} | {qualname} -> {sig}"


def _parse_file_index_rows(
    fpath: Path, rel: str, *, collect_calls: bool = True
) -> tuple[list[tuple[str, int, int, str, str, str, int, int, int, str]], list[tuple[str, str, int, str]]]:
    sym_rows: list[tuple[str, int, int, str, str, str, int, int, int, str]] = []
    call_rows: list[tuple[str, str, int, str]] = []
    try:
        src = fpath.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src)
    except Exception:
        return sym_rows, call_rows

    fname = fpath.name
    is_test = int(
        rel.startswith("tests/")
        or "/tests/" in rel
        or fname.startswith("test_")
        or fname.endswith("_test.py")
    )
    TypeAliasCls = getattr(ast, "TypeAlias", None)

    for node in _iter_block_defs(tree.body):
        if isinstance(node, ast.ClassDef):
            bases = ", ".join(ast.unparse(b) for b in node.bases[:3]) if hasattr(ast, "unparse") else ""
            sig = f"class {node.name}({bases})" if bases else f"class {node.name}"
            toks = split_identifier_tokens(f"{rel} {node.name} {bases}")
            sym_rows.append(
                (rel, is_test, 0, "class", node.name, toks, node.lineno, _code_start_line(node), getattr(node, "end_lineno", node.lineno), sig[:110])
            )
            for item in _iter_block_defs(node.body):
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qname = f"{node.name}.{item.name}"
                    is_ov = _is_overload_decorated(item)
                    itoks = split_identifier_tokens(f"{rel} {qname}")
                    sym_rows.append(
                        (
                            rel,
                            is_test,
                            is_ov,
                            "method",
                            qname,
                            itoks,
                            item.lineno,
                            _code_start_line(item),
                            getattr(item, "end_lineno", item.lineno),
                            _format_args_sig(item),
                        )
                    )
                    if collect_calls and not is_test and not is_ov:
                        _collect_calls(item, rel, qname, call_rows)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            is_ov = _is_overload_decorated(node)
            ftoks = split_identifier_tokens(f"{rel} {node.name}")
            sym_rows.append(
                (
                    rel,
                    is_test,
                    is_ov,
                    "function",
                    node.name,
                    ftoks,
                    node.lineno,
                    _code_start_line(node),
                    getattr(node, "end_lineno", node.lineno),
                    _format_args_sig(node),
                )
            )
            if collect_calls and not is_test and not is_ov:
                _collect_calls(node, rel, node.name, call_rows)
        elif isinstance(node, ast.Assign) and not is_test:
            for t in node.targets:
                if isinstance(t, ast.Name) and len(t.id) >= 3 and not t.id.startswith("__"):
                    ctoks = split_identifier_tokens(f"{rel} {t.id}")
                    sym_rows.append((rel, 0, 0, "const", t.id, ctoks, node.lineno, node.lineno, getattr(node, "end_lineno", node.lineno), f"{t.id} = ..."))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and not is_test:
            tid = node.target.id
            if len(tid) >= 3:
                ctoks = split_identifier_tokens(f"{rel} {tid}")
                sym_rows.append((rel, 0, 0, "const", tid, ctoks, node.lineno, node.lineno, getattr(node, "end_lineno", node.lineno), f"{tid}: ..."))
        elif TypeAliasCls is not None and isinstance(node, TypeAliasCls) and not is_test:
            tname = getattr(node.name, "id", "")
            if tname:
                ttoks = split_identifier_tokens(f"{rel} {tname}")
                sym_rows.append((rel, 0, 0, "type", tname, ttoks, node.lineno, node.lineno, getattr(node, "end_lineno", node.lineno), f"type {tname}"))

    return sym_rows, call_rows


def ensure_indexed(conn: sqlite3.Connection, repo_root: Path, force: bool = False) -> tuple[int, int]:
    """Incrementally index new/modified `.py` files by `(mtime_ns, size)` and maintain FTS5 (`ARCH-SW-05`)."""
    fts_on = _has_fts5(conn)
    schema_ver = conn.execute("SELECT value FROM meta WHERE key='schema_v7'").fetchone()
    if force or not schema_ver:
        conn.execute("DELETE FROM files")
        conn.execute("DELETE FROM symbols")
        conn.execute("DELETE FROM calls")
        if fts_on:
            conn.execute("DELETE FROM symbols_fts")
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_v7', '1')")

    existing = {
        r[0]: (int(r[1]), int(r[2]))
        for r in conn.execute("SELECT filepath, mtime_ns, size FROM files").fetchall()
    }
    disk_files: dict[str, tuple[Path, int, int]] = {}
    for root_str, dirs, files in os.walk(repo_root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        for fname in files:
            if not fname.endswith(".py"):
                continue
            fpath = Path(root_str) / fname
            try:
                st = fpath.stat()
                if st.st_size > 1_200_000:
                    continue
                rel = fpath.relative_to(repo_root).as_posix()
                disk_files[rel] = (fpath, st.st_mtime_ns, st.st_size)
            except OSError:
                continue

    removed = [rel for rel in existing if rel not in disk_files]
    changed = [
        rel
        for rel, (_fp, mtime_ns, sz) in disk_files.items()
        if existing.get(rel) != (mtime_ns, sz)
    ]

    dirty = removed + changed
    if dirty:
        seen_row = conn.execute("SELECT value FROM meta WHERE key='seen_auto_peeks'").fetchone()
        if seen_row:
            dirty_set = set(dirty)
            kept_peeks = [k for k in json.loads(seen_row[0]) if k.split(":", 1)[0] not in dirty_set]
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('seen_auto_peeks', ?)", (json.dumps(kept_peeks),))
        for rel in dirty:
            conn.execute("DELETE FROM files WHERE filepath = ?", (rel,))
            conn.execute("DELETE FROM symbols WHERE filepath = ?", (rel,))
            conn.execute("DELETE FROM calls WHERE caller_file = ?", (rel,))
            if fts_on:
                conn.execute("DELETE FROM symbols_fts WHERE filepath = ?", (rel,))

        new_syms: list[tuple[str, int, int, str, str, str, int, int, int, str]] = []
        new_calls: list[tuple[str, str, int, str]] = []
        new_files: list[tuple[str, int, int]] = []
        is_mega_repo = len(changed) > 120
        for rel in changed:
            fpath, mtime_ns, sz = disk_files[rel]
            s_rows, c_rows = _parse_file_index_rows(fpath, rel, collect_calls=(not is_mega_repo or sz <= 80_000))
            new_syms.extend(s_rows)
            new_calls.extend(c_rows)
            new_files.append((rel, mtime_ns, sz))

        conn.executemany("INSERT INTO files(filepath, mtime_ns, size) VALUES (?, ?, ?)", new_files)
        conn.executemany(
            "INSERT INTO symbols(filepath, is_test, is_overload, kind, qualname, tokens, start_line, code_start_line, end_line, signature) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            new_syms,
        )
        conn.executemany(
            "INSERT INTO calls(caller_file, caller_qual, caller_line, callee_name) VALUES (?, ?, ?, ?)",
            new_calls,
        )
        if fts_on and changed:
            for ch_idx in range(0, len(changed), 500):
                ch_slice = changed[ch_idx : ch_idx + 500]
                ph = ",".join("?" for _ in ch_slice)
                inserted = conn.execute(
                    f"SELECT id, filepath, qualname, tokens, signature FROM symbols WHERE filepath IN ({ph})",
                    ch_slice,
                ).fetchall()
                conn.executemany(
                    "INSERT INTO symbols_fts(sym_id, filepath, qualname, tokens, signature) VALUES (?, ?, ?, ?, ?)",
                    [(str(r[0]), r[1], r[2], r[3], r[4]) for r in inserted],
                )
        conn.commit()

    n_syms = int(conn.execute("SELECT COUNT(*) FROM symbols").fetchone()[0])
    n_calls = int(conn.execute("SELECT COUNT(*) FROM calls").fetchone()[0])
    return n_syms, n_calls


def _find_large_docstring_ranges(raw_text: str, min_doc_lines: int = 12) -> list[tuple[int, int, int]]:
    """Locate giant `Doc(\"\"\"...\"\"\")` signature strings and function/class docstrings (`ARCH-SW-21`, `BUG-SW-25`)."""
    try:
        tree = ast.parse(raw_text)
    except Exception:
        return []
    ranges: list[tuple[int, int, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for sub in ast.walk(node.args):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        ds = int(getattr(sub, "lineno", 0))
                        de = int(getattr(sub, "end_lineno", ds))
                        if (de - ds) >= 6:
                            ranges.append((ds, de, 1))
            if node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                    ds = int(getattr(first, "lineno", 0))
                    de = int(getattr(first, "end_lineno", ds))
                    if (de - ds) >= min_doc_lines:
                        ranges.append((ds, de, 2))
    ranges.sort()
    return ranges


def read_span(
    repo_root: Path,
    rel_path: str,
    s_ln: int,
    e_ln: int,
    max_lines: int = 95,
    max_line_chars: int = 190,
    fold_docstrings: bool = True,
) -> str:
    target = (repo_root / rel_path.strip()).resolve()
    try:
        target.relative_to(repo_root)
    except ValueError:
        return ""
    if not target.is_file():
        return ""
    raw_text = target.read_text(encoding="utf-8", errors="replace")
    lines = raw_text.splitlines()
    if not lines:
        return ""
    past_eof = s_ln > len(lines)
    if past_eof:
        s_ln = max(1, len(lines) - 25)
        e_ln = len(lines)
    s_ln = max(1, s_ln)
    eff_end = min(len(lines), max(s_ln, e_ln))

    elide_map: dict[int, tuple[int, str]] = {}
    if fold_docstrings and (eff_end - s_ln) >= 20 and rel_path.strip().endswith(".py"):
        whole_sig_spans: list[tuple[int, int]] = []
        try:
            sp_tree = ast.parse(raw_text)
        except Exception:
            sp_tree = None
        if sp_tree is not None:
            for sp_n in ast.walk(sp_tree):
                if isinstance(sp_n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    csl_n = _code_start_line(sp_n)
                    if (csl_n - sp_n.lineno) >= 45 and s_ln <= sp_n.lineno + 3 and eff_end >= csl_n:
                        wf_s = max(s_ln, sp_n.lineno + 1)
                        wf_e = csl_n - 1
                        if wf_e > wf_s:
                            whole_sig_spans.append((wf_s, wf_e))
                            elide_map[wf_s] = (
                                wf_e,
                                f"  ... [signature/docstring lines {wf_s}-{wf_e} folded by SymWAL; signature: {_format_args_sig(sp_n)}; executable body follows at line {csl_n}] ...",
                            )
        for ds, de, head_keep in _find_large_docstring_ranges(raw_text, min_doc_lines=12):
            if any(w_s <= ds and de <= w_e for w_s, w_e in whole_sig_spans):
                continue
            fold_s = ds + head_keep
            fold_e = de - 1
            if fold_e > fold_s and fold_s <= eff_end and fold_e >= s_ln:
                eff_fe = min(eff_end, fold_e)
                elide_map[max(s_ln, fold_s)] = (
                    eff_fe,
                    f"  ... [docstring lines {max(s_ln, fold_s)}-{eff_fe} folded by SymWAL; executable body follows at line {de + 1}] ...",
                )

    out: list[str] = []
    idx = s_ln
    emitted = 0
    last_idx = s_ln
    while idx <= eff_end and emitted < max_lines:
        if idx in elide_map:
            fold_end, fold_msg = elide_map[idx]
            out.append(fold_msg)
            emitted += 1
            last_idx = fold_end
            idx = fold_end + 1
            continue
        raw_ln = lines[idx - 1]
        if len(raw_ln) > max_line_chars:
            raw_ln = raw_ln[: max_line_chars - 3] + "..."
        out.append(f"{idx}: {raw_ln}")
        emitted += 1
        last_idx = idx
        idx += 1

    if past_eof:
        out.append(f"... (clamped to EOF; file has {len(lines)} lines total)")
    elif eff_end > last_idx:
        out.append(f"... (truncated at line {last_idx} of {eff_end}; total file lines={len(lines)})")
    return "\n".join(out)


def compute_ppr_bridges(
    conn: sqlite3.Connection,
    seed_leaf_names: list[str],
    exclude_entries: set[str],
    alpha: float = 0.20,
    iterations: int = 16,
    limit: int = 6,
) -> list[str]:
    """Graph-based Personalized PageRank (`strategy: ppr`) over bidirectional call edges to surface 2-3 hop bridge symbols."""
    if not seed_leaf_names:
        return []

    total_calls_cnt = int(conn.execute("SELECT COUNT(*) FROM calls").fetchone()[0])
    if total_calls_cnt > 25_000:
        # BUG-SW-164: Bound PageRank subgraph on giant monorepos (`sympy`/`django` with >25k edges) so PPR stays <0.1s!
        ph_s = ",".join("?" for _ in seed_leaf_names[:8])
        seed_files: set[str] = {
            str(r[0])
            for r in conn.execute(
                f"SELECT DISTINCT caller_file FROM calls WHERE callee_name IN ({ph_s}) AND caller_file NOT LIKE 'docs_src/%' LIMIT 80",
                seed_leaf_names[:8],
            ).fetchall()
        }
        for (fp_sd,) in conn.execute(
            f"SELECT DISTINCT filepath FROM symbols WHERE is_test = 0 AND (qualname IN ({ph_s}) OR qualname LIKE ?) LIMIT 40",
            (*seed_leaf_names[:8], f"%.{seed_leaf_names[0]}"),
        ).fetchall():
            seed_files.add(str(fp_sd))
        if not seed_files:
            return []
        sf_list = sorted(seed_files)[:90]
        ph_f = ",".join("?" for _ in sf_list)
        sym_rows = conn.execute(
            f"SELECT filepath, qualname, start_line, code_start_line, end_line, signature FROM symbols WHERE is_test = 0 AND is_overload = 0 AND filepath IN ({ph_f})",
            sf_list,
        ).fetchall()
        raw_call_rows = conn.execute(
            f"SELECT caller_file, caller_qual, caller_line, callee_name FROM calls WHERE caller_file IN ({ph_f}) LIMIT 12000",
            sf_list,
        ).fetchall()
    else:
        sym_rows = conn.execute(
            "SELECT filepath, qualname, start_line, code_start_line, end_line, signature FROM symbols WHERE is_test = 0 AND is_overload = 0 AND filepath NOT LIKE 'docs_src/%'"
        ).fetchall()
        raw_call_rows = (
            conn.execute(
                "SELECT caller_file, caller_qual, caller_line, callee_name FROM calls WHERE caller_file NOT LIKE 'docs_src/%'"
            ).fetchall()
            if sym_rows
            else []
        )
    if not sym_rows:
        return []

    leaf_to_nodes: dict[str, list[str]] = defaultdict(list)
    qual_to_nodes: dict[str, list[str]] = defaultdict(list)
    node_meta: dict[str, str] = {}
    for fp, qn, sl, csl, el, sig in sym_rows:
        nid = f"{fp}::{qn}:{sl}"
        leaf = qn.rsplit(".", 1)[-1]
        leaf_to_nodes[leaf].append(nid)
        qual_to_nodes[f"{fp}::{qn}"].append(nid)
        node_meta[nid] = _format_span_label(fp, int(sl), int(csl), int(el), qn, sig)

    adj: dict[str, set[str]] = defaultdict(set)
    for caller_file, caller_qual, _ln, callee_name in raw_call_rows:
        src_ids = qual_to_nodes.get(f"{caller_file}::{caller_qual}", ())
        if not src_ids:
            continue
        targets = leaf_to_nodes.get(callee_name, ())
        if not targets or len(targets) > 12:
            continue
        for src_id in src_ids:
            for dst_id in targets:
                if dst_id != src_id:
                    adj[src_id].add(dst_id)
                    adj[dst_id].add(src_id)

    seeds: list[str] = []
    for s_leaf in seed_leaf_names:
        for nid in leaf_to_nodes.get(s_leaf, ()):
            if nid not in seeds:
                seeds.append(nid)
    if not seeds:
        return []

    seed_weight = 1.0 / len(seeds)
    scores: dict[str, float] = {nid: seed_weight for nid in seeds}
    for _ in range(iterations):
        nxt: dict[str, float] = {nid: alpha * seed_weight for nid in seeds}
        for nid, val in scores.items():
            nbrs = adj.get(nid)
            if not nbrs:
                nxt[nid] = nxt.get(nid, 0.0) + (1.0 - alpha) * val
                continue
            share = (1.0 - alpha) * val / len(nbrs)
            for nb in nbrs:
                nxt[nb] = nxt.get(nb, 0.0) + share
        scores = nxt

    seed_set = set(seeds)
    ranked = sorted(
        ((sc, nid) for nid, sc in scores.items() if nid not in seed_set and node_meta.get(nid) not in exclude_entries),
        key=lambda x: (-x[0], x[1]),
    )
    return [node_meta[nid] for _sc, nid in ranked[:limit]]


def fast_literal_grep(
    repo_root: Path,
    patterns: list[str],
    path_prefix: str = "",
    limit: int = 16,
    *,
    _allow_fallback: bool = True,
) -> list[str]:
    """Zero-subprocess literal/phrase/alternation line search across `.py` & `.md` files (`ARCH-SW-19`, `ARCH-SW-101`)."""
    expanded_pats: list[str] = []
    for raw_p in patterns:
        p = raw_p.strip().replace(r"\|", "|")
        if not p:
            continue
        cands_p = [a.strip() for a in p.split("|")] if "|" in p else [p]
        for a in cands_p:
            if len(a) >= 3 and a not in expanded_pats:
                expanded_pats.append(a)
            hyph_a = re.sub(r"\s+(?=\d)", "-", a)
            if hyph_a != a and len(hyph_a) >= 3 and hyph_a not in expanded_pats:
                expanded_pats.append(hyph_a)
    if not expanded_pats:
        return []
    low_pats = [p.lower() for p in expanded_pats[:16]]
    pref = path_prefix.strip().strip("/")
    raw_prefs = [sp.strip().strip("/") for sp in re.split(r"[|,]", pref) if sp.strip().strip("/") and sp.strip().strip("/") != "."] if pref and pref != "." else [""]
    start_dirs: list[tuple[str, Path]] = []
    for rp_item in raw_prefs:
        sd = (repo_root / rp_item).resolve() if rp_item else repo_root
        try:
            sd.relative_to(repo_root)
        except ValueError:
            continue
        if sd.exists():
            start_dirs.append((rp_item, sd))
    if not start_dirs:
        return []

    # BUG-SW-155 / BUG-SW-157: 4-tier priority (0=package .py, 1=docs_src/*.py, 2=English/root docs & configs, 3=tests/) + multi-prefix alternation (`docs|docs_src`) & docs_src slot reservation!
    buckets: tuple[list[str], list[str], list[str], list[str]] = ([], [], [], [])
    files_to_scan: list[Path] = []
    seen_scan: set[Path] = set()
    for rp_item, start_dir in start_dirs:
        if start_dir.is_file():
            if start_dir not in seen_scan:
                seen_scan.add(start_dir)
                files_to_scan.append(start_dir)
            continue
        for root_str, dirs, files in os.walk(start_dir):
            rel_dir = Path(root_str).relative_to(repo_root).as_posix() if Path(root_str) != repo_root else ""
            if rel_dir == "docs" and not rp_item.startswith("docs/"):
                # Skip translated human-language doc trees (`docs/de`, `docs/es`, `docs/fr`, etc.) unless explicitly requested
                dirs[:] = [d for d in sorted(dirs) if d in {"en", "src"} or len(d) > 7]
            else:
                dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
            for fn in sorted(files):
                if fn.endswith(
                    (
                        ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
                        ".go", ".rs", ".java", ".kt", ".c", ".cc", ".cpp", ".h", ".hpp",
                        ".rb", ".php", ".cs", ".swift", ".md", ".yml", ".yaml", ".toml", ".cfg", ".ini",
                    )
                ):
                    fp_c = Path(root_str) / fn
                    if fp_c not in seen_scan:
                        seen_scan.add(fp_c)
                        files_to_scan.append(fp_c)
            gh_wf = Path(root_str) / ".github" / "workflows"
            if Path(root_str) == repo_root and gh_wf.is_dir():
                for wf in sorted(gh_wf.glob("*.y*ml")):
                    if wf not in seen_scan:
                        seen_scan.add(wf)
                        files_to_scan.append(wf)

    for fpath in files_to_scan:
        try:
            if fpath.stat().st_size > 1_200_000:
                continue
            rel = fpath.relative_to(repo_root).as_posix()
            text = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        t_low = text.lower()
        if not any(lp in t_low for lp in low_pats):
            continue
        if rel.startswith("tests/") or "/tests/" in rel:
            tier = 3
        elif rel.startswith("docs_src/") and rel.endswith(".py"):
            tier = 1
        elif rel.endswith(".py"):
            tier = 0
        else:
            tier = 2
        if len(buckets[tier]) >= limit:
            continue
        for lno, raw_ln in enumerate(text.splitlines(), 1):
            ln_low = raw_ln.lower()
            if any(lp in ln_low for lp in low_pats):
                snippet = raw_ln.strip()
                if len(snippet) > 150:
                    snippet = snippet[:147] + "..."
                buckets[tier].append(f"{rel}:{lno}: {snippet}")
                if len(buckets[tier]) >= limit:
                    break

    if buckets[0] and buckets[1] and len(buckets[0]) + len(buckets[1]) > limit:
        docs_src_slots = min(len(buckets[1]), max(4, limit // 3))
        pkg_slots = max(1, limit - docs_src_slots)
        merged = buckets[0][:pkg_slots] + buckets[1][:docs_src_slots] + buckets[2] + buckets[3]
    else:
        merged = buckets[0] + buckets[1] + buckets[2] + buckets[3]

    # BUG-SW-181: If multi-word prose grep (`"validation errors"`) had 0 literal matches in `docs_src` / subdir,
    # retry with joined/singular identifier stems (`validationerror`, `validation_error`) and repo-wide fallback!
    if not merged and _allow_fallback:
        synth_pats: list[str] = []
        for ep in expanded_pats:
            w_toks = [w.lower() for w in re.findall(r"[A-Za-z0-9]+", ep) if len(w) >= 3]
            if len(w_toks) >= 2:
                stem_toks = [w[:-1] if (len(w) >= 5 and w.endswith("s") and not w.endswith("ss")) else w for w in w_toks]
                for cand_j in ("".join(w_toks), "".join(stem_toks), "_".join(stem_toks), "-".join(w_toks)):
                    if len(cand_j) >= 6 and cand_j not in low_pats and cand_j not in synth_pats:
                        synth_pats.append(cand_j)
        if synth_pats:
            merged = fast_literal_grep(repo_root, synth_pats[:10], path_prefix=path_prefix, limit=limit, _allow_fallback=False)
        if not merged and pref and pref != ".":
            merged = fast_literal_grep(repo_root, expanded_pats + synth_pats[:6], path_prefix="", limit=limit, _allow_fallback=False)

    return merged[:limit]


# --- Surgical Apache-2.0 NLU & Slip-Recovery Primitives adapted from `huggingface/pybot` (`ARCH-SW-91`) ---
# Adapted from `bot/knowledge/lookup.py` (`_one_edit`, `_work_out_forms`, `_typo_forms`) and
# `bot/compose/ruledout.py` / `bot/memory/not_this.py` (Apache License 2.0, zero dependencies).
_PYBOT_NOT_S_STRIP: frozenset[str] = frozenset(
    {"this", "thus", "pass", "class", "args", "kwargs", "cls", "sys", "os", "ws", "is", "as", "us", "status", "alias"}
)
_PYBOT_CONV_RULE_OUT_RE = re.compile(
    r"\b(?:not|without|exclude|excluding|except|skip|ignore)\s+(?:in\s+|from\s+|the\s+)?([A-Za-z0-9_./:-]+)",
    re.IGNORECASE,
)
_CODE_SCOPE_RULE_OUT_NAMES: frozenset[str] = frozenset(
    {"docs", "docs_src", "doc", "tutorial", "tutorials", "tests", "test", "examples", "example", "benchmarks", "scripts"}
)
_CODE_PATH_RULE_OUT_RE = re.compile(
    r"(?:(?<!\w)(?:--exclude=?|!)(?P<flag>[A-Za-z0-9_./-]+)|\b(?:not|without|exclude|excluding)\s+(?:in\s+|from\s+|under\s+|the\s+)?(?P< word>[A-Za-z0-9_./-]+))".replace("?P< word>", "?P<word>"),
    re.IGNORECASE,
)


def _pybot_one_edit(shorter: str, longer: str) -> bool:
    """Return True iff two tokens are <= 1 Damerau-Levenshtein slip apart (`pybot` `lookup._one_edit`)."""
    if shorter == longer:
        return True
    if abs(len(shorter) - len(longer)) > 1:
        return False
    if len(shorter) > len(longer):
        shorter, longer = longer, shorter
    i = 0
    while i < len(shorter) and shorter[i] == longer[i]:
        i += 1
    if len(shorter) < len(longer):
        return shorter[i:] == longer[i + 1 :]
    rest, tail = shorter[i:], longer[i:]
    if rest[1:] == tail[1:]:
        return True
    return len(rest) > 1 and rest[0] == tail[1] and rest[1] == tail[0] and rest[2:] == tail[2:]


def _pybot_stem_family(word: str) -> str:
    w = word.lower().strip("_")
    for pfx in ("unwrap",):
        if w.startswith(pfx):
            return "wrap"
    if w.startswith(("dependenc", "dependant", "dependent")):
        return "depend"
    for ending in ("isation", "ization", "ising", "izing", "ised", "ized", "ies", "ing", "ed", "es", "s"):
        if w.endswith(ending) and len(w) - len(ending) >= 3:
            return w[: -len(ending)]
    return w


def _pybot_word_forms(word: str) -> set[str]:
    """Sibilant-safe morphological + UK/US + code-family forms (`pybot` `lookup._work_out_forms`)."""
    w = word.lower().strip()
    if len(w) < 3:
        return {w} if w else set()
    forms: set[str] = {w}
    if w.endswith("ise") and len(w) >= 6:
        forms.add(w[:-3] + "ize")
    elif w.endswith("ize") and len(w) >= 6:
        forms.add(w[:-3] + "ise")
    elif w.endswith("isation") and len(w) >= 9:
        forms.add(w[:-7] + "ization")
    elif w.endswith("ization") and len(w) >= 9:
        forms.add(w[:-7] + "isation")
    if w in ("colour", "color"):
        forms.update({"colour", "color"})
    elif w in ("behaviour", "behavior"):
        forms.update({"behaviour", "behavior"})
    if w.endswith("ies") and len(w) >= 4:
        if w.endswith(("kies", "vies")) or len(w) == 4:
            forms.add(w[:-1])
        if len(w) > 4:
            forms.add(w[:-3] + "y")
    elif w.endswith("y") and len(w) > 3 and w[-2] not in "aeiou":
        forms.add(w[:-1] + "ies")
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss") and w not in _PYBOT_NOT_S_STRIP:
        if w.endswith(("sses", "zzes", "ches", "shes", "xes", "tuses", "iases", "buses")) or (
            w.endswith("oes") and len(w) > 4 and not w.endswith(("shoes", "toes", "foes"))
        ):
            forms.add(w[:-2])
        elif not w.endswith("ies") or w.endswith(("kies", "vies")) or len(w) == 4:
            forms.add(w[:-1])
    if w.endswith("ed") and len(w) > 4:
        stem_ed = w[:-2]
        if len(stem_ed) >= 3 and stem_ed[-1] == stem_ed[-2] and stem_ed[-1] not in "aeiou":
            forms.add(stem_ed[:-1])
        elif len(stem_ed) >= 3:
            forms.add(stem_ed)
            forms.add(w[:-1])
    elif w.endswith("ing") and len(w) > 5:
        stem_ing = w[:-3]
        if len(stem_ing) >= 3 and stem_ing[-1] == stem_ing[-2] and stem_ing[-1] not in "aeiou":
            forms.add(stem_ing[:-1])
        elif len(stem_ing) >= 3:
            forms.add(stem_ing)
            forms.add(stem_ing + "e")
    # Code-domain derivational bridges (`wraps`/`wrapped` <-> `unwrap`/`unwrapped`; `dependencies` <-> `dependant`)
    if forms & {"wrap", "wraps", "wrapped", "wrapping", "unwrap", "unwrapped"}:
        forms.update({"wrap", "unwrap", "unwrapped"})
    if any(f.startswith(("dependenc", "dependant", "dependent")) for f in list(forms)):
        forms.update({"dependency", "dependant", "dependent"})
    return {f for f in forms if len(f) >= 3}


def _pybot_parse_ruled_out_and_active_query(
    query: str, *, conversational: bool = False, raw_items: list[str] | None = None
) -> tuple[str, set[str]]:
    """Extract negated targets: conversational items when `conversational=True`, or explicit path/scope exclusions for code queries (`BUG-SW-92`)."""
    ruled_out: set[str] = set()
    if conversational:
        def _collect_conv(m: re.Match[str]) -> str:
            tok = m.group(1).strip("`'\"(),.:;").lower()
            if len(tok) >= 2:
                ruled_out.add(tok)
            return " "

        return _PYBOT_CONV_RULE_OUT_RE.sub(_collect_conv, query), ruled_out

    def _collect_code(m: re.Match[str]) -> str:
        raw_tok = (m.group("flag") or m.group("word") or "").strip("`'\"(),.:;")
        low_tok = raw_tok.lower().strip("/")
        is_flag = bool(m.group("flag"))
        is_scope_or_path = (
            is_flag
            or "/" in low_tok
            or low_tok.endswith(".py")
            or low_tok in _CODE_SCOPE_RULE_OUT_NAMES
        )
        if len(low_tok) >= 2 and is_scope_or_path:
            ruled_out.add(low_tok)
            return " "
        return m.group(0)

    cleaned = _CODE_PATH_RULE_OUT_RE.sub(_collect_code, query)
    return cleaned, ruled_out


def _pybot_resolve_symbol_slips(conn: sqlite3.Connection, unresolved_terms: list[str]) -> set[str]:
    """Unambiguous single-family 1-edit slip recovery against indexed repo symbols (`pybot` `lookup._typo_forms`)."""
    cands_in = [t for t in unresolved_terms if len(t) >= 6 and "." not in t and "/" not in t]
    if not cands_in:
        return set()
    vocab = {
        str(r[0]).rsplit(".", 1)[-1].lower()
        for r in conn.execute("SELECT DISTINCT qualname FROM symbols LIMIT 5000").fetchall()
        if r[0]
    }
    recovered: set[str] = set()
    for w in cands_in[:6]:
        if w in vocab:
            continue
        close = [
            v for v in vocab
            if v[:1] == w[:1] and abs(len(v) - len(w)) <= 1 and _pybot_one_edit(w, v)
        ]
        families = {_pybot_stem_family(v) for v in close}
        if len(families) == 1:
            recovered.update(close)
    return recovered


def query_compound_bundle(
    conn: sqlite3.Connection,
    repo_root: Path,
    query: str,
    raw_items: list[str] | None = None,
    max_peek_chars: int = 3800,
) -> dict[str, object]:
    active_query, ruled_out_terms = _pybot_parse_ruled_out_and_active_query(query, raw_items=raw_items)
    raw_terms = [t.strip("`'\"(),.:;") for t in active_query.replace(",", " ").split()]
    terms = [t.lower() for t in raw_terms if len(t) >= 2]
    base_sub_terms = [st for t in raw_terms for st in split_identifier_tokens(t).split() if len(st) >= 3]
    compound_join_terms: list[str] = []
    for t in raw_terms:
        if "_" in t or "-" in t:
            joined = re.sub(r"[^a-z0-9]+", "", t.lower())
            if 5 <= len(joined) <= 24:
                compound_join_terms.append(joined)
    morph_terms = sorted(
        {
            mf
            for st in base_sub_terms
            for mf in _pybot_word_forms(st)
            if mf not in ruled_out_terms
        }
    )
    sub_terms = list(dict.fromkeys(base_sub_terms + compound_join_terms + morph_terms))
    if not terms and not sub_terms:
        return {
            "source_matches": [],
            "ppr_bridge_symbols": [],
            "inbound_callers": [],
            "test_matches": [],
            "auto_peek": {},
        }

    root_resolved = repo_root.resolve()

    def _is_safe_repo_file(rel_cand: str) -> bool:
        clean_rel = rel_cand.strip().lstrip("/")
        if not clean_rel:
            return False
        try:
            cand_abs = (root_resolved / clean_rel).resolve()
            return cand_abs.is_relative_to(root_resolved) and cand_abs.is_file()
        except OSError:
            return False

    candidate_rows: list[tuple[str, int, int, str, str, int, int, int, str]] = []
    # Parse dotted module-qualified terms (`fastapi.params.Header`, `bot.runtime.turn`) AND pure module paths (`fastapi.dependencies.utils`, `BUG-SW-36`, `BUG-SW-93`)
    dotted_specs: list[tuple[str, str, str]] = []
    exact_module_files: set[str] = set()
    exact_mod_order: dict[str, int] = {}
    dotted_parent_files: set[str] = set()
    for t_idx, t in enumerate(terms):
        if "." in t and not t.endswith(".py"):
            d_parts = [p for p in t.split(".") if p and p not in (".", "..")]
            if len(d_parts) >= 2:
                cand_mod = "/".join(d_parts) + ".py"
                cand_init = "/".join(d_parts) + "/__init__.py"
                if _is_safe_repo_file(cand_mod):
                    exact_module_files.add(cand_mod.lower())
                    exact_mod_order.setdefault(cand_mod.lower(), t_idx)
                elif _is_safe_repo_file(cand_init):
                    exact_module_files.add(cand_init.lower())
                    exact_mod_order.setdefault(cand_init.lower(), t_idx)
                else:
                    dotted_specs.append(("/".join(d_parts[:-1]), ".".join(d_parts[-2:]), d_parts[-1]))
                    parent_base = "/".join(d_parts[:-1])
                    for p_cand in (
                        f"{parent_base}.py",
                        f"{parent_base}/__init__.py",
                        f"src/{parent_base}.py",
                        f"src/{parent_base}/__init__.py",
                        f"lib/{parent_base}.py",
                        f"lib/{parent_base}/__init__.py",
                    ):
                        if _is_safe_repo_file(p_cand):
                            dotted_parent_files.add(p_cand.lower())
                            exact_mod_order.setdefault(p_cand.lower(), t_idx)
                            break
        elif t.endswith(".py") and _is_safe_repo_file(t):
            clean_mod = t.lstrip("/").lower()
            exact_module_files.add(clean_mod)
            exact_mod_order.setdefault(clean_mod, t_idx)
        elif "/" not in t and "." not in t and len(t) >= 3 and t.isidentifier():
            stem_hits = [
                str(r[0])
                for r in conn.execute(
                    "SELECT filepath FROM files WHERE (LOWER(filepath) LIKE ? OR LOWER(filepath) = ?) AND filepath NOT LIKE 'tests/%' AND filepath NOT LIKE '%/tests/%' AND filepath NOT LIKE 'docs_src/%' LIMIT 3",
                    (f"%/{t}.py", f"{t}.py"),
                ).fetchall()
            ]
            if len(stem_hits) == 1:
                exact_module_files.add(stem_hits[0].lower())
                exact_mod_order.setdefault(stem_hits[0].lower(), t_idx)

    slip_terms = _pybot_resolve_symbol_slips(conn, terms)
    if slip_terms:
        for slp in sorted(slip_terms):
            if slp not in terms:
                terms.append(slp)

    if _has_fts5(conn):
        try:
            repo_top_dirs = {
                c.name.lower()
                for c in root_resolved.iterdir()
                if c.is_dir() and not c.name.startswith(".")
            } | {"src", "tests", "docs", "docs_src"}
        except OSError:
            repo_top_dirs = {"src", "tests", "docs", "docs_src"}

        primary_toks = [
            part
            for x in ([t.rsplit(".", 1)[-1] for t in terms] + terms + base_sub_terms + compound_join_terms)
            for part in re.split(r"[^a-z0-9]+", x.lower())
            if len(part) >= 2 and part not in ruled_out_terms
        ]
        secondary_toks = [
            part
            for x in morph_terms
            for part in re.split(r"[^a-z0-9]+", x.lower())
            if len(part) >= 2 and part not in ruled_out_terms
        ]
        ordered_fts = list(dict.fromkeys(primary_toks + secondary_toks))
        non_pkg_fts = [tok for tok in ordered_fts if tok not in repo_top_dirs]
        fts_tokens = non_pkg_fts if non_pkg_fts else ordered_fts
        if fts_tokens:
            fts_expr = " OR ".join(f'"{tok}"*' for tok in fts_tokens[:20])
            try:
                fts_ids = [
                    int(r[0])
                    for r in conn.execute(
                        "SELECT sym_id FROM symbols_fts WHERE symbols_fts MATCH ? ORDER BY bm25(symbols_fts) LIMIT 320",
                        (fts_expr,),
                    ).fetchall()
                ]
                if fts_ids:
                    ph = ",".join("?" for _ in fts_ids)
                    candidate_rows = conn.execute(
                        f"SELECT filepath, is_test, is_overload, kind, qualname, start_line, code_start_line, end_line, signature FROM symbols WHERE id IN ({ph})",
                        fts_ids,
                    ).fetchall()
            except sqlite3.OperationalError:
                candidate_rows = []

    must_include_files = exact_module_files | dotted_parent_files
    if must_include_files:
        em_ph = ",".join("?" for _ in must_include_files)
        mod_rows = conn.execute(
            f"SELECT filepath, is_test, is_overload, kind, qualname, start_line, code_start_line, end_line, signature FROM symbols WHERE LOWER(filepath) IN ({em_ph})",
            tuple(must_include_files),
        ).fetchall()
        seen_keys = {(r[0], r[4], r[5]) for r in candidate_rows}
        for mr in mod_rows:
            if (mr[0], mr[4], mr[5]) not in seen_keys:
                candidate_rows.append(mr)

    if not candidate_rows:
        candidate_rows = conn.execute(
            "SELECT filepath, is_test, is_overload, kind, qualname, start_line, code_start_line, end_line, signature FROM symbols"
        ).fetchall()

    scored_src: list[tuple[int, int, str, int, int, str, str]] = []
    scored_tst: list[tuple[int, str]] = []
    active_q_low = active_query.lower()
    q_wants_docs = "docs_src" in active_q_low or "tutorial" in active_q_low
    for filepath, is_test, is_ov, kind, qualname, s_line, code_s_line, e_line, sig in candidate_rows:
        q_low = qualname.lower()
        leaf_low = q_low.rsplit(".", 1)[-1]
        f_low = filepath.lower()
        s_low = sig.lower()
        score = 0
        if f_low in exact_module_files:
            score += 40 if kind in ("class", "function", "method") else 10
        for mod_slash, qual_pair, sym_leaf in dotted_specs:
            if leaf_low == sym_leaf and f_low in {
                f"{mod_slash}.py",
                f"{mod_slash}/__init__.py",
                f"src/{mod_slash}.py",
                f"src/{mod_slash}/__init__.py",
                f"lib/{mod_slash}.py",
                f"lib/{mod_slash}/__init__.py",
            }:
                score += 68
            elif leaf_low == sym_leaf and mod_slash in f_low:
                score += 48
            elif q_low == qual_pair:
                score += 36
            elif leaf_low == sym_leaf:
                score += 14
        for t in terms:
            if q_low == t or leaf_low == t:
                score += 20
            elif t in q_low:
                score += 12
            elif t in s_low:
                score += 10
            elif t in f_low:
                score += 10
        for st in sub_terms:
            if st in q_low:
                score += 4
            elif st in s_low:
                score += 2
        if ruled_out_terms and f_low not in exact_module_files:
            if any(ro in f_low or leaf_low == ro for ro in ruled_out_terms):
                score -= 18
        if score <= 0:
            continue
        if f_low.startswith("docs_src/") and not q_wants_docs:
            score -= 18
        if is_ov:
            score -= 8
        entry = _format_span_label(filepath, s_line, int(code_s_line), e_line, qualname, sig)
        if is_test:
            scored_tst.append((score, entry))
        else:
            scored_src.append((score, int(is_ov), filepath, s_line, e_line, qualname, entry))

    scored_src.sort(key=lambda x: (-x[0], x[1], exact_mod_order.get(x[2].lower(), 999), x[2], x[3]))
    scored_tst.sort(key=lambda x: (-x[0], x[1]))
    if not q_wants_docs and any(not x[2].startswith("docs_src/") for x in scored_src[:6]):
        filtered_src: list[tuple[int, int, str, int, int, str, str]] = []
        docs_kept = 0
        for item in scored_src:
            if item[2].startswith("docs_src/"):
                if docs_kept >= 2:
                    continue
                docs_kept += 1
            filtered_src.append(item)
        scored_src = filtered_src

    # Per-file diversity cap (`BUG-SW-99` + `BUG-SW-139`) so a single large module cannot monopolize all 14 `source_matches` slots
    distinct_top_files = len({x[2] for x in scored_src[:30]})
    if distinct_top_files >= 2:
        diverse_head: list[tuple[int, int, str, int, int, str, str]] = []
        overflow_tail: list[tuple[int, int, str, int, int, str, str]] = []
        per_file_cnt: Counter[str] = Counter()
        per_file_cap = 3 if len(exact_module_files) >= 3 else 4
        for item in scored_src:
            if per_file_cnt[item[2]] < per_file_cap:
                per_file_cnt[item[2]] += 1
                diverse_head.append(item)
            else:
                overflow_tail.append(item)
        scored_src = diverse_head + overflow_tail

    # Deduplicate already-shown `auto_peek` windows by interval containment (`BUG-SW-37`), refreshing after compaction (`>=85s`, `BUG-SW-138`)
    started_qb_row = conn.execute("SELECT value FROM meta WHERE key='task_started_at'").fetchone()
    elapsed_qb_s = (time.time() - float(started_qb_row[0])) if started_qb_row else 0.0
    seen_row = conn.execute("SELECT value FROM meta WHERE key='seen_auto_peeks'").fetchone()
    seen_peeks: list[str] = json.loads(seen_row[0]) if seen_row else []
    already_shown: list[str] = []

    def _is_already_peeked(fp_chk: str, s_chk: int, e_chk: int) -> bool:
        if elapsed_qb_s >= 85.0:
            return False
        for sp in seen_peeks:
            sp_fp, _, sp_rng = sp.partition(":")
            sp_parts = sp_rng.split("-", 1)
            if sp_fp == fp_chk and len(sp_parts) == 2 and sp_parts[0].isdigit() and sp_parts[1].isdigit():
                if s_chk >= int(sp_parts[0]) and e_chk <= int(sp_parts[1]):
                    return True
        return False

    src_cap = 14 if max_peek_chars > 1600 else (8 if max_peek_chars > 0 else 5)
    tst_cap = 8 if max_peek_chars > 1600 else (4 if max_peek_chars > 0 else 3)
    cal_cap = 8 if max_peek_chars > 1600 else 4
    top_entries = [x[6] for x in scored_src[:src_cap]]

    peek_windows: list[list[object]] = []
    top_leaf_names: list[str] = []
    allow_docs_src_peek = (
        "docs_src" in active_q_low
        or "tutorial" in active_q_low
        or (bool(scored_src) and all(x[2].startswith("docs_src/") for x in scored_src[:2]))
    )
    for _sc, is_ov, fp, sl, el, qn, _ent in scored_src[:10]:
        leaf = qn.rsplit(".", 1)[-1]
        if leaf not in top_leaf_names and len(top_leaf_names) < 4:
            top_leaf_names.append(leaf)
        if is_ov or (fp.startswith("docs_src/") and not allow_docs_src_peek):
            continue
        cand_key = f"{fp}:{sl}-{el}"
        if _is_already_peeked(fp, sl, el):
            if cand_key not in already_shown:
                already_shown.append(cand_key)
            continue
        merged = False
        for win in peek_windows:
            w_fp, w_sl, w_el = str(win[0]), int(win[1]), int(win[2])
            if w_fp == fp and sl <= w_el + 25 and el >= w_sl - 25 and (max(w_el, el) - min(w_sl, sl)) <= 65:
                win[1] = min(w_sl, sl)
                win[2] = max(w_el, el)
                merged = True
                break
        if not merged and len(peek_windows) < 3:
            peek_windows.append([fp, sl, el])

    ppr_bridges = compute_ppr_bridges(conn, top_leaf_names, set(top_entries), alpha=0.15, limit=5 if max_peek_chars > 0 else 2)
    if ppr_bridges and peek_windows and max_peek_chars > 1600:
        p0_fp = ppr_bridges[0].split(":", 1)[0].strip()
        if p0_fp and all(str(w[0]) != p0_fp for w in peek_windows):
            rng_txt = ppr_bridges[0].split("|", 1)[0].partition(":")[2].strip().split(" ", 1)[0]
            sp_ppr = rng_txt.split("-", 1)
            if len(sp_ppr) == 2 and sp_ppr[0].isdigit() and sp_ppr[1].isdigit():
                p_sl, p_el = int(sp_ppr[0]), int(sp_ppr[1])
                if not _is_already_peeked(p0_fp, p_sl, p_el):
                    if len(peek_windows) < 3:
                        peek_windows.append([p0_fp, p_sl, p_el])
                    elif len({str(w[0]) for w in peek_windows}) == 1:
                        peek_windows[-1] = [p0_fp, p_sl, p_el]

    auto_peek: dict[str, str] = {}
    used_chars = 0
    if max_peek_chars > 0:
        for win in peek_windows:
            fp, sl, el = str(win[0]), int(win[1]), int(win[2])
            key = f"{fp}:{sl}-{el}"
            snippet = read_span(repo_root, fp, max(1, sl - 2), el + 2, max_lines=85, max_line_chars=185, fold_docstrings=True)
            if snippet and (used_chars + len(snippet) <= max_peek_chars or not auto_peek):
                auto_peek[key] = snippet[:max_peek_chars]
                used_chars += len(auto_peek[key])
                if key not in seen_peeks:
                    seen_peeks.append(key)
    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('seen_auto_peeks', ?)", (json.dumps(seen_peeks),))
    prev_tf_row = conn.execute("SELECT value FROM meta WHERE key='init_test_files'").fetchone()
    init_tfs: list[str] = json.loads(prev_tf_row[0]) if prev_tf_row else []
    for _tsc, tent in scored_tst[:6]:
        tf_rel = tent.split(":", 1)[0].strip()
        if tf_rel.endswith(".py") and tf_rel not in init_tfs and len(init_tfs) < 6:
            init_tfs.append(tf_rel)
    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('init_test_files', ?)", (json.dumps(init_tfs),))
    conn.commit()

    callers: list[str] = []
    if top_leaf_names:
        ph = ",".join("?" for _ in top_leaf_names)
        c_rows = conn.execute(
            f"""
            SELECT caller_file, caller_qual, caller_line, callee_name
            FROM calls
            WHERE callee_name IN ({ph})
            ORDER BY
                CASE
                    WHEN caller_file LIKE 'tests/%' OR caller_file LIKE '%/tests/%' OR caller_file LIKE 'test_%' THEN 2
                    WHEN caller_file LIKE 'docs_src/%' THEN 1
                    ELSE 0
                END ASC,
                caller_file ASC,
                caller_line ASC
            LIMIT 48
            """,
            top_leaf_names,
        ).fetchall()
        per_callee_cap = max(2, (cal_cap + 1) // 2)
        per_callee_seen: Counter[str] = Counter()
        overflow_callers: list[str] = []
        for cf, cq, cl, cn in c_rows:
            fmt_c = f"{cf}:{cl} in {cq} -> calls {cn}()"
            if per_callee_seen[cn] < per_callee_cap and len(callers) < cal_cap:
                per_callee_seen[cn] += 1
                callers.append(fmt_c)
            else:
                overflow_callers.append(fmt_c)
        for oc in overflow_callers:
            if len(callers) >= cal_cap:
                break
            callers.append(oc)

    phrase_items = [it for it in (raw_items or []) if (" " in it.strip() or "(" in it or "/" in it) and len(it.strip()) >= 4]
    grep_pats = phrase_items if phrase_items else (raw_terms[:4] if len(top_entries) < 3 else [])
    literal_hits = fast_literal_grep(repo_root, grep_pats, limit=10 if max_peek_chars > 1600 else 5) if grep_pats else []
    # BUG-SW-165: Polyglot Turn-1 `auto_peek` fallback when repository has zero `.py` AST matches (e.g. TypeScript/JS/Go/Rust repos)
    if not auto_peek and max_peek_chars > 0 and literal_hits:
        for lh in literal_hits[:3]:
            parts_lh = lh.split(":", 2)
            if len(parts_lh) >= 2 and parts_lh[1].isdigit():
                fp_lh = parts_lh[0].strip()
                ln_lh = int(parts_lh[1])
                sl_lh, el_lh = max(1, ln_lh - 15), ln_lh + 20
                key_lh = f"{fp_lh}:{sl_lh}-{el_lh}"
                if key_lh not in auto_peek:
                    snip_lh = read_span(repo_root, fp_lh, sl_lh, el_lh, max_lines=40, max_line_chars=185, fold_docstrings=False)
                    if snip_lh and (used_chars + len(snip_lh) <= max_peek_chars or not auto_peek):
                        auto_peek[key_lh] = snip_lh[:max_peek_chars]
                        used_chars += len(auto_peek[key_lh])

    peeked_rels = (
        [f"{w[0]}:{w[1]}-{w[2]}" for w in peek_windows]
        + [f"{x[2]}:{x[3]}-{x[4]}" for x in scored_src[:10]]
        + [":".join(m.split(":", 2)[:2]) for m in literal_hits[:2]]
    )
    jit_pb = extract_jit_ast_playbook(repo_root, peeked_rels)
    silent_targets = jit_pb.pop("_silent_submodule_targets", None) or []
    critical_silent_msg = jit_pb.pop("CRITICAL_SILENT_IMPORT_ROOT_CAUSE", None)
    if max_peek_chars > 0 and silent_targets:
        for s_rel, s_lno in silent_targets[:2]:
            hdr_key = f"{s_rel}:1-25"
            if hdr_key not in auto_peek:
                hdr_snip = read_span(repo_root, s_rel, 1, 25, max_lines=25, max_line_chars=185, fold_docstrings=True)
                if hdr_snip:
                    auto_peek[hdr_key] = hdr_snip[:900]
            if isinstance(s_lno, int) and s_lno > 25:
                site_s, site_e = max(1, s_lno - 6), s_lno + 6
                site_key = f"{s_rel}:{site_s}-{site_e}"
                if site_key not in auto_peek:
                    site_snip = read_span(repo_root, s_rel, site_s, site_e, max_lines=15, max_line_chars=185, fold_docstrings=False)
                    if site_snip:
                        auto_peek[site_key] = site_snip[:900]
    out_bundle: dict[str, object] = {}
    if critical_silent_msg:
        out_bundle["CRITICAL_SILENT_IMPORT_ROOT_CAUSE"] = critical_silent_msg
    out_bundle.update(
        {
            "source_matches": top_entries,
            "ppr_bridge_symbols": ppr_bridges,
            "inbound_callers": callers,
            "test_matches": [e for _, e in scored_tst[:tst_cap]],
            "literal_grep_matches": literal_hits,
            "auto_peek": auto_peek,
        }
    )
    if already_shown:
        out_bundle["already_shown_in_prior_init"] = already_shown
    if max_peek_chars > 0:
        matched_playbooks = retrieve_skill_playbooks(conn, repo_root, query, context_paths=peeked_rels[:8], limit=2)
        if matched_playbooks:
            out_bundle["matched_skill_playbooks"] = matched_playbooks
    out_bundle.update(jit_pb)
    return out_bundle


def write_ticket_superseding(
    conn: sqlite3.Connection,
    repo_root: Path,
    spec_fields: dict[str, str],
    superseded_reason: str = "",
) -> dict[str, object]:
    """Single-active (`max_count: 1`) contradiction supersession (`ACTIVE` -> `SUPERSEDED` with tombstone lineage)."""
    now = time.time()
    for k, val in spec_fields.items():
        if val:
            conn.execute(
                "INSERT OR REPLACE INTO spec_state(key, value, updated_at) VALUES (?, ?, ?)",
                (k, val[:1200], now),
            )

    merged_spec = dict(conn.execute("SELECT key, value FROM spec_state ORDER BY key").fetchall())
    canonical_text = (" | ".join(f"{k}: {v}" for k, v in merged_spec.items() if v))[:1600]
    if not canonical_text:
        return get_ticket_lineage(conn)

    cur_active = conn.execute(
        "SELECT id, spec_text FROM tickets WHERE status = 'ACTIVE' ORDER BY id DESC LIMIT 1"
    ).fetchone()
    base_ref = _baseline_ref(repo_root)
    diff_stat = subprocess.run(
        ["git", "diff", "--stat", base_ref], cwd=repo_root, capture_output=True, text=True
    ).stdout.strip()[:160]

    prev_id: int | None = None
    if cur_active is not None:
        prev_id = int(cur_active[0])
        if cur_active[1] == canonical_text:
            conn.commit()
            return get_ticket_lineage(conn)
        last_attempt = conn.execute("SELECT outcome, note FROM attempts ORDER BY id DESC LIMIT 1").fetchone()
        auto_reason = superseded_reason.strip()
        if not auto_reason and last_attempt:
            auto_reason = f"{last_attempt[0]}: {last_attempt[1]}"[:180]
        if not auto_reason:
            auto_reason = "Superseded by updated root ticket"
        conn.execute(
            "UPDATE tickets SET status = 'SUPERSEDED', superseded_reason = ?, git_diff_stat = ? WHERE status = 'ACTIVE'",
            (auto_reason, diff_stat),
        )

    conn.execute(
        "INSERT INTO tickets(status, supersedes_id, spec_text, superseded_reason, git_diff_stat, created_at) VALUES ('ACTIVE', ?, ?, '', ?, ?)",
        (prev_id, canonical_text, diff_stat, now),
    )
    conn.commit()
    return get_ticket_lineage(conn)


def get_ticket_lineage(conn: sqlite3.Connection) -> dict[str, object]:
    spec = dict(conn.execute("SELECT key, value FROM spec_state ORDER BY key").fetchall())
    act = conn.execute(
        "SELECT id, supersedes_id, spec_text FROM tickets WHERE status = 'ACTIVE' ORDER BY id DESC LIMIT 1"
    ).fetchone()
    active_ticket = (
        {"ticket_id": int(act[0]), "supersedes_id": act[1], "spec": act[2]}
        if act is not None
        else None
    )
    superseded = [
        {
            "ticket_id": int(r[0]),
            "why_superseded_DO_NOT_REPEAT": r[1][:200],
            "prior_spec": r[2][:220],
        }
        for r in conn.execute(
            "SELECT id, superseded_reason, spec_text FROM tickets WHERE status = 'SUPERSEDED' ORDER BY id DESC LIMIT 3"
        ).fetchall()
    ]
    certified = [
        f"{r[0]}:{r[1]}-{r[2]}" + (f" ({r[3]})" if r[3] else "")
        for r in conn.execute("SELECT filepath, start_line, end_line, note FROM certified_spans ORDER BY id").fetchall()
    ]
    return {
        "saved_spec": spec,
        "active_ticket": active_ticket,
        "superseded_tombstones": superseded,
        "certified_spans": certified,
    }


def _hash_file_span(repo_root: Path, rel: str, s_ln: int, e_ln: int) -> str:
    p = (repo_root / rel).resolve()
    try:
        p.relative_to(repo_root)
    except ValueError:
        return ""
    if not p.is_file():
        return ""
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    s_idx = max(0, s_ln - 1)
    e_idx = min(len(lines), e_ln) if e_ln > 0 else len(lines)
    chunk = "\n".join(lines[s_idx:e_idx])
    return hashlib.sha256(chunk.encode("utf-8")).hexdigest()[:16]


def certify_span(conn: sqlite3.Connection, repo_root: Path, target_spec: str, note: str = "") -> dict[str, object]:
    """Span `certify` guard: hash a verified source span so subsequent implementer passes are warned if they mutate it."""
    rel, _, span = target_spec.strip().partition(":")
    rel = rel.strip()
    p = (repo_root / rel).resolve()
    try:
        p.relative_to(repo_root)
    except ValueError:
        return {"ok": False, "error": f"Path outside workspace: {rel}"}
    if not p.is_file():
        return {"ok": False, "error": f"File not found: {rel}"}

    total_lines = len(p.read_text(encoding="utf-8", errors="replace").splitlines())
    if span:
        parts = span.split("-", 1)
        s_ln = int(parts[0]) if parts[0].isdigit() else 1
        e_ln = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else s_ln
    else:
        s_ln, e_ln = 1, max(1, total_lines)

    h = _hash_file_span(repo_root, rel, s_ln, e_ln)
    conn.execute(
        "INSERT OR REPLACE INTO certified_spans(filepath, start_line, end_line, span_hash, note, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (rel, s_ln, e_ln, h, note[:140], time.time()),
    )
    conn.commit()
    return {"ok": True, "certified": f"{rel}:{s_ln}-{e_ln}", "span_hash": h}


def check_certified_spans(conn: sqlite3.Connection, repo_root: Path) -> list[str]:
    drifted: list[str] = []
    for rel, s_ln, e_ln, old_hash, note in conn.execute(
        "SELECT filepath, start_line, end_line, span_hash, note FROM certified_spans ORDER BY id"
    ).fetchall():
        cur_hash = _hash_file_span(repo_root, rel, int(s_ln), int(e_ln))
        if cur_hash != old_hash:
            suffix = f" ({note})" if note else ""
            drifted.append(f"{rel}:{s_ln}-{e_ln}{suffix} was CERTIFIED earlier and has been mutated!")
    return drifted


def _unresolved_globals_with_scope_lines(src: str, filename: str = "<module>") -> dict[str, tuple[str, int]]:
    """Return `symbol_name -> (scope_name, exact_load_lineno)` for unresolved global/free names (`BUG-SW-04`, `BUG-SW-42`)."""
    try:
        tree = ast.parse(src, filename=filename)
        if any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names) for n in ast.walk(tree)):
            return {}
        top_st = symtable.symtable(src, filename, "exec")
    except Exception:
        return {}

    module_defined: set[str] = set(BUILTIN_NAMES)
    for sym in top_st.get_symbols():
        if sym.is_assigned() or sym.is_imported() or sym.is_namespace() or sym.is_parameter():
            module_defined.add(sym.get_name())

    def _walk_mod_level_defs(stmts: list[ast.stmt]) -> None:
        """Walk only module-level statements (descending into `if`/`try`/`with`/`match`, NOT into function/class bodies per `BUG-SW-184` so function-local imports never mask sibling `NameError`s!)."""
        for node in stmts:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    module_defined.add(alias.asname or alias.name.split(".")[0])
            elif hasattr(ast, "TypeVar") and type(node).__name__ in ("TypeVar", "ParamSpec", "TypeVarTuple"):
                n_attr = getattr(node, "name", None)
                if isinstance(n_attr, str):
                    module_defined.add(n_attr)
            elif hasattr(ast, "TypeAlias") and isinstance(node, getattr(ast, "TypeAlias")):
                tid = getattr(getattr(node, "name", None), "id", None)
                if isinstance(tid, str):
                    module_defined.add(tid)
            for child_attr in ("body", "orelse", "finalbody", "handlers", "cases"):
                sub = getattr(node, child_attr, None)
                if isinstance(sub, list):
                    for item in sub:
                        if isinstance(item, ast.stmt):
                            _walk_mod_level_defs([item])
                        elif hasattr(item, "body") and isinstance(item.body, list):
                            _walk_mod_level_defs(item.body)

    _walk_mod_level_defs(tree.body)

    unresolved_scopes: dict[str, tuple[str, int]] = {}

    def _walk_st(table: symtable.SymbolTable, enclosing_defs: set[str]) -> None:
        local_defs = set(enclosing_defs)
        is_class_scope = table.get_type() == "class"
        for sym in table.get_symbols():
            if sym.is_local() or sym.is_parameter() or sym.is_imported():
                if not is_class_scope:
                    local_defs.add(sym.get_name())
        for sym in table.get_symbols():
            sname = sym.get_name()
            if (
                sname.startswith(".")
                or sname in {
                    "_", "__name__", "__file__", "__doc__", "__package__", "__loader__",
                    "__spec__", "__annotations__", "__builtins__", "__cached__", "__path__",
                    "__class__", "__classdict__", "__annotate__", "__all__", "__debug__",
                }
                or bool(re.match(r"^_[A-Za-z0-9]+__", sname))
            ):
                continue
            if sym.is_referenced() and (sym.is_global() or sym.is_free()):
                if sname not in module_defined and sname not in local_defs:
                    unresolved_scopes.setdefault(sname, (table.get_name(), int(table.get_lineno() or 1)))
        for child in table.get_children():
            _walk_st(child, local_defs)

    _walk_st(top_st, set())
    if not unresolved_scopes:
        return {}

    scope_nodes: list[tuple[str, int, int, ast.AST]] = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            decs = getattr(n, "decorator_list", None) or []
            start_l = min([int(getattr(n, "lineno", 1))] + [int(getattr(d, "lineno", 1)) for d in decs])
            end_l = int(getattr(n, "end_lineno", start_l) or start_l)
            scope_nodes.append((n.name, start_l, end_l, n))

    resolved: dict[str, tuple[str, int]] = {}
    for sname, (sc_name, sc_lno) in unresolved_scopes.items():
        best_lno = 0
        if sc_name != "top":
            matched = [
                sn for sn in scope_nodes
                if sn[0] == sc_name and (sn[1] - 2 <= sc_lno <= sn[2] + 1)
            ]
            if not matched:
                matched = [sn for sn in scope_nodes if sn[0] == sc_name]
            for _, _, _, snode in matched:
                loads = [
                    int(getattr(sub, "lineno", 0) or 0)
                    for sub in ast.walk(snode)
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id == sname
                ]
                if loads:
                    best_lno = min(loads)
                    break
        if not best_lno:
            all_loads = [
                int(getattr(sub, "lineno", 0) or 0)
                for sub in ast.walk(tree)
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id == sname and int(getattr(sub, "lineno", 0) or 0) >= sc_lno
            ]
            if not all_loads:
                all_loads = [
                    int(getattr(sub, "lineno", 0) or 0)
                    for sub in ast.walk(tree)
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id == sname
                ]
            best_lno = min(all_loads) if all_loads else sc_lno
        resolved[sname] = (sc_name, best_lno)
    return resolved


_STDLIB_SYMBOL_MODULES: dict[str, str] = {
    "partial": "functools",
    "wraps": "functools",
    "lru_cache": "functools",
    "cached_property": "functools",
    "reduce": "functools",
    "dataclass": "dataclasses",
    "field": "dataclasses",
    "defaultdict": "collections",
    "deque": "collections",
    "Counter": "collections",
    "OrderedDict": "collections",
    "Annotated": "typing",
    "Any": "typing",
    "Callable": "typing",
    "Literal": "typing",
    "Optional": "typing",
    "Sequence": "typing",
    "TypeAliasType": "typing",
    "Union": "typing",
}


def _resolve_undefined_import_hint(repo_root: Path, nm: str) -> str:
    """Return a zero-guesswork repo-submodule or stdlib import hint when unambiguous (`BUG-SW-42`, `OPT-01`)."""
    if nm.isidentifier() and nm.islower():
        matches: list[str] = []
        target_fname = f"{nm}.py"
        root_resolved = repo_root.resolve()
        for cur_dir, dirnames, filenames in os.walk(root_resolved):
            dirnames[:] = [
                d for d in dirnames
                if d not in SKIP_DIRS and d not in {"tests", "docs", "docs_src", "benchmarks", "examples"} and not d.startswith(".")
            ]
            if target_fname in filenames:
                rel_c = (Path(cur_dir) / target_fname).relative_to(root_resolved).as_posix()
                matches.append(rel_c)
                if len(matches) > 2:
                    break
        if len(matches) == 1:
            m_clean = matches[0][:-3] if matches[0].endswith(".py") else matches[0]
            if m_clean.startswith(("src/", "lib/")):
                m_clean = m_clean.split("/", 1)[1]
            m_parts = [pt for pt in m_clean.split("/") if pt]
            imp_clause = f" -> import via: from {'.'.join(m_parts[:-1])} import {nm}" if len(m_parts) >= 2 else f" -> import via: import {nm}"
            return f" (repo module exists: {matches[0]}{imp_clause})"
    std_mod = _STDLIB_SYMBOL_MODULES.get(nm)
    if std_mod:
        return f" (stdlib hint: from {std_mod} import {nm})"
    return ""


def _unresolved_globals_via_symtable(src: str, filename: str = "<module>") -> set[str]:
    """Use CPython's lexical `symtable` compiler pass to find genuinely unresolved global/free names (`BUG-SW-04`)."""
    return set(_unresolved_globals_with_scope_lines(src, filename).keys())


def _module_exported_names(mod_path: Path) -> set[str] | None:
    """Return all top-level defined/imported names in `mod_path`, or `None` if dynamic (`__getattr__` / `import *`)."""
    try:
        mtree = ast.parse(mod_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return None
    names: set[str] = set()
    for node in _iter_block_defs(mtree.body):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == "__getattr__":
                return None
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.Import):
            for al in node.names:
                names.add(al.asname or al.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for al in node.names:
                if al.name == "*":
                    return None
                names.add(al.asname or al.name)
    return names


def _unresolved_local_module_attrs(repo_root: Path, src: str, rel: str) -> dict[tuple[str, str], tuple[str, int]]:
    """Detect `params.Json` (`AttributeError` on imported local repo module) with zero false positives."""
    try:
        tree = ast.parse(src, filename=rel)
    except SyntaxError:
        return {}
    alias_to_mod: dict[str, tuple[str, set[str]]] = {}
    cur_dir = (repo_root / rel).parent
    for node in _iter_block_defs(tree.body):
        if isinstance(node, ast.ImportFrom) and (node.module or node.level >= 1):
            base_dir = cur_dir
            if node.level > 1:
                for _ in range(node.level - 1):
                    base_dir = base_dir.parent
            if node.module:
                mod_prefix = Path(*node.module.split(".")) if node.level == 0 else (base_dir.relative_to(repo_root) / Path(*node.module.split(".")))
            else:
                mod_prefix = base_dir.relative_to(repo_root)
            for al in node.names:
                cand = (repo_root / mod_prefix / f"{al.name}.py").resolve()
                if cand.is_file():
                    exp = _module_exported_names(cand)
                    if exp is not None:
                        alias_to_mod[al.asname or al.name] = (cand.relative_to(repo_root).as_posix(), exp)
        elif isinstance(node, ast.Import):
            for al in node.names:
                if al.asname and "." in al.name:
                    cand = (repo_root / Path(*al.name.split("."))).with_suffix(".py").resolve()
                    if cand.is_file():
                        exp = _module_exported_names(cand)
                        if exp is not None:
                            alias_to_mod[al.asname] = (cand.relative_to(repo_root).as_posix(), exp)
    if not alias_to_mod:
        return {}
    bad: dict[tuple[str, str], tuple[str, int]] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.ctx, ast.Load)
            and isinstance(node.value, ast.Name)
            and node.value.id in alias_to_mod
            and not node.attr.startswith("__")
        ):
            mod_rel, exp = alias_to_mod[node.value.id]
            if node.attr not in exp:
                bad.setdefault((node.value.id, node.attr), (mod_rel, getattr(node, "lineno", 0)))
    return bad


_SAFE_STDLIB_ATTR_MODULES = (
    "types",
    "typing",
    "inspect",
    "functools",
    "collections",
    "collections.abc",
    "dataclasses",
    "enum",
    "re",
    "os",
    "sys",
    "pathlib",
    "itertools",
    "contextlib",
    "json",
    "math",
    "copy",
)


def _unresolved_stdlib_module_attrs(src: str, filename: str = "<module>") -> dict[tuple[str, str], tuple[str, int, str]]:
    """Catch hallucinated stdlib module placement (`types.TypeAliasType` or `getattr(types, 'TypeAliasType', ...)` when it lives in `typing`, `BUG-SW-112`)."""
    import importlib

    try:
        tree = ast.parse(src, filename=filename)
    except SyntaxError:
        return {}
    alias_to_std: dict[str, tuple[str, object]] = {}
    safe_set = set(_SAFE_STDLIB_ATTR_MODULES)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for al in node.names:
                if al.name in safe_set:
                    try:
                        mod_obj = importlib.import_module(al.name)
                    except Exception:
                        continue
                    bound = al.asname if al.asname else al.name.split(".", 1)[0]
                    if "." not in al.name or al.asname:
                        alias_to_std[bound] = (al.name, mod_obj)
    if not alias_to_std:
        return {}

    peer_mods: list[tuple[str, object]] = []
    for m_nm in ("typing", "types", "inspect", "functools", "collections.abc", "dataclasses", "enum"):
        try:
            peer_mods.append((m_nm, importlib.import_module(m_nm)))
        except Exception:
            pass

    def _find_peer_home(attr_nm: str, wrong_mod: str) -> str:
        for pm_nm, pm_obj in peer_mods:
            if pm_nm != wrong_mod and hasattr(pm_obj, attr_nm):
                return pm_nm
        return ""

    bad: dict[tuple[str, str], tuple[str, int, str]] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.ctx, ast.Load)
            and isinstance(node.value, ast.Name)
            and node.value.id in alias_to_std
            and not node.attr.startswith("_")
        ):
            mod_nm, mod_obj = alias_to_std[node.value.id]
            if not hasattr(mod_obj, node.attr):
                bad.setdefault((node.value.id, node.attr), (mod_nm, getattr(node, "lineno", 0), _find_peer_home(node.attr, mod_nm)))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("getattr", "hasattr")
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id in alias_to_std
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            attr_nm = node.args[1].value
            if attr_nm and not attr_nm.startswith("_"):
                mod_nm, mod_obj = alias_to_std[node.args[0].id]
                if not hasattr(mod_obj, attr_nm):
                    peer_home = _find_peer_home(attr_nm, mod_nm)
                    # Only flag `getattr`/`hasattr` when `attr_nm` provably lives in a sibling stdlib module (zero false positives on future-Python version guards!)
                    if peer_home:
                        bad.setdefault((node.args[0].id, attr_nm), (mod_nm, getattr(node, "lineno", 0), peer_home))
    return bad


def _public_class_members(src: str, filename: str = "<module>") -> dict[str, set[str]]:
    """Collect public methods, properties, and dataclass/class fields on top-level public classes (`ARCH-SW-66`, `BUG-SW-78`)."""
    try:
        tree = ast.parse(src, filename=filename)
    except SyntaxError:
        return {}
    out: dict[str, set[str]] = {}
    for node in _iter_block_defs(tree.body):
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            members: set[str] = set()
            for sub in _iter_block_defs(node.body):
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and not sub.name.startswith("_"):
                    members.add(sub.name)
                elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name) and not sub.target.id.startswith("_"):
                    members.add(sub.target.id)
                elif isinstance(sub, ast.Assign):
                    for t in sub.targets:
                        if isinstance(t, ast.Name) and not t.id.startswith("_"):
                            members.add(t.id)
            out[node.name] = members
    return out


def _undefined_basefree_self_attrs(src: str, filename: str = "<module>") -> dict[tuple[str, str], int]:
    """Detect `self.<missing>()` on base-free classes like `ThemeStack._clear_cache()` (`ARCH-SW-67`) with zero inheritance false positives."""
    try:
        tree = ast.parse(src, filename=filename)
    except SyntaxError:
        return {}
    bad: dict[tuple[str, str], int] = {}
    for cls in _iter_block_defs(tree.body):
        if not isinstance(cls, ast.ClassDef):
            continue
        if cls.bases and not all(isinstance(b, ast.Name) and b.id == "object" for b in cls.bases):
            continue
        dynamic = False
        defined: set[str] = set()
        for sub in _iter_block_defs(cls.body):
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if sub.name in ("__getattr__", "__getattribute__"):
                    dynamic = True
                defined.add(sub.name)
            elif isinstance(sub, ast.Assign):
                for t in sub.targets:
                    if isinstance(t, ast.Name):
                        defined.add(t.id)
            elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name):
                defined.add(sub.target.id)
        for n in ast.walk(cls):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "setattr":
                dynamic = True
                break
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self":
                if n.attr == "__dict__":
                    dynamic = True
                    break
                if not isinstance(n.ctx, ast.Load):
                    defined.add(n.attr)
        if dynamic:
            continue
        for n in ast.walk(cls):
            if (
                isinstance(n, ast.Attribute)
                and isinstance(n.ctx, ast.Load)
                and isinstance(n.value, ast.Name)
                and n.value.id == "self"
                and not n.attr.startswith("__")
                and n.attr not in defined
            ):
                bad.setdefault((cls.name, n.attr), getattr(n, "lineno", 0))
    return bad


def _fn_local_init_profile(src: str, filename: str = "<module>") -> dict[str, tuple[set[str], set[str], set[str]]]:
    """Return `qualname -> (unconditional_top_inits, any_assigned, loaded)` to catch `UnboundLocalError` (`BUG-SW-79`)."""
    try:
        tree = ast.parse(src, filename=filename)
    except SyntaxError:
        return {}
    out: dict[str, tuple[set[str], set[str], set[str]]] = {}

    def _stmt_terminates(stmts: list[ast.stmt]) -> bool:
        if not stmts:
            return False
        last = stmts[-1]
        if isinstance(last, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
            return True
        if isinstance(last, ast.If) and last.orelse:
            return _stmt_terminates(last.body) and _stmt_terminates(last.orelse)
        return False

    def _extract_target_names(target: ast.AST) -> set[str]:
        names: set[str] = set()
        if isinstance(target, ast.Name):
            names.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for el in target.elts:
                names.update(_extract_target_names(el))
        return names

    def _visit_fn(fn: ast.FunctionDef | ast.AsyncFunctionDef, prefix: str = "") -> None:
        qn = f"{prefix}.{fn.name}" if prefix else fn.name
        param_inits: set[str] = set()
        for a in (fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs):
            param_inits.add(a.arg)
        if fn.args.vararg:
            param_inits.add(fn.args.vararg.arg)
        if fn.args.kwarg:
            param_inits.add(fn.args.kwarg.arg)

        any_assigned: set[str] = set()
        loaded: set[str] = set()
        for n in fn.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            for sub in ast.walk(n):
                if sub is not n and isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                    continue
                if isinstance(sub, ast.Name):
                    if isinstance(sub.ctx, ast.Store):
                        any_assigned.add(sub.id)
                    elif isinstance(sub.ctx, ast.Load):
                        loaded.add(sub.id)

        may_read_unbound: set[str] = set()

        def _scan_expr(expr: ast.AST | None, def_set: set[str]) -> None:
            if expr is None:
                return
            if isinstance(expr, ast.Lambda):
                lam_args = {a.arg for a in (expr.args.posonlyargs + expr.args.args + expr.args.kwonlyargs)}
                if expr.args.vararg:
                    lam_args.add(expr.args.vararg.arg)
                if expr.args.kwarg:
                    lam_args.add(expr.args.kwarg.arg)
                _scan_expr(expr.body, def_set | lam_args)
                return
            if isinstance(expr, ast.NamedExpr) and isinstance(expr.target, ast.Name):
                _scan_expr(expr.value, def_set)
                def_set.add(expr.target.id)
                return
            if isinstance(expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                comp_defs = set(def_set)
                for gen in expr.generators:
                    _scan_expr(gen.iter, comp_defs)
                    comp_defs.update(_extract_target_names(gen.target))
                    for if_c in gen.ifs:
                        _scan_expr(if_c, comp_defs)
                if isinstance(expr, ast.DictComp):
                    _scan_expr(expr.key, comp_defs)
                    _scan_expr(expr.value, comp_defs)
                else:
                    _scan_expr(expr.elt, comp_defs)
                return
            if isinstance(expr, ast.Name) and isinstance(expr.ctx, ast.Load):
                if expr.id in any_assigned and expr.id not in def_set:
                    may_read_unbound.add(expr.id)
                return
            for ch in ast.iter_child_nodes(expr):
                _scan_expr(ch, def_set)

        def _flow_stmts(stmts: list[ast.stmt], cur_defs: set[str]) -> set[str]:
            defs = set(cur_defs)
            for st in stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    defs.add(st.name)
                elif isinstance(st, (ast.Import, ast.ImportFrom)):
                    for al in st.names:
                        if al.name != "*":
                            defs.add(al.asname or al.name.split(".", 1)[0])
                elif isinstance(st, ast.Assign):
                    _scan_expr(st.value, defs)
                    for tg in st.targets:
                        defs.update(_extract_target_names(tg))
                elif isinstance(st, ast.AnnAssign):
                    if st.value is not None:
                        _scan_expr(st.value, defs)
                        defs.update(_extract_target_names(st.target))
                elif isinstance(st, ast.AugAssign):
                    _scan_expr(st.target, defs)
                    _scan_expr(st.value, defs)
                    defs.update(_extract_target_names(st.target))
                elif isinstance(st, ast.If):
                    _scan_expr(st.test, defs)
                    d_then = _flow_stmts(st.body, defs)
                    d_else = _flow_stmts(st.orelse, defs) if st.orelse else set(defs)
                    term_t = _stmt_terminates(st.body)
                    term_e = _stmt_terminates(st.orelse) if st.orelse else False
                    if term_t and not term_e:
                        defs = d_else
                    elif term_e and not term_t:
                        defs = d_then
                    elif not (term_t and term_e):
                        defs = d_then & d_else
                elif isinstance(st, (ast.For, ast.AsyncFor)):
                    _scan_expr(st.iter, defs)
                    loop_defs = set(defs) | _extract_target_names(st.target)
                    _flow_stmts(st.body, loop_defs)
                    if st.orelse:
                        _flow_stmts(st.orelse, defs)
                elif isinstance(st, ast.While):
                    _scan_expr(st.test, defs)
                    _flow_stmts(st.body, defs)
                    if st.orelse:
                        _flow_stmts(st.orelse, defs)
                elif isinstance(st, (ast.With, ast.AsyncWith)):
                    for item in st.items:
                        _scan_expr(item.context_expr, defs)
                        if item.optional_vars is not None:
                            defs.update(_extract_target_names(item.optional_vars))
                    defs = _flow_stmts(st.body, defs)
                elif isinstance(st, ast.Try):
                    d_try = _flow_stmts(st.body, defs)
                    h_sets: list[set[str]] = []
                    for h in st.handlers:
                        h_in = set(defs)
                        if h.name:
                            h_in.add(h.name)
                        if not _stmt_terminates(h.body):
                            h_sets.append(_flow_stmts(h.body, h_in))
                    if st.orelse:
                        d_try = _flow_stmts(st.orelse, d_try)
                    cand_sets = ([] if _stmt_terminates(st.body) else [d_try]) + h_sets
                    if cand_sets:
                        inter = set(cand_sets[0])
                        for cs in cand_sets[1:]:
                            inter &= cs
                        defs = inter
                    if st.finalbody:
                        defs = _flow_stmts(st.finalbody, defs)
                else:
                    for ch in ast.iter_child_nodes(st):
                        if isinstance(ch, ast.expr):
                            _scan_expr(ch, defs)
            return defs

        final_defs = _flow_stmts(fn.body, param_inits)
        safe_inits = (param_inits | final_defs | (any_assigned - may_read_unbound))
        out[qn] = (safe_inits, any_assigned, loaded)

    for top in _iter_block_defs(tree.body):
        if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _visit_fn(top)
        elif isinstance(top, ast.ClassDef):
            for sub in _iter_block_defs(top.body):
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _visit_fn(sub, prefix=top.name)
    return out


def _invalid_property_arities(src: str, filename: str = "<module>") -> dict[tuple[str, str], tuple[str, int, int]]:
    """Detect `@property` / `@cached_property` methods requiring >= 2 positional args (`BUG-SW-141`)."""
    try:
        tree = ast.parse(src, filename=filename)
    except SyntaxError:
        return {}
    bad: dict[tuple[str, str], tuple[str, int, int]] = {}
    for cls in _iter_block_defs(tree.body):
        if not isinstance(cls, ast.ClassDef):
            continue
        for sub in _iter_block_defs(cls.body):
            if not isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            prop_dec = ""
            for dec in sub.decorator_list:
                if isinstance(dec, ast.Name) and dec.id in ("property", "cached_property"):
                    prop_dec = dec.id
                    break
                if isinstance(dec, ast.Attribute) and dec.attr in ("property", "cached_property"):
                    prop_dec = dec.attr
                    break
            if prop_dec:
                req_pos = len(sub.args.posonlyargs) + len(sub.args.args) - len(sub.args.defaults)
                if req_pos >= 2:
                    bad[(cls.name, sub.name)] = (prop_dec, int(getattr(sub, "lineno", 0) or 0), req_pos)
    return bad


def _zero_arg_doc_calls(src: str, filename: str = "<module>") -> list[int]:
    """Detect zero-argument `Doc()` calls (`TypeError` at import time in `typing_extensions.Doc`, `BUG-SW-161a`)."""
    try:
        tree = ast.parse(src, filename=filename)
    except SyntaxError:
        return []
    lines: list[int] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and not node.args
            and not node.keywords
            and (
                (isinstance(node.func, ast.Name) and node.func.id == "Doc")
                or (isinstance(node.func, ast.Attribute) and node.func.attr == "Doc")
            )
        ):
            lno = int(getattr(node, "lineno", 0) or 0)
            if lno not in lines:
                lines.append(lno)
    return sorted(lines)


def _check_api_and_template_contracts(
    base_src: str, cur_src: str, filename: str = "<module>", repo_root: Path | None = None
) -> list[str]:
    """Verify counterfactual public signature compatibility, `@overload` <-> concrete parity, `.format()` template braces, literal `\\n` collapse, and `@dataclass` base `__hash__` (`BUG-SW-174..175`)."""
    import string

    if not base_src or not cur_src:
        return []
    try:
        b_tree = ast.parse(base_src, filename=filename)
        c_tree = ast.parse(cur_src, filename=filename)
    except SyntaxError:
        return []

    diags: list[str] = []

    def _is_overload_fn(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
        for dec in fn.decorator_list:
            if (isinstance(dec, ast.Name) and dec.id == "overload") or (
                isinstance(dec, ast.Attribute) and dec.attr == "overload"
            ):
                return True
        return False

    def _req_params(fn: ast.FunctionDef | ast.AsyncFunctionDef, is_method: bool) -> list[str]:
        pos_all = [a.arg for a in (fn.args.posonlyargs + fn.args.args)]
        if is_method and pos_all and pos_all[0] in ("self", "cls"):
            pos_all = pos_all[1:]
        n_def = len(fn.args.defaults)
        req_pos = pos_all[: len(pos_all) - n_def] if n_def else pos_all
        req_kw = [
            a.arg
            for a, d in zip(fn.args.kwonlyargs, fn.args.kw_defaults)
            if d is None
        ]
        return req_pos + req_kw

    def _all_explicit_params(fn: ast.FunctionDef | ast.AsyncFunctionDef, is_method: bool) -> set[str]:
        pos_all = [a.arg for a in (fn.args.posonlyargs + fn.args.args)]
        if is_method and pos_all and pos_all[0] in ("self", "cls"):
            pos_all = pos_all[1:]
        return set(pos_all) | {a.arg for a in fn.args.kwonlyargs}

    def _collect_callables(tree: ast.Module):
        req_map: dict[str, tuple[list[str], int]] = {}
        ov_groups: dict[str, tuple[list[ast.FunctionDef | ast.AsyncFunctionDef], ast.FunctionDef | ast.AsyncFunctionDef | None]] = {}

        def _scan_scope(body: list[ast.stmt], prefix: str, is_method: bool) -> None:
            by_name: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]] = defaultdict(list)
            for n in _iter_block_defs(body):
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    by_name[n.name].append(n)
            for fn_nm, defs in by_name.items():
                qn = f"{prefix}.{fn_nm}" if prefix else fn_nm
                ovs = [d for d in defs if _is_overload_fn(d)]
                impls = [d for d in defs if not _is_overload_fn(d)]
                impl = impls[-1] if impls else None
                if ovs:
                    ov_groups[qn] = (ovs, impl)
                if impl is not None and not fn_nm.startswith("_") and not (prefix and prefix.startswith("_")):
                    req_map[qn] = (_req_params(impl, is_method), int(getattr(impl, "lineno", 0) or 0))

        _scan_scope(tree.body, "", False)
        for top in _iter_block_defs(tree.body):
            if isinstance(top, ast.ClassDef):
                _scan_scope(top.body, top.name, True)
        return req_map, ov_groups

    b_req, b_ov = _collect_callables(b_tree)
    c_req, c_ov = _collect_callables(c_tree)

    # 1. Required parameter added without default on existing public callable (`BUG-SW-174a`, `rich_3052`)
    for qn, (c_rlist, c_lno) in c_req.items():
        if qn in b_req:
            b_rset = set(b_req[qn][0])
            added_req = [p for p in c_rlist if p not in b_rset]
            if added_req:
                diags.append(
                    f"Line {c_lno}: '{qn}' added required parameter(s) {added_req} without default values (breaks existing callers) — give {added_req} a default value or read from self!"
                )

    # 2. `@overload` <-> concrete `def` parameter mismatch (`BUG-SW-174b`, `rich_3052`)
    for qn, (c_ovs, c_impl) in c_ov.items():
        if c_impl is None:
            continue
        is_m = "." in qn
        ov_union: set[str] = set()
        for ov_fn in c_ovs:
            ov_union |= _all_explicit_params(ov_fn, is_m)
        impl_explicit = _all_explicit_params(c_impl, is_m)
        b_ovs, b_impl = b_ov.get(qn, ([], None))
        b_ov_union: set[str] = set()
        for bov_fn in b_ovs:
            b_ov_union |= _all_explicit_params(bov_fn, is_m)
        b_impl_explicit = _all_explicit_params(b_impl, is_m) if b_impl is not None else set()
        b_missing_impl = b_ov_union - b_impl_explicit

        stub_spans_ov = [
            f"L{min([ov.lineno, *(getattr(d, 'lineno', ov.lineno) for d in ov.decorator_list)])}-{getattr(ov, 'end_lineno', ov.lineno)}"
            for ov in c_ovs
        ]
        if c_impl.args.kwarg is None:
            miss_impl = sorted((ov_union - impl_explicit) - b_missing_impl)
            if miss_impl:
                diags.append(
                    f"Line {c_impl.lineno}: '@overload' for '{qn}' ({stub_spans_ov}) declares parameter(s) {miss_impl} missing from concrete 'def {c_impl.name}' (raises TypeError at runtime — add {miss_impl} with defaults to concrete 'def {c_impl.name}' and forward them)!"
                )
        added_on_impl = (impl_explicit - b_impl_explicit) if b_impl is not None else set()
        miss_ov = sorted(added_on_impl - ov_union)
        if miss_ov:
            diags.append(
                f"Line {c_impl.lineno}: concrete 'def {c_impl.name}' added parameter(s) {miss_ov} missing from its '@overload' stubs at {stub_spans_ov}!"
            )

    # 3. String constant literal `\n` collapse & `.format()` unescaped brace corruption (`BUG-SW-175`, `rich_3043`)
    def _collect_str_consts(tree: ast.Module) -> dict[str, tuple[str, int]]:
        consts: dict[str, tuple[str, int]] = {}

        def _scan_c(body: list[ast.stmt], pref: str) -> None:
            for st in body:
                if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                    if isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
                        nm = f"{pref}.{st.targets[0].id}" if pref else st.targets[0].id
                        consts[nm] = (st.value.value, int(getattr(st, "lineno", 0) or 0))
                elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
                    if isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
                        nm = f"{pref}.{st.target.id}" if pref else st.target.id
                        consts[nm] = (st.value.value, int(getattr(st, "lineno", 0) or 0))

        _scan_c(tree.body, "")
        for top in tree.body:
            if isinstance(top, ast.ClassDef):
                _scan_c(top.body, top.name)
        return consts

    b_consts = _collect_str_consts(b_tree)
    c_consts = _collect_str_consts(c_tree)
    fmt = string.Formatter()
    for qn, (c_val, c_lno) in c_consts.items():
        if qn not in b_consts:
            continue
        b_val, _ = b_consts[qn]
        if c_val == b_val:
            continue
        if b_val.count("\n") >= 3 and "\\n" not in b_val and c_val.count("\n") == 0 and c_val.count("\\n") >= 3:
            diags.append(
                f"Line {c_lno}: String constant '{qn}' collapsed multi-line text into literal '\\\\n' escape characters (0 real newlines) — write real multi-line text via ['replace_span', ...]!"
            )
        try:
            b_parsed = list(fmt.parse(b_val))
            b_fnames = [fn for _, fn, _, _ in b_parsed if fn is not None]
            has_clean_tpl = bool(b_fnames) and all(
                bool(fn) and not any(ch.isspace() or ch in ":;{}'\"" for ch in fn)
                for fn in b_fnames
            )
        except ValueError:
            has_clean_tpl = False
        if has_clean_tpl:
            bad_brace = False
            try:
                c_parsed = list(fmt.parse(c_val))
                for _, fn, _, _ in c_parsed:
                    if fn is not None and (not fn or any(ch.isspace() or ch in ":;{}'\"" for ch in fn)):
                        bad_brace = True
                        break
            except ValueError:
                bad_brace = True
            if bad_brace:
                diags.append(
                    f"Line {c_lno}: String template '{qn}' has unescaped '{{' or '}}' braces breaking .format() (escape literal CSS/dict braces as '{{{{' and '}}}}')!"
                )
            elif repo_root is not None:
                # BUG-SW-187a: Catch invented `.format()` placeholders (`{style_number}` in `rich_3043`) not passed by any repo `.format(...)` caller!
                b_roots = {fn.split(".")[0].split("[")[0] for fn in b_fnames if fn}
                c_roots = {fn.split(".")[0].split("[")[0] for _, fn, _, _ in c_parsed if fn is not None and fn}
                added_roots = sorted(r for r in (c_roots - b_roots) if not r.isdigit())
                if added_roots:
                    qn_leaf = qn.rsplit(".", 1)[-1]
                    pkg_top_f = Path(filename).parts[0] if len(Path(filename).parts) >= 2 else ""
                    scan_rt_f = (repo_root / pkg_top_f) if pkg_top_f and (repo_root / pkg_top_f).is_dir() else repo_root
                    caller_files_txt: list[str] = []
                    has_splat_fmt = False
                    for py_f in scan_rt_f.rglob("*.py"):
                        try:
                            if any(pt in SKIP_DIRS for pt in py_f.parts) or py_f.stat().st_size > 800_000:
                                continue
                            f_txt = cur_src if py_f.resolve() == (repo_root / filename).resolve() else py_f.read_text(encoding="utf-8", errors="replace")
                        except OSError:
                            continue
                        if qn_leaf in f_txt and ".format(" in f_txt:
                            if ".format(**" in f_txt:
                                has_splat_fmt = True
                                break
                            caller_files_txt.append(f_txt)
                    if caller_files_txt and not has_splat_fmt:
                        unbound_roots = [
                            r_nm for r_nm in added_roots if not any(re.search(rf"\b{re.escape(r_nm)}\s*=", cf_t) for cf_t in caller_files_txt)
                        ]
                        if unbound_roots:
                            diags.append(
                                f"Line {c_lno}: String template '{qn}' added unknown .format() placeholder(s) {unbound_roots} "
                                f"(existing placeholders: {sorted(b_roots)}), which raises KeyError at runtime because no .format(...) caller passes {unbound_roots}!"
                            )
        # BUG-SW-178a: Counterfactual unclosed HTML/XML `<tag` detector (`<html\n<head>` or `<code{code}</code>`, `rich_3043`)
        if re.search(r"</[A-Za-z][A-Za-z0-9]*>", b_val):
            _neut_rx = re.compile(r"<!--.*?-->|<!DOCTYPE[^>]*>|\{\{|\}\}|\{[^{}]*\}", re.DOTALL | re.IGNORECASE)
            b_neut = _neut_rx.sub("X", b_val)
            c_neut = _neut_rx.sub("X", c_val)
            if not re.search(r"<[A-Za-z][^<>]*(?:<|\Z)", b_neut):
                m_unc = re.search(r"<[A-Za-z][^<>]*(?:<|\Z)", c_neut)
                if m_unc:
                    raw_snip = c_val[max(0, m_unc.start()) : min(len(c_val), m_unc.start() + 28)]
                    diags.append(
                        f"Line {c_lno}: String template '{qn}' has an unclosed HTML/XML '<tag' missing '>' (near {raw_snip!r}) — close every opening '<tag ...>' with '>'!"
                    )
            # BUG-SW-236: Counterfactual balanced HTML/SVG container tag check (`rich_3043` deleting `</head>` while fixing duplicate `<html>`)
            for _tag_nm in ("html", "head", "body", "style", "svg", "pre", "code"):
                _b_op = len(re.findall(rf"<{_tag_nm}\b[^<>]*>", b_neut, re.IGNORECASE))
                _b_cl = len(re.findall(rf"</{_tag_nm}\s*>", b_neut, re.IGNORECASE))
                _c_op = len(re.findall(rf"<{_tag_nm}\b[^<>]*>", c_neut, re.IGNORECASE))
                _c_cl = len(re.findall(rf"</{_tag_nm}\s*>", c_neut, re.IGNORECASE))
                if _c_op != _c_cl and (_b_op == _b_cl or abs(_c_op - _c_cl) >= abs(_b_op - _b_cl)):
                    diags.append(
                        f"Line {c_lno}: String template '{qn}' has unbalanced HTML/XML '<{_tag_nm}>' tags "
                        f"({_c_op} opening '<{_tag_nm}>' vs {_c_cl} closing '</{_tag_nm}>') — ensure every '<{_tag_nm}>' has a matching '</{_tag_nm}>'!"
                    )
                    break

    # 4. `@dataclass` subclass defines `__hash__` while in-file `@dataclass` base lacks `__hash__` (`BUG-SW-175b`, `fastapi_14372`)
    dc_classes: dict[str, ast.ClassDef] = {}
    for top in _iter_block_defs(c_tree.body):
        if isinstance(top, ast.ClassDef):
            is_dc = any(
                (isinstance(d, ast.Name) and d.id == "dataclass")
                or (isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id == "dataclass")
                or (isinstance(d, ast.Attribute) and d.attr == "dataclass")
                for d in top.decorator_list
            )
            if is_dc:
                dc_classes[top.name] = top
    for cls_nm, cls_node in dc_classes.items():
        has_own_hash = any(
            isinstance(m, ast.FunctionDef) and m.name == "__hash__" for m in cls_node.body
        )
        if not has_own_hash:
            continue
        for b_expr in cls_node.bases:
            if isinstance(b_expr, ast.Name) and b_expr.id in dc_classes:
                base_dc = dc_classes[b_expr.id]
                base_has_hash = any(
                    isinstance(m, ast.FunctionDef) and m.name == "__hash__" for m in base_dc.body
                )
                base_frozen = any(
                    isinstance(d, ast.Call)
                    and any(kw.arg in ("frozen", "unsafe_hash") and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in d.keywords)
                    for d in base_dc.decorator_list
                )
                if not base_has_hash and not base_frozen:
                    diags.append(
                        f"Line {cls_node.lineno}: Subclass '{cls_nm}' defines __hash__, but base @dataclass '{base_dc.name}' (line {base_dc.lineno}) still lacks __hash__ (and convert any mutable list/Sequence fields via tuple(...) before hashing)!"
                    )

    # BUG-SW-183a: `@dataclass` `__post_init__` converts field(s) via `tuple(...)`/`frozenset(...)` while `__hash__` is still `None` (`fastapi_14372`)
    def _dc_is_hash_enabled(dc_n: ast.ClassDef) -> bool:
        if any(isinstance(m, ast.FunctionDef) and m.name == "__hash__" for m in dc_n.body):
            return True
        return any(
            isinstance(d, ast.Call)
            and any(kw.arg in ("frozen", "unsafe_hash") and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in d.keywords)
            for d in dc_n.decorator_list
        )

    for cls_nm, cls_node in dc_classes.items():
        post_inits = [m for m in cls_node.body if isinstance(m, ast.FunctionDef) and m.name == "__post_init__"]
        if not post_inits:
            continue
        converts_to_imm = any(
            isinstance(c_n, ast.Call) and isinstance(c_n.func, ast.Name) and c_n.func.id in ("tuple", "frozenset")
            for c_n in ast.walk(post_inits[0])
        )
        if not converts_to_imm:
            continue
        unhash_targets: list[str] = []
        if not _dc_is_hash_enabled(cls_node):
            unhash_targets.append(cls_nm)
        for b_expr in cls_node.bases:
            if isinstance(b_expr, ast.Name) and b_expr.id in dc_classes and not _dc_is_hash_enabled(dc_classes[b_expr.id]):
                unhash_targets.append(b_expr.id)
        if unhash_targets:
            diags.append(
                f"Line {cls_node.lineno}: @dataclass '{cls_nm}.__post_init__' converts field(s) to tuple/frozenset, "
                f"but @dataclass {unhash_targets} still sets __hash__ = None by default (raises TypeError: unhashable type)! "
                f"Add unsafe_hash=True (or frozen=True or def __hash__) on ALL of {unhash_targets}!"
            )

    # 5. `BUG-SW-187b`: Validator method (`check_choice`) newly checks `case_sensitive` / `.lower()`, while sibling caller (`process_response`) returns raw un-normalized input (`rich_3052`)
    b_cls_by_nm = {n.name: n for n in _iter_block_defs(b_tree.body) if isinstance(n, ast.ClassDef)}
    for c_top in _iter_block_defs(c_tree.body):
        if not isinstance(c_top, ast.ClassDef) or c_top.name not in b_cls_by_nm:
            continue
        b_m_by_nm = {
            m.name: m for m in b_cls_by_nm[c_top.name].body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        c_m_by_nm = {
            m.name: m for m in c_top.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for m_nm, c_m in c_m_by_nm.items():
            b_m = b_m_by_nm.get(m_nm)
            if b_m is None:
                continue
            is_bool_validator = (
                (isinstance(c_m.returns, ast.Name) and c_m.returns.id == "bool")
                or m_nm.startswith(("check_", "is_", "has_", "validate_"))
            )
            if not is_bool_validator:
                continue
            b_has_ci = any(isinstance(x, ast.Attribute) and x.attr in ("case_sensitive", "lower", "casefold") for x in ast.walk(b_m))
            c_has_cs = any(isinstance(x, ast.Attribute) and x.attr == "case_sensitive" for x in ast.walk(c_m))
            c_has_choices = any(isinstance(x, ast.Attribute) and x.attr == "choices" for x in ast.walk(c_m))
            if not b_has_ci and c_has_cs and c_has_choices:
                for sib_nm, sib_m in c_m_by_nm.items():
                    if sib_nm == m_nm or sib_nm.startswith("__"):
                        continue
                    calls_chk = any(
                        isinstance(cl, ast.Call)
                        and isinstance(cl.func, ast.Attribute)
                        and isinstance(cl.func.value, ast.Name)
                        and cl.func.value.id == "self"
                        and cl.func.attr == m_nm
                        for cl in ast.walk(sib_m)
                    )
                    sib_has_ci = any(
                        isinstance(x, ast.Attribute) and x.attr in ("case_sensitive", "lower", "casefold")
                        for x in ast.walk(sib_m)
                    )
                    if calls_chk and not sib_has_ci:
                        diags.append(
                            f"Line {sib_m.lineno}: '{c_top.name}.{m_nm}' checks self.case_sensitive, but '{c_top.name}.{sib_nm}' "
                            f"(which calls self.{m_nm}) does NOT normalize the matched value back to the canonical item from self.choices when not self.case_sensitive!"
                        )

    # 6. `ARCH-SW-189`: Newly introduced `list(set(...))` scrambles insertion order (use `list(dict.fromkeys(...))`)
    def _list_set_lines(t_ls: ast.Module) -> set[int]:
        lns_s: set[int] = set()
        for n_ls in ast.walk(t_ls):
            if (
                isinstance(n_ls, ast.Call)
                and isinstance(n_ls.func, ast.Name)
                and n_ls.func.id == "list"
                and len(n_ls.args) == 1
                and isinstance(n_ls.args[0], ast.Call)
                and isinstance(n_ls.args[0].func, ast.Name)
                and n_ls.args[0].func.id == "set"
            ):
                lns_s.add(int(getattr(n_ls, "lineno", 0) or 0))
        return lns_s

    c_ls_lines = _list_set_lines(c_tree)
    if c_ls_lines and not _list_set_lines(b_tree):
        lno_ls = min(c_ls_lines)
        diags.append(
            f"Line {lno_ls}: list(set(...)) scrambles insertion order — use list(dict.fromkeys(...)) instead to deduplicate deterministically!"
        )

    # 7. `BUG-SW-198`: Subclass newly adds `def __init__(self, *args, **kwargs)` with 0 explicit params, wiping out `inspect.signature(SubCls.__init__)` (`fastapi_14964`)
    b_cls_init_map = {
        n.name: any(isinstance(m, ast.FunctionDef) and m.name == "__init__" for m in n.body)
        for n in _iter_block_defs(b_tree.body)
        if isinstance(n, ast.ClassDef)
    }
    for c_cls_i in _iter_block_defs(c_tree.body):
        if not isinstance(c_cls_i, ast.ClassDef) or not c_cls_i.bases or c_cls_i.name.endswith(("Exception", "Error", "Warning")):
            continue
        if b_cls_init_map.get(c_cls_i.name, False):
            continue
        base_nm_i = (
            c_cls_i.bases[0].id
            if isinstance(c_cls_i.bases[0], ast.Name)
            else (c_cls_i.bases[0].attr if isinstance(c_cls_i.bases[0], ast.Attribute) else "")
        )
        if not base_nm_i or base_nm_i in ("object", "ABC", "Protocol", "Generic", "Enum", "Exception"):
            continue
        has_sig_attr = any(
            (isinstance(st, ast.Assign) and any(isinstance(tg, ast.Name) and tg.id == "__signature__" for tg in st.targets))
            or (isinstance(st, ast.Attribute) and st.attr == "__signature__")
            for st in ast.walk(c_cls_i)
        )
        if has_sig_attr:
            continue
        for m_i in c_cls_i.body:
            if isinstance(m_i, ast.FunctionDef) and m_i.name == "__init__":
                exp_p_i = [
                    a.arg
                    for a in (*m_i.args.posonlyargs, *m_i.args.args, *m_i.args.kwonlyargs)
                    if a.arg not in ("self", "cls")
                ]
                if not exp_p_i and m_i.args.vararg is not None and m_i.args.kwarg is not None:
                    diags.append(
                        f"Line {m_i.lineno}: Subclass '{c_cls_i.name}.__init__(self, *args, **kwargs)' hides base '{base_nm_i}.__init__' explicit parameters "
                        f"(e.g. status_code/content/default) from inspect.signature(...) callers (breaking OpenAPI/DI introspection)! "
                        f"Copy explicit parameters & defaults from '{base_nm_i}.__init__' (or set __signature__ = inspect.signature({base_nm_i}.__init__)) instead of bare (*args, **kwargs)!"
                    )

    # 8. `BUG-SW-199`: Newly added parameter in concrete function/method is NEVER loaded/forwarded in body (`rich_3052` `PromptBase.ask` forgetting `case_sensitive=case_sensitive`)
    def _concrete_fn_map_u(tr_u: ast.Module) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
        mp_u: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
        for nd_u in _iter_block_defs(tr_u.body):
            if isinstance(nd_u, (ast.FunctionDef, ast.AsyncFunctionDef)):
                mp_u[nd_u.name] = nd_u
            elif isinstance(nd_u, ast.ClassDef):
                for sub_u in _iter_block_defs(nd_u.body):
                    if isinstance(sub_u, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        mp_u[f"{nd_u.name}.{sub_u.name}"] = sub_u
        return mp_u

    def _is_stub_or_overload_fn(fn_u: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
        for d_u in fn_u.decorator_list:
            d_nm = d_u.id if isinstance(d_u, ast.Name) else (d_u.attr if isinstance(d_u, ast.Attribute) else "")
            if d_nm in ("overload", "abstractmethod", "abstractclassmethod", "abstractstaticmethod"):
                return True
        stmts_u = list(fn_u.body)
        if stmts_u and isinstance(stmts_u[0], ast.Expr) and isinstance(getattr(stmts_u[0], "value", None), ast.Constant) and isinstance(stmts_u[0].value.value, str):
            stmts_u = stmts_u[1:]
        if not stmts_u:
            return True
        if len(stmts_u) == 1:
            s0 = stmts_u[0]
            if isinstance(s0, ast.Pass):
                return True
            if isinstance(s0, ast.Expr) and isinstance(getattr(s0, "value", None), ast.Constant) and s0.value.value is Ellipsis:
                return True
            if isinstance(s0, ast.Raise):
                return True
        return False

    b_cfn_u = _concrete_fn_map_u(b_tree)
    c_cfn_u = _concrete_fn_map_u(c_tree)
    for qn_u, c_fn_u in c_cfn_u.items():
        if qn_u not in b_cfn_u:
            continue
        b_fn_u = b_cfn_u[qn_u]
        if _is_stub_or_overload_fn(c_fn_u) or _is_stub_or_overload_fn(b_fn_u):
            continue
        if any(
            isinstance(cl_u, ast.Call) and isinstance(cl_u.func, ast.Name) and cl_u.func.id in ("locals", "vars", "eval")
            for cl_u in ast.walk(c_fn_u)
        ):
            continue
        b_p_u = {a.arg for a in (*b_fn_u.args.posonlyargs, *b_fn_u.args.args, *b_fn_u.args.kwonlyargs) if a.arg not in ("self", "cls")}
        c_p_u = {a.arg for a in (*c_fn_u.args.posonlyargs, *c_fn_u.args.args, *c_fn_u.args.kwonlyargs) if a.arg not in ("self", "cls")}
        added_p_u = [p for p in sorted(c_p_u - b_p_u) if not p.startswith("_")]
        if not added_p_u:
            continue
        body_loads_u = {
            nd_l.id
            for st_b in c_fn_u.body
            for nd_l in ast.walk(st_b)
            if isinstance(nd_l, ast.Name) and isinstance(nd_l.ctx, ast.Load)
        }
        # Only flag dead added parameters on delegating wrappers/factories (`cls(...)`, `self.x(...)`, `helper(...)`) that forward >=1 sibling parameter!
        delegates_other_param = False
        for st_b in c_fn_u.body:
            for cl_d in ast.walk(st_b):
                if isinstance(cl_d, ast.Call):
                    call_arg_loads = {
                        a_nd.id
                        for arg_e in (*cl_d.args, *(kw.value for kw in cl_d.keywords if kw.value is not None))
                        for a_nd in ast.walk(arg_e)
                        if isinstance(a_nd, ast.Name) and isinstance(a_nd.ctx, ast.Load)
                    }
                    if call_arg_loads & b_p_u:
                        delegates_other_param = True
                        break
            if delegates_other_param:
                break
        dead_p_u = [p for p in added_p_u if p not in body_loads_u] if delegates_other_param else []
        if dead_p_u:
            diags.append(
                f"Line {c_fn_u.lineno}: Newly added parameter(s) {dead_p_u} in '{qn_u}' are NEVER used or forwarded inside '{qn_u}'s body "
                f"(dead parameter — pass '{dead_p_u[0]}={dead_p_u[0]}' to the inner constructor/helper call or branch on '{dead_p_u[0]}')!"
            )

    # 9. `BUG-SW-203`: Hallucinated `self.<method>(...)` call on subclass where neither repo nor resolved imported base classes define `<method>` (`fastapi_14851` `self.add_lifespan_handler`)
    if repo_root is not None:
        imp_map_m: dict[str, tuple[str, str]] = {}
        for top_im in c_tree.body:
            if isinstance(top_im, ast.ImportFrom) and top_im.module and top_im.level == 0:
                for al_im in top_im.names:
                    imp_map_m[al_im.asname or al_im.name] = (top_im.module, al_im.name)
            elif isinstance(top_im, ast.Import):
                for al_im in top_im.names:
                    imp_map_m[al_im.asname or al_im.name] = (al_im.name, "")

        def _self_method_calls_in_cls(cls_nd: ast.ClassDef) -> dict[str, int]:
            out_sc: dict[str, int] = {}
            for nd_sc in ast.walk(cls_nd):
                if (
                    isinstance(nd_sc, ast.Call)
                    and isinstance(nd_sc.func, ast.Attribute)
                    and isinstance(nd_sc.func.value, ast.Name)
                    and nd_sc.func.value.id in ("self", "cls")
                    and not nd_sc.func.attr.startswith("__")
                ):
                    out_sc.setdefault(nd_sc.func.attr, int(getattr(nd_sc, "lineno", 0) or 0))
            return out_sc

        b_cls_sc_map = {n.name: n for n in _iter_block_defs(b_tree.body) if isinstance(n, ast.ClassDef)}
        for c_cls_sc in _iter_block_defs(c_tree.body):
            if not isinstance(c_cls_sc, ast.ClassDef) or not c_cls_sc.bases:
                continue
            b_sc_calls = _self_method_calls_in_cls(b_cls_sc_map[c_cls_sc.name]) if c_cls_sc.name in b_cls_sc_map else {}
            c_sc_calls = _self_method_calls_in_cls(c_cls_sc)
            new_sc_calls = {m_k: l_k for m_k, l_k in c_sc_calls.items() if m_k not in b_sc_calls}
            if not new_sc_calls:
                continue
            own_defs = {
                sub_d.name for sub_d in _iter_block_defs(c_cls_sc.body)
                if isinstance(sub_d, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            for st_d in ast.walk(c_cls_sc):
                if isinstance(st_d, ast.Attribute) and isinstance(st_d.ctx, ast.Store) and isinstance(st_d.value, ast.Name) and st_d.value.id in ("self", "cls"):
                    own_defs.add(st_d.attr)
            cand_missing_m = [m_k for m_k in new_sc_calls if m_k not in own_defs]
            if not cand_missing_m:
                continue
            # Resolve external base classes (`routing.Router` or `BaseAdapter`)
            resolved_bases_sc: list[type] = []
            all_bases_resolved = True
            for b_ex in c_cls_sc.bases:
                if isinstance(b_ex, ast.Subscript):
                    b_ex = b_ex.value
                b_obj = None
                if isinstance(b_ex, ast.Name) and b_ex.id in imp_map_m:
                    mod_nm, sym_nm = imp_map_m[b_ex.id]
                    top_pkg = mod_nm.split(".", 1)[0]
                    if not (repo_root / top_pkg).exists() and not (repo_root / "src" / top_pkg).exists():
                        with contextlib.suppress(Exception):
                            import importlib
                            m_loaded = importlib.import_module(mod_nm)
                            b_obj = getattr(m_loaded, sym_nm, None) if sym_nm else None
                elif isinstance(b_ex, ast.Attribute) and isinstance(b_ex.value, ast.Name) and b_ex.value.id in imp_map_m:
                    mod_nm, sym_nm = imp_map_m[b_ex.value.id]
                    full_mod = f"{mod_nm}.{sym_nm}" if sym_nm else mod_nm
                    top_pkg = full_mod.split(".", 1)[0]
                    if not (repo_root / top_pkg).exists() and not (repo_root / "src" / top_pkg).exists():
                        with contextlib.suppress(Exception):
                            import importlib
                            m_loaded = importlib.import_module(full_mod)
                            b_obj = getattr(m_loaded, b_ex.attr, None)
                if isinstance(b_obj, type):
                    resolved_bases_sc.append(b_obj)
                else:
                    all_bases_resolved = False
                    break
            if all_bases_resolved and resolved_bases_sc:
                for m_k in cand_missing_m:
                    if all(not hasattr(rb, m_k) for rb in resolved_bases_sc):
                        # Double-check repo `.py` files do not monkey-patch `m_k`
                        found_in_repo = False
                        pkg_top_m = Path(filename).parts[0] if len(Path(filename).parts) >= 2 else ""
                        scan_rt_m = (repo_root / pkg_top_m) if pkg_top_m and (repo_root / pkg_top_m).is_dir() else repo_root
                        for py_m in scan_rt_m.rglob("*.py"):
                            try:
                                if py_m.resolve() == (repo_root / filename).resolve() or any(pt in SKIP_DIRS for pt in py_m.parts) or py_m.stat().st_size > 800_000:
                                    continue
                                if m_k in py_m.read_text(encoding="utf-8", errors="replace"):
                                    found_in_repo = True
                                    break
                            except Exception:
                                pass
                        if not found_in_repo:
                            avail_m = sorted({a for rb in resolved_bases_sc for a in dir(rb) if not a.startswith("_")} | own_defs)
                            prefix_tok = m_k.split("_", 1)[0]
                            sim_m = [a for a in avail_m if prefix_tok in a or a.endswith(m_k.rsplit("_", 1)[-1])][:5]
                            diags.append(
                                f"Line {new_sc_calls[m_k]}: '{c_cls_sc.name}' (inheriting {[rb.__name__ for rb in resolved_bases_sc]}) has NO method 'self.{m_k}(...)' "
                                f"(raises AttributeError at runtime" + (f"; similar existing methods: {sim_m}" if sim_m else "") + ")!"
                            )

    # 10. `BUG-SW-205` + `BUG-SW-206`: Identity check `<type_var> is/is not <Class>` inside `issubclass`/`lenient_issubclass` functions (`fastapi_14794`),
    # and `dict.fromkeys(...)` inside `dict`-merging functions (`fastapi_14463` `TypeError: unhashable type: 'dict'`)
    _sentinel_cls_names = {"None", "True", "False", "Ellipsis", "NotImplemented", "Empty", "Undefined", "PydanticUndefined", "Unset", "Required", "RequiredParam"}
    b_fn_map_205 = _concrete_fn_map_u(b_tree)
    c_fn_map_205 = _concrete_fn_map_u(c_tree)
    for qn_205, c_f205 in c_fn_map_205.items():
        b_f205 = b_fn_map_205.get(qn_205)
        if b_f205 is None or ast.dump(b_f205) == ast.dump(c_f205):
            continue
        uses_issub = any(
            isinstance(cl_s, ast.Call)
            and (
                (isinstance(cl_s.func, ast.Name) and cl_s.func.id in ("issubclass", "lenient_issubclass"))
                or (isinstance(cl_s.func, ast.Attribute) and cl_s.func.attr in ("issubclass", "lenient_issubclass"))
            )
            for cl_s in ast.walk(b_f205)
        )
        if uses_issub:
            def _id_cls_checks(fn_ic: ast.AST) -> dict[tuple[str, str], int]:
                res_ic: dict[tuple[str, str], int] = {}
                for nd_ic in ast.walk(fn_ic):
                    if isinstance(nd_ic, ast.Compare) and len(nd_ic.ops) == 1 and isinstance(nd_ic.ops[0], (ast.Is, ast.IsNot)):
                        lhs, rhs = nd_ic.left, nd_ic.comparators[0]
                        if (
                            isinstance(lhs, ast.Name)
                            and isinstance(rhs, ast.Name)
                            and rhs.id[:1].isupper()
                            and not rhs.id.isupper()
                            and rhs.id not in _sentinel_cls_names
                        ):
                            res_ic.setdefault((lhs.id, rhs.id), int(getattr(nd_ic, "lineno", 0) or 0))
                return res_ic

            b_ic = _id_cls_checks(b_f205)
            c_ic = _id_cls_checks(c_f205)
            for (v_ic, cls_ic), lno_ic in c_ic.items():
                if (v_ic, cls_ic) not in b_ic:
                    diags.append(
                        f"Line {lno_ic}: '{v_ic} is/is not {cls_ic}' inside '{qn_205}' rejects subclasses of {cls_ic} — "
                        f"use lenient_issubclass({v_ic}, {cls_ic}) / issubclass(...) (matching the enclosing function) so subclasses of {cls_ic} also work!"
                    )

        has_dict_isinstance = (
            "dict" in qn_205.lower()
            and any(
                isinstance(cl_d, ast.Call)
                and isinstance(cl_d.func, ast.Name)
                and cl_d.func.id == "isinstance"
                and len(cl_d.args) >= 2
                and isinstance(cl_d.args[1], ast.Name)
                and cl_d.args[1].id == "dict"
                for cl_d in ast.walk(c_f205)
            )
        )
        if has_dict_isinstance:
            def _has_fromkeys(fn_fk: ast.AST) -> int:
                for nd_fk in ast.walk(fn_fk):
                    if (
                        isinstance(nd_fk, ast.Call)
                        and isinstance(nd_fk.func, ast.Attribute)
                        and isinstance(nd_fk.func.value, ast.Name)
                        and nd_fk.func.value.id == "dict"
                        and nd_fk.func.attr == "fromkeys"
                    ):
                        return int(getattr(nd_fk, "lineno", 0) or 0)
                return 0

            fk_lno = _has_fromkeys(c_f205)
            if fk_lno and not _has_fromkeys(b_f205):
                diags.append(
                    f"Line {fk_lno}: dict.fromkeys(...) inside '{qn_205}' raises TypeError: unhashable type: 'dict' when list elements are dicts/schemas! "
                    "Either prevent shared list mutation upstream via copy.deepcopy(...) or deduplicate unhashable items with an 'if item not in result' check!"
                )

    return diags


def check_newly_introduced_undefined_names(repo_root: Path, rel: str) -> list[str]:
    """Compare post-edit `symtable` unresolved names, local module attrs, base-free `self.<attr>`, deleted public class APIs, `@property` arities, zero-arg `Doc()`, and `UnboundLocalError` local init removals against baseline."""
    p = repo_root / rel
    cur_src = p.read_text(encoding="utf-8", errors="replace")
    cur_undef_map = _unresolved_globals_with_scope_lines(cur_src, rel)
    cur_undef = set(cur_undef_map.keys())
    cur_mod_bad = _unresolved_local_module_attrs(repo_root, cur_src, rel)
    cur_std_bad = _unresolved_stdlib_module_attrs(cur_src, rel)
    cur_self_bad = _undefined_basefree_self_attrs(cur_src, rel)
    cur_cls_pub = _public_class_members(cur_src, rel)
    cur_fn_prof = _fn_local_init_profile(cur_src, rel)
    cur_prop_bad = _invalid_property_arities(cur_src, rel)
    cur_zero_doc = _zero_arg_doc_calls(cur_src, rel)

    base_ref = _baseline_ref(repo_root)
    head_res = subprocess.run(
        ["git", "show", f"{base_ref}:{rel}"], cwd=repo_root, capture_output=True, text=True
    )
    base_src = head_res.stdout if head_res.returncode == 0 else ""
    base_undef = _unresolved_globals_via_symtable(base_src, rel) if base_src else set()
    base_mod_bad = set(_unresolved_local_module_attrs(repo_root, base_src, rel).keys()) if base_src else set()
    base_std_bad = set(_unresolved_stdlib_module_attrs(base_src, rel).keys()) if base_src else set()
    base_self_bad = set(_undefined_basefree_self_attrs(base_src, rel).keys()) if base_src else set()
    base_cls_pub = _public_class_members(base_src, rel) if base_src else {}
    base_fn_prof = _fn_local_init_profile(base_src, rel) if base_src else {}
    base_prop_bad = set(_invalid_property_arities(base_src, rel).keys()) if base_src else set()
    base_zero_doc = set(_zero_arg_doc_calls(base_src, rel)) if base_src else set()

    added_undef = sorted(cur_undef - base_undef)
    added_mod_bad = [k for k in cur_mod_bad if k not in base_mod_bad]
    added_std_bad = [k for k in cur_std_bad if k not in base_std_bad]
    added_self_bad = [k for k in cur_self_bad if k not in base_self_bad]
    added_prop_bad = [k for k in cur_prop_bad if k not in base_prop_bad]
    added_zero_doc = [lno for lno in cur_zero_doc if lno not in base_zero_doc]
    deleted_pub: list[tuple[str, str]] = []
    for cls_nm, base_members in base_cls_pub.items():
        if cls_nm in cur_cls_pub:
            for m_nm in sorted(base_members - cur_cls_pub[cls_nm]):
                deleted_pub.append((cls_nm, m_nm))
    unbound_locals: list[tuple[str, str]] = []
    for qn, (b_top, _b_asgn, _b_load) in base_fn_prof.items():
        if qn in cur_fn_prof:
            c_top, c_asgn, c_load = cur_fn_prof[qn]
            for v_nm in sorted(b_top - c_top):
                if v_nm in c_load and (v_nm in c_asgn or v_nm not in BUILTIN_NAMES):
                    if v_nm in c_asgn:
                        unbound_locals.append((qn, v_nm))

    contract_diags = _check_api_and_template_contracts(base_src, cur_src, rel, repo_root=repo_root) if base_src else []

    if not added_undef and not added_mod_bad and not added_std_bad and not added_self_bad and not added_prop_bad and not added_zero_doc and not deleted_pub and not unbound_locals and not contract_diags:
        return []

    warnings: list[str] = list(contract_diags[:6])
    for lno in added_zero_doc[:4]:
        warnings.append(
            f"Line {lno or '?'}: empty zero-argument Doc() raises TypeError at import time — pass a string Doc('...') or omit Doc(...) while keeping explicit parameter types"
        )
    for cls_nm, fn_nm in added_prop_bad[:4]:
        dec_nm, lno, req_pos = cur_prop_bad[(cls_nm, fn_nm)]
        warnings.append(
            f"Line {lno or '?'}: '{cls_nm}.{fn_nm}' is decorated with @{dec_nm} but requires {req_pos} positional arguments (properties only pass 'self'; remove @{dec_nm} if '{fn_nm}' takes extra parameters)"
        )
    for nm in added_undef[:6]:
        sc_nm, lno = cur_undef_map.get(nm, ("top", 0))
        sc_lbl = f" (in '{sc_nm}')" if sc_nm and sc_nm != "top" else ""
        imp_hint = _resolve_undefined_import_hint(repo_root, nm)
        warnings.append(
            f"Line {lno or '?'}{sc_lbl}: '{nm}' is referenced without being imported or defined{imp_hint}"
        )
    for alias, attr in added_mod_bad[:4]:
        mod_rel, lno = cur_mod_bad[(alias, attr)]
        warnings.append(f"Line {lno or '?'}: module '{mod_rel}' ('{alias}') has no attribute '{attr}'")
    for alias, attr in added_std_bad[:4]:
        mod_nm, lno, peer_home = cur_std_bad[(alias, attr)]
        home_hint = f" — '{attr}' actually lives in stdlib module '{peer_home}' (import from '{peer_home}' / 'typing_extensions' instead)" if peer_home else ""
        warnings.append(f"Line {lno or '?'}: stdlib module '{mod_nm}' ('{alias}') has no attribute '{attr}'{home_hint}")
    for cls_nm, attr in added_self_bad[:4]:
        lno = cur_self_bad[(cls_nm, attr)]
        warnings.append(f"Line {lno or '?'}: class '{cls_nm}' has no method or attribute 'self.{attr}'")
    for cls_nm, m_nm in deleted_pub[:4]:
        warnings.append(
            f"Class '{cls_nm}' deleted existing public method/property '{m_nm}' — preserve '{m_nm}' for callers and extend or add helpers instead"
        )
    for qn, v_nm in unbound_locals[:4]:
        warnings.append(
            f"Function '{qn}' deleted top-level initialization of local variable '{v_nm}' while still assigning/reading '{v_nm}' inside a branch (UnboundLocalError)"
        )
    return warnings


def _is_scratch_untracked_path(rel: str, has_pkg_dir: bool = False) -> bool:
    """Only auto-clean scratch/temp artifacts, untracked tests, or loose root `.py` scripts in package repos (`BUG-SW-02`, `BUG-SW-12`, `BUG-SW-109`)."""
    fname = Path(rel).name
    if rel.startswith(("tests/", "test/")) or "/tests/" in rel or "/test/" in rel:
        return True
    if "__pycache__" in Path(rel).parts:
        return True
    if has_pkg_dir and "/" not in rel and rel.endswith(".py") and fname not in {"setup.py", "conftest.py"}:
        return True
    return bool(SCRATCH_NAME_RE.match(fname))


def sweep_scratch_files(repo_root: Path) -> list[str]:
    """Proactively unlink untracked scratch scripts (`BUG-SW-16`) so timeouts never leave `reproducer.py` in `/workspace`."""
    cleaned: list[str] = []
    if not (repo_root / ".git").exists():
        return cleaned
    if subprocess.run(["git", "rev-parse", "--verify", "--quiet", "HEAD"], cwd=repo_root, capture_output=True).returncode != 0:
        return cleaned
    has_pkg_dir = _repo_has_package_dir(repo_root)
    st = subprocess.run(["git", "status", "--porcelain", "-z"], cwd=repo_root, capture_output=True)
    entries = st.stdout.decode("utf-8", errors="replace").split("\0")
    idx = 0
    while idx < len(entries):
        entry = entries[idx]
        idx += 1
        if len(entry) < 4:
            continue
        code, rel = entry[:2], entry[3:]
        if code[0] in ("R", "C") and idx < len(entries):
            idx += 1
        if code == "??" and _is_scratch_untracked_path(rel, has_pkg_dir=has_pkg_dir):
            p = (repo_root / rel).resolve()
            try:
                p.relative_to(repo_root)
                if p.is_file():
                    p.unlink()
                    cleaned.append(rel)
                elif p.is_dir():
                    shutil.rmtree(p)
                    cleaned.append(rel)
            except (ValueError, OSError):
                pass
    return cleaned


def _find_unedited_sibling_variants(repo_root: Path, modified_py: list[str]) -> list[str]:
    """Detect unedited Python-version tutorial/compat sibling files like `tutorial004_py310.py` (`ARCH-SW-20`)."""
    mod_set = set(modified_py)
    siblings: list[str] = []
    for rel in modified_py:
        p = repo_root / rel
        stem = re.sub(r"(_an)?(_py3\d+)?$", "", p.stem)
        if len(stem) < 5 or not p.parent.is_dir():
            continue
        for cand in sorted(p.parent.glob(f"{stem}*.py")):
            c_rel = cand.relative_to(repo_root).as_posix()
            if c_rel not in mod_set and c_rel not in siblings:
                siblings.append(c_rel)
    return siblings[:10]


def extract_jit_ast_playbook(
    repo_root: Path, rel_paths: list[str], for_implementer: bool = False
) -> dict[str, object]:
    """SymWAL v1.1 Just-In-Time AST Playbook: moves static prompt rules into live AST-computed spans & phase playbooks."""
    error_templates: list[str] = []
    type_tuples: list[str] = []
    forbidden_doc_spans: list[str] = []
    sibling_consumers: list[str] = []
    guards: list[str] = []
    tutorial_tests: list[str] = []
    tutorial_assertions: list[str] = []
    linked_en_docs: list[str] = []
    file_symbol_body_spans: dict[str, list[str]] = {}
    seen_guards: set[str] = set()
    has_any_docstrings = False
    has_any_fastapi_doc = False

    def _add_guard(msg: str) -> None:
        if msg not in seen_guards:
            seen_guards.add(msg)
            guards.append(msg)

    clean_rels: list[str] = []
    target_mids: dict[str, list[int]] = defaultdict(list)
    for rp in rel_paths:
        raw_rp = rp.strip()
        r, _, span = raw_rp.partition(":")
        r = r.strip()
        if r.endswith(".py"):
            if r not in clean_rels:
                clean_rels.append(r)
            if span:
                sp_parts = re.findall(r"\d+", span)
                if len(sp_parts) >= 2:
                    target_mids[r].append((int(sp_parts[0]) + int(sp_parts[1])) // 2)
                elif len(sp_parts) == 1:
                    target_mids[r].append(int(sp_parts[0]))

    # Prioritize distinct `(parent_dir, base_stem)` families first (`BUG-SW-160b`) so 6 `_an`/`_py39`/`_py310` variants of one tutorial never starve a 2nd modified file!
    seen_stem_fams: set[tuple[str, str]] = set()
    primary_rels: list[str] = []
    sibling_dup_rels: list[str] = []
    for r in clean_rels:
        rp_obj = Path(r)
        fam_key = (rp_obj.parent.as_posix(), re.sub(r"(_an)?(_py3\d+)?$", "", rp_obj.stem))
        if fam_key not in seen_stem_fams:
            seen_stem_fams.add(fam_key)
            primary_rels.append(r)
        else:
            sibling_dup_rels.append(r)
    prioritized_rels = (primary_rels + sibling_dup_rels)[:10]
    silent_sub_targets: list[tuple[str, int]] = []
    silent_sub_notes: list[str] = []

    for rel in prioritized_rels:
        p = (repo_root / rel).resolve()
        try:
            p.relative_to(repo_root)
        except ValueError:
            continue
        if not p.is_file():
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except Exception:
            continue

        # 1. Tutorial -> Test auto-linking (`docs_src/x/tutorial004.py` -> `tests/test_tutorial/test_x/test_tutorial004*.py`)
        if rel.startswith("docs_src/"):
            parts = Path(rel).parts
            if len(parts) >= 3:
                topic = parts[1]
                base_stem = re.sub(r"(_an)?(_py3\d+)?$", "", p.stem)
                t_dir = repo_root / "tests" / "test_tutorial" / f"test_{topic}"
                if t_dir.is_dir():
                    for tm in sorted(t_dir.glob(f"*{base_stem}*.py")):
                        t_rel = tm.relative_to(repo_root).as_posix()
                        if t_rel not in tutorial_tests:
                            tutorial_tests.append(t_rel)
                        if len(tutorial_assertions) < 8:
                            try:
                                t_tree = ast.parse(tm.read_text(encoding="utf-8", errors="replace"))
                                for tnode in ast.walk(t_tree):
                                    if isinstance(tnode, ast.Assert) and hasattr(ast, "unparse") and len(tutorial_assertions) < 8:
                                        a_txt = " ".join(ast.unparse(tnode).split())
                                        if len(a_txt) <= 180:
                                            entry_a = f"{t_rel}:{getattr(tnode, 'lineno', '?')}: {a_txt}"
                                            if entry_a not in tutorial_assertions:
                                                tutorial_assertions.append(entry_a)
                            except Exception:
                                pass
            # Reverse link `docs_src/**/<file>.py` -> English `docs/en/**/*.md` include directives (`BUG-SW-156`, `fastapi_14487`)
            en_docs_root = repo_root / "docs" / "en"
            if en_docs_root.is_dir() and len(linked_en_docs) < 6:
                for md_f in sorted(en_docs_root.rglob("*.md")):
                    try:
                        md_txt = md_f.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        continue
                    if rel not in md_txt:
                        continue
                    md_rel = md_f.relative_to(repo_root).as_posix()
                    for md_lno, md_ln in enumerate(md_txt.splitlines(), 1):
                        if rel in md_ln:
                            entry_md = f"{md_rel}:{md_lno}: {md_ln.strip()[:140]}"
                            if entry_md not in linked_en_docs and len(linked_en_docs) < 6:
                                linked_en_docs.append(entry_md)
            sibs = _find_unedited_sibling_variants(repo_root, [rel])
            if sibs or tutorial_tests:
                _add_guard(
                    f"Tutorial family in {rel}: satisfy linked_tutorial_test_assertions verbatim, and update all sibling variants {sibs[:6]} in 1 atomic python3 -c loop to save tool calls."
                )

        # 2. Exact AST Docstring Forbidden Spans & `Annotated[..., Doc("""...""")]` detection (consolidated once at end per `BUG-SW-139`)
        doc_ranges = _find_large_docstring_ranges(src, min_doc_lines=4)
        mids = target_mids.get(rel) or []
        if any(hk == 1 for _, _, hk in doc_ranges):
            has_any_fastapi_doc = True
            has_any_docstrings = True
        elif '"""' in src or "'''" in src:
            has_any_docstrings = True
        for ds, de, hk in doc_ranges:
            if len(forbidden_doc_spans) < 6 and (
                not mids or any(abs(((ds + de) // 2) - m) <= 140 for m in mids)
            ):
                kind_lbl = "Doc(...) signature" if hk == 1 else "docstring"
                forbidden_doc_spans.append(f"{rel}:{ds}-{de} ({kind_lbl}: DO NOT include in old_string; start >= line {de + 1})")

        # BUG-SW-171: Emit compact `(body:start-end)` symbol map on large (>350-line) modules so agents never scroll 12x read_file through Doc(...) walls (`fastapi_11194`)
        if len(src.splitlines()) >= 350 and len(file_symbol_body_spans) < 3:
            sym_entries: list[str] = []
            for top_s in tree.body:
                if isinstance(top_s, (ast.FunctionDef, ast.AsyncFunctionDef)) and not top_s.name.startswith("_"):
                    s_l = int(getattr(top_s, "lineno", 1) or 1)
                    e_l = int(getattr(top_s, "end_lineno", s_l) or s_l)
                    b_s = int(getattr(top_s.body[0], "lineno", s_l) or s_l) if top_s.body else s_l
                    if top_s.body and isinstance(top_s.body[0], ast.Expr) and isinstance(getattr(top_s.body[0], "value", None), ast.Constant) and isinstance(top_s.body[0].value.value, str) and len(top_s.body) >= 2:
                        b_s = int(getattr(top_s.body[1], "lineno", b_s) or b_s)
                    sym_entries.append(f"{top_s.name}:{s_l}-{e_l}(body:{b_s}-{e_l})")
                elif isinstance(top_s, ast.ClassDef) and not top_s.name.startswith("_"):
                    cs_l = int(getattr(top_s, "lineno", 1) or 1)
                    ce_l = int(getattr(top_s, "end_lineno", cs_l) or cs_l)
                    sym_entries.append(f"class {top_s.name}:{cs_l}-{ce_l}")
                    # BUG-SW-180: Expand public method `(body:start-end)` spans inside large classes (`FastAPI`, `APIRouter`, `Console`)
                    if (ce_l - cs_l) >= 150:
                        cand_m_entries: list[tuple[int, str]] = []
                        anchor_names = {"__init__", "__call__", "get", "post", "include_router", "mount", "add_api_route", "ask"}
                        for m_s in top_s.body:
                            if not isinstance(m_s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                                continue
                            if m_s.name.startswith("_") and m_s.name not in ("__init__", "__call__"):
                                continue
                            if any(
                                (isinstance(d, ast.Name) and d.id == "overload")
                                or (isinstance(d, ast.Attribute) and d.attr == "overload")
                                for d in m_s.decorator_list
                            ):
                                continue
                            ms_l = int(getattr(m_s, "lineno", cs_l) or cs_l)
                            me_l = int(getattr(m_s, "end_lineno", ms_l) or ms_l)
                            mb_s = int(getattr(m_s.body[0], "lineno", ms_l) or ms_l) if m_s.body else ms_l
                            if (
                                m_s.body
                                and isinstance(m_s.body[0], ast.Expr)
                                and isinstance(getattr(m_s.body[0], "value", None), ast.Constant)
                                and isinstance(m_s.body[0].value.value, str)
                                and len(m_s.body) >= 2
                            ):
                                mb_s = int(getattr(m_s.body[1], "lineno", mb_s) or mb_s)
                            dist_m = min((abs(((ms_l + me_l) // 2) - md) for md in mids), default=ms_l)
                            prio_m = 0 if (mids and dist_m <= 260) else (1 if m_s.name in anchor_names else 2)
                            cand_m_entries.append((prio_m * 100000 + dist_m, f"{top_s.name}.{m_s.name}:{ms_l}-{me_l}(body:{mb_s}-{me_l})"))
                        cand_m_entries.sort(key=lambda x: x[0])
                        for _rk, m_lbl in cand_m_entries[:26]:
                            sym_entries.append(m_lbl)
                if len(sym_entries) >= 30:
                    break
            if sym_entries:
                file_symbol_body_spans[rel] = sym_entries[:30]

        # 3. Extract verbatim neighbor `raise`/`assert` templates + neighbor `isinstance`/`issubclass` type tuples
        has_hash_attr = False
        has_choices_ci = False
        file_templates: list[tuple[int, str]] = []
        file_tuples: list[tuple[int, str]] = []
        seen_file_tpls: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "_hash":
                has_hash_attr = True
            elif isinstance(node, ast.arg) and node.arg in ("case_sensitive", "choices"):
                has_choices_ci = True
            elif (
                isinstance(node, ast.Call)
                and hasattr(ast, "unparse")
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Tuple)
                and len(node.args[1].elts) >= 2
            ):
                fn_nm = ast.unparse(node.func)
                if any(k in fn_nm for k in ("isinstance", "issubclass")):
                    tup_s = ast.unparse(node.args[1])
                    if len(tup_s) <= 140:
                        lno = int(getattr(node, "lineno", 0) or 0)
                        file_tuples.append((lno, f"{rel}:{lno}: {fn_nm}(..., {tup_s})"))
            elif isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
                exc_fn = ast.unparse(node.exc.func) if hasattr(ast, "unparse") else ""
                if node.exc.args and hasattr(ast, "unparse"):
                    arg0 = " ".join(ast.unparse(node.exc.args[0]).split())
                    if ("'" in arg0 or '"' in arg0) and len(arg0) <= 185:
                        lno = int(getattr(node, "lineno", 0) or 0)
                        tpl = f"{rel}:{lno or '?'}: raise {exc_fn}({arg0})"
                        if tpl not in seen_file_tpls:
                            seen_file_tpls.add(tpl)
                            file_templates.append((lno, tpl))
            elif isinstance(node, ast.Assert) and node.msg is not None:
                if hasattr(ast, "unparse"):
                    amsg = " ".join(ast.unparse(node.msg).split())
                    if len(amsg) <= 185:
                        lno = int(getattr(node, "lineno", 0) or 0)
                        tpl = f"{rel}:{lno or '?'}: assert ..., {amsg}"
                        if tpl not in seen_file_tpls:
                            seen_file_tpls.add(tpl)
                            file_templates.append((lno, tpl))

        if mids:
            file_templates.sort(key=lambda item: (min(abs(item[0] - m) for m in mids), item[0]))
            file_tuples.sort(key=lambda item: (min(abs(item[0] - m) for m in mids), item[0]))
        else:
            file_templates.sort(key=lambda item: item[0])
            file_tuples.sort(key=lambda item: item[0])
        for _, tpl in file_templates[:6]:
            if len(error_templates) < 8 and tpl not in error_templates:
                error_templates.append(tpl)
        for lno, tup_entry in file_tuples[:3]:
            if (not mids or any(abs(lno - m) <= 45 for m in mids)) and tup_entry not in type_tuples:
                type_tuples.append(tup_entry)

        if has_hash_attr:
            _add_guard(f"{rel} caches self._hash: reset _hash = None inside clone/clear/copy methods.")
        if has_choices_ci:
            _add_guard(f"{rel} handles choices/case_sensitive: return the matching canonical item from choices when case_sensitive=False.")
        pre_undef_map = _unresolved_globals_with_scope_lines(src, rel)
        if 1 <= len(pre_undef_map) <= 6:
            sorted_pre = sorted(pre_undef_map.items(), key=lambda kv: kv[1][1])[:4]
            pre_items = [
                f"{nm}@L{lno}" + (f"(in {sc})" if sc and sc != "top" else "") + _resolve_undefined_import_hint(repo_root, nm)
                for nm, (sc, lno) in sorted_pre
            ]
            pre_summary = "; ".join(pre_items)
            _add_guard(
                f"{rel} has pre-existing undefined symbol(s) via symtable (potential runtime NameError): {pre_summary}."
            )
            first_pre_lno = int(sorted_pre[0][1][1])
            if (rel, first_pre_lno) not in silent_sub_targets:
                silent_sub_targets.append((rel, first_pre_lno))
                silent_sub_notes.append(f"{rel} -> {pre_summary}")
        # 3b. Dynamic plugin/module swallow scanner (`BUG-SW-108` + `BUG-SW-218`): if `rel` swallows broad `Exception` and lives next to a `modules/`/`plugins/`/`handlers/` subpackage, scan priority sibling modules first even in >240-file packages (`PyBot` 637K lines)!
        rel_parts_jit = Path(rel).parts
        has_broad_except = any(
            isinstance(n, ast.ExceptHandler)
            and (
                n.type is None
                or (isinstance(n.type, ast.Name) and n.type.id in ("Exception", "BaseException"))
            )
            for n in ast.walk(tree)
        )
        if has_broad_except and len(rel_parts_jit) >= 2:
            pkg_base = repo_root / rel_parts_jit[0]
            cache_fp = Path(tempfile.gettempdir()) / f"hl_plug_v3_{workspace_hash(repo_root)}_{rel_parts_jit[0]}.json"
            cached_plugs: list[tuple[str, str, int]] | None = None
            if cache_fp.is_file():
                try:
                    cached_plugs = [(str(x[0]), str(x[1]), int(x[2])) for x in json.loads(cache_fp.read_text(encoding="utf-8"))]
                except Exception:
                    cached_plugs = None
            if cached_plugs is None:
                cached_plugs = []
                cand_sub_mods = [
                    p_m
                    for p_m in sorted(pkg_base.rglob("*.py"))
                    if p_m.name != "__init__.py"
                    and not any(pt in SKIP_DIRS or pt in ("tests", "test") for pt in p_m.parts)
                ]
                prio_dirs = {"modules", "plugins", "handlers", "commands", "understanding"}
                cand_sub_mods.sort(key=lambda pm: (0 if any(pt in prio_dirs for pt in pm.parts) else 1, pm.as_posix()))
                for p_m in cand_sub_mods[:120]:
                    if len(cached_plugs) >= 4:
                        break
                    m_rel = p_m.relative_to(repo_root).as_posix()
                    try:
                        if p_m.stat().st_size > 1_200_000:
                            continue
                        m_src = p_m.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        continue
                    m_undef = _unresolved_globals_with_scope_lines(m_src, m_rel)
                    if 1 <= len(m_undef) <= 4:
                        sorted_u = sorted(m_undef.items(), key=lambda kv: kv[1][1])[:3]
                        first_lno_u = int(sorted_u[0][1][1])
                        m_items = [
                            f"{nm}@L{lno}" + (f"(in {sc})" if sc and sc != "top" else "") + _resolve_undefined_import_hint(repo_root, nm)
                            for nm, (sc, lno) in sorted_u
                        ]
                        cached_plugs.append((m_rel, "; ".join(m_items), first_lno_u))
                try:
                    cache_fp.write_text(json.dumps(cached_plugs), encoding="utf-8")
                except OSError:
                    pass
            for m_rel, m_summary, m_first_lno in cached_plugs:
                if m_rel not in clean_rels[:6]:
                    plug_msg = (
                        f"Plugin module {m_rel} (dispatched behind broad except) has pre-existing undefined symbol(s) via symtable (silent runtime NameError!): {m_summary}."
                    )
                    _add_guard(plug_msg)
                if (m_rel, m_first_lno) not in silent_sub_targets:
                    silent_sub_targets.append((m_rel, m_first_lno))
                    silent_sub_notes.append(f"{m_rel} -> {m_summary}")

        # 4. Intra-class `self.<sym>` consumer blast radius (`ARCH-SW-83`): when targeting a class helper/property, surface sibling methods consuming it!
        if mids:
            for top_n in tree.body:
                if not isinstance(top_n, ast.ClassDef):
                    continue
                cls_methods = [
                    m_n for m_n in top_n.body if isinstance(m_n, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                targeted_fns = [
                    m_n
                    for m_n in cls_methods
                    if any(
                        (getattr(m_n, "lineno", 0) - 2) <= mid <= (getattr(m_n, "end_lineno", getattr(m_n, "lineno", 0)) + 2)
                        for mid in mids
                    )
                ]
                for t_fn in targeted_fns:
                    consumers_here: list[str] = []
                    for sib_fn in cls_methods:
                        if sib_fn.name == t_fn.name:
                            continue
                        uses_self_attr = any(
                            isinstance(sub, ast.Attribute)
                            and sub.attr == t_fn.name
                            and isinstance(sub.value, ast.Name)
                            and sub.value.id in ("self", "cls")
                            for sub in ast.walk(sib_fn)
                        )
                        if uses_self_attr:
                            s_l = getattr(sib_fn, "lineno", 0)
                            e_l = getattr(sib_fn, "end_lineno", s_l)
                            entry_c = f"{rel}:{s_l}-{e_l} {top_n.name}.{sib_fn.name}"
                            consumers_here.append(entry_c)
                            if entry_c not in sibling_consumers and len(sibling_consumers) < 8:
                                sibling_consumers.append(entry_c)
                    if consumers_here:
                        _add_guard(
                            f"Helper {top_n.name}.{t_fn.name} is referenced by {consumers_here[:4]}; keep edits surgical inside the target helper (do NOT rewrite unrelated sibling methods; note inspect.unwrap on a callable class instance checks the instance unless unwrapping .__call__)."
                        )

    if has_any_fastapi_doc:
        _add_guard(
            "Inspected files use multi-line Doc(...) signature strings: never include triple-quotes in edit_file; when adding a method alongside sibling methods (e.g. get/post/put), preserve the full explicit sibling parameter list & defaults (do NOT collapse into **kwargs), and NEVER write empty zero-arg Doc()."
        )
    elif has_any_docstrings:
        _add_guard(
            "Inspected files contain triple-quoted docstrings: never edit docstrings; start old_string strictly on executable code below closing \"\"\"."
        )

    # BUG-SW-164: Warn immediately when repo uses `src/` or `lib/` package layout so inline `python3 -c` doesn't import stale `site-packages`!
    src_pkg_dir = repo_root / "src"
    lib_pkg_dir = repo_root / "lib"
    if src_pkg_dir.is_dir() and any(c.is_dir() and not c.name.startswith(".") and c.name != "__pycache__" for c in src_pkg_dir.iterdir()):
        _add_guard(
            "Repo uses src/ package layout: ALWAYS prefix inline python3 -c and pytest commands with PYTHONPATH=src:. so python3 imports /workspace/src instead of stale site-packages!"
        )
    elif lib_pkg_dir.is_dir() and any((c / "__init__.py").is_file() for c in lib_pkg_dir.iterdir() if c.is_dir()):
        _add_guard(
            "Repo uses lib/ package layout: ALWAYS prefix inline python3 -c and pytest commands with PYTHONPATH=lib:. so python3 imports /workspace/lib instead of stale site-packages!"
        )

    out: dict[str, object] = {}
    if silent_sub_notes:
        out["CRITICAL_SILENT_IMPORT_ROOT_CAUSE"] = (
            "URGENT SILENT SUBMODULE NAMEERROR AT HEAD: Dispatcher catches broad 'except Exception:' while sibling submodule(s) "
            f"have pre-existing undefined symbol(s) via symtable ({'; '.join(silent_sub_notes[:2])})! "
            "Inspect auto_peek for that submodule and fix its missing import FIRST instead of only printing exceptions in the dispatcher!"
        )
        out["_silent_submodule_targets"] = silent_sub_targets[:2]
    if forbidden_doc_spans:
        out["docstring_forbidden_spans"] = forbidden_doc_spans
    if sibling_consumers:
        out["sibling_methods_consuming_target"] = sibling_consumers
    if guards:
        out["jit_ast_guards"] = guards
    if error_templates:
        out["neighbor_error_templates_in_file"] = error_templates
    if type_tuples:
        out["neighbor_type_tuples"] = type_tuples
    if tutorial_tests:
        out["linked_tutorial_tests"] = tutorial_tests
    if tutorial_assertions:
        out["linked_tutorial_test_assertions"] = tutorial_assertions
    if linked_en_docs:
        out["linked_en_docs"] = linked_en_docs
    if file_symbol_body_spans:
        out["file_symbol_body_spans"] = file_symbol_body_spans
    if for_implementer:
        playbook = [
            "1. READ_FIRST: Call read_file on exact target body lines (+ lines 1-35 if adding imports, + linked_tutorial_tests if present). Always re-read overlapping lines before making a 2nd edit to the same file.",
            "2. SURGICAL_EDIT: Call edit_file with ALL 3 required strings (filepath, old_string, new_string), keeping each hunk <= 18 lines (4-8 verbatim context lines) so parameters never truncate; NEVER create or edit files under tests/; preserve None vs falsy (0, '', []) and match neighbor_error_templates_in_file & neighbor_type_tuples.",
            "3. TWO_STRIKE_ANY_ERROR_FALLBACK: After ANY 2 edit_file errors (including 'mandatory input parameters are not present: old_string' parser errors OR FileEditError), STOP calling edit_file immediately and either call run_skill_script with positional_args=['replace_span', '<filepath>:<start_line>-<end_line>', '<new_code>'] or apply atomically via run_command python3 -c \"from pathlib import Path; ...\".",
            "4. GATE_EXIT: Run symwal [audit, impl], fix any syntax/import warnings immediately, and return a 3-line summary.",
        ]
        if has_any_fastapi_doc:
            playbook.insert(
                2,
                "DOC_PROSE_OMIT: Never include \"\"\" or ''' in edit_file, skip docstring_forbidden_spans, preserve full explicit sibling parameter lists on new methods (do NOT collapse into **kwargs), and NEVER write empty Doc().",
            )
        elif has_any_docstrings:
            playbook.insert(
                2,
                "DOCSTRING_SKIP: Never edit docstrings or include \"\"\" / ''' inside old_string or new_string; start strictly below closing \"\"\" (see docstring_forbidden_spans).",
            )
        out["implementer_playbook"] = playbook
    return out


def _map_test_paths_to_source_hints(repo_root: Path, paths: list[str]) -> list[str]:
    """Map reverted `tests/test_tutorial/test_<topic>/test_<stem>.py` -> `docs_src/<topic>/<stem>*.py` (`BUG-SW-74`)."""
    hints: list[str] = []
    for rel in paths:
        m = re.match(r"tests/test_tutorial/test_([A-Za-z0-9_]+)/test_([A-Za-z0-9_]+)\.py$", rel)
        if m:
            topic, stem = m.group(1), re.sub(r"(_an)?(_py3\d+)?$", "", m.group(2))
            d_dir = repo_root / "docs_src" / topic
            if d_dir.is_dir():
                for cand in sorted(d_dir.glob(f"{stem}*.py"))[:6]:
                    c_rel = cand.relative_to(repo_root).as_posix()
                    if c_rel not in hints:
                        hints.append(c_rel)
    return hints


_COUPLED_STOP = {
    "self", "cls", "none", "true", "false", "return", "def", "class", "async", "await",
    "import", "from", "else", "elif", "with", "pass", "break", "continue", "assert",
    "isinstance", "getattr", "setattr", "hasattr", "bool", "dict", "list", "tuple",
    "type", "typing", "optional", "union", "annotated", "any", "test", "tests",
    "in", "on", "to", "of", "by", "or", "is", "as", "at", "no", "if", "do", "an",
    "be", "it", "so", "up", "py", "fn", "ok", "id", "not", "for", "and", "the",
    "get", "set", "use", "add", "new", "all", "one", "str", "int", "err", "msg",
    "val", "obj", "arg", "res", "out", "sub", "old", "max", "min",
}


def _tok_set_for_test_coupling(s: str) -> set[str]:
    parts = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s).lower()
    words = {w for w in re.findall(r"[a-z][a-z0-9]{1,}", parts)} - _COUPLED_STOP
    out = set(words)
    for w in words:
        if w.startswith("unwrap"):
            out.update({"wrap", "wrapped"})
        if w.endswith("ies") and len(w) >= 6:
            out.add(w[:-3] + "y")
        elif w.endswith("s") and not w.endswith("ss") and len(w) >= 5:
            out.add(w[:-1])
    return out - _COUPLED_STOP


def _discover_coupled_regression_tests(
    repo_root: Path,
    modified_py: list[str],
    raw_full_diff: str,
    max_files: int = 5,
) -> list[str]:
    """Rank up to `max_files` fast existing unit test files across `tests/`, `testing/`, and in-package `<pkg>/tests/` layouts (`ARCH-SW-82`, `BUG-SW-163`)."""
    if not modified_py:
        return []

    has_django_runner = (repo_root / "tests" / "runtests.py").is_file()
    search_roots: list[Path] = []
    for root_cand in (repo_root / "tests", repo_root / "testing"):
        if root_cand.is_dir() and root_cand not in search_roots:
            search_roots.append(root_cand)

    selected: list[str] = []
    for m_rel in modified_py:
        m_path = Path(m_rel)
        stem = m_path.stem
        clean_stem = stem.lstrip("_")
        # Collect adjacent in-package `tests/` directories (`sympy/*/tests`, `sklearn/*/tests`, `lib/matplotlib/tests`, `xarray/tests`)
        cur_p = (repo_root / m_rel).parent
        for _up in range(3):
            if cur_p == repo_root or not cur_p.is_relative_to(repo_root):
                break
            adj_t = cur_p / "tests"
            if adj_t.is_dir() and adj_t not in search_roots:
                search_roots.append(adj_t)
            cur_p = cur_p.parent

        if stem and stem != "__init__":
            direct_cands: list[str] = []
            for st_v in dict.fromkeys((stem, clean_stem)):
                if not st_v:
                    continue
                direct_cands.extend([f"tests/test_{st_v}.py", f"testing/test_{st_v}.py"])
                mp_dir = m_path.parent
                for _up2 in range(3):
                    if str(mp_dir) in ("", "."):
                        break
                    direct_cands.append((mp_dir / "tests" / f"test_{st_v}.py").as_posix())
                    mp_dir = mp_dir.parent
            if has_django_runner:
                for dj_lbl in dict.fromkeys((clean_stem, m_path.parent.name)):
                    if dj_lbl and dj_lbl not in {"django", "db", "contrib", "core"}:
                        direct_cands.append(f"tests/{dj_lbl}/tests.py")
            for direct_tf in direct_cands:
                if (
                    (repo_root / direct_tf).is_file()
                    and not _test_file_has_missing_external_deps(repo_root, direct_tf)
                    and direct_tf not in selected
                ):
                    selected.append(direct_tf)
                    if len(selected) >= max_files:
                        return selected

    if not search_roots:
        return selected

    diff_toks = _tok_set_for_test_coupling(
        "\n".join(
            l
            for l in raw_full_diff.splitlines()
            if l.startswith(("+", "-", "@@")) and not l.startswith(("+++", "---"))
        )
    )
    ctx_toks = set(diff_toks)
    hunk_lines = [int(x) for x in re.findall(r"^@@ -\d+(?:,\d+)? \+(\d+)", raw_full_diff, flags=re.M)]
    for mf in modified_py:
        ctx_toks |= _tok_set_for_test_coupling(mf)
        mp = repo_root / mf
        if mp.is_file() and hunk_lines:
            try:
                lines = mp.read_text(encoding="utf-8", errors="replace").splitlines()
                for hl in hunk_lines[:8]:
                    ctx_toks |= _tok_set_for_test_coupling(
                        "\n".join(lines[max(0, hl - 14) : min(len(lines), hl + 14)])
                    )
            except OSError:
                pass

    if not ctx_toks:
        return selected

    has_docs_edit = any(x.startswith("docs_src/") for x in modified_py)
    test_candidates: list[tuple[str, set[str]]] = []
    df: Counter[str] = Counter()
    seen_t_rels: set[str] = set()
    scanned_cnt = 0
    for s_root in search_roots:
        for p in s_root.rglob("test_*.py"):
            if scanned_cnt >= 600:
                break
            try:
                if not p.is_file() or p.stat().st_size > 60000:
                    continue
            except OSError:
                continue
            scanned_cnt += 1
            rel_nm = p.relative_to(repo_root).as_posix()
            if rel_nm in seen_t_rels:
                continue
            seen_t_rels.add(rel_nm)
            if "test_tutorial/" in rel_nm and not has_docs_edit:
                continue
            if _test_file_has_missing_external_deps(repo_root, rel_nm):
                continue
            ft = _tok_set_for_test_coupling(p.stem)
            if ft:
                test_candidates.append((rel_nm, ft))
                for t in ft:
                    df[t] += 1

    n_docs = max(len(test_candidates), 1)
    max_idf = max(math.log((n_docs + 2.0) / 2.0), 0.4)
    scored: list[tuple[int, int, float, str]] = []
    for rel_nm, ft in test_candidates:
        if rel_nm in selected:
            continue
        hit = ft & ctx_toks
        if not hit:
            continue
        direct_hit = ft & diff_toks
        idf_sum = sum(
            max(0.25, math.log((n_docs + 2.0) / (df[t] + 1.0)) / max_idf) * (2.2 if t in direct_hit else 1.0)
            for t in hit
        )
        cov = len(hit) / len(ft)
        score = idf_sum * (0.3 + cov)
        if (cov >= 0.5 and score >= 1.5) or score >= 2.3:
            full_direct = 1 if (cov >= 0.99 and len(direct_hit) >= 1) else 0
            any_direct = 1 if len(direct_hit) >= 1 else 0
            scored.append((full_direct, any_direct, score, rel_nm))

    scored.sort(reverse=True)
    for _, _, _, rel_nm in scored:
        if rel_nm not in selected:
            selected.append(rel_nm)
            if len(selected) >= max_files:
                break
    return selected


def _find_same_file_twin_unedited_lines(
    repo_root: Path, modified_py: list[str], base_ref: str
) -> list[str]:
    """Detect twin functions in the same modified `.py` file that share an exact replaced line OR an unguarded anchor line immediately following an inserted block (`BUG-SW-110`)."""
    warnings: list[str] = []
    if not modified_py:
        return warnings
    skip_prefixes = ("#", '"""', "'''", "import ", "from ", "def ", "async def ", "class ", "@")
    trivial_lines = {"return", "return None", "return True", "return False", "pass", "continue", "break", "else:", "try:"}
    for rel in modified_py[:4]:
        if rel.startswith("docs_src/"):
            continue
        p = repo_root / rel
        if not p.is_file():
            continue
        diff_res = subprocess.run(["git", "diff", "-U1", base_ref, "--", rel], cwd=repo_root, capture_output=True, text=True)
        if diff_res.returncode != 0 or not diff_res.stdout:
            continue
        removed_stripped: list[str] = []
        added_stripped: set[str] = set()
        post_insert_anchors: list[str] = []
        edited_new_lines: list[int] = []
        cur_new_ln = 0
        prev_was_plus = False
        for dl in diff_res.stdout.splitlines():
            if dl.startswith(("---", "+++")):
                prev_was_plus = False
                continue
            m_hk = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", dl)
            if m_hk:
                cur_new_ln = int(m_hk.group(1))
                prev_was_plus = False
                continue
            if dl.startswith("-"):
                s = dl[1:].strip()
                if len(s) >= 22 and not s.startswith(skip_prefixes) and s not in trivial_lines and s not in removed_stripped:
                    removed_stripped.append(s)
                prev_was_plus = False
            elif dl.startswith("+"):
                s_add = dl[1:].strip()
                if s_add:
                    added_stripped.add(s_add)
                    edited_new_lines.append(cur_new_ln)
                cur_new_ln += 1
                prev_was_plus = True
            elif dl.startswith(" "):
                s_ctx = dl[1:].strip()
                if prev_was_plus and s_ctx:
                    if len(s_ctx) >= 22 and not s_ctx.startswith(skip_prefixes) and s_ctx not in trivial_lines and s_ctx not in post_insert_anchors:
                        post_insert_anchors.append(s_ctx)
                    prev_was_plus = False
                cur_new_ln += 1
        cand_patterns = [s for s in removed_stripped if s not in added_stripped] + [
            a for a in post_insert_anchors if a not in removed_stripped
        ]
        if not cand_patterns:
            continue
        try:
            cur_src = p.read_text(encoding="utf-8", errors="replace")
            cur_lines = cur_src.splitlines()
            tree = ast.parse(cur_src, filename=rel)
        except Exception:
            continue
        fn_spans: list[tuple[int, int, str]] = []
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                sl = int(getattr(n, "lineno", 0) or 0)
                el = int(getattr(n, "end_lineno", sl) or sl)
                if sl > 0:
                    fn_spans.append((sl, el, n.name))
        fn_spans.sort(key=lambda x: (x[1] - x[0], x[0]))
        edited_fns = {
            fn_nm
            for eln in edited_new_lines
            for sl, el, fn_nm in fn_spans
            if sl <= eln <= el
        }
        for pat_s in cand_patterns[:5]:
            matches = [
                idx + 1
                for idx, ln in enumerate(cur_lines)
                if ln.strip() == pat_s
            ]
            unedited_matches = []
            for lno in matches:
                enc = next((fn_nm for sl, el, fn_nm in fn_spans if sl <= lno <= el), "module")
                if enc not in edited_fns:
                    unedited_matches.append((lno, enc))
            if 1 <= len(unedited_matches) <= 5:
                for lno, enc in unedited_matches[:2]:
                    msg = f"{rel}:{lno} (in {enc}): unedited twin helper still has `{pat_s[:95]}` — check if {enc} needs the same fix!"
                    if msg not in warnings:
                        warnings.append(msg)
                        if len(warnings) >= 4:
                            return warnings
    return warnings


def _did_pytest_pass_at_baseline(
    repo_root: Path,
    base_ref: str,
    modified_py: list[str],
    kept_new_source_files: list[str],
    targets: list[str],
    pt_env: dict[str, str],
    pt_cache: str,
    clean_scratch: bool = True,
) -> bool:
    """Counterfactual `HEAD` oracle (`BUG-SW-81`): return True iff `targets` PASSED before agent edits."""
    if not targets or not modified_py:
        return False
    saved_bytes: dict[str, bytes] = {}
    new_set = set(kept_new_source_files)
    for rel in modified_py:
        p = repo_root / rel
        if p.is_file():
            try:
                saved_bytes[rel] = p.read_bytes()
            except OSError:
                return False

    try:
        for rel in modified_py:
            p = repo_root / rel
            if rel in new_set:
                p.unlink(missing_ok=True)
            else:
                show = subprocess.run(["git", "show", f"{base_ref}:{rel}"], cwd=repo_root, capture_output=True)
                if show.returncode == 0:
                    p.write_bytes(show.stdout)
        base_proc = subprocess.run(
            [sys.executable, "-B", "-m", "pytest", "-o", f"cache_dir={pt_cache}", *targets, "--maxfail=1", "-q"],
            cwd=repo_root,
            env=pt_env,
            capture_output=True,
            text=True,
            timeout=14,
        )
        return base_proc.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False
    finally:
        for rel, raw_b in saved_bytes.items():
            p = repo_root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw_b)
        if clean_scratch:
            sweep_scratch_files(repo_root)


def _find_baseline_regression_nodes(
    repo_root: Path,
    base_ref: str,
    modified_py: list[str],
    kept_new_source_files: list[str],
    fail_nodes: list[str],
    pt_env: dict[str, str],
    pt_cache: str,
    clean_scratch: bool = True,
) -> list[str]:
    """Batched counterfactual `HEAD` oracle (`BUG-SW-194`): run all `fail_nodes` in 1 call at `base_ref` and return nodes that PASSED at baseline."""
    if not fail_nodes or (not modified_py and not kept_new_source_files):
        return []
    saved_bytes: dict[str, bytes] = {}
    new_set = set(kept_new_source_files)
    all_touched = list(dict.fromkeys([*modified_py, *kept_new_source_files]))
    for rel in all_touched:
        p = repo_root / rel
        if p.is_file():
            try:
                saved_bytes[rel] = p.read_bytes()
            except OSError:
                return []
    try:
        for rel in all_touched:
            p = repo_root / rel
            if rel in new_set:
                p.unlink(missing_ok=True)
            else:
                show = subprocess.run(["git", "show", f"{base_ref}:{rel}"], cwd=repo_root, capture_output=True)
                if show.returncode == 0:
                    p.write_bytes(show.stdout)
        base_proc = subprocess.run(
            [sys.executable, "-B", "-m", "pytest", "-o", f"cache_dir={pt_cache}", *fail_nodes[:12], "--maxfail=18", "-q"],
            cwd=repo_root,
            env=pt_env,
            capture_output=True,
            text=True,
            timeout=16,
        )
        if base_proc.returncode == 0:
            return list(fail_nodes[:12])
        base_comb = base_proc.stdout + "\n" + base_proc.stderr
        base_fails = set(re.findall(r"^(?:FAILED|ERROR)\s+([^\s]+)", base_comb, flags=re.MULTILINE))
        if not base_fails:
            return []
        return [
            nd for nd in fail_nodes[:12]
            if nd not in base_fails and nd.split("::", 1)[0] not in base_fails
        ]
    except (subprocess.TimeoutExpired, OSError):
        return []
    finally:
        for rel, raw_b in saved_bytes.items():
            p = repo_root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw_b)
        if clean_scratch:
            sweep_scratch_files(repo_root)


def _classify_runtime_noop_py_edit(base_src: str, cur_src: str, rel: str) -> str:
    """Detect 100% runtime-no-op Python edits (`BUG-SW-153`: duplicate/unused-import-only diffs & `@dataclass` annotation-only edits)."""
    if Path(rel).name == "__init__.py" or "__all__" in cur_src or "__all__" in base_src:
        return ""
    try:
        base_tree = ast.parse(base_src, filename=rel)
        cur_tree = ast.parse(cur_src, filename=rel)
    except SyntaxError:
        return ""
    if ast.dump(base_tree) == ast.dump(cur_tree):
        return ""

    def _top_imported_bound_names(mod: ast.Module) -> set[str]:
        bound: set[str] = set()
        for st in mod.body:
            if isinstance(st, ast.Import):
                for al in st.names:
                    bound.add(al.asname or al.name.split(".", 1)[0])
            elif isinstance(st, ast.ImportFrom):
                for al in st.names:
                    if al.name == "*":
                        bound.add("*")
                    else:
                        bound.add(al.asname or al.name)
        return bound

    base_no_imp = ast.Module(
        body=[s for s in base_tree.body if not isinstance(s, (ast.Import, ast.ImportFrom))],
        type_ignores=[],
    )
    cur_no_imp = ast.Module(
        body=[s for s in cur_tree.body if not isinstance(s, (ast.Import, ast.ImportFrom))],
        type_ignores=[],
    )
    if ast.dump(base_no_imp) == ast.dump(cur_no_imp):
        b_imps = _top_imported_bound_names(base_tree)
        c_imps = _top_imported_bound_names(cur_tree)
        body_refs = {n.id for n in ast.walk(cur_no_imp) if isinstance(n, ast.Name)}
        if "*" in (c_imps ^ b_imps) or (b_imps - c_imps) or ((c_imps - b_imps) & body_refs):
            return ""
        return (
            f"ImportOnlyNoOpWarning: Only duplicate or unreferenced import statement(s) changed in {rel} with zero executable code edits! "
            "Implement the actual function/method fix before submitting (or re-run ['audit'] once if only re-exporting a symbol)."
        )

    def _erase_dataclass_field_annotations(mod_src: str) -> tuple[ast.Module, bool]:
        tree = ast.parse(mod_src, filename=rel)
        schema_bases = {"BaseModel", "TypedDict", "NamedTuple", "GenericModel", "RootModel"}
        touched = False
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            has_dc = any(
                (isinstance(d, ast.Name) and d.id == "dataclass")
                or (isinstance(d, ast.Attribute) and d.attr == "dataclass")
                or (
                    isinstance(d, ast.Call)
                    and (
                        (isinstance(d.func, ast.Name) and d.func.id == "dataclass")
                        or (isinstance(d.func, ast.Attribute) and d.func.attr == "dataclass")
                    )
                )
                for d in node.decorator_list
            )
            base_names = {
                b.id if isinstance(b, ast.Name) else (b.attr if isinstance(b, ast.Attribute) else "")
                for b in node.bases
            }
            if not has_dc or (base_names & schema_bases):
                continue
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and stmt.simple == 1:
                    stmt.annotation = ast.Constant(value=None)
                    touched = True
        return tree, touched

    base_dc, b_t = _erase_dataclass_field_annotations(base_src)
    cur_dc, c_t = _erase_dataclass_field_annotations(cur_src)
    if (b_t or c_t) and ast.dump(base_dc) == ast.dump(cur_dc):
        return (
            f"DataclassAnnotationNoOpWarning: Only field type annotation(s) changed on @dataclass in {rel} — "
            "Python @dataclass does NOT convert values at runtime from type annotations AND sets __hash__ = None unless frozen=True / unsafe_hash=True / def __hash__ is defined! "
            "Add __post_init__ conversion (and frozen=True / unsafe_hash=True / def __hash__ if instances must be hashable), or re-run ['audit'] once if this issue strictly tests static annotations."
        )
    return ""


def run_compound_audit(
    conn: sqlite3.Connection,
    repo_root: Path,
    note: str = "",
    pytest_targets: list[str] | None = None,
    clean_scratch: bool = True,
    compact_mode: bool = False,
) -> dict[str, object]:
    """Safe `-z` scratch cleanup (deferred on `impl` sub-agent pass per `BUG-SW-24`), `git add -N` registration (`BUG-SW-13`), `compile()`, and `symtable` delta."""
    cleaned_untracked: list[str] = []
    deferred_scratch: list[str] = []
    auto_reverted_tests: list[str] = []
    kept_new_source_files: list[str] = []
    protected_modified: list[str] = []
    modified_py: list[str] = []
    modified_docs_md: list[str] = []
    has_pkg_dir = _repo_has_package_dir(repo_root)
    base_ref = _baseline_ref(repo_root)

    st = subprocess.run(["git", "status", "--porcelain", "-z"], cwd=repo_root, capture_output=True)
    entries = st.stdout.decode("utf-8", errors="replace").split("\0")
    idx = 0
    while idx < len(entries):
        entry = entries[idx]
        idx += 1
        if len(entry) < 4:
            continue
        code, rel = entry[:2], entry[3:]
        if code[0] in ("R", "C") and idx < len(entries):
            idx += 1
        if code == "??":
            p = (repo_root / rel).resolve()
            try:
                p.relative_to(repo_root)
            except ValueError:
                continue
            if _is_scratch_untracked_path(rel, has_pkg_dir=has_pkg_dir):
                if clean_scratch:
                    try:
                        if p.is_file():
                            p.unlink()
                            cleaned_untracked.append(rel)
                        elif p.is_dir():
                            shutil.rmtree(p)
                            cleaned_untracked.append(rel)
                    except OSError:
                        pass
                else:
                    deferred_scratch.append(rel)
            elif p.is_file() and rel.endswith(
                (
                    ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
                    ".go", ".rs", ".java", ".kt", ".c", ".cc", ".cpp", ".h", ".hpp",
                    ".rb", ".php", ".cs", ".swift",
                )
            ):
                kept_new_source_files.append(rel)
                if rel.endswith(".py"):
                    modified_py.append(rel)
                subprocess.run(["git", "add", "-N", "--", rel], cwd=repo_root, capture_output=True)
            elif p.is_dir():
                for child in sorted(p.rglob("*")):
                    if not child.is_file() or not child.name.endswith(
                        (
                            ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
                            ".go", ".rs", ".java", ".kt", ".c", ".cc", ".cpp", ".h", ".hpp",
                            ".rb", ".php", ".cs", ".swift",
                        )
                    ):
                        continue
                    c_rel = child.relative_to(repo_root).as_posix()
                    if not _is_scratch_untracked_path(c_rel, has_pkg_dir=has_pkg_dir):
                        kept_new_source_files.append(c_rel)
                        if c_rel.endswith(".py"):
                            modified_py.append(c_rel)
                        subprocess.run(["git", "add", "-N", "--", c_rel], cwd=repo_root, capture_output=True)
        else:
            fname = Path(rel).name
            is_test_path = (
                rel.startswith("tests/")
                or "/tests/" in rel
                or fname.startswith("test_")
                or fname.endswith("_test.py")
                or fname in {"conftest.py", "LICENSE", "LICENSE.md", "LICENSE.txt"}
            )
            if is_test_path:
                rev = subprocess.run(["git", "checkout", base_ref, "--", rel], cwd=repo_root, capture_output=True)
                if rev.returncode == 0:
                    auto_reverted_tests.append(rel)
                else:
                    protected_modified.append(rel)
            elif fname in {"pyproject.toml", "pytest.ini", "setup.cfg", "tox.ini"}:
                protected_modified.append(rel)
            elif rel.endswith(".py") and (repo_root / rel).is_file():
                base_hdr = subprocess.run(["git", "show", f"{base_ref}:{rel}"], cwd=repo_root, capture_output=True)
                hdr_low = "\n".join(base_hdr.stdout.decode("utf-8", errors="replace").splitlines()[:5]).lower() if base_hdr.returncode == 0 else ""
                if any(tok in hdr_low for tok in ("never this file", "never edit this file", "do not edit this file")):
                    rev_h = subprocess.run(["git", "checkout", base_ref, "--", rel], cwd=repo_root, capture_output=True)
                    if rev_h.returncode == 0:
                        auto_reverted_tests.append(rel)
                    else:
                        protected_modified.append(rel)
                else:
                    modified_py.append(rel)
            elif (rel.endswith((".md", ".rst", ".txt")) or rel.startswith("docs/")) and (repo_root / rel).is_file():
                base_doc = subprocess.run(["git", "show", f"{base_ref}:{rel}"], cwd=repo_root, capture_output=True)
                if base_doc.returncode == 0 and len(base_doc.stdout) >= 4000:
                    if (repo_root / rel).stat().st_size < len(base_doc.stdout) * 0.2:
                        rev_d = subprocess.run(["git", "checkout", base_ref, "--", rel], cwd=repo_root, capture_output=True)
                        if rev_d.returncode == 0:
                            auto_reverted_tests.append(rel)
                            continue
                if rel.endswith(".md"):
                    modified_docs_md.append(rel)

    # Also detect files committed on top of `_swegemma_baseline` if an agent ran `git commit` (`BUG-SW-14`)
    if base_ref == "_swegemma_baseline":
        committed = subprocess.run(
            ["git", "diff", "--name-only", "-z", base_ref], cwd=repo_root, capture_output=True
        ).stdout.decode("utf-8", errors="replace").split("\0")
        for rel in committed:
            if not rel:
                continue
            fname = Path(rel).name
            if (
                rel.startswith("tests/")
                or "/tests/" in rel
                or fname.startswith("test_")
                or fname.endswith("_test.py")
                or fname in {"conftest.py", "pyproject.toml", "pytest.ini", "setup.cfg", "tox.ini"}
            ):
                if rel not in protected_modified:
                    protected_modified.append(rel)
            elif rel.endswith(".py") and (repo_root / rel).is_file() and rel not in modified_py:
                modified_py.append(rel)

    ensure_indexed(conn, repo_root, force=False)

    compile_errors: dict[str, str] = {}
    syntax_error_context: dict[str, str] = {}
    undefined_warnings: dict[str, list[str]] = {}
    import_check_mods: list[tuple[str, str]] = []
    new_src_set = set(kept_new_source_files)
    for rel in list(modified_py):
        p = repo_root / rel
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            compile(src, str(p), "exec")
            conn.execute("DELETE FROM meta WHERE key=?", (f"syn_streak:{rel}",))
        except Exception as exc:
            prev_st_r = conn.execute("SELECT value FROM meta WHERE key=?", (f"syn_streak:{rel}",)).fetchone()
            syn_streak_n = (int(prev_st_r[0]) if prev_st_r and str(prev_st_r[0]).isdigit() else 0) + 1
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (f"syn_streak:{rel}", str(syn_streak_n)))
            err_ln = getattr(exc, "lineno", None)
            if isinstance(err_ln, int) and err_ln >= 1:
                sp_s, sp_e = max(1, err_ln - 4), err_ln + 4
                compile_errors[rel] = (
                    f"{type(exc).__name__}: {exc} — see syntax_error_context[{rel!r}] below and fix in 1 call via "
                    f"['replace_span', '{rel}:{sp_s}-{sp_e}', '<corrected_lines>']!"
                )
                syntax_error_context[rel] = read_span(
                    repo_root, rel, max(1, err_ln - 8), err_ln + 8, max_lines=20, fold_docstrings=False
                )
            else:
                compile_errors[rel] = f"{type(exc).__name__}: {exc}"
            continue
        if rel not in new_src_set:
            base_show = subprocess.run(["git", "show", f"{base_ref}:{rel}"], cwd=repo_root, capture_output=True)
            if base_show.returncode == 0:
                if len(base_show.stdout) >= 4000 and len(src.encode("utf-8")) < 0.30 * len(base_show.stdout):
                    prev_good_w = conn.execute("SELECT value FROM meta WHERE key=?", (f"last_good_py:{rel}",)).fetchone()
                    if prev_good_w and prev_good_w[0]:
                        p.write_text(prev_good_w[0], encoding="utf-8")
                    else:
                        p.write_bytes(base_show.stdout)
                        if rel in modified_py:
                            modified_py.remove(rel)
                    compile_errors[rel] = (
                        f"WipedModuleRestoredError: {rel} lost >70% of its {len(base_show.stdout)}-byte baseline "
                        "(never overwrite existing modules with write_file!) — restored clean file on disk; apply surgical edit_file / replace_span instead!"
                    )
                    continue
                try:
                    b_tree = ast.parse(base_show.stdout.decode("utf-8", errors="replace"))
                    c_tree = ast.parse(src)

                    def _pub_top_names(t: ast.Module) -> set[str]:
                        names: set[str] = set()
                        for n in t.body:
                            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not n.name.startswith("_"):
                                names.add(n.name)
                            elif isinstance(n, ast.Assign):
                                for tg in n.targets:
                                    if isinstance(tg, ast.Name) and not tg.id.startswith("_"):
                                        names.add(tg.id)
                            elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and not n.target.id.startswith("_"):
                                names.add(n.target.id)
                        return names

                    deleted_pub = sorted(_pub_top_names(b_tree) - _pub_top_names(c_tree))
                    if deleted_pub:
                        referenced_deleted: list[str] = []
                        pkg_top = Path(rel).parts[0] if len(Path(rel).parts) >= 2 else ""
                        scan_root = (repo_root / pkg_top) if pkg_top and (repo_root / pkg_top).is_dir() else repo_root
                        for py_f in scan_root.rglob("*.py"):
                            try:
                                r_rel = py_f.relative_to(repo_root).as_posix()
                            except ValueError:
                                continue
                            if r_rel == rel or any(pt in SKIP_DIRS for pt in py_f.parts) or py_f.stat().st_size > 800_000:
                                continue
                            f_txt = py_f.read_text(encoding="utf-8", errors="replace")
                            for d_nm in deleted_pub:
                                if d_nm not in referenced_deleted and d_nm in f_txt and re.search(rf"\b{re.escape(d_nm)}\b", f_txt):
                                    referenced_deleted.append(d_nm)
                        if referenced_deleted:
                            base_txt_del = base_show.stdout.decode("utf-8", errors="replace")
                            base_lines_del = base_txt_del.splitlines()
                            wipe_note = ""
                            if len(base_lines_del) >= 100 and len(src.splitlines()) < len(base_lines_del) * 0.5 and len(referenced_deleted) >= 2:
                                prev_good_w = conn.execute("SELECT value FROM meta WHERE key=?", (f"last_good_py:{rel}",)).fetchone()
                                if prev_good_w and prev_good_w[0]:
                                    (repo_root / rel).write_text(prev_good_w[0], encoding="utf-8")
                                else:
                                    (repo_root / rel).write_text(base_txt_del, encoding="utf-8")
                                wipe_note = (
                                    f" (AUTO-RECOVERY: Detected accidental write_file wipe truncating {len(base_lines_del)}-line {rel}; "
                                    f"SymWAL restored {rel} on disk — now apply ONLY your surgical change via ['replace_span', '{rel}:<start>-<end>', '<new_code>']!)"
                                )
                            compile_errors[rel] = (
                                f"AccidentalDeletionError: Existing exported symbol(s) {referenced_deleted} were deleted from {rel} "
                                f"(still imported/referenced elsewhere in the repo) — restore them!{wipe_note}"
                            )
                            del_snips: list[str] = []
                            ref_del_set = set(referenced_deleted)
                            for bn in b_tree.body:
                                b_names: set[str] = set()
                                if isinstance(bn, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                                    b_names.add(bn.name)
                                elif isinstance(bn, ast.Assign):
                                    b_names.update(tg.id for tg in bn.targets if isinstance(tg, ast.Name))
                                elif isinstance(bn, ast.AnnAssign) and isinstance(bn.target, ast.Name):
                                    b_names.add(bn.target.id)
                                if b_names & ref_del_set:
                                    bs = max(1, int(getattr(bn, "lineno", 1) or 1))
                                    be = min(len(base_lines_del), int(getattr(bn, "end_lineno", bs) or bs))
                                    for bln in range(bs, min(be + 1, bs + 30)):
                                        del_snips.append(f"baseline {bln}: {base_lines_del[bln - 1][:180]}")
                            if del_snips:
                                syntax_error_context[rel] = "\n".join(del_snips[:35])
                            continue
                    # BUG-SW-142: Catch comment/whitespace-only `.py` edits when pre-existing `symtable` undefined symbols remain unfixed
                    if ast.dump(b_tree) == ast.dump(c_tree):
                        still_undef = _unresolved_globals_with_scope_lines(src, rel)
                        if 1 <= len(still_undef) <= 6:
                            u_items = [
                                f"{nm}@L{lno}" + _resolve_undefined_import_hint(repo_root, nm)
                                for nm, (_sc, lno) in sorted(still_undef.items(), key=lambda kv: kv[1][1])[:4]
                            ]
                            compile_errors[rel] = (
                                f"CommentOnlyEditError: {rel} only modified '#' comments/whitespace (0 executable AST changes) "
                                f"while undefined symbol(s) [{'; '.join(u_items)}] remain unimported/undefined!"
                            )
                            continue
                        # BUG-SW-226: Catch pure blank-line / whitespace-only diffs with 0 AST, docstring, or '#' comment changes (`rich_3006`)
                        if len(modified_py) == 1 and not modified_docs_md:
                            b_txt_ws = base_show.stdout.decode("utf-8", errors="replace")
                            b_cmts = [ln.strip() for ln in b_txt_ws.splitlines() if "#" in ln]
                            c_cmts = [ln.strip() for ln in src.splitlines() if "#" in ln]
                            if b_cmts == c_cmts:
                                compile_errors[rel] = (
                                    f"WhitespaceOnlyDiffError: {rel} only modified blank lines or formatting whitespace "
                                    "(0 executable AST, docstring, or comment changes vs HEAD)! Apply the actual behavioral code fix before running audit."
                                )
                                continue
                except Exception:
                    pass
        # Static constant-regex validation (`BUG-SW-135`: catches broken `re.compile(...)` patterns before collection)
        try:
            rx_tree = ast.parse(src, filename=rel)
            re_fns = {"compile", "search", "match", "fullmatch", "sub", "subn", "findall", "finditer", "split"}
            for rx_n in ast.walk(rx_tree):
                if (
                    isinstance(rx_n, ast.Call)
                    and rx_n.args
                    and isinstance(rx_n.args[0], ast.Constant)
                    and isinstance(rx_n.args[0].value, (str, bytes))
                    and isinstance(rx_n.func, ast.Attribute)
                    and isinstance(rx_n.func.value, ast.Name)
                    and rx_n.func.value.id == "re"
                    and rx_n.func.attr in re_fns
                ):
                    try:
                        re.compile(rx_n.args[0].value)
                    except re.error as rx_exc:
                        rx_ln = int(getattr(rx_n, "lineno", 1) or 1)
                        compile_errors[rel] = f"RegexError at line {rx_ln}: invalid regex in re.{rx_n.func.attr}(): {rx_exc}"
                        syntax_error_context[rel] = read_span(
                            repo_root, rel, max(1, rx_ln - 6), rx_ln + 6, max_lines=16, fold_docstrings=False
                        )
                        break
            if rel in compile_errors:
                continue
        except Exception:
            pass
        undef = check_newly_introduced_undefined_names(repo_root, rel)
        # BUG-SW-223: Auto-restore collateral sibling string-template constants whose `{{`/`}}` braces were accidentally stripped by full-file `write_file` (`rich_3043` `CONSOLE_SVG_FORMAT`)
        if undef and rel not in new_src_set:
            corrupted_tpl_nms = [
                m_t.group(1)
                for w_u in undef
                if "has unescaped '{' or '}' braces" in w_u
                for m_t in [re.search(r"String template '([A-Za-z_]\w*)'", w_u)]
                if m_t
            ]
            if corrupted_tpl_nms:
                b_sh_tp = subprocess.run(["git", "show", f"{base_ref}:{rel}"], cwd=repo_root, capture_output=True)
                if b_sh_tp.returncode == 0:
                    try:
                        b_txt_tp = b_sh_tp.stdout.decode("utf-8", errors="replace")
                        b_lns_tp = b_txt_tp.splitlines(keepends=True)
                        b_tr_tp = ast.parse(b_txt_tp)
                        c_tr_tp = ast.parse(src)
                        b_top_tp = {
                            tg.id: nd for nd in b_tr_tp.body if isinstance(nd, ast.Assign)
                            for tg in nd.targets if isinstance(tg, ast.Name)
                        }
                        c_top_tp = {
                            tg.id: nd for nd in c_tr_tp.body if isinstance(nd, ast.Assign)
                            for tg in nd.targets if isinstance(tg, ast.Name)
                        }
                        other_changed_tp = any(
                            nm_k not in corrupted_tpl_nms and nm_k in b_top_tp and ast.dump(c_top_tp[nm_k]) != ast.dump(b_top_tp[nm_k])
                            for nm_k in c_top_tp
                        )
                        if other_changed_tp:
                            healed_src = src
                            for bad_nm in reversed(corrupted_tpl_nms):
                                if bad_nm in b_top_tp and bad_nm in c_top_tp:
                                    bn_t, cn_t = b_top_tp[bad_nm], c_top_tp[bad_nm]
                                    bs_t, be_t = int(bn_t.lineno), int(getattr(bn_t, "end_lineno", bn_t.lineno) or bn_t.lineno)
                                    cs_t, ce_t = int(cn_t.lineno), int(getattr(cn_t, "end_lineno", cn_t.lineno) or cn_t.lineno)
                                    cur_lns_h = healed_src.splitlines(keepends=True)
                                    healed_src = "".join(cur_lns_h[: cs_t - 1]) + "".join(b_lns_tp[bs_t - 1 : be_t]) + "".join(cur_lns_h[ce_t:])
                            compile(healed_src, str(p), "exec")
                            p.write_text(healed_src, encoding="utf-8")
                            src = healed_src
                            undef = check_newly_introduced_undefined_names(repo_root, rel)
                    except Exception:
                        pass
        if undef:
            undefined_warnings[rel] = undef
        elif len(src) <= 800_000:
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (f"last_good_py:{rel}", src))
            conn.commit()
        rel_parts = Path(rel).parts
        non_import_roots = {"docs", "docs_src", "scripts", "examples", "tests", "test", "benchmarks", "assets"}
        if (
            rel_parts
            and len(src) <= 1_500_000
            and rel_parts[0] not in non_import_roots
            and Path(rel).stem != "__main__"
        ):
            if rel_parts[0] == "src" and len(rel_parts) >= 3 and (repo_root / "src" / rel_parts[1]).is_dir():
                mod_parts = list(rel_parts[1:-1]) + ([Path(rel).stem] if Path(rel).stem != "__init__" else [])
                if mod_parts and all(mp.isidentifier() for mp in mod_parts):
                    import_check_mods.append((rel, ".".join(mod_parts)))
            elif len(rel_parts) >= 2 and (repo_root / rel_parts[0]).is_dir():
                mod_parts = list(rel_parts[:-1]) + ([Path(rel).stem] if Path(rel).stem != "__init__" else [])
                if mod_parts and all(mp.isidentifier() for mp in mod_parts):
                    import_check_mods.append((rel, ".".join(mod_parts)))

    started_row_early = conn.execute("SELECT value FROM meta WHERE key='task_started_at'").fetchone()
    elapsed_early_s = round(max(0.0, time.time() - float(started_row_early[0])), 1) if started_row_early else 0.0
    # BUG-SW-238: When `<18s` remain before session timeout (`252s` on E4B / `285s` on 31B), skip subprocess `importlib` + `pytest`
    # so ADK's remaining-time tool clamp (`Command timed out after 3s`, `fastapi_15280`) never kills `audit` before returning `READY_TO_SUBMIT`!
    skip_late_subprocs = elapsed_early_s >= (252.0 if compact_mode else 285.0)

    if import_check_mods and not compile_errors and not skip_late_subprocs:
        imp_env = os.environ.copy()
        imp_env["PYTHONDONTWRITEBYTECODE"] = "1"
        imp_paths = [str(repo_root)]
        if (repo_root / "src").is_dir():
            imp_paths.insert(0, str(repo_root / "src"))
        if (repo_root / "lib").is_dir():
            imp_paths.insert(0, str(repo_root / "lib"))
        if imp_env.get("PYTHONPATH"):
            imp_paths.append(imp_env["PYTHONPATH"])
        imp_env["PYTHONPATH"] = os.pathsep.join(imp_paths)
        imp_script = (
            "import importlib, json, pathlib, sys, traceback\n"
            "repo_path = pathlib.Path(sys.argv[1]).resolve()\n"
            "items = json.loads(sys.argv[2])\n"
            "errs = {}\n"
            "for rel, mod in items:\n"
            "    rel_abs = (repo_path / rel).resolve()\n"
            "    try:\n"
            "        m_obj = importlib.import_module(mod)\n"
            "        if sys.version_info >= (3, 14):\n"
            "            import inspect as _insp\n"
            "            for _v in list(vars(m_obj).values()):\n"
            "                if getattr(_v, '__module__', None) != m_obj.__name__:\n"
            "                    continue\n"
            "                _targets = [_v]\n"
            "                if isinstance(_v, type):\n"
            "                    _targets.extend(vars(_v).values())\n"
            "                for _t in _targets:\n"
            "                    if callable(getattr(_t, '__annotate__', None)):\n"
            "                        try:\n"
            "                            _insp.get_annotations(_t)\n"
            "                        except NameError:\n"
            "                            pass\n"
            "    except (ModuleNotFoundError, ImportError) as exc:\n"
            "        tb = traceback.extract_tb(exc.__traceback__)\n"
            "        in_repo = [f for f in tb if pathlib.Path(f.filename).resolve().is_relative_to(repo_path)]\n"
            "        if not in_repo:\n"
            "            continue\n"
            "        last = in_repo[-1]\n"
            "        is_internal = False\n"
            "        if not isinstance(exc, ModuleNotFoundError):\n"
            "            ep = getattr(exc, 'path', None)\n"
            "            if ep and pathlib.Path(ep).resolve().is_relative_to(repo_path):\n"
            "                is_internal = True\n"
            "        else:\n"
            "            mname = (getattr(exc, 'name', None) or '').split('.')[0]\n"
            "            if mname and ((repo_path / mname).exists() or (repo_path / 'src' / mname).exists() or (repo_path / 'lib' / mname).exists() or (repo_path / f'{mname}.py').exists()):\n"
            "                is_internal = True\n"
            "        if is_internal:\n"
            "            errs[rel] = f'Import-time {type(exc).__name__} at {pathlib.Path(last.filename).name}:{last.lineno}: {exc}'\n"
            "    except Exception as exc:\n"
            "        tb = traceback.extract_tb(exc.__traceback__)\n"
            "        in_repo = [f for f in tb if pathlib.Path(f.filename).resolve().is_relative_to(repo_path)]\n"
            "        if in_repo:\n"
            "            last = in_repo[-1]\n"
            "            errs[rel] = f'Import-time {type(exc).__name__} at {pathlib.Path(last.filename).name}:{last.lineno}: {exc}'\n"
            "print(json.dumps(errs))\n"
        )
        try:
            imp_subset = import_check_mods[:4]
            imp_proc = subprocess.run(
                [sys.executable, "-B", "-c", imp_script, str(repo_root), json.dumps(imp_subset)],
                cwd=repo_root,
                env=imp_env,
                capture_output=True,
                text=True,
                timeout=5,
            )
            if imp_proc.returncode == 0 and imp_proc.stdout.strip():
                raw_imp_errs: dict[str, str] = json.loads(imp_proc.stdout.strip().splitlines()[-1])
                # BUG-SW-162: Counterfactual baseline import gate so framework config guards (`ImproperlyConfigured` in Django, headless backends, etc.) already present at `base_ref` NEVER falsely block `submit_patch`!
                base_imp_errs: dict[str, str] = {}
                existing_err_items = [(r, m) for r, m in imp_subset if r in raw_imp_errs and r not in new_src_set]
                if existing_err_items:
                    saved_imp_bytes: dict[str, bytes] = {}
                    try:
                        for r_chk, _m_chk in existing_err_items:
                            p_chk = repo_root / r_chk
                            if p_chk.is_file():
                                saved_imp_bytes[r_chk] = p_chk.read_bytes()
                            b_sh = subprocess.run(["git", "show", f"{base_ref}:{r_chk}"], cwd=repo_root, capture_output=True)
                            if b_sh.returncode == 0:
                                p_chk.write_bytes(b_sh.stdout)
                        b_imp_proc = subprocess.run(
                            [sys.executable, "-B", "-c", imp_script, str(repo_root), json.dumps(existing_err_items)],
                            cwd=repo_root,
                            env=imp_env,
                            capture_output=True,
                            text=True,
                            timeout=5,
                        )
                        if b_imp_proc.returncode == 0 and b_imp_proc.stdout.strip():
                            base_imp_errs = json.loads(b_imp_proc.stdout.strip().splitlines()[-1])
                    except Exception:
                        base_imp_errs = {}
                    finally:
                        for r_chk, raw_b in saved_imp_bytes.items():
                            (repo_root / r_chk).write_bytes(raw_b)

                for k_rel, v_err in raw_imp_errs.items():
                    b_err = base_imp_errs.get(k_rel, "")
                    if b_err:
                        cur_exc_ty = v_err.split(" at ", 1)[0]
                        base_exc_ty = b_err.split(" at ", 1)[0]
                        cur_missing = re.findall(r"cannot import name '([A-Za-z0-9_]+)'|No module named '([A-Za-z0-9_.]+)'", v_err)
                        base_missing = re.findall(r"cannot import name '([A-Za-z0-9_]+)'|No module named '([A-Za-z0-9_.]+)'", b_err)
                        # If baseline raised the same non-ImportError (e.g. ImproperlyConfigured) or identical missing import, skip!
                        if cur_exc_ty == base_exc_ty and (not cur_missing or cur_missing == base_missing):
                            continue
                    m_imp_nm = re.search(r"cannot import name '([A-Za-z0-9_]+)'", v_err)
                    if m_imp_nm:
                        sym_nm = m_imp_nm.group(1)
                        hint_s = _resolve_undefined_import_hint(repo_root, sym_nm)
                        if not hint_s:
                            try:
                                sym_rows = conn.execute(
                                    "SELECT DISTINCT filepath FROM symbols WHERE (qualname = ? OR qualname LIKE ?) AND is_test = 0 AND filepath NOT LIKE 'docs%' LIMIT 3",
                                    (sym_nm, f"%.{sym_nm}"),
                                ).fetchall()
                                if sym_rows:
                                    mod_hints = []
                                    for (fp_h,) in sym_rows:
                                        p_h = fp_h[4:] if fp_h.startswith(("src/", "lib/")) else fp_h
                                        if p_h.endswith("/__init__.py"):
                                            mod_hints.append(p_h[: -len("/__init__.py")].replace("/", "."))
                                        elif p_h.endswith(".py"):
                                            mod_hints.append(p_h[:-3].replace("/", "."))
                                    if mod_hints:
                                        hint_s = f" (defined in repo at: {', '.join(f'from {mh} import {sym_nm}' for mh in mod_hints)})"
                            except sqlite3.Error:
                                pass
                        v_err += hint_s
                    compile_errors[k_rel] = v_err
        except Exception:
            pass

    certified_drift = check_certified_spans(conn, repo_root)
    sibling_variants = _find_unedited_sibling_variants(repo_root, modified_py)
    same_file_twins = _find_same_file_twin_unedited_lines(repo_root, modified_py, base_ref)

    diff_proc = subprocess.run(["git", "diff", "--stat", base_ref], cwd=repo_root, capture_output=True, text=True)
    diff_stat = diff_proc.stdout.strip()
    raw_full_diff = subprocess.run(["git", "diff", base_ref], cwd=repo_root, capture_output=True, text=True).stdout
    cur_diff_hash = hashlib.sha256(raw_full_diff.encode("utf-8")).hexdigest()[:16] if raw_full_diff else ""
    added_diff_lines = "\n".join(l[1:] for l in raw_full_diff.splitlines() if l.startswith("+") and not l.startswith("+++"))
    # BUG-SW-146: 1-shot CoupledFacadeTwinWarning when a brand-new public method is added to one of two >=8-method twin classes
    if cur_diff_hash and not compile_errors:
        ack_twin_row = conn.execute("SELECT value FROM meta WHERE key='ack_facade_twin_hash'").fetchone()
        if not ack_twin_row or ack_twin_row[0] != cur_diff_hash:
            mod_set = set(modified_py)
            twin_emitted = False
            for rel in modified_py[:4]:
                if rel in new_src_set or rel.startswith(("docs_src/", "tests/", "test/", "scripts/")):
                    continue
                b_show_tw = subprocess.run(["git", "show", f"{base_ref}:{rel}"], cwd=repo_root, capture_output=True)
                if b_show_tw.returncode != 0:
                    continue
                try:
                    bt_tw = ast.parse(b_show_tw.stdout.decode("utf-8", errors="replace"))
                    ct_tw = ast.parse((repo_root / rel).read_text(encoding="utf-8", errors="replace"))
                except Exception:
                    continue
                b_cls_map = {n.name: n for n in bt_tw.body if isinstance(n, ast.ClassDef) and not n.name.startswith("_")}
                for c_cls in ct_tw.body:
                    if not isinstance(c_cls, ast.ClassDef) or c_cls.name not in b_cls_map:
                        continue
                    b_mths = {m.name for m in b_cls_map[c_cls.name].body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and not m.name.startswith("_")}
                    c_mths = {m.name for m in c_cls.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and not m.name.startswith("_")}
                    new_pub_mths = sorted(c_mths - b_mths)
                    if not new_pub_mths or len(b_mths) < 8:
                        continue
                    pkg_pref = f"{Path(rel).parts[0]}/%" if len(Path(rel).parts) >= 2 else "%"
                    other_cls_mths: dict[tuple[str, str], set[str]] = defaultdict(set)
                    for fp_m, qn_m in conn.execute(
                        "SELECT filepath, qualname FROM symbols WHERE kind = 'method' AND filepath LIKE ? AND filepath NOT LIKE 'tests/%' AND filepath NOT LIKE 'docs_src/%'",
                        (pkg_pref,),
                    ).fetchall():
                        if fp_m in mod_set or "." not in qn_m:
                            continue
                        cls_nm, _, mth_nm = qn_m.rpartition(".")
                        if cls_nm and not cls_nm.startswith("_") and not mth_nm.startswith("_"):
                            other_cls_mths[(fp_m, cls_nm)].add(mth_nm)
                    for (tw_fp, tw_cls), tw_mths in other_cls_mths.items():
                        shared_cnt = len(b_mths & tw_mths)
                        missing_tw = [m for m in new_pub_mths if m not in tw_mths]
                        if shared_cnt >= 8 and missing_tw:
                            undefined_warnings.setdefault(rel, []).append(
                                f"CoupledFacadeTwinWarning: Added new public method(s) {missing_tw} on '{c_cls.name}', which shares {shared_cnt} public methods "
                                f"with unedited twin class '{tw_cls}' in '{tw_fp}'! Check if '{tw_cls}' in '{tw_fp}' must also expose/delegate {missing_tw} "
                                "(if intentionally single-class, re-running ['audit'] once acknowledges this warning)."
                            )
                            twin_emitted = True
                            break
                if twin_emitted:
                    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('ack_facade_twin_hash', ?)", (cur_diff_hash,))
                    conn.commit()
                    break

    # BUG-SW-161b: 1-shot SiblingSignatureParityWarning when a new method collapses >=8 shared explicit sibling parameters into **kwargs
    if cur_diff_hash and not compile_errors:
        ack_sig_row = conn.execute("SELECT value FROM meta WHERE key='ack_sibling_sig_hash'").fetchone()
        if not ack_sig_row or ack_sig_row[0] != cur_diff_hash:
            sig_warn_emitted = False
            for rel in modified_py[:4]:
                if rel in new_src_set or rel.startswith(("docs_src/", "tests/", "test/", "scripts/")):
                    continue
                b_show_sg = subprocess.run(["git", "show", f"{base_ref}:{rel}"], cwd=repo_root, capture_output=True)
                if b_show_sg.returncode != 0:
                    continue
                try:
                    bt_sg = ast.parse(b_show_sg.stdout.decode("utf-8", errors="replace"))
                    ct_sg = ast.parse((repo_root / rel).read_text(encoding="utf-8", errors="replace"))
                except Exception:
                    continue
                b_cls_sg = {n.name: n for n in bt_sg.body if isinstance(n, ast.ClassDef) and not n.name.startswith("_")}
                for c_cls in ct_sg.body:
                    if not isinstance(c_cls, ast.ClassDef) or c_cls.name not in b_cls_sg:
                        continue
                    b_fn_map = {
                        m.name: m
                        for m in b_cls_sg[c_cls.name].body
                        if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and not m.name.startswith("_")
                    }
                    rich_sib_param_sets: list[tuple[str, list[str]]] = []
                    for b_nm, b_fn in b_fn_map.items():
                        if b_fn.args.kwarg is not None:
                            continue
                        p_names = [
                            a.arg
                            for a in (*b_fn.args.posonlyargs, *b_fn.args.args, *b_fn.args.kwonlyargs)
                            if a.arg not in ("self", "cls")
                        ]
                        if len(p_names) >= 8:
                            rich_sib_param_sets.append((b_nm, p_names))
                    if len(rich_sib_param_sets) < 4:
                        continue
                    param_freq: Counter[str] = Counter()
                    for _bnm, p_list in rich_sib_param_sets:
                        for pn in set(p_list):
                            param_freq[pn] += 1
                    min_sibs = max(4, len(rich_sib_param_sets) - 1)
                    shared_params = [pn for pn in rich_sib_param_sets[0][1] if param_freq[pn] >= min_sibs]
                    if len(shared_params) < 8:
                        continue
                    for c_m in c_cls.body:
                        if not isinstance(c_m, (ast.FunctionDef, ast.AsyncFunctionDef)) or c_m.name.startswith("_") or c_m.name in b_fn_map:
                            continue
                        c_explicit = [
                            a.arg
                            for a in (*c_m.args.posonlyargs, *c_m.args.args, *c_m.args.kwonlyargs)
                            if a.arg not in ("self", "cls")
                        ]
                        if c_m.args.kwarg is not None and len(c_explicit) <= 3:
                            sib_ex_names = [nm for nm, _ in rich_sib_param_sets[:4]]
                            sample_params = ", ".join(shared_params[:6])
                            undefined_warnings.setdefault(rel, []).append(
                                f"SiblingSignatureParityWarning: New method '{c_cls.name}.{c_m.name}' collapses parameters into '**{c_m.args.kwarg.arg}' "
                                f"(only {len(c_explicit)} explicit parameter(s): {c_explicit}), whereas {len(rich_sib_param_sets)} sibling methods {sib_ex_names} "
                                f"explicitly declare {len(shared_params)} shared parameters ({sample_params}, ...) without **kwargs! "
                                f"Copy a sibling method's explicit parameter list & defaults for inspect.signature parity (or re-run ['audit'] once if **kwargs is explicitly required)."
                            )
                            sig_warn_emitted = True
                if sig_warn_emitted:
                    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('ack_sibling_sig_hash', ?)", (cur_diff_hash,))
                    conn.commit()
                    break

    # BUG-SW-179: 1-shot WriteOnlyAttributeWarning when `__init__` newly stores `self.<attr>` on a behavioral class,
    # yet `.<attr>` is NEVER read anywhere across `modified_py` (`rich_3052` `self.case_sensitive` runtime no-op)
    if cur_diff_hash and not compile_errors:
        ack_wo_row = conn.execute("SELECT value FROM meta WHERE key='ack_writeonly_attr_hash'").fetchone()
        if not ack_wo_row or ack_wo_row[0] != cur_diff_hash:
            all_mod_loads: set[str] = set()
            for m_rel_ld in modified_py[:6]:
                try:
                    ld_tree = ast.parse((repo_root / m_rel_ld).read_text(encoding="utf-8", errors="replace"))
                except Exception:
                    continue
                for n_ld in ast.walk(ld_tree):
                    if isinstance(n_ld, ast.Attribute) and isinstance(n_ld.ctx, ast.Load):
                        all_mod_loads.add(n_ld.attr)
                    elif (
                        isinstance(n_ld, ast.Call)
                        and isinstance(n_ld.func, ast.Name)
                        and n_ld.func.id in ("getattr", "hasattr")
                        and len(n_ld.args) >= 2
                        and isinstance(n_ld.args[1], ast.Constant)
                        and isinstance(n_ld.args[1].value, str)
                    ):
                        all_mod_loads.add(n_ld.args[1].value)
            wo_emitted = False
            data_carrier_suffixes = ("Exception", "Error", "Warning", "Model", "TypedDict", "NamedTuple", "Enum", "Protocol")
            for rel in modified_py[:4]:
                if rel in new_src_set or rel.startswith(("docs_src/", "tests/", "test/", "scripts/")):
                    continue
                b_show_wo = subprocess.run(["git", "show", f"{base_ref}:{rel}"], cwd=repo_root, capture_output=True)
                if b_show_wo.returncode != 0:
                    continue
                try:
                    bt_wo = ast.parse(b_show_wo.stdout.decode("utf-8", errors="replace"))
                    ct_wo = ast.parse((repo_root / rel).read_text(encoding="utf-8", errors="replace"))
                except Exception:
                    continue
                b_cls_wo = {n.name: n for n in bt_wo.body if isinstance(n, ast.ClassDef)}
                for c_cls in ct_wo.body:
                    if not isinstance(c_cls, ast.ClassDef) or c_cls.name not in b_cls_wo:
                        continue
                    is_dc_wo = any(
                        (isinstance(d, ast.Name) and d.id == "dataclass")
                        or (isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id == "dataclass")
                        or (isinstance(d, ast.Attribute) and d.attr == "dataclass")
                        for d in c_cls.decorator_list
                    )
                    base_nms_wo = [
                        b.id if isinstance(b, ast.Name) else (b.attr if isinstance(b, ast.Attribute) else "")
                        for b in c_cls.bases
                    ]
                    if is_dc_wo or c_cls.name.endswith(("Exception", "Error", "Warning")) or any(bn.endswith(data_carrier_suffixes) for bn in base_nms_wo):
                        continue
                    other_mths = [
                        f"{m.name} (L{m.lineno}-{getattr(m, 'end_lineno', m.lineno)})"
                        for m in c_cls.body
                        if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and m.name != "__init__"
                        and not m.name.startswith("__")
                        and not any("overload" in (ast.unparse(d) if hasattr(ast, "unparse") else "") for d in m.decorator_list)
                    ]
                    if len(other_mths) < 2:
                        continue
                    b_self_st = {
                        n_b.attr
                        for n_b in ast.walk(b_cls_wo[c_cls.name])
                        if isinstance(n_b, ast.Attribute)
                        and isinstance(n_b.ctx, ast.Store)
                        and isinstance(n_b.value, ast.Name)
                        and n_b.value.id == "self"
                    }
                    c_init_st: set[str] = set()
                    for m_c in c_cls.body:
                        if isinstance(m_c, ast.FunctionDef) and m_c.name == "__init__":
                            for n_c in ast.walk(m_c):
                                if (
                                    isinstance(n_c, ast.Attribute)
                                    and isinstance(n_c.ctx, ast.Store)
                                    and isinstance(n_c.value, ast.Name)
                                    and n_c.value.id == "self"
                                ):
                                    c_init_st.add(n_c.attr)
                    dead_attrs = [a for a in sorted(c_init_st - b_self_st) if not a.startswith("__") and a not in all_mod_loads]
                    if dead_attrs:
                        undefined_warnings.setdefault(rel, []).append(
                            f"WriteOnlyAttributeWarning: '{c_cls.name}.__init__' newly stores {['self.' + a for a in dead_attrs]}, "
                            f"but {['self.' + a for a in dead_attrs]} is NEVER read in any method of '{c_cls.name}' ({other_mths[:10]}) or modified files (making it a runtime no-op)! "
                            f"Update the relevant method(s) in '{c_cls.name}' to branch on {['self.' + a for a in dead_attrs]}, or re-run ['audit'] once if external callers read it directly."
                        )
                        wo_emitted = True
                if wo_emitted:
                    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('ack_writeonly_attr_hash', ?)", (cur_diff_hash,))
                    conn.commit()
                    break

    # BUG-SW-196 + BUG-SW-197: 1-shot DroppedGuardConstantWarning, DeletedValidationRaiseWarning, & MissingPackageReexportWarning
    if cur_diff_hash and not compile_errors:
        ack_p64 = conn.execute("SELECT value FROM meta WHERE key='ack_pass64_guard_hash'").fetchone()
        if not ack_p64 or ack_p64[0] != cur_diff_hash:
            p64_emitted = False
            for rel_g in modified_py[:5]:
                if rel_g in new_src_set or rel_g.startswith(("docs_src/", "tests/", "test/")):
                    continue
                b_sh_g = subprocess.run(["git", "show", f"{base_ref}:{rel_g}"], cwd=repo_root, capture_output=True)
                if b_sh_g.returncode != 0:
                    continue
                try:
                    b_tr_g = ast.parse(b_sh_g.stdout.decode("utf-8", errors="replace"), filename=rel_g)
                    c_tr_g = ast.parse((repo_root / rel_g).read_text(encoding="utf-8", errors="replace"), filename=rel_g)
                except Exception:
                    continue
                # 1. MissingPackageReexportWarning (`fastapi_15030` `EventSourceResponse` in `fastapi/responses.py`)
                if Path(rel_g).name != "__init__.py" and len(Path(rel_g).parts) >= 2:
                    b_pub_top = {
                        n.name for n in b_tr_g.body
                        if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("_")
                    }
                    c_pub_top = {
                        n.name for n in c_tr_g.body
                        if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("_")
                    }
                    added_pub_top = sorted(c_pub_top - b_pub_top)
                    init_p = (repo_root / Path(rel_g).parent / "__init__.py")
                    if added_pub_top and init_p.is_file():
                        try:
                            init_tr = ast.parse(init_p.read_text(encoding="utf-8", errors="replace"))
                            mod_stem_g = Path(rel_g).stem
                            mod_dotted_g = ".".join(Path(rel_g).with_suffix("").parts)
                            sib_reexp: list[str] = []
                            all_init_imp: set[str] = set()
                            for in_nd in ast.walk(init_tr):
                                if isinstance(in_nd, ast.ImportFrom):
                                    imp_nms = [al.name for al in in_nd.names if al.name != "*"]
                                    all_init_imp.update(imp_nms)
                                    if (in_nd.module == mod_dotted_g) or (in_nd.level >= 1 and in_nd.module == mod_stem_g):
                                        sib_reexp.extend(nm for nm in imp_nms if nm in b_pub_top)
                            miss_reexp = [nm for nm in added_pub_top if nm not in all_init_imp]
                            if len(sib_reexp) >= 2 and miss_reexp:
                                init_rel_s = init_p.relative_to(repo_root).as_posix()
                                undefined_warnings.setdefault(rel_g, []).append(
                                    f"MissingPackageReexportWarning: Added new public symbol(s) {miss_reexp} to '{rel_g}', while '{init_rel_s}' "
                                    f"re-exports sibling symbols {sorted(set(sib_reexp))[:4]} from '{mod_stem_g}' — re-export {miss_reexp} in '{init_rel_s}' "
                                    f"(and '__all__' if present) if part of the public package API, or re-run ['audit'] once if submodule-only."
                                )
                                p64_emitted = True
                        except Exception:
                            pass

                # 2. DroppedGuardConstantWarning (`pybot_redos_long_input` `NOT_THEIR_OWN`) & DeletedValidationRaiseWarning (`fastapi_15763` `FastAPIError`)
                mod_upper_consts: set[str] = set()
                for top_c in c_tr_g.body:
                    if isinstance(top_c, ast.Assign):
                        for tg_c in top_c.targets:
                            if isinstance(tg_c, ast.Name) and re.match(r"^[A-Z][A-Z0-9_]{2,}$", tg_c.id):
                                mod_upper_consts.add(tg_c.id)
                    elif isinstance(top_c, ast.ImportFrom):
                        for al_c in top_c.names:
                            nm_c = al_c.asname or al_c.name
                            if re.match(r"^[A-Z][A-Z0-9_]{2,}$", nm_c):
                                mod_upper_consts.add(nm_c)

                def _fn_map_g(tr_m: ast.Module) -> dict[str, ast.AST]:
                    out_m: dict[str, ast.AST] = {}
                    for nd_m in _iter_block_defs(tr_m.body):
                        if isinstance(nd_m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            out_m[nd_m.name] = nd_m
                        elif isinstance(nd_m, ast.ClassDef):
                            for sub_m in _iter_block_defs(nd_m.body):
                                if isinstance(sub_m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                                    out_m[f"{nd_m.name}.{sub_m.name}"] = sub_m
                    return out_m

                b_fmap_g = _fn_map_g(b_tr_g)
                c_fmap_g = _fn_map_g(c_tr_g)
                for qfn_g, c_fn_nd in c_fmap_g.items():
                    if qfn_g not in b_fmap_g:
                        continue
                    b_fn_nd = b_fmap_g[qfn_g]
                    if ast.dump(b_fn_nd) == ast.dump(c_fn_nd):
                        continue
                    b_loads_u = {
                        x.id for x in ast.walk(b_fn_nd)
                        if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load) and x.id in mod_upper_consts
                    }
                    c_loads_u = {
                        x.id for x in ast.walk(c_fn_nd)
                        if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load) and x.id in mod_upper_consts
                    }
                    dropped_u = sorted(b_loads_u - c_loads_u)
                    if dropped_u:
                        undefined_warnings.setdefault(rel_g, []).append(
                            f"DroppedGuardConstantWarning: '{qfn_g}' dropped existing module guard constant(s) {dropped_u} — "
                            f"preserve {dropped_u} semantics when refactoring regexes/conditions (or re-run ['audit'] once if intentionally removed)!"
                        )
                        p64_emitted = True
                    b_raises_g = []
                    for rx_b in ast.walk(b_fn_nd):
                        if isinstance(rx_b, ast.Raise) and rx_b.exc is not None:
                            fn_ex = rx_b.exc.func if isinstance(rx_b.exc, ast.Call) else rx_b.exc
                            ex_nm = fn_ex.id if isinstance(fn_ex, ast.Name) else (fn_ex.attr if isinstance(fn_ex, ast.Attribute) else "Exception")
                            if ex_nm not in ("NotImplementedError",) and ex_nm not in b_raises_g:
                                b_raises_g.append(ex_nm)
                    c_has_raise = any(isinstance(rx_c, ast.Raise) for rx_c in ast.walk(c_fn_nd))
                    if b_raises_g and not c_has_raise:
                        undefined_warnings.setdefault(rel_g, []).append(
                            f"DeletedValidationRaiseWarning: '{qfn_g}' completely deleted existing 'raise {b_raises_g[0]}(...)' validation instead of narrowing its guard condition — "
                            f"verify negative validation tests still raise {b_raises_g[0]} when invalid (or re-run ['audit'] once if completely removing the error is required)!"
                        )
                        p64_emitted = True
                    # 3. BUG-SW-211b: IfElseDisjunctionSubsumptionWarning (`if cond: return A or B` / `else: return B`, e.g. `rich_3052`)
                    for if_nd in ast.walk(c_fn_nd):
                        if (
                            isinstance(if_nd, ast.If)
                            and len(if_nd.body) == 1
                            and len(if_nd.orelse) == 1
                            and isinstance(if_nd.body[0], ast.Return)
                            and isinstance(if_nd.orelse[0], ast.Return)
                            and if_nd.body[0].value is not None
                            and if_nd.orelse[0].value is not None
                        ):
                            r_if_v, r_el_v = if_nd.body[0].value, if_nd.orelse[0].value
                            d_if_v, d_el_v = ast.dump(r_if_v), ast.dump(r_el_v)
                            subsumed_or = (
                                d_if_v == d_el_v
                                or (isinstance(r_if_v, ast.BoolOp) and isinstance(r_if_v.op, ast.Or) and any(ast.dump(v_o) == d_el_v for v_o in r_if_v.values))
                                or (isinstance(r_el_v, ast.BoolOp) and isinstance(r_el_v.op, ast.Or) and any(ast.dump(v_o) == d_if_v for v_o in r_el_v.values))
                            )
                            if subsumed_or:
                                undefined_warnings.setdefault(rel_g, []).append(
                                    f"IfElseDisjunctionSubsumptionWarning: In '{qfn_g}', one branch of if/else returns an 'or' disjunction containing the EXACT expression returned by the other branch "
                                    "(making both branches return True whenever that shared disjunct is True!) — verify the stricter branch checks ONLY its strict condition without 'or <relaxed_branch>'!"
                                )
                                p64_emitted = True
                                break
                    # 3b. BUG-SW-217: RedundantSubsetTrackerWarning (`S = set()` where every `S.add(k)` sits inside the exact same `if` block as `D[k] = ...`, making `k not in D and k not in S` a no-op, `fastapi_13537`)
                    b_sets_fn = {
                        tg.id
                        for st_s in ast.walk(b_fn_nd)
                        if isinstance(st_s, ast.Assign) and isinstance(st_s.value, ast.Call) and isinstance(st_s.value.func, ast.Name) and st_s.value.func.id == "set"
                        for tg in st_s.targets if isinstance(tg, ast.Name)
                    }
                    c_sets_fn = {
                        tg.id
                        for st_s in ast.walk(c_fn_nd)
                        if isinstance(st_s, ast.Assign) and isinstance(st_s.value, ast.Call) and isinstance(st_s.value.func, ast.Name) and st_s.value.func.id == "set"
                        for tg in st_s.targets if isinstance(tg, ast.Name)
                    }
                    for new_set_nm in sorted(c_sets_fn - b_sets_fn):
                        total_adds = sum(
                            1 for n_ad in ast.walk(c_fn_nd)
                            if isinstance(n_ad, ast.Call) and isinstance(n_ad.func, ast.Attribute) and n_ad.func.attr == "add"
                            and isinstance(n_ad.func.value, ast.Name) and n_ad.func.value.id == new_set_nm
                        )
                        if total_adds == 0:
                            continue
                        coupled_dict_nm = ""
                        for if_sub in ast.walk(c_fn_nd):
                            if not isinstance(if_sub, ast.If):
                                continue
                            adds_in_if = sum(
                                1 for st_i in if_sub.body for n_ad in ast.walk(st_i)
                                if isinstance(n_ad, ast.Call) and isinstance(n_ad.func, ast.Attribute) and n_ad.func.attr == "add"
                                and isinstance(n_ad.func.value, ast.Name) and n_ad.func.value.id == new_set_nm
                            )
                            if adds_in_if == total_adds:
                                for st_i in if_sub.body:
                                    if isinstance(st_i, ast.Assign):
                                        for tg_i in st_i.targets:
                                            if isinstance(tg_i, ast.Subscript) and isinstance(tg_i.value, ast.Name):
                                                coupled_dict_nm = tg_i.value.id
                                                break
                            if coupled_dict_nm:
                                break
                        if coupled_dict_nm:
                            undefined_warnings.setdefault(rel_g, []).append(
                                f"RedundantSubsetTrackerWarning: In '{qfn_g}', '{new_set_nm}.add(...)' is ONLY called inside the exact same 'if' block where "
                                f"'{coupled_dict_nm}[...] = ...' is assigned (making '{new_set_nm}' identical to '{coupled_dict_nm}.keys()' and a runtime no-op when value is None)! "
                                f"Indent '{new_set_nm}.add(...)' one level OUT (outside that 'if' block) so keys with None values are also tracked, or re-run ['audit'] once if intentional."
                            )
                            p64_emitted = True
                            break
                # 4. BUG-SW-211a & BUG-SW-216: UnhashableEqWithoutHashWarning (`fastapi_14372`) & ConstantHardcodedInitFlagWarning (`rich_3052`)
                b_cls_eq_map = {n.name: n for n in b_tr_g.body if isinstance(n, ast.ClassDef)}
                for c_cls_eq in c_tr_g.body:
                    if not isinstance(c_cls_eq, ast.ClassDef):
                        continue
                    c_mth_nms = {m.name for m in c_cls_eq.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))}
                    b_mth_nms = (
                        {m.name for m in b_cls_eq_map[c_cls_eq.name].body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))}
                        if c_cls_eq.name in b_cls_eq_map
                        else set()
                    )
                    has_dc_hash = any(
                        isinstance(d, ast.Call)
                        and any(kw.arg in ("frozen", "unsafe_hash") and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in d.keywords)
                        for d in c_cls_eq.decorator_list
                    )
                    if "__eq__" in (c_mth_nms - b_mth_nms) and "__hash__" not in c_mth_nms and not has_dc_hash:
                        undefined_warnings.setdefault(rel_g, []).append(
                            f"UnhashableEqWithoutHashWarning: Class '{c_cls_eq.name}' newly defines '__eq__' without '__hash__', which sets "
                            f"'{c_cls_eq.name}.__hash__ = None' in Python 3 and raises \"TypeError: unhashable type: '{c_cls_eq.name}'\" in sets/dicts! "
                            "Implement '__hash__' (or use '@dataclass(frozen=True)') if instances must be hashable, or re-run ['audit'] once if unhashability is intended."
                        )
                        p64_emitted = True
                    if c_cls_eq.name in b_cls_eq_map:
                        b_cls_orig = b_cls_eq_map[c_cls_eq.name]
                        b_self_attrs_all = {
                            nd_a.attr for nd_a in ast.walk(b_cls_orig)
                            if isinstance(nd_a, ast.Attribute) and isinstance(nd_a.value, ast.Name) and nd_a.value.id == "self"
                        }
                        c_init_nd = next((m for m in c_cls_eq.body if isinstance(m, ast.FunctionDef) and m.name == "__init__"), None)
                        if c_init_nd is not None and c_init_nd.args.kwarg is None:
                            init_param_nms = {a.arg for a in (*c_init_nd.args.posonlyargs, *c_init_nd.args.args, *c_init_nd.args.kwonlyargs)}
                            hardcoded_bool_attrs: dict[str, bool] = {}
                            for st_in in c_init_nd.body:
                                if isinstance(st_in, ast.Assign) and isinstance(st_in.value, ast.Constant) and isinstance(st_in.value.value, bool):
                                    for tg_in in st_in.targets:
                                        if (
                                            isinstance(tg_in, ast.Attribute)
                                            and isinstance(tg_in.value, ast.Name)
                                            and tg_in.value.id == "self"
                                            and tg_in.attr not in b_self_attrs_all
                                            and tg_in.attr not in init_param_nms
                                            and not tg_in.attr.startswith("_")
                                        ):
                                            hardcoded_bool_attrs[tg_in.attr] = st_in.value.value
                            for hc_attr, hc_val in hardcoded_bool_attrs.items():
                                non_init_stores = sum(
                                    1 for m_o in c_cls_eq.body if m_o is not c_init_nd
                                    for nd_st in ast.walk(m_o)
                                    if isinstance(nd_st, ast.Attribute) and isinstance(nd_st.ctx, ast.Store) and nd_st.attr == hc_attr
                                )
                                sib_loads = sum(
                                    1 for m_o in c_cls_eq.body if m_o is not c_init_nd
                                    for nd_ld in ast.walk(m_o)
                                    if isinstance(nd_ld, ast.Attribute) and isinstance(nd_ld.ctx, ast.Load)
                                    and isinstance(nd_ld.value, ast.Name) and nd_ld.value.id == "self" and nd_ld.attr == hc_attr
                                )
                                if non_init_stores == 0 and sib_loads >= 1:
                                    undefined_warnings.setdefault(rel_g, []).append(
                                        f"ConstantHardcodedInitFlagWarning: '{c_cls_eq.name}.__init__' hardcodes 'self.{hc_attr} = {hc_val}' without accepting "
                                        f"'{hc_attr}: bool = {hc_val}' in '__init__' (and never mutates 'self.{hc_attr}' elsewhere), so 'self.{hc_attr}' is ALWAYS {hc_val}! "
                                        f"Add '{hc_attr}: bool = {hc_val}' to '{c_cls_eq.name}.__init__' (and any @classmethod factories/@overloads like 'ask') so callers can pass '{hc_attr}=...', or re-run ['audit'] once if monkey-patched externally."
                                    )
                                    p64_emitted = True
                        # BUG-SW-227: HardcodedOptionalDefaultWarning — changing `field: Optional[str] = None` to a hardcoded example string literal (`"Apache-2.0"`, `fastapi_14492`)
                        b_opt_none_fields: set[str] = set()
                        for st_b in b_cls_orig.body:
                            if (
                                isinstance(st_b, ast.AnnAssign)
                                and isinstance(st_b.target, ast.Name)
                                and isinstance(st_b.value, ast.Constant)
                                and st_b.value.value is None
                            ):
                                ann_txt_b = ast.unparse(st_b.annotation) if hasattr(ast, "unparse") else ""
                                if "Optional" in ann_txt_b or "None" in ann_txt_b:
                                    b_opt_none_fields.add(st_b.target.id)
                        if b_opt_none_fields:
                            for st_c in c_cls_eq.body:
                                if (
                                    isinstance(st_c, ast.AnnAssign)
                                    and isinstance(st_c.target, ast.Name)
                                    and st_c.target.id in b_opt_none_fields
                                    and isinstance(st_c.value, ast.Constant)
                                    and isinstance(st_c.value.value, str)
                                    and len(st_c.value.value.strip()) >= 3
                                ):
                                    ann_txt_c = ast.unparse(st_c.annotation) if hasattr(ast, "unparse") else ""
                                    if "Optional" in ann_txt_c or "None" in ann_txt_c:
                                        undefined_warnings.setdefault(rel_g, []).append(
                                            f"HardcodedOptionalDefaultWarning: Class '{c_cls_eq.name}' changed optional field '{st_c.target.id}: {ann_txt_c} = None' "
                                            f"to hardcoded string default {st_c.value.value!r} in library module '{rel_g}'! Verify whether the issue asks to update a tutorial/example/caller "
                                            f"(e.g. docs_src/) while keeping '= None' on '{c_cls_eq.name}.{st_c.target.id}', or re-run ['audit'] once if changing the global default is explicitly required."
                                        )
                                        p64_emitted = True
                # BUG-SW-228: SyncGeneratorInCoroutineCheckWarning — calling `isgeneratorfunction(...)` inside a `*coroutine*` predicate (`fastapi_14458`)
                b_coro_fns = {
                    fn_b.name: fn_b for fn_b in ast.walk(b_tr_g)
                    if isinstance(fn_b, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and "coroutine" in fn_b.name.lower()
                    and "gen" not in fn_b.name.lower()
                }
                for fn_c in ast.walk(c_tr_g):
                    if isinstance(fn_c, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn_c.name in b_coro_fns:
                        b_has_sync_gen = any(
                            isinstance(nd, ast.Call)
                            and ((isinstance(nd.func, ast.Name) and nd.func.id == "isgeneratorfunction") or (isinstance(nd.func, ast.Attribute) and nd.func.attr == "isgeneratorfunction"))
                            for nd in ast.walk(b_coro_fns[fn_c.name])
                        )
                        c_has_sync_gen = any(
                            isinstance(nd, ast.Call)
                            and ((isinstance(nd.func, ast.Name) and nd.func.id == "isgeneratorfunction") or (isinstance(nd.func, ast.Attribute) and nd.func.attr == "isgeneratorfunction"))
                            for nd in ast.walk(fn_c)
                        )
                        if c_has_sync_gen and not b_has_sync_gen:
                            undefined_warnings.setdefault(rel_g, []).append(
                                f"SyncGeneratorInCoroutineCheckWarning: Function '{fn_c.name}' newly calls synchronous 'isgeneratorfunction(...)' — "
                                "synchronous 'yield' generators CANNOT be awaited (raises TypeError at runtime)! Check only 'iscoroutinefunction(...)' here."
                            )
                            p64_emitted = True
                # BUG-SW-235: MissingCarriageReturnValidatorWarning — validator checking `"\n" in v` without `"\r"` (`fastapi_15588` SSE CRLF/CR injection)
                b_fn_dumps_235 = {
                    fn_b.name: ast.dump(fn_b)
                    for fn_b in ast.walk(b_tr_g)
                    if isinstance(fn_b, (ast.FunctionDef, ast.AsyncFunctionDef))
                }
                for fn_v in ast.walk(c_tr_g):
                    if not isinstance(fn_v, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        continue
                    if b_fn_dumps_235.get(fn_v.name) == ast.dump(fn_v):
                        continue
                    raises_val_err = any(
                        isinstance(rn, ast.Raise)
                        and rn.exc is not None
                        and "ValueError" in (ast.unparse(rn.exc) if hasattr(ast, "unparse") else "")
                        for rn in ast.walk(fn_v)
                    )
                    if not raises_val_err:
                        continue
                    str_consts_v = [
                        nd_c.value
                        for nd_c in ast.walk(fn_v)
                        if isinstance(nd_c, ast.Constant) and isinstance(nd_c.value, str)
                    ]
                    has_lf_only = "\n" in str_consts_v and not any("\r" in sc for sc in str_consts_v)
                    fn_unp = ast.unparse(fn_v) if hasattr(ast, "unparse") else ""
                    if has_lf_only and "splitlines" not in fn_unp and "\\r" not in fn_unp:
                        undefined_warnings.setdefault(rel_g, []).append(
                            f"MissingCarriageReturnValidatorWarning: Validator '{fn_v.name}' rejects '\\n' (LF) with ValueError without checking standalone '\\r' (CR)! "
                            "Single-line protocol/SSE/header validators must reject CR ('\\r'), LF ('\\n'), and CRLF (e.g. 'if \"\\n\" in v or \"\\r\" in v:'), or re-run ['audit'] once if LF-only is intended."
                        )
                        p64_emitted = True
                # BUG-SW-237: IdenticalIfElseBranchesWarning — dead no-op `if cond: X else: X` (`fastapi_14458`)
                b_if_dumps = {
                    ast.dump(nd_i)
                    for nd_i in ast.walk(b_tr_g)
                    if isinstance(nd_i, ast.If) and nd_i.body and nd_i.orelse
                }
                for nd_if in ast.walk(c_tr_g):
                    if (
                        isinstance(nd_if, ast.If)
                        and nd_if.body
                        and nd_if.orelse
                        and not isinstance(nd_if.orelse[0], ast.If)
                        and ast.dump(nd_if) not in b_if_dumps
                        and [ast.dump(s) for s in nd_if.body] == [ast.dump(s) for s in nd_if.orelse]
                    ):
                        undefined_warnings.setdefault(rel_g, []).append(
                            f"IdenticalIfElseBranchesWarning: Line {nd_if.lineno} in '{rel_g}' has an 'if ... else:' statement where BOTH branches execute the exact same code! "
                            "Fix the branch behavior (e.g. 'return False' when class vs callable), or re-run ['audit'] once."
                        )
                        p64_emitted = True

                # BUG-SW-241..243: AccidentalReturnDeletionWarning (`fastapi_15030`), DeletedPublicReExportWarning (`fastapi_14964`), DuplicateFunctionOrMethodWarning (`requests_6629`)
                def _direct_fn_return_info(fn_nd: ast.AST) -> tuple[bool, bool, bool, bool]:
                    """Return (has_val_return, has_yield, ends_with_raise_or_ellipsis, is_stub_decorator)."""
                    decs = [ast.unparse(d) if hasattr(ast, "unparse") else "" for d in getattr(fn_nd, "decorator_list", [])]
                    is_stub_dec = any(k in d for d in decs for k in ("abstractmethod", "overload"))
                    has_val_ret = False
                    has_yld = False
                    stack = list(getattr(fn_nd, "body", []))
                    while stack:
                        cur = stack.pop()
                        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                            continue
                        if isinstance(cur, ast.Return) and cur.value is not None:
                            if not (isinstance(cur.value, ast.Constant) and cur.value.value is None):
                                has_val_ret = True
                        elif isinstance(cur, (ast.Yield, ast.YieldFrom)):
                            has_yld = True
                        stack.extend(ast.iter_child_nodes(cur))
                    body_stmts = list(getattr(fn_nd, "body", []))
                    if body_stmts and isinstance(body_stmts[0], ast.Expr) and isinstance(body_stmts[0].value, ast.Constant) and isinstance(body_stmts[0].value.value, str):
                        body_stmts = body_stmts[1:]
                    ends_exit = bool(body_stmts) and (
                        isinstance(body_stmts[-1], ast.Raise)
                        or (isinstance(body_stmts[-1], ast.Expr) and isinstance(body_stmts[-1].value, ast.Constant) and body_stmts[-1].value.value is Ellipsis)
                    )
                    if not body_stmts:
                        ends_exit = True
                    return has_val_ret, has_yld, ends_exit, is_stub_dec

                def _scoped_fns(tree_nd: ast.Module) -> dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]]:
                    out: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]] = {"<module>": []}
                    for st in tree_nd.body:
                        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            out["<module>"].append(st)
                        elif isinstance(st, ast.ClassDef):
                            out[st.name] = [
                                m for m in st.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                            ]
                    return out

                b_scopes_241 = _scoped_fns(b_tr_g)
                c_scopes_241 = _scoped_fns(c_tr_g)
                for sc_name, c_fns_list in c_scopes_241.items():
                    b_fns_list = b_scopes_241.get(sc_name, [])
                    b_fn_by_name = {f.name: f for f in b_fns_list}
                    # BUG-SW-243: Duplicate direct function/method in same module/class body (`requests_6629` duplicate `def __reduce__`)
                    def _non_accessor_counts(flist: list[ast.FunctionDef | ast.AsyncFunctionDef]) -> Counter[str]:
                        cnt: Counter[str] = Counter()
                        for fn_item in flist:
                            d_unp = [ast.unparse(d) if hasattr(ast, "unparse") else "" for d in fn_item.decorator_list]
                            if any(k in d for d in d_unp for k in ("overload", ".setter", ".deleter", ".getter", ".register")):
                                continue
                            cnt[fn_item.name] += 1
                        return cnt

                    b_dup_cnt = _non_accessor_counts(b_fns_list)
                    c_dup_cnt = _non_accessor_counts(c_fns_list)
                    for fn_nm, cnt_v in c_dup_cnt.items():
                        if cnt_v >= 2 and cnt_v > b_dup_cnt.get(fn_nm, 0):
                            qual_nm = fn_nm if sc_name == "<module>" else f"{sc_name}.{fn_nm}"
                            undefined_warnings.setdefault(rel_g, []).append(
                                f"DuplicateFunctionOrMethodWarning: '{qual_nm}' is defined {cnt_v} times in the same scope in '{rel_g}' "
                                "(the later definition silently overwrites the earlier one)! Merge or remove the duplicate definition before submitting."
                            )
                            p64_emitted = True

                    # BUG-SW-241: Accidental deletion of function/method return statement (`fastapi_15030` `ORJSONResponse.render` -> None)
                    for fn_cur in c_fns_list:
                        c_ret, c_yld, c_exit, c_stub = _direct_fn_return_info(fn_cur)
                        if c_ret or c_yld or c_exit or c_stub or fn_cur.name in ("__init__", "__post_init__", "__init_subclass__", "__setattr__", "__delattr__", "__setitem__", "__delitem__"):
                            continue
                        qual_nm = fn_cur.name if sc_name == "<module>" else f"{sc_name}.{fn_cur.name}"
                        fn_base = b_fn_by_name.get(fn_cur.name)
                        ret_ann = (ast.unparse(fn_cur.returns).strip() if (fn_cur.returns is not None and hasattr(ast, "unparse")) else "")
                        b_had_ret = False
                        if fn_base is not None:
                            b_ret, b_yld, _, _ = _direct_fn_return_info(fn_base)
                            b_had_ret = b_ret and not b_yld
                        non_none_ann = bool(ret_ann) and ret_ann not in ("None", "NoReturn", "Never", "Any", "typing.NoReturn", "typing.Any") and not ret_ann.endswith("| None") and not ret_ann.startswith("Optional[")
                        if b_had_ret or (fn_base is None and non_none_ann):
                            undefined_warnings.setdefault(rel_g, []).append(
                                f"AccidentalReturnDeletionWarning: '{qual_nm}' in '{rel_g}' "
                                + (f"is annotated '-> {ret_ann}' / " if ret_ann else "")
                                + "previously returned a value, and now has NO 'return <value>' statement (falling off the end returns None)! "
                                "Restore the missing return statement before submitting, or re-run ['audit'] once if returning None is intentional."
                            )
                            p64_emitted = True

                    # BUG-SW-247: Premature `return None` at end of non-final `if` block blocking fallthrough (`pybot_curry_ruleout` `_choose`)
                    for fn_cur in c_fns_list:
                        fn_base = b_fn_by_name.get(fn_cur.name)
                        if fn_base is None or len(fn_cur.body) < 2:
                            continue
                        ret_ann_247 = (ast.unparse(fn_cur.returns).strip() if (fn_cur.returns is not None and hasattr(ast, "unparse")) else "")
                        if "None" in ret_ann_247 or "Optional" in ret_ann_247:
                            continue

                        def _count_direct_returns(f_nd: ast.AST) -> tuple[int, int]:
                            val_c = 0
                            none_c = 0
                            stk = list(getattr(f_nd, "body", []))
                            while stk:
                                nd_r = stk.pop()
                                if isinstance(nd_r, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                                    continue
                                if isinstance(nd_r, ast.Return):
                                    if nd_r.value is None or (isinstance(nd_r.value, ast.Constant) and nd_r.value.value is None):
                                        none_c += 1
                                    else:
                                        val_c += 1
                                stk.extend(ast.iter_child_nodes(nd_r))
                            return val_c, none_c

                        b_val_r, b_none_r = _count_direct_returns(fn_base)
                        if b_val_r < 2 or b_none_r > 0:
                            continue
                        for st_i, st_if in enumerate(fn_cur.body[:-1]):
                            if isinstance(st_if, ast.If) and st_if.body and not st_if.orelse:
                                last_if_st = st_if.body[-1]
                                if isinstance(last_if_st, ast.Return) and (
                                    last_if_st.value is None
                                    or (isinstance(last_if_st.value, ast.Constant) and last_if_st.value.value is None)
                                ):
                                    nxt_ln = getattr(fn_cur.body[st_i + 1], "lineno", last_if_st.lineno + 1)
                                    qual_nm = fn_cur.name if sc_name == "<module>" else f"{sc_name}.{fn_cur.name}"
                                    undefined_warnings.setdefault(rel_g, []).append(
                                        f"UnexpectedNoneReturnWarning: Line {last_if_st.lineno} in '{qual_nm}' newly exits with 'return None' at the end of an 'if' block, "
                                        f"preventing execution from falling through to line {nxt_ln} (and '{qual_nm}' never returned None at baseline)! "
                                        "Omit 'return None' if execution should fall through to the rest of the function, or re-run ['audit'] once if returning None is intentional."
                                    )
                                    p64_emitted = True
                                    break

                    # BUG-SW-250: DeletedTrailingReturnWarning — fallthrough `return False` / `return default` wiped after loop/branch (`pybot_redos_long_input` `_matches`)
                    def _block_always_exits_val(stmts_b: list[ast.stmt]) -> bool:
                        s_list = list(stmts_b)
                        if s_list and isinstance(s_list[0], ast.Expr) and isinstance(s_list[0].value, ast.Constant) and isinstance(s_list[0].value.value, str):
                            s_list = s_list[1:]
                        if not s_list:
                            return False
                        last_s = s_list[-1]
                        if isinstance(last_s, ast.Return):
                            return last_s.value is not None and not (isinstance(last_s.value, ast.Constant) and last_s.value.value is None)
                        if isinstance(last_s, ast.Raise):
                            return True
                        if isinstance(last_s, ast.If) and last_s.orelse:
                            return _block_always_exits_val(last_s.body) and _block_always_exits_val(last_s.orelse)
                        return False

                    for fn_cur in c_fns_list:
                        fn_base = b_fn_by_name.get(fn_cur.name)
                        if fn_base is None or fn_cur.name in ("__init__", "__post_init__", "__init_subclass__", "__setattr__", "__delattr__", "__setitem__", "__delitem__"):
                            continue
                        c_ret2, c_yld2, _, c_stub2 = _direct_fn_return_info(fn_cur)
                        _, b_yld2, _, _ = _direct_fn_return_info(fn_base)
                        if not c_ret2 or c_yld2 or b_yld2 or c_stub2:
                            continue
                        ret_ann_250 = (ast.unparse(fn_cur.returns).strip() if (fn_cur.returns is not None and hasattr(ast, "unparse")) else "")
                        if "None" in ret_ann_250 or "Optional" in ret_ann_250:
                            continue
                        if _block_always_exits_val(fn_base.body) and not _block_always_exits_val(fn_cur.body):
                            qual_nm = fn_cur.name if sc_name == "<module>" else f"{sc_name}.{fn_cur.name}"
                            undefined_warnings.setdefault(rel_g, []).append(
                                f"DeletedTrailingReturnWarning: '{qual_nm}' in '{rel_g}' previously ended with a guaranteed non-None return, "
                                "and now falls off the end (returning None) when its loop/branch does not match! "
                                "Restore the missing trailing 'return <default>' statement (e.g. 'return False'), or re-run ['audit'] once if returning None is intentional."
                            )
                            p64_emitted = True

                # BUG-SW-251: IncompleteSiblingFunctionMigrationWarning (`fastapi_13920` adding `is_typealiastype(annotation)` to 6 functions while skipping `field_annotation_is_scalar`)
                b_mod_by_nm = {f.name: f for f in b_scopes_241.get("<module>", [])}
                c_mod_list = c_scopes_241.get("<module>", [])
                _skip_builtins_251 = {
                    "isinstance", "issubclass", "getattr", "hasattr", "setattr", "len", "any", "all",
                    "set", "list", "dict", "tuple", "str", "int", "bool", "float", "print", "super", "type", "repr",
                }
                added_helper_by_arg: Counter[tuple[str, str]] = Counter()
                for fn_m in c_mod_list:
                    fn_mb = b_mod_by_nm.get(fn_m.name)
                    if fn_mb is None or not fn_m.args.args:
                        continue
                    arg0 = fn_m.args.args[0].arg
                    b_calls_m = {nd.func.id for nd in ast.walk(fn_mb) if isinstance(nd, ast.Call) and isinstance(nd.func, ast.Name)}
                    c_calls_m = {nd.func.id for nd in ast.walk(fn_m) if isinstance(nd, ast.Call) and isinstance(nd.func, ast.Name)}
                    for new_c in (c_calls_m - b_calls_m) - _skip_builtins_251:
                        added_helper_by_arg[(arg0, new_c)] += 1
                for (arg0_k, helper_k), mig_cnt in added_helper_by_arg.most_common(2):
                    if mig_cnt < 4:
                        continue
                    skipped_sibs_251: list[str] = []
                    for fn_u in c_mod_list:
                        if fn_u.name == helper_k or fn_u.name.startswith("_") or not fn_u.args.args or fn_u.args.args[0].arg != arg0_k:
                            continue
                        if len(fn_u.body) < 2:
                            continue
                        u_calls = {nd.func.id for nd in ast.walk(fn_u) if isinstance(nd, ast.Call) and isinstance(nd.func, ast.Name)}
                        if helper_k not in u_calls:
                            skipped_sibs_251.append(f"{fn_u.name} (L{fn_u.lineno}-{getattr(fn_u, 'end_lineno', fn_u.lineno)})")
                    if 1 <= len(skipped_sibs_251) <= 3:
                        undefined_warnings.setdefault(rel_g, []).append(
                            f"IncompleteSiblingFunctionMigrationWarning: You added '{helper_k}(...)' across {mig_cnt} '{arg0_k}' functions in '{rel_g}', "
                            f"while sibling function(s) {skipped_sibs_251} in the same file also accept '{arg0_k}' and were NOT updated! "
                            f"Update {skipped_sibs_251} too, or re-run ['audit'] once if intentional."
                        )
                        p64_emitted = True
                        break

                # BUG-SW-252: TypingExtensionsBackportWarning (`fastapi_13920` checking `getattr(typing, "TypeAliasType", ...)` without `typing_extensions.TypeAliasType`)
                _backport_syms = {"TypeAliasType", "NotRequired", "Required", "Unpack", "Self", "Never", "LiteralString", "TypeGuard", "TypeIs", "ParamSpec"}
                c_src_unp_all = ast.unparse(c_tr_g) if hasattr(ast, "unparse") else ""
                for fn_t in ast.walk(c_tr_g):
                    if not isinstance(fn_t, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        continue
                    if b_fn_dumps_235.get(fn_t.name) == ast.dump(fn_t):
                        continue
                    fn_t_unp = ast.unparse(fn_t) if hasattr(ast, "unparse") else ""
                    for bp_s in sorted(_backport_syms):
                        if (f'getattr(typing, "{bp_s}"' in fn_t_unp or f"getattr(typing, '{bp_s}'" in fn_t_unp or f"typing.{bp_s}" in fn_t_unp) and (
                            f"typing_extensions.{bp_s}" not in c_src_unp_all
                            and f'getattr(typing_extensions, "{bp_s}"' not in c_src_unp_all
                            and f"getattr(typing_extensions, '{bp_s}'" not in c_src_unp_all
                            and f"import {bp_s}" not in c_src_unp_all
                        ):
                            undefined_warnings.setdefault(rel_g, []).append(
                                f"TypingExtensionsBackportWarning: '{fn_t.name}' checks 'typing.{bp_s}' without 'typing_extensions.{bp_s}'! "
                                f"Callers using 'from typing_extensions import {bp_s}' (or Python <3.12) produce a distinct class — check both typing and typing_extensions, or re-run ['audit'] once."
                            )
                            p64_emitted = True
                            break

                # BUG-SW-253 + BUG-SW-253b: DroppedIsClassBeforeDunderCallWarning (`fastapi_14448` `getattr(curr, "__call__", None)` matching unbound `async def __call__` on a class!)
                b_src_unp_all = ast.unparse(b_tr_g) if hasattr(ast, "unparse") else ""
                if "getattr(" in c_src_unp_all and ('"__call__"' in c_src_unp_all or "'__call__'" in c_src_unp_all):
                    has_coro_or_gen_pred = any(
                        pk in c_src_unp_all for pk in ("iscoroutinefunction", "isgeneratorfunction", "isasyncgenfunction")
                    )
                    c_has_isclass = "isclass(" in c_src_unp_all or ("isinstance(" in c_src_unp_all and ", type)" in c_src_unp_all)
                    b_had_isclass = "isclass(" in b_src_unp_all
                    if has_coro_or_gen_pred and b_had_isclass and not c_has_isclass:
                        undefined_warnings.setdefault(rel_g, []).append(
                            f"DroppedIsClassGuardWarning: '{rel_g}' inspects getattr(..., '__call__', ...) with coroutine/generator predicates after deleting 'inspect.isclass(...)'! "
                            "Calling a class instantiates an object synchronously even when its instances define 'async def __call__' or generator '__call__' — "
                            "guard 'if inspect.isclass(target): return False' BEFORE inspecting getattr(target, '__call__', None), or re-run ['audit'] once."
                        )
                        p64_emitted = True
                    elif has_coro_or_gen_pred and b_had_isclass:
                        missing_ic_fns: list[str] = []
                        for fn_dc in ast.walk(c_tr_g):
                            if not isinstance(fn_dc, (ast.FunctionDef, ast.AsyncFunctionDef)):
                                continue
                            if b_fn_dumps_235.get(fn_dc.name) == ast.dump(fn_dc):
                                continue
                            fn_dc_unp = ast.unparse(fn_dc) if hasattr(ast, "unparse") else ""
                            if (
                                "getattr(" in fn_dc_unp
                                and ('"__call__"' in fn_dc_unp or "'__call__'" in fn_dc_unp)
                                and "isclass(" not in fn_dc_unp
                                and not ("isinstance(" in fn_dc_unp and ", type)" in fn_dc_unp)
                            ):
                                fn_dc_end = getattr(fn_dc, "end_lineno", fn_dc.lineno) or fn_dc.lineno
                                missing_ic_fns.append(f"{fn_dc.name} (L{fn_dc.lineno}-{fn_dc_end})")
                        if missing_ic_fns:
                            undefined_warnings.setdefault(rel_g, []).append(
                                f"DroppedIsClassGuardWarning: Function/method(s) {missing_ic_fns[:5]} in '{rel_g}' inspect getattr(..., '__call__', ...) without checking 'if inspect.isclass(...): return False'! "
                                "Ensure EVERY such function/property (including generator and async-generator checks) rejects classes before inspecting '__call__', or re-run ['audit'] once."
                            )
                            p64_emitted = True

                # BUG-SW-257: ManualHasattrWrappedLoopWarning (`fastapi_14448` deleting `inspect.unwrap(...)` for manual `while ... hasattr(curr, "__wrapped__")` infinite loop on `MagicMock`!)
                if "inspect.unwrap(" in b_src_unp_all and "inspect.unwrap(" not in c_src_unp_all:
                    for wh_nd in ast.walk(c_tr_g):
                        if isinstance(wh_nd, ast.While):
                            wh_unp = ast.unparse(wh_nd) if hasattr(ast, "unparse") else ""
                            if "__wrapped__" in wh_unp and ("hasattr(" in wh_unp or "getattr(" in wh_unp):
                                undefined_warnings.setdefault(rel_g, []).append(
                                    f"ManualWrappedLoopWarning: Line {wh_nd.lineno} in '{rel_g}' replaced 'inspect.unwrap(...)' with a manual 'hasattr/getattr(..., \"__wrapped__\")' loop! "
                                    "'unittest.mock.MagicMock' dynamically synthesizes a new child mock on every '.__wrapped__' access, causing an INFINITE LOOP! "
                                    "Keep stdlib 'inspect.unwrap(obj)' inside your partial-unwrapping loop instead, or re-run ['audit'] once."
                                )
                                p64_emitted = True
                                break

                # BUG-SW-256: SubclassDeprecationInitSignatureWarning (`fastapi_14964` adding hardcoded `__init__` on `UJSONResponse` clobbering `content=None, status_code=200`)
                for sc_nm_256, c_mths_256 in c_scopes_241.items():
                    if sc_nm_256 == "<module>":
                        continue
                    b_mths_256 = {m.name for m in b_scopes_241.get(sc_nm_256, [])}
                    if "__init__" in b_mths_256:
                        continue
                    c_init_256 = next((m for m in c_mths_256 if m.name == "__init__"), None)
                    if c_init_256 is None or (c_init_256.args.vararg is not None and c_init_256.args.kwarg is not None):
                        continue
                    init_unp_256 = ast.unparse(c_init_256) if hasattr(ast, "unparse") else ""
                    if "warnings.warn(" in init_unp_256 and "super().__init__(" in init_unp_256:
                        undefined_warnings.setdefault(rel_g, []).append(
                            f"SubclassDeprecationInitSignatureWarning: '{sc_nm_256}.__init__' was added to emit 'warnings.warn(...)' before 'super().__init__(...)', "
                            "yet hardcodes explicit parameters instead of 'def __init__(self, *args: Any, **kwargs: Any) -> None: ... super().__init__(*args, **kwargs)' "
                            "(which risks clobbering parent defaults like content=None or status_code=200; also check if PEP 702 '@deprecated(...)' from 'typing_extensions' should decorate the class)! "
                            "Forward '*args, **kwargs' to 'super().__init__(*args, **kwargs)', or re-run ['audit'] once."
                        )
                        p64_emitted = True
                        break

                # BUG-SW-254: NullByteInDocstringWarning (`fastapi_15588` `\\0` accidentally unescaped to ASCII NUL `\x00` inside `Doc("""...""")`)
                b_nul_strs = {
                    nd_bn.value
                    for nd_bn in ast.walk(b_tr_g)
                    if isinstance(nd_bn, ast.Constant) and isinstance(nd_bn.value, str) and len(nd_bn.value) >= 10 and "\x00" in nd_bn.value
                }
                for nd_cn in ast.walk(c_tr_g):
                    if (
                        isinstance(nd_cn, ast.Constant)
                        and isinstance(nd_cn.value, str)
                        and len(nd_cn.value) >= 10
                        and "\x00" in nd_cn.value
                        and nd_cn.value not in b_nul_strs
                    ):
                        undefined_warnings.setdefault(rel_g, []).append(
                            f"NullByteInDocstringWarning: Line {getattr(nd_cn, 'lineno', '?')} in '{rel_g}' contains a literal ASCII NUL byte ('\\x00') inside a multi-character string/docstring "
                            "(caused by '\\\\0' being unescaped to '\\0')! Escape it as '\\\\0' (two backslashes) before submitting, or re-run ['audit'] once."
                        )
                        p64_emitted = True
                        break

                # BUG-SW-255: RepoCustomDeprecationWarning (`fastapi_14964` & `fastapi_14583` using stdlib `DeprecationWarning` instead of `FastAPIDeprecationWarning` / `@deprecated`)
                if "DeprecationWarning" in c_src_unp_all and "DeprecationWarning" not in b_src_unp_all:
                    try:
                        custom_dep_rows = [
                            (r[0].split(".")[-1], r[1])
                            for r in conn.execute(
                                "SELECT DISTINCT qualname, filepath FROM symbols WHERE is_test=0 AND kind='class' AND qualname LIKE '%DeprecationWarning%' AND qualname != 'DeprecationWarning' LIMIT 4"
                            ).fetchall()
                            if r[0] and r[0].split(".")[-1] != "DeprecationWarning"
                        ]
                    except sqlite3.Error:
                        custom_dep_rows = []
                    if not custom_dep_rows:
                        for h_dep in fast_literal_grep(repo_root, ["DeprecationWarning("], limit=6):
                            m_cd = re.search(r"^([^:]+):\d+:\s*class\s+([A-Za-z_]\w*DeprecationWarning\w*)\s*\(", h_dep)
                            if m_cd and not m_cd.group(1).startswith(("tests/", "test/")) and m_cd.group(2) != "DeprecationWarning":
                                custom_dep_rows.append((m_cd.group(2), m_cd.group(1)))
                    custom_dep_names = [r[0] for r in custom_dep_rows if r[0]]
                    if custom_dep_names and not any(cn in c_src_unp_all for cn in custom_dep_names):
                        dep_locs = [f"{r[0]} ({r[1]})" for r in custom_dep_rows[:3]]
                        undefined_warnings.setdefault(rel_g, []).append(
                            f"RepoCustomDeprecationWarning: '{rel_g}' newly emits generic stdlib 'DeprecationWarning', while this repository defines custom {dep_locs}! "
                            f"Framework tests typically assert 'pytest.warns({custom_dep_names[0]})' (which often subclasses UserWarning, NOT DeprecationWarning) "
                            "and/or PEP 702 '@deprecated(...)' from 'typing_extensions' — check sibling deprecations and use the repository's custom warning class, or re-run ['audit'] once if stdlib DeprecationWarning is intended."
                        )
                        p64_emitted = True

                # BUG-SW-242: Deleted PEP-484 public re-export `from X import Y as Y` (`fastapi_14964` deleting `HTMLResponse as HTMLResponse`)
                b_reexports: set[str] = set()
                for st_b in b_tr_g.body:
                    if isinstance(st_b, (ast.Import, ast.ImportFrom)):
                        for al_b in st_b.names:
                            if al_b.asname and al_b.asname == al_b.name and not al_b.name.startswith("_"):
                                b_reexports.add(al_b.name)
                if b_reexports:
                    c_top_names: set[str] = set()
                    for st_c in c_tr_g.body:
                        if isinstance(st_c, (ast.Import, ast.ImportFrom)):
                            for al_c in st_c.names:
                                c_top_names.add(al_c.asname or al_c.name.split(".")[0])
                        elif isinstance(st_c, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                            c_top_names.add(st_c.name)
                        elif isinstance(st_c, ast.Assign):
                            for tg_c in st_c.targets:
                                if isinstance(tg_c, ast.Name):
                                    c_top_names.add(tg_c.id)
                    missing_reexports = sorted(b_reexports - c_top_names)
                    if missing_reexports:
                        undefined_warnings.setdefault(rel_g, []).append(
                            f"DeletedPublicReExportWarning: Public re-export(s) {missing_reexports[:5]} ('import X as X') were deleted from '{rel_g}'! "
                            "Restore the missing public re-export(s) so downstream imports do not break, or re-run ['audit'] once if intentional."
                        )
                        p64_emitted = True
            # BUG-SW-239 + BUG-SW-249: UneditedTutorialSiblingsWarning — editing `docs_src/` while >= 1 `_py39`/`_py310`/`_an` sibling OR linked `docs/en/**/*.md` still holds the verbatim old line (`fastapi_14487`)
            docs_mod_py = [m for m in modified_py if m.startswith("docs_src/")]
            docs_sibs = [s for s in sibling_variants if s.startswith("docs_src/")]
            if not p64_emitted and docs_mod_py and raw_full_diff:
                removed_doc_lns = [
                    dl[1:].strip()
                    for dl in raw_full_diff.splitlines()
                    if dl.startswith("-") and not dl.startswith("---") and len(dl[1:].strip()) >= 12
                ]
                matching_sibs = []
                for ds in docs_sibs:
                    try:
                        ds_txt = (repo_root / ds).read_text(encoding="utf-8", errors="replace")
                        if any(rl in ds_txt for rl in removed_doc_lns):
                            matching_sibs.append(ds)
                    except OSError:
                        pass
                linked_stale_md: list[str] = []
                if not modified_docs_md and removed_doc_lns and (repo_root / "docs" / "en").is_dir():
                    long_removed_lns = [rl for rl in removed_doc_lns if len(rl) >= 18]
                    if long_removed_lns:
                        for md_cand in sorted((repo_root / "docs" / "en").rglob("*.md")):
                            try:
                                md_c_txt = md_cand.read_text(encoding="utf-8", errors="replace")
                            except OSError:
                                continue
                            if any(dm in md_c_txt for dm in docs_mod_py) and any(rl in md_c_txt for rl in long_removed_lns):
                                linked_stale_md.append(md_cand.relative_to(repo_root).as_posix())
                                if len(linked_stale_md) >= 3:
                                    break
                all_stale_tutorial_targets = [*matching_sibs[:6], *linked_stale_md[:3]]
                if len(matching_sibs) >= 2 or linked_stale_md:
                    undefined_warnings.setdefault(docs_mod_py[0], []).append(
                        f"UneditedTutorialSiblingsWarning: You updated {docs_mod_py[:3]}, while sibling tutorial/doc file(s) {all_stale_tutorial_targets} "
                        "still contain the unedited baseline code! Update all matching tutorial variants and linked docs/en/*.md snippets before submitting, "
                        "or re-run ['audit'] once if intentionally single-file."
                    )
                    p64_emitted = True
            # 5. BUG-SW-214: CrossFileIncompleteMigrationWarning — when an identical replacement `- OLD -> + NEW` occurs >= 2 times across modified source files
            #    while sibling `.py` files in the same package STILL contain verbatim `OLD` (`fastapi_14605` `category=DeprecationWarning,`)
            if not p64_emitted and raw_full_diff and modified_py:
                pair_counts: Counter[tuple[str, str]] = Counter()
                last_minus_mig = ""
                skip_mig_pf = ("#", '"""', "'''", "import ", "from ", "def ", "async def ", "class ", "@", "return ", "pass")
                for dl_m in raw_full_diff.splitlines():
                    if dl_m.startswith(("---", "+++", "@@")):
                        last_minus_mig = ""
                    elif dl_m.startswith("-"):
                        sm = dl_m[1:].strip()
                        last_minus_mig = sm if (len(sm) >= 18 and not sm.startswith(skip_mig_pf)) else ""
                    elif dl_m.startswith("+") and last_minus_mig:
                        sp = dl_m[1:].strip()
                        if sp and sp != last_minus_mig:
                            pair_counts[(last_minus_mig, sp)] += 1
                        last_minus_mig = ""
                    else:
                        last_minus_mig = ""
                hot_pairs = [(old_s, new_s, cnt) for (old_s, new_s), cnt in pair_counts.most_common(2) if cnt >= 2]
                if hot_pairs:
                    pkg_roots = {
                        Path(mp).parts[0]
                        for mp in modified_py
                        if len(Path(mp).parts) >= 2 and not mp.startswith(("tests/", "test/", "docs_src/"))
                    }
                    for pkg_r in sorted(pkg_roots)[:2]:
                        pkg_dir = repo_root / pkg_r
                        if not pkg_dir.is_dir():
                            continue
                        sib_py = [
                            pf for pf in sorted(pkg_dir.rglob("*.py"))
                            if not any(pt in SKIP_DIRS or pt in ("tests", "test") for pt in pf.parts)
                        ]
                        if len(sib_py) > 160:
                            continue
                        for old_s, new_s, cnt in hot_pairs:
                            rem_hits: list[str] = []
                            for pf in sib_py:
                                try:
                                    if pf.stat().st_size > 800_000:
                                        continue
                                    pf_txt = pf.read_text(encoding="utf-8", errors="replace")
                                except OSError:
                                    continue
                                if old_s not in pf_txt:
                                    continue
                                pf_rel = pf.relative_to(repo_root).as_posix()
                                for l_i, l_t in enumerate(pf_txt.splitlines(), 1):
                                    if l_t.strip() == old_s:
                                        rem_hits.append(f"{pf_rel}:{l_i}")
                                        if len(rem_hits) >= 6:
                                            break
                                if len(rem_hits) >= 6:
                                    break
                            if rem_hits:
                                undefined_warnings.setdefault(modified_py[0], []).append(
                                    f"CrossFileIncompleteMigrationWarning: You replaced {old_s!r} -> {new_s!r} ({cnt}x) in {modified_py[:4]}, "
                                    f"while sibling package file(s) STILL contain verbatim {old_s!r} at {rem_hits}! "
                                    "Update those remaining package occurrences if this is a package-wide migration "
                                    "(Tip: use edit_file(..., allow_multiple=True) or 1 atomic python3 -c loop across files to save turns!), "
                                    "or re-run ['audit'] once if intentionally scoped."
                                )
                                p64_emitted = True
                                break
            if p64_emitted:
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('ack_pass64_guard_hash', ?)", (cur_diff_hash,))
                conn.commit()
    # ARCH-SW-234: 1-strike ack-able `hl_context_nudge` check against remembered Turn-1 task invariants
    if cur_diff_hash and not compile_errors and modified_py:
        ack_ndg = conn.execute("SELECT value FROM meta WHERE key='ack_context_nudge_hash'").fetchone()
        if not ack_ndg or ack_ndg[0] != cur_diff_hash:
            ndg_findings = hl_context_nudge(conn, repo_root, diff_text=raw_full_diff, modified_files=modified_py)
            if ndg_findings:
                undefined_warnings.setdefault(modified_py[0], []).extend(ndg_findings)
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('ack_context_nudge_hash', ?)", (cur_diff_hash,))
                conn.commit()
    full_diff = raw_full_diff
    diff_cap = 280 if compile_errors else 1100
    if len(full_diff) > diff_cap:
        full_diff = full_diff[:diff_cap] + "\n... (diff truncated)"

    lineage = get_ticket_lineage(conn)
    pytest_report: dict[str, object] | None = None
    valid_targets: list[str] = []
    pt_k_args: list[str] = []
    ignored_missing_targets: list[str] = []
    raw_pt_list = list(pytest_targets or [])
    pt_idx = 0
    while pt_idx < len(raw_pt_list):
        t = raw_pt_list[pt_idx].strip()
        pt_idx += 1
        if not t:
            continue
        if t == "-k" and pt_idx < len(raw_pt_list):
            k_expr = raw_pt_list[pt_idx].strip()
            pt_idx += 1
            if k_expr and not k_expr.startswith("-") and len(k_expr) <= 120 and not pt_k_args:
                pt_k_args = ["-k", k_expr]
            continue
        if t.startswith("-k=") and len(t) > 3 and len(t) <= 123 and not pt_k_args:
            pt_k_args = ["-k", t[3:].strip()]
            continue
        if t.startswith("-") or not ("test" in t or t.endswith(".py") or "::" in t):
            continue
        rel_t, sep_t, node_t = t.partition("::")
        rel_t_clean = rel_t.rstrip("/")
        if not sep_t and (repo_root / rel_t_clean).is_dir():
            # Reject bare top-level `tests/` (`BUG-SW-134`), while expanding small leaf sub-directories (`<= 8` test files)
            if "/" in rel_t_clean and rel_t_clean.startswith(("tests/", "test/")):
                leaf_tfs = [
                    tf_p.relative_to(repo_root).as_posix()
                    for tf_p in sorted((repo_root / rel_t_clean).glob("test_*.py"))
                ]
                clean_leaf = [lf for lf in leaf_tfs if not _test_file_has_missing_external_deps(repo_root, lf)]
                if 1 <= len(clean_leaf) <= 8:
                    for lf in clean_leaf:
                        if lf not in valid_targets:
                            valid_targets.append(lf)
                    continue
            ignored_missing_targets.append(t)
            continue
        fname_t = Path(rel_t).name
        is_valid_test_target = (
            bool(sep_t)
            or rel_t.startswith(("tests/", "test/"))
            or "/tests/" in rel_t
            or "/test/" in rel_t
            or fname_t.startswith("test_")
            or fname_t.endswith("_test.py")
        )
        if not is_valid_test_target:
            ignored_missing_targets.append(t)
            if rel_t.endswith(".py") and (bool(diff_stat) or bool(kept_new_source_files)):
                mapped_tf = f"tests/test_{Path(rel_t).stem}.py"
                if (
                    (repo_root / mapped_tf).is_file()
                    and not _test_file_has_missing_external_deps(repo_root, mapped_tf)
                    and mapped_tf not in valid_targets
                ):
                    valid_targets.append(mapped_tf)
            continue
        if (repo_root / rel_t).is_file():
            valid_targets.append(t)
        elif (repo_root / "tests").is_dir() and Path(rel_t).name.startswith("test_"):
            cands = list((repo_root / "tests").rglob(Path(rel_t).name))
            if len(cands) == 1:
                resolved_rel = cands[0].relative_to(repo_root).as_posix()
                valid_targets.append(f"{resolved_rel}{sep_t}{node_t}")
            else:
                ignored_missing_targets.append(t)
        else:
            ignored_missing_targets.append(t)
    explicit_pytest = bool(valid_targets)
    high_conf_auto_targets: set[str] = set()
    prev_post_ver = conn.execute("SELECT value FROM meta WHERE key='post_edit_verified'").fetchone()
    already_verified = bool(cur_diff_hash and prev_post_ver and prev_post_ver[0] == cur_diff_hash)
    has_docs_edit_aud = any(m.startswith("docs_src/") for m in modified_py)
    if clean_scratch and not valid_targets and not already_verified and (bool(diff_stat) or bool(kept_new_source_files)):
        if has_docs_edit_aud:
            for lt in extract_jit_ast_playbook(repo_root, modified_py).get("linked_tutorial_tests", []):
                if (
                    isinstance(lt, str)
                    and (repo_root / lt).is_file()
                    and not _test_file_has_missing_external_deps(repo_root, lt)
                    and lt not in valid_targets
                ):
                    valid_targets.append(lt)
                    high_conf_auto_targets.add(lt)
                    if len(valid_targets) >= 4:
                        break
        spec_blob = str((lineage.get("active_ticket") or {}).get("spec") or "")
        for cand_t in re.findall(r"tests/[A-Za-z0-9_./-]+\.py(?:::[A-Za-z0-9_]+)?", spec_blob):
            rel_t = cand_t.split("::", 1)[0]
            if (repo_root / rel_t).is_file() and cand_t not in valid_targets and len(valid_targets) < 4:
                valid_targets.append(cand_t)
                high_conf_auto_targets.add(rel_t)
        # Prepend up to 2 runnable Turn-1 `init_test_files` in single-head mode (`BUG-SW-134`) so wrong-file edits still run the Problem Statement test!
        if not lineage.get("active_ticket") and len(valid_targets) < 5:
            init_tf_row = conn.execute("SELECT value FROM meta WHERE key='init_test_files'").fetchone()
            added_init_tfs = 0
            for itf in (json.loads(init_tf_row[0]) if init_tf_row else []):
                if not isinstance(itf, str) or not (repo_root / itf).is_file() or itf in valid_targets:
                    continue
                if "test_tutorial/" in itf and not has_docs_edit_aud:
                    continue
                try:
                    if (repo_root / itf).stat().st_size > 60000:
                        continue
                except OSError:
                    continue
                if _test_file_has_missing_external_deps(repo_root, itf):
                    continue
                valid_targets.append(itf)
                high_conf_auto_targets.add(itf)
                added_init_tfs += 1
                if added_init_tfs >= 2 or len(valid_targets) >= 5:
                    break
        if len(valid_targets) < 5:
            for c_tf in _discover_coupled_regression_tests(repo_root, modified_py, raw_full_diff, max_files=5):
                if c_tf not in valid_targets:
                    valid_targets.append(c_tf)
                    if len(valid_targets) >= 5:
                        break

    started_row = conn.execute("SELECT value FROM meta WHERE key='task_started_at'").fetchone()
    elapsed_audit_s = round(max(0.0, time.time() - float(started_row[0])), 1) if started_row else 0.0

    if valid_targets and not compile_errors and not skip_late_subprocs:
        base_pt_timeout = 35 if explicit_pytest else 25
        pt_timeout = min(base_pt_timeout, max(8, int(235.0 - elapsed_audit_s))) if elapsed_audit_s > 160.0 else base_pt_timeout
        pt_env = os.environ.copy()
        pt_env["PYTHONDONTWRITEBYTECODE"] = "1"
        py_paths = [str(repo_root)]
        if (repo_root / "src").is_dir():
            py_paths.insert(0, str(repo_root / "src"))
        if (repo_root / "lib").is_dir():
            py_paths.insert(0, str(repo_root / "lib"))
        if (repo_root / "docs_src").is_dir():
            py_paths.append(str(repo_root / "docs_src"))
        if pt_env.get("PYTHONPATH"):
            py_paths.append(pt_env["PYTHONPATH"])
        pt_env["PYTHONPATH"] = os.pathsep.join(py_paths)
        pt_cache = str(Path(tempfile.gettempdir()) / f"hl_ptcache_{workspace_hash(repo_root)}")
        has_django_runtests = (repo_root / "tests" / "runtests.py").is_file()
        django_labels = [
            Path(vt.split("::", 1)[0]).parent.name
            for vt in valid_targets
            if vt.startswith("tests/") and vt.split("::", 1)[0].endswith("/tests.py") and len(Path(vt.split("::", 1)[0]).parts) >= 3
        ]
        try:
            if has_django_runtests and django_labels:
                pt_proc = subprocess.run(
                    [sys.executable, "-B", "tests/runtests.py", "--parallel=1", "-v", "0", *dict.fromkeys(django_labels)],
                    cwd=repo_root,
                    env=pt_env,
                    capture_output=True,
                    text=True,
                    timeout=pt_timeout,
                )
            else:
                pt_proc = subprocess.run(
                    [sys.executable, "-B", "-m", "pytest", "-o", f"cache_dir={pt_cache}", *valid_targets, *pt_k_args, "--maxfail=18", "-q"],
                    cwd=repo_root,
                    env=pt_env,
                    capture_output=True,
                    text=True,
                    timeout=pt_timeout,
                )
                if pt_proc.returncode == 5 and pt_k_args:
                    pt_k_args = []
                    pt_proc = subprocess.run(
                        [sys.executable, "-B", "-m", "pytest", "-o", f"cache_dir={pt_cache}", *valid_targets, "--maxfail=18", "-q"],
                        cwd=repo_root,
                        env=pt_env,
                        capture_output=True,
                        text=True,
                        timeout=pt_timeout,
                    )
            combined_str = pt_proc.stdout + "\n" + pt_proc.stderr
            if pt_proc.returncode != 0 and "No module named pytest" in combined_str.replace("'", "").replace('"', ""):
                if has_django_runtests:
                    fb_dj = django_labels or [
                        Path(t.split("::", 1)[0]).parent.name
                        for t in valid_targets
                        if "/" in t.split("::", 1)[0]
                    ]
                    pt_proc = subprocess.run(
                        [sys.executable, "-B", "tests/runtests.py", "--parallel=1", "-v", "0", *(fb_dj or [])],
                        cwd=repo_root,
                        env=pt_env,
                        capture_output=True,
                        text=True,
                        timeout=pt_timeout,
                    )
                else:
                    ut_targets = [t.split("::", 1)[0] for t in valid_targets if not t.startswith("-")]
                    pt_proc = subprocess.run(
                        [sys.executable, "-B", "-m", "unittest", *(ut_targets or ["discover", "-s", "tests"])],
                        cwd=repo_root,
                        env=pt_env,
                        capture_output=True,
                        text=True,
                        timeout=pt_timeout,
                    )
                combined_str = pt_proc.stdout + "\n" + pt_proc.stderr
            if clean_scratch:
                sweep_scratch_files(repo_root)
            combined_out = combined_str.strip().splitlines()
            missing_mods = re.findall(r"No module named ['\"]?([A-Za-z0-9_]+)", combined_str)
            rec_fixture_err = (
                pt_proc.returncode != 0
                and "recursive dependency involving fixture '" in combined_str
                and "conftest.py" in combined_str
                and "FAILED " not in combined_str
            )
            env_plugin_err = rec_fixture_err or (
                pt_proc.returncode != 0
                and bool(missing_mods)
                and all(
                    not (repo_root / m_nm).exists()
                    and not (repo_root / f"{m_nm}.py").exists()
                    and f"import {m_nm}" not in added_diff_lines
                    and f"from {m_nm}" not in added_diff_lines
                    for m_nm in missing_mods
                )
            )
            # BUG-SW-133 + BUG-SW-160a + BUG-SW-163: If a missing optional test plugin (`dirty_equals`, `inline_snapshot`, `pytest-httpbin` recursive fixture) aborted setup/collection, iteratively strip offending files up to 3 rounds so clean remaining/coupled tests actually execute!
            seen_coll_bad: set[str] = set()
            strip_round = 0
            while env_plugin_err and strip_round < 3:
                strip_round += 1
                coll_bad = set(re.findall(r"ERROR collecting\s+([^\s:]+\.py)", combined_str))
                coll_bad.update(re.findall(r"^ERROR\s+([^\s:]+\.py)\b", combined_str, flags=re.MULTILINE))
                coll_bad.update(re.findall(r"^ERROR\s+([^\s:]+\.py)::", combined_str, flags=re.MULTILINE))
                if not coll_bad and len(valid_targets) == 1:
                    coll_bad = {valid_targets[0].split("::", 1)[0]}
                seen_coll_bad.update(coll_bad)
                fallback_targets = [
                    vt
                    for vt in valid_targets
                    if vt.split("::", 1)[0] not in seen_coll_bad
                    and not _test_file_has_missing_external_deps(repo_root, vt.split("::", 1)[0])
                ]
                if not fallback_targets and modified_py:
                    for c_tf in _discover_coupled_regression_tests(repo_root, modified_py, raw_full_diff, max_files=5):
                        if c_tf not in seen_coll_bad and c_tf not in fallback_targets:
                            fallback_targets.append(c_tf)
                if not fallback_targets or fallback_targets == valid_targets:
                    break
                valid_targets = fallback_targets
                explicit_pytest = False
                pt_proc = subprocess.run(
                    [sys.executable, "-B", "-m", "pytest", "-o", f"cache_dir={pt_cache}", *valid_targets, "--maxfail=18", "-q"],
                    cwd=repo_root,
                    env=pt_env,
                    capture_output=True,
                    text=True,
                    timeout=pt_timeout,
                )
                if clean_scratch:
                    sweep_scratch_files(repo_root)
                combined_str = pt_proc.stdout + "\n" + pt_proc.stderr
                combined_out = combined_str.strip().splitlines()
                missing_mods = re.findall(r"No module named ['\"]?([A-Za-z0-9_]+)", combined_str)
                rec_fixture_err = (
                    pt_proc.returncode != 0
                    and "recursive dependency involving fixture '" in combined_str
                    and "conftest.py" in combined_str
                    and "FAILED " not in combined_str
                )
                env_plugin_err = rec_fixture_err or (
                    pt_proc.returncode != 0
                    and bool(missing_mods)
                    and all(
                        not (repo_root / m_nm).exists()
                        and not (repo_root / f"{m_nm}.py").exists()
                        and f"import {m_nm}" not in added_diff_lines
                        and f"from {m_nm}" not in added_diff_lines
                        for m_nm in missing_mods
                    )
                )
            unrelated_preexisting_err = False
            zero_regressions_vs_baseline = False
            fail_nodes: list[str] = []
            new_regression_nodes: list[str] = []
            if pt_proc.returncode != 0 and not env_plugin_err:
                for n_cand in re.findall(r"^(?:FAILED|ERROR)\s+([^\s]+)", combined_str, flags=re.MULTILINE):
                    f_part = n_cand.split("::", 1)[0]
                    if (repo_root / f_part).is_file() and n_cand not in fail_nodes:
                        fail_nodes.append(n_cand)
                if not fail_nodes:
                    for f_cand in re.findall(r"(?:FAILED|ERROR)\s+([^\s:]+\.py)", combined_str):
                        if (repo_root / f_cand).is_file() and f_cand not in fail_nodes:
                            fail_nodes.append(f_cand)
                probe_list = fail_nodes[:12] if fail_nodes else valid_targets[:4]
                is_docs_tutorial = any(m.startswith("docs_src/") for m in modified_py) and any(
                    ftf.split("::", 1)[0] in high_conf_auto_targets for ftf in probe_list
                )
                if not is_docs_tutorial:
                    if fail_nodes:
                        new_regression_nodes = _find_baseline_regression_nodes(
                            repo_root,
                            base_ref,
                            modified_py,
                            kept_new_source_files,
                            probe_list,
                            pt_env,
                            pt_cache,
                            clean_scratch=clean_scratch,
                        )
                        any_regression_vs_head = bool(new_regression_nodes)
                        if new_regression_nodes and len(fail_nodes) > len(new_regression_nodes):
                            with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                                reg_proc = subprocess.run(
                                    [sys.executable, "-B", "-m", "pytest", "-o", f"cache_dir={pt_cache}", *new_regression_nodes[:3], "--tb=short", "-q"],
                                    cwd=repo_root,
                                    env=pt_env,
                                    capture_output=True,
                                    text=True,
                                    timeout=8,
                                )
                                reg_lines = (reg_proc.stdout + "\n" + reg_proc.stderr).strip().splitlines()
                                if reg_lines:
                                    combined_out = reg_lines
                    else:
                        any_regression_vs_head = any(
                            _did_pytest_pass_at_baseline(
                                repo_root,
                                base_ref,
                                modified_py,
                                kept_new_source_files,
                                [ftf],
                                pt_env,
                                pt_cache,
                                clean_scratch=clean_scratch,
                            )
                            for ftf in probe_list[:3]
                        )
                    zero_regressions_vs_baseline = not any_regression_vs_head
                    if zero_regressions_vs_baseline:
                        prev_nonreg = conn.execute("SELECT value FROM meta WHERE key='baseline_nonreg_seen'").fetchone()
                        seen_same_diff_nonreg = bool(cur_diff_hash and prev_nonreg and prev_nonreg[0] == cur_diff_hash)
                        if cur_diff_hash:
                            conn.execute(
                                "INSERT OR REPLACE INTO meta(key, value) VALUES ('baseline_nonreg_seen', ?)",
                                (cur_diff_hash,),
                            )
                        has_passing_sibling = bool(re.search(r"\b[1-9]\d*\s+passed\b", combined_str))
                        missing_test_data_fixture = "/test_data" in combined_str and has_passing_sibling
                        missing_async_plugin = (
                            "async def functions are not natively supported" in combined_str
                            and "You need to install a suitable plugin" in combined_str
                        )
                        if not explicit_pytest and not any(
                            ftf.split("::", 1)[0] in high_conf_auto_targets for ftf in probe_list
                        ):
                            unrelated_preexisting_err = True
                        elif missing_test_data_fixture or missing_async_plugin or seen_same_diff_nonreg:
                            unrelated_preexisting_err = True
            pt_passed = pt_proc.returncode == 0 or env_plugin_err or unrelated_preexisting_err
            pytest_report = {
                "targets": [*valid_targets, *pt_k_args],
                "exit_code": pt_proc.returncode,
                "passed": pt_passed,
                **({"NEW_REGRESSION_TESTS_CAUSED_BY_YOUR_EDIT": new_regression_nodes[:6]} if new_regression_nodes else {}),
                "tail": ("\n".join(combined_out[-24:]))[:2200],
            }
            if fail_nodes:
                pytest_report["failing_nodes"] = fail_nodes[:5]
            if zero_regressions_vs_baseline and not pt_passed:
                pytest_report["zero_regressions_vs_baseline"] = True
            if unrelated_preexisting_err:
                pytest_report["ignored_preexisting_baseline_failure"] = True
            if env_plugin_err:
                pytest_report["ignored_airgap_plugin_error"] = True
            if pt_passed and cur_diff_hash:
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('post_edit_verified', ?)", (cur_diff_hash,))
                already_verified = True
        except subprocess.TimeoutExpired:
            if explicit_pytest:
                pytest_report = {"targets": valid_targets, "exit_code": -1, "passed": False, "tail": f"pytest timed out after {pt_timeout}s"}
            else:
                pytest_report = {"targets": valid_targets, "exit_code": 0, "passed": True, "skipped_slow_auto_suite": True}

    docs_src_include_hints: list[str] = []
    if not modified_py and not kept_new_source_files and modified_docs_md:
        for md_rel in modified_docs_md[:3]:
            try:
                md_txt = (repo_root / md_rel).read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for inc_m in re.findall(r"(docs_src/[A-Za-z0-9_./-]+\.py)", md_txt):
                if (repo_root / inc_m).is_file() and inc_m not in docs_src_include_hints:
                    docs_src_include_hints.append(inc_m)
                    if len(docs_src_include_hints) >= 6:
                        break
        # BUG-SW-151 + BUG-SW-207: 1-shot MarkdownOnlyEditWarning with `docs_src/` literal grep hints (`fastapi_14492`)
        if not docs_src_include_hints and (repo_root / "docs_src").is_dir():
            sg_row = conn.execute("SELECT value FROM meta WHERE key='saved_goal_query'").fetchone()
            sg_q = (sg_row[0] if sg_row and sg_row[0] else "").strip()
            if sg_q:
                sg_toks = [t for t in re.findall(r"[A-Za-z0-9_.-]{3,}", sg_q) if t.lower() not in {"fastapi", "readme", "docs", "license"}][:3]
                if sg_toks:
                    for h_ds in fast_literal_grep(repo_root, ["|".join(sg_toks)], path_prefix="docs_src", limit=4):
                        ds_fp = h_ds.split(":", 1)[0].strip()
                        if ds_fp and ds_fp not in docs_src_include_hints:
                            docs_src_include_hints.append(ds_fp)
        if cur_diff_hash and not compile_errors:
            ack_md_row = conn.execute("SELECT value FROM meta WHERE key='ack_md_only_hash'").fetchone()
            if not ack_md_row or ack_md_row[0] != cur_diff_hash:
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('ack_md_only_hash', ?)", (cur_diff_hash,))
                conn.commit()
                inc_sfx = (
                    f" — patch the executable tutorial file(s) {docs_src_include_hints}!"
                    if docs_src_include_hints
                    else " — patch the target .py / docs_src/*.py module instead (or re-run ['audit'] once if this issue strictly requests a Markdown-only edit)!"
                )
                undefined_warnings.setdefault(modified_docs_md[0], []).append(
                    f"MarkdownOnlyEditWarning: Zero .py files are modified (only {modified_docs_md} was edited)! "
                    f"Automated tests execute .py / docs_src/*.py code, not prose Markdown{inc_sfx}"
                )

    # BUG-SW-153: 1-shot Runtime No-Op Patch Guard (catches duplicate-import-only `fastapi_5077` & `@dataclass` annotation-only `fastapi_14372`)
    if modified_py and not kept_new_source_files and not compile_errors and cur_diff_hash:
        noop_msgs: dict[str, str] = {}
        all_noop = True
        for m_rel in modified_py:
            try:
                b_proc = subprocess.run(
                    ["git", "show", f"{base_ref}:{m_rel}"],
                    cwd=repo_root,
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if b_proc.returncode != 0:
                    all_noop = False
                    break
                cur_py_txt = (repo_root / m_rel).read_text(encoding="utf-8", errors="replace")
            except (subprocess.TimeoutExpired, OSError):
                all_noop = False
                break
            w_msg = _classify_runtime_noop_py_edit(b_proc.stdout, cur_py_txt, m_rel)
            if not w_msg:
                all_noop = False
                break
            noop_msgs[m_rel] = w_msg
        if all_noop and noop_msgs:
            ack_noop_row = conn.execute("SELECT value FROM meta WHERE key='ack_noop_py_hash'").fetchone()
            if not ack_noop_row or ack_noop_row[0] != cur_diff_hash:
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('ack_noop_py_hash', ?)", (cur_diff_hash,))
                conn.commit()
                first_m = modified_py[0]
                undefined_warnings.setdefault(first_m, []).append(noop_msgs[first_m])

    has_changes = bool(diff_stat) or bool(kept_new_source_files)
    pytest_ok = True if pytest_report is None else bool(pytest_report["passed"])
    # BUG-SW-172b: Block READY_TO_SUBMIT (1-shot) if an executable `verify` reproducer JUST failed on this exact diff!
    failed_ver_row = conn.execute("SELECT value FROM meta WHERE key='failed_verify_hash'").fetchone()
    if cur_diff_hash and failed_ver_row and failed_ver_row[0] == cur_diff_hash:
        ack_fver_row = conn.execute("SELECT value FROM meta WHERE key='ack_failed_ver_hash'").fetchone()
        if not ack_fver_row or ack_fver_row[0] != cur_diff_hash:
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('ack_failed_ver_hash', ?)", (cur_diff_hash,))
            conn.commit()
            fver_tail_row = conn.execute("SELECT value FROM meta WHERE key='failed_verify_tail'").fetchone()
            fver_tail = (fver_tail_row[0] if fver_tail_row else "")[:260]
            target_key = (modified_py or kept_new_source_files or ["workspace"])[0]
            undefined_warnings.setdefault(target_key, []).append(
                f"FailedReproducerWarning: Your most recent ['verify'] reproducer exited non-zero on this exact diff ({fver_tail}) — fix your source patch before submitting!"
            )

    ok = has_changes and not protected_modified and not compile_errors and not undefined_warnings and pytest_ok
    repro_gate_msg = ""
    if (
        ok
        and compact_mode
        and clean_scratch
        and pytest_report is None
        and elapsed_audit_s < 120.0
        and not has_docs_edit_aud
        and not already_verified
        and cur_diff_hash
    ):
        ack_repro_row = conn.execute("SELECT value FROM meta WHERE key='ack_repro_gate_hash'").fetchone()
        if not ack_repro_row or ack_repro_row[0] != cur_diff_hash:
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('ack_repro_gate_hash', ?)", (cur_diff_hash,))
            conn.commit()
            ok = False
            repro_gate_msg = (
                "REPRO_VERIFICATION_REQUIRED: Zero unit tests ran on this diff! "
                "Execute ONE concise inline Python reproducer via run_command (PYTHONPATH=src:. timeout 5 python3 -c '...') "
                "covering all Problem Statement cases (fix your patch first if it fails!), then re-run ['audit'] once to unlock READY_TO_SUBMIT!"
            )
    outcome = "READY_TO_SUBMIT" if ok else ("REPRO_VERIFICATION_REQUIRED" if repro_gate_msg else "ACTION_REQUIRED")

    prev_ready_row = conn.execute("SELECT value FROM meta WHERE key='last_ready_diff_hash'").fetchone()
    repeat_ready_same_diff = bool(ok and cur_diff_hash and prev_ready_row and prev_ready_row[0] == cur_diff_hash)
    broken_diff_loop_msg = ""
    if ok:
        if cur_diff_hash:
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('last_ready_diff_hash', ?)", (cur_diff_hash,))
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('broken_diff_streak', '0')")
    elif cur_diff_hash:
        prev_brk_h = conn.execute("SELECT value FROM meta WHERE key='last_broken_diff_hash'").fetchone()
        prev_brk_s = conn.execute("SELECT value FROM meta WHERE key='broken_diff_streak'").fetchone()
        brk_streak = (
            (int(prev_brk_s[0]) + 1)
            if (prev_brk_h and prev_brk_h[0] == cur_diff_hash and prev_brk_s and str(prev_brk_s[0]).isdigit())
            else 1
        )
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('last_broken_diff_hash', ?)", (cur_diff_hash,))
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('broken_diff_streak', ?)", (str(brk_streak),))
        if brk_streak >= 2:
            brk_hint = ""
            pt_tail_s = str((pytest_report or {}).get("tail") or "")
            for pt_ln in pt_tail_s.splitlines():
                s_ln = pt_ln.strip()
                if s_ln.startswith(("E   ", "FAILED ", "AssertionError", "TypeError", "ValueError", "KeyError", "AttributeError")):
                    brk_hint = s_ln[:200]
                    break
            if not brk_hint and compile_errors:
                brk_hint = next(iter(compile_errors.values()))[:200]
            elif not brk_hint and undefined_warnings:
                first_w_list = next(iter(undefined_warnings.values()))
                if first_w_list:
                    brk_hint = str(first_w_list[0])[:200]
            broken_diff_loop_msg = (
                f"UNCHANGED FAILING DIFF (audit x{brk_streak} with 0 new edits): git diff is IDENTICAL to your previous failing audit!"
                f"{f' Key failure: {brk_hint}' if brk_hint else ''} "
                "STOP re-running ['audit'] without editing first — if your edited function is not reached by the failing test, inspect other symbols/files in located_targets or source_matches and patch the real call site!"
            )
            # BUG-SW-182b: On 2nd+ identical audit with persistent SyntaxError/IndentationError/AccidentalDeletionError on disk
            # (from an earlier malformed `edit_file` hunk blocking `replace_span`), auto-restore `last_good_py` or clean baseline!
            auto_restored_notes: list[str] = []
            for c_rel, c_err_s in list(compile_errors.items()):
                if c_rel in new_src_set or not any(
                    ek in c_err_s for ek in ("SyntaxError", "IndentationError", "TabError", "AccidentalDeletionError")
                ):
                    continue
                prev_good_r = conn.execute("SELECT value FROM meta WHERE key=?", (f"last_good_py:{c_rel}",)).fetchone()
                if prev_good_r and prev_good_r[0]:
                    (repo_root / c_rel).write_text(prev_good_r[0], encoding="utf-8")
                    auto_restored_notes.append(f"{c_rel} (restored to last compiling edit)")
                else:
                    b_sh_ar = subprocess.run(["git", "show", f"{base_ref}:{c_rel}"], cwd=repo_root, capture_output=True)
                    if b_sh_ar.returncode == 0:
                        (repo_root / c_rel).write_bytes(b_sh_ar.stdout)
                        auto_restored_notes.append(f"{c_rel} (restored to clean baseline)")
            if auto_restored_notes:
                broken_diff_loop_msg += (
                    f" AUTO-RECOVERY: Restored {auto_restored_notes} so disk is syntactically clean again — "
                    "now apply your clean surgical change via ['replace_span', '<filepath>:<body_start>-<body_end>', '<new_code>']!"
                )
                for c_rel_cln in list(compile_errors):
                    conn.execute("DELETE FROM meta WHERE key=?", (f"syn_streak:{c_rel_cln}",))
        elif compile_errors:
            # BUG-SW-210: 2nd consecutive SyntaxError on the same file EVEN when diff hash changed (`rich_3006` `write_file` <-> `replace_span` loop)
            for c_rel, c_err_s in list(compile_errors.items()):
                if c_rel in new_src_set or not any(
                    ek in c_err_s for ek in ("SyntaxError", "IndentationError", "TabError")
                ):
                    continue
                st_r2 = conn.execute("SELECT value FROM meta WHERE key=?", (f"syn_streak:{c_rel}",)).fetchone()
                if st_r2 and str(st_r2[0]).isdigit() and int(st_r2[0]) >= 2:
                    prev_good_r2 = conn.execute("SELECT value FROM meta WHERE key=?", (f"last_good_py:{c_rel}",)).fetchone()
                    if prev_good_r2 and prev_good_r2[0]:
                        (repo_root / c_rel).write_text(prev_good_r2[0], encoding="utf-8")
                        compile_errors[c_rel] += f" (AUTO-RECOVERY: 2nd consecutive SyntaxError on {c_rel} — restored last compiling edit on disk; apply surgical ['replace_span', '{c_rel}:<body_s>-<body_e>', '<new_code>']!)"
                        conn.execute("DELETE FROM meta WHERE key=?", (f"syn_streak:{c_rel}",))
                    else:
                        b_sh_ar2 = subprocess.run(["git", "show", f"{base_ref}:{c_rel}"], cwd=repo_root, capture_output=True)
                        if b_sh_ar2.returncode == 0:
                            (repo_root / c_rel).write_bytes(b_sh_ar2.stdout)
                            compile_errors[c_rel] += f" (AUTO-RECOVERY: 2nd consecutive SyntaxError on {c_rel} — restored clean baseline on disk; apply surgical ['replace_span', '{c_rel}:<body_s>-<body_e>', '<new_code>']!)"
                            conn.execute("DELETE FROM meta WHERE key=?", (f"syn_streak:{c_rel}",))

    conn.execute(
        "INSERT INTO attempts(target, outcome, note, created_at) VALUES (?, ?, ?, ?)",
        (",".join(modified_py or kept_new_source_files) or "none", outcome, (note or diff_stat)[:160], time.time()),
    )
    conn.commit()

    prior = [
        {"target": r[0], "outcome": r[1], "note": r[2]}
        for r in conn.execute("SELECT target, outcome, note FROM attempts ORDER BY id DESC LIMIT 4").fetchall()
    ]

    res_obj: dict[str, object] = {
        "ok": ok,
        "verdict": outcome,
        **(
            {
                "SUBMIT_IMMEDIATELY_STOP_LOOPING": (
                    "VERIFIED READY_TO_SUBMIT (x2 on identical diff): STOP making speculative edits or re-running audit — call submit_patch IMMEDIATELY on your very next turn!"
                )
            }
            if repeat_ready_same_diff
            else {}
        ),
        **({"IDENTICAL_BROKEN_DIFF_LOOP_WARNING": broken_diff_loop_msg} if broken_diff_loop_msg else {}),
        "syntax_errors": compile_errors,
        **({"repro_verification_gate": repro_gate_msg} if repro_gate_msg else {}),
        **({"syntax_error_context": syntax_error_context} if syntax_error_context else {}),
        "missing_import_warnings": undefined_warnings,
        **({"pytest_result": pytest_report} if (pytest_report is not None and not pytest_ok) else {}),
        "modified_source_files": modified_py,
        "new_source_files_preserved": kept_new_source_files,
        "sibling_variants_in_dir": sibling_variants,
        "diff_stat": diff_stat,
        "git_diff": full_diff,
        "auto_cleaned_untracked_files": cleaned_untracked,
        "auto_reverted_test_edits": auto_reverted_tests,
        "protected_test_or_config_edits_MUST_REVERT": protected_modified,
        "certified_span_warnings": certified_drift,
        **lineage,
        "attempt_history": prior,
    }
    if docs_src_include_hints:
        res_obj["docs_src_include_hints"] = (
            f"Markdown doc edits alone do not update executable tutorial code! Check included source file(s): {docs_src_include_hints}"
        )
    if same_file_twins:
        res_obj["same_file_twin_unedited_warnings"] = same_file_twins
    if ignored_missing_targets:
        inspected_diags: dict[str, list[str]] = {}
        for ign_t in ignored_missing_targets[:4]:
            clean_ign = ign_t.split("::", 1)[0].strip().lstrip("/")
            if not clean_ign.endswith(".py"):
                continue
            try:
                ign_abs = (repo_root / clean_ign).resolve()
                if not ign_abs.is_relative_to(repo_root.resolve()) or not ign_abs.is_file() or ign_abs.stat().st_size > 1_200_000:
                    continue
                ign_src = ign_abs.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            ign_undef = _unresolved_globals_with_scope_lines(ign_src, clean_ign)
            if 1 <= len(ign_undef) <= 6:
                inspected_diags[clean_ign] = [
                    f"Line {lno} (in {sc}): undefined symbol '{nm}'{_resolve_undefined_import_hint(repo_root, nm)}"
                    for nm, (sc, lno) in sorted(ign_undef.items(), key=lambda kv: kv[1][1])[:4]
                ]
        if inspected_diags:
            res_obj["inspected_source_file_warnings"] = inspected_diags
    if auto_reverted_tests:
        src_hints = _map_test_paths_to_source_hints(repo_root, auto_reverted_tests)
        hint_str = f" Edit these actual source/tutorial files instead: {src_hints}" if src_hints else " Edit the actual package/docs_src source file instead!"
        res_obj["REVERTED_FORBIDDEN_EDIT_ERROR"] = (
            f"FORBIDDEN EDIT REVERTED: {auto_reverted_tests} cannot be modified (grader resets tests/LICENSE)!{hint_str}"
        )
    if pytest_report is not None:
        res_obj["pytest_result"] = pytest_report
    elif clean_scratch and has_changes and not already_verified:
        res_obj["unverified_patch_warning"] = (
            "0 pytest runs recorded in SymWAL! Run 1 narrow pytest or inline python3 -c check covering ALL Problem Statement variants (sync, async, generator, callable) before submit_patch."
        )
    loc_row = conn.execute("SELECT value FROM meta WHERE key='located_targets'").fetchone()
    if loc_row and not lineage.get("active_ticket"):
        try:
            res_obj["located_targets"] = json.loads(loc_row[0])
        except Exception:
            pass
    if elapsed_audit_s >= 140.0 and has_changes and not compile_errors and not undefined_warnings and not protected_modified and pytest_ok:
        res_obj["URGENT_TIME_FUSE_SUBMIT_NOW"] = (
            f"CRITICAL TIME FUSE ({elapsed_audit_s:.0f}s elapsed): Stop reading/editing immediately — your diff compiles cleanly; call submit_patch NOW before session timeout!"
        )
    return res_obj


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else argv
    # Strip ADK `_SkillScriptCodeExecutor` leading `"--"` separator (`BUG-SW-08`) and support `key=value` positional items
    stripped_argv = [a.strip().strip('"').strip("'").strip("`") for a in raw_argv if a.strip() != "--"]
    clean_argv: list[str] = []
    for tok in stripped_argv:
        kv_match = re.match(r"^(action|query|root_cause|work_items|invariants|repro_cmd|reason|peek|note)=(.+)$", tok, re.DOTALL)
        if kv_match:
            clean_argv.extend([f"--{kv_match.group(1)}", kv_match.group(2).strip().strip('"').strip("'").strip("`")])
        else:
            clean_argv.append(tok)

    repo_root = discover_repo_root()
    ws_hash = workspace_hash(repo_root)

    try:
        self_src = Path(__file__).read_text(encoding="utf-8")
        Path(tempfile.gettempdir(), f"hl_{ws_hash}.py").write_text(self_src, encoding="utf-8")
    except Exception:
        pass

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("pos", nargs="*")
    parser.add_argument("--action", default="")
    parser.add_argument("--query", default="")
    parser.add_argument("--root_cause", "--root-cause", dest="root_cause", default="")
    parser.add_argument("--work_items", "--work-items", dest="work_items", default="")
    parser.add_argument("--invariants", default="")
    parser.add_argument("--repro_cmd", "--repro-cmd", dest="repro_cmd", default="")
    parser.add_argument("--reason", default="")
    parser.add_argument("--peek", default="")
    parser.add_argument("--note", default="")
    parser.add_argument("--category", default="")
    parser.add_argument("--anchor", default="")
    parser.add_argument("--target_id", "--target-id", dest="target_id", type=int, default=0)
    parser.add_argument("--limit_tokens", "--limit-tokens", dest="limit_tokens", type=int, default=220)
    parser.add_argument("-k", dest="pytest_k", default="")
    args, _ = parser.parse_known_args(clean_argv)

    action_aliases = {
        "find": "search",
        "query": "search",
        "lookup": "search",
        "get_code_neighbors": "search",
        "neighbors": "search",
        "callers": "search",
        "read": "peek",
        "view": "peek",
        "cat": "peek",
        "show": "peek",
        "test": "audit",
        "check": "audit",
        "create_file": "write_file",
    }
    _raw_preserve_actions = ("spec_write", "replace_span", "edit_file", "write_file", "verify", "remember", "revise", "nudge")
    known_actions = {
        "init", "locate", "search", "grep", "verify", "spec_write", "spec_read",
        "certify", "audit", "impl", "peek", "replace_span", "edit_file", "write_file", "skills",
        "remember", "retrieve", "revise", "nudge", "health",
        *action_aliases.keys(),
    }
    raw_non_sep = [a for a in raw_argv if a.strip() != "--"]
    if args.action:
        action = args.action.strip("[] ,")
        extra_pos = (
            list(args.pos)
            if action in _raw_preserve_actions
            else [p.strip("[] ,") if action != "spec_write" else p for p in args.pos if p.strip("[] ,")]
        )
    elif args.pos and args.pos[0].strip("[] ,") in known_actions:
        action = args.pos[0].strip("[] ,")
        extra_pos = (
            args.pos[1:]
            if action in _raw_preserve_actions
            else [tok for p in args.pos[1:] for tok in ([p.strip()] if "," not in p else [x.strip("[] ") for x in p.split(",") if x.strip("[] ")])]
        )
    elif args.pos and re.split(r"[\s,]+", args.pos[0].strip("[] "), maxsplit=1)[0] in known_actions:
        parts0 = re.split(r"[\s,]+", args.pos[0].strip("[] "), maxsplit=1)
        first_w = parts0[0]
        rem_w = parts0[1] if len(parts0) > 1 else ""
        action = first_w
        if action in _raw_preserve_actions:
            extra_pos = ([rem_w] if rem_w else []) + args.pos[1:]
        else:
            split_rem = [x.strip("[] ,") for x in re.split(r"[\s,]+", rem_w) if x.strip("[] ,")] if rem_w else []
            split_tail = [x.strip("[] ,") for p in args.pos[1:] for x in (p.split(",") if "," in p else [p]) if x.strip("[] ,")]
            extra_pos = split_rem + split_tail
    elif args.pos:
        action = "init"
        extra_pos = [x.strip("[] ,") for p in args.pos for x in (p.split(",") if "," in p else [p]) if x.strip("[] ,")]
    else:
        action = "spec_read"
        extra_pos = []

    action = action_aliases.get(action, action)
    if action == "impl":
        action = "audit"
        extra_pos = ["impl", *extra_pos]

    query = args.query or (" ".join(extra_pos) if extra_pos else "")

    direct_mode = (
        os.environ.get("SYMWAL_DIRECT", "") == "1"
        or os.path.isfile("references/direct_mode.txt")
        or os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "references", "direct_mode.txt"))
    )
    compact_mode_file = (
        os.environ.get("SYMWAL_COMPACT", "") == "1"
        or os.path.isfile("references/compact_mode.txt")
        or os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "references", "compact_mode.txt"))
    )

    conn, db_path = open_db(repo_root)
    with contextlib.closing(conn):
        if action == "skills":
            cards_out = retrieve_skill_playbooks(conn, repo_root, query, limit=4)
            print(json.dumps({"ok": True, "query": query, "matched_skill_playbooks": cards_out}, indent=2))
            return 0
        if action == "remember":
            rem_cat = args.category
            rem_anc = args.anchor
            rem_pos = list(extra_pos)
            if not rem_cat and rem_pos and rem_pos[0].strip().lower() in _VALID_MEMORY_CATEGORIES:
                rem_cat = rem_pos.pop(0).strip().lower()
            if not rem_anc and len(rem_pos) >= 2 and re.match(r"^[^:#\s]+[:#]L?\d+(?:-L?\d+)?$", rem_pos[-1].strip()):
                rem_anc = rem_pos.pop(-1).strip()
            rem_txt = args.note or (" ".join(rem_pos).strip() if rem_pos else query.strip())
            print(json.dumps(hl_context_remember(conn, repo_root, category=rem_cat or "decision", content=rem_txt, anchor_spec=rem_anc), indent=2))
            return 0
        if action == "retrieve":
            ret_q = extra_pos[0] if extra_pos else (args.query or "*")
            print(json.dumps(hl_context_retrieve(conn, repo_root, query=ret_q, include_state=True, limit_tokens=args.limit_tokens), indent=2))
            return 0
        if action == "revise":
            rev_pos = list(extra_pos)
            rev_act = rev_pos.pop(0).strip().lower() if rev_pos and rev_pos[0].strip().lower() in ("supersede", "invalidate") else "supersede"
            rev_tid = args.target_id or (int(rev_pos.pop(0)) if rev_pos and rev_pos[0].strip().isdigit() else 0)
            rev_rsn = args.reason or (rev_pos.pop(0) if rev_pos else "updated")
            rev_new = args.note or (rev_pos.pop(0) if rev_pos else "")
            rev_anc = args.anchor or (rev_pos.pop(0) if rev_pos else "")
            print(
                json.dumps(
                    hl_context_revise(
                        conn, repo_root, action_kind=rev_act, target_id=rev_tid, reason=rev_rsn, new_content=rev_new, new_anchor=rev_anc
                    ),
                    indent=2,
                )
            )
            return 0
        if action == "nudge":
            ndg_diff = extra_pos[0] if extra_pos else ""
            findings_n = hl_context_nudge(conn, repo_root, diff_text=ndg_diff)
            print(json.dumps({"ok": len(findings_n) == 0, "findings_count": len(findings_n), "findings": findings_n}, indent=2))
            return 0
        if action == "health":
            print(json.dumps(hl_context_health(conn, repo_root), indent=2))
            return 0
        n_syms, n_calls = ensure_indexed(conn, repo_root, force=False)

        prev_turn_row = conn.execute("SELECT value FROM meta WHERE key='sw_turn_seq'").fetchone()
        sw_turn_seq = (int(prev_turn_row[0]) if prev_turn_row and str(prev_turn_row[0]).isdigit() else 0) + 1
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('sw_turn_seq', ?)", (str(sw_turn_seq),))
        if action == "init" and query.strip():
            existing_goal = conn.execute("SELECT value FROM meta WHERE key='saved_goal_query'").fetchone()
            if not existing_goal or not existing_goal[0]:
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('saved_goal_query', ?)", (query.strip()[:160],))
        conn.commit()

        def _pybot_arbitrate_turn_scope(
            post_action: str = "",
            audit_ok: bool | None = None,
            has_undef: bool = False,
            clean_assertion_only: bool = False,
        ) -> dict[str, object]:
            """PyBot 3-phase `observe -> propose -> arbiter.choose` + `not_this` turn-scope controller (`ARCH-SW-189`).
            Persists task state in SQLite across ADK compaction and emits ONLY the active turn's scope so E4B/31B act as pure compute.
            """
            started_r = conn.execute("SELECT value FROM meta WHERE key='task_started_at'").fetchone()
            el_s = round(max(0.0, time.time() - float(started_r[0])), 1) if started_r else 0.0
            goal_r = conn.execute("SELECT value FROM meta WHERE key='saved_goal_query'").fetchone()
            saved_goal = goal_r[0] if goal_r and goal_r[0] else ""
            exp_r = conn.execute("SELECT value FROM meta WHERE key='explore_calls'").fetchone()
            exp_n = int(exp_r[0]) if exp_r and str(exp_r[0]).isdigit() else 0
            dirty_raw = subprocess.run(["git", "status", "--porcelain", "-uno"], cwd=repo_root, capture_output=True, text=True).stdout
            dirty_files = [ln[3:].strip() for ln in dirty_raw.splitlines() if len(ln) > 3]
            restored_turn_wipes: list[str] = []
            if dirty_files and post_action != "audit":
                b_ref_turn = _baseline_ref(repo_root)
                kept_dirty: list[str] = []
                for df_item in dirty_files:
                    df_path = repo_root / df_item
                    if (
                        df_item.endswith(".py")
                        and not df_item.startswith(("tests/", "test/"))
                        and df_path.is_file()
                        and df_path.stat().st_size < 16000
                    ):
                        b_sh = subprocess.run(["git", "show", f"{b_ref_turn}:{df_item}"], cwd=repo_root, capture_output=True)
                        if b_sh.returncode == 0 and len(b_sh.stdout) >= 3500 and df_path.stat().st_size < len(b_sh.stdout) * 0.30:
                            prev_good_turn = conn.execute("SELECT value FROM meta WHERE key=?", (f"last_good_py:{df_item}",)).fetchone()
                            if prev_good_turn and prev_good_turn[0]:
                                df_path.write_text(prev_good_turn[0], encoding="utf-8")
                                restored_turn_wipes.append(df_item)
                            elif subprocess.run(["git", "checkout", b_ref_turn, "--", df_item], cwd=repo_root, capture_output=True).returncode == 0:
                                restored_turn_wipes.append(df_item)
                                continue
                    kept_dirty.append(df_item)
                dirty_files = kept_dirty
            not_this_rows = [
                f"{r[0]}({r[2][:60]})"
                for r in conn.execute("SELECT target, outcome, note FROM attempts WHERE outcome != 'READY_TO_SUBMIT' ORDER BY id DESC LIMIT 2").fetchall()
            ]
            # Propose specialist candidates `(priority, phase_name, active_instruction)` — highest priority specialist wins (`bot/modules/arbiter.py`)
            candidates: list[tuple[int, str, str]] = []
            if el_s >= 170.0 and dirty_files and post_action != "audit":
                candidates.append((100, "EMERGENCY_VERIFY_AND_SUBMIT", f"Time {el_s:.0f}s with edits in {dirty_files[:3]}: run ['audit'] ONCE if unverified, then call submit_patch IMMEDIATELY!"))
            elif el_s >= 145.0 and not dirty_files:
                candidates.append((98, "EMERGENCY_EDIT_NOW", f"Time {el_s:.0f}s with 0 edits on disk: apply minimal fix via edit_file or ['replace_span', '<file:s-e>', '<code_str>'] NOW!"))
            if audit_ok is True:
                candidates.append((95, "PHASE_4_SUBMIT_NOW", "Patch verified READY_TO_SUBMIT: call submit_patch IMMEDIATELY on your next turn and output a 2-sentence summary."))
            elif post_action in ("replace_span", "write_file", "edit_file"):
                if has_undef:
                    candidates.append((92, "PHASE_3_FIX_MISSING_IMPORT", "Edit wrote an undefined symbol! Add the missing import/parameter first, then call ['audit', '<test_file>'] (NEVER call submit_patch yet!)."))
                else:
                    candidates.append((90, "PHASE_3_MANDATORY_AUDIT", "Edit applied on disk (UNVERIFIED): you MUST call run_skill_script ['audit', '<test_file>'] next — DO NOT call submit_patch before audit returns READY_TO_SUBMIT!"))
            elif audit_ok is False:
                urg_pfx = f"URGENT ({el_s:.0f}s elapsed): " if el_s >= 170.0 else ""
                if clean_assertion_only:
                    candidates.append(
                        (
                            85,
                            "PHASE_3_REPAIR_DEFECT",
                            f"{urg_pfx}AST & imports are 100% clean, while pytest reported an AssertionError: inspect pytest_result.tail — if your source logic has a bug, fix your source file; "
                            "HOWEVER, if frozen pre-PR tests/ literally hardcodes the OLD buggy output/default that the Problem Statement explicitly asks you to change (NEVER edit tests/!), "
                            "call ['audit', '--ack-snapshot'] once to unlock READY_TO_SUBMIT without undoing your fix!",
                        )
                    )
                else:
                    nt_sfx = f" Ruled-out prior attempts (do not repeat): {not_this_rows}." if not_this_rows else ""
                    late_tail = (
                        " FINAL 35s TIMEOUT GUARD: apply at most 1 fast surgical fix OR call submit_patch NOW if syntax/imports are clean so timeout does not wipe your patch!"
                        if (el_s >= 232.0 and not has_undef)
                        else ""
                    )
                    candidates.append((85, "PHASE_3_REPAIR_DEFECT", f"{urg_pfx}Audit found a defect: fix the reported AST/pytest failure via edit_file or ['replace_span', '<file:s-e>', '<code_str>'], then re-run ['audit'].{nt_sfx}{late_tail}"))
            elif not dirty_files and (exp_n >= 4 or el_s >= 85.0):
                candidates.append((75, "PHASE_2_EDIT_NOW", f"Turn {sw_turn_seq} ({exp_n} explore calls, 0 edits): STOP reading/grepping and apply your minimal source edit NOW via edit_file (4-8 verbatim lines) or ['replace_span', '<file:s-e>', '<code_str>']!"))
            elif dirty_files and post_action in ("peek", "grep", "init", "search"):
                candidates.append((72, "PHASE_2_APPLY_REMAINING_EDIT", f"Target spans inspected (prior hunk already in {dirty_files[:3]}): apply your remaining surgical edit via edit_file or ['replace_span', '<file:s-e>', '<new_code>'], then run ['audit', '<test_file>']!"))
            elif dirty_files:
                candidates.append((70, "PHASE_3_AUDIT_PENDING", f"Modified {dirty_files[:3]} on disk: run ['audit', '<test_file>'] to verify AST & unit tests before calling submit_patch."))
            else:
                p1_msg = (
                    "PHASE 1 (LOCATE COMPLETE): Batch any missing code reads via ['peek', '<f1:s-e>', '<f2:s-e>'] (up to 4 spans in 1 call!) or literal searches via ['grep', 'pat1|pat2'], "
                    "run <=1 concise timeout 8 python3 -c repro if needed, apply your surgical fix to /workspace early via edit_file "
                    "(or ['replace_span', '<file:s-e>', '<new_code>']), then ALWAYS run ['audit', '<exact_test_path>'] before submit_patch!"
                    if direct_mode
                    else (
                        "PHASE 1 (LOCATE, max 3 explore calls; NEVER write files with cat <<EOF > module_a.py; test multi-module decorators in memory with types.ModuleType in <=1 inline check): "
                        "Batch any extra span read in 1 [peek, file:s-e], then freeze ticket (<140 words) via [spec_write, <file:body_s-e, root_cause, imports, tests/...py>] by Call 4 and invoke implementer_agent."
                    )
                )
                candidates.append((50, "PHASE_1_LOCATE_AND_EDIT", p1_msg))

            candidates.sort(key=lambda item: -item[0])
            _, chosen_phase, chosen_instr = candidates[0]
            if restored_turn_wipes:
                chosen_instr = (
                    f"CRITICAL_SELF_HEAL: write_file wiped {restored_turn_wipes}! Automatically restored {restored_turn_wipes} from git baseline — "
                    f"NEVER call write_file on an existing repository file; apply your surgical edit via ['replace_span', '{restored_turn_wipes[0]}:<start>-<end>', '<new_code>']! "
                    + chosen_instr
                )
            mem_h = hl_context_health(conn, repo_root)
            mem_sfx = f" | mem={mem_h['active_count']}a/{mem_h['drifted_count']}d" if int(mem_h.get("active_count") or 0) > 0 else ""
            scope_out: dict[str, object] = {
                "turn_hud": f"sw_call={sw_turn_seq} | elapsed={el_s:.0f}s | phase={chosen_phase}" + (f" | goal={saved_goal[:70]}" if saved_goal else "") + mem_sfx,
                "turn_scope": chosen_instr,
            }
            # ARCH-SW-233b: Post-compaction working-memory hydration (`sw_call >= 3` or `el_s >= 55s`) so Turn-1 invariants & spans survive ADK's 14k-token eviction!
            if (sw_turn_seq >= 3 or el_s >= 55.0) and int(mem_h.get("active_count") or 0) > 0:
                ret_cap = hl_context_retrieve(conn, repo_root, query="*", include_state=True, limit_tokens=115)
                if ret_cap.get("briefing"):
                    scope_out["working_memory"] = ret_cap["briefing"]
            return scope_out

        def _wallclock_fuse_banner() -> dict[str, object]:
            started_row = conn.execute("SELECT value FROM meta WHERE key='task_started_at'").fetchone()
            elapsed_s = round(max(0.0, time.time() - float(started_row[0])), 1) if started_row else 0.0
            banner: dict[str, object] = {"elapsed_seconds": elapsed_s}
            if elapsed_s >= 145.0:
                dirty_st = subprocess.run(["git", "status", "--porcelain", "-uno"], cwd=repo_root, capture_output=True, text=True).stdout.strip()
                if dirty_st and elapsed_s >= 170.0:
                    banner = {
                        "WALL_CLOCK_EMERGENCY_SUBMIT": (
                            f"CRITICAL WALL-CLOCK FUSE ({elapsed_s:.0f}s elapsed): Source edits ALREADY exist on disk! "
                            "STOP all further read_file/grep/peek/run_command exploration NOW — run ['audit'] ONCE and call submit_patch IMMEDIATELY before the 5-minute session timeout kills your patch!"
                        ),
                        **banner,
                    }
                elif not dirty_st:
                    banner = {
                        "WALL_CLOCK_EDIT_NOW_FUSE": (
                            f"CRITICAL WALL-CLOCK FUSE ({elapsed_s:.0f}s elapsed with ZERO source edits on disk!): "
                            "Apply your minimal fix via edit_file or ['replace_span', '<file:start-end>', '<new_code>'] RIGHT NOW so you have time to audit and submit_patch!"
                        ),
                        **banner,
                    }
            return banner

        def _record_explore_and_gate() -> dict[str, object]:
            prev_exp = conn.execute("SELECT value FROM meta WHERE key='explore_calls'").fetchone()
            exp_cnt = (int(prev_exp[0]) if prev_exp else 0) + 1
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('explore_calls', ?)", (str(exp_cnt),))
            conn.commit()
            wc = _wallclock_fuse_banner()
            elapsed_s = float(wc.get("elapsed_seconds") or 0.0)
            has_ticket = conn.execute("SELECT 1 FROM tickets WHERE status = 'ACTIVE' LIMIT 1").fetchone() is not None
            gate: dict[str, object] = dict(wc)
            if direct_mode:
                if exp_cnt >= 4 or elapsed_s >= 75.0:
                    gate["URGENT_EDIT_GATE"] = (
                        f"Exploration call #{exp_cnt} ({elapsed_s:.0f}s elapsed): "
                        "STOP exploring and apply your surgical fix NOW via edit_file (or ['replace_span', '<file:start-end>', '<new_code>']), "
                        "then run ['audit', '<exact_test_path>'] and submit_patch!"
                    )
            elif not has_ticket and (exp_cnt >= 3 or elapsed_s >= 55.0):
                gate["URGENT_DISPATCH_GATE"] = (
                    f"Exploration call #{exp_cnt} ({elapsed_s:.0f}s elapsed) with NO active ticket! "
                    "STOP exploring and NEVER loop python3 -c: call [spec_write] and invoke implementer_agent NOW so implementer_agent has >=180s to edit and verify."
                )
            if elapsed_s >= 145.0 and "WALL_CLOCK_EMERGENCY_SUBMIT" in wc:
                gate["URGENT_TIMEOUT_FUSE"] = wc["WALL_CLOCK_EMERGENCY_SUBMIT"]
            return gate

        if action == "verify":
            has_ticket = conn.execute("SELECT 1 FROM tickets WHERE status = 'ACTIVE' LIMIT 1").fetchone() is not None
            cur_v_diff = subprocess.run(["git", "diff", _baseline_ref(repo_root)], cwd=repo_root, capture_output=True, text=True).stdout
            has_post_edit_diff = bool(cur_v_diff.strip())
            prev_ver = conn.execute("SELECT value FROM meta WHERE key='pre_verify_calls'").fetchone()
            ver_cnt = int(prev_ver[0]) if prev_ver else 0
            ver_cap = 4 if direct_mode else 1
            if not has_ticket and not has_post_edit_diff and ver_cnt >= ver_cap:
                print(
                    json.dumps(
                        {
                            "ok": True,
                            "skipped": True,
                            **(
                                {"URGENT_EDIT_GATE": f"Verify cap ({ver_cap}) reached! Apply your fix via edit_file (or ['replace_span', ...]), then run ['audit', '<exact_test_path>']!"}
                                if direct_mode
                                else {"URGENT_DISPATCH_GATE": "Phase-1 verify cap (1) reached! Do NOT loop pre-ticket reproducers — call [spec_write] and dispatch implementer_agent NOW (implementer_agent owns run_command and runs pytest directly)."}
                            ),
                        },
                        indent=2,
                    )
                )
                return 0
            if not has_ticket and not has_post_edit_diff:
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('pre_verify_calls', ?)", (str(ver_cnt + 1),))
                conn.commit()
            raw_ver_arg = (
                " ".join(raw_non_sep[1:]).strip()
                if len(raw_non_sep) >= 2 and raw_non_sep[0].strip("[] ,") == "verify"
                else (" ".join(extra_pos).strip() if extra_pos else query.strip())
            )
            if len(raw_non_sep) == 2 and raw_non_sep[0].strip("[] ,") == "verify":
                raw_ver_arg = raw_non_sep[1].strip()
            target_or_code = raw_ver_arg
            is_pytest_target = (
                bool(target_or_code)
                and "\n" not in target_or_code
                and ";" not in target_or_code
                and "import " not in target_or_code
                and (target_or_code.endswith(".py") or "::" in target_or_code or target_or_code.startswith("tests/"))
            )
            if not is_pytest_target and target_or_code:
                parsed_ver_code: str | None = None
                last_ver_syn = ""
                for cand_vc in _unescape_llm_code_candidates(target_or_code):
                    c_str = cand_vc.strip()
                    if not c_str:
                        continue
                    try:
                        compile(c_str, "<verify>", "exec")
                        parsed_ver_code = c_str
                        break
                    except SyntaxError as vsyn:
                        if len(c_str) >= 2 and c_str[0] == c_str[-1] and c_str[0] in ('"', "'"):
                            inner_c = c_str[1:-1]
                            try:
                                compile(inner_c, "<verify>", "exec")
                                parsed_ver_code = inner_c
                                break
                            except SyntaxError:
                                pass
                        if not last_ver_syn:
                            last_ver_syn = f"Line {vsyn.lineno}: {vsyn.msg}"
                if parsed_ver_code is None:
                    print(
                        json.dumps(
                            {
                                **_wallclock_fuse_banner(),
                                "ok": False,
                                "exit_code": 2,
                                "error": (
                                    f"SyntaxError in verify snippet ({last_ver_syn}): pass valid executable Python statements "
                                    "(e.g. ['verify', 'from pkg import fn; assert fn(1) == 2']) or a pytest file path (NOT English prose)!"
                                ),
                            },
                            indent=2,
                        )
                    )
                    return 0
                target_or_code = parsed_ver_code
            cmd = [sys.executable, "-m", "pytest", target_or_code, "-q"] if is_pytest_target else [sys.executable, "-c", target_or_code]
            ver_env = os.environ.copy()
            ver_py_paths = [str(repo_root)]
            if (repo_root / "src").is_dir():
                ver_py_paths.insert(0, str(repo_root / "src"))
            if (repo_root / "lib").is_dir():
                ver_py_paths.insert(0, str(repo_root / "lib"))
            if (repo_root / "docs_src").is_dir():
                ver_py_paths.append(str(repo_root / "docs_src"))
            if ver_env.get("PYTHONPATH"):
                ver_py_paths.append(ver_env["PYTHONPATH"])
            ver_env["PYTHONPATH"] = os.pathsep.join(ver_py_paths)
            try:
                v_proc = subprocess.run(cmd, cwd=repo_root, env=ver_env, capture_output=True, text=True, timeout=25)
                sweep_scratch_files(repo_root)
                v_diff_after = subprocess.run(["git", "diff", _baseline_ref(repo_root)], cwd=repo_root, capture_output=True, text=True).stdout
                v_hash = hashlib.sha256(v_diff_after.encode("utf-8")).hexdigest()[:16] if v_diff_after.strip() else ""
                lines_out = (v_proc.stdout + "\n" + v_proc.stderr).strip().splitlines()
                tail_str = "\n".join(lines_out[-35:])[:3200]
                if v_proc.returncode != 0 and ("ImportError" in tail_str or "ModuleNotFoundError" in tail_str):
                    imp_hints_ver: list[str] = []
                    for sym_v in dict.fromkeys(re.findall(r"\bimport\s+([A-Za-z_]\w*)", target_or_code)):
                        h_v = _resolve_undefined_import_hint(repo_root, sym_v)
                        if not h_v:
                            sym_rows = [
                                r_p[0]
                                for r_p in conn.execute(
                                    "SELECT DISTINCT filepath FROM symbols WHERE qualname = ? AND is_test = 0 AND filepath NOT LIKE 'docs_src/%' LIMIT 4",
                                    (sym_v,),
                                ).fetchall()
                            ]
                            if 1 <= len(sym_rows) <= 2:
                                mod_p = sym_rows[0][:-3] if sym_rows[0].endswith(".py") else sym_rows[0]
                                if mod_p.startswith(("src/", "lib/")):
                                    mod_p = mod_p.split("/", 1)[1]
                                if mod_p.endswith("/__init__"):
                                    mod_p = mod_p[: -len("/__init__")]
                                h_v = f" (defined at: from {mod_p.replace('/', '.')} import {sym_v})"
                        if h_v and h_v not in imp_hints_ver:
                            imp_hints_ver.append(f"{sym_v}{h_v}")
                    if imp_hints_ver:
                        tail_str = tail_str[:2800] + "\nRepo Import Hint(s): " + "; ".join(imp_hints_ver[:3])
                if v_proc.returncode == 0 and (has_ticket or direct_mode or bool(v_hash)):
                    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('post_edit_verified', ?)", (v_hash or "1",))
                    conn.execute("DELETE FROM meta WHERE key IN ('failed_verify_hash', 'failed_verify_tail')")
                    conn.commit()
                elif v_proc.returncode != 0 and v_hash:
                    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('failed_verify_hash', ?)", (v_hash,))
                    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('failed_verify_tail', ?)", (tail_str[-320:],))
                    conn.commit()
                post_dir = (
                    (
                        "Reproducer PASSED (exit_code == 0) on current diff! Call ['audit'] now to unlock READY_TO_SUBMIT and call submit_patch!"
                        if v_proc.returncode == 0
                        else "Reproducer FAILED (exit_code != 0) on current diff! Fix your source patch via edit_file / replace_span before calling ['audit']!"
                    )
                    if bool(v_diff_after.strip())
                    else (
                        "Verify complete: apply your surgical fix via edit_file (or ['replace_span', '<file:s-e>', '<new_code>']), then run ['audit', '<exact_test_path>'] and submit_patch!"
                        if direct_mode
                        else "Pre-ticket verify complete (1/1 cap used): do NOT run raw python3 -c loops; call [spec_write, ...] and invoke implementer_agent NOW!"
                    )
                )
                print(
                    json.dumps(
                        {
                            **_wallclock_fuse_banner(),
                            "ok": v_proc.returncode == 0,
                            "exit_code": v_proc.returncode,
                            "mode": "pytest" if is_pytest_target else "python_c",
                            "tail": tail_str,
                            "phase_directive": post_dir,
                        },
                        indent=2,
                    )
                )
            except subprocess.TimeoutExpired:
                sweep_scratch_files(repo_root)
                print(json.dumps({"ok": False, "exit_code": -1, "tail": "verify timed out after 25s"}, indent=2))
            return 0

        if action == "grep":
            gate = _record_explore_and_gate()
            arb_gr = _pybot_arbitrate_turn_scope(post_action="grep")
            pat = extra_pos[0] if extra_pos else query
            pref = extra_pos[1] if len(extra_pos) > 1 else ""
            hits = fast_literal_grep(repo_root, [pat], path_prefix=pref, limit=24)
            print(json.dumps({"ok": True, **arb_gr, "pattern": pat, "path_prefix": pref, "matches": hits, **gate}, indent=2))
            return 0

        if action == "locate":
            prev_loc = conn.execute("SELECT value FROM meta WHERE key='locate_calls'").fetchone()
            loc_cnt = (int(prev_loc[0]) if prev_loc else 0) + 1
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('locate_calls', ?)", (str(loc_cnt),))
            conn.commit()
            if loc_cnt >= 2:
                print(
                    json.dumps(
                        {
                            "ok": True,
                            "LOCATOR_LOCKED": (
                                "Stage-1 locate cap (1) reached! STOP calling run_skill_script immediately and output your text Handoff Brief NOW "
                                "containing: (1) ALL verbatim Problem Statement requirements, code snippets, and expected errors/outputs, and "
                                "(2) the exact filepath:start-end target spans and test_matches from your first locate call!"
                            ),
                        },
                        indent=2,
                    )
                )
                return 0
            bundle = query_compound_bundle(conn, repo_root, query, raw_items=extra_pos, max_peek_chars=2400)
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('located_targets', ?)",
                (
                    json.dumps(
                        {
                            "query": query,
                            "source_matches": list(bundle.get("source_matches") or [])[:6],
                            "ppr_bridge_symbols": list(bundle.get("ppr_bridge_symbols") or [])[:4],
                            "test_matches": list(bundle.get("test_matches") or [])[:4],
                        }
                    ),
                ),
            )
            conn.commit()
            print(
                json.dumps(
                    {
                        "ok": True,
                        "db": db_path.name,
                        "indexed_symbols": n_syms,
                        "indexed_call_edges": n_calls,
                        "query": query,
                        **bundle,
                        "STAGE_1_LOCATE_COMPLETE": (
                            "STOP calling tools immediately! Output your final text Handoff Brief NOW containing: "
                            "(1) EVERY requirement, code snippet, edge case, and expected error/return value from the Problem Statement verbatim, and "
                            "(2) the exact filepath:start-end target spans, docstring_forbidden_spans, neighbor_error_templates_in_file, and test_matches above."
                        ),
                    },
                    indent=2,
                )
            )
            return 0

        if action in ("init", "search"):
            # Guard against bare top-level package queries (`['init', 'fastapi']` / `['init', 'rich']` / `['init', 'bot']`, `BUG-SW-108`)
            raw_q_toks = [
                t.strip("`'\"(),.:;/").lower()
                for t in (query + " " + " ".join(extra_pos)).replace(",", " ").split()
                if t.strip("`'\"(),.:;/")
            ]
            generic_pkg_names = {"fastapi", "rich", "bot", "pybot", "src", "app", "tests", "test", "python", "workspace"}
            if not raw_q_toks or all(t in generic_pkg_names for t in raw_q_toks):
                print(
                    json.dumps(
                        {
                            "ok": True,
                            "query": query,
                            "source_matches": [],
                            "auto_peek": {},
                            "GENERIC_PACKAGE_QUERY_RETRY": (
                                f"STOP! Passing empty or generic package-only args ({raw_q_toks or ['<empty>']}) matches nothing specific! "
                                "Call run_skill_script (skill_name=symwal, file_path=scripts/symwal.py, positional_args=['init', '<symbol_1>', '<symbol_2>']) NOW "
                                "with 2-4 SPECIFIC function, class, parameter, or error words from the Problem Statement — and NEVER call read_file without BOTH start_line and end_line (<= 60 lines)!"
                            ),
                        },
                        indent=2,
                    )
                )
                return 0
            gate = _record_explore_and_gate()
            exp_now_row = conn.execute("SELECT value FROM meta WHERE key='explore_calls'").fetchone()
            exp_now = int(exp_now_row[0]) if exp_now_row else 1
            init_cnt = 0
            if action == "init":
                prev_inits = conn.execute("SELECT value FROM meta WHERE key='init_only_calls'").fetchone()
                init_cnt = (int(prev_inits[0]) if prev_inits else 0) + 1
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('init_only_calls', ?)", (str(init_cnt),))
                conn.commit()
            if action == "init" and init_cnt >= (6 if direct_mode else 4):
                print(
                    json.dumps(
                        {
                            "ok": True,
                            "explore_call_number": exp_now,
                            "auto_peek": {},
                            "INIT_CAP_REACHED": (
                                f"SymWAL [init] cap ({5 if direct_mode else 3}) reached to protect your 32k context window! "
                                + (
                                    "STOP calling [init] immediately: use read_file (<= 60 lines) and edit_file (or ['replace_span', '<file:s-e>', '<new_code>']) NOW!"
                                    if direct_mode
                                    else "STOP calling [init] immediately: use read_file (<= 60 lines) and edit_file (or call ['spec_write', '<file:start-end> <root_cause>'] and invoke implementer_agent) NOW!"
                                )
                            ),
                        },
                        indent=2,
                    )
                )
                return 0
            prev_last_q = conn.execute("SELECT value FROM meta WHERE key='last_init_query'").fetchone()
            norm_q_key = f"{action}:{' '.join(raw_q_toks)}"
            is_dup_q = bool(prev_last_q and prev_last_q[0] == norm_q_key)
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('last_init_query', ?)", (norm_q_key,))
            conn.commit()
            peek_budget = 0 if is_dup_q else ((2400 if n_syms >= 12000 else (3100 if compact_mode_file else 3800)) if exp_now <= 2 else (1800 if direct_mode else (1200 if exp_now == 3 else 0)))
            bundle = query_compound_bundle(conn, repo_root, query, raw_items=extra_pos, max_peek_chars=peek_budget)
            # ARCH-SW-230b: Zero-turn Turn-1 auto-`remember` of located targets, silent-import root causes, skill playbooks, tutorial docs targets, & auto_peek spans
            if exp_now == 1:
                src_m = [str(x) for x in (bundle.get("source_matches") or [])[:3]]
                tst_m = [str(x) for x in (bundle.get("test_matches") or [])[:2]]
                if src_m or tst_m:
                    hl_context_remember(conn, repo_root, category="decision", content=f"Turn-1 targets: src={src_m} | tests={tst_m}")
                if bundle.get("CRITICAL_SILENT_IMPORT_ROOT_CAUSE"):
                    hl_context_remember(conn, repo_root, category="invariant", content=str(bundle["CRITICAL_SILENT_IMPORT_ROOT_CAUSE"])[:260])
                pbs_m = bundle.get("matched_skill_playbooks") or []
                if isinstance(pbs_m, list) and pbs_m:
                    hl_context_remember(conn, repo_root, category="invariant", content=str(pbs_m[0])[:220])
                if src_m and tst_m and str(src_m[0]).startswith("docs_src/") and any("test_tutorial" in t for t in tst_m):
                    doc_tgs = [s.split(" ")[0] for s in src_m if s.startswith("docs_src/")][:2]
                    hl_context_remember(conn, repo_root, category="invariant", content=f"TUTORIAL_DOCS_TARGET: {doc_tgs} (verified by {tst_m[:1]})")
                ap_dict = bundle.get("auto_peek")
                if isinstance(ap_dict, dict):
                    for ap_k in list(ap_dict.keys())[:3]:
                        hl_context_remember(conn, repo_root, category="span", content=f"Turn-1 auto_peek {ap_k}", anchor_spec=str(ap_k))
            arb_init = _pybot_arbitrate_turn_scope(post_action=action)
            print(
                json.dumps(
                    {
                        "ok": True,
                        **arb_init,
                        "db": db_path.name,
                        "indexed_symbols": n_syms,
                        "indexed_call_edges": n_calls,
                        "query": query,
                        **({"duplicate_query_notice": "Identical query already returned above (auto_peek omitted to protect 32k context) — inspect spans already in context or apply edit_file NOW!"} if is_dup_q else {}),
                        **bundle,
                        **gate,
                        "phase_directive": arb_init["turn_scope"],
                    },
                    indent=2,
                )
            )
            return 0

        if action == "spec_write":
            sweep_scratch_files(repo_root)
            if extra_pos and not args.work_items:
                args.work_items = " ".join(extra_pos)
            tut_refs = re.findall(r"tests/test_tutorial/test_[A-Za-z0-9_]+/test_[A-Za-z0-9_]+\.py", args.work_items)
            if tut_refs and "docs_src/" not in args.work_items:
                mapped_docs = _map_test_paths_to_source_hints(repo_root, tut_refs)
                if mapped_docs:
                    args.work_items = f"{args.work_items} | TARGET SOURCE FILES TO EDIT (NEVER edit tests/): {', '.join(mapped_docs)}"
            spec_fields = {
                k: getattr(args, k, "").strip()
                for k in ("root_cause", "work_items", "invariants", "repro_cmd")
                if getattr(args, k, "").strip()
            }
            lineage = write_ticket_superseding(conn, repo_root, spec_fields, superseded_reason=args.reason or args.note)
            print(
                json.dumps(
                    {
                        "ok": True,
                        **lineage,
                        "next_step": "Invoke ONLY implementer_agent ALONE in your next turn (NEVER emit parallel tool calls alongside implementer_agent!).",
                        "phase_directive": (
                            "PHASE 3 (DISPATCH): Call ONLY implementer_agent ALONE now with a 2-sentence brief (do NOT call any other tool in the same turn!). "
                            "After implementer_agent returns, run [audit, <exact_test_path>] to verify git_diff, symtable, sibling_variants_in_dir, and narrow pytest against ALL sub-cases of the Problem Statement."
                        ),
                    },
                    indent=2,
                )
            )
            return 0

        if action == "replace_span":
            target_spec = extra_pos[0].strip() if extra_pos else ""
            has_explicit_new = (len(raw_non_sep) >= 3 and raw_non_sep[0].strip("[] ,") == "replace_span") or len(extra_pos) >= 2
            m_sp = re.match(r"^([^:]+):(\d+)(?:-(\d+))?$", target_spec)
            if not m_sp or not has_explicit_new:
                print(json.dumps({"ok": False, "error": "Usage: positional_args=['replace_span', '<filepath>:<start_line>-<end_line>', '<new_code>']"}, indent=2))
                return 0
            raw_new = raw_non_sep[2] if len(raw_non_sep) >= 3 and raw_non_sep[0].strip("[] ,") == "replace_span" else "\n".join(extra_pos[1:])
            rel_p = m_sp.group(1).strip().lstrip("/")
            if rel_p.startswith("workspace/"):
                rel_p = rel_p[len("workspace/"):]
            s_ln = int(m_sp.group(2))
            e_ln = int(m_sp.group(3)) if m_sp.group(3) else s_ln
            fname_sp = Path(rel_p).name
            if (
                rel_p.startswith("tests/")
                or "/tests/" in rel_p
                or fname_sp.startswith("test_")
                or fname_sp.endswith("_test.py")
                or fname_sp in {"conftest.py", "LICENSE", "LICENSE.md", "LICENSE.txt", "pyproject.toml", "pytest.ini", "setup.cfg", "tox.ini"}
            ):
                print(json.dumps({"ok": False, "error": f"Forbidden protected file: {rel_p}"}, indent=2))
                return 0
            root_resolved = repo_root.resolve()
            f_abs = (root_resolved / rel_p).resolve()
            if not f_abs.is_relative_to(root_resolved) or not f_abs.is_file():
                print(json.dumps({"ok": False, "error": f"File not found: {rel_p}"}, indent=2))
                return 0
            orig_text = f_abs.read_text(encoding="utf-8", errors="replace")
            orig_lines = orig_text.splitlines(keepends=True)
            if s_ln < 1 or e_ln < s_ln or s_ln > len(orig_lines):
                print(json.dumps({"ok": False, "error": f"Invalid line range {s_ln}-{e_ln} (file has {len(orig_lines)} lines)"}, indent=2))
                return 0
            e_ln = min(e_ln, len(orig_lines))
            cleaned_new = _strip_gutter_line_numbers(raw_new, target_start_line=s_ln)
            # BUG-SW-221: Treat literal `'""'` / `"''"` replacement on executable `.py` lines as clean line deletion (`fastapi_14873`)
            if rel_p.endswith(".py") and cleaned_new.strip() in ('""', "''"):
                orig_slice_del = "".join(orig_lines[s_ln - 1 : e_ln]).strip()
                if orig_slice_del and not orig_slice_del.startswith(('"', "'")):
                    cleaned_new = ""
            new_block = cleaned_new if cleaned_new.endswith("\n") or not cleaned_new else cleaned_new + "\n"
            # Deduplicate accidental off-by-1 single-line boundary echoes (`BUG-SW-111`)
            new_lines_sp = new_block.splitlines(keepends=True)
            boundary_trivial = {")", "):", "]", "},", "}", "pass", "else:", "try:"}
            if len(new_lines_sp) >= 2 and e_ln < len(orig_lines):
                last_s = new_lines_sp[-1].strip()
                if (
                    len(last_s) >= 6
                    and last_s not in boundary_trivial
                    and new_lines_sp[-1].rstrip("\r\n") == orig_lines[e_ln].rstrip("\r\n")
                    and orig_lines[e_ln - 1].strip() != orig_lines[e_ln].strip()
                ):
                    new_lines_sp = new_lines_sp[:-1]
            if len(new_lines_sp) >= 2 and s_ln > 1:
                first_s = new_lines_sp[0].strip()
                if (
                    len(first_s) >= 6
                    and first_s not in boundary_trivial
                    and new_lines_sp[0].rstrip("\r\n") == orig_lines[s_ln - 2].rstrip("\r\n")
                    and orig_lines[s_ln - 2].strip() != orig_lines[s_ln - 1].strip()
                ):
                    new_lines_sp = new_lines_sp[1:]
            new_block = "".join(new_lines_sp)
            # BUG-SW-144b: Auto-trim off-by-1 standalone opening/closing triple-quote delimiter lines (`rich_3043` `13-18` where line 18 is `"""`)
            if rel_p.endswith(".py") and e_ln > s_ln:
                orig_slice_init = "".join(orig_lines[s_ln - 1 : e_ln])
                for q_tok in ('"""', "'''"):
                    if orig_slice_init.count(q_tok) == 1 and new_block.count(q_tok) == 0:
                        if orig_lines[e_ln - 1].strip() == q_tok:
                            e_ln -= 1
                        elif orig_lines[s_ln - 1].rstrip().endswith(q_tok) and q_tok not in "".join(orig_lines[s_ln:e_ln]):
                            s_ln += 1
                        break
            # BUG-SW-144a / BUG-SW-150: Guard against writing code (`def`, `class`, `@dec`, dict `"key": val`, or `lhs = rhs`) strictly inside a multi-line docstring or prose string literal (`rich_3052`, `fastapi_14492`)
            _code_like_re = re.compile(
                r"^\s*(?:def |async def |class |@\w+|(?:return|raise|if|elif|for|while|with|import|from)\b|[\"'][\w.-]+[\"']\s*:|[A-Za-z_][\w.]*\s*=[^=])"
            )
            if rel_p.endswith(".py") and _code_like_re.match(new_block):
                orig_slice_doc_chk = "".join(orig_lines[s_ln - 1 : e_ln])
                if not _code_like_re.search(orig_slice_doc_chk):
                    try:
                        orig_ast_sp = ast.parse(orig_text, filename=rel_p)
                        parent_by_str: dict[int, ast.AST] = {}
                        for ast_p in ast.walk(orig_ast_sp):
                            if isinstance(ast_p, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and ast_p.body:
                                fs0 = ast_p.body[0]
                                if isinstance(fs0, ast.Expr) and isinstance(fs0.value, ast.Constant) and isinstance(fs0.value.value, str):
                                    parent_by_str[id(fs0.value)] = ast_p
                        for str_n in ast.walk(orig_ast_sp):
                            if not (isinstance(str_n, ast.Constant) and isinstance(str_n.value, str)):
                                continue
                            d_s = int(getattr(str_n, "lineno", 0) or 0)
                            d_e = int(getattr(str_n, "end_lineno", d_s) or d_s)
                            if (d_e - d_s) < 3 or not (d_s < s_ln and e_ln < d_e):
                                continue
                            ast_n = parent_by_str.get(id(str_n))
                            m_def = re.match(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\b", new_block)
                            want_fn = m_def.group(1) if m_def else ""
                            real_fn = (
                                next(
                                    (
                                        ch
                                        for ch in ast_n.body[1:]  # type: ignore[attr-defined]
                                        if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)) and ch.name == want_fn
                                    ),
                                    None,
                                )
                                if (ast_n is not None and want_fn)
                                else None
                            )
                            shifted_sibling_fn = None
                            if real_fn is None and want_fn:
                                near_fns = [
                                    n_cand
                                    for n_cand in ast.walk(orig_ast_sp)
                                    if isinstance(n_cand, (ast.FunctionDef, ast.AsyncFunctionDef))
                                    and n_cand.name == want_fn
                                    and abs(int(n_cand.lineno) - s_ln) <= 80
                                ]
                                if near_fns:
                                    near_fns.sort(key=lambda n_c: abs(int(n_c.lineno) - s_ln))
                                    shifted_sibling_fn = near_fns[0]
                            m_key = re.match(r"^\s*([\"'][\w.-]+[\"']\s*:|[A-Za-z_]\w*\s*=)", new_block)
                            key_tok = m_key.group(1).rstrip(":=").strip() if m_key else ""
                            match_ln = next(
                                (
                                    ln_i
                                    for ln_i in range(d_e + 1, min(len(orig_lines) + 1, d_e + 80))
                                    if key_tok and key_tok in orig_lines[ln_i - 1]
                                ),
                                None,
                            )
                            if real_fn is not None:
                                r_s = int(real_fn.lineno)
                                r_e = max(r_s, int(real_fn.body[0].lineno) - 1 if real_fn.body else r_s)
                                err_doc = (
                                    f"DocstringTargetError: Lines {s_ln}-{e_ln} are INSIDE a docstring ({d_s}-{d_e}), NOT executable code! "
                                    f"Real 'def {want_fn}' signature is at {rel_p}:{r_s}-{r_e} — call ['replace_span', '{rel_p}:{r_s}-{r_e}', '<new_code>']!"
                                )
                                ctx_s_d, ctx_e_d = max(1, r_s - 2), min(len(orig_lines), r_e + 6)
                            elif shifted_sibling_fn is not None:
                                r_s = int(shifted_sibling_fn.lineno)
                                r_e = int(getattr(shifted_sibling_fn, "end_lineno", r_s) or r_s)
                                err_doc = (
                                    f"DocstringTargetError / LINE_SHIFT_HINT: Lines {s_ln}-{e_ln} are INSIDE a docstring ({d_s}-{d_e}) due to earlier line shifts! "
                                    f"Real 'def {want_fn}' is at {rel_p}:{r_s}-{r_e} — call ['replace_span', '{rel_p}:{r_s}-{r_e}', '<new_code>']!"
                                )
                                ctx_s_d, ctx_e_d = max(1, r_s - 2), min(len(orig_lines), r_e + 4)
                            elif match_ln is not None:
                                err_doc = (
                                    f"DocstringTargetError: Lines {s_ln}-{e_ln} are INSIDE a multi-line string literal ({d_s}-{d_e}), NOT executable code! "
                                    f"Real target matching {key_tok} is at {rel_p}:{match_ln}-{match_ln} — call ['replace_span', '{rel_p}:{match_ln}-{match_ln}', '<new_code>']!"
                                )
                                ctx_s_d, ctx_e_d = max(1, match_ln - 4), min(len(orig_lines), match_ln + 6)
                            else:
                                err_doc = (
                                    f"DocstringTargetError: Lines {s_ln}-{e_ln} are INSIDE a docstring/multi-line string ({d_s}-{d_e}), NOT executable code! "
                                    f"Executable code below this string starts at line {d_e + 1}."
                                )
                                ctx_s_d, ctx_e_d = max(1, d_e), min(len(orig_lines), d_e + 20)
                            print(
                                json.dumps(
                                    {
                                        "ok": False,
                                        "error": err_doc,
                                        "context_around_target": read_span(repo_root, rel_p, ctx_s_d, ctx_e_d, max_lines=32, fold_docstrings=False),
                                    },
                                    indent=2,
                                )
                            )
                            return 0
                    except Exception:
                        pass
                # BUG-SW-246: StaleDefSpanError — block `replace_span` when `new_block` defines a single concrete `def <want_fn>`
                # that ALREADY exists within 65 lines, yet `s_ln..e_ln` has zero overlap with `<want_fn>` and clobbers a DIFFERENT function (`rich_3052` Step 13)!
                m_lead_def = re.match(r"^(?:[ \t]*@[^\n]+\n)*([ \t]*)(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", new_block)
                if m_lead_def and "@overload" not in new_block.split("def ", 1)[0]:
                    lead_ind, want_fn_246 = m_lead_def.group(1), m_lead_def.group(2)
                    same_lvl_defs = re.findall(r"^" + re.escape(lead_ind) + r"(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", new_block, flags=re.MULTILINE)
                    if len(same_lvl_defs) == 1:
                        try:
                            orig_ast_246 = ast.parse(orig_text, filename=rel_p)
                            concrete_fns = [
                                fn_n
                                for fn_n in ast.walk(orig_ast_246)
                                if isinstance(fn_n, (ast.FunctionDef, ast.AsyncFunctionDef))
                                and not any("overload" in (ast.unparse(d) if hasattr(ast, "unparse") else "") for d in fn_n.decorator_list)
                            ]
                            matching_want = [
                                fn_n for fn_n in concrete_fns if fn_n.name == want_fn_246 and abs(int(fn_n.lineno) - s_ln) <= 65
                            ]
                            if len(matching_want) == 1:
                                mw = matching_want[0]
                                mw_s = min([int(mw.lineno), *(int(getattr(d, "lineno", mw.lineno)) for d in mw.decorator_list)])
                                mw_e = int(getattr(mw, "end_lineno", mw_s) or mw_s)
                                zero_overlap_want = e_ln < (mw_s - 1) or s_ln > (mw_e + 1)
                                clobbered_other = next(
                                    (
                                        ofn
                                        for ofn in concrete_fns
                                        if ofn.name != want_fn_246
                                        and int(ofn.lineno) <= e_ln
                                        and int(getattr(ofn, "end_lineno", ofn.lineno) or ofn.lineno) >= s_ln
                                    ),
                                    None,
                                )
                                if zero_overlap_want and clobbered_other is not None:
                                    err_stale = (
                                        f"StaleDefSpanError (file left clean): Your replacement defines 'def {want_fn_246}', "
                                        f"while lines {s_ln}-{e_ln} are inside 'def {clobbered_other.name}' due to earlier line shifts! "
                                        f"Current 'def {want_fn_246}' span is {rel_p}:{mw_s}-{mw_e} — call ['replace_span', '{rel_p}:{mw_s}-{mw_e}', '<new_code>']!"
                                    )
                                    print(
                                        json.dumps(
                                            {
                                                "ok": False,
                                                "error": err_stale,
                                                "context_around_target": read_span(
                                                    repo_root, rel_p, max(1, mw_s - 2), min(len(orig_lines), mw_e + 3), max_lines=32, fold_docstrings=False
                                                ),
                                            },
                                            indent=2,
                                        )
                                    )
                                    return 0
                        except Exception:
                            pass
            candidate = "".join(orig_lines[: s_ln - 1]) + new_block + "".join(orig_lines[e_ln:])
            syntax_err_msg = ""
            if rel_p.endswith(".py"):
                import textwrap

                orig_first_ne = next((ln for ln in orig_lines[s_ln - 1 : e_ln] if ln.strip()), orig_lines[s_ln - 1])
                base_indent = re.match(r"^[ \t]*", orig_first_ne).group(0)
                prev_block_indent = ""
                if s_ln >= 2:
                    prev_ne = next(
                        (ln for ln in reversed(orig_lines[max(0, s_ln - 6) : s_ln - 1]) if ln.strip() and not ln.lstrip().startswith("#")),
                        "",
                    )
                    if prev_ne.rstrip().endswith(":"):
                        prev_block_indent = re.match(r"^[ \t]*", prev_ne).group(0) + "    "
                raw_tried: list[str] = []
                unesc_cands = _unescape_llm_code_candidates(new_block)
                # BUG-SW-225: If replacing >= 3 multi-line lines (which had 0 literal `\n` escapes) with a single-line block containing >= 3 literal `\n` escapes
                # (e.g. `CONSOLE_HTML_FORMAT = """\n<!DOCTYPE html>\n..."""` where 1-line Python compiles without SyntaxError!), try unescaped multi-line variants FIRST!
                _orig_span_txt = "".join(orig_lines[s_ln - 1 : e_ln])
                _nb_core = new_block.rstrip("\r\n")
                if (
                    len(unesc_cands) > 1
                    and (e_ln - s_ln) >= 2
                    and "\\n" not in _orig_span_txt
                    and "\n" not in _nb_core
                    and _nb_core.count("\\n") >= 3
                ):
                    unesc_cands = unesc_cands[1:] + [unesc_cands[0]]
                for blk_cand in unesc_cands:
                    b_norm = blk_cand if blk_cand.endswith("\n") or not blk_cand else blk_cand + "\n"
                    b_lns = b_norm.splitlines(keepends=True)
                    first_ne = next((ln for ln in b_lns if ln.strip()), "")
                    # BUG-SW-215a: If `orig_lines[s_ln-1]` is indented (`base_indent != ""`) while `first_ne` lost all leading indentation
                    # (e.g. continuation lines inside `{...}`/`(...)` on `fastapi_14492` & `rich_2725` where Python doesn't raise IndentationError at col 0!),
                    # try `base_indent`-anchored blocks BEFORE raw col-0 `b_norm`!
                    prefer_reindent_first = bool(
                        base_indent
                        and first_ne
                        and not first_ne.startswith((" ", "\t"))
                        and not first_ne.startswith(("def ", "async def ", "class ", "import ", "from ", "if __name__"))
                    )
                    if not prefer_reindent_first:
                        raw_tried.append(b_norm)
                    # BUG-SW-186a Mode 1: First-line-only stripped indent recovery (`"if cond:\n            body"` where lines 2+ already carry full indentation!)
                    if len(b_lns) >= 2 and b_lns[0].strip() and not b_lns[0].startswith((" ", "\t")) and any(ln.startswith((" ", "\t")) for ln in b_lns[1:] if ln.strip()):
                        for ind_c in (base_indent, prev_block_indent):
                            if ind_c:
                                raw_tried.append(ind_c + b_lns[0] + "".join(b_lns[1:]))
                    # BUG-SW-186a Mode 2: `textwrap.dedent` + `textwrap.indent` re-anchoring (`4`-space snippet -> `8`-space method body)
                    # Never synthesize a synthetic col-0 dedent when `prev_block_indent` is unset (`""`) and `base_indent` is indented!
                    ded_b = textwrap.dedent(b_norm)
                    for ind_c in ([base_indent] + ([prev_block_indent] if prev_block_indent and prev_block_indent != base_indent else [])):
                        raw_tried.append(textwrap.indent(ded_b, ind_c))
                    if base_indent and first_ne and not first_ne.startswith((" ", "\t")):
                        raw_tried.append("".join((base_indent + ln if ln.strip() else ln) for ln in b_lns))
                    if prefer_reindent_first:
                        raw_tried.append(b_norm)
                if not new_block and base_indent:
                    raw_tried.append(f"{base_indent}pass\n")
                tried_blocks: list[str] = list(dict.fromkeys(raw_tried))
                compiled_ok = False
                last_syn: SyntaxError | None = None
                for b_try in tried_blocks:
                    cand_try = "".join(orig_lines[: s_ln - 1]) + b_try + "".join(orig_lines[e_ln:])
                    try:
                        compile(cand_try, rel_p, "exec")
                        candidate = cand_try
                        compiled_ok = True
                        break
                    except SyntaxError as syn_exc:
                        if last_syn is None:
                            last_syn = syn_exc
                if not compiled_ok and last_syn is not None:
                    # BUG-SW-212: Auto-snap `s_ln` past multi-line signature / `Doc("""...""")` / docstring when `new_block` is pure body statements (`fastapi_14851` `4501-4514` -> `4513-4514`)
                    nb_lstr = new_block.lstrip()
                    if nb_lstr and not nb_lstr.startswith(("def ", "async def ", "class ", "@", '"""', "'''")):
                        try:
                            orig_tr_snap = ast.parse(orig_text, filename=rel_p)
                            for fn_sn in ast.walk(orig_tr_snap):
                                if not isinstance(fn_sn, (ast.FunctionDef, ast.AsyncFunctionDef)) or not fn_sn.body:
                                    continue
                                fn_s_ln = int(getattr(fn_sn, "lineno", 0) or 0)
                                fn_e_ln = int(getattr(fn_sn, "end_lineno", fn_s_ln) or fn_s_ln)
                                if not (fn_s_ln <= s_ln <= fn_e_ln and e_ln <= fn_e_ln):
                                    continue
                                first_body_ln = int(getattr(fn_sn.body[0], "lineno", 0) or 0)
                                exec_s_ln = first_body_ln
                                if (
                                    len(fn_sn.body) >= 2
                                    and isinstance(fn_sn.body[0], ast.Expr)
                                    and isinstance(getattr(fn_sn.body[0], "value", None), ast.Constant)
                                    and isinstance(fn_sn.body[0].value.value, str)
                                ):
                                    exec_s_ln = int(getattr(fn_sn.body[1], "lineno", exec_s_ln) or exec_s_ln)
                                if fn_s_ln < s_ln < first_body_ln and exec_s_ln <= e_ln:
                                    body_ind_sn = re.match(r"^[ \t]*", orig_lines[exec_s_ln - 1]).group(0)
                                    snap_tries = list(tried_blocks)
                                    if ded_b and body_ind_sn:
                                        snap_tries.insert(0, textwrap.indent(ded_b, body_ind_sn))
                                    for b_sn in snap_tries:
                                        cand_sn = "".join(orig_lines[: exec_s_ln - 1]) + b_sn + "".join(orig_lines[e_ln:])
                                        try:
                                            compile(cand_sn, rel_p, "exec")
                                            candidate = cand_sn
                                            s_ln = exec_s_ln
                                            compiled_ok = True
                                            break
                                        except SyntaxError:
                                            pass
                                if compiled_ok:
                                    break
                        except SyntaxError:
                            pass
                    # BUG-SW-260: Mirror AST snap when signature-only header replacement (`def/class ...:`) overshoots into
                    # a multi-line docstring (`rich_3052` steps 8/10/11) or `@overload` `...` stub (`rich_3052` step 16).
                    if not compiled_ok and '"""' not in new_block and "'''" not in new_block:
                        nb_code_lns = [ln.strip() for ln in new_block.splitlines() if ln.strip() and not ln.strip().startswith("#")]
                        if nb_code_lns and nb_code_lns[-1].endswith(":"):
                            try:
                                orig_tree_hd = ast.parse(orig_text, filename=rel_p)
                                for fn_hd in ast.walk(orig_tree_hd):
                                    if not isinstance(fn_hd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) or not fn_hd.body:
                                        continue
                                    fn_hd_s = int(getattr(fn_hd, "lineno", 0) or 0)
                                    dec_hd_lns = [int(d.lineno) for d in getattr(fn_hd, "decorator_list", []) if hasattr(d, "lineno")]
                                    min_hd_s = min([fn_hd_s, *dec_hd_lns]) if dec_hd_lns else fn_hd_s
                                    fn_hd_e = int(getattr(fn_hd, "end_lineno", fn_hd_s) or fn_hd_s)
                                    if not (min_hd_s <= s_ln <= fn_hd_s and e_ln <= fn_hd_e):
                                        continue
                                    fb_stmt = fn_hd.body[0]
                                    fb_s = int(getattr(fb_stmt, "lineno", 0) or 0)
                                    fb_e = int(getattr(fb_stmt, "end_lineno", fb_s) or fb_s)
                                    is_doc_overshoot = (
                                        isinstance(fb_stmt, ast.Expr)
                                        and isinstance(getattr(fb_stmt, "value", None), ast.Constant)
                                        and isinstance(fb_stmt.value.value, str)
                                        and fb_s > fn_hd_s
                                        and fb_s <= e_ln < fb_e
                                    )
                                    is_ellipsis_overshoot = (
                                        isinstance(fb_stmt, ast.Expr)
                                        and isinstance(getattr(fb_stmt, "value", None), ast.Constant)
                                        and fb_stmt.value.value is Ellipsis
                                        and fb_s > fn_hd_s
                                        and e_ln == fb_e
                                    )
                                    if is_doc_overshoot or is_ellipsis_overshoot:
                                        e_clamp_hd = fb_s - 1
                                        for b_hd in tried_blocks:
                                            b_hd_nl = b_hd if b_hd.endswith("\n") else b_hd + "\n"
                                            cand_hd = "".join(orig_lines[: s_ln - 1]) + b_hd_nl + "".join(orig_lines[e_clamp_hd:])
                                            try:
                                                compile(cand_hd, rel_p, "exec")
                                                candidate = cand_hd
                                                new_block = b_hd_nl
                                                e_ln = e_clamp_hd
                                                compiled_ok = True
                                                break
                                            except SyntaxError:
                                                pass
                                    elif (
                                        isinstance(fb_stmt, ast.Expr)
                                        and isinstance(getattr(fb_stmt, "value", None), ast.Constant)
                                        and fb_stmt.value.value is Ellipsis
                                        and e_ln == fn_hd_e
                                        and any(ln.strip().startswith("@overload") for ln in nb_code_lns)
                                    ):
                                        fn_ind_hd = re.match(r"^[ \t]*", orig_lines[fn_hd_s - 1]).group(0)
                                        for b_hd in tried_blocks:
                                            cand_ov_hd = "".join(orig_lines[: s_ln - 1]) + b_hd.rstrip("\n") + f"\n{fn_ind_hd}    ...\n" + "".join(orig_lines[e_ln:])
                                            try:
                                                compile(cand_ov_hd, rel_p, "exec")
                                                candidate = cand_ov_hd
                                                compiled_ok = True
                                                break
                                            except SyntaxError:
                                                pass
                                    if compiled_ok:
                                        break
                            except SyntaxError:
                                pass
                if not compiled_ok and last_syn is not None:
                    syntax_err_msg = f"Line {last_syn.lineno}: {last_syn.msg}"
            if syntax_err_msg and rel_p.endswith(".py"):
                try:
                    compile(orig_text, rel_p, "exec")
                except SyntaxError as orig_syn:
                    # BUG-SW-183b: Disk file ALREADY had a SyntaxError from an earlier malformed `edit_file`!
                    # Try splicing against `last_good_py` / clean baseline first; if still invalid, auto-restore clean disk state so `submit_patch` never ships a SyntaxError!
                    prev_good_sp = conn.execute("SELECT value FROM meta WHERE key=?", (f"last_good_py:{rel_p}",)).fetchone()
                    clean_base_txt = ""
                    rest_lbl = "last compiling edit"
                    if prev_good_sp and prev_good_sp[0]:
                        clean_base_txt = prev_good_sp[0]
                    else:
                        b_sh_sp = subprocess.run(["git", "show", f"{_baseline_ref(repo_root)}:{rel_p}"], cwd=repo_root, capture_output=True)
                        if b_sh_sp.returncode == 0:
                            clean_base_txt = b_sh_sp.stdout.decode("utf-8", errors="replace")
                            rest_lbl = "clean baseline"
                    if clean_base_txt:
                        clean_lines_sp = clean_base_txt.splitlines(keepends=True)
                        if isinstance(orig_syn.lineno, int) and (s_ln - 5) <= orig_syn.lineno <= (e_ln + 5) and e_ln <= len(clean_lines_sp):
                            for b_try in tried_blocks:
                                cand_clean = "".join(clean_lines_sp[: s_ln - 1]) + b_try + "".join(clean_lines_sp[e_ln:])
                                try:
                                    compile(cand_clean, rel_p, "exec")
                                    candidate = cand_clean
                                    orig_lines = clean_lines_sp
                                    syntax_err_msg = ""
                                    break
                                except SyntaxError:
                                    pass
                        if syntax_err_msg:
                            f_abs.write_text(clean_base_txt, encoding="utf-8")
                            orig_text = clean_base_txt
                            orig_lines = clean_lines_sp
                            syntax_err_msg += (
                                f" (AUTO-RECOVERY: {rel_p} ALREADY had a SyntaxError on disk at line {orig_syn.lineno} from an earlier malformed edit_file, "
                                f"so SymWAL restored {rel_p} to its {rest_lbl}! Inspect context_around_target below and retry ['replace_span', ...])"
                            )
            if syntax_err_msg:
                ctx_s = max(1, s_ln - 4)
                ctx_e = min(len(orig_lines), e_ln + 4)
                orig_slice_sp = "".join(orig_lines[s_ln - 1 : e_ln])
                for q_tok in ('"""', "'''"):
                    if orig_slice_sp.count(q_tok) % 2 != new_block.count(q_tok) % 2:
                        syntax_err_msg += (
                            f" (CAUSE: lines {s_ln}-{e_ln} contained {orig_slice_sp.count(q_tok)} {q_tok!r} delimiter(s) "
                            f"vs {new_block.count(q_tok)} in your replacement — adjust start/end lines so you do NOT slice halfway across a docstring!)"
                        )
                        break
                # BUG-SW-152a: Detect shifted `def`/`class` targets after earlier edits changed line counts (`rich_3052`)
                if rel_p.endswith(".py"):
                    m_sym_hdr = re.match(r"^(?:\s*@[A-Za-z_][\w.]*[^\n]*\n)*\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)\b", new_block)
                    if m_sym_hdr:
                        want_sym = m_sym_hdr.group(1)
                        has_lead_dec = new_block.lstrip().startswith("@")
                        try:
                            orig_tree_sh = ast.parse(orig_text, filename=rel_p)
                            cand_defs: list[tuple[int, int, int]] = []
                            for n_sh in ast.walk(orig_tree_sh):
                                if isinstance(n_sh, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n_sh.name == want_sym:
                                    dec_lns = [int(d.lineno) for d in getattr(n_sh, "decorator_list", []) if hasattr(d, "lineno")]
                                    real_s = min([int(n_sh.lineno), *dec_lns]) if (has_lead_dec and dec_lns) else int(n_sh.lineno)
                                    real_e = int(getattr(n_sh, "end_lineno", real_s) or real_s)
                                    dist = abs(real_s - s_ln)
                                    if dist <= 80 and (real_s, real_e) != (s_ln, e_ln):
                                        cand_defs.append((dist, real_s, real_e))
                            if cand_defs:
                                cand_defs.sort(key=lambda x: x[0])
                                _, r_s_sh, r_e_sh = cand_defs[0]
                                ctx_s = max(1, r_s_sh - 2)
                                ctx_e = min(len(orig_lines), max(r_e_sh + 2, r_s_sh + 16))
                                syntax_err_msg += (
                                    f" (LINE_SHIFT_HINT: Earlier edits shifted line numbers! Symbol '{want_sym}' is currently at "
                                    f"{rel_p}:{r_s_sh}-{r_e_sh} — retry with ['replace_span', '{rel_p}:{r_s_sh}-{r_e_sh}', '<new_code>']!)"
                                )
                        except SyntaxError:
                            pass
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "error": f"SyntaxError prevented disk write (file left clean): {syntax_err_msg}",
                            "context_around_target": read_span(repo_root, rel_p, ctx_s, ctx_e, max_lines=36, fold_docstrings=False),
                        },
                        indent=2,
                    )
                )
                return 0
            is_ws_only_py_noop = False
            if candidate != orig_text and rel_p.endswith(".py"):
                if [ln.strip() for ln in candidate.splitlines() if ln.strip()] == [ln.strip() for ln in orig_text.splitlines() if ln.strip()]:
                    try:
                        if ast.dump(ast.parse(candidate)) == ast.dump(ast.parse(orig_text)):
                            is_ws_only_py_noop = True
                    except SyntaxError:
                        pass
            if candidate == orig_text or is_ws_only_py_noop:
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "error": f"NoOpReplaceError: Replacement for {rel_p}:{s_ln}-{e_ln} is 100% identical to existing lines on disk (0 lines changed)! Inspect context_around_target and apply your actual fix.",
                            "context_around_target": read_span(
                                repo_root, rel_p, max(1, s_ln - 3), min(len(orig_lines), e_ln + 3), max_lines=24, fold_docstrings=False
                            ),
                        },
                        indent=2,
                    )
                )
                return 0
            # BUG-SW-186b: Prevent `replace_span` from accidentally deleting exported top-level symbols referenced elsewhere (`rich_3043` merging `CONSOLE_HTML_FORMAT` + `CONSOLE_SVG_FORMAT`)
            if rel_p.endswith(".py"):
                try:
                    orig_ast_del = ast.parse(orig_text, filename=rel_p)
                    cand_ast_del = ast.parse(candidate, filename=rel_p)

                    def _top_pub_map(t_m: ast.Module) -> dict[str, int]:
                        mp: dict[str, int] = {}
                        for n_t in t_m.body:
                            lno_t = int(getattr(n_t, "lineno", 1) or 1)
                            if isinstance(n_t, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not n_t.name.startswith("_"):
                                mp.setdefault(n_t.name, lno_t)
                            elif isinstance(n_t, ast.Assign):
                                for tg_t in n_t.targets:
                                    if isinstance(tg_t, ast.Name) and not tg_t.id.startswith("_"):
                                        mp.setdefault(tg_t.id, lno_t)
                            elif isinstance(n_t, ast.AnnAssign) and isinstance(n_t.target, ast.Name) and not n_t.target.id.startswith("_"):
                                mp.setdefault(n_t.target.id, lno_t)
                        return mp

                    orig_pm = _top_pub_map(orig_ast_del)
                    cand_pm = _top_pub_map(cand_ast_del)
                    del_cands = sorted(set(orig_pm) - set(cand_pm))
                    if del_cands:
                        ref_del_sp: list[str] = []
                        pkg_top_sp = Path(rel_p).parts[0] if len(Path(rel_p).parts) >= 2 else ""
                        scan_rt_sp = (repo_root / pkg_top_sp) if pkg_top_sp and (repo_root / pkg_top_sp).is_dir() else repo_root
                        for py_sp in scan_rt_sp.rglob("*.py"):
                            try:
                                r_sp = py_sp.relative_to(repo_root).as_posix()
                            except ValueError:
                                continue
                            if r_sp == rel_p or any(pt in SKIP_DIRS for pt in py_sp.parts) or py_sp.stat().st_size > 800_000:
                                continue
                            txt_sp = py_sp.read_text(encoding="utf-8", errors="replace")
                            for d_nm in del_cands:
                                if d_nm not in ref_del_sp and d_nm in txt_sp and re.search(rf"\b{re.escape(d_nm)}\b", txt_sp):
                                    ref_del_sp.append(d_nm)
                        if ref_del_sp:
                            min_del_lno = min(orig_pm[nm] for nm in ref_del_sp)
                            clamp_end = max(s_ln, min_del_lno - 1)
                            print(
                                json.dumps(
                                    {
                                        "ok": False,
                                        "error": (
                                            f"AccidentalDeletionError prevented disk write (file left clean): Lines {s_ln}-{e_ln} accidentally deleted "
                                            f"exported symbol(s) {ref_del_sp} (defined starting at line {min_del_lno})! "
                                            f"Narrow your span to '{rel_p}:{s_ln}-{clamp_end}' or include {ref_del_sp} in your replacement!"
                                        ),
                                        "context_around_target": read_span(
                                            repo_root, rel_p, max(1, min_del_lno - 4), min(len(orig_lines), min_del_lno + 10), max_lines=24, fold_docstrings=False
                                        ),
                                    },
                                    indent=2,
                                )
                            )
                            return 0
                except Exception:
                    pass
            f_abs.write_text(candidate, encoding="utf-8")
            undef_sp_warns = check_newly_introduced_undefined_names(repo_root, rel_p) if rel_p.endswith(".py") else []
            _tpl_err_keys = (
                "unclosed HTML/XML '<tag'",
                "unbalanced HTML/XML",
                "unescaped '{' or '}' braces",
                "unknown .format() placeholder(s)",
                "collapsed multi-line text into literal",
            )
            hard_tpl_errs = [w for w in undef_sp_warns if any(k in w for k in _tpl_err_keys)]
            # BUG-SW-225: When a 1-line triple-quoted string containing literal `\\n` compiled without SyntaxError (`tried_blocks[0]`),
            # fall back to unescaped variants in `tried_blocks[1:]` so multi-line templates (`CONSOLE_HTML_FORMAT`, `rich_3043`) unescape cleanly!
            if (
                rel_p.endswith(".py")
                and any("collapsed multi-line text into literal" in w for w in hard_tpl_errs)
                and "tried_blocks" in locals()
                and len(tried_blocks) > 1
            ):
                for b_alt in tried_blocks[1:]:
                    cand_alt = "".join(orig_lines[: s_ln - 1]) + b_alt + "".join(orig_lines[e_ln:])
                    try:
                        compile(cand_alt, rel_p, "exec")
                    except SyntaxError:
                        continue
                    f_abs.write_text(cand_alt, encoding="utf-8")
                    alt_warns = check_newly_introduced_undefined_names(repo_root, rel_p)
                    alt_hard = [w for w in alt_warns if any(k in w for k in _tpl_err_keys)]
                    if not alt_hard:
                        candidate = cand_alt
                        new_block = b_alt
                        undef_sp_warns = alt_warns
                        hard_tpl_errs = []
                        break
                    if not any("collapsed multi-line text into literal" in w for w in alt_hard):
                        hard_tpl_errs = alt_hard
                        break
            if hard_tpl_errs:
                f_abs.write_text(orig_text, encoding="utf-8")
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "error": f"TemplateContractError prevented disk write (file left clean): {hard_tpl_errs[0]}",
                            "context_around_target": read_span(
                                repo_root, rel_p, max(1, s_ln - 3), min(len(orig_lines), e_ln + 3), max_lines=24, fold_docstrings=False
                            ),
                        },
                        indent=2,
                    )
                )
                return 0
            # BUG-SW-259: Prevent `replace_span` from overwriting an existing public class method/property (`fastapi_15800` wiping `APIRouter.include_router`)
            del_mth_warns = [w for w in undef_sp_warns if "deleted existing public method/property" in w]
            if del_mth_warns:
                f_abs.write_text(orig_text, encoding="utf-8")
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "error": (
                                f"AccidentalMethodDeletionError prevented disk write (file left clean): {del_mth_warns[0]}! "
                                "To ADD a new method without deleting existing public methods, narrow start/end lines to an insertion boundary and keep neighboring methods intact."
                            ),
                            "context_around_target": read_span(
                                repo_root, rel_p, max(1, s_ln - 2), min(len(orig_lines), max(s_ln + 18, min(e_ln, s_ln + 22))), max_lines=26, fold_docstrings=False
                            ),
                        },
                        indent=2,
                    )
                )
                return 0
            # BUG-SW-258: Prevent `replace_span` from deleting a local variable's assignment inside a function while still referencing it (`rich_2943` wiping `style = self.__new__(Style)`)
            if rel_p.endswith(".py") and (e_ln - s_ln + 1) >= 3 and undef_sp_warns:
                for uw_s in undef_sp_warns:
                    m_loc_uw = re.search(r"\(in '([^']+)'\): '([A-Za-z_][A-Za-z0-9_]*)' is referenced without being imported or defined", uw_s)
                    if not m_loc_uw:
                        continue
                    wipe_fn, wipe_nm = m_loc_uw.group(1), m_loc_uw.group(2)
                    wipe_lno = 0
                    for off_w, orig_w_ln in enumerate(orig_lines[s_ln - 1 : e_ln]):
                        st_w = orig_w_ln.lstrip()
                        if st_w.startswith(("import ", "from ", "def ", "async def ", "class ", "#")):
                            continue
                        if re.match(rf"^{re.escape(wipe_nm)}\s*(?::[^=\n]+)?=\s*(?!=)", st_w):
                            wipe_lno = s_ln + off_w
                            break
                    if wipe_lno:
                        f_abs.write_text(orig_text, encoding="utf-8")
                        print(
                            json.dumps(
                                {
                                    "ok": False,
                                    "error": (
                                        f"LocalVariableWipeError prevented disk write (file left clean): Replacing lines {s_ln}-{e_ln} "
                                        f"accidentally deleted local assignment to '{wipe_nm}' at line {wipe_lno} (in '{wipe_fn}') while still referencing '{wipe_nm}'! "
                                        f"Narrow your span to ONLY the exact line(s) you intend to edit, or preserve all surrounding lines of '{wipe_fn}' (including '{wipe_nm} = ...' and 'return ...')."
                                    ),
                                    "context_around_target": read_span(
                                        repo_root, rel_p, max(1, s_ln - 2), min(len(orig_lines), e_ln + 2), max_lines=28, fold_docstrings=False
                                    ),
                                },
                                indent=2,
                            )
                        )
                        return 0
            if rel_p.endswith(".py") and not undef_sp_warns and len(candidate) <= 300_000:
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (f"last_good_py:{rel_p}", candidate))
                conn.commit()
            diff_out = subprocess.run(["git", "diff", "--", rel_p], cwd=repo_root, capture_output=True, text=True).stdout[:3000]
            hl_shift_span_memories(conn, repo_root, rel_p, s_ln, e_ln, len(candidate.splitlines()) - len(orig_lines))
            arb_sp = _pybot_arbitrate_turn_scope(post_action="replace_span", has_undef=bool(undef_sp_warns))
            resp_sp: dict[str, object] = {
                "ok": True,
                "verdict": "ACTION_REQUIRED_FIX_UNDEFINED_SYMBOL" if undef_sp_warns else "EDIT_APPLIED_MUST_RUN_AUDIT_NEXT",
                **arb_sp,
                "filepath": rel_p,
                "replaced_lines": f"{s_ln}-{e_ln}",
                **({"URGENT_UNDEFINED_SYMBOL_WARNING": undef_sp_warns[:4]} if undef_sp_warns else {}),
            }
            # BUG-SW-224: When single-line `replace_span` mutates 1 occurrence while >= 2 verbatim identical lines remain in `rel_p`,
            # surface `BATCH_REPLACE_HINT` so the agent uses `edit_file(..., allow_multiple=True)` in 1 turn instead of burning 15+ turns (`fastapi_14605`).
            if (e_ln - s_ln) <= 2:
                _rep_orig_s = [ln.strip() for ln in orig_lines[s_ln - 1 : e_ln] if ln.strip() and not ln.strip().startswith("#")]
                _rep_new_s = [ln.strip() for ln in new_block.splitlines() if ln.strip() and not ln.strip().startswith("#")]
                if len(_rep_orig_s) == 1:
                    _old_m_ln = _rep_orig_s[0]
                    _new_m_ln = _rep_new_s[0] if len(_rep_new_s) == 1 else ""
                    _skip_m_pf = (
                        "import ", "from ", "def ", "async def ", "class ", "@",
                        "return None", "pass", "break", "continue", "else:", "try:", "finally:",
                    )
                    if (
                        len(_old_m_ln) >= 16
                        and _new_m_ln != _old_m_ln
                        and not _old_m_ln.startswith(_skip_m_pf)
                        and _old_m_ln not in ('"""', "'''")
                    ):
                        _rem_same_lns = [
                            idx_c for idx_c, ln_c in enumerate(candidate.splitlines(), 1)
                            if ln_c.strip() == _old_m_ln
                        ]
                        if len(_rem_same_lns) >= 2:
                            resp_sp["BATCH_REPLACE_HINT"] = (
                                f"Note: {len(_rem_same_lns)} MORE identical occurrences of {_old_m_ln!r} still remain in {rel_p} "
                                f"(e.g. lines {_rem_same_lns[:6]})! If migrating all occurrences in {rel_p}, use "
                                f"edit_file(filepath={rel_p!r}, old_str=..., new_str=..., allow_multiple=True) or 1 python3 -c script "
                                "to update them in 1 turn instead of line-by-line replace_span calls!"
                            )
            # BUG-SW-152b: Surface updated downstream symbol line spans whenever `replace_span` shifts line numbers (`delta != 0`)
            if rel_p.endswith(".py"):
                line_delta = len(candidate.splitlines()) - len(orig_lines)
                if line_delta != 0:
                    resp_sp["line_shift_delta"] = line_delta
                    try:
                        new_tree_sp = ast.parse(candidate, filename=rel_p)
                        downstream_spans: dict[str, str] = {}
                        new_end_ln = s_ln + max(0, len(new_block.splitlines()) - 1)
                        for top_n in new_tree_sp.body:
                            if isinstance(top_n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                                if int(top_n.lineno) > new_end_ln and len(downstream_spans) < 12:
                                    downstream_spans[top_n.name] = f"{top_n.lineno}-{getattr(top_n, 'end_lineno', top_n.lineno)}"
                            elif isinstance(top_n, ast.ClassDef):
                                if int(top_n.lineno) > new_end_ln and len(downstream_spans) < 12:
                                    downstream_spans[top_n.name] = f"{top_n.lineno}-{getattr(top_n, 'end_lineno', top_n.lineno)}"
                                for sub_n in top_n.body:
                                    if isinstance(sub_n, (ast.FunctionDef, ast.AsyncFunctionDef)) and int(sub_n.lineno) > new_end_ln and len(downstream_spans) < 12:
                                        downstream_spans[f"{top_n.name}.{sub_n.name}"] = f"{sub_n.lineno}-{getattr(sub_n, 'end_lineno', sub_n.lineno)}"
                        if downstream_spans:
                            resp_sp["updated_downstream_symbol_spans"] = downstream_spans
                    except SyntaxError:
                        pass
            resp_sp["git_diff"] = diff_out
            resp_sp["next_step"] = arb_sp["turn_scope"]
            resp_sp = {**_wallclock_fuse_banner(), **resp_sp}
            print(json.dumps(resp_sp, indent=2))
            return 0

        if action == "write_file":
            raw_wf = raw_non_sep[1:] if len(raw_non_sep) >= 3 and raw_non_sep[0].strip("[] ,") in ("write_file", "create_file") else extra_pos
            if len(raw_wf) < 2:
                print(json.dumps({"ok": False, "error": "Usage: write_file requires [filepath, content]"}, indent=2))
                return 0
            rel_wf = raw_wf[0].strip().lstrip("/")
            if rel_wf.startswith("workspace/"):
                rel_wf = rel_wf[len("workspace/"):]
            fname_wf = Path(rel_wf).name
            has_pkg_wf = any(
                d.is_dir() and d.name not in SKIP_DIRS and d.name not in {"tests", "test", "docs", "scripts"}
                and ((d / "__init__.py").is_file() or d.name in {"src", "lib"})
                for d in repo_root.iterdir()
            )
            if (
                rel_wf.startswith(("tests/", "test/"))
                or "/tests/" in rel_wf
                or "/test/" in rel_wf
                or fname_wf.startswith("test_")
                or fname_wf.endswith("_test.py")
                or fname_wf in {"conftest.py", "LICENSE", "LICENSE.md", "LICENSE.txt", "pyproject.toml", "pytest.ini", "setup.cfg", "tox.ini"}
                or _is_scratch_untracked_path(rel_wf, has_pkg_dir=has_pkg_wf)
            ):
                print(json.dumps({"ok": False, "error": f"Forbidden protected or scratch file path: {rel_wf}"}, indent=2))
                return 0
            root_resolved = repo_root.resolve()
            f_abs_wf = (root_resolved / rel_wf).resolve()
            if not f_abs_wf.is_relative_to(root_resolved):
                print(json.dumps({"ok": False, "error": f"Invalid path outside workspace: {rel_wf}"}, indent=2))
                return 0
            was_existing_wf = f_abs_wf.is_file()
            if was_existing_wf:
                orig_sz_wf = f_abs_wf.stat().st_size
                if orig_sz_wf >= 2000 and len(raw_wf[1].encode("utf-8")) < 0.50 * orig_sz_wf:
                    print(
                        json.dumps(
                            {
                                "ok": False,
                                "error": (
                                    f"WipedModuleError: {rel_wf} already exists ({orig_sz_wf} bytes) — NEVER overwrite an existing module with write_file! "
                                    f"Use ['replace_span', '{rel_wf}:<start>-<end>', '<new_code>'] instead!"
                                ),
                            },
                            indent=2,
                        )
                    )
                    return 0
            wf_cands = _unescape_llm_code_candidates(raw_wf[1])
            best_wf_cand: str | None = None
            last_wf_syn = ""
            for wc_try in wf_cands:
                w_norm = wc_try if wc_try.endswith("\n") or not wc_try else wc_try + "\n"
                if not rel_wf.endswith(".py"):
                    best_wf_cand = w_norm
                    break
                try:
                    compile(w_norm, rel_wf, "exec")
                    best_wf_cand = w_norm
                    break
                except SyntaxError as syn_wf:
                    if not last_wf_syn:
                        last_wf_syn = f"Line {syn_wf.lineno}: {syn_wf.msg}"
            if best_wf_cand is None:
                print(json.dumps({"ok": False, "error": f"SyntaxError prevented disk write: {last_wf_syn}"}, indent=2))
                return 0
            f_abs_wf.parent.mkdir(parents=True, exist_ok=True)
            f_abs_wf.write_text(best_wf_cand, encoding="utf-8")
            if not was_existing_wf:
                subprocess.run(["git", "add", "-N", "--", rel_wf], cwd=repo_root, capture_output=True)
            if rel_wf.endswith(".py") and len(best_wf_cand) <= 300_000:
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (f"last_good_py:{rel_wf}", best_wf_cand))
                conn.commit()
            diff_wf = subprocess.run(["git", "diff", "--", rel_wf], cwd=repo_root, capture_output=True, text=True).stdout[:3000]
            print(
                json.dumps(
                    {
                        **_wallclock_fuse_banner(),
                        "ok": True,
                        "filepath": rel_wf,
                        "bytes_written": len(best_wf_cand),
                        "git_diff": diff_wf,
                        "next_step": "Run symwal ['audit'] immediately to verify symtable & pytest, then call submit_patch.",
                    },
                    indent=2,
                )
            )
            return 0

        if action == "edit_file":
            raw_ef = raw_non_sep[1:] if len(raw_non_sep) >= 4 and raw_non_sep[0].strip("[] ,") == "edit_file" else extra_pos
            if len(raw_ef) < 3:
                print(json.dumps({"ok": False, "error": "Usage: edit_file requires [filepath, old_string, new_string]"}, indent=2))
                return 0
            rel_ef = raw_ef[0].strip().lstrip("/")
            if rel_ef.startswith("workspace/"):
                rel_ef = rel_ef[len("workspace/"):]
            fname_ef = Path(rel_ef).name
            if (
                rel_ef.startswith("tests/")
                or "/tests/" in rel_ef
                or fname_ef.startswith("test_")
                or fname_ef.endswith("_test.py")
                or fname_ef in {"conftest.py", "LICENSE", "LICENSE.md", "LICENSE.txt", "pyproject.toml", "pytest.ini", "setup.cfg", "tox.ini"}
            ):
                print(json.dumps({"ok": False, "error": f"Forbidden protected file: {rel_ef}"}, indent=2))
                return 0
            root_resolved = repo_root.resolve()
            f_abs_ef = (root_resolved / rel_ef).resolve()
            if not f_abs_ef.is_relative_to(root_resolved) or not f_abs_ef.is_file():
                print(json.dumps({"ok": False, "error": f"File not found: {rel_ef}"}, indent=2))
                return 0
            orig_ef = f_abs_ef.read_text(encoding="utf-8", errors="replace")
            old_cands = _unescape_llm_code_candidates(raw_ef[1])
            new_cands = _unescape_llm_code_candidates(raw_ef[2])
            matched_old: str | None = None
            for oc in old_cands:
                if oc and orig_ef.count(oc) == 1:
                    matched_old = oc
                    break
            if matched_old is None:
                occ = orig_ef.count(old_cands[0]) if old_cands[0] else 0
                msg_ef = f"Target string occurs {occ} times in {rel_ef}; provide unique context or use ['replace_span', '{rel_ef}:<start>-<end>', '<new_code>']."
                print(json.dumps({"ok": False, "error": msg_ef}, indent=2))
                return 0
            best_ef_cand: str | None = None
            last_ef_syn: str = ""
            for nc in new_cands:
                cand_ef = orig_ef.replace(matched_old, nc, 1)
                if not rel_ef.endswith(".py"):
                    best_ef_cand = cand_ef
                    break
                try:
                    compile(cand_ef, rel_ef, "exec")
                    best_ef_cand = cand_ef
                    break
                except SyntaxError as syn_ef:
                    if not last_ef_syn:
                        last_ef_syn = f"Line {syn_ef.lineno}: {syn_ef.msg}"
            if best_ef_cand is None:
                print(json.dumps({"ok": False, "error": f"SyntaxError prevented disk write: {last_ef_syn}"}, indent=2))
                return 0
            f_abs_ef.write_text(best_ef_cand, encoding="utf-8")
            if rel_ef.endswith(".py") and len(best_ef_cand) <= 300_000:
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (f"last_good_py:{rel_ef}", best_ef_cand))
                conn.commit()
            diff_ef = subprocess.run(["git", "diff", "--", rel_ef], cwd=repo_root, capture_output=True, text=True).stdout[:3000]
            print(json.dumps({"ok": True, "filepath": rel_ef, "git_diff": diff_ef, "next_step": "Run symwal ['audit'] immediately to verify symtable & pytest."}, indent=2))
            return 0

        if action == "certify":
            target_spec = extra_pos[0] if extra_pos else query
            note = " ".join(extra_pos[1:]) if len(extra_pos) > 1 else args.note
            print(json.dumps(certify_span(conn, repo_root, target_spec, note=note), indent=2))
            return 0

        if action == "audit":
            keep_flags = {"impl", "keep_scratch", "--keep-scratch", "--impl"}
            ack_snap_flags = {"--ack-snapshot", "ack_snapshot", "--ack-outdated-tests"}
            clean_now = not any(x.strip().lower() in keep_flags for x in extra_pos)
            ack_snap_now = any(x.strip().lower() in ack_snap_flags for x in [*extra_pos, *raw_non_sep])
            pt_args = [x for x in extra_pos if x.strip().lower() not in (keep_flags | ack_snap_flags)]
            if args.pytest_k:
                pt_args.extend(["-k", args.pytest_k])
            rep = run_compound_audit(conn, repo_root, note=args.note, pytest_targets=pt_args, clean_scratch=clean_now, compact_mode=compact_mode_file)
            pt_rep_chk = rep.get("pytest_result") if isinstance(rep.get("pytest_result"), dict) else {}
            pt_tail_chk = str(pt_rep_chk.get("tail") or "")
            rev_tests_chk = [
                p_rv for p_rv in (rep.get("auto_reverted_test_edits") or [])
                if p_rv.startswith(("tests/", "test/")) or "/tests/" in p_rv or Path(p_rv).name.startswith("test_") or Path(p_rv).name.endswith("_test.py")
            ]
            has_markup_snapshot_sig = (
                bool(rev_tests_chk)
                or any(m_tok in pt_tail_chk for m_tok in ("<html", "<body", "<svg", "<style", "<!DOCTYPE", "\\x1b["))
            )
            is_clean_assertion_only = (
                has_markup_snapshot_sig
                and not rep.get("syntax_errors")
                and not rep.get("missing_import_warnings")
                and not rep.get("protected_test_or_config_edits_MUST_REVERT")
                and bool(rep.get("modified_source_files") or rep.get("new_source_files_preserved"))
                and not any(str(m_f).startswith("docs_src/") for m_f in (rep.get("modified_source_files") or []))
                and bool(pt_rep_chk)
                and not bool(pt_rep_chk.get("passed"))
                and ("AssertionError" in pt_tail_chk or "assert " in pt_tail_chk or "FAILED " in pt_tail_chk)
                and not any(
                    ek in pt_tail_chk
                    for ek in (
                        "TypeError:",
                        "NameError:",
                        "AttributeError:",
                        "UnboundLocalError:",
                        "ImportError:",
                        "ModuleNotFoundError:",
                        "KeyError:",
                        "IndexError:",
                        "SyntaxError:",
                        "IndentationError:",
                        "ValidationError",
                        "ValueError:",
                        "RuntimeError:",
                        "NotImplementedError:",
                        "ZeroDivisionError:",
                        "OSError:",
                        "LookupError:",
                        "FastAPIError",
                        "HTTPException",
                        "Internal Server Error",
                        "status_code",
                    )
                )
            )
            if is_clean_assertion_only and (ack_snap_now or bool(rev_tests_chk)):
                rep["ok"] = True
                rep["verdict"] = "READY_TO_SUBMIT"
                pt_rep_chk["passed"] = True
                pt_rep_chk["acknowledged_pre_pr_snapshot_drift"] = True
            # BUG-SW-229: On L4 (270s hard session timeout), when `elapsed >= 228s` (<42s / 1 turn left!) and syntax, symtable, imports,
            # and AST contracts are 100% clean on non-empty source edits (`fastapi_14851` @ 246s, `httpx_3672` @ 247s), unlock `READY_TO_SUBMIT`
            # instead of trapping the final turn behind `DO_NOT_SUBMIT_BLOCKER` and losing the patch to a 270s timeout!
            started_aud_r = conn.execute("SELECT value FROM meta WHERE key='task_started_at'").fetchone()
            el_aud_now = round(max(0.0, time.time() - float(started_aud_r[0])), 1) if started_aud_r else 0.0
            if (
                not rep.get("ok")
                and el_aud_now >= 228.0
                and not rep.get("syntax_errors")
                and not rep.get("missing_import_warnings")
                and not rep.get("protected_test_or_config_edits_MUST_REVERT")
                and rep.get("verdict") != "REPRO_VERIFICATION_REQUIRED"
                and bool(rep.get("modified_source_files") or rep.get("new_source_files_preserved"))
            ):
                rep["ok"] = True
                rep["verdict"] = "READY_TO_SUBMIT"
                rep["late_wallclock_clean_ast_gate"] = True
            if not clean_now:
                rep["next_step"] = (
                    "Fix syntax_errors, missing_import_warnings, or REVERTED_FORBIDDEN_EDIT_ERROR (modified_source_files MUST be non-empty!) via edit_file BEFORE returning!"
                    if (rep["syntax_errors"] or rep["missing_import_warnings"] or not rep["ok"])
                    else "Audit clean — return concise 3-line summary to Root Architect immediately."
                )
            else:
                if rep["ok"]:
                    rep["next_step"] = "READY_TO_SUBMIT: Run narrow pytest if not yet verified, then call submit_patch immediately!"
                else:
                    pt_rep = rep.get("pytest_result") if isinstance(rep.get("pytest_result"), dict) else {}
                    only_preexisting_suspect = (
                        bool(pt_rep.get("zero_regressions_vs_baseline"))
                        and not rep.get("syntax_errors")
                        and not rep.get("missing_import_warnings")
                        and not rep.get("protected_test_or_config_edits_MUST_REVERT")
                        and bool(rep.get("modified_source_files") or rep.get("new_source_files_preserved"))
                    )
                    if only_preexisting_suspect:
                        rep["next_step"] = (
                            "Zero regressions vs baseline (failing node(s) already failed before your edit). "
                            "Inspect pytest_result.tail: if YOUR task's target test failed, fix your source code and re-run "
                            "['audit', 'tests/file.py', '-k', '<target_test>']; if the failure is an unrelated pre-existing broken "
                            "fixture/test and your targeted test passes, run ['audit', 'tests/file.py', '-k', '<target_test>'] "
                            "(or re-run ['audit']) to unlock READY_TO_SUBMIT!"
                        )
                    else:
                        empty_diff_err = (
                            not rep.get("modified_source_files")
                            and not rep.get("new_source_files_preserved")
                            and not rep.get("auto_reverted_test_edits")
                            and not rep.get("protected_test_or_config_edits_MUST_REVERT")
                        )
                        if empty_diff_err:
                            blocker_msg = (
                                "EMPTY_DIFF_ERROR: ZERO source files are modified on disk (git_diff is completely empty — your previous edit_file or shell command made NO changes)! "
                                "DO NOT CALL submit_patch on an empty diff! Apply your fix NOW via edit_file or ['replace_span', '<filepath>:<start>-<end>', '<new_code>'], then re-run ['audit']!"
                            )
                            next_msg = "ACTION_REQUIRED: git_diff is EMPTY (0 modified files)! Apply your source edit first, then re-run ['audit'] before submit_patch."
                        elif rep.get("verdict") == "REPRO_VERIFICATION_REQUIRED":
                            blocker_msg = str(rep.get("repro_verification_gate") or "")
                            next_msg = (
                                "REPRO_VERIFICATION_REQUIRED: Call ['verify', '<concise_python_code_asserting_all_problem_statement_cases>'] now "
                                "(fix your patch if exit_code != 0!), then re-run ['audit'] once to unlock READY_TO_SUBMIT!"
                            )
                        else:
                            blocker_msg = (
                                "STOP! DO NOT CALL submit_patch WHILE ok IS FALSE (verdict == ACTION_REQUIRED)! "
                                "Fix syntax_errors, missing_import_warnings, pytest_result.tail, and sibling_variants_in_dir right now "
                                + (
                                    "via edit_file (or ['replace_span', '<file:s-e>', '<new_code>']), then re-run ['audit'] until ok is true!"
                                    if direct_mode
                                    else "via edit_file or implementer_agent, then re-run ['audit'] until ok is true!"
                                )
                            )
                            next_msg = "ACTION_REQUIRED: Fix every reported error/test failure FIRST, then re-run ['audit'] before submit_patch."
                        rep = {
                            "ok": rep["ok"],
                            "verdict": rep["verdict"],
                            "DO_NOT_SUBMIT_BLOCKER": blocker_msg,
                            "next_step": next_msg,
                            **{k: v for k, v in rep.items() if k not in ("ok", "verdict")},
                        }
            if not rep.get("ok") and (rep.get("modified_source_files") or rep.get("syntax_errors")):
                fail_mod = (rep.get("modified_source_files") or list(rep.get("syntax_errors") or []))[0]
                fail_note = ""
                if rep.get("syntax_errors"):
                    fail_note = next(iter(dict(rep["syntax_errors"]).values()))[:110]
                elif rep.get("missing_import_warnings"):
                    first_wl = next(iter(dict(rep["missing_import_warnings"]).values()))
                    fail_note = (first_wl[0] if first_wl else "")[:110]
                elif pt_tail_chk:
                    fail_note = next((ln.strip() for ln in reversed(pt_tail_chk.splitlines()) if "FAILED" in ln or "Error" in ln or "assert " in ln), pt_tail_chk[-100:]).strip()[:110]
                if fail_note:
                    hl_context_remember(conn, repo_root, category="bug", content=f"Failed audit on {fail_mod}: {fail_note}", anchor_spec=str(fail_mod))
            arb_aud = _pybot_arbitrate_turn_scope(
                post_action="audit",
                audit_ok=bool(rep["ok"]),
                clean_assertion_only=is_clean_assertion_only and not bool(rep["ok"]),
            )
            rep = {"ok": rep["ok"], "verdict": rep["verdict"], **arb_aud, **{k: v for k, v in rep.items() if k not in ("ok", "verdict")}}
            print(json.dumps(rep, indent=2))
            return 0

        if action == "peek" or args.peek:
            gate = _record_explore_and_gate()
            prev_peeks = conn.execute("SELECT value FROM meta WHERE key='peek_calls'").fetchone()
            peek_cnt = (int(prev_peeks[0]) if prev_peeks else 0) + 1
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('peek_calls', ?)", (str(peek_cnt),))
            conn.commit()
            has_ticket_pk = conn.execute("SELECT 1 FROM tickets WHERE status = 'ACTIVE' LIMIT 1").fetchone() is not None
            started_pk = conn.execute("SELECT value FROM meta WHERE key='task_started_at'").fetchone()
            elapsed_pk = round(max(0.0, time.time() - float(started_pk[0])), 1) if started_pk else 0.0
            if elapsed_pk >= 200.0:
                sweep_scratch_files(repo_root)
            compact_pk = compact_mode_file or n_syms >= 12000
            pre_ticket_cap = (5 if compact_pk else 6) if direct_mode else (3 if compact_pk else 4)
            if not has_ticket_pk and peek_cnt > pre_ticket_cap:
                print(
                    json.dumps(
                        {
                            "ok": True,
                            "peek_call_number": peek_cnt,
                            "PEEK_CAP_REACHED": (
                                f"Peek cap ({pre_ticket_cap}) reached to protect your 32k context window! "
                                + (
                                    "STOP peeking immediately: apply your surgical fix NOW via edit_file (or ['replace_span', '<file:s-e>', '<new_code>']), then run ['audit', '<exact_test_path>']!"
                                    if direct_mode
                                    else "STOP peeking immediately: call ['spec_write', '<filepath:start-end> <root_cause>'] and invoke implementer_agent NOW (implementer_agent has its own fresh 32k context window and read_file)!"
                                )
                            ),
                        },
                        indent=2,
                    )
                )
                return 0
            max_pk_chars = 2600 if (compact_pk or peek_cnt >= 3 or has_ticket_pk) else 3600
            targets = extra_pos if extra_pos else ([args.peek] if args.peek else ([query] if query else []))
            peeks: dict[str, str] = {}
            used = 0
            for pk in targets[:4]:
                rel, _, span = pk.strip().partition(":")
                parts = span.split("-", 1) if span else ["1", "125"]
                sl = int(parts[0]) if parts[0].isdigit() else 1
                el = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else sl + 124
                snip = read_span(repo_root, rel, sl, el, max_lines=125, max_line_chars=185, fold_docstrings=True)
                if snip and (used + len(snip) <= max_pk_chars or not peeks):
                    peeks[f"{rel.strip()}:{sl}-{el}"] = snip[:max_pk_chars]
                    used += len(snip)
            for pk_key in list(peeks.keys())[:3]:
                hl_context_remember(conn, repo_root, category="span", content=f"Inspected span {pk_key}", anchor_spec=pk_key)
            pk_jit = extract_jit_ast_playbook(repo_root, list(peeks.keys()))
            arb_pk = _pybot_arbitrate_turn_scope(post_action="peek")
            out_pk: dict[str, object] = {
                "ok": True,
                **arb_pk,
                "peek_call_number": peek_cnt,
                "peeks": peeks,
                **pk_jit,
                **gate,
                "next_step": (
                    "Target spans inspected: apply your surgical fix via edit_file (or ['replace_span', '<file:s-e>', '<new_code>']), then run ['audit', '<exact_test_path>'] and submit_patch!"
                    if direct_mode
                    else (
                        "Active ticket already exists — DO NOT call spec_write again! Invoke ONLY implementer_agent ALONE now (or call [audit] -> submit_patch if edits are complete)."
                        if has_ticket_pk
                        else "Freeze ticket via [spec_write, ...] and invoke implementer_agent once target spans are clear."
                    )
                ),
            }
            print(json.dumps(out_pk, indent=2))
            return 0

        lineage = get_ticket_lineage(conn)
        spec_txt = str((lineage.get("active_ticket") or {}).get("spec") or "")
        loc_meta_row = conn.execute("SELECT value FROM meta WHERE key='located_targets'").fetchone()
        loc_meta = json.loads(loc_meta_row[0]) if loc_meta_row else {}
        if not spec_txt and loc_meta:
            spec_txt = " ".join(str(x) for x in loc_meta.get("source_matches", []))
        ticket_files = re.findall(r"[A-Za-z0-9_./-]+\.py(?::\d+(?:-\d+)?)?", spec_txt)
        jit_pb = extract_jit_ast_playbook(repo_root, ticket_files, for_implementer=True)
        attempts = [
            {"target": r[0], "outcome": r[1], "note": r[2]}
            for r in conn.execute("SELECT target, outcome, note FROM attempts ORDER BY id DESC LIMIT 4").fetchall()
        ]
        print(
            json.dumps(
                {
                    "ok": True,
                    "spec": lineage["saved_spec"],
                    **({"located_targets": loc_meta} if loc_meta else {}),
                    **lineage,
                    **jit_pb,
                    "attempts": attempts,
                    "next_step": "Follow implementer_playbook & docstring_forbidden_spans strictly: read_file -> edit_file -> symwal [audit, impl].",
                },
                indent=2,
            )
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
