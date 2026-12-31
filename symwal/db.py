"""SymWAL Layer 0 SQLite WAL/FTS5 schema bootstrap and skill playbook seeding."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import tempfile
import time
from pathlib import Path

from symwal.config import workspace_hash
from symwal.text import split_identifier_tokens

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

EXTRA_SKILL_PLAYBOOKS: tuple[dict[str, object], ...] = (
    {
        "id": "python-mcp-sqlite",
        "title": "Python MCP, SQLite WAL & Async FastAPI Playbook",
        "repo_markers": ["pyproject.toml", "requirements.txt"],
        "require_trigger": False,
        "triggers": "python mcp sqlite sqlalchemy fastapi pytest async fts5 exception path wal timeout",
        "guidance": "Python MCP/SQLite repo: keep SQLite WAL/FTS5 paths bounded with explicit timeouts and structured error logging (never silent except Exception: pass), validate workspace path containment via Path.resolve().is_relative_to(), and run narrow pytest targets.",
    },
    {
        "id": "agent-skills-workflows",
        "title": "Agent Skills, Rules & Automation Scripts Playbook",
        "repo_markers": ["rules"],
        "require_trigger": False,
        "triggers": "skill workflow agent rule script yaml markdown guard audit timeout fetch path",
        "guidance": "Agent skills & rules repo: enforce strict path containment (never raw startsWith prefix checks without path.sep), validate HTTP/CLI exit codes and bounded fetch timeouts (AbortSignal.timeout), and verify doc/rule anchors stay synchronized with tests.",
    },
)

_VALID_MEMORY_CATEGORIES: frozenset[str] = frozenset({"invariant", "decision", "bug", "lesson", "blocker", "span"})


def _has_fts5(conn: sqlite3.Connection) -> bool:
    try:
        row = conn.execute("SELECT value FROM meta WHERE key='fts5_enabled'").fetchone()
    except sqlite3.OperationalError:
        return False
    return bool(row and row[0] == "1")


def _rebuild_symbols_fts_if_needed(conn: sqlite3.Connection) -> bool:
    """If FTS5 is enabled and `symbols_fts` is missing or out-of-sync with `symbols`, rebuild `symbols_fts`."""
    if not _has_fts5(conn):
        return False
    try:
        sym_stats = conn.execute(
            "SELECT COUNT(*), COALESCE(MIN(id), 0), COALESCE(MAX(id), 0), COALESCE(SUM(id), 0) FROM symbols"
        ).fetchone()
        fts_stats = conn.execute(
            "SELECT COUNT(*), COALESCE(MIN(CAST(sym_id AS INTEGER)), 0), "
            "COALESCE(MAX(CAST(sym_id AS INTEGER)), 0), COALESCE(SUM(CAST(sym_id AS INTEGER)), 0) FROM symbols_fts"
        ).fetchone()
        if sym_stats == fts_stats:
            return False
        sym_cnt = int(sym_stats[0]) if sym_stats else 0
        conn.execute("DELETE FROM symbols_fts")
        if sym_cnt > 0:
            conn.execute(
                "INSERT INTO symbols_fts(sym_id, filepath, qualname, tokens, signature) "
                "SELECT CAST(id AS TEXT), filepath, qualname, tokens, signature FROM symbols"
            )
        return True
    except sqlite3.Error:
        return False


def open_db(repo_root: Path) -> tuple[sqlite3.Connection, Path]:
    repo_root = Path(repo_root).resolve()
    ws_hash = workspace_hash(repo_root)
    db_path = Path(tempfile.gettempdir()) / f"symwal_{ws_hash}.sqlite"
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    try:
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
        _rebuild_symbols_fts_if_needed(conn)
        _ensure_skill_cards_seeded(conn)
        conn.commit()
        return conn, db_path
    except BaseException:
        with contextlib.suppress(sqlite3.Error):
            if conn.in_transaction:
                conn.rollback()
        with contextlib.suppress(sqlite3.Error):
            conn.close()
        raise


def _ensure_skill_cards_seeded(conn: sqlite3.Connection) -> None:
    """Seed SQLite `skill_cards` + `skill_cards_fts` from `references/skill_playbooks.json` (with embedded fallback, `ARCH-SW-188`)."""
    was_in_tx = conn.in_transaction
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
        if not was_in_tx and conn.in_transaction:
            conn.commit()
        return
    cards: list[dict[str, object]] = list(_FALLBACK_SKILL_PLAYBOOKS)
    bundled_json = Path(__file__).resolve().parent / "core" / "references" / "skill_playbooks.json"
    if bundled_json.is_file():
        with contextlib.suppress(Exception):
            loaded = json.loads(bundled_json.read_text(encoding="utf-8"))
            if isinstance(loaded, list) and loaded:
                valid_cards = [c for c in loaded if isinstance(c, dict)]
                if valid_cards:
                    cards = valid_cards
    conn.execute("DELETE FROM skill_cards")
    if has_fts:
        with contextlib.suppress(sqlite3.Error):
            conn.execute("DELETE FROM skill_cards_fts")
    for c in cards:
        if not isinstance(c, dict):
            continue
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
    if not was_in_tx and conn.in_transaction:
        conn.commit()


def _ensure_extra_skill_cards_seeded(conn: sqlite3.Connection) -> None:
    """Idempotently upsert additional SQLite skill playbooks."""
    has_fts = _has_fts5(conn)
    for card in EXTRA_SKILL_PLAYBOOKS:
        cid = str(card["id"])
        existing = conn.execute("SELECT 1 FROM skill_cards WHERE card_id = ?", (cid,)).fetchone()
        if existing is not None:
            continue
        title = str(card["title"])
        markers = json.dumps(list(card["repo_markers"]))  # type: ignore[arg-type]
        req_trig = 1 if card.get("require_trigger") else 0
        triggers = str(card["triggers"])
        guidance = str(card["guidance"])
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


def _ensure_memories_table(conn: sqlite3.Connection) -> None:
    """Ensure `memories` (and optional `memories_fts`) exist even when external callers (`SymWALStore`) open custom DB connections."""
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memories'"
    ).fetchone()
    if exists is not None:
        if _has_fts5(conn):
            fts_exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memories_fts'"
            ).fetchone()
            if fts_exists is None:
                with contextlib.suppress(sqlite3.Error):
                    conn.execute(
                        "CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(mem_id UNINDEXED, category, content, anchor_path)"
                    )
        return
    conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
    conn.execute(
        """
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
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_status ON memories(status, category)")
    if _has_fts5(conn):
        with contextlib.suppress(sqlite3.Error):
            conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(mem_id UNINDEXED, category, content, anchor_path)"
            )

_EXTRA_SKILL_PLAYBOOKS = EXTRA_SKILL_PLAYBOOKS
