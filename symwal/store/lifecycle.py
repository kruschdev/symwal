from __future__ import annotations

import contextlib
import math
import sqlite3
import time
from pathlib import Path
from typing import Any

import symwal.config as _sw_config
import symwal.db as _sw_db
from symwal.config import get_active_model_profiles_and_aliases, workspace_hash
from symwal.db import _ensure_skill_cards_seeded

_adopt_store_file_owner = getattr(_sw_db, "_adopt_store_file_owner", None) or _sw_config._adopt_store_file_owner
_ensure_extra_skill_cards_seeded = getattr(
    _sw_db, "_ensure_extra_skill_cards_seeded", None
) or getattr(_sw_config, "_ensure_extra_skill_cards_seeded", None)


class StoreLifecycleMixin:
    def _open_repo_db(self, repo_root: Path) -> tuple[sqlite3.Connection, str, Path]:
        ws_hash, db_path = self.repo_db_path(repo_root)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), timeout=15.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=10000")
            already_v8 = False
            try:
                v8_row = conn.execute("SELECT value FROM meta WHERE key = 'schema_v8'").fetchone()
                root_row = conn.execute("SELECT value FROM meta WHERE key = 'repo_root'").fetchone()
                already_v8 = bool(v8_row and v8_row[0] == "1" and root_row and root_row[0] == str(repo_root))
            except sqlite3.OperationalError:
                already_v8 = False
            if not already_v8:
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
                    CREATE TABLE IF NOT EXISTS repo_seen_peeks (
                        session_id TEXT NOT NULL,
                        span_key TEXT NOT NULL,
                        created_at REAL NOT NULL,
                        PRIMARY KEY (session_id, span_key)
                    );
                    CREATE TABLE IF NOT EXISTS repo_sweep_spec (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL,
                        updated_at REAL NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS repo_sweep_tickets (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        repo_root TEXT NOT NULL,
                        owner_model TEXT NOT NULL DEFAULT '',
                        status TEXT NOT NULL,
                        supersedes_id INTEGER,
                        spec_text TEXT NOT NULL,
                        superseded_reason TEXT NOT NULL DEFAULT '',
                        git_diff_stat TEXT NOT NULL DEFAULT '',
                        created_at REAL NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_repo_sweep_tickets_status ON repo_sweep_tickets(status);
                    CREATE TABLE IF NOT EXISTS repo_sweep_certified_spans (
                        filepath TEXT NOT NULL,
                        start_line INTEGER NOT NULL,
                        end_line INTEGER NOT NULL,
                        span_hash TEXT NOT NULL,
                        note TEXT NOT NULL DEFAULT '',
                        owner_model TEXT NOT NULL DEFAULT '',
                        created_at REAL NOT NULL,
                        PRIMARY KEY (filepath, start_line, end_line)
                    );
                    CREATE TABLE IF NOT EXISTS repo_jit_cache (
                        cache_key TEXT PRIMARY KEY,
                        kind TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        updated_at REAL NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_repo_jit_cache_updated ON repo_jit_cache(updated_at);
                    """
                )
                try:
                    conn.execute(
                        "CREATE VIRTUAL TABLE IF NOT EXISTS symbols_fts USING fts5(sym_id UNINDEXED, filepath, qualname, tokens, signature)"
                    )
                    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('fts5_enabled', '1')")
                except sqlite3.OperationalError:
                    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('fts5_enabled', '0')")
                _ensure_skill_cards_seeded(conn)
                if _ensure_extra_skill_cards_seeded is not None:
                    _ensure_extra_skill_cards_seeded(conn)
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_v7', '1')")
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_v8', '1')")
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('repo_root', ?)", (str(repo_root),))
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('updated_at', ?)", (str(time.time()),))
                conn.commit()
                _adopt_store_file_owner(db_path, self.store_dir)
            return conn, ws_hash, db_path
        except BaseException:
            conn.close()
            raise

    def _open_model_db(self, model_id: str | None = None) -> tuple[sqlite3.Connection, str, Path]:
        canonical, db_path = self.model_db_path(model_id)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), timeout=15.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=10000")
            profiles, _ = get_active_model_profiles_and_aliases()
            profile = profiles.get(canonical, {})
            expected_meta: dict[str, str] = {"schema_ready": "1", "model_id": canonical}
            if profile:
                expected_meta["node"] = str(profile["node"])
                expected_meta["role"] = str(profile["role"])
                expected_meta["context_tokens"] = str(profile["context_tokens"])
            expected_seeds = [
                (str(p_key), str(cat), str(rule))
                for p_key, cat, rule in profile.get("seed_guardrails", ())
            ]

            needs_schema = True
            needs_hud_col_rename = False
            existing_meta: dict[str, str] = {}
            existing_seeds: dict[str, tuple[str, str, str]] = {}
            try:
                existing_meta = {
                    str(r[0]): str(r[1])
                    for r in conn.execute("SELECT key, value FROM model_meta").fetchall()
                }
                if existing_meta.get("schema_ready") == "1":
                    hud_cols = {
                        str(r[1]) for r in conn.execute("PRAGMA table_info(ws_session_hud)").fetchall()
                    }
                    has_audit_meta = (
                        conn.execute(
                            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ws_audit_meta'"
                        ).fetchone()
                        is not None
                    )
                    if "hl_turn_seq" in hud_cols and "sw_turn_seq" not in hud_cols:
                        needs_hud_col_rename = True
                    if ("sw_turn_seq" in hud_cols or needs_hud_col_rename) and has_audit_meta:
                        needs_schema = False
                    if expected_seeds:
                        existing_seeds = {
                            str(r[0]): (str(r[1]), str(r[2]), str(r[3]))
                            for r in conn.execute(
                                "SELECT pattern_key, category, rule_text, source FROM model_guardrails WHERE ws_scope = '*'"
                            ).fetchall()
                        }
            except sqlite3.OperationalError:
                needs_schema = True

            needs_meta_write = (
                "created_at" not in existing_meta
                or any(existing_meta.get(k) != v for k, v in expected_meta.items())
            )
            needs_seed_write = any(
                existing_seeds.get(p_key) != (cat, rule, "fleet_seed")
                for p_key, cat, rule in expected_seeds
            )
            if not needs_schema and not needs_hud_col_rename and not needs_meta_write and not needs_seed_write:
                return conn, canonical, db_path

            if needs_hud_col_rename:
                conn.execute("ALTER TABLE ws_session_hud RENAME COLUMN hl_turn_seq TO sw_turn_seq")

            if needs_schema:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS model_meta (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS model_guardrails (
                        pattern_key TEXT NOT NULL,
                        ws_scope TEXT NOT NULL DEFAULT '*',
                        category TEXT NOT NULL,
                        rule_text TEXT NOT NULL,
                        hit_count INTEGER NOT NULL DEFAULT 1,
                        fixed_count INTEGER NOT NULL DEFAULT 0,
                        source TEXT NOT NULL DEFAULT 'seed',
                        updated_at REAL NOT NULL,
                        PRIMARY KEY (pattern_key, ws_scope)
                    );
                    CREATE TABLE IF NOT EXISTS ws_spec_state (
                        ws_hash TEXT NOT NULL,
                        key TEXT NOT NULL,
                        value TEXT NOT NULL,
                        updated_at REAL NOT NULL,
                        PRIMARY KEY (ws_hash, key)
                    );
                    CREATE TABLE IF NOT EXISTS ws_tickets (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ws_hash TEXT NOT NULL,
                        repo_root TEXT NOT NULL,
                        status TEXT NOT NULL,
                        supersedes_id INTEGER,
                        spec_text TEXT NOT NULL,
                        superseded_reason TEXT NOT NULL DEFAULT '',
                        git_diff_stat TEXT NOT NULL DEFAULT '',
                        created_at REAL NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_ws_tickets_lookup ON ws_tickets(ws_hash, status);
                    CREATE TABLE IF NOT EXISTS ws_certified_spans (
                        ws_hash TEXT NOT NULL,
                        filepath TEXT NOT NULL,
                        start_line INTEGER NOT NULL,
                        end_line INTEGER NOT NULL,
                        span_hash TEXT NOT NULL,
                        note TEXT NOT NULL DEFAULT '',
                        created_at REAL NOT NULL,
                        PRIMARY KEY (ws_hash, filepath, start_line, end_line)
                    );
                    CREATE TABLE IF NOT EXISTS ws_attempts (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ws_hash TEXT NOT NULL,
                        target TEXT NOT NULL,
                        outcome TEXT NOT NULL,
                        note TEXT NOT NULL,
                        created_at REAL NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_ws_attempts_ws ON ws_attempts(ws_hash, id);
                    CREATE TABLE IF NOT EXISTS ws_seen_peeks (
                        ws_hash TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        span_key TEXT NOT NULL,
                        created_at REAL NOT NULL,
                        PRIMARY KEY (ws_hash, session_id, span_key)
                    );
                    CREATE TABLE IF NOT EXISTS ws_session_hud (
                        ws_hash TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        sw_turn_seq INTEGER NOT NULL DEFAULT 0,
                        started_at REAL NOT NULL,
                        saved_goal TEXT NOT NULL DEFAULT '',
                        explore_calls INTEGER NOT NULL DEFAULT 0,
                        staged_edits INTEGER NOT NULL DEFAULT 0,
                        pending_audit INTEGER NOT NULL DEFAULT 0,
                        has_undef INTEGER NOT NULL DEFAULT 0,
                        last_audit_ok INTEGER,
                        last_action TEXT NOT NULL DEFAULT '',
                        dirty_files_json TEXT NOT NULL DEFAULT '[]',
                        updated_at REAL NOT NULL,
                        PRIMARY KEY (ws_hash, session_id)
                    );
                    CREATE TABLE IF NOT EXISTS ws_audit_meta (
                        ws_hash TEXT NOT NULL,
                        key TEXT NOT NULL,
                        value TEXT NOT NULL,
                        PRIMARY KEY (ws_hash, key)
                    );
                    """
                )
            now = time.time()
            if needs_schema or needs_meta_write:
                conn.execute("INSERT OR IGNORE INTO model_meta(key, value) VALUES ('created_at', ?)", (str(now),))
                for meta_k, meta_v in expected_meta.items():
                    conn.execute(
                        """
                        INSERT INTO model_meta(key, value) VALUES (?, ?)
                        ON CONFLICT(key) DO UPDATE SET value = excluded.value
                        WHERE model_meta.value <> excluded.value
                        """,
                        (meta_k, meta_v),
                    )
            if needs_schema or needs_seed_write:
                for p_key, cat, rule in expected_seeds:
                    conn.execute(
                        """
                        INSERT INTO model_guardrails(pattern_key, ws_scope, category, rule_text, hit_count, fixed_count, source, updated_at)
                        VALUES (?, '*', ?, ?, 1, 0, 'fleet_seed', ?)
                        ON CONFLICT(pattern_key, ws_scope) DO UPDATE SET
                            source = 'fleet_seed',
                            category = excluded.category,
                            rule_text = excluded.rule_text
                        WHERE model_guardrails.source <> 'fleet_seed'
                           OR model_guardrails.category <> excluded.category
                           OR model_guardrails.rule_text <> excluded.rule_text
                        """,
                        (p_key, cat, rule, now),
                    )
            conn.commit()
            _adopt_store_file_owner(db_path, self.store_dir)
            return conn, canonical, db_path
        except BaseException:
            conn.close()
            raise

    def seed_fleet_models(self) -> list[dict[str, Any]]:
        """Initialize persistent SQLite brains for all active local model profiles."""
        profiles, _ = get_active_model_profiles_and_aliases()
        seeded: list[dict[str, Any]] = []
        for model_id in profiles:
            conn, canonical, db_path = self._open_model_db(model_id)
            with contextlib.closing(conn):
                cnt = conn.execute("SELECT COUNT(*) FROM model_guardrails").fetchone()[0]
                seeded.append(
                    {
                        "model_id": canonical,
                        "db_path": str(db_path),
                        "guardrails_count": int(cnt),
                        "node": profiles[canonical]["node"],
                        "context_tokens": profiles[canonical]["context_tokens"],
                    }
                )
        return seeded

    def reset_session(
        self,
        *,
        model_id: str | None,
        repo_path: str | Path | None = None,
        session_id: str = "default",
    ) -> dict[str, Any]:
        model_conn, canonical_model, _ = self._open_model_db(model_id)
        with contextlib.closing(model_conn):
            if repo_path:
                repo_root = self.resolve_repo_root(repo_path)
                ws_hash = workspace_hash(repo_root)
                cur = model_conn.execute(
                    "DELETE FROM ws_seen_peeks WHERE ws_hash = ? AND session_id = ?",
                    (ws_hash, session_id),
                )
                model_conn.execute(
                    "DELETE FROM ws_session_hud WHERE ws_hash = ? AND session_id = ?",
                    (ws_hash, session_id),
                )
                if session_id.startswith("sweep:"):
                    repo_conn, _, _ = self._open_repo_db(repo_root)
                    with contextlib.closing(repo_conn):
                        repo_conn.execute("DELETE FROM repo_seen_peeks WHERE session_id = ?", (session_id,))
                        repo_conn.commit()
            else:
                cur = model_conn.execute("DELETE FROM ws_seen_peeks WHERE session_id = ?", (session_id,))
                model_conn.execute("DELETE FROM ws_session_hud WHERE session_id = ?", (session_id,))
                if session_id.startswith("sweep:"):
                    for repo_db in sorted(self.repos_dir.glob("repo_*.sqlite")):
                        try:
                            r_conn = sqlite3.connect(str(repo_db), timeout=5.0)
                            with contextlib.closing(r_conn):
                                has_tbl = r_conn.execute(
                                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='repo_seen_peeks'"
                                ).fetchone()
                                if has_tbl:
                                    r_conn.execute("DELETE FROM repo_seen_peeks WHERE session_id = ?", (session_id,))
                                    r_conn.commit()
                        except sqlite3.Error:
                            continue
            model_conn.commit()
            return {"model_id": canonical_model, "session_id": session_id, "cleared_peeks": cur.rowcount}

    def status_summary(self) -> dict[str, Any]:
        model_summaries: list[dict[str, Any]] = []
        corrupt_dbs: list[str] = []
        for db_file in sorted(self.models_dir.glob("*.sqlite")):
            try:
                conn = sqlite3.connect(str(db_file), timeout=5.0)
                with contextlib.closing(conn):
                    meta = dict(conn.execute("SELECT key, value FROM model_meta").fetchall())
                    mod_id = meta.get("model_id", db_file.stem)
                    profiles, _ = get_active_model_profiles_and_aliases()
                    seed_keys = {
                        pk for pk, _, _ in profiles.get(mod_id, {}).get("seed_guardrails", ())
                    }
                    guard_keys = [r[0] for r in conn.execute("SELECT pattern_key FROM model_guardrails").fetchall()]
                    n_guards = len(guard_keys)
                    n_unpromoted = (
                        sum(1 for pk in guard_keys if pk not in seed_keys) if mod_id in profiles else 0
                    )
                    n_active = int(conn.execute("SELECT COUNT(*) FROM ws_tickets WHERE status = 'ACTIVE'").fetchone()[0])
                    n_tombstones = int(
                        conn.execute("SELECT COUNT(*) FROM ws_tickets WHERE status = 'SUPERSEDED'").fetchone()[0]
                    )
                    n_cert = int(conn.execute("SELECT COUNT(*) FROM ws_certified_spans").fetchone()[0])
                    n_attempts = int(conn.execute("SELECT COUNT(*) FROM ws_attempts").fetchone()[0])
                    model_summaries.append(
                        {
                            "model_id": mod_id,
                            "node": meta.get("node", "local"),
                            "context_tokens": int(meta["context_tokens"])
                            if str(meta.get("context_tokens", "")).isdigit()
                            else 16384,
                            "db_path": str(db_file),
                            "size_bytes": db_file.stat().st_size,
                            "guardrails": n_guards,
                            "unpromoted_learned_guardrails": n_unpromoted,
                            "active_tickets": n_active,
                            "superseded_tombstones": n_tombstones,
                            "certified_spans": n_cert,
                            "recorded_attempts": n_attempts,
                        }
                    )
            except (sqlite3.Error, OSError):
                corrupt_dbs.append(db_file.name)
                continue
        repo_caches: list[dict[str, Any]] = []
        for p in sorted(self.repos_dir.glob("repo_*.sqlite")):
            try:
                repo_caches.append({"db_path": str(p), "size_bytes": p.stat().st_size})
            except OSError:
                continue
        summary: dict[str, Any] = {
            "store_dir": str(self.store_dir),
            "models_count": len(model_summaries),
            "models": model_summaries,
            "warm_repo_caches_count": len(repo_caches),
            "warm_repo_caches": repo_caches,
        }
        if corrupt_dbs:
            summary["skipped_corrupt_databases"] = corrupt_dbs
        return summary

    def compact_stores(self, *, max_peek_age_hours: float = 168.0, dry_run: bool = False) -> dict[str, Any]:
        """Prune stale session auto_peek cursors and run WAL checkpoint + PRAGMA optimize across all SQLite stores."""
        age_hours = float(max_peek_age_hours)
        if not math.isfinite(age_hours) or age_hours <= 0:
            raise ValueError(f"max_peek_age_hours must be finite and > 0 (got {max_peek_age_hours!r})")
        if not dry_run:
            self.seed_fleet_models()
        clamped_hours = min(8760.0, max(1.0, age_hours))
        cutoff = time.time() - clamped_hours * 3600.0
        pruned_peeks = 0
        compacted_dbs: list[str] = []

        for db_file in sorted(self.models_dir.glob("*.sqlite")):
            try:
                conn = sqlite3.connect(str(db_file), timeout=10.0)
                with contextlib.closing(conn):
                    has_peeks_tbl = conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ws_seen_peeks'"
                    ).fetchone()
                    stale_cnt = (
                        int(
                            conn.execute("SELECT COUNT(*) FROM ws_seen_peeks WHERE created_at < ?", (cutoff,)).fetchone()[0]
                        )
                        if has_peeks_tbl
                        else 0
                    )
                    pruned_peeks += stale_cnt
                    has_hud_tbl = conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ws_session_hud'"
                    ).fetchone()
                    stale_hud = (
                        int(
                            conn.execute(
                                "SELECT COUNT(*) FROM ws_session_hud WHERE updated_at < ?", (cutoff,)
                            ).fetchone()[0]
                        )
                        if has_hud_tbl
                        else 0
                    )
                    if not dry_run:
                        if stale_cnt > 0:
                            conn.execute("DELETE FROM ws_seen_peeks WHERE created_at < ?", (cutoff,))
                        if stale_hud > 0:
                            conn.execute("DELETE FROM ws_session_hud WHERE updated_at < ?", (cutoff,))
                        if stale_cnt > 0 or stale_hud > 0:
                            conn.commit()
                        conn.execute("PRAGMA optimize")
                        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                        _adopt_store_file_owner(db_file, self.store_dir)
                    compacted_dbs.append(db_file.name)
            except (sqlite3.Error, OSError):
                continue

        pruned_repo_peeks = 0
        for repo_db in sorted(self.repos_dir.glob("repo_*.sqlite")):
            try:
                conn = sqlite3.connect(str(repo_db), timeout=10.0)
                with contextlib.closing(conn):
                    has_repo_peeks = conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='repo_seen_peeks'"
                    ).fetchone()
                    if has_repo_peeks:
                        repo_stale = int(
                            conn.execute("SELECT COUNT(*) FROM repo_seen_peeks WHERE created_at < ?", (cutoff,)).fetchone()[0]
                        )
                        pruned_repo_peeks += repo_stale
                        if not dry_run and repo_stale > 0:
                            conn.execute("DELETE FROM repo_seen_peeks WHERE created_at < ?", (cutoff,))
                            conn.commit()
                    has_jit_cache = conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='repo_jit_cache'"
                    ).fetchone()
                    if has_jit_cache and not dry_run:
                        conn.execute("DELETE FROM repo_jit_cache WHERE updated_at < ?", (cutoff,))
                        conn.commit()
                    if not dry_run:
                        conn.execute("PRAGMA optimize")
                        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                        _adopt_store_file_owner(repo_db, self.store_dir)
                compacted_dbs.append(repo_db.name)
            except (sqlite3.Error, OSError):
                continue

        pybot_dir = self.store_dir / "pybot"
        if pybot_dir.is_dir():
            for pybot_db in sorted(pybot_dir.glob("pybot_*.sqlite")):
                try:
                    if not dry_run:
                        conn = sqlite3.connect(str(pybot_db), timeout=10.0)
                        with contextlib.closing(conn):
                            conn.execute("PRAGMA optimize")
                            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                            _adopt_store_file_owner(pybot_db, self.store_dir)
                    compacted_dbs.append(pybot_db.name)
                except (sqlite3.Error, OSError):
                    continue

        return {
            "dry_run": dry_run,
            "store_dir": str(self.store_dir),
            "max_peek_age_hours": max_peek_age_hours,
            "pruned_stale_peeks": pruned_peeks,
            "pruned_repo_peeks": pruned_repo_peeks,
            "compacted_databases": compacted_dbs,
            **self.status_summary(),
        }
