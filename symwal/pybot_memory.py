"""Persistent SymWAL SQLite WAL + FTS5 Memory Bridge for `huggingface/pybot`.

Connects `huggingface/pybot`'s stateless in-RAM `memory: dict` (`bot.runtime.turn(text, memory)`)
to a durable SQLite WAL + FTS5 store so user facts (`name`, `city`, `places`, `allergies`),
explicit rule-outs (`not curry`), and long-horizon turn history survive across process restarts
and extend beyond PyBot's 4-turn `LOOKBACK` window.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from .store import resolve_store_dir, sw_core

_PERSISTED_DICT_KEYS = ("user", "facts_log", "topics", "topic", "meal", "last_answer", "entry_answers")
_PASSING_ATTEMPT_OUTCOMES = ("READY_TO_SUBMIT", "PASS", "CLEAN_PASS", "CLEAN_READ_ONLY", "OK")
_SESSION_ID_META_KEY = "__symwal_session_id__"
_MISSING = object()
_PYBOT_MIGRATION_LOCK = threading.Lock()


def _values_equal(a: Any, b: Any) -> bool:
    if a is _MISSING or b is _MISSING:
        return a is b
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        if len(a) != len(b) or set(a.keys()) != set(b.keys()):
            return False
        return all(_values_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_values_equal(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def _three_way_merge(base: Any, local: Any, committed: Any) -> Any:
    """Recursive 3-way merge for nested dicts and append-only list deltas."""
    if _values_equal(local, base):
        return _MISSING if committed is _MISSING else copy.deepcopy(committed)
    if _values_equal(committed, base):
        return _MISSING if local is _MISSING else copy.deepcopy(local)
    if _values_equal(local, committed):
        return _MISSING if local is _MISSING else copy.deepcopy(local)

    if isinstance(local, dict) and isinstance(committed, dict):
        base_dict = base if isinstance(base, dict) else {}
        merged: dict[str, Any] = {}
        for k in dict.fromkeys([*committed.keys(), *local.keys()]):
            b_v = base_dict.get(k, _MISSING)
            l_v = local.get(k, _MISSING)
            c_v = committed.get(k, _MISSING)
            m_v = _three_way_merge(b_v, l_v, c_v)
            if m_v is not _MISSING:
                merged[k] = m_v
        return merged

    if isinstance(local, list) and isinstance(committed, list):
        base_list = base if isinstance(base, list) else []
        b_len = len(base_list)
        if (
            len(local) >= b_len
            and len(committed) >= b_len
            and _values_equal(local[:b_len], base_list)
            and _values_equal(committed[:b_len], base_list)
        ):
            merged_list = copy.deepcopy(committed)
            unmatched_committed = list(committed[b_len:])
            for item in local[b_len:]:
                matched_idx = next(
                    (idx for idx, existing in enumerate(unmatched_committed) if _values_equal(existing, item)),
                    None,
                )
                if matched_idx is not None:
                    unmatched_committed.pop(matched_idx)
                else:
                    merged_list.append(copy.deepcopy(item))
            return merged_list
        return copy.deepcopy(local)

    return _MISSING if local is _MISSING else copy.deepcopy(local)


def _format_not_this_rows(rows: list[tuple[Any, ...]]) -> list[str]:
    out: list[str] = []
    for target, outcome, note in rows:
        t_s = str(target or "")
        o_s = str(outcome or "").strip()
        n_s = str(note or "")[:80]
        if o_s and n_s:
            out.append(f"{t_s}[{o_s}]({n_s})")
        elif o_s:
            out.append(f"{t_s}[{o_s}]")
        else:
            out.append(f"{t_s}({n_s})")
    return out


def _json_safe(obj: Any, depth: int = 0) -> Any:
    if depth > 6:
        return str(obj)
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_json_safe(x, depth + 1) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _json_safe(v, depth + 1) for k, v in obj.items()}
    return str(obj)


def _sanitize_session_id(session_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "_", session_id.strip())
    return cleaned[:80] or "default"


class PyBotSymWALMemory:
    """Durable SQLite WAL + FTS5 episodic & fact memory wrapper around `pybot`'s `turn(text, memory)`."""

    def __init__(self, session_id: str = "default", store_dir: str | Path | None = None, max_recent_turns: int = 8) -> None:
        base = resolve_store_dir(store_dir)
        self.db_dir = base / "pybot"
        self.db_dir.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(self.db_dir, 0o700)
        self.raw_session_id = str(session_id)
        slug = _sanitize_session_id(self.raw_session_id)
        digest = hashlib.blake2b(self.raw_session_id.encode("utf-8"), digest_size=4).hexdigest()
        self.session_id = slug
        target_path = self.db_dir / f"pybot_v2_{slug}_{digest}.sqlite"
        self._target_db_path = target_path
        if not target_path.exists():
            self.db_path = self._migrate_legacy_pybot_db_if_needed(slug, digest, target_path)
        else:
            self.db_path = target_path
        self.max_recent_turns = max(4, int(max_recent_turns))
        self._fts5_enabled = False
        self._init_schema()
        self.memory: dict[str, Any] = self.hydrate_memory()

    def _migrate_legacy_pybot_db_if_needed(self, slug: str, digest: str, target_path: Path) -> Path:
        """Promote an owner-verified legacy `pybot_*.sqlite` DB to `pybot_v2_<slug>_<digest>.sqlite`."""
        candidates = (
            (self.db_dir / f"pybot_{slug}_{digest}.sqlite", True),
            (self.db_dir / f"pybot_{slug}.sqlite", False),
        )
        with _PYBOT_MIGRATION_LOCK:
            if target_path.exists():
                return target_path
            for legacy_path, _is_digest_scoped in candidates:
                if not legacy_path.is_file():
                    continue
                try:
                    l_conn = sqlite3.connect(str(legacy_path), timeout=1.0)
                except sqlite3.OperationalError as exc:
                    msg = str(exc).lower()
                    if ("locked" in msg or "busy" in msg) and "no such table" not in msg:
                        raise sqlite3.OperationalError(
                            f"Legacy PyBot session DB {legacy_path.name} is busy/locked; deferring migration"
                        ) from exc
                    continue
                except sqlite3.Error:
                    continue

                owner_matches = False
                deferred_busy = False
                busy = 1
                try:
                    l_conn.execute("PRAGMA busy_timeout=250")
                    row = l_conn.execute(
                        "SELECT json_val FROM session_state WHERE key = ?",
                        (_SESSION_ID_META_KEY,),
                    ).fetchone()
                    if row is not None:
                        try:
                            stored_id = json.loads(row[0])
                        except (json.JSONDecodeError, TypeError, ValueError):
                            stored_id = row[0]
                        owner_matches = stored_id == self.raw_session_id
                    if owner_matches:
                        ck_row = l_conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
                        busy = int(ck_row[0]) if ck_row and ck_row[0] is not None else 0
                        if busy != 0:
                            deferred_busy = True
                except sqlite3.OperationalError as exc:
                    msg = str(exc).lower()
                    if owner_matches and ("locked" in msg or "busy" in msg):
                        deferred_busy = True
                    elif ("locked" in msg or "busy" in msg) and "no such table" not in msg:
                        raise sqlite3.OperationalError(
                            f"Legacy PyBot session DB {legacy_path.name} is busy/locked; deferring migration"
                        ) from exc
                    else:
                        owner_matches = False
                except sqlite3.Error:
                    owner_matches = False
                finally:
                    l_conn.close()

                if deferred_busy:
                    return legacy_path
                if owner_matches and busy == 0 and not target_path.exists():
                    try:
                        os.replace(legacy_path, target_path)
                    except FileNotFoundError:
                        if target_path.exists():
                            return target_path
                        raise
                    for sidecar in (Path(f"{legacy_path}-wal"), Path(f"{legacy_path}-shm")):
                        with contextlib.suppress(OSError):
                            sidecar.unlink(missing_ok=True)
                    return target_path
        return target_path

    @contextlib.contextmanager
    def _db(self, *, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        iso = None if immediate else ""
        with contextlib.ExitStack() as stack:
            if self.db_path != self._target_db_path:
                stack.enter_context(_PYBOT_MIGRATION_LOCK)
                if self._target_db_path.exists():
                    self.db_path = self._target_db_path
                    conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=iso)
                    stack.close()
                else:
                    try:
                        conn = sqlite3.connect(
                            f"{self.db_path.resolve().as_uri()}?mode=rw",
                            uri=True,
                            timeout=10.0,
                            isolation_level=iso,
                        )
                    except sqlite3.OperationalError:
                        if self._target_db_path.exists():
                            self.db_path = self._target_db_path
                            conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=iso)
                            stack.close()
                        else:
                            raise
                    else:
                        if self._target_db_path.exists():
                            conn.close()
                            self.db_path = self._target_db_path
                            conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=iso)
                            stack.close()
            else:
                conn = sqlite3.connect(
                    str(self.db_path),
                    timeout=10.0,
                    isolation_level=iso,
                )
            try:
                conn.execute("PRAGMA busy_timeout=10000")
                for attempt in range(5):
                    try:
                        conn.execute("PRAGMA journal_mode=WAL")
                        break
                    except sqlite3.OperationalError as exc:
                        msg = str(exc).lower()
                        if ("locked" in msg or "busy" in msg) and attempt < 4:
                            time.sleep(0.015 * (attempt + 1))
                            continue
                        with contextlib.suppress(sqlite3.OperationalError):
                            conn.execute("PRAGMA journal_mode=MEMORY")
                        break
                conn.execute("PRAGMA synchronous=NORMAL")
                if immediate:
                    conn.execute("BEGIN IMMEDIATE")
                    try:
                        yield conn
                        conn.execute("COMMIT")
                    except BaseException:
                        if conn.in_transaction:
                            with contextlib.suppress(sqlite3.Error):
                                conn.execute("ROLLBACK")
                        raise
                else:
                    with conn:
                        yield conn
            finally:
                conn.close()

    def _backfill_turns_fts(self, conn: sqlite3.Connection) -> int:
        cur = conn.execute(
            """
            INSERT INTO turns_fts(rowid, user_text, bot_reply, module)
            SELECT t.id, t.user_text, t.bot_reply, t.module
            FROM turns t
            WHERE NOT EXISTS (SELECT 1 FROM turns_fts f WHERE f.rowid = t.id)
            """
        )
        return int(cur.rowcount or 0)

    def _init_schema(self) -> None:
        with self._db() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS session_state (
                    key TEXT PRIMARY KEY,
                    json_val TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    turn_idx INTEGER NOT NULL,
                    user_text TEXT NOT NULL,
                    bot_reply TEXT NOT NULL,
                    module TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    fact_key TEXT NOT NULL,
                    fact_value TEXT NOT NULL,
                    source_text TEXT NOT NULL,
                    turn_idx INTEGER NOT NULL,
                    updated_at REAL NOT NULL,
                    UNIQUE(fact_key, fact_value)
                );
                CREATE TABLE IF NOT EXISTS ruled_out (
                    term TEXT PRIMARY KEY,
                    source_text TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS attempt_not_this (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    target TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    note TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )
        with self._db(immediate=True) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO session_state(key, json_val, updated_at) VALUES (?, ?, ?)",
                (_SESSION_ID_META_KEY, json.dumps(self.raw_session_id), time.time()),
            )
            owner_row = conn.execute(
                "SELECT json_val FROM session_state WHERE key = ?",
                (_SESSION_ID_META_KEY,),
            ).fetchone()
            if owner_row is None:
                raise RuntimeError(f"Failed to claim PyBot session ownership for {self.db_path.name}")
            try:
                stored_id = json.loads(owner_row[0])
            except (json.JSONDecodeError, TypeError, ValueError):
                stored_id = owner_row[0]
            if stored_id != self.raw_session_id:
                raise ValueError(
                    f"PyBot session DB {self.db_path.name} belongs to session {stored_id!r}, not {self.raw_session_id!r}"
                )
            try:
                conn.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(user_text, bot_reply, module)"
                )
                self._fts5_enabled = True
            except sqlite3.OperationalError:
                self._fts5_enabled = False
            if self._fts5_enabled:
                self._backfill_turns_fts(conn)

    def hydrate_memory(self) -> dict[str, Any]:
        """Rehydrate PyBot's `memory` dict from SQLite across process restarts."""
        mem: dict[str, Any] = {}
        with self._db() as conn:
            for k, raw_json in conn.execute("SELECT key, json_val FROM session_state").fetchall():
                if k == _SESSION_ID_META_KEY:
                    continue
                try:
                    mem[k] = json.loads(raw_json)
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue
            recent = conn.execute(
                "SELECT user_text, bot_reply, module FROM turns ORDER BY id DESC LIMIT ?",
                (self.max_recent_turns,),
            ).fetchall()
            if recent:
                mem["turns"] = [
                    {"user": u, "bot": b, "module": m}
                    for u, b, m in reversed(recent)
                ]
            ruled = [r[0] for r in conn.execute("SELECT term FROM ruled_out ORDER BY created_at DESC").fetchall()]
            if ruled:
                mem["symwal_ruled_out"] = ruled
            ph = ",".join("?" for _ in _PASSING_ATTEMPT_OUTCOMES)
            not_this = _format_not_this_rows(
                conn.execute(
                    f"SELECT target, outcome, note FROM attempt_not_this WHERE UPPER(outcome) NOT IN ({ph}) ORDER BY id DESC LIMIT 4",
                    _PASSING_ATTEMPT_OUTCOMES,
                ).fetchall()
            )
            if not_this:
                mem["symwal_not_this"] = not_this
        return mem

    def recall_turns(self, query: str, limit: int = 4) -> list[dict[str, Any]]:
        """BM25 + PyBot morphological recall over historical turns beyond PyBot's 4-turn window."""
        safe_limit = max(1, min(int(limit or 4), 50))
        active_q, ruled_out = sw_core._pybot_parse_ruled_out_and_active_query(query, conversational=True)
        raw_words = [w for w in re.split(r"[^a-zA-Z0-9]+", active_q.lower()) if len(w) >= 3]
        clean_roots = [
            tok
            for w in raw_words
            if w not in ruled_out
            and (tok := re.sub(r"[^a-z0-9_]", "", w)) not in ruled_out
            and len(tok) >= 3
        ]
        clean_forms = [
            tok
            for w in raw_words
            if w not in ruled_out
            for form in sw_core._pybot_word_forms(w)
            if form not in ruled_out
            and (tok := re.sub(r"[^a-z0-9_]", "", form)) not in ruled_out
            and len(tok) >= 3
        ]
        expanded = list(dict.fromkeys([*clean_roots, *clean_forms]))
        if not expanded:
            return []
        fts_q = " OR ".join(f'"{tok}"*' for tok in expanded[:12])
        with self._db() as conn:
            try:
                rows = conn.execute(
                    """
                    SELECT t.turn_idx, t.user_text, t.bot_reply, t.module
                    FROM turns_fts f
                    JOIN turns t ON t.id = f.rowid
                    WHERE turns_fts MATCH ?
                    ORDER BY bm25(turns_fts)
                    LIMIT ?
                    """,
                    (fts_q, safe_limit),
                ).fetchall()
            except sqlite3.OperationalError:
                rows = []
        return [
            {"turn_idx": int(idx), "user": u, "bot": b, "module": m}
            for idx, u, b, m in rows
        ]

    def get_facts(self) -> dict[str, list[Any]]:
        out: dict[str, list[Any]] = {}
        with self._db() as conn:
            for fk, fv in conn.execute("SELECT fact_key, fact_value FROM facts ORDER BY id").fetchall():
                try:
                    parsed = json.loads(fv)
                except (json.JSONDecodeError, TypeError, ValueError):
                    parsed = fv
                out.setdefault(fk, []).append(parsed)
        return out

    def run_turn(self, bot_turn_fn: Callable[[str, dict[str, Any]], dict[str, Any]], text: str) -> dict[str, Any]:
        """Execute one `pybot` turn with pre-turn FTS5 recall, rule-out enforcement, and post-turn WAL commit."""
        _, new_ruled_out = sw_core._pybot_parse_ruled_out_and_active_query(text, conversational=True)
        now = time.time()
        memory_snapshot = copy.deepcopy(self.memory)
        try:
            if new_ruled_out:
                cur_ro = list(self.memory.get("symwal_ruled_out") or [])
                for ro in sorted(new_ruled_out):
                    if len(ro) >= 3 and ro not in cur_ro:
                        cur_ro.insert(0, ro)
                self.memory["symwal_ruled_out"] = cur_ro[:32]

            recalled = self.recall_turns(text, limit=3)
            if recalled:
                self.memory["symwal_long_horizon_recall"] = recalled
            else:
                self.memory.pop("symwal_long_horizon_recall", None)

            pre_turns = self.memory.get("turns")
            turns_before_len = len(pre_turns) if isinstance(pre_turns, list) else 0
            result = bot_turn_fn(text, self.memory)
            active_ro = [str(x).lower() for x in (self.memory.get("symwal_ruled_out") or []) if len(str(x)) >= 3]
            reply_txt = str(result.get("reply") or "")
            orig_reply = reply_txt
            candidates = list(result.get("candidates") or [])
            # Guard against PyBot's `arbiter` re-recommending an explicitly ruled-out item when a clean candidate exists
            if active_ro and reply_txt and candidates and result.get("module") != "ruled_out":
                low_rep = reply_txt.lower()
                if any(re.search(rf"\b{re.escape(ro)}\b", low_rep) for ro in active_ro):
                    for cand in candidates:
                        c_rep = str(cand.get("reply") or "")
                        if c_rep and not any(re.search(rf"\b{re.escape(ro)}\b", c_rep.lower()) for ro in active_ro):
                            new_mod = cand.get("module", result.get("module"))
                            result = {
                                **result,
                                "reply": c_rep,
                                "module": new_mod,
                                "symwal_filtered_ruleout": True,
                            }
                            reply_txt = c_rep
                            turns_list = self.memory.get("turns")
                            if (
                                isinstance(turns_list, list)
                                and len(turns_list) > turns_before_len
                                and isinstance(turns_list[-1], dict)
                                and turns_list[-1].get("bot") == orig_reply
                            ):
                                turns_list[-1]["bot"] = c_rep
                                if new_mod is not None:
                                    turns_list[-1]["module"] = str(new_mod)
                            if "last_answer" in self.memory and self.memory["last_answer"] is not None:
                                if isinstance(self.memory["last_answer"], dict):
                                    for ans_k in ("reply", "text", "bot"):
                                        if self.memory["last_answer"].get(ans_k) == orig_reply:
                                            self.memory["last_answer"][ans_k] = c_rep
                                elif self.memory["last_answer"] == orig_reply:
                                    self.memory["last_answer"] = c_rep
                            break

            self._checkpoint_after_turn(
                text,
                reply_txt,
                str(result.get("module") or "unknown"),
                now,
                new_ruled_out=new_ruled_out,
                memory_snapshot=memory_snapshot,
            )
            return result
        except BaseException:
            self.memory.clear()
            self.memory.update(memory_snapshot)
            raise

    def _checkpoint_after_turn(
        self,
        user_text: str,
        bot_reply: str,
        module_name: str,
        ts: float,
        new_ruled_out: set[str] | None = None,
        memory_snapshot: dict[str, Any] | None = None,
    ) -> None:
        reloaded_updates: dict[str, Any] = {}
        reloaded_deletes: list[str] = []
        with self._db(immediate=True) as conn:
            if new_ruled_out:
                for ro in sorted(new_ruled_out):
                    if len(ro) >= 3:
                        conn.execute(
                            "INSERT OR REPLACE INTO ruled_out(term, source_text, created_at) VALUES (?, ?, ?)",
                            (ro, user_text[:240], ts),
                        )
            cur_cnt_row = conn.execute("SELECT COUNT(*) FROM turns").fetchone()
            turn_idx = int(cur_cnt_row[0]) if cur_cnt_row else 0
            if self._fts5_enabled:
                fts_cnt_row = conn.execute("SELECT COUNT(*) FROM turns_fts").fetchone()
                if fts_cnt_row is not None and int(fts_cnt_row[0]) < turn_idx:
                    self._backfill_turns_fts(conn)
            cur = conn.execute(
                "INSERT INTO turns(turn_idx, user_text, bot_reply, module, created_at) VALUES (?, ?, ?, ?, ?)",
                (turn_idx, user_text, bot_reply, module_name, ts),
            )
            rowid = cur.lastrowid
            if self._fts5_enabled:
                conn.execute(
                    "INSERT INTO turns_fts(rowid, user_text, bot_reply, module) VALUES (?, ?, ?, ?)",
                    (rowid, user_text, bot_reply, module_name),
                )

            committed_state: dict[str, Any] = {}
            ph_k = ",".join("?" for _ in _PERSISTED_DICT_KEYS)
            for ck, raw_j in conn.execute(
                f"SELECT key, json_val FROM session_state WHERE key IN ({ph_k})",
                _PERSISTED_DICT_KEYS,
            ).fetchall():
                with contextlib.suppress(json.JSONDecodeError, TypeError, ValueError):
                    committed_state[str(ck)] = json.loads(raw_j)

            pre_snap = memory_snapshot if memory_snapshot is not None else {}
            for k in _PERSISTED_DICT_KEYS:
                b_val = pre_snap[k] if (k in pre_snap and pre_snap[k] is not None) else _MISSING
                l_val = self.memory[k] if (k in self.memory and self.memory[k] is not None) else _MISSING
                c_val = committed_state[k] if (k in committed_state and committed_state[k] is not None) else _MISSING

                merged_val = _three_way_merge(b_val, l_val, c_val)
                if merged_val is _MISSING:
                    if c_val is not _MISSING or not _values_equal(l_val, b_val):
                        conn.execute("DELETE FROM session_state WHERE key = ?", (k,))
                    if l_val is not _MISSING:
                        reloaded_deletes.append(k)
                else:
                    if not _values_equal(merged_val, c_val):
                        conn.execute(
                            "INSERT OR REPLACE INTO session_state(key, json_val, updated_at) VALUES (?, ?, ?)",
                            (k, json.dumps(_json_safe(merged_val)), ts),
                        )
                    if not _values_equal(merged_val, l_val):
                        reloaded_updates[k] = merged_val

            for item in list(self.memory.get("facts_log") or []):
                if isinstance(item, dict) and item.get("key"):
                    raw_turn = item.get("turn")
                    if raw_turn is None or raw_turn == "" or isinstance(raw_turn, bool):
                        eff_turn = turn_idx
                    else:
                        try:
                            eff_turn = int(raw_turn)
                        except (TypeError, ValueError, OverflowError):
                            eff_turn = turn_idx
                    conn.execute(
                        """
                        INSERT INTO facts(fact_key, fact_value, source_text, turn_idx, updated_at)
                        VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(fact_key, fact_value) DO NOTHING
                        """,
                        (
                            str(item["key"]),
                            json.dumps(_json_safe(item.get("value"))),
                            str(item.get("text") or user_text)[:240],
                            eff_turn,
                            ts,
                        ),
                    )
        for rk, rv in reloaded_updates.items():
            self.memory[rk] = rv
        for dk in reloaded_deletes:
            self.memory.pop(dk, None)
        # Keep in-RAM `turns` bounded while full history lives in SQLite + FTS5
        if isinstance(self.memory.get("turns"), list) and len(self.memory["turns"]) > self.max_recent_turns:
            self.memory["turns"] = self.memory["turns"][-self.max_recent_turns :]

    def record_attempt(self, target: str, outcome: str, note: str = "") -> list[str]:
        """Persist an execution/repair attempt into SQLite `attempt_not_this` (`bot/memory/not_this.py` bridge)."""
        now = time.time()
        with self._db() as conn:
            conn.execute(
                "INSERT INTO attempt_not_this(target, outcome, note, created_at) VALUES (?, ?, ?, ?)",
                (str(target)[:120], str(outcome)[:48], str(note)[:220], now),
            )
            ph = ",".join("?" for _ in _PASSING_ATTEMPT_OUTCOMES)
            not_this = _format_not_this_rows(
                conn.execute(
                    f"SELECT target, outcome, note FROM attempt_not_this WHERE UPPER(outcome) NOT IN ({ph}) ORDER BY id DESC LIMIT 4",
                    _PASSING_ATTEMPT_OUTCOMES,
                ).fetchall()
            )
        self.memory["symwal_not_this"] = not_this
        return not_this

    def arbitrate_turn_scope(
        self,
        *,
        post_action: str = "",
        dirty_files: list[str] | None = None,
        audit_ok: bool | None = None,
        has_undef: bool = False,
        explore_calls: int = 0,
    ) -> dict[str, Any]:
        """PyBot 3-phase `observe -> propose -> arbiter.choose` turn-scope controller backed by SQLite WAL."""
        now = time.time()
        with self._db(immediate=True) as conn:
            st_row = conn.execute("SELECT json_val FROM session_state WHERE key='hud_started_at'").fetchone()
            started_at: float | None = None
            if st_row:
                with contextlib.suppress(ValueError, TypeError):
                    started_at = float(json.loads(st_row[0]))
            if started_at is None:
                started_at = now
                conn.execute(
                    "INSERT OR REPLACE INTO session_state(key, json_val, updated_at) VALUES ('hud_started_at', ?, ?)",
                    (json.dumps(started_at), now),
                )
            seq_row = conn.execute("SELECT json_val FROM session_state WHERE key='hud_turn_seq'").fetchone()
            prev_seq = 0
            if seq_row:
                with contextlib.suppress(ValueError, TypeError):
                    prev_seq = int(json.loads(seq_row[0]))
            seq = prev_seq + 1
            conn.execute(
                "INSERT OR REPLACE INTO session_state(key, json_val, updated_at) VALUES ('hud_turn_seq', ?, ?)",
                (json.dumps(seq), now),
            )
            ph = ",".join("?" for _ in _PASSING_ATTEMPT_OUTCOMES)
            not_this = _format_not_this_rows(
                conn.execute(
                    f"SELECT target, outcome, note FROM attempt_not_this WHERE UPPER(outcome) NOT IN ({ph}) ORDER BY id DESC LIMIT 3",
                    _PASSING_ATTEMPT_OUTCOMES,
                ).fetchall()
            )
        el_s = round(max(0.0, now - started_at), 1)
        d_files = list(dirty_files or [])
        candidates: list[tuple[int, str, str]] = []
        if audit_ok is True:
            candidates.append((95, "PHASE_4_SUBMIT_NOW", "Patch verified READY_TO_SUBMIT: finish immediately."))
        elif post_action in ("replace_span", "write_file", "edit_file"):
            if has_undef:
                candidates.append((92, "PHASE_3_FIX_MISSING_IMPORT", "Edit wrote an undefined symbol! Fix missing import/attribute first, then run audit."))
            else:
                candidates.append((90, "PHASE_3_MANDATORY_AUDIT", "EDIT_APPLIED_MUST_RUN_AUDIT_NEXT: Edit applied — run audit/verification next BEFORE submitting!"))
        elif audit_ok is False:
            sfx = f" Ruled-out prior attempts (do not repeat): {not_this}." if not_this else ""
            candidates.append((85, "PHASE_3_REPAIR_DEFECT", f"Audit found a defect: fix reported failure via edit_file or replace_span, then re-run audit.{sfx}"))
        elif not d_files and explore_calls >= 4:
            candidates.append((75, "PHASE_2_EDIT_NOW", f"Turn {seq} ({explore_calls} explore calls, 0 edits): apply surgical source edit NOW!"))
        elif d_files and post_action in ("peek", "grep", "init", "search"):
            candidates.append((72, "PHASE_2_APPLY_REMAINING_EDIT", f"Target spans inspected (prior hunk in {d_files[:3]}): apply remaining edit, then run audit!"))
        elif d_files:
            candidates.append((70, "PHASE_3_AUDIT_PENDING", f"Modified {d_files[:3]}: run audit/verification before submitting."))
        else:
            candidates.append((50, "PHASE_1_LOCATE_AND_EDIT", "PHASE 1: Batch missing reads via peek, apply surgical fix, then run audit!"))
        candidates.sort(key=lambda item: -item[0])
        _, phase_name, scope_instr = candidates[0]
        return {
            "turn_hud": f"sw_call={seq} | elapsed={el_s:.0f}s | phase={phase_name}",
            "arbitrated_phase": phase_name,
            "turn_scope": scope_instr,
            "not_this": not_this,
        }
