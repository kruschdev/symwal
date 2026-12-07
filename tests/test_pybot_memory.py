"""Tests for `PyBotSymWALMemory` persistent SQLite WAL + FTS5 session & rule-out bridge."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from symwal import PyBotSymWALMemory

PYBOT_CHECKOUT = Path(os.environ["PYBOT_REPO_PATH"]) if os.environ.get("PYBOT_REPO_PATH") else None


def test_pybot_memory_persists_across_restarts_recalls_long_horizon_and_filters_ruleouts(tmp_path: Path) -> None:
    store_dir = tmp_path / "hl_store"

    def fake_bot_turn(text: str, memory: dict) -> dict:
        turns = memory.setdefault("turns", [])
        user = memory.setdefault("user", {})
        facts_log = memory.setdefault("facts_log", [])
        if "my name is " in text.lower():
            nm = text.split("my name is ", 1)[1].split()[0].strip(",.")
            user["name"] = nm
            facts_log.append({"key": "name", "value": nm, "turn": len(turns), "text": text})
        if "dinner" in text.lower():
            cands = [
                {"module": "answers", "reply": "Make a quick chicken curry with rice."},
                {"module": "answers", "reply": "Make garlic pasta with olive oil and chilli."},
            ]
            rep = cands[0]["reply"]
        else:
            cands = []
            rep = f"Hello {user.get('name', 'friend')}."
        turns.append({"user": text, "bot": rep, "module": "answers"})
        return {"reply": rep, "module": "answers", "candidates": cands}

    # Session 1: learn user's name, talk about radiator bleeding, and explicitly rule out `curry`
    s1 = PyBotSymWALMemory(session_id="alex-1", store_dir=store_dir, max_recent_turns=4)
    s1.run_turn(fake_bot_turn, "Hi my name is Alex")
    s1.run_turn(fake_bot_turn, "How do I bleed radiators in the attic?")
    for idx in range(5):
        s1.run_turn(fake_bot_turn, f"Filler turn number {idx}")
    s1.run_turn(fake_bot_turn, "not curry, give me dinner ideas")

    # Session 2 (simulating fresh Python process restart on same SQLite WAL store!)
    s2 = PyBotSymWALMemory(session_id="alex-1", store_dir=store_dir, max_recent_turns=4)
    assert s2.memory["user"]["name"] == "Alex"
    assert s2.get_facts()["name"] == ["Alex"]
    assert "curry" in s2.memory["symwal_ruled_out"]

    # Long-horizon FTS5 + PyBot morphological recall (`radiator` matches `radiators` from turn 1, >4 turns ago!)
    recalled = s2.recall_turns("attic radiator")
    assert any("bleed radiators" in r["user"] for r in recalled)

    # Persistent rule-out guard promotes clean candidate (`pasta`) over ruled-out `curry` even after restart!
    dinner_res = s2.run_turn(fake_bot_turn, "what should i cook for dinner")
    assert "curry" not in dinner_res["reply"].lower()
    assert "pasta" in dinner_res["reply"].lower()
    assert dinner_res.get("symwal_filtered_ruleout") is True

    # OPT-02: Non-positive `limit` & special FTS5 quotes never crash, and existing fact `id` stays 1 across turns!
    assert len(s2.recall_turns('attic "radiator"* OR (broken', limit=0)) >= 1
    with s2._db() as conn:
        fact_ids = [r[0] for r in conn.execute("SELECT id FROM facts WHERE fact_key='name'").fetchall()]
    assert fact_ids == [1]

    # ARCH-SW-189: SQLite attempt_not_this + 3-phase turn-scope arbiter survive restart
    s2.record_attempt("bot/modules/answers.py", "ACTION_REQUIRED", "Missing repeat import")
    s3 = PyBotSymWALMemory(session_id="alex-1", store_dir=store_dir, max_recent_turns=4)
    assert any("Missing repeat import" in x for x in s3.memory.get("symwal_not_this", []))
    arb_edit = s3.arbitrate_turn_scope(post_action="replace_span", dirty_files=["bot/modules/answers.py"])
    assert arb_edit["arbitrated_phase"] == "PHASE_3_MANDATORY_AUDIT"
    assert "EDIT_APPLIED_MUST_RUN_AUDIT_NEXT" in arb_edit["turn_scope"]
    arb_fail = s3.arbitrate_turn_scope(post_action="audit", audit_ok=False)
    assert arb_fail["arbitrated_phase"] == "PHASE_3_REPAIR_DEFECT"
    assert "Missing repeat import" in arb_fail["turn_scope"]
    assert "ACTION_REQUIRED" in arb_fail["turn_scope"]

    # BUG-07 & OPT-09: Passing outcomes excluded from not_this, empty note still formats [outcome], and malformed session_state survives
    for ok_outcome in ("PASS", "CLEAN_PASS", "CLEAN_READ_ONLY", "OK"):
        res_nt = s3.record_attempt("bot/modules/clean.py", ok_outcome, "Clean run")
        assert not any("clean.py" in entry for entry in res_nt)
    res_empty = s3.record_attempt("bot/modules/empty_note.py", "SYNTAX_ERROR", "")
    assert any(entry == "bot/modules/empty_note.py[SYNTAX_ERROR]" for entry in res_empty)
    with s3._db() as conn:
        conn.execute("INSERT OR REPLACE INTO session_state(key, json_val, updated_at) VALUES ('hud_started_at', 'null', 0.0)")
        conn.execute("INSERT OR REPLACE INTO session_state(key, json_val, updated_at) VALUES ('hud_turn_seq', '\"bad\"', 0.0)")
    arb_recovered = s3.arbitrate_turn_scope(post_action="init")
    assert "sw_call=1" in arb_recovered["turn_hud"]


def test_pybot_memory_audit_regressions(tmp_path: Path) -> None:
    store_dir = tmp_path / "hl_pybot_reg"
    s1 = PyBotSymWALMemory(session_id="reg-1", store_dir=store_dir)

    # 1. Cleared session_state keys do not resurrect across restart; `"turn": None` / `"n/a"` / `True` in facts_log succeed
    def set_topic_and_fact(text: str, memory: dict) -> dict:
        memory["topic"] = "plumbing"
        memory["facts_log"] = [
            {"key": "city", "value": "Portland", "turn": None, "text": text},
            {"key": "pet", "value": "cat", "turn": "n/a", "text": text},
            {"key": "drink", "value": "tea", "turn": True, "text": text},
        ]
        return {"reply": "Noted plumbing in Portland.", "module": "answers", "candidates": []}

    s1.run_turn(set_topic_and_fact, "Remember Portland zebra_anchor")
    facts = s1.get_facts()
    assert facts["city"] == ["Portland"]
    assert facts["pet"] == ["cat"]
    assert facts["drink"] == ["tea"]

    def clear_topic(text: str, memory: dict) -> dict:
        memory.pop("topic", None)
        return {"reply": "Cleared topic.", "module": "answers", "candidates": []}

    s1.run_turn(clear_topic, "clear topic now")
    s2 = PyBotSymWALMemory(session_id="reg-1", store_dir=store_dir)
    assert "topic" not in s2.memory

    # 2. Stale `symwal_long_horizon_recall` is popped when a subsequent turn has zero matches
    def inspect_recall(text: str, memory: dict) -> dict:
        return {
            "reply": "ok",
            "module": "answers",
            "candidates": [],
            "saw_recall": "symwal_long_horizon_recall" in memory,
        }

    r_hit = s2.run_turn(inspect_recall, "zebra_anchor")
    assert r_hit["saw_recall"] is True
    r_miss = s2.run_turn(inspect_recall, "qqqq_nomatch_zzzz")
    assert r_miss["saw_recall"] is False
    assert "symwal_long_horizon_recall" not in s2.memory

    # 3. Late-alphabet root tokens are prioritized ahead of morphological expansions before the 12-token cap
    long_q = "alpha baking bakingly baked bakers bakeries calling called caller zebra_anchor"
    recalled = s2.recall_turns(long_q)
    assert any("zebra_anchor" in r["user"] for r in recalled)

    # 4. Failed bot_turn_fn atomically restores in-RAM memory (preserving dict identity) and skips WAL commit
    s2.memory["user"] = {"name": "Taylor"}
    s2.memory["symwal_ruled_out"] = ["anchovies"]
    mem_ref = s2.memory
    with s2._db() as conn:
        turns_before = conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0]

    def failing_turn(text: str, memory: dict) -> dict:
        memory["user"]["name"] = "Corrupted"
        memory["partial_key"] = "should_rollback"
        raise RuntimeError("boom during bot turn")

    try:
        s2.run_turn(failing_turn, "not shellfish, remind me about zebra_anchor")
    except RuntimeError as exc:
        assert "boom during bot turn" in str(exc)
    else:
        raise AssertionError("Expected RuntimeError from failing_turn")

    assert s2.memory is mem_ref
    assert s2.memory["user"] == {"name": "Taylor"}
    assert s2.memory["symwal_ruled_out"] == ["anchovies"]
    assert "partial_key" not in s2.memory
    assert "symwal_long_horizon_recall" not in s2.memory
    with s2._db() as conn:
        turns_after = conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0]
    assert turns_after == turns_before


def test_live_pybot_turn_integration_if_cloned(tmp_path: Path) -> None:
    if PYBOT_CHECKOUT is None or not (PYBOT_CHECKOUT / "bot" / "runtime.py").is_file():
        return
    if str(PYBOT_CHECKOUT) not in sys.path:
        sys.path.insert(0, str(PYBOT_CHECKOUT))
    from bot.runtime import turn as pybot_turn  # type: ignore[import-not-found]

    store_dir = tmp_path / "live_pybot_store"
    s1 = PyBotSymWALMemory(session_id="live-user", store_dir=store_dir)
    r1 = s1.run_turn(pybot_turn, "hi my name is Sam and i live in Leeds and i am allergic to peanuts")
    assert r1["reply"]

    # Fresh instance reloads Sam's profile & peanut allergy from SQLite WAL!
    s2 = PyBotSymWALMemory(session_id="live-user", store_dir=store_dir)
    assert s2.memory["user"]["name"] == "Sam"
    assert "Leeds" in s2.memory["user"].get("places", [])
    assert "peanuts" in s2.memory["user"].get("allergies", [])
    r2 = s2.run_turn(pybot_turn, "what is my name?")
    assert "Sam" in r2["reply"]
