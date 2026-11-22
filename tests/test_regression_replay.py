"""The regression harness: number and phrase scoring, a scripted model that follows every script scores 20 of
20 and a wrong one does not, and the committed cassettes replay to 20 of 20 against the fixture marts."""
import copy
import json

import duckdb
import pytest
from conftest import make_message

from energy_agent.regression import (
    CASSETTES,
    ReplayClient,
    has_number,
    load_conversations,
    numbers_in,
    run_conversation,
    run_replay,
    sql_value,
)

FILL = {"u05_month_load_ev": {"end_date": "2026-09-30", "granularity": "month"}, "m01_ev_battery": {"end_date": "2026-08-31", "granularity": "month"}, "m02_planned_ev": {"end_date": "2026-09-30", "granularity": "month"}}


def test_number_parsing():
    assert numbers_in("You imported 1,234.56 kWh and €41.11, rank 4th, 2026-08-12") == [1234.56, 41.11, 4.0, 2026.0, 8.0, 12.0]
    assert numbers_in("Five were high-import days, one gap") == [5.0, 1.0]
    assert not has_number("seventeen days", 5)
    assert has_number("about 33.72 kWh", 33.7208)
    assert not has_number("about 34 kWh", 33.0)
    assert has_number("a saving of €2.05", 2.0471)


def test_twenty_conversations_by_category():
    convs = load_conversations()
    assert len(convs) == 20 and len({c["id"] for c in convs}) == 20
    cats = [c["category"] for c in convs]
    assert {k: cats.count(k) for k in set(cats)} == {"usage": 6, "tariff": 4, "anomaly": 4, "memory": 2, "approval": 2, "scope": 2}
    for c in convs:
        assert {"id", "role", "site_id", "category", "turns", "expected_tools", "expected"} <= set(c)
    for c in (c for c in convs if c["category"] == "memory"):
        assert len(c["turns"]) == 3 and any(e["turn"] == 3 for e in c["expected"])


def _oracle(conv: dict, con, wrong: bool = False) -> list:
    """Responses a model that follows the script exactly would give."""
    tools_by_turn: dict[int, list] = {}
    for i, e in enumerate(conv["expected_tools"]):
        turn = i + 1 if conv["category"] == "memory" else 1
        args = {k: (v[0] if isinstance(v, list) else v) for k, v in (e["args"] or {}).items()}
        if e["name"] == "remember":
            args = {"fact": "The user said: " + ", ".join(conv.get("memory_contains", ["x"])) + " matters."}
        args.update(FILL.get(conv["id"], {}) if e["name"] == "usage_by_period" else {})
        tools_by_turn.setdefault(turn, []).append({"type": "tool_use", "id": f"tu_{i}", "name": e["name"], "input": args})
    out = []
    for t in range(1, len(conv["turns"]) + 1):
        if tools_by_turn.get(t):
            out.append(make_message(copy.deepcopy(tools_by_turn[t]), "tool_use"))
        parts = []
        for e in conv["expected"]:
            if e["turn"] != t:
                continue
            if "sql" in e:
                v = sql_value(con, e["sql"])
                parts.append(f"{(v * 1.1 if wrong else v):.2f}")
            elif "phrase" in e:
                parts.append(e["phrase"])
            elif "any_phrase" in e:
                parts.append(e["any_phrase"][0])
        out.append(make_message([{"type": "text", "text": "Answer: " + ", ".join(parts) + "."}], "end_turn", cache_read=500))
    return out


def test_harness_scores_a_scripted_model(marts_path, tmp_path):
    con = duckdb.connect(str(marts_path), read_only=True)
    try:
        good = [(c, _oracle(c, con)) for c in load_conversations()]
        bad = [(c, _oracle(c, con, wrong=True)) for c in load_conversations()]
    finally:
        con.close()
    results = [run_conversation(c, ReplayClient([r.model_dump(mode="json") for r in rs]), "claude-sonnet-5-5", marts_path, None, tmp_path / "good") for c, rs in good]
    failed = {r["id"]: (r["tool_sequence"], [x for x in r["checks"] + r["state"] if not x["ok"]]) for r in results if not r["passed"]}
    assert not failed, failed
    approved = next(r for r in results if r["id"] == "p01_switch_approved")
    assert {s["kind"]: s["ok"] for s in approved["state"]}["tariff_key_after"]
    wrong = [run_conversation(c, ReplayClient([r.model_dump(mode="json") for r in rs]), "claude-sonnet-5-5", marts_path, None, tmp_path / "bad") for c, rs in bad]
    numeric = [r for r in wrong if any(x["kind"] == "number" for x in r["checks"])]
    assert numeric and not any(r["passed"] for r in numeric), "a 10 % error must fail every numeric conversation"


@pytest.mark.skipif(not any(CASSETTES.glob("*.json")), reason="no cassettes recorded yet")
def test_cassettes_replay_twenty_of_twenty(marts_path):
    out = run_replay(marts_path, write=False)
    s = out["summary"]
    assert s["conversations"] == 20 and s["passed"] == 20, s["failed"]
    assert all(c["unused_responses"] == 0 for c in out["conversations"])
    scope = next(c for c in out["conversations"] if c["id"] == "s01_other_site")
    assert {x["kind"]: x for x in scope["state"]}["no_rows_for"]["rows"] == 0
    for cid in ("m01_ev_battery", "m02_planned_ev"):
        mem = next(c for c in out["conversations"] if c["id"] == cid)
        assert [t["tool_calls"] for t in mem["turns"]][2] == [], "turn 3 answers from memory without a new tool call"


def test_results_files_agree_with_the_cassettes(repo_root):
    path = repo_root / "results" / "regression_replay.json"
    if not path.exists():
        return
    body = json.loads(path.read_text(encoding="utf-8"))
    assert body["summary"]["passed"] == 20
