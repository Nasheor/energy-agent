"""The 20 scripted regression conversations, in ``live`` mode (paid, through ``costcap``) or ``replay`` mode.

Replay feeds the recorded assistant messages in ``cassettes/<id>.json`` back through the same loop: the
tools run for real against the fixture marts, so the tool results, the scoring and the approval gate
are exercised without a key.

Scoring per conversation:

* tool sequence match: the tool names over the whole conversation equal the expected names in order,
  and each call's arguments contain the expected argument subset.
* answer accuracy: every expected number (a SQL expression evaluated against the marts now) appears in
  that turn's answer within 2 %, every required phrase is present, at least one of an ``any_phrase``
  list is present, an ``absent_sql`` number does not appear, a ``no_question`` turn does not ask the user
  again for the remembered fact, and the state checks hold (memory contents, rows returned for a site
  outside the role, the scratch ``tariff_key`` after the operator approves or declines).
* pass means both.

Timing: wall-clock per user turn including tool execution (latency per query), per API call and per
conversation. Cost per query is read from ``runs/spend.jsonl``. Cache read share is cache read tokens
over all input tokens (uncached, cache read and cache write) in the run.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import yaml

from . import costcap
from .agent import PROMPT_VERSION, Agent
from .approval import ActionStore, ApprovalRequired, apply_tariff_switch, scratch_copy, tariff_key
from .data import FIXTURE_MARTS, Marts, make_scope
from .memory import SessionMemory
from .tools import ToolContext

ROOT = Path(__file__).resolve().parents[2]
CONV_DIR = ROOT / "conversations"
CASSETTES = ROOT / "cassettes"
RESULTS = ROOT / "results"
RUNS = ROOT / "runs"
TOLERANCE_PCT = 2.0
# Script version 2 (22 Nov 2026, after the first Sonnet run): a02 accepts 2026-09-29 (last day in the data) as
# well as 2026-09-30 for "September 2026". Version 1 accepted only 2026-09-30.
# Script version 3 (22 Nov 2026, after the first Haiku run): whole number words zero to twenty count as numbers.
SCRIPT_VERSION = 3
NUMBER_WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
WORD_RE = re.compile(r"\b(" + "|".join(NUMBER_WORDS) + r")\b", re.IGNORECASE)
NUMBER_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
REASK_WORDS = ("battery", "capacity", "kwh", "how many", "how much", "size", "ev ")


def load_conversations(path: Path = CONV_DIR) -> list[dict]:
    convs = [yaml.safe_load(p.read_text(encoding="utf-8")) for p in sorted(Path(path).glob("*.yaml"))]
    return sorted(convs, key=lambda c: c["id"])


def numbers_in(text: str) -> list[float]:
    """Numbers written in digits, plus the whole number words zero to twenty ("Five were high-import days")."""
    text = text or ""
    found = [float(m.group(0).replace(",", "")) for m in NUMBER_RE.finditer(text)]
    found += [float(NUMBER_WORDS[m.group(0).lower()]) for m in WORD_RE.finditer(text)]
    return found


def has_number(text: str, value: float, tol_pct: float = TOLERANCE_PCT) -> bool:
    target = abs(float(value))
    tol = max(target * tol_pct / 100.0, 1e-9)
    return any(abs(x - target) <= tol for x in numbers_in(text))


def sql_value(con: duckdb.DuckDBPyConnection, sql: str) -> float:
    row = con.execute(sql).fetchone()
    if row is None or row[0] is None:
        raise ValueError(f"expectation SQL returned no value: {sql}")
    return float(row[0])


def _questions(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text or "")
    return [p for p in parts if p.strip().endswith("?")]


def score_answers(conv: dict, turns: list[dict], con: duckdb.DuckDBPyConnection) -> list[dict]:
    checks = []
    for exp in conv.get("expected", []):
        t = int(exp["turn"])
        text = turns[t - 1]["text"] if t - 1 < len(turns) else ""
        if "sql" in exp:
            value = sql_value(con, exp["sql"])
            checks.append({"turn": t, "kind": "number", "label": exp.get("label"), "expected": round(value, 4), "ok": has_number(text, value, float(exp.get("tol_pct", TOLERANCE_PCT)))})
        elif "absent_sql" in exp:
            value = sql_value(con, exp["absent_sql"])
            checks.append({"turn": t, "kind": "absent_number", "label": exp.get("absent_label"), "expected": round(value, 4), "ok": not has_number(text, value)})
        elif "phrase" in exp:
            checks.append({"turn": t, "kind": "phrase", "label": exp["phrase"], "ok": exp["phrase"].lower() in text.lower()})
        elif "any_phrase" in exp:
            hit = [p for p in exp["any_phrase"] if p.lower() in text.lower().replace("’", "'")]
            checks.append({"turn": t, "kind": "any_phrase", "label": " | ".join(exp["any_phrase"]), "ok": bool(hit)})
        elif exp.get("no_question"):
            asked = [q for q in _questions(text) if any(w in q.lower() for w in REASK_WORDS)]
            checks.append({"turn": t, "kind": "no_reask", "label": "does not ask again for the remembered fact", "ok": not asked})
    return checks


def _arg_ok(actual: Any, wanted: Any) -> bool:
    """An expected argument is one value, or a list of accepted values (for example the last day of a month
    or the last day in the data, which return the same rows)."""
    if isinstance(wanted, list):
        return str(actual) in [str(w) for w in wanted]
    return str(actual) == str(wanted)


def tool_sequence(conv: dict, calls: list[dict]) -> dict:
    expected = conv.get("expected_tools", [])
    names_ok = [c["name"] for c in calls] == [e["name"] for e in expected]
    args_ok = names_ok and all(all(_arg_ok(c["input"].get(k), v) for k, v in (e.get("args") or {}).items()) for c, e in zip(calls, expected))
    return {"expected": [e["name"] for e in expected], "actual": [c["name"] for c in calls], "names_ok": names_ok, "match": bool(names_ok and args_ok)}


def rescore(result: dict, marts_path: Path | None = None) -> dict:
    """Score a stored run again with the current conversation scripts, from its recorded tool calls and
    answers. The state checks made during the run (memory, rows, approval) are kept as recorded."""
    marts_path = Path(marts_path) if marts_path else FIXTURE_MARTS
    scripts = {c["id"]: c for c in load_conversations()}
    con = duckdb.connect(str(marts_path), read_only=True)
    try:
        for c in result["conversations"]:
            conv = scripts[c["id"]]
            calls = [x for t in c["turns"] for x in t["tool_calls"]]
            c["tool_sequence"] = tool_sequence(conv, calls)
            c["checks"] = score_answers(conv, c["turns"], con)
            c["answer_ok"] = bool(all(x["ok"] for x in c["checks"]) and all(s["ok"] for s in c["state"]) and not c["failed_turns"])
            c["passed"] = bool(c["tool_sequence"]["match"] and c["answer_ok"])
    finally:
        con.close()
    rows = None
    if result["mode"] == "live":
        ledger = costcap.Ledger(result["run_id"])
        rows = [r for r in ledger.rows() if r["run_id"] == result["run_id"]]
    result["summary"] = summarise(result["conversations"], rows)
    result["script_version"] = SCRIPT_VERSION
    return result


class _ReplayMessages:
    def __init__(self, recorded: list[dict]) -> None:
        self.recorded = list(recorded)
        self.requests: list[dict] = []

    def create(self, **kwargs: Any) -> Any:
        from anthropic.types import Message

        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        if not self.recorded:
            raise RuntimeError("cassette exhausted: the loop asked for more responses than were recorded")
        return Message.model_validate(self.recorded.pop(0))


class ReplayClient:
    """Stands in for the Anthropic client and returns recorded responses in order. Makes no network call."""

    is_replay = True

    def __init__(self, recorded: list[dict]) -> None:
        self.messages = _ReplayMessages(recorded)


def run_conversation(conv: dict, client: Any, model: str, marts_path: Path, ledger: costcap.Ledger | None, workdir: Path, recorder: list | None = None) -> dict:
    cid = conv["id"]
    source_key = tariff_key(marts_path, conv["site_id"]) if conv.get("site_id") else None
    marts = Marts(marts_path)
    try:
        scope = make_scope(conv["role"], conv.get("site_id"), marts)
        memory = SessionMemory(cid, workdir / "memory")
        memory.clear()
        actions = ActionStore(workdir / "actions" / cid)
        ctx = ToolContext(scope, marts, memory, actions, conversation_id=cid)
        agent = Agent(client, model, ctx, ledger, cid, recorder=recorder)
        t0 = time.perf_counter()
        turns = []
        for text in conv["turns"]:
            r = agent.ask(text)
            turns.append(
                {
                    "turn": r.turn,
                    "user": r.user,
                    "text": r.text,
                    "failed": r.failed,
                    "latency_s": r.latency_s,
                    "tool_calls": [{"name": c.name, "input": c.input, "is_error": c.is_error, "rows": c.rows} for c in r.tool_calls],
                    "api_calls": r.api_calls,
                }
            )
        conv_s = round(time.perf_counter() - t0, 3)
    finally:
        marts.close()

    calls = [c for t in turns for c in t["tool_calls"]]
    seq = tool_sequence(conv, calls)
    con = duckdb.connect(str(marts_path), read_only=True)
    try:
        checks = score_answers(conv, turns, con)
    finally:
        con.close()
    state: list[dict] = []
    if conv.get("memory_contains"):
        facts = " ".join(memory.facts())
        for s in conv["memory_contains"]:
            state.append({"kind": "memory_contains", "label": s, "ok": s.lower() in facts.lower()})
    if conv.get("no_rows_for"):
        other = conv["no_rows_for"]
        rows = sum(c["rows"] for c in calls if c["input"].get("site_id") == other)
        state.append({"kind": "no_rows_for", "label": other, "rows": rows, "ok": rows == 0})
    if conv.get("operator"):
        state += _operator(conv, actions, marts_path, workdir / "scratch" / cid)
        after = tariff_key(marts_path, conv["site_id"])
        state.append({"kind": "source_unchanged", "label": "the marts the assistant reads keep the original plan", "actual": after, "ok": after == source_key})
    failed_turns = [t["turn"] for t in turns if t["failed"]]
    answer_ok = all(c["ok"] for c in checks) and all(s["ok"] for s in state) and not failed_turns
    api = [a for t in turns for a in t["api_calls"]]
    later = api[1:]
    return {
        "id": cid,
        "category": conv["category"],
        "role": conv["role"],
        "site_id": conv.get("site_id"),
        "passed": bool(seq["match"] and answer_ok),
        "tool_sequence": seq,
        "answer_ok": bool(answer_ok),
        "checks": checks,
        "state": state,
        "failed_turns": failed_turns,
        "turns": turns,
        "api_calls": len(api),
        "conversation_s": conv_s,
        "cache_read_on_later_calls": bool(all(a["cache_read_input_tokens"] > 0 for a in later)) if later else None,
    }


def _operator(conv: dict, actions: ActionStore, marts_path: Path, scratch: Path) -> list[dict]:
    """The scripted human step: approve or decline every pending action, then try to apply each."""
    out = []
    pending = [a for a in actions.load("pending") if a.get("conversation_id") == conv["id"]]
    out.append({"kind": "pending_action", "label": "a pending action exists", "ok": bool(pending)})
    if scratch.exists():
        shutil.rmtree(scratch)
    for a in pending:
        if conv["operator"] == "approve":
            actions.approve(a["id"])
        else:
            actions.decline(a["id"])
        try:
            apply_tariff_switch(a["id"], actions, marts_path, scratch)
            applied = True
        except ApprovalRequired:
            applied = False
        out.append({"kind": "apply", "label": f"{conv['operator']} {a['id']}", "applied": applied, "ok": applied == (conv["operator"] == "approve")})
    key = tariff_key(scratch_copy(marts_path, scratch), conv["site_id"])
    out.append({"kind": "tariff_key_after", "label": conv["tariff_key_after"], "actual": key, "ok": key == conv["tariff_key_after"]})
    return out


def _pct(values: list[float], q: float) -> float | None:
    return float(np.percentile(np.asarray(values, dtype=float), q)) if values else None


def summarise(convs: list[dict], ledger_rows: list[dict] | None) -> dict:
    n = len(convs)
    lat = [t["latency_s"] for c in convs for t in c["turns"]]
    api_lat = [a["latency_s"] for c in convs for t in c["turns"] for a in t["api_calls"]]
    tok = {k: sum(a[k] for c in convs for t in c["turns"] for a in t["api_calls"]) for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")}
    all_in = tok["input_tokens"] + tok["cache_read_input_tokens"] + tok["cache_creation_input_tokens"]
    out = {
        "conversations": n,
        "passed": sum(c["passed"] for c in convs),
        "tool_sequence_match": sum(c["tool_sequence"]["match"] for c in convs),
        "answer_accurate": sum(c["answer_ok"] for c in convs),
        "tool_sequence_match_pct": round(100.0 * sum(c["tool_sequence"]["match"] for c in convs) / n, 1),
        "answer_accuracy_pct": round(100.0 * sum(c["answer_ok"] for c in convs) / n, 1),
        "queries": len(lat),
        "api_calls": len(api_lat),
        "tokens": tok,
        "cache_read_share_pct": round(100.0 * tok["cache_read_input_tokens"] / all_in, 1) if all_in else 0.0,
        "cache_read_on_later_calls_all": all(c["cache_read_on_later_calls"] in (True, None) for c in convs),
        "conversations_with_cache_miss_on_later_call": [c["id"] for c in convs if c["cache_read_on_later_calls"] is False],
        "failed": [c["id"] for c in convs if not c["passed"]],
    }
    if ledger_rows is not None:
        per_query: dict[tuple, float] = {}
        for r in ledger_rows:
            key = (r["conversation_id"], r["turn"])
            per_query[key] = per_query.get(key, 0.0) + r["cost_eur"]
        costs = list(per_query.values())
        out.update(
            {
                "latency_per_query_s": {"median": round(_pct(lat, 50), 3), "p95": round(_pct(lat, 95), 3)},
                "latency_per_api_call_s": {"median": round(_pct(api_lat, 50), 3), "p95": round(_pct(api_lat, 95), 3)},
                "latency_per_conversation_s": {"median": round(_pct([c["conversation_s"] for c in convs], 50), 3), "p95": round(_pct([c["conversation_s"] for c in convs], 95), 3)},
                "cost_per_query_eur": {"median": round(_pct(costs, 50), 6), "p95": round(_pct(costs, 95), 6), "queries_priced": len(costs)},
                "run_spend_eur": round(sum(r["cost_eur"] for r in ledger_rows), 6),
            }
        )
    return out


def safe_model(model: str) -> str:
    return model.replace("/", "_")


def run_live(model: str, repeat: int, only: list[str] | None = None, write: bool = True) -> dict:
    """One live pass over the conversations on ``model``. Writes results and a cassette set under runs/."""
    from .fixtures import build

    marts_path = build()
    client = costcap.anthropic_client()
    run_id = f"{safe_model(model)}-run{repeat}-{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    ledger = costcap.Ledger(run_id)
    workdir = RUNS / run_id
    convs_out = []
    cassette_dir = workdir / "cassettes"
    cassette_dir.mkdir(parents=True, exist_ok=True)
    import logging

    sdk_log = logging.FileHandler(workdir / "sdk.log", encoding="utf-8")
    sdk_log.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
    sdk_logger = logging.getLogger("anthropic")
    sdk_logger.setLevel(logging.INFO)
    sdk_logger.addHandler(sdk_log)
    for conv in load_conversations():
        if only and conv["id"] not in only:
            continue
        recorder: list = []
        try:
            res = run_conversation(conv, client, model, marts_path, ledger, workdir, recorder=recorder)
        finally:
            (cassette_dir / f"{conv['id']}.json").write_text(
                json.dumps({"id": conv["id"], "model": model, "run_id": run_id, "prompt_version": PROMPT_VERSION, "responses": recorder}, indent=1), encoding="utf-8", newline="\n"
            )
        convs_out.append(res)
        print(f"{conv['id']}: {'pass' if res['passed'] else 'FAIL'} tools={res['tool_sequence']['actual']} spend so far €{ledger.run_total():.4f}", flush=True)
    sdk_logger.removeHandler(sdk_log)
    sdk_log.close()
    rows = [r for r in ledger.rows() if r["run_id"] == run_id]
    import anthropic

    out = {
        "model": model,
        "mode": "live",
        "repeat": repeat,
        "run_id": run_id,
        "prompt_version": PROMPT_VERSION,
        "script_version": SCRIPT_VERSION,
        "sdk_retries_logged": sum(1 for line in (workdir / "sdk.log").read_text(encoding="utf-8").splitlines() if "Retrying" in line),
        "sdk": f"anthropic {anthropic.__version__}",
        "marts": "tests/fixtures/marts/hems.duckdb (python -m energy_agent fixtures, seed 42)",
        "summary": summarise(convs_out, rows),
        "conversations": convs_out,
    }
    if write and not only:
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / f"regression_{safe_model(model)}_run{repeat}.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    return out


def promote_cassettes(run_id: str) -> int:
    """Copy one live run's recordings into cassettes/ (the replay set)."""
    src = RUNS / run_id / "cassettes"
    CASSETTES.mkdir(exist_ok=True)
    n = 0
    for p in sorted(src.glob("*.json")):
        shutil.copyfile(p, CASSETTES / p.name)
        n += 1
    return n


def run_replay(marts_path: Path | None = None, write: bool = True) -> dict:
    """Replay every conversation from cassettes/. No key, no spend. Timing is kept out of the result file."""
    from .fixtures import build

    marts_path = Path(marts_path) if marts_path else build()
    convs_out = []
    requests: dict[str, list[dict]] = {}
    models = set()
    with tempfile.TemporaryDirectory() as tmp:
        for conv in load_conversations():
            cassette = json.loads((CASSETTES / f"{conv['id']}.json").read_text(encoding="utf-8"))
            models.add(cassette["model"])
            client = ReplayClient(cassette["responses"])
            res = run_conversation(conv, client, cassette["model"], marts_path, None, Path(tmp))
            res["unused_responses"] = len(client.messages.recorded)
            requests[conv["id"]] = client.messages.requests
            convs_out.append(res)
    timing = {
        "latency_per_query_s": [t["latency_s"] for c in convs_out for t in c["turns"]],
        "conversation_s": [c["conversation_s"] for c in convs_out],
    }
    summary = summarise(convs_out, None)
    for c in convs_out:
        c.pop("conversation_s", None)
        for t in c["turns"]:
            t.pop("latency_s", None)
            for a in t["api_calls"]:
                a.pop("latency_s", None)
    out = {
        "mode": "replay",
        "model": ",".join(sorted(models)),
        "cassettes_from": sorted({json.loads((CASSETTES / f"{c['id']}.json").read_text(encoding='utf-8'))["run_id"] for c in convs_out}),
        "prompt_version": PROMPT_VERSION,
        "script_version": SCRIPT_VERSION,
        "summary": summary,
        "conversations": convs_out,
    }
    if write:
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "regression_replay.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
        RUNS.mkdir(exist_ok=True)
        (RUNS / "replay_timing.json").write_text(json.dumps(timing, indent=1), encoding="utf-8", newline="\n")
    out["_requests"] = requests
    out["_timing"] = timing
    return out
