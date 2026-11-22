"""Spend forecast for the measured live runs, made before the first paid call.

The stable prefix (tools plus the cached system block) is counted with the free token-counting endpoint for
each model on the real request shape. The rest of each call is a stated, deliberately high assumption:
three API calls per user turn, 4,000 uncached input tokens and 1,000 output tokens per call (thinking
included), and a cache write of the prefix on the first call of every conversation. The run stops if the
forecast for three repeats on both models is above €8 (spec G01, step 10), or one run is above the run cap.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from . import costcap
from .agent import Agent
from .approval import ActionStore
from .data import FIXTURE_MARTS, Marts, make_scope
from .memory import SessionMemory
from .regression import load_conversations
from .tools import ToolContext

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("claude-sonnet-5-5", "claude-haiku-5-5")
REPEATS = 3
CALLS_PER_TURN = 3
UNCACHED_IN = 4000
OUT = 1000
STOP_ABOVE_EUR = 8.0


def forecast(write: bool = True) -> dict:
    client = costcap.anthropic_client()
    convs = load_conversations()
    turns = sum(len(c["turns"]) for c in convs)
    calls = turns * CALLS_PER_TURN
    m = Marts(FIXTURE_MARTS)
    out: dict = {"assumptions": {"conversations": len(convs), "user_turns_per_run": turns, "calls_per_turn": CALLS_PER_TURN, "uncached_input_per_call": UNCACHED_IN, "output_per_call": OUT, "repeats": REPEATS}, "models": {}}
    try:
        ctx = ToolContext(make_scope("householder", "S01", m), m, SessionMemory("forecast", ROOT / "runs" / "forecast"), ActionStore(ROOT / "runs" / "forecast"))
        for model in MODELS:
            agent = Agent(client, model, ctx, None, "forecast")
            kw = agent.request_kwargs()
            kw["system"] = kw["system"][:1]
            prefix = costcap.count_tokens(client, model=model, system=kw["system"], tools=kw["tools"], tool_choice=kw["tool_choice"], messages=[{"role": "user", "content": "hi"}])
            p = costcap.model_prices(model)
            per_run_usd = (
                len(convs) * prefix * p["cache_write_5m"]
                + (calls - len(convs)) * prefix * p["cache_read"]
                + calls * UNCACHED_IN * p["in"]
                + calls * OUT * p["out"]
            ) / 1_000_000
            per_run = per_run_usd * costcap.usd_to_eur()
            out["models"][model] = {"prefix_tokens": prefix, "calls_per_run": calls, "per_run_eur": round(per_run, 4), "three_runs_eur": round(per_run * REPEATS, 4)}
    finally:
        m.close()
    out["total_eur"] = round(sum(v["three_runs_eur"] for v in out["models"].values()), 4)
    out["stop_above_eur"] = STOP_ABOVE_EUR
    out["run_cap_eur"] = float(os.environ.get("RUN_COST_CAP_EUR", "2"))
    out["within_limits"] = out["total_eur"] <= STOP_ABOVE_EUR and all(v["per_run_eur"] <= out["run_cap_eur"] for v in out["models"].values())
    if write:
        (ROOT / "results").mkdir(exist_ok=True)
        (ROOT / "results" / "forecast.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    return out
