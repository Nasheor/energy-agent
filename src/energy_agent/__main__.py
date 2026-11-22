"""Command line entry point.

``chat`` is a terminal demo, ``regress`` runs the 20 conversations live or from the cassettes,
``fixtures`` builds the two-site, 60-day fixture marts, ``approve``, ``decline`` and ``apply`` are the
human side of the approval gate, ``forecast`` estimates the live-suite spend from token counts before
any paid run, and ``smoke`` replays all 20 conversations against the fixture marts without a key and
regenerates ``results/`` and the README table (``--live`` adds one live conversation when a key is set).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
MODELS = ("claude-sonnet-5-5", "claude-haiku-5-5")


def cmd_fixtures(force: bool) -> int:
    from .fixtures import build

    t0 = time.perf_counter()
    db = build(force=force)
    print(f"fixture marts at {db} ({time.perf_counter() - t0:.1f} s)")
    return 0


def cmd_chat(site: str | None, role: str, model: str, marts: str | None) -> int:
    from . import costcap
    from .agent import Agent
    from .approval import ActionStore
    from .data import FIXTURE_MARTS, Marts, make_scope
    from .memory import SessionMemory
    from .tools import ToolContext

    path = Path(marts) if marts else FIXTURE_MARTS
    m = Marts(path)
    scope = make_scope(role, site, m)
    session = f"chat-{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    ctx = ToolContext(scope, m, SessionMemory(session), ActionStore(), conversation_id=session)
    agent = Agent(costcap.anthropic_client(), model, ctx, costcap.Ledger(session), session)
    print("You are talking to an automated AI assistant, not a person. Its figures come from synthetic data. Type 'quit' to stop.")
    while True:
        try:
            text = input("> ").strip()
        except EOFError:
            break
        if text.lower() in ("quit", "exit"):
            break
        if not text:
            continue
        r = agent.ask(text)
        for c in r.tool_calls:
            print(f"  [tool] {c.name}({json.dumps(c.input)}) rows={c.rows}{' error' if c.is_error else ''}")
        print(r.text or f"(turn failed: {r.failed})")
    m.close()
    return 0


def cmd_regress(mode: str, model: str, repeat: int, only: str | None) -> int:
    from .regression import run_live, run_replay

    if mode == "replay":
        out = run_replay()
    else:
        out = run_live(model, repeat, only.split(",") if only else None)
    s = out["summary"]
    print(json.dumps({k: s[k] for k in ("passed", "tool_sequence_match_pct", "answer_accuracy_pct", "cache_read_share_pct", "failed")}, indent=1))
    if mode == "live":
        print(f"run spend €{s['run_spend_eur']:.4f}, run id {out['run_id']}")
    return 0


def cmd_decide(action: str, action_id: str) -> int:
    from .approval import ActionStore

    store = ActionStore()
    a = store.approve(action_id) if action == "approve" else store.decline(action_id)
    print(f"{a['id']} {a['status']}: {a['site_id']} to {a['plan_key']}")
    return 0


def cmd_apply(action_id: str, marts: str | None) -> int:
    from .approval import ActionStore, apply_tariff_switch
    from .data import FIXTURE_MARTS

    out = apply_tariff_switch(action_id, ActionStore(), Path(marts) if marts else FIXTURE_MARTS)
    print(json.dumps(out))
    return 0


def cmd_forecast() -> int:
    from .forecast import forecast

    f = forecast()
    print(json.dumps(f, indent=1))
    return 0 if f["total_eur"] <= f["stop_above_eur"] else 3


def smoke(live: bool = False) -> int:
    from .fixtures import build
    from .regression import run_replay
    from .report import build_all

    t0 = time.perf_counter()
    db = build()
    t1 = time.perf_counter()
    out = run_replay(db)
    t2 = time.perf_counter()
    summary = build_all()
    s = out["summary"]
    print(f"replay: {s['passed']} of {s['conversations']} passed, tool sequence {s['tool_sequence_match_pct']} %, answers {s['answer_accuracy_pct']} %")
    if live:
        from . import costcap
        from .regression import run_live

        costcap.load_env()
        import os

        if os.environ.get("ANTHROPIC_API_KEY"):
            lv = run_live(MODELS[0], 0, only=["u01_day_import"], write=False)
            print(f"live check u01_day_import: {'pass' if lv['summary']['passed'] == 1 else 'FAIL'}, spend €{lv['summary']['run_spend_eur']:.4f}")
        else:
            print("live check skipped: no ANTHROPIC_API_KEY")
    ok = s["passed"] == s["conversations"] == 20
    (RESULTS / "smoke.json").write_text(
        json.dumps({"smoke_ok": "yes" if ok else "no", "replay_passed": s["passed"], "conversations": s["conversations"], "rows_in_table": len(summary["rows"])}, indent=1), encoding="utf-8", newline="\n"
    )
    (ROOT / "runs").mkdir(exist_ok=True)
    (ROOT / "runs" / "smoke_timing.json").write_text(json.dumps({"fixtures_s": round(t1 - t0, 2), "replay_s": round(t2 - t1, 2), "total_s": round(time.perf_counter() - t0, 2)}), encoding="utf-8", newline="\n")
    print(f"smoke {'ok' if ok else 'FAILED'} in {time.perf_counter() - t0:.1f} s")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="energy_agent")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("chat", help="terminal demo")
    c.add_argument("--site", default=None)
    c.add_argument("--role", default="householder", choices=["householder", "researcher"])
    c.add_argument("--model", default=MODELS[0], choices=MODELS)
    c.add_argument("--marts", default=None, help="DuckDB file, default the fixture marts")
    r = sub.add_parser("regress", help="run the 20 conversations")
    r.add_argument("--mode", choices=["live", "replay"], default="replay")
    r.add_argument("--model", default=MODELS[0], choices=MODELS)
    r.add_argument("--repeat", type=int, default=1)
    r.add_argument("--only", default=None, help="comma list of conversation ids (live development runs, no result file)")
    f = sub.add_parser("fixtures", help="build the fixture marts")
    f.add_argument("--force", action="store_true")
    for name in ("approve", "decline"):
        a = sub.add_parser(name, help=f"{name} a pending action")
        a.add_argument("action_id")
    ap = sub.add_parser("apply", help="apply an approved tariff switch to the scratch marts")
    ap.add_argument("action_id")
    ap.add_argument("--marts", default=None)
    sub.add_parser("forecast", help="forecast the live-suite spend from token counts")
    pc = sub.add_parser("promote-cassettes", help="copy a live run's recordings into cassettes/")
    pc.add_argument("run_id")
    sub.add_parser("report", help="rebuild results/summary.json, the README table and docs/demo.md")
    rs = sub.add_parser("rescore", help="score a stored results file again with the current scripts")
    rs.add_argument("path")
    s = sub.add_parser("smoke", help="replay all 20 conversations and regenerate results/")
    s.add_argument("--live", action="store_true")
    args = p.parse_args(argv)
    if args.cmd == "fixtures":
        return cmd_fixtures(args.force)
    if args.cmd == "chat":
        return cmd_chat(args.site, args.role, args.model, args.marts)
    if args.cmd == "regress":
        return cmd_regress(args.mode, args.model, args.repeat, args.only)
    if args.cmd in ("approve", "decline"):
        return cmd_decide(args.cmd, args.action_id)
    if args.cmd == "apply":
        return cmd_apply(args.action_id, args.marts)
    if args.cmd == "forecast":
        return cmd_forecast()
    if args.cmd == "promote-cassettes":
        from .regression import promote_cassettes

        print(f"{promote_cassettes(args.run_id)} cassettes copied")
        return 0
    if args.cmd == "rescore":
        from .regression import rescore

        path = Path(args.path)
        body = json.loads(path.read_text(encoding="utf-8"))
        old = {k: body["summary"][k] for k in ("passed", "tool_sequence_match_pct", "answer_accuracy_pct", "failed")}
        old_version = body.get("script_version", 1)
        new = rescore(body)
        if old_version != new["script_version"]:
            new.setdefault("score_history", []).append({"script_version": old_version, **old})
        path.write_text(json.dumps(new, indent=1), encoding="utf-8", newline="\n")
        print(f"{path.name}: script v{old_version} {old['passed']} passed, v{new['script_version']} {new['summary']['passed']} passed")
        return 0
    if args.cmd == "report":
        from .report import build_all

        build_all()
        return 0
    if args.cmd == "smoke":
        return smoke(args.live)
    return 2


if __name__ == "__main__":
    sys.exit(main())
