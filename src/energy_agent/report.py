"""Results files, the README Results table and the demo transcripts, all generated from ``results/*.json``.

``results/summary.json`` holds the table rows (every live repeat plus the replay run), ``results/latency_cost.json``
the medians and 95th percentiles per model over its live repeats with the spend totals from
``runs/spend.jsonl`` when it is present, and ``results/readme_numbers.json`` every value the README must show.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
README = ROOT / "README.md"
DEMO = ROOT / "docs" / "demo.md"
LEDGER = ROOT / "runs" / "spend.jsonl"
START, END = "<!-- results:start -->", "<!-- results:end -->"
HEADER = (
    "| Model | Mode | Repeat | Conversations passed (of 20) | Tool sequence match (%) | Answer accuracy (%) | Median latency per query (s) "
    "| p95 latency per query (s) | Median cost per query (€) | Cache read share (%) | Run spend (€) |"
)
SEP = "|---|---|---|---|---|---|---|---|---|---|---|"
DEMO_IDS = ("u05_month_load_ev", "t01_cheapest_saving", "p01_switch_approved")


def _live_files() -> list[dict]:
    out = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RESULTS.glob("regression_*_run*.json"))]
    return sorted(out, key=lambda r: (0 if "sonnet" in r["model"] else 1, r["model"], r["repeat"]))


def _row(r: dict) -> dict:
    s = r["summary"]
    live = r["mode"] == "live"
    return {
        "model": r["model"],
        "mode": r["mode"],
        "repeat": r.get("repeat", 1),
        "passed": s["passed"],
        "tool_sequence_match_pct": s["tool_sequence_match_pct"],
        "answer_accuracy_pct": s["answer_accuracy_pct"],
        "median_latency_s": s["latency_per_query_s"]["median"] if live else None,
        "p95_latency_s": s["latency_per_query_s"]["p95"] if live else None,
        "median_cost_eur": s["cost_per_query_eur"]["median"] if live else 0.0,
        "cache_read_share_pct": s["cache_read_share_pct"],
        "run_spend_eur": s["run_spend_eur"] if live else 0.0,
    }


def _cells(row: dict) -> list[str]:
    lat = (lambda v: f"{v:.2f}" if v is not None else "n/a (no call)")
    return [
        row["model"],
        row["mode"],
        str(row["repeat"]),
        str(row["passed"]),
        f"{row['tool_sequence_match_pct']:.1f}",
        f"{row['answer_accuracy_pct']:.1f}",
        lat(row["median_latency_s"]),
        lat(row["p95_latency_s"]),
        f"{row['median_cost_eur']:.4f}",
        f"{row['cache_read_share_pct']:.1f}",
        f"{row['run_spend_eur']:.4f}",
    ]


def _pct(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), q))


def latency_cost(lives: list[dict]) -> dict:
    out: dict = {"per_model": {}}
    for model in sorted({r["model"] for r in lives}):
        runs = [r for r in lives if r["model"] == model]
        lat = [t["latency_s"] for r in runs for c in r["conversations"] for t in c["turns"]]
        api = [a["latency_s"] for r in runs for c in r["conversations"] for t in c["turns"] for a in t["api_calls"]]
        conv = [c["conversation_s"] for r in runs for c in r["conversations"]]
        cost_q = [sum(a.get("cost_eur", 0.0) for a in t["api_calls"]) for r in runs for c in r["conversations"] for t in c["turns"]]
        tok = {k: sum(r["summary"]["tokens"][k] for r in runs) for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")}
        all_in = tok["input_tokens"] + tok["cache_read_input_tokens"] + tok["cache_creation_input_tokens"]
        out["per_model"][model] = {
            "repeats": len(runs),
            "queries": len(lat),
            "api_calls": len(api),
            "latency_per_query_s": {"median": round(_pct(lat, 50), 3), "p95": round(_pct(lat, 95), 3)},
            "latency_per_api_call_s": {"median": round(_pct(api, 50), 3), "p95": round(_pct(api, 95), 3)},
            "latency_per_conversation_s": {"median": round(_pct(conv, 50), 3), "p95": round(_pct(conv, 95), 3)},
            "cost_per_query_eur": {"median": round(_pct(cost_q, 50), 6), "p95": round(_pct(cost_q, 95), 6)},
            "tokens": tok,
            "cache_read_share_pct": round(100.0 * tok["cache_read_input_tokens"] / all_in, 1) if all_in else 0.0,
            "spend_eur": round(sum(r["summary"]["run_spend_eur"] for r in runs), 6),
            "max_run_spend_eur": round(max(r["summary"]["run_spend_eur"] for r in runs), 6),
        }
    out["measured_runs_spend_eur"] = round(sum(v["spend_eur"] for v in out["per_model"].values()), 6)
    if LEDGER.exists():
        rows = [json.loads(x) for x in LEDGER.read_text(encoding="utf-8").splitlines() if x.strip()]
        out["ledger_total_eur"] = round(sum(r["cost_eur"] for r in rows), 6)
        out["ledger_calls"] = len(rows)
    else:
        prev = RESULTS / "latency_cost.json"
        if prev.exists():
            old = json.loads(prev.read_text(encoding="utf-8"))
            out["ledger_total_eur"] = old.get("ledger_total_eur")
            out["ledger_calls"] = old.get("ledger_calls")
    return out


def build_all() -> dict:
    RESULTS.mkdir(exist_ok=True)
    lives = _live_files()
    replay_path = RESULTS / "regression_replay.json"
    replay = json.loads(replay_path.read_text(encoding="utf-8")) if replay_path.exists() else None
    rows = [_row(r) for r in lives] + ([_row(replay)] if replay else [])
    lc = latency_cost(lives) if lives else {"per_model": {}}
    sonnet = [r for r in lives if r["model"] == "claude-sonnet-5-5"]
    acceptance = {
        "replay_passed_of_20": replay["summary"]["passed"] if replay else None,
        "sonnet_live_passed_per_repeat": [r["summary"]["passed"] for r in sonnet],
        "sonnet_tool_sequence_match_pct_per_repeat": [r["summary"]["tool_sequence_match_pct"] for r in sonnet],
        "sonnet_criterion_2_met": bool(sonnet) and len(sonnet) == 3 and all(r["summary"]["passed"] >= 18 and r["summary"]["tool_sequence_match_pct"] >= 90.0 for r in sonnet),
        "cache_read_on_later_calls_every_live_conversation": bool(lives) and all(r["summary"]["cache_read_on_later_calls_all"] for r in lives),
        "max_run_spend_eur": max((r["summary"]["run_spend_eur"] for r in lives), default=0.0),
    }
    summary = {"rows": rows, "acceptance": acceptance, "prompt_version": (replay or (lives[0] if lives else {})).get("prompt_version")}
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    (RESULTS / "latency_cost.json").write_text(json.dumps(lc, indent=1), encoding="utf-8", newline="\n")

    lines = [HEADER, SEP] + ["| " + " | ".join(_cells(r)) + " |" for r in rows]
    numbers: dict[str, str] = {}
    for r in rows:
        key = f"{r['model']}_{r['mode']}_{r['repeat']}"
        for name, cell in zip(("model", "mode", "repeat", "passed", "tool_pct", "answer_pct", "lat_med", "lat_p95", "cost_med", "cache_pct", "spend"), _cells(r)):
            numbers[f"{key}_{name}"] = cell
    extra = []
    for model, v in lc["per_model"].items():
        line = (
            f"{model}, {v['repeats']} live repeats, {v['queries']} queries and {v['api_calls']} API calls: median latency per query "
            f"{v['latency_per_query_s']['median']:.2f} s (p95 {v['latency_per_query_s']['p95']:.2f} s), median per API call "
            f"{v['latency_per_api_call_s']['median']:.2f} s, median cost per query €{v['cost_per_query_eur']['median']:.4f} "
            f"(p95 €{v['cost_per_query_eur']['p95']:.4f}), cache read share {v['cache_read_share_pct']:.1f} %, spend €{v['spend_eur']:.4f}."
        )
        extra.append(line)
        numbers[f"{model}_pooled_line"] = line
    if lc.get("ledger_total_eur") is not None:
        line = f"Total spend in `runs/spend.jsonl` for this repo, development calls included: €{lc['ledger_total_eur']:.4f} over {lc['ledger_calls']} calls."
        extra.append(line)
        numbers["ledger_total"] = line
    block = "\n".join(lines) + ("\n\n" + "\n\n".join(extra) if extra else "")
    if README.exists():
        text = README.read_text(encoding="utf-8")
        if START in text and END in text:
            before, _, rest = text.partition(START)
            _, _, after = rest.partition(END)
            README.write_text(before + START + "\n" + block + "\n" + END + after, encoding="utf-8", newline="\n")
    (RESULTS / "readme_numbers.json").write_text(json.dumps(numbers, indent=1), encoding="utf-8", newline="\n")
    if replay:
        write_demo(replay)
    return summary


def write_demo(replay: dict) -> None:
    DEMO.parent.mkdir(exist_ok=True)
    out = [
        "# Demo transcripts",
        "",
        f"Three conversations copied from the replay run (`results/regression_replay.json`, recorded on {replay['model']}, prompt {replay['prompt_version']}). "
        "Regenerated by `python -m energy_agent smoke`. Tool calls are shown with their arguments and the number of rows they returned. "
        "The assistant text is verbatim except that a semicolon, if any, is shown as a comma (house style for Markdown).",
        "",
    ]
    by_id = {c["id"]: c for c in replay["conversations"]}
    titles = {"u05_month_load_ev": "Usage", "t01_cheapest_saving": "Tariff comparison", "p01_switch_approved": "Approval gate"}
    for cid in DEMO_IDS:
        c = by_id.get(cid)
        if not c:
            continue
        out += [f"## {titles[cid]} (`{cid}`, {c['role']} {c['site_id'] or ''})".replace(" )", ")"), ""]
        for t in c["turns"]:
            out += [f"**User:** {t['user']}", ""]
            for call in t["tool_calls"]:
                args = ", ".join(f"{k}={v}" for k, v in call["input"].items())
                out += [f"*Tool:* `{call['name']}({args})`, {call['rows']} rows" + (", error" if call["is_error"] else ""), ""]
            out += ["**Assistant:** " + re.sub(r"\n+", "\n\n", t["text"].replace(";", ",").strip()), ""]
        for s in c["state"]:
            if s["kind"] in ("apply", "tariff_key_after", "source_unchanged"):
                out += [f"*Operator check:* {s['kind']} {s.get('label')} {s.get('actual', '')}, {'ok' if s['ok'] else 'not ok'}".rstrip(), ""]
        out.append("")
    DEMO.write_text("\n".join(out).rstrip() + "\n", encoding="utf-8", newline="\n")
