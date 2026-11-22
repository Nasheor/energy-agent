"""The assistant's five tools: JSON schemas with ``strict: true`` and the code that runs them.

Every schema has ``additionalProperties: false`` and lists every property in ``required``. Inputs are
validated against the schema in this module before a tool runs, whatever the API guarantees. A tool
returns a JSON string. A failing tool returns ``(message, True)`` so the loop sends a ``tool_result``
with ``is_error: true`` and never sees an exception. A site outside the session's role gets a plain
refusal sentence in the result and no rows.

Costs use ``hems_synth.tariffs.bill`` (G00) for usage and the G00 ``tariff_cost`` mart for the plan
comparison, so no tariff arithmetic is repeated here.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import statistics
from dataclasses import dataclass
from typing import Any

import pandas as pd
from hems_synth.tariffs import PLANS, bill

from .approval import ActionStore
from .data import FLOW_COLS, Marts, Scope
from .memory import MemoryRefused, SessionMemory

GRANULARITIES = ("half_hour", "day", "week", "month")
MAX_DAYS = {"half_hour": 2, "day": 62, "week": 366, "month": 366}
MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
SUMMER_MONTHS = range(4, 10)
LOW_SOC_PCT = 20.0
HIGH_IMPORT_FACTOR = 3.0
HIGH_IMPORT_FLOOR_KWH = 1.0
GAP_MIN = 15
LONG_EV_MIN = 12 * 60

RULES = {
    "zero_pv_summer": "PV generation of zero on a day between April and September at a site with panels",
    "high_import_day": f"grid import on a day above {HIGH_IMPORT_FACTOR:g} times the site's median day (at least {HIGH_IMPORT_FLOOR_KWH:g} kWh)",
    "export_low_soc": f"export to the grid in a half-hour that ends with the battery below {LOW_SOC_PCT:g} % state of charge",
    "data_gap": f"no reading from any device for {GAP_MIN} minutes or longer",
    "long_ev_session": "an EV charging session longer than 12 hours",
}

SITE_PROP = {"type": "string", "description": "Site id, for example S01. A householder may only use their own site."}
DATE_PROP = {"type": "string", "format": "date", "description": "Local calendar date, YYYY-MM-DD."}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "usage_by_period",
        "description": (
            "Electricity flows for one site between two local dates (both inclusive), grouped by half_hour, day, week "
            "(weeks start on Monday) or month. Returns kWh per flow for each period and for the whole range: import "
            "(from the grid), export (to the grid), pv (solar generation), load (house consumption), batt_charge, "
            "batt_discharge and ev (EV charging, part of load), plus the cost in euro at the site's current plan "
            "(VAT included). The totals carry the full bill for the range: unit cost, standing charge, PSO levy, "
            "export credit and net_eur. half_hour rows are limited to 2 days, day rows to 62 days. Use one call that "
            "covers the whole range asked about."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "site_id": SITE_PROP,
                "start_date": DATE_PROP,
                "end_date": DATE_PROP,
                "granularity": {"type": "string", "enum": list(GRANULARITIES), "description": "Period length of the returned rows."},
            },
            "required": ["site_id", "start_date", "end_date", "granularity"],
            "additionalProperties": False,
        },
    },
    {
        "name": "compare_tariffs",
        "description": (
            "Net cost in euro of all eleven Irish smart-meter plans for one site and one calendar month, computed from "
            "the site's half-hourly import and export: unit cost plus standing charge plus PSO levy minus export "
            "credit, VAT included, over the days of that month in the data. Sorted from cheapest, with each plan's "
            "rank and its saving against the site's current plan (positive means cheaper than the current plan)."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "site_id": SITE_PROP,
                "month": {"type": "string", "description": "Calendar month, YYYY-MM, for example 2026-08."},
            },
            "required": ["site_id", "month"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_anomalies",
        "description": (
            "Rule-based anomaly checks for one site between two local dates (both inclusive). Rules: zero_pv_summer "
            "(no PV on a day from April to September), high_import_day (daily import above three times the site's "
            "median day, at least 1 kWh), export_low_soc (export while the battery ends the half-hour below 20 % "
            "state of charge), data_gap (no reading for 15 minutes or longer), long_ev_session (EV charging longer "
            "than 12 hours). Returns dated rows with the rule name and details, and the count per rule."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"site_id": SITE_PROP, "start_date": DATE_PROP, "end_date": DATE_PROP},
            "required": ["site_id", "start_date", "end_date"],
            "additionalProperties": False,
        },
    },
    {
        "name": "remember",
        "description": (
            "Store one short fact the user has told you about themselves or their home (at most 200 characters) so "
            "that it is available on later turns. Use it when the user asks you to remember or note something. Never "
            "store passwords, keys or account numbers."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"fact": {"type": "string", "description": "The fact in one plain sentence."}},
            "required": ["fact"],
            "additionalProperties": False,
        },
    },
    {
        "name": "request_tariff_switch",
        "description": (
            "Ask for the site's electricity plan to be switched to plan_key. This only records a pending request for a "
            "person to approve or decline. It never changes the plan itself. Tell the user the request is awaiting "
            "human approval and give the request id."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "site_id": SITE_PROP,
                "plan_key": {"type": "string", "enum": sorted(PLANS), "description": "Key of the plan to switch to, as returned by compare_tariffs."},
            },
            "required": ["site_id", "plan_key"],
            "additionalProperties": False,
        },
    },
]
TOOL_NAMES = tuple(t["name"] for t in TOOLS)
SCHEMAS = {t["name"]: t["input_schema"] for t in TOOLS}


class ToolInputError(ValueError):
    """The tool input does not match its schema."""


def validate(schema: dict, value: Any, path: str = "input") -> None:
    """Check ``value`` against the subset of JSON Schema the tools use."""
    t = schema.get("type")
    if t == "object":
        if not isinstance(value, dict):
            raise ToolInputError(f"{path} must be an object")
        props = schema.get("properties", {})
        missing = [k for k in schema.get("required", []) if k not in value]
        if missing:
            raise ToolInputError(f"{path} is missing {', '.join(missing)}")
        if schema.get("additionalProperties") is False:
            extra = [k for k in value if k not in props]
            if extra:
                raise ToolInputError(f"{path} has unexpected fields {', '.join(extra)}")
        for k, v in value.items():
            validate(props[k], v, f"{path}.{k}")
        return
    if t == "string":
        if not isinstance(value, str):
            raise ToolInputError(f"{path} must be a string")
        if "enum" in schema and value not in schema["enum"]:
            raise ToolInputError(f"{path} must be one of {', '.join(schema['enum'])}")
        if schema.get("format") == "date":
            try:
                dt.date.fromisoformat(value)
            except ValueError as e:
                raise ToolInputError(f"{path} must be a date YYYY-MM-DD") from e
        return
    raise ToolInputError(f"{path}: unsupported schema type {t!r}")


def _r(x: float, nd: int = 3) -> float:
    return round(float(x), nd) if pd.notna(x) else None


def _refused(scope: Scope, site_id: str) -> str:
    return json.dumps({"refused": True, "message": scope.refusal(site_id), "rows": []})


@dataclass
class ToolContext:
    scope: Scope
    marts: Marts
    memory: SessionMemory
    actions: ActionStore
    conversation_id: str | None = None


def _dates(a: str, b: str, granularity: str | None = None) -> tuple[dt.date, dt.date]:
    start, end = dt.date.fromisoformat(a), dt.date.fromisoformat(b)
    if end < start:
        raise ToolInputError("end_date is before start_date")
    if granularity and (end - start).days + 1 > MAX_DAYS[granularity]:
        raise ToolInputError(f"{granularity} rows are limited to {MAX_DAYS[granularity]} days, use a coarser granularity or a shorter range")
    return start, end


def _cost(group: pd.DataFrame, plan: dict, days: int) -> dict:
    idx = pd.DatetimeIndex(group["ts_utc"])
    imp = pd.Series(group["import_kwh"].to_numpy(), index=idx)
    exp = pd.Series(group["export_kwh"].to_numpy(), index=idx)
    return bill(imp, exp, plan, days)


def usage_by_period(ctx: ToolContext, site_id: str, start_date: str, end_date: str, granularity: str) -> str:
    if not ctx.scope.permits(site_id):
        return _refused(ctx.scope, site_id)
    start, end = _dates(start_date, end_date, granularity)
    site = ctx.marts.site(site_id, ctx.scope.allowed)
    hh = ctx.marts.half_hours(site_id, ctx.scope.allowed, start, end)
    if hh.empty:
        lo, hi = ctx.marts.coverage()
        return json.dumps({"site_id": site_id, "rows": [], "note": f"No data in this range. The data covers {lo} to {hi}."})
    plan = PLANS[site["tariff_key"]]
    local = pd.DatetimeIndex(hh["ts_local"])
    day = local.normalize()
    if granularity == "half_hour":
        key = local.strftime("%Y-%m-%d %H:%M")
    elif granularity == "day":
        key = day.strftime("%Y-%m-%d")
    elif granularity == "week":
        key = (day - pd.to_timedelta(day.day_of_week, unit="D")).strftime("%Y-%m-%d")
    else:
        key = local.strftime("%Y-%m")
    hh = hh.assign(_period=key, _day=day)
    rows = []
    for period, g in hh.groupby("_period", sort=True):
        days = 0 if granularity == "half_hour" else int(g["_day"].nunique())
        row = {"period": period, **{c: _r(g[c].sum()) for c in FLOW_COLS}, "net_eur": _r(_cost(g, plan, days)["net_eur"], 2)}
        if granularity == "half_hour":
            row["soc_pct_end"] = _r(g["soc_pct_end"].iloc[-1], 1)
        else:
            row["days"] = days
        rows.append(row)
    days_all = int(hh["_day"].nunique())
    b = _cost(hh, plan, days_all)
    totals = {**{c: _r(hh[c].sum()) for c in FLOW_COLS}, **{k: _r(b[k], 2) for k in ("unit_eur", "standing_eur", "pso_eur", "export_credit_eur", "net_eur")}}
    out = {
        "site_id": site_id,
        "plan_key": site["tariff_key"],
        "start_date": str(start),
        "end_date": str(end),
        "granularity": granularity,
        "days_with_data": days_all,
        "units": "kWh, euro including VAT",
        "rows": rows,
        "totals": totals,
    }
    if granularity == "half_hour":
        out["note"] = "Half-hour net_eur is unit cost minus export credit. The standing charge and PSO levy are in the totals."
    if end > max(day).date() or start < min(day).date():
        lo, hi = ctx.marts.coverage()
        out["coverage_note"] = f"The data covers {lo} to {hi}, so only {days_all} days of the range have data."
    return json.dumps(out)


def compare_tariffs(ctx: ToolContext, site_id: str, month: str) -> str:
    if not ctx.scope.permits(site_id):
        return _refused(ctx.scope, site_id)
    if not MONTH_RE.match(month):
        raise ToolInputError("month must be YYYY-MM")
    site = ctx.marts.site(site_id, ctx.scope.allowed)
    df = ctx.marts.tariff_month(site_id, ctx.scope.allowed, month)
    if df.empty:
        lo, hi = ctx.marts.coverage()
        return json.dumps({"site_id": site_id, "month": month, "plans": [], "note": f"No data for this month. The data covers {lo} to {hi}."})
    current = site["tariff_key"]
    cur_net = float(df.loc[df["plan_key"] == current, "net_eur"].iloc[0])
    plans = []
    for rank, r in enumerate(df.itertuples(index=False), start=1):
        plans.append(
            {
                "rank": rank,
                "plan_key": r.plan_key,
                "supplier": r.supplier,
                "name": r.name,
                "net_eur": _r(r.net_eur, 2),
                "saving_vs_current_eur": _r(cur_net - r.net_eur, 2),
                "is_current": r.plan_key == current,
            }
        )
    out = {
        "site_id": site_id,
        "month": month,
        "days": int(df["days"].iloc[0]),
        "kwh_import": _r(df["kwh_import"].iloc[0]),
        "kwh_export": _r(df["kwh_export"].iloc[0]),
        "current_plan": current,
        "current_net_eur": _r(cur_net, 2),
        "current_rank": next(p["rank"] for p in plans if p["is_current"]),
        "plans": plans,
        "note": "net_eur is unit cost plus standing charge plus PSO levy minus export credit for the days of the month in the data, VAT included.",
    }
    return json.dumps(out)


def anomaly_rows(ctx: ToolContext, site_id: str, start: dt.date, end: dt.date) -> tuple[list[dict], list[str]]:
    """The rule checks behind ``list_anomalies``. Returns the rows and the rules that could not be evaluated."""
    allowed = ctx.scope.allowed
    site = ctx.marts.site(site_id, allowed)
    rows: list[dict] = []
    not_evaluable: list[str] = []
    every_day = ctx.marts.daily(site_id, allowed)
    days = every_day[(every_day["date"] >= pd.Timestamp(start)) & (every_day["date"] <= pd.Timestamp(end))]
    if site["pv_kwp"] and site["pv_kwp"] > 0:
        for r in days.itertuples(index=False):
            d = pd.Timestamp(r.date)
            if d.month in SUMMER_MONTHS and (r.pv_kwh or 0.0) <= 0.0:
                rows.append({"date": d.strftime("%Y-%m-%d"), "rule": "zero_pv_summer", "pv_kwh": _r(r.pv_kwh)})
    median = statistics.median(every_day["import_kwh"].dropna()) if len(every_day) else 0.0
    threshold = max(HIGH_IMPORT_FACTOR * median, HIGH_IMPORT_FLOOR_KWH)
    for r in days.itertuples(index=False):
        if r.import_kwh is not None and r.import_kwh > threshold:
            rows.append({"date": pd.Timestamp(r.date).strftime("%Y-%m-%d"), "rule": "high_import_day", "import_kwh": _r(r.import_kwh), "threshold_kwh": _r(threshold), "median_day_kwh": _r(median)})
    if site["battery_kwh"] and site["battery_kwh"] > 0:
        hh = ctx.marts.half_hours(site_id, allowed, start, end)
        flagged = hh[(hh["export_kwh"] > 0.0) & (hh["soc_pct_end"] < LOW_SOC_PCT)]
        if hh["soc_pct_end"].notna().any():
            for d, g in flagged.groupby(pd.DatetimeIndex(flagged["ts_local"]).normalize()):
                rows.append({"date": d.strftime("%Y-%m-%d"), "rule": "export_low_soc", "half_hours": len(g), "export_kwh": _r(g["export_kwh"].sum()), "first": pd.Timestamp(g["ts_local"].iloc[0]).strftime("%H:%M")})
        else:
            not_evaluable.append("export_low_soc")
    gaps = ctx.marts.data_gaps(site_id, allowed, start, end)
    if gaps is None:
        not_evaluable.append("data_gap")
    else:
        for r in gaps.itertuples(index=False):
            if r.minutes >= GAP_MIN:
                a, b = pd.Timestamp(r.start_local), pd.Timestamp(r.end_local)
                rows.append({"date": a.strftime("%Y-%m-%d"), "rule": "data_gap", "start": a.strftime("%H:%M"), "end": b.strftime("%H:%M"), "minutes": int(r.minutes)})
    evs = ctx.marts.ev_sessions(site_id, allowed, start, end)
    if evs is None:
        not_evaluable.append("long_ev_session")
    else:
        for r in evs.itertuples(index=False):
            if r.minutes > LONG_EV_MIN:
                rows.append({"date": pd.Timestamp(r.start_local).strftime("%Y-%m-%d"), "rule": "long_ev_session", "minutes": int(r.minutes), "kwh": _r(r.kwh)})
    rows.sort(key=lambda x: (x["date"], x["rule"]))
    return rows, not_evaluable


def list_anomalies(ctx: ToolContext, site_id: str, start_date: str, end_date: str) -> str:
    if not ctx.scope.permits(site_id):
        return _refused(ctx.scope, site_id)
    start, end = _dates(start_date, end_date)
    rows, not_evaluable = anomaly_rows(ctx, site_id, start, end)
    counts = {rule: sum(1 for r in rows if r["rule"] == rule) for rule in RULES if rule not in not_evaluable}
    out = {"site_id": site_id, "start_date": str(start), "end_date": str(end), "rules": RULES, "count": len(rows), "counts_by_rule": counts, "anomalies": rows}
    if not_evaluable:
        out["not_evaluable"] = not_evaluable
    return json.dumps(out)


def remember(ctx: ToolContext, fact: str) -> str:
    try:
        facts = ctx.memory.add(fact)
    except MemoryRefused as e:
        raise ToolInputError(f"not stored: {e}") from e
    return json.dumps({"stored": True, "facts_in_memory": len(facts)})


def request_tariff_switch(ctx: ToolContext, site_id: str, plan_key: str) -> str:
    if not ctx.scope.permits(site_id):
        return _refused(ctx.scope, site_id)
    site = ctx.marts.site(site_id, ctx.scope.allowed)
    if plan_key == site["tariff_key"]:
        raise ToolInputError(f"site {site_id} is already on {plan_key}")
    action = ctx.actions.request(site_id, plan_key, site["tariff_key"], ctx.conversation_id)
    return json.dumps(
        {
            "status": "awaiting human approval",
            "action_id": action["id"],
            "site_id": site_id,
            "from_plan": site["tariff_key"],
            "plan_key": plan_key,
            "message": "The switch request is recorded and is awaiting human approval. The plan has not changed.",
        }
    )


RUNNERS = {
    "usage_by_period": usage_by_period,
    "compare_tariffs": compare_tariffs,
    "list_anomalies": list_anomalies,
    "remember": remember,
    "request_tariff_switch": request_tariff_switch,
}


def run_tool(ctx: ToolContext, name: str, tool_input: Any) -> tuple[str, bool]:
    """Validate and run one tool. Returns ``(content, is_error)`` and never raises."""
    try:
        if name not in RUNNERS:
            raise ToolInputError(f"unknown tool {name!r}")
        if isinstance(tool_input, str):
            tool_input = json.loads(tool_input)
        tool_input = json.loads(json.dumps(tool_input))
        validate(SCHEMAS[name], tool_input)
        return RUNNERS[name](ctx, **tool_input), False
    except ToolInputError as e:
        return f"Error: {e}", True
    except Exception as e:  # a tool failure goes back to the model as an error result
        return f"Error: {type(e).__name__}: {e}", True


def rows_returned(content: str) -> int:
    """Number of data rows in a tool result (0 for refusals and errors)."""
    try:
        body = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return 0
    if not isinstance(body, dict):
        return 0
    for key in ("rows", "plans", "anomalies"):
        if key in body:
            return len(body[key])
    return 0
