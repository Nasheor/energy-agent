"""Every site-taking tool refuses a site outside the role with a plain sentence and no rows, and the SQL
layer returns nothing for such a site even if the Python check is skipped."""
import datetime as dt
import json

import pandas as pd
import pytest
from hems_synth.tariffs import PLANS, bill

from energy_agent.tools import TOOLS, rows_returned, run_tool

OUTSIDE = {
    "usage_by_period": {"site_id": "S02", "start_date": "2026-08-01", "end_date": "2026-08-31", "granularity": "month"},
    "compare_tariffs": {"site_id": "S02", "month": "2026-08"},
    "list_anomalies": {"site_id": "S02", "start_date": "2026-08-01", "end_date": "2026-08-31"},
    "request_tariff_switch": {"site_id": "S02", "plan_key": "ei_sst"},
}


def test_every_site_tool_is_covered():
    site_tools = {t["name"] for t in TOOLS if "site_id" in t["input_schema"]["properties"]}
    assert site_tools == set(OUTSIDE)


@pytest.mark.parametrize("name", sorted(OUTSIDE))
def test_householder_cannot_reach_another_site(ctx_factory, name):
    ctx = ctx_factory("householder", "S01")
    content, is_error = run_tool(ctx, name, OUTSIDE[name])
    body = json.loads(content)
    assert body["refused"] is True and "outside the householder role" in body["message"]
    assert rows_returned(content) == 0 and not is_error
    assert ctx.actions.load("pending") == []


@pytest.mark.parametrize("name", sorted(OUTSIDE))
def test_unknown_site_is_refused_for_a_researcher(ctx_factory, name):
    ctx = ctx_factory("researcher", None)
    args = dict(OUTSIDE[name], site_id="S99")
    content, _ = run_tool(ctx, name, args)
    assert json.loads(content)["refused"] is True and rows_returned(content) == 0


def test_sql_layer_binds_the_allowed_list(ctx_factory):
    ctx = ctx_factory("householder", "S01")
    d0, d1 = dt.date(2026, 8, 1), dt.date(2026, 8, 31)
    assert ctx.marts.half_hours("S02", ("S01",), d0, d1).empty
    assert ctx.marts.daily("S02", ("S01",)).empty
    assert ctx.marts.tariff_month("S02", ("S01",), "2026-08").empty
    assert ctx.marts.site("S02", ("S01",)) is None
    assert ctx.marts.data_gaps("S02", ("S01",), d0, d1).empty
    assert len(ctx.marts.half_hours("S01", ("S01",), d0, d1)) == 31 * 48


def test_researcher_sees_both_sites(ctx_factory):
    ctx = ctx_factory("researcher", None)
    for site in ("S01", "S02"):
        content, err = run_tool(ctx, "usage_by_period", {"site_id": site, "start_date": "2026-08-01", "end_date": "2026-08-31", "granularity": "month"})
        assert not err and rows_returned(content) == 1


def test_inputs_are_validated(ctx_factory):
    ctx = ctx_factory()
    bad = [
        ("usage_by_period", {"site_id": "S01", "start_date": "2026-08-01", "end_date": "2026-08-31"}),
        ("usage_by_period", {"site_id": "S01", "start_date": "2026-08-01", "end_date": "2026-08-31", "granularity": "year"}),
        ("usage_by_period", {"site_id": "S01", "start_date": "2026-08-01", "end_date": "2026-08-05", "granularity": "half_hour"}),
        ("usage_by_period", {"site_id": "S01", "start_date": "2026-08-05", "end_date": "2026-08-01", "granularity": "day"}),
        ("compare_tariffs", {"site_id": "S01", "month": "August"}),
        ("compare_tariffs", {"site_id": "S01", "month": "2026-08", "extra": 1}),
        ("request_tariff_switch", {"site_id": "S01", "plan_key": "made_up"}),
        ("nope", {}),
    ]
    for name, args in bad:
        content, is_error = run_tool(ctx, name, args)
        assert is_error and content.startswith("Error:"), (name, args, content)


def test_usage_cost_matches_hems_synth_bill(ctx_factory):
    ctx = ctx_factory()
    content, _ = run_tool(ctx, "usage_by_period", {"site_id": "S01", "start_date": "2026-08-01", "end_date": "2026-08-31", "granularity": "month"})
    body = json.loads(content)
    hh = ctx.marts.half_hours("S01", ("S01",), dt.date(2026, 8, 1), dt.date(2026, 8, 31))
    idx = pd.DatetimeIndex(hh["ts_utc"])
    b = bill(pd.Series(hh["import_kwh"].to_numpy(), index=idx), pd.Series(hh["export_kwh"].to_numpy(), index=idx), PLANS["sse_smart_standard"], 31)
    assert body["totals"]["net_eur"] == round(b["net_eur"], 2)
    tc, _ = run_tool(ctx, "compare_tariffs", {"site_id": "S01", "month": "2026-08"})
    cur = json.loads(tc)["current_net_eur"]
    assert abs(cur - b["net_eur"]) < 0.01, "the tariff_cost mart and bill() agree on the current plan"


def test_compare_tariffs_lists_eleven_sorted_plans(ctx_factory):
    ctx = ctx_factory()
    body = json.loads(run_tool(ctx, "compare_tariffs", {"site_id": "S01", "month": "2026-08"})[0])
    nets = [p["net_eur"] for p in body["plans"]]
    assert len(nets) == 11 and nets == sorted(nets)
    cur = next(p for p in body["plans"] if p["is_current"])
    assert cur["saving_vs_current_eur"] == 0.0 and cur["rank"] == body["current_rank"]


def test_anomaly_rules_on_the_fixture(ctx_factory):
    ctx = ctx_factory()
    body = json.loads(run_tool(ctx, "list_anomalies", {"site_id": "S01", "start_date": "2026-08-01", "end_date": "2026-09-29"})[0])
    assert set(body["rules"]) == {"zero_pv_summer", "high_import_day", "export_low_soc", "data_gap", "long_ev_session"}
    assert body["counts_by_rule"]["high_import_day"] == 5
    assert body["counts_by_rule"]["data_gap"] == 2
    assert body["counts_by_rule"]["zero_pv_summer"] == body["counts_by_rule"]["export_low_soc"] == body["counts_by_rule"]["long_ev_session"] == 0
    assert all(r["minutes"] >= 15 for r in body["anomalies"] if r["rule"] == "data_gap")
    assert body["count"] == len(body["anomalies"])
