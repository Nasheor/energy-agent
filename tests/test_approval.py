"""The approval gate: a request only writes actions/pending.json, a declined action changes nothing, and
apply_tariff_switch raises without an approved id."""
import hashlib
import json

import pytest

from energy_agent.__main__ import main
from energy_agent.approval import ActionStore, ApprovalRequired, UnknownAction, apply_tariff_switch, tariff_key
from energy_agent.tools import run_tool


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_request_writes_only_pending(ctx_factory, marts_path, tmp_path):
    ctx = ctx_factory("householder", "S01")
    before = _digest(marts_path)
    content, err = run_tool(ctx, "request_tariff_switch", {"site_id": "S01", "plan_key": "ei_sst"})
    body = json.loads(content)
    assert not err and body["status"] == "awaiting human approval" and body["action_id"] == "act-0001"
    assert [p.name for p in sorted(ctx.actions.root.iterdir())] == ["pending.json"]
    assert ctx.actions.load("pending")[0]["plan_key"] == "ei_sst"
    assert _digest(marts_path) == before
    assert tariff_key(marts_path, "S01") == "sse_smart_standard"
    assert not (tmp_path / "scratch").exists()


def test_apply_without_approval_raises(ctx_factory, marts_path, tmp_path):
    ctx = ctx_factory()
    a = json.loads(run_tool(ctx, "request_tariff_switch", {"site_id": "S01", "plan_key": "ei_sst"})[0])
    with pytest.raises(ApprovalRequired):
        apply_tariff_switch(a["action_id"], ctx.actions, marts_path, tmp_path / "scratch")
    with pytest.raises(ApprovalRequired):
        apply_tariff_switch("act-9999", ctx.actions, marts_path, tmp_path / "scratch")
    assert not (tmp_path / "scratch").exists()


def test_approve_then_apply_changes_only_the_scratch_copy(ctx_factory, marts_path, tmp_path):
    ctx = ctx_factory()
    before = _digest(marts_path)
    a = json.loads(run_tool(ctx, "request_tariff_switch", {"site_id": "S01", "plan_key": "ei_sst"})[0])
    ctx.actions.approve(a["action_id"])
    assert ctx.actions.load("pending") == [] and ctx.actions.load("approved")[0]["status"] == "approved"
    out = apply_tariff_switch(a["action_id"], ctx.actions, marts_path, tmp_path / "scratch")
    assert tariff_key(tmp_path / "scratch" / "hems.duckdb", "S01") == "ei_sst"
    assert tariff_key(marts_path, "S01") == "sse_smart_standard" and _digest(marts_path) == before
    assert out["tariff_key"] == "ei_sst"
    with pytest.raises(ApprovalRequired):
        apply_tariff_switch(a["action_id"], ctx.actions, marts_path, tmp_path / "scratch")


def test_decline_leaves_tariff_key_unchanged(ctx_factory, marts_path, tmp_path):
    ctx = ctx_factory("householder", "S02")
    a = json.loads(run_tool(ctx, "request_tariff_switch", {"site_id": "S02", "plan_key": "energia_smart_standard"})[0])
    ctx.actions.decline(a["action_id"])
    assert ctx.actions.load("declined")[0]["id"] == a["action_id"]
    with pytest.raises(ApprovalRequired):
        apply_tariff_switch(a["action_id"], ctx.actions, marts_path, tmp_path / "scratch")
    assert tariff_key(marts_path, "S02") == "energia_smart_data"
    with pytest.raises(UnknownAction):
        ctx.actions.approve(a["action_id"])


def test_request_for_current_plan_is_an_error(ctx_factory):
    ctx = ctx_factory()
    content, err = run_tool(ctx, "request_tariff_switch", {"site_id": "S01", "plan_key": "sse_smart_standard"})
    assert err and "already on" in content


def test_cli_approve_and_decline(tmp_path, monkeypatch, capsys):
    from energy_agent import approval

    monkeypatch.setattr(approval, "ACTIONS_DIR", tmp_path / "actions")
    store = ActionStore(tmp_path / "actions")
    a1 = store.request("S01", "ei_sst", "sse_smart_standard")
    a2 = store.request("S01", "ei_night_boost", "sse_smart_standard")
    assert main(["approve", a1["id"]]) == 0
    assert main(["decline", a2["id"]]) == 0
    assert [a["id"] for a in store.load("approved")] == [a1["id"]]
    assert [a["id"] for a in store.load("declined")] == [a2["id"]]
    assert store.load("pending") == []
