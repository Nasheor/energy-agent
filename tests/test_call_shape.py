"""Every request has the documented shape: no temperature, no forced tool_choice, no thinking budget, strict
tools with additionalProperties false and a full required list, one cache marker on the stable prefix."""
import json

from conftest import FakeClient, make_message

from energy_agent.agent import MAX_TOKENS, Agent
from energy_agent.regression import CASSETTES
from energy_agent.tools import TOOLS


def _assert_shape(req: dict) -> None:
    assert "temperature" not in req and "top_p" not in req and "top_k" not in req
    assert req["tool_choice"] == {"type": "auto"}
    th = req.get("thinking")
    assert th is None or "budget_tokens" not in th
    assert req["max_tokens"] == MAX_TOKENS
    assert req["output_config"] == {"effort": "low"}
    sys_blocks = req["system"]
    assert isinstance(sys_blocks, list) and len(sys_blocks) == 2
    assert sys_blocks[0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in sys_blocks[1]
    for tool in req["tools"]:
        assert tool["strict"] is True
        schema = tool["input_schema"]
        assert schema["additionalProperties"] is False
        assert sorted(schema["required"]) == sorted(schema["properties"])
    for m in req["messages"]:
        if m["role"] == "assistant":
            assert not isinstance(m["content"], str), "no assistant prefill"
    assert req["messages"][-1]["role"] == "user"


def test_tool_schemas_are_strict():
    assert [t["name"] for t in TOOLS] == ["usage_by_period", "compare_tariffs", "list_anomalies", "remember", "request_tariff_switch"]
    for tool in TOOLS:
        assert tool["strict"] is True
        assert tool["input_schema"]["additionalProperties"] is False
        assert sorted(tool["input_schema"]["required"]) == sorted(tool["input_schema"]["properties"])


def test_loop_runs_tools_and_keeps_shape(ctx_factory):
    ctx = ctx_factory()
    responses = [
        make_message([{"type": "tool_use", "id": "tu_1", "name": "usage_by_period", "input": {"site_id": "S01", "start_date": "2026-08-12", "end_date": "2026-08-12", "granularity": "day"}}], "tool_use"),
        make_message([{"type": "text", "text": "You imported 33.72 kWh."}], "end_turn", cache_read=900),
    ]
    client = FakeClient(responses)
    agent = Agent(client, "claude-sonnet-5-5", ctx, None, "shape")
    r = agent.ask("What was my import on 12 August 2026?")
    assert r.failed is None and r.text == "You imported 33.72 kWh."
    assert [c.name for c in r.tool_calls] == ["usage_by_period"] and r.tool_calls[0].rows == 1
    reqs = client.messages.requests
    assert len(reqs) == 2
    for req in reqs:
        _assert_shape(req)
    last = reqs[1]["messages"][-1]
    assert last["role"] == "user" and last["content"][0]["type"] == "tool_result" and last["content"][0]["tool_use_id"] == "tu_1"
    assert "is_error" not in last["content"][0]
    assert agent.messages[1]["content"] is responses[0].content, "response.content is appended unchanged"


def test_bad_tool_input_returns_is_error_not_exception(ctx_factory):
    ctx = ctx_factory()
    responses = [
        make_message([{"type": "tool_use", "id": "tu_1", "name": "usage_by_period", "input": {"site_id": "S01", "start_date": "12/08/2026", "end_date": "2026-08-12", "granularity": "day"}}], "tool_use"),
        make_message([{"type": "text", "text": "Sorry."}], "end_turn"),
    ]
    client = FakeClient(responses)
    r = Agent(client, "claude-sonnet-5-5", ctx, None, "bad").ask("q")
    assert r.tool_calls[0].is_error
    tr = client.messages.requests[1]["messages"][-1]["content"][0]
    assert tr["is_error"] is True and tr["content"].startswith("Error:")


def test_parallel_tool_calls_return_in_one_user_message(ctx_factory):
    ctx = ctx_factory("researcher", None)
    use = [
        {"type": "tool_use", "id": f"tu_{s}", "name": "usage_by_period", "input": {"site_id": s, "start_date": "2026-09-20", "end_date": "2026-09-20", "granularity": "day"}}
        for s in ("S01", "S02")
    ]
    client = FakeClient([make_message(use, "tool_use"), make_message([{"type": "text", "text": "ok"}], "end_turn")])
    Agent(client, "claude-sonnet-5-5", ctx, None, "par").ask("q")
    results = client.messages.requests[1]["messages"][-1]["content"]
    assert [x["tool_use_id"] for x in results] == ["tu_S01", "tu_S02"]


def test_pause_turn_is_resent_and_refusal_fails_the_turn(ctx_factory):
    ctx = ctx_factory()
    client = FakeClient([make_message([{"type": "text", "text": "part"}], "pause_turn"), make_message([{"type": "text", "text": "done"}], "end_turn")])
    r = Agent(client, "claude-sonnet-5-5", ctx, None, "p").ask("q")
    assert r.failed is None and len(client.messages.requests) == 2
    for stop in ("refusal", "max_tokens"):
        client = FakeClient([make_message([{"type": "text", "text": "x"}], stop)])
        r = Agent(client, "claude-sonnet-5-5", ctx, None, "f").ask("q")
        assert r.failed == f"stop_reason {stop}"


def test_recorded_cassette_requests_have_the_shape(repo_root, marts_path):
    from energy_agent.regression import run_replay

    if not any(CASSETTES.glob("*.json")):
        return
    out = run_replay(marts_path, write=False)
    n = 0
    for reqs in out["_requests"].values():
        assert all(r["system"] == reqs[0]["system"] and r["tools"] == reqs[0]["tools"] for r in reqs), "append-only: system and tools never change in a conversation"
        for req in reqs:
            _assert_shape(json.loads(json.dumps(req, default=lambda o: o.model_dump() if hasattr(o, "model_dump") else str(o))))
            n += 1
    assert n > 0
