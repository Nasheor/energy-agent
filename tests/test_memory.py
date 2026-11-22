"""Session memory: one file per session, at most 20 facts of at most 200 characters, no key-like string,
loaded as the system block after the cached stable prefix."""
import pytest
from conftest import FakeClient, make_message

from energy_agent.agent import Agent
from energy_agent.memory import MAX_CHARS, MAX_FACTS, MemoryRefused, SessionMemory, looks_like_key
from energy_agent.tools import run_tool

KEYS = [
    "my key is " + "sk" + "-" + "ant-" + "a1b2" * 6,
    "token " + "gh" + "p_" + "Z" * 36,
    "hash " + "0123456789abcdef" * 2,
]


def test_limits(tmp_path):
    m = SessionMemory("s1", tmp_path)
    for i in range(MAX_FACTS):
        m.add(f"fact number {i}")
    with pytest.raises(MemoryRefused):
        m.add("one more")
    m2 = SessionMemory("s2", tmp_path)
    with pytest.raises(MemoryRefused):
        m2.add("x" * (MAX_CHARS + 1))
    m2.add("x" * MAX_CHARS)
    assert len(m.facts()) == MAX_FACTS and (tmp_path / "s1.json").exists() and (tmp_path / "s2.json").exists()


@pytest.mark.parametrize("text", KEYS)
def test_scrubber_refuses_keys(tmp_path, text):
    m = SessionMemory("k", tmp_path)
    assert looks_like_key(text)
    with pytest.raises(MemoryRefused):
        m.add(text)
    assert not m.path.exists() or all(not looks_like_key(f) for f in m.facts())


def test_ordinary_words_are_not_keys():
    for text in ("I am risk-averse about tariffs", "The meter serial is SYN0000101", "We have a 9 kWh battery since 2024"):
        assert not looks_like_key(text)


def test_remember_tool_and_error(ctx_factory):
    ctx = ctx_factory(session="mem")
    content, err = run_tool(ctx, "remember", {"fact": "My EV battery is 40 kWh."})
    assert not err and '"stored": true' in content
    content, err = run_tool(ctx, "remember", {"fact": KEYS[0]})
    assert err and "not stored" in content
    assert ctx.memory.facts() == ["My EV battery is 40 kWh."]


def test_memory_block_follows_the_cached_prefix_every_turn(ctx_factory):
    ctx = ctx_factory(session="turns")
    responses = [
        make_message([{"type": "tool_use", "id": "tu_1", "name": "remember", "input": {"fact": "The car battery is 40 kWh."}}], "tool_use"),
        make_message([{"type": "text", "text": "Noted."}], "end_turn"),
        make_message([{"type": "text", "text": "About 6.9 charges."}], "end_turn"),
    ]
    client = FakeClient(responses)
    agent = Agent(client, "claude-sonnet-5-5", ctx, None, "turns")
    agent.ask("Remember my car battery is 40 kWh.")
    agent.ask("How many charges is 274 kWh?")
    reqs = client.messages.requests
    assert "none yet" in reqs[0]["system"][1]["text"]
    assert "40 kWh" in reqs[1]["system"][1]["text"] and "40 kWh" in reqs[2]["system"][1]["text"]
    assert len({r["system"][0]["text"] for r in reqs}) == 1, "the cached prefix never changes"
