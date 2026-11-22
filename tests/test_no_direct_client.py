"""No module outside costcap.py calls the provider: no messages.create, no count_tokens, no client constructor."""
import re

FORBIDDEN = [
    re.compile(r"\.messages\.create\("),
    re.compile(r"\.messages\.count_tokens\("),
    re.compile(r"anthropic\.(Async)?Anthropic\("),
    re.compile(r"^\s*from anthropic import (Async)?Anthropic\b", re.MULTILINE),
    re.compile(r"openrouter\.ai"),
]


def test_only_costcap_calls_the_provider(repo_root):
    hits = []
    for p in (repo_root / "src").rglob("*.py"):
        if p.name == "costcap.py":
            continue
        text = p.read_text(encoding="utf-8")
        for pat in FORBIDDEN:
            if pat.search(text):
                hits.append(f"{p.relative_to(repo_root)}: {pat.pattern}")
    assert not hits, "direct provider calls outside costcap.py:\n" + "\n".join(hits)


def test_costcap_is_the_call_site(repo_root):
    text = (repo_root / "src" / "energy_agent" / "costcap.py").read_text(encoding="utf-8")
    assert "client.messages.create(**kwargs)" in text
    agent = (repo_root / "src" / "energy_agent" / "agent.py").read_text(encoding="utf-8")
    assert "costcap.messages_create(" in agent


def test_budget_is_checked_before_the_call(tmp_path, monkeypatch):
    import pytest

    from energy_agent import costcap

    monkeypatch.setenv("RUN_COST_CAP_EUR", "0.01")
    monkeypatch.setenv("REPO_COST_CAP_EUR", "10")
    ledger = costcap.Ledger("t", path=tmp_path / "spend.jsonl")

    class Never:
        class messages:
            @staticmethod
            def create(**kw):
                raise AssertionError("the call must not be made")

    with pytest.raises(costcap.BudgetExceeded):
        costcap.messages_create(Never(), ledger, model="claude-sonnet-5-5", max_tokens=4096, system=[], tools=[], messages=[{"role": "user", "content": "x"}])


def test_pricing_uses_all_four_token_fields(monkeypatch):
    from energy_agent import costcap

    monkeypatch.setenv("USD_TO_EUR", "1.0")
    eur = costcap.price_eur("claude-sonnet-5-5", 1_000_000, 1_000_000, 1_000_000, 1_000_000)
    assert abs(eur - (2.0 + 10.0 + 0.10 + 2.50)) < 1e-9
    long = costcap.price_eur("claude-haiku-5-5", 150_000, 0)
    assert abs(long - 150_000 * 0.50 / 1e6) < 1e-9
