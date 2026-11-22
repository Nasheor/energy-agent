"""Cost cap and spend ledger for every paid model call in this repo (workspace rule 4).

``messages_create(client, **kwargs)`` is the only place that calls ``client.messages.create``. It checks
the caps before the call with an upper-bound estimate of the call's cost (prompt characters divided by
three at the base input price plus ``max_tokens`` at the output price), makes the call, prices
``input_tokens``, ``output_tokens``, ``cache_read_input_tokens`` and ``cache_creation_input_tokens``
from ``prices.json`` times ``USD_TO_EUR``, and appends one JSON line to ``runs/spend.jsonl`` with
``ts``, ``run_id``, ``model``, the four token counts, ``cost_eur``, ``latency_s``, ``conversation_id``
and ``turn``. ``BudgetExceeded`` is raised before the call when the run or the repo total plus the
estimate would pass ``RUN_COST_CAP_EUR`` or ``REPO_COST_CAP_EUR``. ``count_tokens`` (free) and the
client constructor live here too, so no other module touches the provider.

Environment (loaded from ``../.env`` then ``./.env``, existing variables win):
    ANTHROPIC_API_KEY, RUN_COST_CAP_EUR (default 2), REPO_COST_CAP_EUR (default 10),
    USD_TO_EUR (default 0.92), ALLOW_UNVERIFIED_PRICES (default 0).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / "runs" / "spend.jsonl"
PRICES = ROOT / "prices.json"


class BudgetExceeded(RuntimeError):
    """A run or the repo would spend more than its cap."""


class PricesUnverified(RuntimeError):
    """prices.json is not marked verified and ALLOW_UNVERIFIED_PRICES is not 1."""


def load_env() -> None:
    """Load ../.env (workspace keys) and ./.env without overriding variables already set."""
    for p in (ROOT.parent / ".env", ROOT / ".env"):
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip())


def _prices() -> dict[str, Any]:
    data = json.loads(PRICES.read_text(encoding="utf-8"))
    if not data.get("verified") and os.environ.get("ALLOW_UNVERIFIED_PRICES", "0") != "1":
        raise PricesUnverified("prices.json is not verified. Check the official pricing page, fill the table, set verified true.")
    return data


def model_prices(model: str, prompt_tokens: int = 0) -> dict[str, float]:
    """USD per million tokens for ``model``, with the long-context tier when the prompt passes its threshold."""
    table = _prices()["usd_per_mtok"]
    if model not in table or table[model].get("in") is None:
        raise PricesUnverified(f"no verified price for model {model!r} in prices.json")
    p = dict(table[model])
    long = p.pop("long_context", None)
    if long and prompt_tokens > int(long["above_prompt_tokens"]):
        p = {k: v for k, v in long.items() if k != "above_prompt_tokens"}
    return p


def usd_to_eur() -> float:
    return float(os.environ.get("USD_TO_EUR", "0.92"))


def price_eur(model: str, input_tokens: int, output_tokens: int, cache_read: int = 0, cache_write: int = 0) -> float:
    """Euro cost of one call. ``cache_write`` is priced at the five-minute write rate, the only TTL this repo uses."""
    prompt = input_tokens + cache_read + cache_write
    p = model_prices(model, prompt)
    usd = (input_tokens * p["in"] + output_tokens * p["out"] + cache_read * p["cache_read"] + cache_write * p["cache_write_5m"]) / 1_000_000
    return round(usd * usd_to_eur(), 8)


def estimate_upper_eur(model: str, kwargs: dict[str, Any]) -> float:
    """Upper bound on one call's cost before it is made: every prompt character as a third of a token at the
    base input price (or the cache write price if higher), plus ``max_tokens`` at the output price."""
    chars = len(json.dumps({k: kwargs.get(k) for k in ("system", "tools", "messages")}, default=str))
    prompt_tokens = chars // 3 + 1
    p = model_prices(model, prompt_tokens)
    usd = (prompt_tokens * max(p["in"], p["cache_write_5m"]) + int(kwargs.get("max_tokens", 4096)) * p["out"]) / 1_000_000
    return round(usd * usd_to_eur(), 8)


class Ledger:
    """Append-only spend ledger with a per-run and a per-repo cap. ``path`` defaults to ``runs/spend.jsonl``."""

    def __init__(self, run_id: str | None = None, path: Path | None = None) -> None:
        load_env()
        self.run_id = run_id or dt.datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self.path = Path(path) if path else LEDGER
        self.run_cap = float(os.environ.get("RUN_COST_CAP_EUR", "2"))
        self.repo_cap = float(os.environ.get("REPO_COST_CAP_EUR", "10"))
        self.last_row: dict[str, Any] | None = None
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def rows(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(x) for x in self.path.read_text(encoding="utf-8").splitlines() if x.strip()]

    def run_total(self) -> float:
        return round(sum(r["cost_eur"] for r in self.rows() if r["run_id"] == self.run_id), 8)

    def repo_total(self) -> float:
        return round(sum(r["cost_eur"] for r in self.rows()), 8)

    def check(self, upcoming_eur: float = 0.0) -> None:
        run, repo = self.run_total(), self.repo_total()
        if run + upcoming_eur > self.run_cap:
            raise BudgetExceeded(f"run {self.run_id} has spent €{run:.4f}, the next call could add €{upcoming_eur:.4f}, cap €{self.run_cap}")
        if repo + upcoming_eur > self.repo_cap:
            raise BudgetExceeded(f"repo has spent €{repo:.4f}, the next call could add €{upcoming_eur:.4f}, cap €{self.repo_cap}")

    def record(self, model: str, usage: Any, latency_s: float, conversation_id: str | None, turn: int | None) -> dict[str, Any]:
        tok = {
            "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
            "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
            "cache_read_input_tokens": int(getattr(usage, "cache_read_input_tokens", 0) or 0),
            "cache_creation_input_tokens": int(getattr(usage, "cache_creation_input_tokens", 0) or 0),
        }
        eur = price_eur(model, tok["input_tokens"], tok["output_tokens"], tok["cache_read_input_tokens"], tok["cache_creation_input_tokens"])
        row = {
            "ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds"),
            "run_id": self.run_id,
            "provider": "anthropic",
            "model": model,
            **tok,
            "cost_eur": eur,
            "latency_s": round(latency_s, 3),
            "conversation_id": conversation_id,
            "turn": turn,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return row


def anthropic_client(max_retries: int = 4) -> Any:
    """The Anthropic client, built here so that no other module imports the SDK's client directly."""
    import anthropic

    load_env()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY is not set in ../.env")
    return anthropic.Anthropic(max_retries=max_retries)


def messages_create(client: Any, ledger: Ledger | None = None, conversation_id: str | None = None, turn: int | None = None, **kwargs: Any) -> Any:
    """``client.messages.create(**kwargs)`` through the caps and the ledger.

    A client that sets ``is_replay = True`` (the recorded-response client of the regression harness) is
    neither capped nor recorded, because it makes no paid call."""
    if getattr(client, "is_replay", False):
        return client.messages.create(**kwargs)
    if ledger is None:
        raise BudgetExceeded("a paid call needs a Ledger")
    ledger.check(estimate_upper_eur(kwargs["model"], kwargs))
    t0 = time.perf_counter()
    resp = client.messages.create(**kwargs)
    latency = time.perf_counter() - t0
    ledger.last_row = ledger.record(kwargs["model"], resp.usage, latency, conversation_id, turn)
    return resp


def count_tokens(client: Any, **kwargs: Any) -> int:
    """Free token count for a request shape (``client.messages.count_tokens``). Not recorded as spend."""
    return int(client.messages.count_tokens(**kwargs).input_tokens)
