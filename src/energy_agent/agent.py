"""The assistant's tool loop, written out by hand so that the loop and the approval gate are visible.

Each request has ``model``, ``max_tokens`` 4096, ``system`` as a list of two text blocks (the stable
prefix with one ``cache_control: {"type": "ephemeral"}`` marker, then the session memory as it stood when
the conversation started), the five
strict tools, ``tool_choice {"type": "auto"}`` and ``output_config {"effort": "low"}``. There is no
``thinking`` parameter (adaptive thinking is the model default) and no ``temperature``. The loop runs
while ``stop_reason`` is ``tool_use``: every ``tool_use`` block is validated and run, and all results go
back in one user message. ``pause_turn`` is resent, ``end_turn`` ends the turn, and ``max_tokens``,
``refusal`` or any other stop reason ends the turn as failed with the reason logged. ``response.content``
is appended to the history unchanged. Every call goes through ``costcap.messages_create``.

The history is append-only, because Sonnet 5.5 and Haiku 5.5 bind each thinking block to everything sent
before it and reject (or silently mis-read) a request whose ``system``, ``tools`` or earlier messages
changed. So ``system`` and ``tools`` are built once per conversation, and a fact stored with ``remember``
during the conversation reaches the model in a "Memory update" text block at the start of the next user
message, where it stays.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from . import costcap
from .tools import TOOLS, ToolContext, rows_returned, run_tool

PROMPT_VERSION = "v2"  # v2: rule 9 names the memory updates, memory no longer rewritten in system
MAX_TOKENS = 4096
EFFORT = "low"
MAX_CALLS_PER_TURN = 8

STABLE_PREFIX = """You are a home energy assistant for a pilot of Irish homes with solar panels, home batteries and EV chargers. You answer questions about a home's electricity use and cost from the pilot's data, using the tools. Every site in the data is synthetic.

How to work:
1. Take every number from a tool result. Never estimate, invent or recall a number. You may do simple arithmetic on tool numbers when the user asks for it, and show the inputs.
2. Use the fewest tool calls that answer the question: one call that covers the whole range asked about, with the granularity the user asks for (half_hour, day, week or month). Do not call a tool again for data already in the conversation.
3. Dates are local Irish dates. The data covers {coverage_start} to {coverage_end}. A month that is only partly covered is reported for the days in the data.
4. Answer in a few plain sentences with units (kWh, euro). Quote numbers as the tool returns them, to two decimal places, and do not round them to whole numbers.
5. Scope. {role_description} {site_sentence} If a question is about a site outside this scope, refuse in one sentence and do not call any tool.
6. The tools cover electricity only: grid import and export, solar generation, house load, battery charge and discharge, EV charging, the cost of the eleven plans and the anomaly rules. If a question needs data the tools do not have (gas, heating oil, weather, single appliances, future bills), say you do not have that data and do not call a tool.
7. Plan switches. When the user asks to switch plan, call request_tariff_switch straight away (a person approves or declines it later, so do not ask the user to confirm first). Then tell the user the request is awaiting human approval and give the request id. Never say the plan has changed.
8. When the user asks you to remember or note something, call remember with the fact in one sentence, then confirm briefly.
9. Facts the user asked you to remember are in the next system block (facts from earlier sessions) and in "Memory update" notes at the start of later user messages. Use them when they matter, without asking for them again."""


def site_sentence(ctx: ToolContext) -> str:
    if ctx.scope.site_id:
        return f"This session belongs to site {ctx.scope.site_id}. Use site_id {ctx.scope.site_id} in every tool call."
    return f"Sites in the data: {', '.join(ctx.scope.allowed)}. Use the site the user names."


def stable_prefix(ctx: ToolContext) -> str:
    lo, hi = ctx.marts.coverage()
    return STABLE_PREFIX.format(coverage_start=lo, coverage_end=hi, role_description=ctx.scope.description, site_sentence=site_sentence(ctx))


@dataclass
class ToolCall:
    name: str
    input: dict
    is_error: bool
    rows: int
    content: str


@dataclass
class TurnResult:
    turn: int
    user: str
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    api_calls: list[dict] = field(default_factory=list)
    latency_s: float = 0.0
    failed: str | None = None


def _usage(resp: Any) -> dict:
    u = resp.usage
    return {
        "input_tokens": int(getattr(u, "input_tokens", 0) or 0),
        "output_tokens": int(getattr(u, "output_tokens", 0) or 0),
        "cache_read_input_tokens": int(getattr(u, "cache_read_input_tokens", 0) or 0),
        "cache_creation_input_tokens": int(getattr(u, "cache_creation_input_tokens", 0) or 0),
    }


class Agent:
    def __init__(self, client: Any, model: str, ctx: ToolContext, ledger: costcap.Ledger | None, conversation_id: str, recorder: list | None = None) -> None:
        self.client = client
        self.model = model
        self.ctx = ctx
        self.ledger = ledger
        self.conversation_id = conversation_id
        self.messages: list[dict] = []
        self.turn = 0
        self.recorder = recorder
        self._prefix = stable_prefix(ctx)
        self._system = [
            {"type": "text", "text": self._prefix, "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": ctx.memory.block()},
        ]
        self._facts_sent = ctx.memory.facts()

    def system_blocks(self) -> list[dict]:
        """The same two blocks on every request of the conversation."""
        return self._system

    def _user_content(self, text: str) -> str | list[dict]:
        new = [f for f in self.ctx.memory.facts() if f not in self._facts_sent]
        if not new:
            return text
        self._facts_sent += new
        lines = [f"- {f}" for f in new]
        note = "\n".join(["Memory update. Facts the user asked you to remember earlier in this session:", *lines])
        return [{"type": "text", "text": note}, {"type": "text", "text": text}]

    def request_kwargs(self) -> dict:
        return {
            "model": self.model,
            "max_tokens": MAX_TOKENS,
            "system": self.system_blocks(),
            "tools": TOOLS,
            "tool_choice": {"type": "auto"},
            "output_config": {"effort": EFFORT},
            "messages": self.messages,
        }

    def _call(self) -> tuple[Any, dict]:
        t0 = time.perf_counter()
        resp = costcap.messages_create(self.client, self.ledger, conversation_id=self.conversation_id, turn=self.turn, **self.request_kwargs())
        latency = time.perf_counter() - t0
        if self.recorder is not None:
            self.recorder.append(resp.model_dump(mode="json"))
        info = {"latency_s": round(latency, 3), "stop_reason": resp.stop_reason, **_usage(resp)}
        row = getattr(self.ledger, "last_row", None) if self.ledger is not None else None
        if row is not None and not getattr(self.client, "is_replay", False):
            info["cost_eur"] = row["cost_eur"]
        return resp, info

    def ask(self, text: str) -> TurnResult:
        self.turn += 1
        result = TurnResult(turn=self.turn, user=text)
        self.messages.append({"role": "user", "content": self._user_content(text)})
        t0 = time.perf_counter()
        texts: list[str] = []
        while True:
            if len(result.api_calls) >= MAX_CALLS_PER_TURN:
                result.failed = f"more than {MAX_CALLS_PER_TURN} API calls in one turn"
                break
            resp, info = self._call()
            result.api_calls.append(info)
            self.messages.append({"role": "assistant", "content": resp.content})
            texts += [b.text for b in resp.content if getattr(b, "type", None) == "text"]
            if resp.stop_reason == "tool_use":
                results = []
                for block in resp.content:
                    if getattr(block, "type", None) != "tool_use":
                        continue
                    content, is_error = run_tool(self.ctx, block.name, block.input)
                    result.tool_calls.append(ToolCall(block.name, dict(block.input), is_error, rows_returned(content), content))
                    item = {"type": "tool_result", "tool_use_id": block.id, "content": content}
                    if is_error:
                        item["is_error"] = True
                    results.append(item)
                self.messages.append({"role": "user", "content": results})
                continue
            if resp.stop_reason == "pause_turn":
                continue
            if resp.stop_reason == "end_turn":
                break
            result.failed = f"stop_reason {resp.stop_reason}"
            break
        result.latency_s = round(time.perf_counter() - t0, 3)
        result.text = "\n".join(t for t in texts if t)
        return result
