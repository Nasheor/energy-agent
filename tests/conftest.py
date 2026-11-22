import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def pkg_name() -> str:
    with (ROOT / "pyproject.toml").open("rb") as f:
        return tomllib.load(f)["project"]["name"].replace("-", "_")


@pytest.fixture(scope="session")
def marts_path() -> Path:
    from energy_agent.fixtures import build

    return build()


def make_message(content: list[dict], stop_reason: str, cache_read: int = 0, model: str = "claude-sonnet-5-5"):
    from anthropic.types import Message

    return Message.model_validate(
        {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": cache_read, "cache_creation_input_tokens": 0},
        }
    )


class FakeMessages:
    def __init__(self, responses: list) -> None:
        self.responses = list(responses)
        self.requests: list[dict] = []

    def create(self, **kwargs):
        import copy

        self.requests.append(copy.deepcopy({k: v for k, v in kwargs.items() if k != "messages"}) | {"messages": list(kwargs["messages"])})
        return self.responses.pop(0)


class FakeClient:
    """Scripted client. ``is_replay`` keeps costcap from pricing it."""

    is_replay = True

    def __init__(self, responses: list) -> None:
        self.messages = FakeMessages(responses)


@pytest.fixture
def ctx_factory(marts_path, tmp_path):
    from energy_agent.approval import ActionStore
    from energy_agent.data import Marts, make_scope
    from energy_agent.memory import SessionMemory
    from energy_agent.tools import ToolContext

    opened = []

    def make(role: str = "householder", site: str | None = "S01", session: str = "t"):
        m = Marts(marts_path)
        opened.append(m)
        return ToolContext(make_scope(role, site, m), m, SessionMemory(session, tmp_path / "memory"), ActionStore(tmp_path / "actions"), conversation_id=session)

    yield make
    for m in opened:
        m.close()
