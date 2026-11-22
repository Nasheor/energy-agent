"""Session memory: short facts the user states, kept in one JSON file per session under ``memory/``.

At most 20 facts of at most 200 characters each. The scrubber refuses any fact that looks like a key
(``sk-`` or ``ghp_`` followed by more characters, or 32 hexadecimal characters or more in a row), so the
memory file never holds a secret. The facts are rendered as a separate system block placed after the
cached stable prefix on every turn, so a new fact does not invalidate the cache.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MEMORY_DIR = ROOT / "memory"
MAX_FACTS = 20
MAX_CHARS = 200
KEY_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_\-]+"),
    re.compile(r"\bghp_[A-Za-z0-9_]+"),
    re.compile(r"[0-9A-Fa-f]{32,}"),
)
SAFE_ID = re.compile(r"^[A-Za-z0-9_\-]{1,80}$")


class MemoryRefused(ValueError):
    """The fact was not stored (too long, memory full, or key-like)."""


def looks_like_key(text: str) -> bool:
    return any(p.search(text) for p in KEY_PATTERNS)


class SessionMemory:
    def __init__(self, session_id: str, root: Path | None = None) -> None:
        if not SAFE_ID.match(session_id):
            raise ValueError(f"session id {session_id!r} must be letters, digits, '-' or '_'")
        self.session_id = session_id
        self.root = Path(root) if root else MEMORY_DIR
        self.path = self.root / f"{session_id}.json"

    def facts(self) -> list[str]:
        if not self.path.exists():
            return []
        return list(json.loads(self.path.read_text(encoding="utf-8")).get("facts", []))

    def add(self, fact: str) -> list[str]:
        fact = " ".join(str(fact).split())
        if not fact:
            raise MemoryRefused("empty fact")
        if len(fact) > MAX_CHARS:
            raise MemoryRefused(f"fact is {len(fact)} characters, the limit is {MAX_CHARS}")
        if looks_like_key(fact):
            raise MemoryRefused("fact looks like a key or token and was not stored")
        facts = self.facts()
        if fact in facts:
            return facts
        if len(facts) >= MAX_FACTS:
            raise MemoryRefused(f"memory already holds {MAX_FACTS} facts")
        facts.append(fact)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"session_id": self.session_id, "facts": facts}, indent=2), encoding="utf-8", newline="\n")
        return facts

    def clear(self) -> None:
        if self.path.exists():
            self.path.unlink()

    def block(self) -> str:
        facts = self.facts()
        if not facts:
            return "Facts the user has asked you to remember: none yet."
        lines = "\n".join(f"- {f}" for f in facts)
        return f"Facts the user has asked you to remember (use them without asking again):\n{lines}"
