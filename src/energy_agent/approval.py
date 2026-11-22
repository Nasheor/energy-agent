"""Human approval gate for actions the assistant may request.

``request`` (called by the ``request_tariff_switch`` tool) only appends a pending action to
``actions/pending.json``. A person runs ``python -m energy_agent approve <id>`` or ``decline <id>``,
which moves the action to ``actions/approved.json`` or ``actions/declined.json``. Only an approved,
not yet applied action may reach ``apply_tariff_switch``, which in this unit updates
``sites.tariff_key`` in a scratch copy of the marts under ``scratch/`` and never the G00 file or the
fixture the assistant reads.
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]
ACTIONS_DIR = ROOT / "actions"
SCRATCH_DIR = ROOT / "scratch"
FILES = ("pending", "approved", "declined")


class ApprovalRequired(PermissionError):
    """The action id is not approved, or was already applied."""


class UnknownAction(KeyError):
    """No pending action has this id."""


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


class ActionStore:
    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root else ACTIONS_DIR

    def _path(self, name: str) -> Path:
        return self.root / f"{name}.json"

    def load(self, name: str) -> list[dict]:
        p = self._path(name)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []

    def _save(self, name: str, rows: list[dict]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self._path(name).write_text(json.dumps(rows, indent=2), encoding="utf-8", newline="\n")

    def _next_id(self) -> str:
        n = sum(len(self.load(f)) for f in FILES)
        return f"act-{n + 1:04d}"

    def request(self, site_id: str, plan_key: str, from_plan: str | None, conversation_id: str | None = None) -> dict:
        """Write a pending tariff switch. Nothing else changes."""
        action = {
            "id": self._next_id(),
            "type": "tariff_switch",
            "site_id": site_id,
            "plan_key": plan_key,
            "from_plan": from_plan,
            "conversation_id": conversation_id,
            "requested_at": _now(),
            "status": "pending",
        }
        rows = self.load("pending")
        rows.append(action)
        self._save("pending", rows)
        return action

    def _decide(self, action_id: str, target: str) -> dict:
        pending = self.load("pending")
        match = [a for a in pending if a["id"] == action_id]
        if not match:
            raise UnknownAction(action_id)
        action = dict(match[0], status=target, decided_at=_now())
        self._save("pending", [a for a in pending if a["id"] != action_id])
        rows = self.load(target)
        rows.append(action)
        self._save(target, rows)
        return action

    def approve(self, action_id: str) -> dict:
        return self._decide(action_id, "approved")

    def decline(self, action_id: str) -> dict:
        return self._decide(action_id, "declined")

    def approved(self, action_id: str) -> dict | None:
        return next((a for a in self.load("approved") if a["id"] == action_id), None)

    def mark_applied(self, action_id: str) -> None:
        rows = self.load("approved")
        for a in rows:
            if a["id"] == action_id:
                a["applied_at"] = _now()
        self._save("approved", rows)


def scratch_copy(source_db: Path, scratch_dir: Path | None = None) -> Path:
    """Copy the marts to the scratch folder once and return the copy's path."""
    scratch_dir = Path(scratch_dir) if scratch_dir else SCRATCH_DIR
    scratch_dir.mkdir(parents=True, exist_ok=True)
    target = scratch_dir / "hems.duckdb"
    if not target.exists():
        shutil.copyfile(source_db, target)
    return target


def apply_tariff_switch(action_id: str, store: ActionStore, source_db: Path, scratch_dir: Path | None = None) -> dict:
    """Apply an approved switch to the scratch copy of the marts. Raises ``ApprovalRequired`` otherwise."""
    action = store.approved(action_id)
    if action is None:
        raise ApprovalRequired(f"action {action_id} is not approved, nothing was changed")
    if action.get("applied_at"):
        raise ApprovalRequired(f"action {action_id} was already applied")
    target = scratch_copy(source_db, scratch_dir)
    if Path(target).resolve() == Path(source_db).resolve():
        raise ApprovalRequired("the scratch copy must not be the source marts")
    con = duckdb.connect(str(target))
    try:
        con.execute("UPDATE sites SET tariff_key = ? WHERE site_id = ?", [action["plan_key"], action["site_id"]])
        con.execute("CHECKPOINT")
    finally:
        con.close()
    store.mark_applied(action_id)
    return {"action_id": action_id, "site_id": action["site_id"], "tariff_key": action["plan_key"], "scratch_db": str(target)}


def tariff_key(db: Path, site_id: str) -> str | None:
    con = duckdb.connect(str(db), read_only=True)
    try:
        row = con.execute("SELECT tariff_key FROM sites WHERE site_id = ?", [site_id]).fetchone()
    finally:
        con.close()
    return row[0] if row else None
