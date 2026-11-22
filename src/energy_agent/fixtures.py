"""Fixture marts for the tests and the regression suite.

``build()`` runs the G00 generator and mart builder (``hems_synth``) for two sites over 60 days from
1 August 2026, seed 42, device artefacts on, into ``tests/fixtures/``. It then adds two tables to this
repo's own copy of ``hems.duckdb``, never to the G00 file:

* ``data_gaps``: one row per run of 15 minutes or more without a reading from any entity, read from the
  G00 loader's minute ``alive`` mask (a 30-minute mart cannot show a 15 to 25 minute gap).
* ``ev_sessions``: start, end, minutes and kWh of each EV session from the generator's truth.

The raw device files are deleted afterwards, only the marts are kept. ``manifest.json`` records the
settings so a stale fixture is rebuilt.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .data import FIXTURE_DIR

SPEC = {"sites": ["S01", "S02"], "start": "2026-08-01", "days": 60, "seed": 42, "artefacts": True, "version": 1}


def _gap_rows(site_id: str, minute: pd.DataFrame) -> list[dict]:
    alive = minute["alive"].to_numpy(dtype=bool)
    idx = minute.index
    rows = []
    dead = ~alive
    starts = np.nonzero(dead & ~np.r_[False, dead[:-1]])[0]
    ends = np.nonzero(dead & ~np.r_[dead[1:], False])[0]
    for s, e in zip(starts, ends):
        start = idx[s].tz_localize(None)
        end = (idx[e] + pd.Timedelta(minutes=1)).tz_localize(None)
        rows.append({"site_id": site_id, "start_local": start, "end_local": end, "minutes": int(e - s + 1)})
    return rows


def _ev_rows(site_id: str, sessions: list[dict]) -> list[dict]:
    rows = []
    for s in sessions:
        a = pd.Timestamp(s["start_utc"]).tz_convert("Europe/Dublin")
        b = pd.Timestamp(s["end_utc"]).tz_convert("Europe/Dublin")
        rows.append({"site_id": site_id, "start_local": a.tz_localize(None), "end_local": b.tz_localize(None), "minutes": int(round((b - a).total_seconds() / 60.0)), "kwh": float(s["kwh"])})
    return rows


def is_fresh(out: Path = FIXTURE_DIR) -> bool:
    m = out / "manifest.json"
    return m.exists() and (out / "marts" / "hems.duckdb").exists() and json.loads(m.read_text(encoding="utf-8")).get("spec") == SPEC


def build(out: Path = FIXTURE_DIR, force: bool = False) -> Path:
    """Build the fixture marts if missing or stale. Returns the DuckDB path."""
    from hems_synth.__main__ import generate
    from hems_synth.marts import build_marts
    from hems_synth.simulate import read_truth

    out = Path(out)
    db = out / "marts" / "hems.duckdb"
    if not force and is_fresh(out):
        return db
    data = out / "data"
    if data.exists():
        shutil.rmtree(data)
    gen = generate(SPEC["sites"], [(SPEC["start"], SPEC["days"])], SPEC["seed"], SPEC["artefacts"], data)
    marts = build_marts(data, out / "marts", SPEC["sites"])
    gaps, evs = [], []
    for sid in SPEC["sites"]:
        gaps += _gap_rows(sid, marts["loaded"][sid]["minute"])
        evs += _ev_rows(sid, read_truth(data / "truth" / sid)["ev_sessions"])
    gaps_df = pd.DataFrame(gaps, columns=["site_id", "start_local", "end_local", "minutes"])
    ev_df = pd.DataFrame(evs, columns=["site_id", "start_local", "end_local", "minutes", "kwh"])
    con = duckdb.connect(str(db))
    try:
        con.register("gaps_df", gaps_df)
        con.register("ev_df", ev_df)
        con.execute("CREATE OR REPLACE TABLE data_gaps AS SELECT * FROM gaps_df")
        con.execute("CREATE OR REPLACE TABLE ev_sessions AS SELECT * FROM ev_df")
        con.execute("CHECKPOINT")
    finally:
        con.close()
    shutil.rmtree(data)
    manifest = {"spec": SPEC, "rows": {**marts["rows"], "data_gaps": len(gaps_df), "ev_sessions": len(ev_df)}, "points": {k: v["points"] for k, v in gen["sites"].items()}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8", newline="\n")
    return db
