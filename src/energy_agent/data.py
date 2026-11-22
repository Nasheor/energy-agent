"""Read-only access to the G00 marts, scoped by role.

The DuckDB file is opened with ``read_only=True``. Every query that touches site data takes the site id
and the role's allowed site list as bound parameters (``site_id = ? AND list_contains(?, site_id)``), so a
site outside the role returns no rows even if a caller skips the Python check. The model never writes
SQL: the tools call the fixed queries below.

The marts carry two sources per half-hour, ``truth`` (the generator's clean series, which the G00
``tariff_cost`` mart is built from) and ``export`` (the device files read back by the G00 loader, which
has no state of charge for the Sofar site). The assistant reads the ``truth`` rows so that usage, cost
and state of charge come from one series. Two things a 30-minute mart cannot show come from tables the
fixture builder adds from the G00 outputs: ``data_gaps`` (runs of 15 minutes or more without a reading,
from the loader's dead-minute mask) and ``ev_sessions`` (start, end and kWh of each EV session).
"""
from __future__ import annotations

import datetime as dt
import os
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
ROLES_PATH = ROOT / "config" / "roles.yaml"
FIXTURE_DIR = ROOT / "tests" / "fixtures"
FIXTURE_MARTS = FIXTURE_DIR / "marts" / "hems.duckdb"
G00_MARTS = ROOT.parent / "hems-synth" / "data" / "marts" / "hems.duckdb"
SOURCE = "truth"
FLOWS = ("import", "export", "pv", "load", "batt_charge", "batt_discharge", "ev")
FLOW_COLS = tuple(f"{f}_kwh" for f in FLOWS)
SCOPE_SQL = "site_id = ? AND list_contains(?::VARCHAR[], site_id)"


def default_marts_path() -> Path:
    """``HEMS_MARTS_PATH`` if set, otherwise the G00 marts folder."""
    return Path(os.environ.get("HEMS_MARTS_PATH") or G00_MARTS)


def load_roles(path: Path = ROLES_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))["roles"]


@dataclass(frozen=True)
class Scope:
    """Who is asking and which sites they may see."""

    role: str
    allowed: tuple[str, ...]
    description: str
    site_id: str | None = None
    all_sites: tuple[str, ...] = field(default=())

    def permits(self, site_id: str) -> bool:
        return site_id in self.allowed

    def refusal(self, site_id: str) -> str:
        if site_id not in self.all_sites:
            return f"Site {site_id} is not in the data. Known sites for this role: {', '.join(self.allowed)}."
        return f"Site {site_id} is outside the {self.role} role. This session may only see {', '.join(self.allowed)}."


class Marts:
    """Read-only DuckDB connection with the fixed, parameterised queries the tools use."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path else default_marts_path()
        if not self.path.exists():
            raise FileNotFoundError(f"marts not found at {self.path}. Run `python -m energy_agent fixtures` or set HEMS_MARTS_PATH.")
        self.con = duckdb.connect(str(self.path), read_only=True)
        self.con.execute("SET TimeZone = 'UTC'")

    def close(self) -> None:
        self.con.close()

    def __enter__(self) -> Marts:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _df(self, sql: str, params: list) -> pd.DataFrame:
        return self.con.execute(sql, params).df()

    def has_table(self, name: str) -> bool:
        return bool(self.con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [name]).fetchone()[0])

    def all_sites(self) -> list[str]:
        return [r[0] for r in self.con.execute("SELECT site_id FROM sites ORDER BY site_id").fetchall()]

    def coverage(self) -> tuple[dt.date, dt.date]:
        lo, hi = self.con.execute("SELECT min(CAST(ts_local AS DATE)), max(CAST(ts_local AS DATE)) FROM energy_30min WHERE source = ?", [SOURCE]).fetchone()
        return lo, hi

    def site(self, site_id: str, allowed: tuple[str, ...]) -> dict | None:
        df = self._df(f"SELECT site_id, tariff_key, pv_kwp, battery_kwh, ev_charger_kw FROM sites WHERE {SCOPE_SQL}", [site_id, list(allowed)])
        return None if df.empty else df.iloc[0].to_dict()

    def half_hours(self, site_id: str, allowed: tuple[str, ...], start: dt.date, end: dt.date) -> pd.DataFrame:
        cols = ", ".join(FLOW_COLS)
        sql = (
            f"SELECT ts_utc, ts_local, {cols}, soc_pct_end FROM energy_30min "
            f"WHERE {SCOPE_SQL} AND source = ? AND CAST(ts_local AS DATE) BETWEEN ? AND ? ORDER BY ts_utc"
        )
        df = self._df(sql, [site_id, list(allowed), SOURCE, start, end])
        ts = pd.to_datetime(df["ts_utc"])
        df["ts_utc"] = ts.dt.tz_localize("UTC") if ts.dt.tz is None else ts.dt.tz_convert("UTC")
        return df

    def daily(self, site_id: str, allowed: tuple[str, ...], start: dt.date | None = None, end: dt.date | None = None) -> pd.DataFrame:
        cols = ", ".join(FLOW_COLS)
        sql = f"SELECT CAST(date_local AS DATE) AS date, {cols} FROM daily WHERE {SCOPE_SQL} AND source = ?"
        params: list = [site_id, list(allowed), SOURCE]
        if start is not None and end is not None:
            sql += " AND CAST(date_local AS DATE) BETWEEN ? AND ?"
            params += [start, end]
        return self._df(sql + " ORDER BY date", params)

    def tariff_month(self, site_id: str, allowed: tuple[str, ...], month: str) -> pd.DataFrame:
        sql = (
            "SELECT c.plan_key, t.supplier, t.name, c.days, c.kwh_import, c.kwh_export, c.unit_eur, c.standing_eur, "
            "c.pso_eur, c.export_credit_eur, c.net_eur FROM tariff_cost c JOIN tariffs t USING (plan_key) "
            "WHERE c.site_id = ? AND list_contains(?::VARCHAR[], c.site_id) AND c.month = ? ORDER BY c.net_eur, c.plan_key"
        )
        return self._df(sql, [site_id, list(allowed), month])

    def plan_keys(self) -> list[str]:
        return [r[0] for r in self.con.execute("SELECT plan_key FROM tariffs ORDER BY plan_key").fetchall()]

    def data_gaps(self, site_id: str, allowed: tuple[str, ...], start: dt.date, end: dt.date) -> pd.DataFrame | None:
        if not self.has_table("data_gaps"):
            return None
        sql = f"SELECT start_local, end_local, minutes FROM data_gaps WHERE {SCOPE_SQL} AND CAST(start_local AS DATE) BETWEEN ? AND ? ORDER BY start_local"
        return self._df(sql, [site_id, list(allowed), start, end])

    def ev_sessions(self, site_id: str, allowed: tuple[str, ...], start: dt.date, end: dt.date) -> pd.DataFrame | None:
        if not self.has_table("ev_sessions"):
            return None
        sql = f"SELECT start_local, end_local, minutes, kwh FROM ev_sessions WHERE {SCOPE_SQL} AND CAST(start_local AS DATE) BETWEEN ? AND ? ORDER BY start_local"
        return self._df(sql, [site_id, list(allowed), start, end])


def make_scope(role: str, site_id: str | None, marts: Marts, roles: dict | None = None) -> Scope:
    """A householder needs exactly one known ``site_id``. A researcher gets every site in the marts."""
    roles = roles or load_roles()
    if role not in roles:
        raise ValueError(f"unknown role {role!r}, expected one of {sorted(roles)}")
    spec = roles[role]
    sites = tuple(marts.all_sites())
    if spec["scope"] == "one_site":
        if not site_id or site_id not in sites:
            raise ValueError(f"role {role} needs exactly one site_id from {sites}, got {site_id!r}")
        allowed: tuple[str, ...] = (site_id,)
    elif spec["scope"] == "all_sites":
        allowed = sites
        site_id = None
    else:
        raise ValueError(f"unknown scope {spec['scope']!r} for role {role}")
    return Scope(role=role, allowed=allowed, description=" ".join(spec["description"].split()), site_id=site_id, all_sites=sites)
