"""Section 8A demonstration: targets that resolve, and the three refusals reachable from the one control.

Real source horizon and real forecast weather (cached after the first pass). The A8 case uses a LABELLED fault
injection (an impossible air temperature written into the fetched weather before cleaning): the real data is clean,
so A8 is otherwise unreachable on demand. No LLM call; nothing written to artifacts/evaluation/.

    python scripts/live_sites/target_demo.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from app.components.demo_guard import install  # noqa: E402
from app.components.target_forecast import forecast_target  # noqa: E402
from src.registry import site_metadata  # noqa: E402
from src.targets import source_horizon  # noqa: E402
from src.weather import client as W  # noqa: E402

install()


def fault_impossible_temperature(raw: pd.DataFrame) -> pd.DataFrame:
    raw.loc[raw["gti"] > 0, "temp_air"] = 95.0
    return raw


def main() -> None:
    now = pd.Timestamp.now(tz="UTC")
    hz = source_horizon(site_metadata("pune_demo"))
    beyond = (pd.Timestamp(hz["last_date"]) + pd.Timedelta(days=5)).strftime("%Y-%m-%d")
    cases = [("pune_demo", "tomorrow", None, {}), ("pune_demo", "next hour", None, {}),
             ("hit_2010", "tomorrow", None, {}), ("hit_2010", "2010-06-15", None, {}),
             ("hit_2010", "2010-03-10 12:00", None, {}), ("hit_2010", "2010-06-15", "month", {"alpha": 0.05}),
             ("pune_demo", beyond, None, {}), ("pune_demo", "next hour", "sub_hourly", {}),
             ("pune_demo", "tomorrow", None, {"fault": fault_impossible_temperature})]
    out = []
    for sid, req, g, kw in cases:
        r = forecast_target(sid, req, g, now=now, **kw)
        keep = {k: r.get(k) for k in ("site_id", "request", "state", "echo", "tier", "granularity", "value", "unit",
                                      "interval", "interval_basis", "interval_absent_reason", "actual", "a7", "a8",
                                      "refused", "caveat", "fault_injected", "hours")}
        out.append(keep)
        print(f"{sid:10s} {str(req):18s} {g or '':10s} -> {r.get('echo')} | value {r.get('value')} | "
              f"interval {r.get('interval')} | "
              f"{'REFUSED ' + r['refused']['kind'] if r.get('refused') else ''}{'A8' if r.get('a8') else ''}"
              f"{'A7' if r.get('a7') else ''}")
    doc = {"run_at_utc": now.isoformat(), "source_horizon_pune": hz, "cases": out, "requests_today": W.requests_today()}
    (ROOT / "artifacts" / "live_sites" / "target_demo.json").write_text(json.dumps(doc, indent=2, default=str),
                                                                       encoding="utf-8")


if __name__ == "__main__":
    main()
