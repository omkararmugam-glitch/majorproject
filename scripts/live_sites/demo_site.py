"""Register one remote demonstration site through the onboarding path (geocode -> pick -> array fields) and issue
one live forecast through the scheduler with the system clock. Capacity is entered (5 kWp); every other array field
is left to its default and is therefore flagged assumed.

    python scripts/live_sites/demo_site.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.components import activity  # noqa: E402
from app.components.demo_guard import install  # noqa: E402
from app.components.scheduler import SystemClock, run  # noqa: E402
from src.registry import list_sites, site_metadata  # noqa: E402
from src.site_state import ArrayFields, register_live_site  # noqa: E402
from src.weather import client as W  # noqa: E402

install()


def main() -> None:
    cands = W.geocode("Pune", "IN")
    place = next(c for c in cands if c.get("admin1") == "Maharashtra")
    sid = "pune_demo"
    if sid not in list_sites():
        register_live_site(place, ArrayFields(5.0), site_id=sid, name="Pune (demonstration, 5 kWp)")
    out = run(SystemClock(), sid, "live", horizons=(30, 60))
    df = activity.forecasts(sid, "live")
    print(json.dumps({"candidates": len(cands), "picked": place, "site": site_metadata(sid), "run": out,
                      "live_rows": len(df), "requests_today": W.requests_today()}, indent=1, default=str))


if __name__ == "__main__":
    main()
