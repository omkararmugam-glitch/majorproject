"""Satellite coverage as the API reports it: earliest available date per model, queried (binary search over
single-day requests at the validated site), never taken from documentation. Cached; counted against the ceiling.

    python scripts/live_sites/satellite_coverage.py
"""
from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.weather import client as W  # noqa: E402

OUT = ROOT / "artifacts" / "live_sites"
MODELS = ("jma_jaxa_himawari", "eumetsat_lsa_saf_iodc", "satellite_radiation_seamless")
LAT, LON = 28.5, 77.25


def day(model: str, d: date) -> dict:
    p = {"latitude": LAT, "longitude": LON, "timezone": "GMT", "hourly": "shortwave_radiation_instant",
         "temporal_resolution": "native", "start_date": d.isoformat(), "end_date": d.isoformat(), "models": model}
    key = W.CACHE_DIR / "satellite_probe" / f"{model}_{d.isoformat()}.json"
    try:
        r = W.get_json(W.ENDPOINTS["satellite"], p, key)
    except W.WeatherQuotaExceeded:
        raise
    except W.WeatherUnavailable as e:
        return {"available": False, "reason": str(e)[-160:]}
    t, v = r["hourly"]["time"], r["hourly"]["shortwave_radiation_instant"]
    step = (int(t[1][-2:]) - int(t[0][-2:])) % 60 or 60 if len(t) > 1 else None
    return {"available": any(x is not None for x in v), "steps": len(t), "step_min": step,
            "non_null": sum(x is not None for x in v)}


def earliest(model: str) -> dict:
    lo, hi = date(2000, 1, 1), date(2026, 11, 18)
    if not day(model, hi)["available"]:
        return {"earliest": None, "note": f"no data on {hi}"}
    if day(model, lo)["available"]:
        return {"earliest": f"<= {lo}", "note": "data present at the search floor"}
    while (hi - lo).days > 1:
        mid = lo + timedelta(days=(hi - lo).days // 2)
        lo, hi = (lo, mid) if day(model, mid)["available"] else (mid, hi)
    return {"earliest": hi.isoformat(), "probe_at_earliest": day(model, hi), "probe_day_before": day(model, lo)}


def main() -> None:
    res = {m: earliest(m) for m in MODELS}
    res["_site"] = {"lat": LAT, "lon": LON, "note": "hit_2010 (Delhi area)"}
    res["_covers_2010_2011"] = {m: (res[m]["earliest"] is not None and str(res[m]["earliest"]) <= "2011-12-31")
                                for m in MODELS}
    res["_requests_today"] = W.requests_today()
    (OUT / "satellite_coverage.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
