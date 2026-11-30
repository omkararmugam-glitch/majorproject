"""The cleaning layer's audit: quarantine, imputation, the night gate, A8 and provenance, across every source.

Reads cached weather responses only (no request is made), the 2010 record, and the app store (it backfills the
2010 record's flagged rows into the quarantine table, idempotently). Nothing is written to artifacts/evaluation/.

    python scripts/cleaning/audit.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from app.components import activity  # noqa: E402
from app.components.demo_guard import install  # noqa: E402
from src.clean import load_clean  # noqa: E402
from src.cleaning.provenance import counts  # noqa: E402
from src.cleaning.stage import clean_weather  # noqa: E402
from src.config import CFG  # noqa: E402
from src.weather import ReanalysisProvider, hourly_frame  # noqa: E402

install()
OUT = ROOT / "artifacts" / "cleaning"
CACHE = CFG.WEATHER_CACHE_DIR
from src.registry import site_geometry  # noqa: E402
GEOM = site_geometry(CFG.FROZEN_EVALUATION_SITE_ID)
LAT, LON = GEOM["lat"], GEOM["lon"]


def summarise(res, name: str, daylight_targets: bool = True) -> dict:
    f, rec = res.frame, res.record
    out = {k: rec[k] for k in ("source", "averaging", "hours_requested", "hours_clean", "hours_imputed",
                               "hours_missing", "hours_quarantined", "hours_quarantined_total", "flags",
                               "night_rows_kept", "satellite_dropped_high_zenith")}
    out["provenance"] = counts(f)
    out["rows_in_metrics"] = int(f["in_metrics"].sum())
    out["rows_excluded_from_metrics"] = int((~f["in_metrics"]).sum())
    # A8: every daylight hour of the series as a prediction target, and every calendar day as a window
    grid = pd.date_range(f["time_utc"].min(), f["time_utc"].max(), freq=res_step(rec)) if len(f) else []
    import pvlib
    if len(grid):
        el = pvlib.solarposition.get_solarposition(grid, LAT, LON)["apparent_elevation"].to_numpy()
        day = grid[el > 0]
        fired = sum(res.reject([t]) is not None for t in day)
        out["a8_target_hours_tested"] = int(len(day))
        out["a8_target_hours_fired"] = int(fired)
    out["name"] = name
    return out


def res_step(rec):
    return "10min" if rec.get("_step") == "10min" else "h"


def era5_2010() -> dict:
    p = ReanalysisProvider.for_site(CFG.FROZEN_EVALUATION_SITE_ID)
    hf = p.raw(pd.Timestamp("2010-01-01 00:00"), pd.Timestamp("2010-12-31 23:59"))       # cached
    _, res = p.clean_raw(hf)
    return summarise(res, "ERA5 reanalysis, hit_2010, 2010 (hour means)")


def forecasts() -> list:
    out = []
    for f in sorted(CACHE.glob("forecast_*.json")):
        payload = json.loads(f.read_text(encoding="utf-8"))
        hf = hourly_frame(payload, GEOM["utc_offset_hours"])
        lat, lon = float(payload.get("latitude", LAT)), float(payload.get("longitude", LON))
        canon = pd.DataFrame({"time_utc": pd.to_datetime(hf["interval_end_utc"]).dt.tz_localize("UTC"),
                              "ghi": hf["shortwave_radiation"], "dhi": hf["diffuse_radiation"],
                              "dni": hf["direct_normal_irradiance"], "temp_air": hf["temperature_2m"],
                              "wind_speed": hf["wind_speed_10m"]})
        res = clean_weather(canon, source="forecast", averaging="preceding_hour", lat=lat, lon=lon,
                            source_table=f"weather:forecast ({f.name})")
        out.append(summarise(res, f"Open-Meteo forecast, cached run {f.stem[:40]}"))
    return out


def satellite() -> list:
    out = []
    for model in ("jma_jaxa_himawari", "eumetsat_lsa_saf_iodc"):
        frames = []
        for f in sorted((CACHE / "client" / "satellite_probe").glob(f"{model}_*.json")):
            h = json.loads(f.read_text(encoding="utf-8"))["hourly"]
            v = h["shortwave_radiation_instant"]
            if any(x is not None for x in v):
                frames.append(pd.DataFrame({"time_utc": pd.to_datetime(h["time"], utc=True),
                                            "ghi": pd.to_numeric(pd.Series(v), errors="coerce")}))
        if not frames:
            continue
        df = pd.concat(frames).reset_index(drop=True)
        step = pd.Timedelta(minutes=10 if model == "jma_jaxa_himawari" else 15)
        rs = []
        for _, g in df.groupby(df["time_utc"].dt.date):                  # one series per probed day
            rs.append(clean_weather(g, source="satellite", averaging="instant", lat=LAT, lon=LON, step=step,
                                    source_table=f"weather:satellite {model}"))
        tot = {"name": f"satellite {model} ({len(rs)} probed days, native {int(step.total_seconds() // 60)}-min)",
               "source": "satellite", "rows_in": int(len(df)),
               "rows_clean": int(sum(len(r.frame) for r in rs)),
               "dropped_null_high_zenith": int(sum(r.record["satellite_dropped_high_zenith"] for r in rs)),
               "imputed": int(sum(r.record["hours_imputed"] for r in rs)),
               "quarantined": pd.Series([q["reason"] for r in rs for q in r.quarantine]).value_counts().to_dict()
               if any(r.quarantine for r in rs) else {},
               "night_rows_kept": int(sum(r.record["night_rows_kept"] for r in rs)),
               "rows_excluded_from_metrics": int(sum((~r.frame["in_metrics"]).sum() for r in rs))}
        out.append(tot)
    return out


def main() -> None:
    rec = load_clean()
    added = activity.backfill_record_quarantine("hit_2010")
    sources = {"measured_2010_record": {
        "name": "the 2010 record (record cleaner: flag, never delete)", "rows": len(rec),
        "quarantined_by_reason": rec.loc[rec["quality_flag"] != "", "quality_flag"].value_counts().to_dict(),
        "trainable": int(rec["is_trainable"].sum()), "provenance": counts(rec),
        "night_rows": 0, "note": "the record holds no night rows and no row below Gt = 100 W/m2 (min 100.0113)"}}
    sources["reanalysis"] = era5_2010()
    sources["forecast"] = forecasts()
    sources["satellite"] = satellite()
    recon = ROOT / "data" / "processed" / "reconstructed_pmax.csv"
    prov = {"clean_dataset (2010 record, tagged on read)": counts(rec),
            "reconstructed_pmax.csv (model gap-fill)": {"PREDICTED": int(len(pd.read_csv(recon)))} if recon.exists() else {},
            "activity store": activity.provenance_counts()}
    out = {"sources": sources, "provenance": prov, "quarantine_store": activity.quarantine_counts(),
           "quarantine_backfill_rows_added_this_run": added}
    (OUT / "audit.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: (v if k != "sources" else {s: (x if isinstance(x, list) else {kk: vv for kk, vv in x.items()
                                                                                       if kk != "provenance"})
                                                    for s, x in v.items()}) for k, v in out.items()},
                     indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
