"""A forecast for a resolved target: the next hour, a day (tomorrow), a past day of the record.

``forecast_target(site_id, request, granularity)`` resolves the request with ``src.targets.resolve_target`` (the
same resolver the agent's forecast tool uses) and returns one result dict. What it may contain follows the gates:

* tier 1 (hit_2010 inside 2010): read from the replay archive. An hour carries the model's own interval; a day, week
  or month carries the interval calibrated on that granularity's own residuals (leave-one-period-out), or A7.
* tier 3 (forecast weather): computed now. NO expected-error figure and NO interval of any kind: day-ahead error on
  Tier 3 has never been measured, and the Tier 1 -> Tier 2 penalty (4.6x) is not a day-ahead number.
* a daily total is an aggregate of hourly values that pass the cleaning layer's metric gate, with the daily-energy
  caveat attached.

Refusals come back as data, never as exceptions: beyond the source horizon, a granularity the site cannot support,
and A8 when the target window fails cleaning. A weather service that cannot be reached is NOT a refusal: it comes
back under ``error`` (a different surface, never counted with refusals).
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import pandas as pd

from app.components import aggregates as AG
from src.config import CFG

ADJ = AG.ADJ
NO_TIER3_ERROR = ("No expected error and no interval: day-ahead error on Tier 3 forecast weather has never been "
                  "measured (archived forecast runs do not reach 2010), and the Tier 1 → Tier 2 penalty (4.6×) is not "
                  "a day-ahead figure.")


def forecast_target(site_id: str, request, granularity: Optional[str] = None, *, now=None,
                    alpha: float = CFG.CONFORMAL_ALPHA, fault: Optional[Callable] = None,
                    future_only: bool = False) -> dict:
    from src.registry import site_metadata
    from src.site_state import site_state
    from src.targets import TargetRefused, resolve_target
    meta = site_metadata(site_id)
    out = {"site_id": site_id, "request": str(request), "state": site_state(site_id), "fault_injected": fault is not None}
    try:
        tg = resolve_target(request, meta, now=now, granularity=granularity)
    except TargetRefused as e:
        return {**out, "refused": e.to_dict(), "echo": e.detail.get("echo")}
    out.update(target=tg.to_dict(), echo=tg.echo, tier=tg.tier, granularity=tg.granularity)
    if future_only:
        issued = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
        if issued.tzinfo is None:
            issued = issued.tz_localize("UTC")
        if tg.tier == "1" or pd.Timestamp(tg.start_utc) <= issued:
            return {**out, "refused": {"kind": "not_future",
                    "reason": "Select a future period outside the uploaded record. For past dates, use Archive."}}
    if tg.tier == "1":
        return {**out, **_from_record(site_id, tg, alpha)}
    return {**out, **_forecast_weather(site_id, meta, tg, now, fault)}


def _from_record(site_id: str, tg, alpha: float) -> dict:
    start = pd.Timestamp(tg.start_utc)
    end = pd.Timestamp(tg.end_utc)
    if tg.granularity in ("hour", "sub_hourly"):
        h = 60 if tg.granularity == "hour" else 10
        s = AG.series(site_id, "replay", h)
        if s.empty:
            return {"refused": {"kind": "no_record", "reason": "the replay archive is empty"}}
        row = s[(s["target_time_utc"] >= start) & (s["target_time_utc"] < end)]
        if row.empty:
            return {"refused": {"kind": "no_record", "reason": "no forecast was issued for this target in the replay "
                                                               "over the measured record (night, or a gap in 2010)"}}
        r = row.iloc[0]
        return {"value": None if pd.isna(r["predicted_w"]) else float(r["predicted_w"]), "unit": "W",
                "interval": None if pd.isna(r["interval_low"]) else [float(r["interval_low"]), float(r["interval_high"])],
                "interval_basis": "the model's own 90 % interval (Tier 1, measured history)",
                "actual": None if pd.isna(r["actual_w"]) else float(r["actual_w"]), "model": r["model_name"],
                "horizon_min": int(r["horizon_min"]), "source": "replay over the measured record"}
    a = AG.aggregate(site_id, "replay", tg.granularity, alpha)
    rows = a["rows"]
    from src.registry import site_metadata as _meta
    local = start.tz_convert("UTC").tz_localize(None) + pd.Timedelta(hours=_meta(site_id).get("utc_offset_hours") or 0)
    hit = (rows[(rows["period"] == local.normalize()) & (rows["model_version"] == a["metric_version"])]
           if len(rows) else rows)                       # the current model version's row: versions never mixed
    if hit.empty:
        return {"refused": {"kind": "no_record", "reason": f"no paired hours for this {tg.granularity} in the record"}}
    r = hit.iloc[0]
    res = {"value": float(r["predicted_wh"]), "unit": "Wh", "actual": float(r["actual_wh"]), "hours": int(r["hours"]),
           "caveat": AG.caveat(site_id), "model_version": a["metric_version"],
           "source": "replay over the measured record (60-min horizon)",
           "n_calibration": a.get("n_calibration")}
    if tg.granularity == "day":                      # the hours behind the total, each with the model's own interval
        s = AG.series(site_id, "replay", 60)
        win = s[(s["target_time_utc"] >= start) & (s["target_time_utc"] < end)] if len(s) else s
        res["hourly"] = [{"local": str(t), "value": _f(v), "low": _f(lo), "high": _f(hi), "actual": _f(act)}
                         for t, v, lo, hi, act in zip(win.get("local", []), win.get("predicted_w", []),
                                                      win.get("interval_low", []), win.get("interval_high", []),
                                                      win.get("actual_w", []))]
    if a["a7"]:
        res.update(interval=None, a7=a["a7"])
    else:
        res.update(interval=[float(r["interval_low_wh"]), float(r["interval_high_wh"])],
                   interval_basis=f"split conformal on {ADJ[tg.granularity]} residuals, leave-one-out, "
                                  f"{a['n_calibration']} calibration {tg.granularity}s; never summed hourly bounds")
    return res


def _forecast_weather(site_id: str, meta: dict, tg, now, fault) -> dict:
    start, end = pd.Timestamp(tg.start_utc), pd.Timestamp(tg.end_utc)
    issue = pd.Timestamp(now or pd.Timestamp.now(tz="UTC"))
    issue = issue.tz_localize("UTC") if issue.tzinfo is None else issue.tz_convert("UTC")
    hours = list(pd.date_range(start.ceil("h"), end - pd.Timedelta(minutes=1), freq="h")) or [start.ceil("h")]
    base = {"interval": None, "expected_error": None, "interval_absent_reason": NO_TIER3_ERROR,
            "tier_note": "Tier 3 forecast weather"}
    from src.registry import replays_measured_record, site_metadata
    if replays_measured_record(site_id):
        from src.predict import predict_day_profile, predict_dayahead
        geo = {k: site_metadata(site_id)[k] for k in ("latitude", "longitude", "tilt", "azimuth")}
        off = site_metadata(site_id)["utc_offset_hours"]
        if tg.granularity == "hour":
            r = predict_dayahead(start.tz_convert("UTC").tz_localize(None) + pd.Timedelta(hours=off),
                                 now=issue.to_pydatetime(), **geo)
            if r.fallback_reason == "input_data_rejected":
                return {**base, "a8": (r.cleaning or {}).get("a8")}
            return {**base, "value": r.predicted_pmax, "unit": "W", "model": r.model_name,
                    "cleaning": _slim(r.cleaning)}
        local_day = start.tz_convert("UTC").tz_localize(None) + pd.Timedelta(hours=off)
        if tg.granularity in ("week", "month"):          # a total of daily totals on forecast weather: no interval
            days = pd.date_range(local_day.normalize(), end.tz_convert("UTC").tz_localize(None)
                                 + pd.Timedelta(hours=off) - pd.Timedelta(minutes=1), freq="D")
            total, hours = 0.0, 0
            for d in days:
                prof = predict_day_profile(d, now=issue.to_pydatetime(), **geo)
                if prof.attrs.get("a8"):
                    return {**base, "a8": prof.attrs["a8"]}
                if prof.empty:
                    return {**base, "error": {"kind": "weather_unavailable", "reason": prof.attrs.get("error", "")}}
                total += prof.attrs["energy"]["wh"] or 0.0
                hours += prof.attrs["energy"]["hours_counted"]
            return {**base, "value": total, "unit": "Wh", "hours": hours, "caveat": AG.caveat(site_id), "days": len(days)}
        prof = predict_day_profile(local_day.normalize(), now=issue.to_pydatetime(), **geo)
        if prof.attrs.get("a8"):
            return {**base, "a8": prof.attrs["a8"]}
        if prof.empty:
            return {**base, "error": {"kind": "weather_unavailable", "reason": prof.attrs.get("error", "no forecast")}}
        e = prof.attrs["energy"]
        return {**base, "value": e["wh"], "unit": "Wh", "hours": e["hours_counted"], "caveat": AG.caveat(site_id),
                "model": prof.attrs.get("model_name"), "energy_excludes": e["excludes"],
                "hourly": [{"local": str(t), "value": _f(v), "low": None, "high": None, "actual": None}
                           for t, v in zip(prof[CFG.TIME_COL], prof["predicted_pmax"])]}
    from app.components.scheduler import remote_weather
    from src.site_state import pvwatts_live
    wx, stage = remote_weather(site_id, start.floor("D"), end + pd.Timedelta(hours=1), issue_hour=issue.floor("h"),
                               fault=fault)
    a8 = stage.reject(hours if tg.granularity == "hour" else None) or (
        stage.reject([h for h in hours if h in set(wx.loc[wx["in_metrics"], "time_utc"])]) if tg.granularity == "day"
        else None)
    if a8:
        return {**base, "a8": a8, "cleaning": _slim(stage.record)}
    win = wx[(wx["time_utc"] >= start) & (wx["time_utc"] < end + (pd.Timedelta(hours=1) if tg.granularity == "hour"
                                                                   else pd.Timedelta(0)))]
    p, _ = pvwatts_live(win["gti"].fillna(0.0), win["temp_air"], win["wind_speed"], meta)
    win = win.assign(power_w=p)
    g = wx.iloc[0] if len(wx) else {}
    prov = {"grid_lat": float(g.get("grid_lat", np.nan)), "grid_lon": float(g.get("grid_lon", np.nan)),
            "grid_distance_km": float(g.get("grid_distance_km", np.nan)),
            "grid_elevation_m": float(g.get("grid_elevation_m", np.nan)), "requested_elevation_m": meta.get("elevation_m"),
            "resolution": str(g.get("resolution_kind", ""))}
    if tg.granularity == "hour":
        at = win[win["time_utc"] == hours[0]]
        return {**base, "value": float(at["power_w"].iloc[0]) if len(at) else None, "unit": "W",
                "label": "physics estimate, uncalibrated", "model": "pvwatts_live", "provenance": prov,
                "cleaning": _slim(stage.record), "assumed": meta.get("assumed")}
    counted = win[win["in_metrics"]]
    off = meta.get("utc_offset_hours", 0)
    return {**base, "value": float(counted["power_w"].sum()), "unit": "Wh", "hours": int(len(counted)),
            "caveat": AG.caveat(site_id), "label": "physics estimate, uncalibrated", "model": "pvwatts_live",
            "provenance": prov,
            "cleaning": _slim(stage.record), "assumed": meta.get("assumed"),
            "hourly": [{"local": str(pd.Timestamp(t).tz_localize(None) + pd.Timedelta(hours=off)), "value": _f(v),
                        "low": None, "high": None, "actual": None} for t, v in zip(win["time_utc"], win["power_w"])]}


def _f(v) -> Optional[float]:
    return None if v is None or pd.isna(v) else float(v)


def _slim(rec: Optional[dict]) -> Optional[dict]:
    return None if not rec else {k: v for k, v in rec.items() if k != "quarantine_rows"}
