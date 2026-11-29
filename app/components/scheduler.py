"""The forecast scheduler: replay over the measured record, or live, through ONE code path with an injected clock.

``now()`` is a dependency: ``ReplayClock`` walks the 2010 record in fixed steps (default hourly); ``SystemClock`` is
the wall clock. Nothing else differs. The scheduler makes MODEL calls only: it never calls the LLM or the agent,
and it never writes to ``artifacts/evaluation/`` (it writes the forecast archive in ``data/activity.db`` through
``app.components.activity``).

Per site:
* ``hit_2010`` (VALIDATED, Tier 1 measured): the trained short-horizon forecasters at 10 / 30 / 60 min from the
  measured history up to the issue time, with their intervals. Actuals come from the record once the target passes.
* any other site: the PVWatts chain on Tier 3 forecast weather (Open-Meteo GTI, the GTI experiment's decision),
  hourly targets only; sub-hourly horizons are refused by the horizon gate. No interval, no expected error.

Replay is idempotent: an (issue, target) already archived is neither recomputed nor re-inserted.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Iterator, Optional, Protocol

import numpy as np
import pandas as pd

from app.components import activity
from src.config import CFG

ALPHA = CFG.CONFORMAL_ALPHA
LIVE_HORIZON_HOURS = 24


class Clock(Protocol):
    def now(self) -> pd.Timestamp: ...


class SystemClock:
    def now(self) -> pd.Timestamp:
        return pd.Timestamp.now(tz="UTC")


@dataclass
class ReplayClock:
    """Walks [start, end] (UTC) in fixed steps. ``now()`` is the current step."""
    start: pd.Timestamp
    end: pd.Timestamp
    step: pd.Timedelta = pd.Timedelta(hours=1)
    _t: pd.Timestamp = field(init=False)

    def __post_init__(self):
        self.start, self.end = (pd.Timestamp(x).tz_convert("UTC") if pd.Timestamp(x).tzinfo else
                                pd.Timestamp(x).tz_localize("UTC") for x in (self.start, self.end))
        self._t = self.start

    def now(self) -> pd.Timestamp:
        return self._t

    def ticks(self) -> Iterator[pd.Timestamp]:
        while self._t <= self.end:
            yield self._t
            self._t = self._t + self.step


# --------------------------------------------------------------------------- the validated site (Tier 1)
def _record(site_id: str):
    from src.site_data import load_site_clean
    df = load_site_clean(site_id)
    return df.set_index(CFG.TIME_COL, drop=False).sort_index()


def issue_validated(now: pd.Timestamp, mode: str, horizons=CFG.FORECAST_HORIZONS, record=None,
                    site_id: str = None) -> tuple[list, list]:
    """hit_2010 at ``now`` (UTC): rows for each horizon, plus skips with their reason."""
    from src.predict import predict_forecast
    from src.registry import site_metadata
    from src.site_state import site_state
    sid = site_id
    meta = site_metadata(sid)
    off = meta["utc_offset_hours"]
    rec = _record(sid) if record is None else record
    local = now.tz_convert("UTC").tz_localize(None) + pd.Timedelta(hours=off)
    day = rec.loc[rec.index.normalize() == local.normalize()]
    hist = day.loc[day.index <= local]
    if hist.empty or hist.index[-1] != local:
        return [], [{"issue": activity.utc_iso(now), "reason": "no observation at the issue time"}]
    cols = [c for c in (CFG.TIME_COL, "irradiance", CFG.TARGET, "module_temp", "ambient_temp", "wind_speed",
                        "is_trainable") if c in hist.columns]
    rows, state = [], site_state(sid)
    for h in horizons:
        r = predict_forecast(hist[cols].reset_index(drop=True), h, site_id=sid)
        lo, hi = r.prediction_interval if r.prediction_interval else (None, None)
        rows.append(activity.forecast_row(
            mode=mode, site_id=sid, issue_time=now, target_time=now + pd.Timedelta(minutes=h),
            model_name=r.model_name, site_state=state, weather_tier="1", predicted_w=r.predicted_pmax,
            interval_low=lo, interval_high=hi, alpha=ALPHA if lo is not None else None, model_version=r.model_version,
            weather_source="measured", weather_resolution="native 10-min (on-site sensors)",
            grid_lat=meta["latitude"], grid_lon=meta["longitude"], grid_distance_km=0.0,
            notes="fallback: " + str(r.fallback_reason) if r.used_fallback else None, provenance="PREDICTED",
            in_metrics=1, cleaning_record=json.dumps(r.cleaning, default=str) if r.cleaning else None))
    return rows, []


def actuals_validated(now: pd.Timestamp, mode: str, record=None, targets: Optional[set] = None,
                      site_id: str = None) -> int:
    """Attach the measured power to archived hit_2010 targets that have passed (``targets``: the pending target
    ISO stamps; None = read every row still without an actual)."""
    from src.registry import site_metadata
    sid = site_id
    off = site_metadata(sid)["utc_offset_hours"]
    rec = _record(sid) if record is None else record
    if targets is None:
        p = activity.forecasts(sid, mode)
        targets = set() if p.empty else set(p.loc[p["actual_w"].isna(), "target_time_utc"].map(activity.utc_iso))
    due = sorted(t for t in targets if pd.Timestamp(t) <= now)
    if not due:
        return 0
    local = pd.DatetimeIndex([pd.Timestamp(t) for t in due]).tz_localize(None) + pd.Timedelta(hours=off)
    vals = rec[CFG.TARGET].reindex(local)
    got = {t: float(v) for t, v in zip(due, vals.to_numpy()) if pd.notna(v)}
    for t in due:                                         # due targets leave the pending set, measured or not
        targets.discard(t)
    return activity.attach_forecast_actuals(mode, sid, got, "measured (the site's own record)")


# --------------------------------------------------------------------------- remote sites (Tier 3, PVWatts)
def issue_remote(now: pd.Timestamp, site_id: str, mode: str = "live", horizons_min: Optional[list] = None) -> tuple[list, list]:
    """A registered remote site at ``now``: PVWatts on Open-Meteo forecast GTI, hourly targets. Sub-hourly horizons
    are refused (decorrelation), not computed."""
    import pvlib

    from src.registry import site_metadata
    from src.site_state import assert_own_model, model_for_site, permitted, pvwatts_live, site_state
    from src.weather import client as W
    from src.registry import replays_measured_record
    if replays_measured_record(site_id):
        raise ValueError(f"{site_id} replays its own measured record: it uses the Tier 1 path")
    meta = site_metadata(site_id)
    state = site_state(site_id)
    choice = model_for_site(site_id)
    if choice != "pvwatts":
        assert_own_model(site_id, site_id)                    # a VALIDATED remote site: only its own model
        raise NotImplementedError("no remote site is VALIDATED; its own model path is not built in this pass")
    skips = []
    for h in horizons_min or []:
        p = permitted(state, "3", int(h), remote=True)
        if not p.horizon_allowed:
            skips.append({"issue": activity.utc_iso(now), "horizon_min": int(h), "reason": p.refusals[-1]})
    issue_hour = now.floor("h")
    wx, stage = remote_weather(site_id, issue_hour, issue_hour + pd.Timedelta(hours=LIVE_HORIZON_HOURS + 1))
    targets = [t for t in pd.date_range(issue_hour + pd.Timedelta(hours=1), now + pd.Timedelta(hours=LIVE_HORIZON_HOURS),
                                        freq="h") if (t - now) >= pd.Timedelta(minutes=60)]   # horizon gate
    rows, refused = [], []
    for t in targets:
        a8 = stage.reject([t])
        if a8:                                                    # the cleaning layer refused this target hour
            refused.append({"issue": activity.utc_iso(now), "target": activity.utc_iso(t), "reason": a8["reason"],
                            "code": a8["code"]})
    ok = wx[wx["time_utc"].isin([t for t in targets if not any(r["target"] == activity.utc_iso(t) for r in refused)])]
    if ok.empty:
        return [], skips + refused + [{"issue": activity.utc_iso(now), "reason": "no target survived"}]
    p_w, _ = pvwatts_live(ok["gti"].fillna(0.0), ok["temp_air"], ok["wind_speed"], meta)
    note = ("assumed: " + ", ".join(meta.get("assumed") or [])) if meta.get("assumed") else None
    rec = {k: v for k, v in stage.record.items() if k != "quarantine_rows"}
    rows = [activity.forecast_row(
        mode=mode, site_id=site_id, issue_time=now, target_time=t, model_name="pvwatts_live",
        model_version=f"pvlib {pvlib.__version__}", site_state=state, weather_tier="3",
        predicted_w=float(pw), weather_source="Open-Meteo forecast (GTI, instant)",
        weather_resolution=str(r["resolution_kind"]), grid_lat=float(r["grid_lat"]), grid_lon=float(r["grid_lon"]),
        grid_distance_km=float(r["grid_distance_km"]), grid_elevation_m=float(r["grid_elevation_m"]),
        requested_elevation_m=None if meta.get("elevation_m") is None else float(meta["elevation_m"]), notes=note,
        provenance="PREDICTED", in_metrics=int(bool(r["in_metrics"])),                  # night kept, out of metrics
        cleaning_record=json.dumps({**rec, "target_provenance": r["provenance"]}, default=str))
        for (_, r), t, pw in zip(ok.iterrows(), ok["time_utc"], p_w)]
    return rows, skips + refused


def remote_weather(site_id: str, start_utc: pd.Timestamp, end_utc: pd.Timestamp, issue_hour=None, fault=None):
    """Tier 3 forecast weather for a registered remote site, through the ONE cleaning layer (src.cleaning.stage)
    before any derivation. Quarantine rows are persisted. Returns (cleaned canonical frame, StageResult)."""
    from src.cleaning.stage import clean_weather
    from src.registry import site_metadata
    from src.weather import client as W
    meta = site_metadata(site_id)
    issue_hour = issue_hour or pd.Timestamp.now(tz="UTC").floor("h")
    raw = W.fetch("forecast", meta["latitude"], meta["longitude"], start_utc.date(), end_utc.date(), averaging="instant",
                  tilt=meta["tilt"], azimuth_pvlib=meta["azimuth"], elevation=meta.get("elevation_m"),
                  issue_hour=pd.Timestamp(issue_hour).to_pydatetime(),
                  variables=("global_tilted_irradiance", "temperature_2m", "wind_speed_10m", "cloud_cover"))
    if fault is not None:                 # DEMO ONLY: a labelled fault injection applied BEFORE cleaning
        raw = fault(raw.copy())
    stage = clean_weather(raw, source="forecast", averaging="instant", lat=meta["latitude"], lon=meta["longitude"],
                          site_id=site_id, issue_time=issue_hour, source_table="weather:forecast (live)")
    activity.record_quarantine([{**q, "provenance": "FORECAST"} for q in stage.quarantine])
    wx = stage.frame.merge(raw[["time_utc", "resolution_kind", "grid_lat", "grid_lon", "grid_elevation_m",
                                "grid_distance_km"]], on="time_utc", how="left", suffixes=("", "_raw"))
    for c in ("grid_lat", "grid_lon"):
        if f"{c}_raw" in wx:
            wx[c] = wx[f"{c}_raw"]
    return wx, stage


# --------------------------------------------------------------------------- the loop
def current_model_version(site_id: str, horizons=CFG.FORECAST_HORIZONS) -> Optional[str]:
    """The model version the next replay rows would carry (the site's own short-horizon forecaster)."""
    from src.predict import _model, forecast_model
    try:
        return str(_model(forecast_model(horizons[0], site_id), site_id)[1].get("model_version"))
    except (FileNotFoundError, KeyError):
        return None


def run(clock: Clock, site_id: str, mode: str, horizons=CFG.FORECAST_HORIZONS) -> dict:
    """Issue at every tick of ``clock`` (one tick for a SystemClock), attach passed actuals, return counts.

    Idempotent PER MODEL VERSION: an issue time already archived under the current version is skipped; one archived
    only under a superseded version is issued again as new rows (a backfill), and the old rows are never touched.
    Every run is recorded (``replay_runs``), with ``completed = 0`` when it raised."""
    started = activity.utc_iso(pd.Timestamp.now(tz="UTC"))
    out = {"issued": 0, "inserted": 0, "skipped": 0, "actuals_attached": 0, "skip_examples": []}
    version, err = None, None
    try:
        version = current_model_version(site_id, horizons)
        out = _run(clock, site_id, mode, horizons, version)
        return out
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        rng = (getattr(clock, "start", None), getattr(clock, "end", None))
        activity.record_replay_run({
            "site_id": site_id, "mode": mode, "started_at": started,
            "ended_at": activity.utc_iso(pd.Timestamp.now(tz="UTC")),
            "range_start_utc": activity.utc_iso(rng[0]) if rng[0] is not None else None,
            "range_end_utc": activity.utc_iso(rng[1]) if rng[1] is not None else None,
            "model_version": version, "issued": out["issued"], "inserted": out["inserted"],
            "actuals_attached": out["actuals_attached"], "completed": 0 if err else 1, "error": err})


def _run(clock: Clock, site_id: str, mode: str, horizons, version: Optional[str]) -> dict:
    ticks = clock.ticks() if hasattr(clock, "ticks") else iter([clock.now()])
    from src.registry import replays_measured_record
    tier1 = replays_measured_record(site_id)          # a property of the site, never its name
    rec = _record(site_id) if tier1 else None
    done, pending = set(), set()
    if tier1:
        prev = activity.forecasts(site_id, mode)
        if not prev.empty:
            same = prev["model_version"].astype(str) == str(version)
            done = set(prev.loc[same, "issue_time_utc"].map(activity.utc_iso))
            pending = set(prev.loc[prev["actual_w"].isna(), "target_time_utc"].map(activity.utc_iso))
    inserted = issued = skipped = attached = 0
    skips = []
    for now in ticks:
        if tier1:
            if activity.utc_iso(now) in done:                 # idempotent under this version: never recomputed
                continue
            rows, sk = issue_validated(now, mode, horizons, rec, site_id)
        else:
            rows, sk = issue_remote(now, site_id, mode, list(horizons))
        issued += len(rows)
        skipped += len(sk)
        skips += sk[:5]
        inserted += activity.append_forecasts(rows)
        if tier1:
            pending |= {r["target_time_utc"] for r in rows}
            attached += actuals_validated(now, mode, rec, pending, site_id)
    if tier1 and hasattr(clock, "ticks"):
        attached += actuals_validated(clock.end + pd.Timedelta(hours=2), mode, rec, pending, site_id)   # targets just past the end
    return {"issued": issued, "inserted": inserted, "skipped": skipped, "actuals_attached": attached,
            "skip_examples": skips}
