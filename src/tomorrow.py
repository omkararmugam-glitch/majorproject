"""Tomorrow: rows that exist nowhere in the upload. The FORECAST mode of the Forecast page (Replay is the other one).

    1. the grid    tomorrow's timestamps, built from the site's time zone (nothing else in the system creates a
                   timestamp a dataset does not contain), at the dataset's own interval where the weather source
                   can serve it, else hourly, and the record says which
    2. the weather the forecast source asked for FUTURE times at the site's confirmed coordinates: plane-of-array
                   irradiance at the site's tilt and azimuth (pvlib convention, converted once in the weather
                   client), air temperature and wind; cell temperature derived
    3. the model   the site's own performance model, row by row (src.predict.predict_conditional: its validity
                   domain and its split-conformal interval)

Each row: timestamp, predicted power, interval low / high, status, weather tier, weather source.
    out_of_domain       outside the model's validity domain: no number at all
    no_valid_interval   a point value; the regime's calibration sample is below (1 - alpha) / alpha (A7): no interval
    night               the sun is below the horizon: 0 W by physics, not by the model
    no_weather          the source served no value for this time
    predicted           a number and its interval
There is no actual column (tomorrow has not happened) and no expected-error figure (Tier 3 error has never been
measured on this project's data). The interval is the model's own, given the weather: forecast-weather error is
not in it, and every output says so.

The azimuth is checked on every call, two ways, before anything is predicted: the source's plane-of-array values
against pvlib's own transposition of the source's horizontal components at the site's azimuth, and the clear-sky
plane-of-array peak for the day against the site's own recent measured peak. A south-facing array modelled as
north-facing fails both, and the forecast is refused, not drawn.

Finally, and always: no output date may be a date the uploaded record contains. If one is, this would be a replay
under a forecast's name, and it raises.
"""
from __future__ import annotations

from datetime import UTC, date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

from src.config import CFG

STATUSES = ("predicted", "no_valid_interval", "out_of_domain", "night", "no_weather")
COLUMNS = ("timestamp", "predicted_power_w", "interval_low", "interval_high", "status", "weather_tier",
           "weather_source")
TRANSPOSITION_TOLERANCE = (0.8, 1.25)     # source POA / pvlib POA, daylight sum: a flipped azimuth is far outside
CLEARSKY_TOLERANCE = 0.30                 # clear-sky POA peak vs the site's own recent measured peak
RECENT_DAYS = 30
INTERVAL_NOTE = ("the model's own split-conformal interval given the weather; forecast-weather error is not in it "
                 "(matched forecast errors are tracked separately in My Sites)")


class ForecastRefused(Exception):
    def __init__(self, kind: str, reason: str):
        super().__init__(reason)
        self.kind, self.reason = kind, reason


def site_zone(meta: dict):
    """(tzinfo, label) from the site's IANA zone, else its fixed UTC offset; refused without either."""
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
    if meta.get("timezone"):
        try:
            z = ZoneInfo(meta["timezone"])
            return z, z.key
        except (ZoneInfoNotFoundError, ValueError):
            pass
    off = meta.get("utc_offset_hours")
    if off is None:
        raise ForecastRefused("no_timezone", "the site's time zone is not known (not in its file, not confirmed), so "
                                             "'tomorrow' cannot be placed on its clock: confirm it on Sites")
    h = float(off)
    return timezone(timedelta(hours=h)), f"UTC{'+' if h >= 0 else '-'}{int(abs(h)):02d}:{int(abs(h) % 1 * 60):02d}"


def record_dates(site_id: str, *, record=None) -> set:
    """The calendar dates (site clock) the uploaded record contains."""
    from src.site_data import load_site_clean
    rec = load_site_clean(site_id) if record is None else record
    t = pd.to_datetime(rec[CFG.TIME_COL])
    return set(t.dt.normalize().drop_duplicates().dt.date)


def native_minutes(site_id: str, *, record=None) -> float:
    from src.site_data import load_site_clean
    rec = load_site_clean(site_id) if record is None else record
    t = pd.to_datetime(rec[CFG.TIME_COL])
    if not t.is_monotonic_increasing:
        t = t.sort_values()
    d = t.diff().dt.total_seconds().dropna()
    return float(d[d > 0].median() / 60.0) if len(d) else 60.0


def grid(day: date, tz, minutes: float) -> tuple[pd.DatetimeIndex, int, str]:
    """Tomorrow's timestamps on the site's clock: (tz-aware local times, step minutes, which step and why). The
    dataset's own step when it is sub-hourly and a multiple of 15 min (the source's finest), else hourly."""
    if minutes < 60 and minutes >= 15 and float(minutes) % 15 == 0:
        step, why = int(minutes), f"the dataset's own {int(minutes)}-min step (the source serves 15-min values)"
    elif minutes < 60:
        step, why = 60, f"hourly: the dataset's {minutes:g}-min step is finer than the source's 15-min values"
    else:
        step, why = 60, "hourly, the dataset's own step"
    start = pd.Timestamp(datetime(day.year, day.month, day.day), tz=tz)
    end = pd.Timestamp(day + timedelta(days=1), tz=tz)
    t = pd.date_range(start, end, freq=f"{step}min", inclusive="left")
    return t, step, why


def _weather(meta: dict, kind: str, t_local: pd.DatetimeIndex, issue_hour) -> tuple[pd.DataFrame, str]:
    """Forecast weather at exactly the grid's times (UTC), from the source's 15-min series (so a half-hour zone's
    hour marks are served values, not shifted ones)."""
    from src.weather import client as W
    t_utc = t_local.tz_convert("UTC")
    vars_ = (("global_tilted_irradiance",) if kind == "poa" else ()) + (
        "shortwave_radiation", "direct_normal_irradiance", "diffuse_radiation", "temperature_2m", "wind_speed_10m")
    wx = W.fetch("forecast", float(meta["latitude"]), float(meta["longitude"]), t_utc.min().date(), t_utc.max().date(),
                 averaging="instant", tilt=meta.get("tilt") if kind == "poa" else None,
                 azimuth_pvlib=meta.get("azimuth") if kind == "poa" else None, variables=vars_,
                 elevation=meta.get("altitude_m"), issue_hour=issue_hour, resolution="15min")
    from src.weather import WeatherUnavailable
    if wx["time_utc"].duplicated().any():
        raise WeatherUnavailable("Multiple weather readings for the same forecast time.")
    wx = wx.set_index("time_utc").reindex(t_utc)
    kind_txt = str(wx["resolution_kind"].dropna().iloc[0]) if wx["resolution_kind"].notna().any() else "15-min"
    return wx.reset_index(names="time_utc"), kind_txt


def azimuth_check(meta: dict, wx: pd.DataFrame, site_id: str, *, record=None) -> dict:
    """Two checks of the array's orientation on this call's own data (see the module docstring)."""
    import pvlib
    lat, lon, tilt, az = (float(meta[k]) for k in ("latitude", "longitude", "tilt", "azimuth"))
    t = pd.DatetimeIndex(wx["time_utc"])
    loc = pvlib.location.Location(lat, lon, tz="UTC", altitude=float(meta.get("altitude_m") or 0.0))
    sp = loc.get_solarposition(t)
    day = (sp["apparent_elevation"] > 5).to_numpy()

    def poa(ghi, dni, dhi, azimuth):
        return pvlib.irradiance.get_total_irradiance(tilt, azimuth, sp["apparent_zenith"], sp["azimuth"],
                                                     dni, ghi, dhi)["poa_global"].to_numpy(float)
    out: dict = {"tilt": tilt, "azimuth_pvlib": az}
    mine = poa(wx["ghi"].to_numpy(float), wx["dni"].to_numpy(float), wx["dhi"].to_numpy(float), az)
    src = wx["gti"].to_numpy(float)
    ok = day & np.isfinite(mine) & np.isfinite(src)
    if ok.sum() >= 3 and np.nansum(mine[ok]) > 0:
        r = float(np.nansum(src[ok]) / np.nansum(mine[ok]))
        out["source_vs_pvlib"] = {"ratio": r, "pass": TRANSPOSITION_TOLERANCE[0] <= r <= TRANSPOSITION_TOLERANCE[1],
                                  "what": "the source's plane-of-array sum over daylight / pvlib's transposition of "
                                          "the source's GHI, DNI and DHI at the site's azimuth"}
    cs = loc.get_clearsky(t)
    clear = poa(cs["ghi"], cs["dni"], cs["dhi"], az)
    flipped = poa(cs["ghi"], cs["dni"], cs["dhi"], (az + 180.0) % 360.0)
    from src.site_data import load_site_clean
    rec = load_site_clean(site_id) if record is None else record
    tt = pd.to_datetime(rec[CFG.TIME_COL])
    recent = pd.to_numeric(rec.loc[tt >= tt.max() - pd.Timedelta(days=RECENT_DAYS), "irradiance"], errors="coerce")
    peak = float(recent.quantile(0.99)) if recent.notna().any() else None
    c_pk, f_pk = float(np.nanmax(clear)), float(np.nanmax(flipped))
    out["clearsky_vs_record"] = {
        "clearsky_peak_w_m2": c_pk, "flipped_azimuth_peak_w_m2": f_pk, "recent_measured_peak_w_m2": peak,
        "pass": None if peak is None else bool(abs(c_pk - peak) <= CLEARSKY_TOLERANCE * peak
                                               and (tilt == 0 or abs(c_pk - peak) < abs(f_pk - peak))),
        "what": f"tomorrow's clear-sky plane-of-array peak at the site's azimuth, and at the opposite azimuth, against "
                f"the 99th percentile of the site's own measured irradiance over its last {RECENT_DAYS} days"}
    out["pass"] = all(v.get("pass") is not False for v in out.values() if isinstance(v, dict))
    return out


def forecast_day(site_id: str, day: date | None = None, now: datetime | None = None) -> pd.DataFrame:
    """Tomorrow's rows for ``site_id`` (or ``day``, which must be a date the record does not contain)."""
    from src.predict import _irradiance_kind, predict_conditional
    from src.registry import has_model, site_metadata
    from src.site_state import has_geographic_coordinates
    from src.solar import module_temperature
    meta = site_metadata(site_id)
    if not has_geographic_coordinates(meta):
        raise ForecastRefused("no_coordinates", "this site's location is neither read from its file nor confirmed by "
                                                "a person, so no weather can be fetched for tomorrow: confirm it on "
                                                "Sites")
    if not has_model("conditional_env", site_id):
        raise ForecastRefused("no_model", f"{site_id} has no trained performance model")
    tz, tz_label = site_zone(meta)
    now = pd.Timestamp(now or datetime.now(UTC))
    now = now.tz_localize("UTC") if now.tzinfo is None else now
    today = now.tz_convert(tz).date()
    day = day or today + timedelta(days=1)
    from src.site_data import load_site_clean
    record = load_site_clean(site_id)
    seen = record_dates(site_id, record=record)
    if day in seen:
        raise ForecastRefused("in_record", f"{day} is in the uploaded record: predicting it would be a replay, not a "
                                           "forecast. The Replay tab scores the record's own days")
    if day <= today:
        raise ForecastRefused("not_future", f"{day} must be after today ({today} in {tz_label})")
    kind = _irradiance_kind({"site_id": site_id}) or "ghi"
    if kind == "poa" and (meta.get("tilt") is None or meta.get("azimuth") is None):
        raise ForecastRefused("geometry", "the model was trained on plane-of-array irradiance but the site's tilt and "
                                          "azimuth are not known: confirm them on Sites")
    t_local, step, step_why = grid(day, tz, native_minutes(site_id, record=record))
    wx, res_kind = _weather(meta, kind, t_local, now.floor("h"))
    check = azimuth_check(meta, wx, site_id, record=record) if kind == "poa" else {"pass": True, "note": "horizontal irradiance: "
                                                                    "no orientation involved"}
    if not check["pass"]:
        raise ForecastRefused("azimuth_check", f"the array's orientation does not check out, so nothing is predicted: "
                                               f"{check}")
    import pvlib
    elev = pvlib.solarposition.get_solarposition(pd.DatetimeIndex(wx["time_utc"]), float(meta["latitude"]),
                                                 float(meta["longitude"]))["apparent_elevation"].to_numpy()
    irr = wx["gti" if kind == "poa" else "ghi"].to_numpy(float)
    tamb, ws = wx["temp_air"].to_numpy(float), wx["wind_speed"].to_numpy(float)
    available = np.isfinite(irr) & np.isfinite(tamb) & np.isfinite(ws) & (ws >= 0)
    if (elev > 0).any() and not (available & (elev > 0)).any():
        from src.weather import WeatherUnavailable
        raise WeatherUnavailable("No complete daylight weather for this forecast date.")
    cell = module_temperature(np.clip(irr, 0, None), tamb, np.where(available, ws, np.nan))
    source = f"Open-Meteo forecast API ({res_kind}), issued {now.floor('h'):%Y-%m-%d %H:00} UTC"
    rows = []
    for i, t in enumerate(t_local):
        r = {"timestamp": t.isoformat(), "predicted_power_w": None, "interval_low": None, "interval_high": None,
             "weather_tier": "3 · forecast", "weather_source": source, "irradiance_w_m2": irr[i],
             "ambient_temp_c": tamb[i], "cell_temp_c": cell[i], "wind_speed_m_s": ws[i], "note": ""}
        if not available[i] or not np.isfinite(cell[i]):
            r.update(status="no_weather", note="the source served no value for this time")
        elif elev[i] <= 0:
            r.update(status="night", predicted_power_w=0.0, note="sun below the horizon: 0 W by physics")
        else:
            p = predict_conditional(max(float(irr[i]), 0.0), float(cell[i]), float(tamb[i]), float(ws[i]),
                                    site_id=site_id)
            if p.predicted_pmax is None or not np.isfinite(p.predicted_pmax) or not p.in_domain:
                r.update(status="out_of_domain",
                         note="outside the validity domain: " + ", ".join(str(getattr(x, "value", x))
                                                                          for x in p.ood_reasons))
            elif p.prediction_interval is None:
                r.update(status="no_valid_interval", predicted_power_w=float(p.predicted_pmax),
                         note="calibration sample below (1 - alpha) / alpha for this regime (A7)")
            else:
                lo, hi = p.prediction_interval
                r.update(status="predicted", predicted_power_w=float(p.predicted_pmax), interval_low=float(lo),
                         interval_high=float(hi))
        rows.append(r)
    out = pd.DataFrame(rows)
    out = out[list(COLUMNS) + [c for c in out.columns if c not in COLUMNS]]
    out_dates = {pd.Timestamp(x).date() for x in out["timestamp"]}
    if out_dates & seen:                       # the one check that was missing: a forecast is never a replay
        raise RuntimeError(f"forecast output falls on dates the uploaded record contains: {sorted(out_dates & seen)}")
    out.attrs.update(site_id=site_id, day=str(day), timezone=tz_label, step_minutes=step, step_why=step_why,
                     azimuth_check=check, interval_note=INTERVAL_NOTE, issued_utc=str(now.floor("min")),
                     record_last_date=str(max(seen)) if seen else None, mode="Forecast",
                     irradiance_kind=kind)
    return out
