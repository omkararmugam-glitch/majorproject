"""Energy out to a month, as a ladder of rungs: each day says where its number came from.

    rung "forecast"        days 1-7    forecast weather; its weather error MEASURED (archived forecast runs)
    rung "forecast_late"   days 8-N    forecast weather the source still serves (N = its last full day); skill
                                       declines and is not measured: its weather error is bounded by climatology
    rung "climatology"     days N+1..  there is no forecast, and none is pretended: the same calendar days in the
                                       last 15-20 years of the Open-Meteo archive (ERA5)

Forecast weather is never extrapolated past the last day the source serves (``src.targets.source_horizon``, asked
of the source itself, not a constant). One archive fetch per site gives both the climatological expectation and
the interannual variability; it is cached on disk by the weather client (the request key holds the years).

Energy, on every rung, is the site's own trained performance model (``conditional_env``) on the weather of that
rung: one model, so the rungs differ only in their weather. Nothing here trains, refits or verifies a model.

Uncertainty: every component is a separate sigma with its origin, combined by root-sum-of-squares (never by adding
interval bounds); P90 = P50 - 1.2816 sigma, P99 = P50 - 2.3263 sigma.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd

from src.config import CFG

HORIZON_MAX_DAYS = 31                 # past this the calendar window is not "the next month": refused
CLIMATOLOGY_YEARS = 20
CLIMATOLOGY_MIN_YEARS = 15
SKILL_MAX_LEAD = 7                    # the previous-runs archive keeps runs up to 7 days before the valid day
SKILL_WINDOW_DAYS = 60
ERA5_LAG_DAYS = 7                     # the archive's recent days are still being filled
MIN_MODEL_DAYS = 3
Z90, Z99 = 1.2816, 2.3263
MODEL = "conditional_env"
PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
RUNG_LABEL = {"forecast": "forecast weather", "forecast_late": "forecast weather, declining skill",
              "climatology": "climatology"}
BUILDABLE = ("irradiance", "wind_speed", "ambient_temp", "module_temp", "temp_delta", "gt_x_temp")


class MonthRefused(Exception):
    """A month view that cannot be given honestly; ``kind`` and ``reason`` are shown as they are."""

    def __init__(self, kind: str, reason: str):
        super().__init__(reason)
        self.kind, self.reason = kind, reason


# --------------------------------------------------------------------------- energy from weather
@dataclass
class EnergyModel:
    site_id: str
    irradiance: str                   # "ghi" or "gti": the canonical weather column the model was trained on
    features: list
    model: object
    bounds: tuple
    version: str
    utc_offset: float
    tilt: float | None = None
    azimuth: float | None = None

    def power(self, wx: pd.DataFrame) -> np.ndarray:
        """Hourly power (W) from canonical weather rows (``src.weather.client``); NaN where an input is missing."""
        from src.solar import module_temperature
        irr = pd.to_numeric(wx[self.irradiance], errors="coerce").clip(lower=0)
        tamb, ws = pd.to_numeric(wx["temp_air"], errors="coerce"), pd.to_numeric(wx["wind_speed"], errors="coerce")
        cols = {"irradiance": irr, "wind_speed": ws, "ambient_temp": tamb}
        from src.features import PHYSICAL_FEATURES, add_physical_features
        if any(f in self.features for f in ("module_temp", *PHYSICAL_FEATURES)):
            cols["module_temp"] = pd.Series(module_temperature(irr, tamb, ws), index=wx.index)
        x = add_physical_features(pd.DataFrame(cols))[self.features].reset_index(drop=True)
        ok = x.notna().all(axis=1).to_numpy()
        p = np.full(len(x), np.nan)
        if ok.any():
            p[ok] = self.model.predict(x[ok])
        lo, hi = self.bounds
        p = np.clip(p, lo, hi if hi is not None else None)
        p[(irr < CFG.NIGHT_IRRADIANCE_W).to_numpy() & ok] = 0.0     # night: no output (the model's own floor aside)
        return p

    def daily_wh(self, wx: pd.DataFrame) -> pd.Series:
        """Energy per site-local day (Wh) from hourly rows: each hourly value held for its hour. Only days with all
        24 hours present count; a part day is not a day."""
        if wx.empty:
            return pd.Series(dtype=float)
        p = pd.Series(self.power(wx), index=wx.index)
        t = pd.to_datetime(wx["time_utc"], utc=True).dt.tz_localize(None) + pd.Timedelta(hours=self.utc_offset)
        day = t.dt.normalize()
        g = pd.DataFrame({"day": day, "p": p}).groupby("day")["p"]
        n, s = g.count(), g.sum()
        out = s[n == 24]
        out.index = pd.DatetimeIndex(out.index).date
        return out.astype(float)


def energy_model(site_id: str, meta: dict) -> EnergyModel:
    from src.predict import _irradiance_kind, _model
    from src.registry import has_model
    if not has_model(MODEL, site_id):
        raise MonthRefused("no_model", f"{site_id} has no trained performance model ({MODEL}) to turn weather into "
                                       "energy: upload its dataset on Data")
    model, mm = _model(MODEL, site_id)
    kind = _irradiance_kind({"site_id": site_id})
    if kind is None:
        raise MonthRefused("irradiance_kind", "the kind of irradiance the model was trained on (plane of array or "
                                              "horizontal) was not fitted for this site, so weather cannot be matched "
                                              "to it")
    tilt, az = meta.get("tilt"), meta.get("azimuth")
    if kind == "poa" and (tilt is None or az is None):
        raise MonthRefused("geometry", "the model was trained on plane-of-array irradiance but the site's tilt and "
                                       "azimuth are not known, so the weather source cannot give that irradiance")
    feats = list(mm.get("features") or [])
    other = [f for f in feats if f not in BUILDABLE]
    if not feats or other:
        raise MonthRefused("features", f"the model needs inputs no weather source gives: {', '.join(other)}")
    b = mm.get("power_bounds") or [0.0, None]
    return EnergyModel(site_id, "gti" if kind == "poa" else "ghi", feats, model,
                       (float(b[0] or 0.0), None if b[1] is None else float(b[1])), str(mm.get("model_version")),
                       float(meta.get("utc_offset_hours") or 0.0), tilt, az)


def _variables(em: EnergyModel) -> tuple:
    return ("global_tilted_irradiance" if em.irradiance == "gti" else "shortwave_radiation", "temperature_2m",
            "wind_speed_10m")


def _fetch(source: str, em: EnergyModel, meta: dict, start: date, end: date, *, averaging: str = "instant",
           issue_hour=None) -> pd.DataFrame:
    from src.weather import client as W
    return W.fetch(source, meta["latitude"], meta["longitude"], start, end, averaging=averaging,
                   tilt=em.tilt if em.irradiance == "gti" else None,
                   azimuth_pvlib=em.azimuth if em.irradiance == "gti" else None,
                   variables=_variables(em), elevation=meta.get("altitude_m"), issue_hour=issue_hour)


# --------------------------------------------------------------------------- the three sources
def forecast_daily(em: EnergyModel, meta: dict, first: date, last: date, issue_hour) -> pd.Series:
    """Daily energy on forecast weather for the full site-local days in [first, last] (``last`` is already capped
    at what the source serves)."""
    off = timedelta(hours=em.utc_offset)
    wx = _fetch("forecast", em, meta, (datetime.combine(first, datetime.min.time()) - off).date(),
                (datetime.combine(last, datetime.max.time()) - off).date(), issue_hour=issue_hour)
    d = em.daily_wh(wx)
    return d[[first <= k <= last for k in d.index]]


def archive_daily(em: EnergyModel, meta: dict, years: tuple[int, int]) -> pd.Series:
    """Daily energy on the archive (ERA5) for every full day of the years ``years`` (inclusive): ONE request."""
    return em.daily_wh(_fetch("reanalysis", em, meta, date(years[0], 1, 1), date(years[1], 12, 31)))


def same_days(daily: pd.Series, days: list[date]) -> pd.DataFrame:
    """The archive's energy on the same calendar days as ``days`` in each past year: rows = the year the window
    starts in, columns = the target days. A window that crosses New Year takes its later days from the next year;
    29 February reads 28 February. Only years with every day present are kept."""
    have = dict(zip(daily.index, daily.to_numpy()))
    yrs = sorted({k.year for k in have})
    rows = {}
    for y in yrs:
        vals = []
        for d in days:
            yy = y + (d.year - days[0].year)
            try:
                k = date(yy, d.month, d.day)
            except ValueError:                                   # 29 February in a common year
                k = date(yy, 2, 28)
            vals.append(have.get(k, np.nan))
        if not np.isnan(vals).any():
            rows[y] = vals
    return pd.DataFrame.from_dict(rows, orient="index", columns=days)


def skill(em: EnergyModel, meta: dict, today: date) -> dict:
    """Forecast-weather error by lead day, MEASURED: the archived forecast runs issued 1..7 days before each of the
    last ``SKILL_WINDOW_DAYS`` complete days, against the archive (ERA5) for the same days, both turned into this
    site's daily energy by its own model. Returns {lead: {"sigma_wh", "n_days"}} plus "window" and "against"."""
    from src.weather import client as W
    end = today - timedelta(days=ERA5_LAG_DAYS)
    start = end - timedelta(days=SKILL_WINDOW_DAYS - 1)
    base = _variables(em)
    names = [f"{v}_previous_day{k}" for k in range(1, SKILL_MAX_LEAD + 1) for v in base]
    params = {"latitude": round(float(meta["latitude"]), 4), "longitude": round(float(meta["longitude"]), 4),
              "timezone": "GMT", "wind_speed_unit": "ms", "start_date": start.isoformat(),
              "end_date": end.isoformat(), "hourly": ",".join(names)}
    if em.irradiance == "gti":
        from src.weather.client import pvlib_to_openmeteo
        params.update(tilt=float(em.tilt), azimuth=pvlib_to_openmeteo(float(em.azimuth)))
    tag = hashlib.sha1(repr(sorted(params.items())).encode()).hexdigest()[:12]
    payload = W.get_json(PREVIOUS_RUNS_URL, params, W.CACHE_DIR / "previous_runs" / f"{tag}.json")
    h = payload.get("hourly") or {}
    era = em.daily_wh(_fetch("reanalysis", em, meta, start, end, averaging="preceding_hour"))
    out = {"window": (str(start), str(end)), "against": "the Open-Meteo archive (ERA5) for the same days"}
    canon = {base[0]: em.irradiance, "temperature_2m": "temp_air", "wind_speed_10m": "wind_speed"}
    for k in range(1, SKILL_MAX_LEAD + 1):
        wx = pd.DataFrame({"time_utc": pd.to_datetime(h.get("time", []), utc=True)})
        for v in base:
            wx[canon[v]] = pd.to_numeric(pd.Series(h.get(f"{v}_previous_day{k}", [np.nan] * len(wx))),
                                         errors="coerce").to_numpy()
        fc = em.daily_wh(wx)
        both = sorted(set(fc.index) & set(era.index))
        if len(both) >= MIN_MODEL_DAYS:
            e = fc.loc[both].to_numpy() - era.loc[both].to_numpy()
            out[k] = {"sigma_wh": float(np.sqrt(np.mean(e ** 2))), "n_days": len(both)}
    return out


def model_sigma(site_id: str, version: str) -> dict | None:
    """The model's own error on a daily total, MEASURED on this site's held-out days (the replay archive's hold-out
    rows of this model version): RMS of (predicted - measured) / measured daily energy."""
    from src.registry import site_dir
    p = site_dir(site_id) / "replay" / f"expectation_{version}.parquet"
    if not p.exists():
        return None
    r = pd.read_parquet(p)
    r = r[r["holdout"].astype(bool) & (r["model_name"] == MODEL) & (r["model_version"].astype(str) == version)]
    if r.empty:
        return None
    day = pd.to_datetime(r["local"]).dt.normalize()
    e = pd.DataFrame({"day": day, "pred": r["expected_w"] * r["step_h"], "act": r["actual_w"] * r["step_h"]})
    d = e.dropna().groupby("day")[["pred", "act"]].sum()
    d = d[d["act"] > 0]
    if len(d) < MIN_MODEL_DAYS:
        return None
    rel = (d["pred"] - d["act"]) / d["act"]
    return {"rel": float(np.sqrt(np.mean(rel ** 2))), "n_days": len(d), "version": version,
            "first": str(d.index.min().date()), "last": str(d.index.max().date())}


# --------------------------------------------------------------------------- the ladder
def ladder(today: date, n_days: int, forecast_days: set, skill_leads: set) -> list[dict]:
    """Day i = today + i (i = 1..n_days): its lead and its rung. A day is a forecast day only while every day before
    it was one too (the source's horizon is contiguous; past the first gap nothing is forecast)."""
    out, served = [], True
    for i in range(1, n_days + 1):
        d = today + timedelta(days=i)
        served = served and d in forecast_days
        rung = ("forecast" if i in skill_leads else "forecast_late") if served else "climatology"
        out.append({"day": d, "lead": i, "rung": rung})
    return out


def _rss(parts) -> float:
    return float(math.sqrt(sum(p ** 2 for p in parts)))


def month(site_id: str, n_days: int = 30, now: datetime | None = None) -> dict:
    """The month view for ``site_id``: per-day rows (rung, P50, sigma, band) and the total with its composition and
    every sigma component with its origin. Raises ``MonthRefused`` (no coordinates, horizon past the record, no
    model) or ``WeatherUnavailable`` (a source could not be reached)."""
    from src.registry import site_metadata
    from src.site_state import has_geographic_coordinates
    from src.targets import source_horizon
    from src.weather import WeatherUnavailable
    meta = site_metadata(site_id)
    if not has_geographic_coordinates(meta):
        raise MonthRefused("no_coordinates", "this site's location was not read from its file, so neither the "
                                             "forecast nor the climatology can be asked for it")
    if not 1 <= n_days <= HORIZON_MAX_DAYS:
        raise MonthRefused("beyond_record", f"{n_days} days is past the month this view covers "
                                            f"(1 to {HORIZON_MAX_DAYS} days); it is not extended")
    em = energy_model(site_id, meta)
    now = pd.Timestamp(now or datetime.now(UTC))
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    today = (now.tz_localize(None) + pd.Timedelta(hours=em.utc_offset)).date()
    days = [today + timedelta(days=i) for i in range(1, n_days + 1)]

    # climatology: one archive fetch, the last complete years
    y1 = today.year - 1
    years = (y1 - CLIMATOLOGY_YEARS + 1, y1)
    clim = same_days(archive_daily(em, meta, years), days)
    if len(clim) < CLIMATOLOGY_MIN_YEARS:
        raise MonthRefused("beyond_record", f"the archive holds these calendar days in {len(clim)} complete years "
                                            f"({years[0]}-{years[1]}); a climatology needs "
                                            f"{CLIMATOLOGY_MIN_YEARS}. Not extrapolated")

    # forecast: never past the last day the source itself serves
    hz = source_horizon(meta)
    # the last site-local day whose every hour the source serves: a part day is not a forecast day
    t_last = pd.Timestamp(hz["last_hour_utc"]).tz_localize(None) if pd.Timestamp(hz["last_hour_utc"]).tzinfo else \
        pd.Timestamp(hz["last_hour_utc"])
    last_served = ((t_last + pd.Timedelta(hours=em.utc_offset + 1)).normalize() - pd.Timedelta(days=1)).date()
    fc = pd.Series(dtype=float)
    if last_served >= days[0]:
        fc = forecast_daily(em, meta, days[0], min(last_served, days[-1]), now.floor("h"))
    try:
        sk = skill(em, meta, today)
    except WeatherUnavailable as exc:
        sk = {"error": str(exc)}
    leads = {k for k in range(1, SKILL_MAX_LEAD + 1) if k in sk}
    ms = model_sigma(site_id, em.version)

    rows = []
    for r in ladder(today, n_days, set(fc.index), leads):
        d, s = r["day"], clim[r["day"]]
        if r["rung"] == "climatology":
            p50, sw = float(s.mean()), float(s.std(ddof=1))
            sw_from = f"interannual spread of this calendar day, {len(clim)} years"
        else:
            p50 = float(fc[d])
            if r["rung"] == "forecast":
                sw, sw_from = sk[r["lead"]]["sigma_wh"], f"measured at lead {r['lead']} ({sk[r['lead']]['n_days']} days)"
            else:
                sw, sw_from = float(s.std(ddof=1)), "not measured: bounded by this calendar day's interannual spread"
        sm = ms["rel"] * p50 if ms else np.nan
        sig = _rss([sw] + ([sm] if ms else []))
        rows.append({**r, "rung_label": RUNG_LABEL[r["rung"]], "p50_wh": p50, "sigma_weather_wh": sw,
                     "sigma_weather_from": sw_from, "sigma_model_wh": sm, "sigma_wh": sig,
                     "p10_wh": max(p50 - Z90 * sig, 0.0), "p90_high_wh": p50 + Z90 * sig})
    df = pd.DataFrame(rows)

    def span(mask) -> tuple | None:
        x = df.loc[mask, "lead"]
        return (int(x.min()), int(x.max())) if len(x) else None

    is_fc, is_late, is_clim = df["rung"] == "forecast", df["rung"] == "forecast_late", df["rung"] == "climatology"
    p50 = float(df["p50_wh"].sum())
    comps = []
    if is_fc.any():
        comps.append({"name": "sigma_forecast (measured)", "days": span(is_fc),
                      "wh": _rss(df.loc[is_fc, "sigma_weather_wh"]),
                      "origin": f"forecast-weather error measured by lead day: the runs archived 1-{SKILL_MAX_LEAD} "
                                f"days ahead for {sk['window'][0]} to {sk['window'][1]}, against {sk['against']}, "
                                "as this site's daily energy; days taken as independent"})
    late_days = df.loc[is_late, "day"].tolist()
    if late_days:
        comps.append({"name": "sigma_forecast (not measured, bounded)", "days": span(is_late),
                      "wh": float(clim[late_days].sum(axis=1).std(ddof=1)),
                      "origin": "no archived run reaches these leads, so their skill was never measured: bounded by the "
                                f"spread of the same days' total across {len(clim)} archive years, as if the forecast "
                                "had no skill (an upper bound)"})
    clim_days = df.loc[is_clim, "day"].tolist()
    if clim_days:
        comps.append({"name": "sigma_interannual", "days": span(is_clim),
                      "wh": float(clim[clim_days].sum(axis=1).std(ddof=1)),
                      "origin": f"measured: the spread of the same calendar days' total across {len(clim)} archive "
                                f"(ERA5) years, {int(clim.index.min())}-{int(clim.index.max())}"})
    if ms:
        comps.append({"name": "sigma_model", "days": (1, n_days), "wh": ms["rel"] * p50,
                      "origin": f"measured: this site's held-out days ({ms['n_days']}, {ms['first']} to {ms['last']}), "
                                f"RMS relative error of the model's daily totals ({ms['rel']:.1%}, model {MODEL} "
                                f"v{ms['version']}); taken as the same on every day (fully correlated, conservative)"})
    sigma = _rss(c["wh"] for c in comps)
    full = clim[days].sum(axis=1)
    crossover = df.loc[is_clim, "day"].min() if is_clim.any() else None
    return {
        "site_id": site_id, "issued_utc": str(now.floor("min")), "today_local": str(today), "n_days": n_days,
        "days": df, "years": (int(clim.index.min()), int(clim.index.max())), "n_years": len(clim),
        "last_served": str(last_served), "source_horizon": hz,
        "crossover": None if crossover is None else {
            "day": str(crossover), "lead": int(df.loc[is_clim, "lead"].min()),
            "reason": f"beyond what the weather source serves (its last full day here: "
                      f"{max(fc.index) if len(fc) else 'none'})"},
        "composition": [{"rung": k, "label": RUNG_LABEL[k], "days": span(df["rung"] == k),
                         "wh": float(df.loc[df["rung"] == k, "p50_wh"].sum())}
                        for k in ("forecast", "forecast_late", "climatology") if (df["rung"] == k).any()],
        "p50_wh": p50, "sigma_wh": sigma, "sigma_components": comps,
        "p90_wh": max(p50 - Z90 * sigma, 0.0), "p99_wh": max(p50 - Z99 * sigma, 0.0),
        "interannual": {"cv": float(full.std(ddof=1) / full.mean()) if full.mean() else None,
                        "mean_wh": float(full.mean()), "sd_wh": float(full.std(ddof=1)),
                        "what": f"the total of these {n_days} calendar days, year to year"},
        "skill": sk, "model": {"name": MODEL, "version": em.version, "irradiance": em.irradiance,
                               "error": ms},
    }
