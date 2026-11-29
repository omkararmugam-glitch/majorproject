"""Site estimation: generation forecast for a plant with NO historical data (post-evaluation extension).

Additive. It calls the existing components and modifies none of them:

    location ─▶ Open-Meteo geocoding (name, country, lat, lon; ambiguous names return candidates)
    weather  ─▶ src.weather.ForecastProvider (≤ 7 days) | ReanalysisProvider (ERA5, a recent complete year)
                (fetch + disk cache, GHI ─▶ plane-of-array with pvlib, the same code as the day-ahead path)
    power    ─▶ src.physics_model.pvwatts_power  (Faiman cell temperature + pvlib PVWatts DC), × (1 − losses)
    energy   ─▶ hourly mean power × 1 h, summed per day, month and year

**No irradiance cut-off.** ``predict_physics`` keeps its Gt ≥ 100 W/m² rule, which comes from the 2010 file being
pre-filtered, not from the physics. This path runs PVWatts over the FULL day: the only bounds are physical
(irradiance and power clipped at 0), so daily and annual totals include mornings, evenings and overcast hours.

**No borrowed accuracy.** This path has no site validation. ``expected_accuracy`` states what was measured (the
physics model at the 2010 site with MEASURED weather) and why a new site will be worse; ``caveats`` say what
the estimate is fit for. Every default used is listed in ``assumptions`` with its value.

Not wired into the agent: the router's action space is part of the evaluated system.
"""
from __future__ import annotations

import json
import math
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from typing import Optional, Union
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.config import CFG

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
EFFICIENCY = {"c-Si": 0.20, "thin film": 0.13, "heterojunction": 0.22}
_TECH_ALIASES = {"c-si": "c-Si", "csi": "c-Si", "crystalline": "c-Si", "mono": "c-Si", "poly": "c-Si",
                 "thin film": "thin film", "thin-film": "thin film", "thinfilm": "thin film", "cdte": "thin film",
                 "heterojunction": "heterojunction", "hjt": "heterojunction", "hit": "heterojunction"}
TILT_CAP_DEG = 35.0
PERIODS = ("day", "week", "year")
SAME_PLACE_KM = 10.0
# measured at the 2010 site, measured weather (artifacts/models/<site>/pvwatts_physics.json; Tier 2 sidecar)


class EstimateError(Exception):
    """A structured refusal: ``code`` is machine-readable, the message says what is needed. Never a partial estimate."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


@dataclass
class SiteSpec:
    location: Union[str, tuple]                 # place name ("Pune" or "Pune, Maharashtra, India") or (lat, lon)
    capacity_w: Optional[float] = None          # nameplate DC watts
    panel_area_m2: Optional[float] = None       # alternative to capacity
    technology: str = "c-Si"                    # used only if area is given
    tilt_deg: Optional[float] = None
    azimuth_deg: Optional[float] = None
    system_losses: float = 0.14                 # soiling, wiring, inverter, mismatch


@dataclass
class SiteEstimate:
    resolved_location: dict                     # name, country, lat, lon
    hourly_power_w: list                        # [{"timestamp", "power_w"}]
    daily_energy_kwh: Optional[float]
    monthly_energy_kwh: Optional[dict]
    annual_energy_kwh: Optional[float]
    specific_yield_kwh_per_kwp: Optional[float]
    assumptions: list                           # every default used, with its value
    weather_source: str                         # "forecast" | "reanalysis_typical_year"
    method: str                                 # "pvwatts_physics"
    caveats: list
    expected_accuracy: str
    period: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class LocationCandidates:
    """The place name matched several places: ask which one rather than guess."""
    query: str
    candidates: list
    message: str = "Several places match. Choose one (or give 'name, region, country', or coordinates)."

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- geocoding
def _haversine_km(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def _get_json(url: str, params: dict) -> dict:
    q = urllib.parse.urlencode(params)
    try:
        with urllib.request.urlopen(f"{url}?{q}", timeout=CFG.WEATHER_TIMEOUT_S) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise EstimateError("geocoding_unavailable", f"the geocoding service could not be reached: {exc}") from exc


def _place(r: dict) -> dict:
    return {"name": r.get("name"), "admin1": r.get("admin1"), "country": r.get("country"),
            "country_code": r.get("country_code"), "latitude": r.get("latitude"), "longitude": r.get("longitude"),
            "timezone": r.get("timezone"), "population": r.get("population"), "feature_code": r.get("feature_code")}


def geocode(query: str) -> Union[dict, LocationCandidates]:
    """Resolve a place name. ``"name, region, country"`` narrows the match. One place -> dict; several -> candidates."""
    parts = [p.strip() for p in str(query).split(",") if p.strip()]
    if not parts:
        raise EstimateError("location_required", "give a place name or (latitude, longitude)")
    name, qualifiers = parts[0], [p.lower() for p in parts[1:]]
    payload = _get_json(GEOCODING_URL, {"name": name, "count": 10, "language": "en", "format": "json"})
    if payload.get("error"):
        raise EstimateError("geocoding_unavailable", f"geocoding error: {payload.get('reason')}")
    found = [_place(r) for r in payload.get("results") or []]
    for q in qualifiers:                                    # "Pune, Maharashtra, India": keep matching places only
        found = [p for p in found if q in {str(p["admin1"]).lower(), str(p["country"]).lower(),
                                           str(p["country_code"]).lower()}]
    distinct: list[dict] = []                               # the same place listed twice is not an ambiguity
    for p in found:
        if not any(_haversine_km(p["latitude"], p["longitude"], d["latitude"], d["longitude"]) < SAME_PLACE_KM
                   for d in distinct):
            distinct.append(p)
    if not distinct:
        raise EstimateError("location_not_found", f"no place called {query!r} was found; check the spelling or "
                            "give coordinates")
    if len(distinct) > 1:                                   # largest first, so the likely place is easy to pick
        distinct.sort(key=lambda p: -(p["population"] or 0))
        return LocationCandidates(query=query, candidates=distinct)
    return distinct[0]


def _utc_offset(tz: Optional[str], lon: float) -> tuple[float, str]:
    """Local STANDARD time offset (no daylight saving: hourly energy must not double-count an hour)."""
    if tz:
        try:
            off = datetime(2025, 1, 15, tzinfo=ZoneInfo(tz)).utcoffset()
            jul = datetime(2025, 7, 15, tzinfo=ZoneInfo(tz)).utcoffset()
            return min(off, jul).total_seconds() / 3600, f"standard time of {tz}"
        except Exception:
            pass
    return round(lon / 15 * 2) / 2, "solar-time approximation lon/15, rounded to 0.5 h"


# --------------------------------------------------------------------------- resolution
def resolve(spec: SiteSpec) -> Union[tuple[dict, dict, list], LocationCandidates]:
    """Location, capacity and geometry, with every default recorded. Raises EstimateError when input is missing."""
    A: list[dict] = []

    def note(name, value, unit, source, why=""):
        A.append({"name": name, "value": value, "unit": unit, "source": source, "why": why})

    if spec.capacity_w is None and spec.panel_area_m2 is None:
        raise EstimateError("capacity_or_area_required",
                            "give capacity_w (nameplate DC watts) or panel_area_m2 (module area); neither was given")
    if spec.capacity_w is not None and not spec.capacity_w > 0:
        raise EstimateError("invalid_capacity", "capacity_w must be a positive number of watts")
    if spec.panel_area_m2 is not None and not spec.panel_area_m2 > 0:
        raise EstimateError("invalid_area", "panel_area_m2 must be positive")
    if not 0 <= spec.system_losses < 1:
        raise EstimateError("invalid_losses", "system_losses is a fraction in [0, 1), e.g. 0.14")

    # 1. location
    if isinstance(spec.location, (tuple, list)):
        lat, lon = (float(v) for v in spec.location)
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise EstimateError("invalid_location", "latitude must be in [-90, 90] and longitude in [-180, 180]")
        place = {"name": None, "admin1": None, "country": None, "latitude": lat, "longitude": lon, "timezone": None}
        note("location", f"{lat:.4f}, {lon:.4f}", "deg", "user", "coordinates given; no geocoding")
    else:
        got = geocode(spec.location)
        if isinstance(got, LocationCandidates):
            return got
        place = got
        note("location", f"{place['name']}, {place['admin1']}, {place['country']} "
             f"({place['latitude']:.4f}, {place['longitude']:.4f})", "deg", "geocoded",
             "Open-Meteo geocoding; confirm this is the intended place")
    lat, lon = place["latitude"], place["longitude"]
    offset, how = _utc_offset(place.get("timezone"), lon)
    note("clock", offset, "h from UTC", "derived", how)

    # 2. capacity
    if spec.capacity_w is not None:
        cap = float(spec.capacity_w)
        note("capacity", cap, "W DC", "user")
        if spec.panel_area_m2 is not None:
            note("panel_area", spec.panel_area_m2, "m²", "user", "ignored: capacity was given")
    else:
        tech = _TECH_ALIASES.get(str(spec.technology).strip().lower())
        if tech is None:
            raise EstimateError("unknown_technology", f"technology {spec.technology!r} is not one of "
                                f"{sorted(EFFICIENCY)}")
        eff = EFFICIENCY[tech]
        cap = float(spec.panel_area_m2) * 1000.0 * eff
        note("module_efficiency", eff, "fraction", "assumed", f"typical for {tech}; your modules may differ")
        note("capacity", round(cap, 1), "W DC", "derived", f"{spec.panel_area_m2} m² × 1000 W/m² × {eff}")

    # 3. geometry
    if spec.tilt_deg is None:
        tilt = min(abs(lat), TILT_CAP_DEG)
        note("tilt", round(tilt, 2), "deg", "default", f"|latitude| capped at {TILT_CAP_DEG:g}°")
    else:
        tilt = float(spec.tilt_deg)
        note("tilt", tilt, "deg", "user")
    if spec.azimuth_deg is None:
        az = 180.0 if lat >= 0 else 0.0
        note("azimuth", az, "deg", "default", "equator-facing: 180° (south) in the northern hemisphere, 0° in the "
             "southern")
    else:
        az = float(spec.azimuth_deg)
        note("azimuth", az, "deg", "user")
    if not (0 <= tilt <= 90 and 0 <= az <= 360):
        raise EstimateError("invalid_geometry", "tilt must be in [0, 90]° and azimuth in [0, 360]°")
    note("system_losses", spec.system_losses, "fraction", "user" if spec.system_losses != 0.14 else "default",
         "soiling, wiring, inverter and mismatch, applied as one factor")
    _, (u0, u1) = CFG.MODULE_TEMP_MODELS[CFG.MODULE_TEMP_MODEL]
    note("cell_temperature_model", f"Faiman (u0 {u0}, u1 {u1})", "", "default", "the pipeline's chosen model")
    note("temperature_coefficient", CFG.PHYSICS_TEMP_COEFF, "1/°C", "default", "PVWatts crystalline-class value")
    note("ground_albedo", CFG.GROUND_ALBEDO, "fraction", "default", "isotropic-sky transposition")
    note("inverter", "no separate clipping or efficiency curve", "", "default", "inverter losses are inside "
         "system_losses")
    site = {"name": place.get("name"), "admin1": place.get("admin1"), "country": place.get("country"),
            "lat": lat, "lon": lon, "timezone": place.get("timezone"), "utc_offset_hours": offset}
    return site, {"capacity_w": cap, "tilt": tilt, "azimuth": az}, A


# --------------------------------------------------------------------------- weather + power
def typical_year(today: Optional[date] = None) -> int:
    return (today or date.today()).year - 1               # the last complete calendar year in ERA5


def _window(period: str, start: Optional[date], today: date) -> tuple[pd.Timestamp, pd.Timestamp, str]:
    if period == "year":
        y = typical_year(today)
        return pd.Timestamp(y, 1, 1), pd.Timestamp(y, 12, 31, 23, 59), "reanalysis_typical_year"
    d = start or (today + timedelta(days=1))
    days = 1 if period == "day" else 7
    last = today + timedelta(days=CFG.FORECAST_MAX_DAYS)
    if d < today or d + timedelta(days=days - 1) > last:
        raise EstimateError("outside_forecast_range", f"forecasts cover {today} to {last}; the {period} starting {d} "
                            "is outside that. Use period='year' for a typical-year estimate.")
    return pd.Timestamp(d), pd.Timestamp(d) + pd.Timedelta(days=days) - pd.Timedelta(minutes=1), "forecast"


def weather(site: dict, geom: dict, start, end, source: str, provider=None) -> pd.DataFrame:
    """Hourly plane-of-array weather from the existing providers. A failure or a gap is an EstimateError."""
    from src.weather import ForecastProvider, ReanalysisProvider, WeatherUnavailable
    cls = ReanalysisProvider if source == "reanalysis_typical_year" else ForecastProvider
    prov = provider or cls(site["lat"], site["lon"], geom["tilt"], geom["azimuth"],
                           utc_offset_hours=site["utc_offset_hours"])
    try:
        w = prov.get(start, end)
    except WeatherUnavailable as exc:
        raise EstimateError("weather_unavailable", f"weather data could not be obtained: {exc}") from exc
    need = ["irradiance", "ambient_temp", "wind_speed"]
    if w.empty or w[need].isna().any().any():
        n = 0 if w.empty else int(w[need].isna().any(axis=1).sum())
        raise EstimateError("weather_incomplete", f"weather data has {n} incomplete hours in the period; no partial "
                            "estimate is made")
    return w


def hourly_power(w: pd.DataFrame, capacity_w: float, losses: float) -> np.ndarray:
    """PVWatts over EVERY hour (no irradiance threshold): night and low-sun hours contribute what they produce."""
    from src.physics_model import pvwatts_power
    poa = np.clip(w["irradiance"].to_numpy(float), 0, None)
    pdc, _ = pvwatts_power(poa, w["ambient_temp"].to_numpy(float), w["wind_speed"].to_numpy(float), capacity_w,
                           CFG.PHYSICS_TEMP_COEFF)
    return np.clip(np.asarray(pdc, float) * (1.0 - losses), 0, None)


def _nearest_site_with_bias(lat, lon) -> tuple[float, Optional[str]]:
    """The nearest registered site that measured its OWN ERA5 bias (any site; none is special), and its distance."""
    from src.registry import list_sites, site_dir, site_metadata
    best = (float("inf"), None)
    for sid in list_sites():
        m = site_metadata(sid)
        if m.get("latitude") is None or not (site_dir(sid) / BIAS_FILE).exists():
            continue
        km = _haversine_km(m["latitude"], m["longitude"], lat, lon)
        best = min(best, (km, sid), key=lambda x: x[0])
    return best


# --------------------------------------------------------------------------- ERA5 irradiance bias (measured, one site)
BIAS_FILE = "era5_irradiance_bias.json"
MIN_HOURS_PER_MONTH = 30


def _bias_path(site_id: str):
    from src.registry import site_dir
    return site_dir(site_id) / BIAS_FILE


def site_irradiance_bias(site_id: str, refresh: bool = False) -> Optional[dict]:
    """ERA5 plane-of-array irradiance against ``site_id``'s own pyranometer, per calendar month.

    Matched hours: every full hour of the 2010 record (six 10-min rows centred on the hour, as ERA5 hourly means
    are stamped at the hour midpoint) against the ERA5 hour for the same site and geometry, transposed exactly as an
    estimate is. ratio = Σ ERA5 POA / Σ measured POA. Cached as JSON beside the site's models; None if the record or
    the ERA5 year cannot be read (then no estimate is corrected, and the assumptions say so).
    """
    path = _bias_path(site_id)
    if path.exists() and not refresh:
        return json.loads(path.read_text(encoding="utf-8"))
    try:
        from src.registry import site_metadata
        from src.site_data import load_site_clean
        m = site_metadata(site_id)
        df = load_site_clean(site_id)
        df = df[df["power"].notna() & df["irradiance"].notna()]
        t = df[CFG.TIME_COL]
        df = df.assign(hour=(t + pd.Timedelta(minutes=25)).dt.floor("h"))
        mh = df.groupby("hour").agg(meas=("irradiance", "mean"), n=("irradiance", "size"))
        mh = mh[mh["n"] >= 6]
        y0, y1 = t.min().normalize(), t.max().normalize() + pd.Timedelta(hours=23, minutes=59)
        site = {"lat": m["latitude"], "lon": m["longitude"], "utc_offset_hours": m["utc_offset_hours"]}
        w = weather(site, {"tilt": m["tilt"], "azimuth": m["azimuth"]}, y0, y1, "reanalysis_typical_year")
        j = mh.join(w.set_index(pd.to_datetime(w[CFG.TIME_COL]))[["irradiance"]].rename(columns={"irradiance": "era5"}),
                    how="inner")
    except Exception:
        return None
    if j.empty:
        return None
    by = j.groupby(j.index.month).agg(era5=("era5", "sum"), meas=("meas", "sum"), hours=("meas", "size"))
    out = {"site_id": site_id, "year": int(t.min().year), "hours": int(len(j)),
           "overall_ratio": round(float(j["era5"].sum() / j["meas"].sum()), 4),
           "monthly_ratio": {int(k): round(float(r.era5 / r.meas), 4) for k, r in by.iterrows()
                             if r.hours >= MIN_HOURS_PER_MONTH},
           "monthly_hours": {int(k): int(r.hours) for k, r in by.iterrows()},
           "method": "sum ERA5 POA / sum measured POA over matched full hours (measured Gt >= 100 W/m2 only)"}
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def _bias_summary(b: dict) -> str:
    r = b["monthly_ratio"]
    lo, hi = min(r, key=r.get), max(r, key=r.get)
    name = lambda k: pd.Timestamp(2000, int(k), 1).strftime("%B")
    return (f"At the validated site, ERA5 plane-of-array irradiance was {b['overall_ratio'] - 1:+.1%} against the "
            f"pyranometer over {b['hours']:,} matched hours in {b['year']} (from {r[lo] - 1:+.0%} in {name(lo)} to "
            f"{r[hi] - 1:+.0%} in {name(hi)}).")


def caveats_for(site: dict, source: str, km: float, ref: str, bias: Optional[dict] = None,
                corrected: bool = False) -> list:
    out = ["This is a physics-based estimate with unvalidated geometry and modelled weather. It is suitable for "
           "planning, not for settlement or performance guarantees.",
           "No measurement from this plant was used, so nothing about this estimate has been checked here."]
    if km > CFG.SITE_MATCH_KM:
        out.append(f"The location is {km:.0f} km from the only validated site ('{ref}'). Climate, soiling and aerosol "
                   "conditions differ, and nothing about this estimate has been checked there.")
    if source == "forecast":
        out.append("Forecast weather: skill falls with lead time, and cloud timing errors move hourly power the most.")
    else:
        out.append("Typical year = one complete recent year of ERA5 reanalysis, not a multi-year average; a "
                   "particular year can be sunnier or cloudier.")
        if bias and corrected:
            out.append(_bias_summary(bias) + " This estimate is corrected for that monthly bias. The correction was "
                       f"measured in {bias['year']}; aerosol and haze conditions in other years differ.")
        elif bias:
            out.append(_bias_summary(bias) + " That bias is NOT corrected here: it was measured at one site only. "
                       "Where winter haze is heavy, ERA5 overstates sunshine and this estimate is likely too high.")
    out.append("Shading, snow, module degradation and inverter clipping are not modelled.")
    return out


EXPECTED_ACCURACY = (
    "Unvalidated for this site: its error has not been measured, and no other site's measured error is quoted for it "
    "(an error measured at one site says nothing about another). The weather is modelled and the geometry assumed; "
    "totals over a day or a year average out part of the hourly error.")


def correct_irradiance(w: pd.DataFrame, bias: dict) -> pd.DataFrame:
    """Divide ERA5 POA by the month's measured ERA5/pyranometer ratio (months without enough hours: overall ratio)."""
    months = pd.to_datetime(w[CFG.TIME_COL]).dt.month
    r = months.map(lambda m: bias["monthly_ratio"].get(str(m), bias["monthly_ratio"].get(m, bias["overall_ratio"])))
    return w.assign(irradiance=w["irradiance"].to_numpy(float) / r.to_numpy(float))


def estimate_site(spec: SiteSpec, period: str = "year", start: Optional[date] = None, *,
                  provider=None, today: Optional[date] = None) -> Union[SiteEstimate, LocationCandidates]:
    """Estimate generation for ``spec``. ``period``: 'day' / 'week' (forecast, from ``start``, default tomorrow) or
    'year' (typical year). Raises EstimateError (structured) instead of returning anything partial."""
    if period not in PERIODS:
        raise EstimateError("invalid_period", f"period must be one of {PERIODS}")
    got = resolve(spec)
    if isinstance(got, LocationCandidates):
        return got
    site, geom, A = got
    today = today or date.today()
    t0, t1, source = _window(period, start, today)
    w = weather(site, geom, t0, t1, source, provider)
    A.append({"name": "weather", "value": f"{source}: {t0.date()} to {t1.date()}", "unit": "", "source": "default"
              if period == "year" else "user", "why": "Open-Meteo " + ("archive (ERA5)" if period == "year" else
                                                                      "forecast") + "; GHI transposed to the plane"})
    km, ref = _nearest_site_with_bias(site["lat"], site["lon"])
    bias = site_irradiance_bias(ref) if (source == "reanalysis_typical_year" and ref) else None
    corrected = bool(bias) and km <= CFG.SITE_MATCH_KM
    if corrected:
        w = correct_irradiance(w, bias)
        A.append({"name": "irradiance_correction", "value": "ERA5 POA ÷ monthly ratio " + ", ".join(
            f"{pd.Timestamp(2000, int(k), 1):%b} {v:.2f}" for k, v in sorted(bias["monthly_ratio"].items(),
                                                                          key=lambda x: int(x[0]))),
                  "unit": "", "source": "derived", "why": f"measured at '{ref}' ({bias['hours']:,} hours, "
                  f"{bias['year']}); applied because this site is within {CFG.SITE_MATCH_KM:g} km of it"})
    elif source == "reanalysis_typical_year":
        A.append({"name": "irradiance_correction", "value": "none", "unit": "", "source": "default",
                  "why": ("the ERA5 bias was measured at one site only, "
                          f"{km:.0f} km away; see caveats" if bias else "no measured ERA5 bias is available")})
    p = hourly_power(w, geom["capacity_w"], spec.system_losses)
    ts = pd.to_datetime(w[CFG.TIME_COL])
    wh = pd.Series(p, index=ts)                           # hourly mean W x 1 h = Wh
    daily = wh.groupby(ts.dt.date.values).sum() / 1000.0
    kwp = geom["capacity_w"] / 1000.0
    monthly = annual = spec_yield = None
    if period == "year":
        monthly = {pd.Timestamp(2000, m, 1).strftime("%b"): round(float(v) / 1000.0, 3)
                   for m, v in wh.groupby(ts.dt.month.values).sum().items()}
        annual = float(wh.sum()) / 1000.0
        spec_yield = annual / kwp
        day_kwh = float(daily.mean())
        A.append({"name": "daily_energy_kwh", "value": "mean day of the typical year", "unit": "", "source":
                  "derived", "why": ""})
    else:
        day_kwh = float(daily.iloc[0]) if period == "day" else float(daily.mean())
        if period == "week":
            A.append({"name": "daily_energy_kwh", "value": "mean day of the 7-day forecast", "unit": "",
                      "source": "derived", "why": ""})
    return SiteEstimate(
        resolved_location={**site, "distance_from_validated_site_km": round(km, 1)},
        hourly_power_w=[{"timestamp": t.isoformat(), "power_w": round(float(v), 2)} for t, v in zip(ts, p)],
        daily_energy_kwh=round(day_kwh, 4), monthly_energy_kwh=monthly,
        annual_energy_kwh=None if annual is None else round(annual, 2),
        specific_yield_kwh_per_kwp=None if spec_yield is None else round(spec_yield, 1),
        assumptions=A, weather_source=source, method="pvwatts_physics",
        caveats=caveats_for(site, source, km, ref, bias, corrected),
        expected_accuracy=EXPECTED_ACCURACY,
        period={"kind": period, "start": t0.isoformat(), "end": t1.isoformat(), "hours": int(len(p)),
                "daily_kwh": {str(k): round(float(v), 4) for k, v in daily.items()}})
