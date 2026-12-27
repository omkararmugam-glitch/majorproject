"""One weather client, four sources, one canonical frame (live sites).

    tier "1"   measured on-site        the cleaned 2010 record (hit_2010 only)
    tier "2"   reanalysis              Open-Meteo Historical Weather API (ERA5)
    tier "3"   forecast                Open-Meteo Forecast API
    tier "3s"  satellite observed      Open-Meteo Satellite Radiation API

Every source returns ``canonical_frame`` columns; the ``tier`` column is the only thing that tells them apart.

Four details that corrupt a pipeline silently, each handled here once:

1. **Azimuth conventions are opposite.** Open-Meteo: 0 = south, -90 = east, +90 = west, +/-180 = north. pvlib:
   180 = south, 90 = east, 270 = west. ``pvlib_to_openmeteo`` / ``openmeteo_to_pvlib`` are the only conversions.
2. **Averaging window.** Open-Meteo radiation defaults to the mean over the PRECEDING hour. The 2010 record is
   instantaneous. ``averaging`` is a required argument ("instant" | "preceding_hour") with no default; "instant"
   requests the ``*_instant`` variables.
3. **Timezone.** Every timestamp is stored tz-aware in UTC (``time_utc``); conversion happens only for display.
4. **Sub-hourly is interpolated** outside Central Europe and North America: the Forecast API's 15-minute data over
   India is interpolated from hourly. The Satellite API with ``temporal_resolution=native`` gives genuine 10-minute
   Himawari observations. ``resolution_kind`` records which produced each row.

Grid cell: requests pass ``elevation=nan``, which disables Open-Meteo's statistical downscaling, so the returned
``elevation`` is the grid cell's own height and no hidden lapse-rate correction is applied. The requested
coordinates and elevation travel with every row, with the distance to the cell centre.

Caching and rate discipline: every response is cached on disk under a key of (source, lat, lon, tilt, azimuth,
variables, issue_hour, resolution, averaging, dates). A key is never requested twice. Network requests are
counted per UTC day against a ceiling (default 500); past it the client REFUSES (``WeatherQuotaExceeded``), it does
not queue.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.config import CFG, PROJECT_ROOT
from src.weather import WeatherUnavailable

TIERS = {"measured": "1", "reanalysis": "2", "forecast": "3", "satellite": "3s"}
ENDPOINTS = {"reanalysis": CFG.OPEN_METEO_ARCHIVE_URL, "forecast": CFG.OPEN_METEO_FORECAST_URL,
             "satellite": "https://satellite-api.open-meteo.com/v1/archive"}
RADIATION = ("shortwave_radiation", "direct_radiation", "direct_normal_irradiance", "diffuse_radiation",
             "global_tilted_irradiance", "terrestrial_radiation")
METEO = ("temperature_2m", "wind_speed_10m", "cloud_cover")
CANONICAL = {"shortwave_radiation": "ghi", "direct_radiation": "direct_horizontal", "direct_normal_irradiance": "dni",
             "diffuse_radiation": "dhi", "global_tilted_irradiance": "gti", "terrestrial_radiation": "terrestrial",
             "temperature_2m": "temp_air", "wind_speed_10m": "wind_speed", "cloud_cover": "cloud_cover"}
CANONICAL_COLUMNS = ("time_utc", *CANONICAL.values(), "tier", "source", "averaging", "resolution", "resolution_kind",
                     "requested_lat", "requested_lon", "requested_elevation_m", "grid_lat", "grid_lon",
                     "grid_elevation_m", "grid_distance_km")
AVERAGING = ("instant", "preceding_hour")
CACHE_DIR = CFG.WEATHER_CACHE_DIR / "client"
COUNTER_FILE = PROJECT_ROOT / "data" / "interim" / "weather_requests.json"
DAILY_CEILING = int(os.environ.get("SOLAR_WEATHER_DAILY_CEILING", "500"))
# Open-Meteo resolves its forecast sub-hourly natively only over these regions; elsewhere 15-min is interpolated
NATIVE_SUBHOURLY_REGIONS = (("Central Europe", 43.0, 56.0, -5.0, 25.0), ("North America", 24.0, 50.0, -125.0, -66.0))


class WeatherAccessDenied(WeatherUnavailable):
    """The process has no permission to open the weather connection."""


class WeatherQuotaExceeded(WeatherUnavailable):
    """The daily request ceiling is reached: refused, not queued."""


# --------------------------------------------------------------------------- conventions
def pvlib_to_openmeteo(azimuth_pvlib: float) -> float:
    """pvlib (180 = south, 90 = east, 270 = west) -> Open-Meteo (0 = south, -90 = east, +90 = west), in (-180, 180]."""
    a = (float(azimuth_pvlib) - 180.0) % 360.0
    return a - 360.0 if a > 180.0 else a


def openmeteo_to_pvlib(azimuth_openmeteo: float) -> float:
    """Open-Meteo (0 = south, -90 = east, +90 = west) -> pvlib (180 = south, 90 = east, 270 = west), in [0, 360)."""
    return (float(azimuth_openmeteo) + 180.0) % 360.0


def to_utc(local_naive, utc_offset_hours: float) -> pd.Timestamp:
    """A naive local-standard-time stamp -> tz-aware UTC."""
    return (pd.Timestamp(local_naive) - pd.Timedelta(hours=utc_offset_hours)).tz_localize("UTC")


def to_local(ts_utc, utc_offset_hours: float) -> pd.Timestamp:
    """A tz-aware UTC stamp -> naive local standard time (display only)."""
    return pd.Timestamp(ts_utc).tz_convert("UTC").tz_localize(None) + pd.Timedelta(hours=utc_offset_hours)


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0088 * math.asin(math.sqrt(a))


def subhourly_is_native(lat: float, lon: float) -> bool:
    return any(a <= lat <= b and c <= lon <= d for _, a, b, c, d in NATIVE_SUBHOURLY_REGIONS)


# --------------------------------------------------------------------------- request discipline
@dataclass(frozen=True)
class RequestKey:
    source: str
    lat: float
    lon: float
    tilt: Optional[float]
    azimuth_openmeteo: Optional[float]
    variables: tuple
    issue_hour: Optional[str]                # UTC issue hour for forecasts; None for archives
    resolution: str
    averaging: str
    start: str
    end: str

    def digest(self) -> str:
        return hashlib.sha1(json.dumps(self.__dict__, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def path(self) -> Path:
        return CACHE_DIR / f"{self.source}_{self.lat:.4f}_{self.lon:.4f}_{self.start}_{self.end}_{self.digest()}.json"


def _counter() -> dict:
    try:
        return json.loads(COUNTER_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def requests_today() -> int:
    return int(_counter().get(datetime.now(timezone.utc).date().isoformat(), 0))


def _count_request() -> None:
    c = _counter()
    day = datetime.now(timezone.utc).date().isoformat()
    if int(c.get(day, 0)) >= DAILY_CEILING:
        raise WeatherQuotaExceeded(f"daily weather request ceiling reached ({DAILY_CEILING} on {day} UTC): refused")
    c[day] = int(c.get(day, 0)) + 1
    COUNTER_FILE.parent.mkdir(parents=True, exist_ok=True)
    COUNTER_FILE.write_text(json.dumps(c, indent=1), encoding="utf-8")


def check_connection() -> float:
    """Probe the forecast endpoint without reading or sending any site's location."""
    started = time.perf_counter()
    try:
        get_json(ENDPOINTS["forecast"], {"forecast_days": 1, "hourly": "temperature_2m"})
    except WeatherUnavailable as exc:
        # A location-free forecast request should be rejected by the provider.
        cause = exc.__cause__
        if not (isinstance(cause, urllib.error.HTTPError) and cause.code == 400
                and "latitude" in str(exc).lower() and "longitude" in str(exc).lower()):
            raise
    else:
        raise WeatherUnavailable("Unexpected response from the weather connection check.")
    return time.perf_counter() - started


def _validate_weather(payload, params):
    """Reject broken time series before caching them or reusing a cached response."""
    for block in ("hourly", "minutely_15"):
        if block not in params:
            continue
        data = payload.get(block) if isinstance(payload, dict) else None
        times = data.get("time") if isinstance(data, dict) else None
        if not isinstance(times, list) or not times or not all(isinstance(t, str) for t in times):
            raise WeatherUnavailable(f"Missing {block} weather timestamps.")
        requested = params[block].split(",")
        if not any(isinstance(data.get(name), list) and
                   any(isinstance(v, (int, float)) and math.isfinite(v) for v in data[name])
                   for name in requested):
            raise WeatherUnavailable(f"No usable {block} weather values returned.")
        index = pd.to_datetime(times, utc=True, errors="coerce")
        if index.hasnans or not index.is_unique or not index.is_monotonic_increasing:
            raise WeatherUnavailable(f"Invalid or repeated {block} weather timestamps.")
        for name, values in data.items():
            if not isinstance(values, list) or len(values) != len(times):
                raise WeatherUnavailable(f"Incomplete {block} weather series for {name}.")
        for field in ("latitude", "longitude", "elevation"):
            if field in payload and not isinstance(payload[field], (int, float)):
                raise WeatherUnavailable(f"Invalid weather grid {field}.")
    return payload


def get_json(url: str, params: dict, cache_path: Optional[Path] = None) -> dict:
    """GET with the on-disk cache and the daily ceiling. A cache hit costs no request."""
    if cache_path is not None and cache_path.exists():
        try:
            return _validate_weather(json.loads(cache_path.read_text(encoding="utf-8")), params)
        except (ValueError, FileNotFoundError, WeatherUnavailable):
            pass  # Interrupted cache write. Recheck privacy and quota before fetching again.
    from src.privacy import check                            # coordinates leave the machine only as the setting allows
    check(url, params)
    _count_request()                                         # refuses before sending if the ceiling is reached
    q = urllib.parse.urlencode(params, safe=",")
    try:
        timeout = CFG.WEATHER_TIMEOUT_S
        if url == ENDPOINTS["forecast"]:
            timeout = min(timeout, 8.0)
        with urllib.request.urlopen(f"{url}?{q}", timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:300]
        raise WeatherUnavailable(f"{url} HTTP {exc.code}: {body}") from exc
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        cause = getattr(exc, "reason", exc)
        if isinstance(cause, PermissionError) or getattr(cause, "winerror", None) == 10013:
            raise WeatherAccessDenied("Windows or the app environment blocked the connection to Open-Meteo.") from exc
        if isinstance(cause, TimeoutError):
            raise WeatherUnavailable(f"Weather service timed out after {timeout:g} seconds. Please retry.") from exc
        raise WeatherUnavailable(f"{url} request failed: {exc}") from exc
    if isinstance(payload, dict) and payload.get("error"):
        raise WeatherUnavailable(f"{url} API error: {payload.get('reason')}")
    _validate_weather(payload, params)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


# --------------------------------------------------------------------------- the canonical frame
def _api_names(variables: tuple, averaging: str) -> list[str]:
    if averaging not in AVERAGING:
        raise ValueError(f"averaging must be chosen explicitly, one of {AVERAGING}; got {averaging!r}")
    suffix = "_instant" if averaging == "instant" else ""
    return [f"{v}{suffix}" if v in RADIATION else v for v in variables]


def _frame(payload: dict, block: str, variables: tuple, averaging: str, source: str, resolution: str,
           resolution_kind: str, lat: float, lon: float, elevation: Optional[float]) -> pd.DataFrame:
    data = payload.get(block) or {}
    if "time" not in data:
        raise WeatherUnavailable(f"{source}: no '{block}' block in the response")
    t = pd.to_datetime(data["time"], utc=True)              # timezone=GMT is requested: these are UTC
    out = pd.DataFrame({"time_utc": t})
    for v, api in zip(variables, _api_names(variables, averaging)):
        out[CANONICAL[v]] = pd.to_numeric(pd.Series(data.get(api, [np.nan] * len(t))), errors="coerce").to_numpy()
    for v in CANONICAL.values():
        if v not in out:
            out[v] = np.nan
    glat, glon = float(payload.get("latitude", np.nan)), float(payload.get("longitude", np.nan))
    out = out.assign(tier=TIERS[source], source=source, averaging=averaging, resolution=resolution,
                     resolution_kind=resolution_kind, requested_lat=lat, requested_lon=lon,
                     requested_elevation_m=np.nan if elevation is None else float(elevation), grid_lat=glat,
                     grid_lon=glon, grid_elevation_m=float(payload.get("elevation", np.nan)),
                     grid_distance_km=haversine_km(lat, lon, glat, glon) if math.isfinite(glat) else np.nan)
    return out[list(CANONICAL_COLUMNS)]


def fetch(source: str, lat: float, lon: float, start: date, end: date, *, averaging: str,
          tilt: Optional[float] = None, azimuth_pvlib: Optional[float] = None, variables: tuple = RADIATION + METEO,
          elevation: Optional[float] = None, issue_hour: Optional[datetime] = None, resolution: str = "hourly",
          model: Optional[str] = None, capture: bool = False) -> pd.DataFrame:
    """Weather from an Open-Meteo source as the canonical frame (UTC).

    ``averaging`` has NO default (see the module docstring). ``tilt`` / ``azimuth_pvlib`` are needed for GTI and are
    given in pvlib's convention; the conversion happens here, once. ``resolution``: "hourly", "15min" (forecast) or
    "native" (satellite). ``elevation`` is the requested site's elevation, kept for the card (downscaling is off).
    """
    if source not in ENDPOINTS:
        raise ValueError(f"unknown Open-Meteo source {source!r}")
    names = _api_names(variables, averaging)
    az_om = None if azimuth_pvlib is None else pvlib_to_openmeteo(azimuth_pvlib)
    params = {"latitude": round(float(lat), 4), "longitude": round(float(lon), 4), "timezone": "GMT",
              "wind_speed_unit": "ms", "elevation": "nan", "start_date": start.isoformat(), "end_date": end.isoformat()}
    if tilt is not None:
        params["tilt"] = float(tilt)
    if az_om is not None:
        params["azimuth"] = az_om
    if model:
        params["models"] = model
    block = "hourly"
    kind = "native hourly"
    if source == "satellite":
        if not model:
            # an unqualified request falls back to a blend that returned values for 2010 at an hourly step: that is
            # not satellite data (live-sites report). A satellite product must be named.
            raise ValueError("satellite requests must name the model (jma_jaxa_himawari | eumetsat_lsa_saf_iodc)")
        params["temporal_resolution"] = "native" if resolution == "native" else "hourly"
        kind = "native satellite step" if resolution == "native" else "hourly"
        names = [n for n, v in zip(names, variables) if v in RADIATION]
        variables = tuple(v for v in variables if v in RADIATION)
    elif source == "forecast" and resolution == "15min":
        block = "minutely_15"
        kind = "native 15-min" if subhourly_is_native(lat, lon) else "15-min interpolated from hourly"
    params[block if block != "hourly" else "hourly"] = ",".join(names)
    key = RequestKey(source, params["latitude"], params["longitude"], tilt, az_om, tuple(names),
                     None if issue_hour is None else pd.Timestamp(issue_hour).strftime("%Y-%m-%dT%H"),
                     resolution, averaging, params["start_date"], params["end_date"])
    payload = get_json(ENDPOINTS[source], params, key.path())
    frame = _frame(payload, block, variables, averaging, source, resolution, kind, float(lat), float(lon), elevation)
    if capture:
        # A cache bucket describes the request. Never label it as a provider model run.
        units = payload.get(block + "_units", {})
        if not isinstance(units, dict):
            raise WeatherUnavailable("Invalid weather units")
        for variable, name in zip(variables, names):
            unit = units.get(name)
            expected = {"temperature_2m": "\u00b0C", "wind_speed_10m": "m/s", "cloud_cover": "%"}.get(variable)
            if variable in RADIATION:
                expected = "W/m\u00b2"
            if expected and unit is not None and unit != expected:
                raise WeatherUnavailable(f"Unexpected unit for {variable}")
        frame.attrs["weather_snapshot"] = dict(provider="Open-Meteo", source=source,
            model=model or "provider default", requested_hour_utc=key.issue_hour,
            provider_issued_utc=None, read_utc=datetime.now(timezone.utc).isoformat(),
            response=json.dumps(payload, sort_keys=True, separators=(",", ":")))
    return frame


def measured(site_id: str, start=None, end=None) -> pd.DataFrame:
    """Tier 1: a site's own cleaned measured record as the canonical frame (irradiance as ``gti``)."""
    from src.registry import site_metadata
    from src.site_data import load_site_clean
    df = load_site_clean(site_id)
    m = site_metadata(site_id)
    t = pd.DatetimeIndex(df[CFG.TIME_COL]) - pd.Timedelta(hours=m["utc_offset_hours"])
    out = pd.DataFrame({"time_utc": t.tz_localize("UTC")})
    for v in CANONICAL.values():
        out[v] = np.nan
    out["gti"] = df["irradiance"].to_numpy(float)
    out["temp_air"] = df["ambient_temp"].to_numpy(float)
    out["wind_speed"] = df["wind_speed"].to_numpy(float)
    out = out.assign(tier=TIERS["measured"], source="measured", averaging="instant", resolution="native",
                     resolution_kind="native 10-min (on-site sensors)", requested_lat=m["latitude"],
                     requested_lon=m["longitude"], requested_elevation_m=np.nan, grid_lat=m["latitude"],
                     grid_lon=m["longitude"], grid_elevation_m=np.nan, grid_distance_km=0.0)
    if start is not None:
        out = out[out["time_utc"] >= pd.Timestamp(start, tz="UTC")]
    if end is not None:
        out = out[out["time_utc"] <= pd.Timestamp(end, tz="UTC")]
    return out[list(CANONICAL_COLUMNS)].reset_index(drop=True)
