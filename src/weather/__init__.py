"""Weather source abstraction: the model's inputs from three interchangeable providers.

    MeasuredProvider    — the cleaned on-site record (Tier 1, existing behaviour)
    ReanalysisProvider  — Open-Meteo archive API, ERA5, hourly (Tier 2)
    ForecastProvider    — Open-Meteo forecast API, hourly, up to ~7 days ahead (Tier 3)

Every provider returns a frame with columns ``time, Gt, Tamb, WS, Temp_Mid_avg`` where
``time`` is naive LOCAL STANDARD TIME (the dataset's convention, UTC + ``SITE_UTC_OFFSET_HOURS``).

Gridded providers — what is done to the raw API values (all documented, none silent):
  * Open-Meteo hourly radiation is the mean over the PRECEDING hour. Each row is stamped at
    the MIDPOINT of its averaging hour (UTC hour end − 30 min, converted to local time). At
    UTC+5:30 the midpoints fall on whole local hours. No interpolation to 10 minutes.
  * Open-Meteo returns horizontal irradiance (GHI, plus DHI and DNI). ``Gt`` is plane-of-
    array (site inference), so GHI is TRANSPOSED to the array plane with pvlib (isotropic
    sky, albedo ``CFG.GROUND_ALBEDO``) using the sun position at the hour midpoint. This is a
    material transformation, not a unit change; its error is part of the Tier 2 gap.
  * ``Temp_Mid_avg`` (module temperature) is not a weather variable. It is ESTIMATED from
    POA irradiance, air temperature and wind by ``CFG.MODULE_TEMP_MODEL``.
  * Wind is 10-m wind (``wind_speed_10m``, m/s); the on-site anemometer height is unknown.

Every API response is cached under ``CFG.WEATHER_CACHE_DIR`` keyed by provider, coordinates,
date range (and, for forecasts, the UTC issue date), so development never re-fetches.
A network or API failure raises ``WeatherUnavailable``; ``src.predict`` converts that into a
``PredictionResult`` recording the failure instead of raising.
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from src.config import CFG
from src.contracts import WeatherSource
from src.utils.logging_setup import get_logger

log = get_logger(__name__)

WEATHER_COLUMNS = ("irradiance", "ambient_temp", "wind_speed", "module_temp")
HOURLY_VARS = ("shortwave_radiation", "diffuse_radiation", "direct_normal_irradiance",
               "temperature_2m", "wind_speed_10m")


class WeatherUnavailable(RuntimeError):
    """The provider could not deliver weather (network error, API error, empty window)."""


@runtime_checkable
class WeatherProvider(Protocol):
    source: WeatherSource

    def get(self, start, end) -> pd.DataFrame:  # columns: timestamp, irradiance, ambient_temp, wind_speed, module_temp
        ...


# --------------------------------------------------------------------------- measured
class MeasuredProvider:
    """The cleaned on-site record. ``get`` returns every row with ``start <= time <= end``."""

    source = WeatherSource.MEASURED

    def __init__(self, frame: pd.DataFrame | None = None):
        self._frame = frame

    def get(self, start, end) -> pd.DataFrame:
        if self._frame is None:
            from src.clean import load_clean
            self._frame = load_clean()
        df = self._frame
        m = (df[CFG.TIME_COL] >= pd.Timestamp(start)) & (df[CFG.TIME_COL] <= pd.Timestamp(end))
        out = df.loc[m, [CFG.TIME_COL, *WEATHER_COLUMNS]].reset_index(drop=True)
        if out.empty:
            raise WeatherUnavailable(f"no measured rows between {start} and {end}")
        return out


# --------------------------------------------------------------------------- Open-Meteo
def _cache_file(provider: str, params: dict) -> Path:
    key = json.dumps(params, sort_keys=True)
    h = hashlib.sha1(key.encode()).hexdigest()[:10]
    tag = f"{provider}_{params['latitude']:.4f}_{params['longitude']:.4f}_{params['start_date']}_{params['end_date']}"
    return CFG.WEATHER_CACHE_DIR / f"{tag}_{h}.json"


def fetch_open_meteo(url: str, provider: str, params: dict, cache_tag: dict | None = None) -> dict:
    """GET an Open-Meteo endpoint with on-disk caching.

    Raises:
        WeatherUnavailable: on any network/HTTP/JSON error or an API error payload.
    """
    path = _cache_file(provider, {**params, **(cache_tag or {})})
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    from src.privacy import check                            # coordinates leave the machine only as the setting allows
    check(url, params)
    q = urllib.parse.urlencode(params)
    log.info("Fetching %s %s", provider, q)
    payload, last_exc = None, None
    for attempt in range(1 + CFG.WEATHER_RETRIES):
        try:
            with urllib.request.urlopen(f"{url}?{q}", timeout=CFG.WEATHER_TIMEOUT_S) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as exc:                    # 4xx: do not retry (bad request)
            last_exc = exc
            if exc.code < 500 and exc.code != 429:
                break
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_exc = exc
        if attempt < CFG.WEATHER_RETRIES:
            time.sleep(CFG.WEATHER_RETRY_BACKOFF_S * (attempt + 1))
    if payload is None:
        raise WeatherUnavailable(f"{provider} request failed: {last_exc}") from last_exc
    if payload.get("error") or "hourly" not in payload:
        raise WeatherUnavailable(f"{provider} API error: {payload.get('reason', payload)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def hourly_frame(payload: dict, utc_offset_hours: float) -> pd.DataFrame:
    """Raw Open-Meteo hourly payload -> frame stamped at the local-standard-time hour midpoint."""
    h = payload["hourly"]
    end_utc = pd.to_datetime(h["time"])                      # GMT, end of the averaging hour
    mid_local = end_utc - pd.Timedelta(minutes=30) + pd.Timedelta(hours=utc_offset_hours)
    out = pd.DataFrame({CFG.TIME_COL: mid_local, "interval_end_utc": end_utc})
    for v in HOURLY_VARS:
        out[v] = pd.to_numeric(pd.Series(h.get(v, [np.nan] * len(end_utc))), errors="coerce").to_numpy()
    return out


class _OpenMeteoProvider:
    """Shared logic: fetch, cache, transpose GHI -> POA, estimate module temperature."""

    url: str = ""
    name: str = ""
    source: WeatherSource

    def __init__(self, latitude: float | None = None, longitude: float | None = None,
                 tilt: float | None = None, azimuth: float | None = None,
                 utc_offset_hours: float | None = None, temp_model: str | None = None,
                 altitude: float | None = None, site_id: str | None = None):
        if None in (latitude, longitude, tilt, azimuth, utc_offset_hours):
            raise ValueError("a weather provider needs the site's latitude, longitude, tilt, azimuth and UTC offset "
                             "(src.registry.site_geometry): there is no default site")
        self.lat, self.lon, self.tilt, self.azimuth = float(latitude), float(longitude), float(tilt), float(azimuth)
        self.utc_offset = float(utc_offset_hours)
        self.altitude = 0.0 if altitude is None else float(altitude)     # sea level: pvlib's reference
        self.site_id = site_id
        self.temp_model = temp_model or CFG.MODULE_TEMP_MODEL

    @classmethod
    def for_site(cls, site_id: str, **kw):
        """A provider at ``site_id``'s own recorded geometry."""
        from src.registry import site_geometry
        g = site_geometry(site_id)
        return cls(g["lat"], g["lon"], g["tilt"], g["azimuth"], utc_offset_hours=g["utc_offset_hours"],
                   altitude=g["altitude"], site_id=site_id, **kw)

    def _params(self, start_d: date, end_d: date) -> dict:
        return {"latitude": round(self.lat, 4), "longitude": round(self.lon, 4),
                "start_date": start_d.isoformat(), "end_date": end_d.isoformat(),
                "hourly": ",".join(HOURLY_VARS), "timezone": "GMT", "wind_speed_unit": "ms"}

    def _cache_tag(self) -> dict:
        return {}

    def raw(self, start, end) -> pd.DataFrame:
        """Hourly API values (horizontal irradiance) for the local-time window [start, end]."""
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        off = pd.Timedelta(hours=self.utc_offset)
        # UTC dates covering the window (+1 h margin on each side for the hour-mean stamping)
        d0 = (s - off - pd.Timedelta(hours=1)).date()
        d1 = (e - off + pd.Timedelta(hours=1)).date()
        payload = fetch_open_meteo(self.url, self.name, self._params(d0, d1), self._cache_tag())
        hf = hourly_frame(payload, self.utc_offset)
        hf = hf.loc[(hf[CFG.TIME_COL] >= s) & (hf[CFG.TIME_COL] <= e)].reset_index(drop=True)
        if hf.empty or hf["shortwave_radiation"].isna().all():
            raise WeatherUnavailable(f"{self.name}: no data between {s} and {e}")
        return hf

    def clean_raw(self, hf: pd.DataFrame):
        """Steps 1-4 of the cleaning layer on the raw hourly API rows, BEFORE any derivation (src.cleaning.stage).
        Returns the surviving rows in the provider's raw layout and the StageResult."""
        from src.cleaning.stage import clean_weather
        canon = pd.DataFrame({"time_utc": pd.to_datetime(hf["interval_end_utc"]).dt.tz_localize("UTC"),
                              "ghi": hf["shortwave_radiation"], "dhi": hf["diffuse_radiation"],
                              "dni": hf["direct_normal_irradiance"], "temp_air": hf["temperature_2m"],
                              "wind_speed": hf["wind_speed_10m"]})
        res = clean_weather(canon, source=self.name, averaging="preceding_hour", lat=self.lat, lon=self.lon,
                            site_id=self.site_id, issue_time=getattr(self, "issued", None), source_table=f"weather:{self.name}")
        c = res.frame
        end_utc = c["time_utc"].dt.tz_localize(None)
        back = pd.DataFrame({CFG.TIME_COL: end_utc - pd.Timedelta(minutes=30) + pd.Timedelta(hours=self.utc_offset),
                             "interval_end_utc": end_utc, "shortwave_radiation": c["ghi"],
                             "diffuse_radiation": c["dhi"], "direct_normal_irradiance": c["dni"],
                             "temperature_2m": c["temp_air"], "wind_speed_10m": c["wind_speed"],
                             "provenance": c["provenance"], "night": c["night"], "in_metrics": c["in_metrics"],
                             "above_clear_sky_tolerance": c.get("above_clear_sky_tolerance", False)})
        return back.reset_index(drop=True), res

    def get(self, start, end) -> pd.DataFrame:
        from src.solar import module_temperature, solar_position, transpose_ghi
        hf, stage = self.clean_raw(self.raw(start, end))          # clean first; derive only from what survives
        if hf.empty:
            out = pd.DataFrame(columns=[CFG.TIME_COL, "irradiance", "ambient_temp", "wind_speed", "module_temp",
                                        "interval_end_utc", "time_utc", "ghi", "provenance", "night", "in_metrics"])
            out.attrs.update(cleaning=stage.record, quarantine=stage.quarantine)
            return out
        sp = solar_position(hf[CFG.TIME_COL], self.lat, self.lon, self.utc_offset, self.altitude)
        ghi = hf["shortwave_radiation"].to_numpy(float)
        dhi, dni = hf["diffuse_radiation"].to_numpy(float), hf["direct_normal_irradiance"].to_numpy(float)
        have_split = np.isfinite(dhi).all() and np.isfinite(dni).all()
        poa = transpose_ghi(hf[CFG.TIME_COL], ghi, self.lat, self.lon, tilt=self.tilt, azimuth=self.azimuth,
                            dhi=dhi if have_split else None, dni=dni if have_split else None,
                            utc_offset_hours=self.utc_offset, sp=sp)
        out = pd.DataFrame({CFG.TIME_COL: hf[CFG.TIME_COL],
                            "irradiance": poa,
                            "ambient_temp": hf["temperature_2m"].to_numpy(float),
                            "wind_speed": hf["wind_speed_10m"].to_numpy(float)})
        out["module_temp"] = module_temperature(out["irradiance"], out["ambient_temp"], out["wind_speed"], self.temp_model)
        out["ghi"], out["solar_elevation"] = ghi, sp["elevation"].to_numpy()
        out["interval_end_utc"] = hf["interval_end_utc"].to_numpy()
        out["time_utc"] = pd.to_datetime(hf["interval_end_utc"]).dt.tz_localize("UTC").to_numpy()
        for c in ("provenance", "night", "in_metrics", "above_clear_sky_tolerance"):
            out[c] = hf[c].to_numpy()
        from src.cleaning.stage import metric_mask
        out["in_metrics"] = metric_mask(out["irradiance"], out["night"])     # night gate + data-derived domain
        out.attrs.update(source=self.source.value, transposition="isotropic" if have_split else "erbs+isotropic",
                         temp_model=self.temp_model, lat=self.lat, lon=self.lon, tilt=self.tilt,
                         azimuth=self.azimuth, cleaning=stage.record, quarantine=stage.quarantine)
        return out


class ReanalysisProvider(_OpenMeteoProvider):
    """ERA5 reanalysis via the Open-Meteo archive API (hourly, ~0.25°, no API key)."""

    url = CFG.OPEN_METEO_ARCHIVE_URL
    name = "era5"
    source = WeatherSource.REANALYSIS

    def _params(self, start_d: date, end_d: date) -> dict:
        return {**super()._params(start_d, end_d), "models": "era5"}


class ForecastProvider(_OpenMeteoProvider):
    """Open-Meteo forecast API (hourly, up to ``CFG.FORECAST_MAX_DAYS`` ahead, no API key).

    The cache key includes the UTC issue date, so a new day fetches a fresh forecast while
    repeated runs on the same day reuse the cached response.
    """

    url = CFG.OPEN_METEO_FORECAST_URL
    name = "forecast"
    source = WeatherSource.FORECAST

    def __init__(self, *args, issued: date | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.issued = issued or datetime.now(timezone.utc).date()

    def _cache_tag(self) -> dict:
        return {"issued": self.issued.isoformat()}

    def raw(self, start, end) -> pd.DataFrame:
        last = self.issued + timedelta(days=CFG.FORECAST_MAX_DAYS)
        if pd.Timestamp(end).date() > last:
            raise WeatherUnavailable(f"forecast requested beyond {CFG.FORECAST_MAX_DAYS} days "
                                     f"(last available date {last})")
        return super().raw(start, end)
