"""Solar geometry, clear-sky irradiance, transposition and module temperature (pvlib wrappers).

Every function takes naive timestamps in the site's LOCAL STANDARD TIME (the convention
of the dataset's ``time`` column) plus a fixed UTC offset; there is no daylight saving.
The site coordinates and array geometry in ``CFG`` are INFERRED from the data
(``src/site_inference.py``), not supplied.
"""
from __future__ import annotations

from datetime import timedelta, timezone

import numpy as np
import pandas as pd
import pvlib

from src.config import CFG


class NoGeometry(ValueError):
    """A solar-geometry call was made without the site's own geometry. There is no default site."""


def _need(**kw) -> None:
    missing = [k for k, v in kw.items() if v is None]
    if missing:
        raise NoGeometry(f"solar geometry needs {', '.join(missing)} of the site (src.registry.site_geometry); "
                         "no other site's value is used")


def to_aware(local_times, utc_offset_hours: float = None) -> pd.DatetimeIndex:
    """Naive local-standard-time stamps -> tz-aware index with the SITE's fixed UTC offset (required)."""
    _need(utc_offset_hours=utc_offset_hours)
    off = utc_offset_hours
    idx = pd.DatetimeIndex(pd.to_datetime(local_times))
    if idx.tz is not None:
        return idx.tz_convert(timezone(timedelta(hours=off)))
    return idx.tz_localize(timezone(timedelta(hours=off)))


def solar_position(local_times, lat: float, lon: float, utc_offset_hours: float = None,
                   altitude: float = None) -> pd.DataFrame:
    """Apparent zenith/elevation and azimuth (degrees), indexed like ``local_times``."""
    _need(lat=lat, lon=lon, altitude=altitude)
    t = to_aware(local_times, utc_offset_hours)
    alt = altitude
    sp = pvlib.solarposition.get_solarposition(t, lat, lon, altitude=alt, method="nrel_numpy")
    return pd.DataFrame({"zenith": sp["apparent_zenith"].to_numpy(),
                         "elevation": sp["apparent_elevation"].to_numpy(),
                         "azimuth": sp["azimuth"].to_numpy()}, index=pd.DatetimeIndex(local_times))


def clearsky(local_times, lat: float, lon: float, *, tilt: float, azimuth: float,
             utc_offset_hours: float = None, linke_turbidity: float = None,
             altitude: float = None, sp: pd.DataFrame | None = None) -> pd.DataFrame:
    """Ineichen clear-sky GHI/DNI/DHI and the isotropic-transposed plane-of-array value.

    A fixed Linke turbidity (``CFG.LINKE_TURBIDITY``) is used rather than the pvlib
    climatology lookup: the data showed a free scale is needed anyway (see site inference).
    """
    _need(altitude=altitude)
    alt = altitude
    tl = CFG.LINKE_TURBIDITY if linke_turbidity is None else linke_turbidity
    if sp is None:
        sp = solar_position(local_times, lat, lon, utc_offset_hours, alt)
    doy = pd.DatetimeIndex(local_times).dayofyear
    ghi, dni, dhi = clear_components(sp, alt, tl, pvlib.irradiance.get_extra_radiation(doy))
    poa = poa_from_components(ghi, dni, dhi, sp, tilt, azimuth, doy)
    return pd.DataFrame({"clearsky_ghi": ghi, "clearsky_dni": dni, "clearsky_dhi": dhi, "clearsky_poa": poa},
                        index=pd.DatetimeIndex(local_times))


def clear_components(sp, altitude, turbidity, dni_extra):
    """Horizontal and beam components shared by all panel orientations at this location."""
    zen = sp["zenith"].to_numpy()
    # Ineichen divides by cos(zenith) after clipping it to zero below the horizon.
    sun = zen <= 90
    outputs = tuple(np.zeros(len(zen), dtype=float) for _ in range(3))
    if sun.any():
        am = pvlib.atmosphere.get_relative_airmass(zen[sun])
        absolute = pvlib.atmosphere.get_absolute_airmass(am, pvlib.atmosphere.alt2pres(altitude))
        tl = np.broadcast_to(turbidity, zen.shape)[sun]
        cs = pvlib.clearsky.ineichen(zen[sun], absolute, tl, altitude=altitude,
                                     dni_extra=np.asarray(dni_extra)[sun])
        for values, key in zip(outputs, ("ghi", "dni", "dhi")):
            values[sun] = np.nan_to_num(np.asarray(cs[key], float))
    return outputs


def poa_from_components(ghi, dni, dhi, sp: pd.DataFrame, tilt: float, azimuth: float, doy) -> np.ndarray:
    """Isotropic-sky transposition of (GHI, DNI, DHI) onto a plane (tilt, azimuth)."""
    tot = pvlib.irradiance.get_total_irradiance(
        surface_tilt=tilt, surface_azimuth=azimuth, solar_zenith=sp["zenith"].to_numpy(),
        solar_azimuth=sp["azimuth"].to_numpy(), dni=np.asarray(dni, float), ghi=np.asarray(ghi, float),
        dhi=np.asarray(dhi, float), albedo=CFG.GROUND_ALBEDO, model="isotropic")
    return np.clip(np.nan_to_num(np.asarray(tot["poa_global"], float)), 0, None)


def transpose_ghi(local_times, ghi, lat: float, lon: float, *, tilt: float, azimuth: float,
                  dhi=None, dni=None, utc_offset_hours: float = None, sp: pd.DataFrame | None = None,
                  altitude: float = 0.0) -> np.ndarray:
    """Transpose gridded GHI (W/m²) to the array plane — a MATERIAL transformation, not a unit change.

    If DHI/DNI are not supplied, GHI is split with the Erbs decomposition model first. Then the
    isotropic sky model and ``CFG.GROUND_ALBEDO`` give plane-of-array irradiance. Errors in
    the split (diffuse fraction) propagate into POA, most strongly at low sun.
    """
    if sp is None:
        sp = solar_position(local_times, lat, lon, utc_offset_hours, altitude)
    ghi = np.clip(np.asarray(ghi, float), 0, None)
    doy = pd.DatetimeIndex(local_times).dayofyear
    if dhi is None or dni is None:
        e = pvlib.irradiance.erbs(ghi, sp["zenith"].to_numpy(), doy)
        dni, dhi = np.asarray(e["dni"], float), np.asarray(e["dhi"], float)
    return poa_from_components(ghi, dni, dhi, sp, tilt, azimuth, doy)


def module_temperature(poa, tamb, ws, model: str = None) -> np.ndarray:
    """Estimate module temperature (°C) from irradiance, air temperature and wind.

    ``Temp_Mid_avg`` is a measured module temperature, not a weather variable; no weather
    API provides it. ``model`` is a key of ``CFG.MODULE_TEMP_MODELS`` (chosen on training
    days only, see ``src.tier2``).
    """
    name = CFG.MODULE_TEMP_MODEL if model is None else model
    kind, params = CFG.MODULE_TEMP_MODELS[name]
    poa, tamb, ws = (np.asarray(v, float) for v in (poa, tamb, ws))
    if kind == "sapm_module":
        return np.asarray(pvlib.temperature.sapm_module(poa, tamb, ws, params[0], params[1]), float)
    if kind == "sapm_cell":
        return np.asarray(pvlib.temperature.sapm_cell(poa, tamb, ws, *params), float)
    if kind == "faiman":
        return np.asarray(pvlib.temperature.faiman(poa, tamb, ws, *params), float)
    if kind == "noct":
        # simple NOCT model: Tm = Tamb + (NOCT - 20)/800 * POA  (wind-independent)
        return tamb + (params[0] - 20.0) / 800.0 * poa
    raise ValueError(f"unknown module temperature model {name!r}")


def solar_features(local_times, gt=None, lat: float = None, lon: float = None, tilt: float = None,
                   azimuth: float = None, utc_offset_hours: float = None, altitude: float = None) -> pd.DataFrame:
    """Solar-geometry features for the model, indexed positionally like ``local_times``.

    Columns: solar_elevation, solar_azimuth, solar_zenith, airmass, clearsky_ghi,
    clearsky_poa and (if ``gt`` given) clearsky_index = Gt / clear-sky irradiance on the
    plane of ``Gt`` (POA or GHI per ``CFG.GT_IS_POA``), with the denominator floored at
    ``CFG.CLEARSKY_MIN_W`` and the ratio clipped to ``CFG.CLEARSKY_INDEX_CLIP``.
    """
    _need(lat=lat, lon=lon, tilt=tilt, azimuth=azimuth, utc_offset_hours=utc_offset_hours, altitude=altitude)
    times = pd.DatetimeIndex(pd.to_datetime(np.asarray(local_times)))
    sp = solar_position(times, lat, lon, utc_offset_hours, altitude)
    cs = clearsky(times, lat, lon, tilt=tilt, azimuth=azimuth, utc_offset_hours=utc_offset_hours, altitude=altitude,
                  sp=sp)
    am = pvlib.atmosphere.get_relative_airmass(sp["zenith"].to_numpy())
    out = pd.DataFrame({
        "solar_elevation": sp["elevation"].to_numpy(),
        "solar_azimuth": sp["azimuth"].to_numpy(),
        "solar_zenith": sp["zenith"].to_numpy(),
        "airmass": np.nan_to_num(np.asarray(am, float), nan=CFG.AIRMASS_MAX).clip(0, CFG.AIRMASS_MAX),
        "clearsky_ghi": cs["clearsky_ghi"].to_numpy(),
        "clearsky_poa": cs["clearsky_poa"].to_numpy(),
    })
    if gt is not None:
        ref = out["clearsky_poa" if CFG.GT_IS_POA else "clearsky_ghi"].to_numpy()
        lo, hi = CFG.CLEARSKY_INDEX_CLIP
        out["clearsky_index"] = np.clip(np.asarray(gt, float) / np.maximum(ref, CFG.CLEARSKY_MIN_W), lo, hi)
    return out
