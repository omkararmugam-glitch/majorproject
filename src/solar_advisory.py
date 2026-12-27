"""Read-only scenario and performance calculations. No equipment actions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pvlib

from src.solar import module_temperature


@dataclass(frozen=True)
class Plant:
    dc_kw: float
    tilt: float
    azimuth: float
    loss: float
    gamma: float = -0.004

    def __post_init__(self):
        if not (
            0 < self.dc_kw < np.inf
            and 0 <= self.tilt <= 90
            and 0 <= self.azimuth < 360
            and 0 <= self.loss < 1
            and -0.02 <= self.gamma <= 0
        ):
            raise ValueError(
                "Check kW, angles, loss fraction and temperature coefficient"
            )


def simulate(
    plant: Plant, weather: pd.DataFrame, latitude: float, longitude: float
) -> pd.DataFrame:
    """All-sky irradiance in W/m2. External cloud assumptions belong in irradiance."""
    t = weather.index
    if (
        not isinstance(t, pd.DatetimeIndex)
        or t.tz is None
        or t.has_duplicates
        or not t.is_monotonic_increasing
    ):
        raise ValueError("Require unique timezone-aware times")
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError("Invalid coordinates")
    w = weather[["ghi", "dhi", "dni", "temp_air", "wind_speed"]].astype(float)
    if not np.isfinite(w).all().all() or (w.drop(columns="temp_air") < 0).any().any():
        raise ValueError("Invalid or missing weather")
    sun = pvlib.solarposition.get_solarposition(t, latitude, longitude)
    poa = pvlib.irradiance.get_total_irradiance(
        plant.tilt, plant.azimuth, sun.apparent_zenith, sun.azimuth, w.dni, w.ghi, w.dhi
    ).poa_global.where(sun.apparent_elevation > 0, 0)
    temp = module_temperature(poa, w.temp_air, w.wind_speed)
    dc = pvlib.pvsystem.pvwatts_dc(poa, temp, plant.dc_kw, plant.gamma)
    return pd.DataFrame(
        dict(
            poa_w_m2=poa,
            module_c=temp,
            expected_kw=dc.clip(lower=0) * (1 - plant.loss),
            thermal_delta_kw=dc - plant.dc_kw * poa / 1000,
        ),
        index=t,
    )


def performance(frame: pd.DataFrame, dc_kw: float) -> dict:
    """Observed-window metrics on matched average-power intervals. Require a complete grid."""
    t = frame.index
    if (
        not isinstance(t, pd.DatetimeIndex)
        or len(t) < 2
        or t.tz is None
        or not 0 < dc_kw < np.inf
    ):
        raise ValueError("Require timestamped intervals and positive DC nameplate")
    step = t[1] - t[0]
    if step <= pd.Timedelta(0) or not t.to_series().diff().dropna().eq(step).all():
        raise ValueError("Incomplete interval grid")
    a = frame[["actual_kw", "expected_kw", "poa_w_m2"]]
    if not np.isfinite(a).all().all() or (a < 0).any().any():
        raise ValueError("Missing or negative values")
    h = step / pd.Timedelta(hours=1)
    observed = a.actual_kw.sum() * h
    irradiation = a.poa_w_m2.sum() * h / 1000
    return dict(
        actual_kwh=observed,
        expected_kwh=a.expected_kw.sum() * h,
        specific_yield=observed / dc_kw,
        capacity_factor=observed / (dc_kw * h * len(a)),
        performance_ratio=observed / (dc_kw * irradiation) if irradiation > 0 else None,
    )


def screen(frame: pd.DataFrame, dc_kw: float, window: int = 72) -> pd.Series:
    """Prior daylight median and MAD. Unknown until a full reference window exists."""
    if (
        not 0 < dc_kw < np.inf
        or window < 10
        or frame.index.has_duplicates
        or not frame.index.is_monotonic_increasing
    ):
        raise ValueError("Check history, order and capacity")
    residual = (
        (frame.actual_kw - frame.expected_kw)
        .where(frame.expected_kw > 0.05 * dc_kw)
        .dropna()
    )
    history = residual.shift(1).rolling(window)
    mad = history.apply(lambda x: np.median(np.abs(x - np.median(x))), raw=True)
    threshold = history.median() - 3.5 * (1.4826 * mad).clip(lower=0.01 * dc_kw)
    flags = (residual < threshold).astype("boolean").mask(threshold.isna())
    return flags.reindex(frame.index).rename("review_required")
