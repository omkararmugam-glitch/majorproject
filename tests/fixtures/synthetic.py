"""SYNTHETIC test fixtures. Generated data, not measurement: never for training a reported model, never for evaluation,
never cited. They exist so the automatic ingestion can be tested on datasets that share NOTHING with any registered
site: different hemisphere, latitude, clock, sampling interval, capacity, temperature coefficient and column names.

Generation (pvlib): Ineichen clear sky at the site, times a per-day cloud factor (clear, broken and overcast days);
GHI split into DNI / DHI by Erbs; isotropic transposition to the plane; Faiman module temperature; DC power
P = capacity x POA / 1000 x (1 + gamma (Tmod - 25)) x derate, plus noise.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pvlib


@dataclass(frozen=True)
class SiteSpec:
    name: str
    lat: float
    lon: float
    utc_offset: float
    tilt: float
    azimuth: float
    capacity_w: float
    gamma: float
    freq: str
    start: str
    days: int
    columns: dict          # canonical-ish key -> the file's own column name
    seed: int


SITE_A = SiteSpec("SYNTHETIC_site_A", -33.9, 18.4, 2.0, 30.0, 0.0, 4800.0, -0.0038, "15min", "2021-01-01", 120,
                  {"time": "Timestamp", "power": "P_dc_W", "poa": "POA_Wm2", "ghi": "GHI_Wm2", "dhi": "DHI_Wm2",
                   "dni": "DNI_Wm2", "tmod": "Tmod_C", "tamb": "Tamb_C", "wind": "WS_ms"}, 11)
SITE_B = SiteSpec("SYNTHETIC_site_B", 45.2, -100.3, -6.0, 20.0, 180.0, 1300.0, -0.0029, "60min", "2019-05-01", 90,
                  {"time": "datetime", "power": "p_ac", "poa": "poa_global", "tmod": "module_temp",
                   "tamb": "air_temp", "wind": "wind_speed"}, 23)


def generate(spec: SiteSpec) -> pd.DataFrame:
    rng = np.random.default_rng(spec.seed)
    local = pd.date_range(spec.start, periods=int(spec.days * pd.Timedelta("1D") / pd.Timedelta(spec.freq)),
                          freq=spec.freq)
    aware = local.tz_localize(f"Etc/GMT{-int(spec.utc_offset):+d}") if spec.utc_offset == int(spec.utc_offset) else None
    loc = pvlib.location.Location(spec.lat, spec.lon, altitude=50)
    sp = loc.get_solarposition(aware)
    cs = loc.get_clearsky(aware, model="ineichen", linke_turbidity=3.5)
    day = local.normalize()
    kinds = rng.choice([1.0, 0.7, 0.3], size=spec.days, p=[0.45, 0.35, 0.20])
    k_day = pd.Series(kinds, index=pd.date_range(spec.start, periods=spec.days, freq="D")).reindex(day).to_numpy()
    noise = np.clip(1 + rng.normal(0, 0.12, len(local)) * (k_day < 1), 0.05, 1.3)
    ghi = np.clip(cs["ghi"].to_numpy() * k_day * noise, 0, None)
    dni_extra = pvlib.irradiance.get_extra_radiation(aware)
    erbs = pvlib.irradiance.erbs(ghi, sp["zenith"].to_numpy(), aware.dayofyear)
    dni, dhi = np.nan_to_num(erbs["dni"]), np.nan_to_num(erbs["dhi"])
    poa = pvlib.irradiance.get_total_irradiance(spec.tilt, spec.azimuth, sp["apparent_zenith"], sp["azimuth"],
                                                dni, ghi, dhi, albedo=0.2, model="isotropic")["poa_global"].to_numpy()
    poa = np.clip(np.nan_to_num(poa), 0, None)
    tamb = 18 + 8 * np.sin((local.hour + local.minute / 60 - 9) / 24 * 2 * np.pi) + rng.normal(0, 0.8, len(local))
    wind = np.clip(rng.gamma(2.0, 1.2, len(local)), 0.1, None)
    tmod = pvlib.temperature.faiman(poa, tamb, wind)
    power = spec.capacity_w * poa / 1000 * (1 + spec.gamma * (tmod - 25)) * 0.96
    power = np.clip(power + rng.normal(0, 0.004 * spec.capacity_w, len(local)) * (poa > 0), 0, None)
    c = spec.columns
    out = {c["time"]: local, c["power"]: power.round(1), c["poa"]: poa.round(1)}
    if "ghi" in c:
        out.update({c["ghi"]: ghi.round(1), c["dhi"]: dhi.round(1), c["dni"]: dni.round(1)})
    out.update({c["tmod"]: tmod.round(2), c["tamb"]: tamb.round(2), c["wind"]: wind.round(2)})
    df = pd.DataFrame(out)
    df.attrs["SYNTHETIC"] = f"{spec.name}: generated, not measured"
    _ = dni_extra
    return df
