"""GTI versus pvlib transposition, scored against measured Gt at hit_2010 (pre-registration addendum G1-G6, b7f0087).

One archive request (ERA5, 2010, instant variables, cached). No model, no LLM, nothing written to
artifacts/evaluation/.

    python scripts/live_sites/gti_experiment.py
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pvlib  # noqa: E402

from src.clean import load_clean  # noqa: E402
from src.config import CFG  # noqa: E402
from src.registry import site_metadata  # noqa: E402
from src.solar import solar_features  # noqa: E402
from src.weather import client as W  # noqa: E402

OUT = ROOT / "artifacts" / "live_sites"
OUT.mkdir(parents=True, exist_ok=True)
ALBEDO, MIN_CELL, GTI_MARGIN = 0.20, 100, 2.0
SKY = ("isotropic", "haydavies", "perez")


def main() -> None:
    site = site_metadata(CFG.FROZEN_EVALUATION_SITE_ID)
    lat, lon, tilt, az, off = site["latitude"], site["longitude"], site["tilt"], site["azimuth"], site["utc_offset_hours"]
    wx = W.fetch("reanalysis", lat, lon, date(2009, 12, 31), date(2011, 1, 1), averaging="instant", tilt=tilt,
                 azimuth_pvlib=az, model="era5",
                 variables=("shortwave_radiation", "direct_normal_irradiance", "diffuse_radiation",
                            "global_tilted_irradiance"))
    if wx[["ghi", "dni", "dhi", "gti"]].isna().all().any():
        raise SystemExit("an instant variable came back empty: reported, not substituted with hour means")
    df = load_clean()
    meas = pd.DataFrame({"time_utc": (pd.DatetimeIndex(df[CFG.TIME_COL]) - pd.Timedelta(hours=off)).tz_localize("UTC"),
                         "local": df[CFG.TIME_COL].to_numpy(), "gt": df["irradiance"].to_numpy(float)})
    m = meas.merge(wx, on="time_utc", how="inner")
    assert (pd.DatetimeIndex(m["local"]).minute == 30).all()          # UTC instants fall on local :30
    t = pd.DatetimeIndex(m["time_utc"])
    sp = pvlib.solarposition.get_solarposition(t, lat, lon, altitude=__import__('src.registry', fromlist=['x']).site_geometry(CFG.FROZEN_EVALUATION_SITE_ID)["altitude"], method="nrel_numpy")
    dni_extra = pvlib.irradiance.get_extra_radiation(t)
    am = pvlib.atmosphere.get_relative_airmass(sp["apparent_zenith"].to_numpy())
    rows = {"gti_openmeteo": m["gti"].to_numpy(float)}
    for model in SKY:
        tot = pvlib.irradiance.get_total_irradiance(
            tilt, az, sp["apparent_zenith"].to_numpy(), sp["azimuth"].to_numpy(), m["dni"].to_numpy(float),
            m["ghi"].to_numpy(float), m["dhi"].to_numpy(float), dni_extra=np.asarray(dni_extra), airmass=am,
            albedo=ALBEDO, model=model)
        rows[f"pvlib_{model}"] = np.nan_to_num(np.asarray(tot["poa_global"], float))
    gt = m["gt"].to_numpy(float)
    from src.registry import site_geometry
    cs = solar_features(m["local"].to_numpy(), gt=gt, **site_geometry(CFG.FROZEN_EVALUATION_SITE_ID))[
        "clearsky_index"].to_numpy()
    csi_bin = np.where(cs < 0.40, "overcast", np.where(cs < 0.80, "partly cloudy", "clear"))
    hour = pd.DatetimeIndex(m["local"]).hour.to_numpy()

    def score(p, mask=None):
        mask = np.ones(len(gt), bool) if mask is None else mask
        n = int(mask.sum())
        if n < MIN_CELL:
            return {"n": n, "mae": None, "bias": None, "status": f"insufficient (n = {n})"}
        e = p[mask] - gt[mask]
        return {"n": n, "mae": float(np.abs(e).mean()), "bias": float(e.mean()), "status": "scored"}

    table = {"measured_gt": {"n": len(gt), "mae": 0.0, "bias": 0.0, "mean_w_m2": float(gt.mean())}}
    table |= {k: {**score(v), "mean_w_m2": float(v.mean())} for k, v in rows.items()}
    by_csi = {k: {b: score(v, csi_bin == b) for b in ("overcast", "partly cloudy", "clear")} for k, v in rows.items()}
    by_hour = {k: {int(h): score(v, hour == h) for h in sorted(set(hour))} for k, v in rows.items()}
    best = min(rows, key=lambda k: table[k]["mae"])
    use_gti = table["gti_openmeteo"]["mae"] <= table[best]["mae"] + GTI_MARGIN
    decision = {"rule": "lowest overall MAE among the four paths; GTI if within 2.0 W/m2 of it (preregistration G5)",
                "lowest_mae_path": best, "gti_within_margin": bool(use_gti),
                "live_mode_path": "gti_openmeteo" if use_gti else best}
    out = {"preregistration": "artifacts/prediction_v2/preregistration.md addendum G1-G6 (commit b7f0087)",
           "weather": "Open-Meteo Historical Weather API, models=era5, *_instant variables, elevation=nan",
           "grid_cell": {"lat": float(wx["grid_lat"].iloc[0]), "lon": float(wx["grid_lon"].iloc[0]),
                         "elevation_m": float(wx["grid_elevation_m"].iloc[0]),
                         "distance_km": float(wx["grid_distance_km"].iloc[0])},
           "geometry": {"tilt": tilt, "azimuth_pvlib": az, "azimuth_openmeteo": W.pvlib_to_openmeteo(az), "albedo": ALBEDO},
           "n_rows": len(gt), "n_days": int(pd.DatetimeIndex(m["local"]).normalize().nunique()),
           "table": table, "by_csi": by_csi, "by_hour": by_hour, "decision": decision}
    (OUT / "gti_experiment.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for k, v in table.items():
        print(f"{k:16s} n={v['n']} MAE={v['mae']} bias={v['bias']}")
    print(decision)


if __name__ == "__main__":
    main()
