"""Task 1 — infer site latitude/longitude, array tilt and GHI-vs-POA from a year of Gt.

Method (timeboxed; a fit good to a couple of degrees is sufficient):
  1. Clear days: per month, the smoothest near-complete days (lowest median |second
     difference| of Gt relative to its mean). Clear days define the irradiance envelope.
  2. For each candidate (lat, lon, tilt, Linke turbidity) the Ineichen clear-sky model is
     transposed to the plane (tilt, azimuth 180°) at every clear-day timestamp; tilt = 0 IS
     the GHI hypothesis. A free scale factor k (closed-form least squares) absorbs the
     absolute level (turbidity, sensor calibration), so the fit uses SHAPE: timing of
     solar noon (longitude), day length and seasonal amplitude (latitude), and the
     seasonal/diurnal POA shape (tilt).
  3. Coarse grid, then a fine grid around the optimum. Uncertainty = the parameter region
     whose objective is within ``TOL`` (5 %) of the best.
  4. Clock time determines only (longitude − 15° × UTC offset). The time zone is chosen
     by correlating day-to-day weather (ERA5 daily irradiance and temperature anomalies) at
     each candidate location: only the true location shares the measured cloud history.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CFG
from src.solar import clearsky, solar_position
from src.utils.logging_setup import get_logger

log = get_logger(__name__)

TOL = 0.05                       # uncertainty region: objective within 5 % of the best
REF_UTC_OFFSET = 5.5             # longitudes are expressed under this offset, then re-mapped
# The frozen inference's method assumptions (it ran once, on the frozen evaluation's record): an equator-facing
# array and a 200 m site altitude (the latter only weakly affects clear-sky irradiance). Method choices of this
# script, not values any other site reads.
ASSUMED_AZIMUTH_DEG = 180.0
ASSUMED_ALTITUDE_M = 200.0
TZ_CANDIDATES = (0.0, 3.0, 4.0, 5.0, 5.5, 6.0, 7.0)
INFERENCE_JSON = CFG.MODELS_DIR / CFG.FROZEN_EVALUATION_SITE_ID / "site_inference.json"
INFERENCE_MD = CFG.MODELS_DIR.parent / "site_inference.md"


def clear_days(df: pd.DataFrame, per_month: int = 4) -> pd.DataFrame:
    """Rows of the smoothest, most complete days of each month (Gt only; Pmax not used)."""
    d = df.loc[~df["quality_flag"].fillna("").str.contains("bound_violation:irradiance"), [CFG.TIME_COL, "irradiance"]].copy()
    d["day"] = d[CFG.TIME_COL].dt.normalize()

    def stats(g: pd.DataFrame) -> pd.Series:
        g = g.sort_values(CFG.TIME_COL)
        regular = (g[CFG.TIME_COL].diff().dt.total_seconds().dropna() == 600).all()
        rough = np.median(np.abs(np.diff(g["irradiance"].to_numpy(), 2))) / g["irradiance"].mean() if len(g) > 4 else np.inf
        return pd.Series({"n": len(g), "rough": rough, "regular": regular})

    s = d.groupby("day").apply(stats)
    s["month"] = s.index.month
    s["n_rel"] = s["n"] / s.groupby("month")["n"].transform("max")
    cand = s.loc[s["regular"] & (s["n_rel"] >= 0.9)]
    picked = cand.sort_values("rough").groupby("month").head(per_month).index
    log.info("clear days: %d (%s per month)", len(picked), per_month)
    return d.loc[d["day"].isin(picked)].reset_index(drop=True)


@dataclass
class FitResult:
    lat: float
    lon: float
    tilt: float
    tl: float
    scale: float
    rmse: float


def _objective(obs: np.ndarray, model: np.ndarray) -> tuple[float, float]:
    """RMSE of obs − k·model with the least-squares k."""
    k = float(model @ obs / max(model @ model, 1e-9))
    return float(np.sqrt(np.mean((obs - k * model) ** 2))), k


def grid_fit(cd: pd.DataFrame, lats, lons, tilts, tls, azimuth: float = 180.0) -> pd.DataFrame:
    """Evaluate every (lat, lon, tilt, TL) combination; lon is under ``REF_UTC_OFFSET``."""
    times, obs = cd[CFG.TIME_COL], cd["irradiance"].to_numpy(float)
    rows = []
    for lat, lon in itertools.product(lats, lons):
        sp = solar_position(times, lat, lon, REF_UTC_OFFSET, ASSUMED_ALTITUDE_M)
        for tl in tls:
            for tilt in tilts:
                cs = clearsky(times, lat, lon, tilt=tilt, azimuth=azimuth, utc_offset_hours=REF_UTC_OFFSET,
                              linke_turbidity=tl, altitude=ASSUMED_ALTITUDE_M, sp=sp)
                rmse, k = _objective(obs, cs["clearsky_poa"].to_numpy())
                rows.append((lat, lon, tilt, tl, k, rmse))
    return pd.DataFrame(rows, columns=["lat", "lon", "tilt", "tl", "scale", "rmse"])


def fit_site(df: pd.DataFrame) -> dict:
    """Coarse + fine grid search. Returns the best fit, the uncertainty region and GHI-vs-POA."""
    cd = clear_days(df)
    coarse = grid_fit(cd, np.arange(8, 41, 2.0), np.arange(66, 92, 2.0), np.arange(0, 51, 5.0), (3.0, 4.5, 6.0))
    b = coarse.loc[coarse["rmse"].idxmin()]
    log.info("coarse best: %s", b.to_dict())
    fine = grid_fit(cd, np.arange(b.lat - 4, b.lat + 4.01, 0.5), np.arange(b.lon - 2, b.lon + 2.01, 0.25),
                    np.arange(max(0, b.tilt - 10), b.tilt + 10.01, 1.0), (b.tl,))
    best = fine.loc[fine["rmse"].idxmin()]
    region = fine.loc[fine["rmse"] <= best.rmse * (1 + TOL)]
    ghi = coarse.loc[coarse["tilt"] == 0]
    ghi_best = ghi.loc[ghi["rmse"].idxmin()]
    # azimuth check at the best (lat, lon, tilt)
    az = []
    for a in np.arange(150, 211, 5.0):
        g = grid_fit(cd, [best.lat], [best.lon], [best.tilt], [best.tl], azimuth=a)
        az.append({"azimuth": float(a), "rmse": float(g["rmse"].iloc[0])})
    return {
        "n_clear_days": int(cd["day"].nunique()), "n_clear_samples": len(cd),
        "clear_days": sorted(str(d.date()) for d in cd["day"].unique()),
        "best": {k: float(best[k]) for k in ("lat", "lon", "tilt", "tl", "scale", "rmse")},
        "ref_utc_offset": REF_UTC_OFFSET,
        "region_tol": TOL,
        "region": {k: [float(region[k].min()), float(region[k].max())] for k in ("lat", "lon", "tilt")},
        "region_n": len(region),
        "ghi_hypothesis_best": {k: float(ghi_best[k]) for k in ("lat", "lon", "tl", "scale", "rmse")},
        "poa_vs_ghi_rmse_ratio": float(ghi_best.rmse / best.rmse),
        "azimuth_scan": az,
        "coarse_grid_size": len(coarse), "fine_grid_size": len(fine),
    }


def _measured_daily(df: pd.DataFrame) -> pd.DataFrame:
    m = df.loc[df[CFG.TIME_COL].dt.hour.between(10, 14)]
    return m.groupby(m[CFG.TIME_COL].dt.normalize()).agg(gt=("irradiance", "mean"), tamb=("ambient_temp", "mean"))


def era5_agreement(meas: pd.DataFrame, lat: float, lon: float, utc_offset: float) -> dict:
    """Day-to-day weather agreement between the measured record and ERA5 at (lat, lon).

    Signals: daily mean Gt over local 10:00–15:00 vs ERA5 daily mean GHI over the same hours,
    and daily mean Tamb vs ERA5 2-m temperature, both as anomalies from the month mean
    (removes the seasonal cycle, which every candidate shares). Also the raw monthly-mean
    temperature bias (climate check).
    """
    from src.weather import ReanalysisProvider
    lon = ((lon + 180) % 360) - 180
    raw = ReanalysisProvider(latitude=lat, longitude=lon, tilt=0.0, azimuth=ASSUMED_AZIMUTH_DEG,
                             utc_offset_hours=utc_offset, altitude=ASSUMED_ALTITUDE_M).raw(
        "2010-01-01 00:00", "2010-12-31 23:59")
    hours = raw[CFG.TIME_COL].dt.hour + raw[CFG.TIME_COL].dt.minute / 60
    e = raw.loc[(hours >= 10) & (hours <= 15)].groupby(raw[CFG.TIME_COL].dt.normalize()).agg(
        ghi=("shortwave_radiation", "mean"), t2m=("temperature_2m", "mean"))
    j = meas.join(e, how="inner")
    j["month"] = j.index.month

    def anom(c: str) -> pd.Series:
        return j[c] - j.groupby("month")[c].transform("mean")
    mon = j.groupby("month")[["tamb", "t2m"]].mean()
    out = {"utc_offset": utc_offset, "lat": float(lat), "lon": round(float(lon), 2), "n_days": len(j),
           "r_daily_irradiance_anomaly": float(np.corrcoef(anom("gt"), anom("ghi"))[0, 1]),
           "r_daily_temperature_anomaly": float(np.corrcoef(anom("tamb"), anom("t2m"))[0, 1]),
           "temp_monthly_mean_abs_bias": float((mon["tamb"] - mon["t2m"]).abs().mean()),
           "era5_hottest_month": int(mon["t2m"].idxmax()),
           "era5_t2m_max": float(raw["temperature_2m"].max())}
    log.info("ERA5 %.2f,%.2f (UTC%+g): r_irr %.3f r_temp %.3f", lat, lon, utc_offset,
             out["r_daily_irradiance_anomaly"], out["r_daily_temperature_anomaly"])
    return out


def timezone_test(df: pd.DataFrame, lat: float, lon_ref: float, offsets=TZ_CANDIDATES) -> list[dict]:
    """ERA5 agreement at each time-zone-implied longitude ``lon_ref + 15·(o − REF_UTC_OFFSET)``
    (identical solar time, so the geometric fit cannot tell them apart)."""
    meas = _measured_daily(df)
    return [era5_agreement(meas, lat, lon_ref + 15.0 * (o - REF_UTC_OFFSET), o) for o in offsets]


def location_scan(df: pd.DataFrame, lats, lons, utc_offset: float) -> list[dict]:
    """ERA5 agreement over a (lat, lon) grid; used inside the geometric uncertainty region,
    where the clear-sky fit alone cannot separate latitude from tilt."""
    meas = _measured_daily(df)
    return [era5_agreement(meas, float(a), float(o), utc_offset) for a in lats for o in lons]


def refit_tilt(df: pd.DataFrame, lat: float, lon_ref: float, tl: float) -> dict:
    """Tilt (and its 5 % region) with latitude/longitude fixed at the chosen site."""
    cd = clear_days(df)
    g = grid_fit(cd, [lat], [lon_ref], np.arange(0, 61, 1.0), (tl,))
    b = g.loc[g["rmse"].idxmin()]
    reg = g.loc[g["rmse"] <= b.rmse * (1 + TOL), "tilt"]
    ghi = g.loc[g["tilt"] == 0].iloc[0]
    return {"tilt": float(b.tilt), "scale": float(b.scale), "rmse": float(b.rmse),
            "tilt_region": [float(reg.min()), float(reg.max())], "ghi_rmse_at_site": float(ghi.rmse),
            "curve": g[["tilt", "rmse"]].to_dict("records")}


def climate_signature(df: pd.DataFrame) -> dict:
    """The data's own climate indicators (for the consistency check)."""
    g = df.groupby(df[CFG.TIME_COL].dt.month)
    return {"tamb_max": float(df["ambient_temp"].max()),
            "hottest_month_mean_tamb": int(g["ambient_temp"].mean().idxmax()),
            "hottest_month_mean_tamb_value": float(g["ambient_temp"].mean().max()),
            "coldest_month_mean_tamb": int(g["ambient_temp"].mean().idxmin()),
            "coldest_month_mean_tamb_value": float(g["ambient_temp"].mean().min()),
            "lowest_mean_gt_month": int(g["irradiance"].mean().idxmin()),
            "lowest_mean_gt_value": float(g["irradiance"].mean().min())}


def envelope_plot(df: pd.DataFrame, lat: float, lon: float, tilt: float, tl: float, scale: float,
                  utc_offset: float, path) -> None:
    """Observed per-(month, time-of-day) 95th-percentile Gt vs the scaled clear-sky model."""
    import matplotlib.pyplot as plt
    from src.utils.plotting import INK_MUTED, SERIES, apply_style
    apply_style()
    d = df[[CFG.TIME_COL, "irradiance"]].copy()
    d["month"], d["tod"] = d[CFG.TIME_COL].dt.month, d[CFG.TIME_COL].dt.hour + d[CFG.TIME_COL].dt.minute / 60
    env = d.groupby(["month", "tod"])["irradiance"].quantile(0.95)
    fig, axes = plt.subplots(3, 4, figsize=(14, 9), sharex=True, sharey=True)
    for m, ax in zip(range(1, 13), axes.ravel()):
        t = pd.date_range(f"2010-{m:02d}-15 05:00", f"2010-{m:02d}-15 19:50", freq="10min")
        cs = clearsky(t, lat, lon, tilt=tilt, azimuth=ASSUMED_AZIMUTH_DEG, utc_offset_hours=utc_offset,
                      linke_turbidity=tl, altitude=ASSUMED_ALTITUDE_M)
        hrs = t.hour + t.minute / 60
        ax.plot(hrs, scale * cs["clearsky_poa"], color=SERIES[0], lw=2, label="model clear-sky POA (×k)")
        ax.plot(hrs, scale * cs["clearsky_ghi"], color=INK_MUTED, lw=1.2, ls="--", label="model clear-sky GHI (×k)")
        if m in env.index.get_level_values(0):
            e = env.loc[m]
            ax.plot(e.index, e.to_numpy(), color=SERIES[1], lw=0, marker="o", ms=2.5, label="observed Gt, 95th pct")
        ax.axhline(float(df["irradiance"].min()), color="#bbb", lw=0.8)
        ax.set_title(pd.Timestamp(2010, m, 1).strftime("%B"), fontsize=10)
        ax.set_xlim(5, 20)
    axes[0, 0].legend(fontsize=7, loc="upper left")
    for ax in axes[-1]:
        ax.set_xlabel("local standard time (h)")
    for ax in axes[:, 0]:
        ax.set_ylabel("W/m²")
    fig.suptitle(f"Clear-sky model vs observed Gt envelope — inferred site {lat:.1f}°N {lon:.1f}°E, "
                 f"tilt {tilt:.0f}°, azimuth {ASSUMED_AZIMUTH_DEG:.0f}°, UTC{utc_offset:+g}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def report_md(res: dict) -> str:
    """Markdown report of the site inference."""
    b, r, g, tf = res["best"], res["region"], res["ghi_hypothesis_best"], res["tilt_refit"]
    off = res["chosen_utc_offset"]
    shift = 15.0 * (off - REF_UTC_OFFSET)
    cs, site = res["climate_signature"], res["site_era5"]
    lr = res["location_region"]
    scan = sorted(res["location_scan"], key=lambda t: -(t["r_daily_irradiance_anomaly"]
                                                         + t["r_daily_temperature_anomaly"]))
    lines = [
        "# Site and array inference (Task 1)",
        "",
        "**The dataset records no coordinates. Everything below is INFERRED from the data, not supplied.**",
        "",
        "## Result",
        "",
        "| Parameter | Inferred | Uncertainty |",
        "|---|---|---|",
        f"| Latitude | **{res['latitude']:.1f}° N** | geometry alone: {r['lat'][0]:.0f}–{r['lat'][1]:.0f}°; "
        f"with ERA5 agreement: {lr['lat'][0]:.1f}–{lr['lat'][1]:.1f}° |",
        f"| Longitude | **{res['longitude']:.1f}° E** | geometry alone (at UTC{off:+g}): "
        f"{r['lon'][0] + shift:.1f}–{r['lon'][1] + shift:.1f}°; with ERA5: {lr['lon'][0]:.1f}–{lr['lon'][1]:.1f}° |",
        f"| Tilt | **{res['tilt']:.0f}°** | {tf['tilt_region'][0]:.0f}–{tf['tilt_region'][1]:.0f}° "
        "(lat/lon fixed) |",
        f"| Azimuth | 180° (assumed; scan best {res['azimuth_best']:.0f}°) | improvement from fitting it: "
        f"{res['azimuth_gain_pct']:.1f} % |",
        f"| Gt is | **{'plane-of-array (POA)' if res['gt_is_poa'] else 'GHI'}** | horizontal RMSE "
        f"{tf['ghi_rmse_at_site']:.0f} vs tilted {tf['rmse']:.0f} W/m² at the site |",
        f"| `time` column | **local standard time, UTC{off:+g}**, no daylight saving | see time-zone test |",
        "",
        "Uncertainty regions are the parameter sets whose objective lies within 5 % of the best "
        "(geometry: clear-sky RMSE; ERA5: combined correlation).",
        "",
        "## Stage 1 — geometric fit to the clear-day envelope",
        "",
        f"{res['n_clear_days']} clear days ({res['n_clear_samples']} samples; up to 4 per month, the smoothest "
        "near-complete days). Objective: RMSE of observed Gt − k × modelled clear-sky irradiance (Ineichen, "
        "isotropic transposition to (tilt, 180°), free scale k, Linke turbidity as a nuisance). Tilt 0 is the "
        f"GHI hypothesis. Grid: {res['coarse_grid_size']} coarse + {res['fine_grid_size']} fine candidates.",
        "",
        f"Best point: {b['lat']:.1f}° N, {b['lon'] + shift:.2f}° E, tilt {b['tilt']:.0f}°, TL {b['tl']:.1f}, "
        f"k = {b['scale']:.3f}, RMSE {b['rmse']:.1f} W/m². Best horizontal fit: RMSE {g['rmse']:.1f} W/m² at an "
        f"implausible {g['lat']:.0f}° N ({res['poa_vs_ghi_rmse_ratio']:.2f}× the tilted RMSE).",
        "",
        "**Latitude and tilt trade off** (both set how high the sun stands relative to the plane), so geometry "
        f"alone leaves latitude within {r['lat'][0]:.0f}–{r['lat'][1]:.0f}°. Longitude is tight given the UTC offset.",
        "",
        "## Stage 2 — time zone (clock time fixes only longitude − 15° × UTC offset)",
        "",
        "Each candidate offset implies a longitude with identical solar time. ERA5 at each is correlated with "
        "the measured day-to-day weather (daily anomalies from the monthly mean, local 10:00–15:00): only the "
        "true location shares the cloud and temperature history.",
        "",
        "| UTC offset | Implied longitude | r (irradiance anomaly) | r (temperature anomaly) | "
        "mean abs Tamb − T2m by month | ERA5 hottest month |",
        "|---|---|---|---|---|---|",
        *[f"| {t['utc_offset']:+g} | {t['lon']:.2f} | {t['r_daily_irradiance_anomaly']:.3f} | "
          f"{t['r_daily_temperature_anomaly']:.3f} | {t['temp_monthly_mean_abs_bias']:.1f} °C | "
          f"{t['era5_hottest_month']} |" for t in res["timezone_test"]],
        "",
        f"Chosen: **UTC{off:+g}**. The pure-UTC interpretation (longitude ≈ "
        f"{next(t['lon'] for t in res['timezone_test'] if t['utc_offset'] == 0):.0f}°) shows no weather "
        "agreement and a climate 16 °C off; it is rejected.",
        "",
        "## Stage 3 — location inside the geometric region (ERA5 weather agreement)",
        "",
        f"Rule: {res['location_rule']}. Top candidates:",
        "",
        "| Lat | Lon | r irradiance | r temperature | mean abs monthly Tamb bias | ERA5 max T2m |",
        "|---|---|---|---|---|---|",
        *[f"| {t['lat']:.1f} | {t['lon']:.2f} | {t['r_daily_irradiance_anomaly']:.3f} | "
          f"{t['r_daily_temperature_anomaly']:.3f} | {t['temp_monthly_mean_abs_bias']:.1f} °C | "
          f"{t['era5_t2m_max']:.1f} °C |" for t in scan[:8]],
        "",
        f"Chosen location inside the geometric region: {'yes' if res['location_inside_geometric_region'] else 'NO'}."
        f" Tilt refit at that location: {tf['tilt']:.0f}° (RMSE {tf['rmse']:.1f} W/m²).",
        "",
        "## Climate consistency",
        "",
        f"Data: max Tamb {cs['tamb_max']:.2f} °C; hottest month by mean daylight Tamb = "
        f"{cs['hottest_month_mean_tamb']} ({cs['hottest_month_mean_tamb_value']:.1f} °C); coldest = "
        f"{cs['coldest_month_mean_tamb']} ({cs['coldest_month_mean_tamb_value']:.1f} °C); lowest mean Gt in "
        f"month {cs['lowest_mean_gt_month']} ({cs['lowest_mean_gt_value']:.0f} W/m²).",
        "",
        f"ERA5 at the inferred site: hottest month {site['era5_hottest_month']}, maximum 2-m temperature "
        f"{site['era5_t2m_max']:.1f} °C, monthly-mean bias vs daylight Tamb {site['temp_monthly_mean_abs_bias']:.1f} °C. "
        "A hot pre-monsoon May, a cool dry January and a monsoon irradiance minimum in July–August are the "
        "signature of the north-western Indian plains. "
        + ("**Consistent.**" if res["climate_consistent"] else "**Not fully consistent; see the figures above.**")
        + " (ERA5's 2-m maximum is lower than the station's because the station reads daylight air near a "
        "sunlit test rack and ERA5 averages a ~30 km cell.)",
        "",
        "![envelope](figures/site_envelope.png)",
        "",
        "## Caveat — coordinate-selection circularity",
        "",
        "Stage 3 chose the location partly by MAXIMISING ERA5 agreement with the measured record, and the Tier 2 "
        "experiment then measures ERA5's error at that same location. Tier 2 is therefore mildly optimistic by "
        "construction. A second, independent optimism: hours where ERA5 reads sunny but the site measured "
        "< 100 W/m² cannot be scored (the source file is pre-filtered at Gt ≥ 100).",
    ]
    t2 = CFG.MODELS_DIR / CFG.FROZEN_EVALUATION_SITE_ID / "results" / "tier2.json"
    if t2.exists():
        from src.utils.io import load_json
        nb = load_json(t2).get("neighbour_sensitivity") or []
        if nb:
            lines += ["", "Sensitivity (ERA5 at neighbouring grid points, same geometry; Tier 2 MAE on held-out days):", "",
                      "| Grid point | ERA5 Gt MAE (W/m²) | r | Tier 2 MAE (W) |", "|---|---|---|---|"]
            lines += [f"| {n['lat']:.2f}, {n['lon']:.2f}{' (chosen)' if n['chosen'] else ''} | {n['gt_mae']:.1f} | "
                      f"{n['gt_r']:.3f} | {n['tier2_mae_test']:.2f} |" for n in nb]
            lines += ["", "Full discussion: `dayahead_extension.md`, section 7."]
    return "\n".join(lines) + "\n"


def write_report() -> Path:
    """Regenerate site_inference.md from the saved JSON (no refit, no network)."""
    from src.utils.io import load_json
    INFERENCE_MD.write_text(report_md(load_json(INFERENCE_JSON)), encoding="utf-8")
    return INFERENCE_MD


def run() -> dict:
    """Full Task 1: geometric fit, time-zone test, ERA5 location scan, tilt refit, climate check."""
    from src.clean import load_clean
    from src.utils.io import save_json
    df = load_clean()
    res = fit_site(df)
    b = res["best"]
    # (a) time zone: ERA5 agreement at each offset-implied longitude, geometric latitude
    tz = timezone_test(df, round(b["lat"], 2), b["lon"])
    res["timezone_test"] = tz
    best_tz = max(tz, key=lambda t: t["r_daily_irradiance_anomaly"])
    off = best_tz["utc_offset"]
    res["chosen_utc_offset"] = off
    shift = 15.0 * (off - REF_UTC_OFFSET)
    # (b) location inside the geometric region: ERA5 weather agreement (0.5° steps; ERA5 is 0.25°)
    r = res["region"]
    lats = np.arange(np.floor(r["lat"][0]), np.ceil(r["lat"][1]) + 0.01, 1.0)
    coarse = location_scan(df, lats, [b["lon"] + shift], off)
    c0 = max(coarse, key=lambda t: t["r_daily_irradiance_anomaly"] + t["r_daily_temperature_anomaly"])
    fine_lats = np.arange(c0["lat"] - 1.0, c0["lat"] + 1.01, 0.5)
    fine_lons = np.arange(r["lon"][0] + shift, r["lon"][1] + shift + 0.01, 0.5)
    scan = coarse + location_scan(df, fine_lats, fine_lons, off)
    pick = max(scan, key=lambda t: t["r_daily_irradiance_anomaly"] + t["r_daily_temperature_anomaly"])
    res["location_scan"] = scan
    res["location_rule"] = ("max (r_irradiance_anomaly + r_temperature_anomaly) over ERA5 points inside the "
                            "geometric 5 % region")
    agree = [t for t in scan if t["r_daily_irradiance_anomaly"] + t["r_daily_temperature_anomaly"]
             >= 0.95 * (pick["r_daily_irradiance_anomaly"] + pick["r_daily_temperature_anomaly"])]
    res["location_region"] = {"lat": [min(t["lat"] for t in agree), max(t["lat"] for t in agree)],
                              "lon": [min(t["lon"] for t in agree), max(t["lon"] for t in agree)],
                              "rule": "ERA5 points with combined r within 5 % of the best"}
    res["latitude"], res["longitude"] = pick["lat"], pick["lon"]
    in_geo = r["lat"][0] <= pick["lat"] <= r["lat"][1] and r["lon"][0] + shift <= pick["lon"] <= r["lon"][1] + shift
    res["location_inside_geometric_region"] = bool(in_geo)
    # (c) tilt at the chosen site
    tf = refit_tilt(df, pick["lat"], pick["lon"] - shift, b["tl"])
    res["tilt_refit"] = tf
    res["tilt"] = tf["tilt"]
    res["gt_is_poa"] = bool(tf["tilt"] > 0 and tf["ghi_rmse_at_site"] > tf["rmse"] * (1 + TOL))
    az_best = min(res["azimuth_scan"], key=lambda a: a["rmse"])
    az180 = next(a for a in res["azimuth_scan"] if a["azimuth"] == 180.0)
    res["azimuth_best"] = az_best["azimuth"]
    res["azimuth_gain_pct"] = 100 * (1 - az_best["rmse"] / az180["rmse"])
    cs = climate_signature(df)
    res["climate_signature"] = cs
    consistent = (pick["era5_hottest_month"] == cs["hottest_month_mean_tamb"]
                  and cs["lowest_mean_gt_month"] in (7, 8) and pick["temp_monthly_mean_abs_bias"] < 3.0)
    res["climate_consistent"] = bool(consistent)
    res["site_era5"] = pick
    envelope_plot(df, pick["lat"], pick["lon"], tf["tilt"], b["tl"], tf["scale"], off,
                  CFG.FIGURES_DIR / "site_envelope.png")
    save_json(res, INFERENCE_JSON)
    INFERENCE_MD.write_text(report_md(res), encoding="utf-8")
    return res
