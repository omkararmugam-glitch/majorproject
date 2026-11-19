"""Task 4 — Tier 2 experiment: gridded reanalysis (ERA5) inputs versus on-site measurement.

Alignment (stated choice): ERA5 radiation is an hourly mean; each ERA5 row is stamped at the
midpoint of its averaging hour, which at UTC+5:30 is a whole local hour. The evaluation uses
the HOURLY SUBSET of the measured record — the 10-minute samples at those whole local hours —
rather than interpolating ERA5 to 10 minutes, which would understate reanalysis error.

Target: the measured instantaneous Pmax at the whole hour. Rows: trainable rows at whole hours.
Primary figures are on the held-out test days (the model never trained on them); all-day
figures are reported as a stability check.

Domain: rows whose ERA5 plane-of-array Gt is below 100 W/m² would be HARD out-of-domain in
deployment, so they are excluded from the model metrics and counted. Hours where ERA5 says
Gt ≥ 100 but the site measured < 100 cannot be scored at all (the source file is pre-filtered
at Gt ≥ 100), so Tier 2 metrics are censored towards the cases where the site was sunny.

Decomposition (sequential; each step swaps one more input from measured to Tier 2 form):
  S0 measured instantaneous inputs (Tier 1 on the hourly subset)
  S1 + temporal resolution: measured inputs averaged over the ERA5 hour
  S2 + module temperature estimated (cell-temperature model) instead of measured
  S3 + ERA5 irradiance (transposed to POA) instead of measured Gt
  S4 + ERA5 air temperature and wind (= Tier 2)
One-at-a-time swaps from S0 are reported too, since sequential attributions depend on order.

Systematic vs random (Task 5): a monthly ERA5 irradiance correction (additive or multiplicative,
whichever has the lower dev-day MAE; 12 numbers, not a model) is fitted on TRAINING days only and
the Tier 2 run is repeated with corrected irradiance on the held-out days. The MAE it removes is
the SYSTEMATIC part of the gap (what site calibration could remove); what remains is RANDOM.
The correction applies to ERA5 REANALYSIS only. It does NOT transfer to the Open-Meteo FORECAST
API (different models, different biases) and is NOT applied in ``predict_dayahead``.

Selection circularity (Task 6): the coordinates were chosen partly by ERA5 agreement, so Tier 2
at those coordinates is mildly optimistic by construction. ``neighbour_sensitivity`` repeats the
irradiance comparison and the Tier 2 model run at neighbouring grid points to bound the effect.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CFG
from src.evaluate import evaluate, gt_regime_label, regression_metrics
from src.features import conditional_features
from src.solar import module_temperature
from src.utils.logging_setup import get_logger
from src.utils.timeseries import value_at_offset

log = get_logger(__name__)

TIER2_JSON = CFG.MODELS_DIR.parent / "results" / "tier2.json"
HOUR_WINDOW_OFFSETS = (30, 20, 10, 0, -10, -20)     # minutes before t: samples in [t-30, t+30)
MIN_REGIME_ROWS = 30


# --------------------------------------------------------------------------- data
def era5_year(year: int = 2010, temp_model: str | None = None) -> pd.DataFrame:
    """ERA5 at the inferred site for a whole year, transposed to POA, module temperature estimated."""
    from src.weather import ReanalysisProvider
    return ReanalysisProvider(temp_model=temp_model).get(f"{year}-01-01 00:00", f"{year}-12-31 23:59")


def hourly_alignment(df: pd.DataFrame, era: pd.DataFrame, test_days: set) -> pd.DataFrame:
    """Join measured whole-hour samples, measured hour means and ERA5 rows on local time."""
    base = df.copy()
    for c in ("Gt", "Tamb", "WS", "Temp_Mid_avg"):
        win = pd.concat([value_at_offset(base, c, k, CFG.TIME_COL) for k in HOUR_WINDOW_OFFSETS], axis=1)
        base[f"{c}_hm"] = win.mean(axis=1).where(win.notna().all(axis=1))
    on_hour = base.loc[(base[CFG.TIME_COL].dt.minute == 0)]
    e = era.rename(columns={"Gt": "Gt_e", "Tamb": "Tamb_e", "WS": "WS_e", "Temp_Mid_avg": "Temp_Mid_avg_e",
                            "ghi": "ghi_e"})
    j = on_hour.merge(e[[CFG.TIME_COL, "Gt_e", "Tamb_e", "WS_e", "Temp_Mid_avg_e", "ghi_e"]],
                      on=CFG.TIME_COL, how="inner")
    j["is_test_day"] = j[CFG.TIME_COL].dt.normalize().isin(test_days)
    return j


# --------------------------------------------------------------------------- weather comparison
def _cmp(a: np.ndarray, b: np.ndarray) -> dict:
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    return {"n": int(m.sum()), "mae": float(np.mean(np.abs(a - b))), "bias": float(np.mean(a - b)),
            "rmse": float(np.sqrt(np.mean((a - b) ** 2))), "r": float(np.corrcoef(a, b)[0, 1]),
            "mean_measured": float(np.mean(b)), "mean_gridded": float(np.mean(a))}


def weather_comparison(j: pd.DataFrame) -> dict:
    """ERA5 vs measured, variable by variable (bias = ERA5 − measured). All whole-hour rows."""
    hm = j["Gt_hm"].notna()
    out = {
        "Gt_vs_instant": _cmp(j["Gt_e"].to_numpy(), j["Gt"].to_numpy()),
        "Gt_vs_hour_mean": _cmp(j.loc[hm, "Gt_e"].to_numpy(), j.loc[hm, "Gt_hm"].to_numpy()),
        "Tamb": _cmp(j["Tamb_e"].to_numpy(), j["Tamb"].to_numpy()),
        "WS": _cmp(j["WS_e"].to_numpy(), j["WS"].to_numpy()),
        "measured_instant_vs_hour_mean_Gt": _cmp(j.loc[hm, "Gt"].to_numpy(), j.loc[hm, "Gt_hm"].to_numpy()),
    }
    # irradiance error by month and by measured-Gt regime (where reanalysis struggles)
    lab = gt_regime_label(j["Gt"]).to_numpy()
    out["Gt_by_regime"] = {r: _cmp(j.loc[lab == r, "Gt_e"].to_numpy(), j.loc[lab == r, "Gt"].to_numpy())
                           for r in np.unique(lab)}
    mon = j[CFG.TIME_COL].dt.month.to_numpy()
    out["Gt_by_month"] = {int(m): _cmp(j.loc[mon == m, "Gt_e"].to_numpy(), j.loc[mon == m, "Gt"].to_numpy())
                          for m in np.unique(mon)}
    out["era5_gt_below_domain_frac"] = float((j["Gt_e"] < CFG.GT_DOMAIN_MIN).mean())
    return out


# --------------------------------------------------------------------------- module temperature
def module_temperature_eval(df: pd.DataFrame, test_days: set) -> dict:
    """Score every candidate cell-temperature model against measured Temp_Mid_avg (10-min,
    trainable rows, measured Gt/Tamb/WS). The model is CHOSEN on dev days only."""
    d = df.loc[df["is_trainable"]]
    is_test = d[CFG.TIME_COL].dt.normalize().isin(test_days).to_numpy()
    y = d["Temp_Mid_avg"].to_numpy(float)
    out = {}
    for name in CFG.MODULE_TEMP_MODELS:
        est = module_temperature(d["Gt"], d["Tamb"], d["WS"], name)
        out[name] = {"dev": _cmp(est[~is_test], y[~is_test]), "test": _cmp(est[is_test], y[is_test]),
                     "all": _cmp(est, y)}
    chosen = min(out, key=lambda k: out[k]["dev"]["mae"])
    return {"candidates": out, "chosen": chosen, "rule": "lowest MAE on dev (training) days"}


# --------------------------------------------------------------------------- model runs
def _predict(model, meta: dict, fs: str, frame: pd.DataFrame) -> np.ndarray:
    X = conditional_features(frame, fs)[meta["features"]]
    lo, hi = CFG.PMAX_BOUNDS
    return np.clip(np.asarray(model.predict(X), float), lo, hi)


def scenarios(j: pd.DataFrame, temp_model: str) -> dict[str, pd.DataFrame]:
    """Input frames for the sequential and one-at-a-time decompositions."""
    t = j[CFG.TIME_COL]

    def frame(gt, tamb, ws, tmod):
        return pd.DataFrame({CFG.TIME_COL: t.to_numpy(), "Gt": np.asarray(gt, float), "Tamb": np.asarray(tamb, float),
                             "WS": np.asarray(ws, float), "Temp_Mid_avg": np.asarray(tmod, float)})

    est = lambda g, a, w: module_temperature(g, a, w, temp_model)  # noqa: E731
    return {
        "S0_measured": frame(j["Gt"], j["Tamb"], j["WS"], j["Temp_Mid_avg"]),
        "S1_hour_mean": frame(j["Gt_hm"], j["Tamb_hm"], j["WS_hm"], j["Temp_Mid_avg_hm"]),
        "S2_+est_module_temp": frame(j["Gt_hm"], j["Tamb_hm"], j["WS_hm"], est(j["Gt_hm"], j["Tamb_hm"], j["WS_hm"])),
        "S3_+era5_irradiance": frame(j["Gt_e"], j["Tamb_hm"], j["WS_hm"], est(j["Gt_e"], j["Tamb_hm"], j["WS_hm"])),
        "S4_tier2_full_era5": frame(j["Gt_e"], j["Tamb_e"], j["WS_e"], j["Temp_Mid_avg_e"]),
        # one at a time from S0
        "only_hour_mean": frame(j["Gt_hm"], j["Tamb_hm"], j["WS_hm"], j["Temp_Mid_avg_hm"]),
        "only_est_module_temp": frame(j["Gt"], j["Tamb"], j["WS"], est(j["Gt"], j["Tamb"], j["WS"])),
        "only_era5_irradiance": frame(j["Gt_e"], j["Tamb"], j["WS"], j["Temp_Mid_avg"]),
        "only_era5_tamb_ws": frame(j["Gt"], j["Tamb_e"], j["WS_e"], est(j["Gt"], j["Tamb_e"], j["WS_e"])),
    }


def _ctx(j: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({CFG.TIME_COL: j[CFG.TIME_COL].to_numpy(), "Gt": j["Gt"].to_numpy(),
                         "Temp_Mid_avg": j["Temp_Mid_avg"].to_numpy(), "hour": j[CFG.TIME_COL].dt.hour.to_numpy(),
                         "month": j[CFG.TIME_COL].dt.month.to_numpy(), "gt_ramp_30": np.nan})


def tier2_reliability(y: np.ndarray, pred: np.ndarray, gt_input: np.ndarray, fallback: dict | None = None) -> dict:
    """Per-regime MAE and 90 % absolute-residual quantile, regime = the INPUT (gridded) Gt."""
    lab = gt_regime_label(gt_input).to_numpy()
    res = np.abs(y - pred)
    q = 1 - CFG.CONFORMAL_ALPHA

    def block(m):
        return {"mae": float(res[m].mean()), "q90_abs_error": float(np.quantile(res[m], q)), "n": int(m.sum())}
    out = {"global": block(np.ones(len(y), bool))}
    for r in np.unique(lab):
        m = lab == r
        if m.sum() >= MIN_REGIME_ROWS:
            out[r] = {**block(m), "source": "held-out days"}
        elif fallback and r in fallback:
            out[r] = {**fallback[r], "source": "all days (held-out regime too thin)"}
    return out


# --------------------------------------------------------------------------- Task 5: bias correction
def fit_monthly_correction(j: pd.DataFrame) -> dict:
    """Monthly ERA5 irradiance correction fitted on DEV (training) days only.

    Additive: Gt_c = Gt_e − b_m with b_m = mean(Gt_e − Gt). Multiplicative: Gt_c = r_m·Gt_e
    with r_m = ΣGt / ΣGt_e. The form with the lower dev-day MAE is kept. Fitted on the
    whole-hour rows where both exist, i.e. hours the site measured ≥ 100 W/m² (censored).
    """
    d = j.loc[~j["is_test_day"] & j["Gt_e"].notna()]
    mon = d[CFG.TIME_COL].dt.month
    add = (d["Gt_e"] - d["Gt"]).groupby(mon).mean()
    mul = d["Gt"].groupby(mon).sum() / d["Gt_e"].groupby(mon).sum()
    corr = {"additive": {int(m): float(v) for m, v in add.items()},
            "multiplicative": {int(m): float(v) for m, v in mul.items()}}
    dev_mae = {form: float(np.mean(np.abs(apply_correction(d["Gt_e"], mon, {"form": form, "params": corr[form]})
                                          - d["Gt"]))) for form in corr}
    form = min(dev_mae, key=dev_mae.get)
    return {"form": form, "params": corr[form], "all_forms": corr, "dev_mae_by_form": dev_mae,
            "dev_mae_uncorrected": float(np.mean(np.abs(d["Gt_e"] - d["Gt"]))), "n_dev_rows": len(d),
            "fitted_on": "dev (training) days only; whole-hour rows with site Gt >= 100 W/m2"}


def apply_correction(gt_e, months, corr: dict) -> np.ndarray:
    """Apply a fitted monthly correction (months without a fitted value are left unchanged)."""
    g = np.asarray(gt_e, float)
    m = np.asarray(months)
    if corr["form"] == "additive":
        b = np.array([corr["params"].get(int(x), 0.0) for x in m])
        return np.clip(g - b, 0, None)
    r = np.array([corr["params"].get(int(x), 1.0) for x in m])
    return np.clip(g * r, 0, None)


# --------------------------------------------------------------------------- Task 6: neighbours
NEIGHBOUR_OFFSETS = ((0.0, 0.0), (-0.25, 0.0), (0.25, 0.0), (-0.5, 0.0), (0.5, 0.0), (0.0, -0.5), (0.0, 0.5))


def neighbour_sensitivity(df: pd.DataFrame, test_days: set, model, meta: dict, temp_model: str) -> list[dict]:
    """ERA5-vs-measured irradiance and Tier 2 model MAE (held-out days) at the chosen point and
    neighbouring ERA5 grid points (0.25–0.5° away). Same array geometry and clock everywhere."""
    from src.weather import ReanalysisProvider
    out = []
    for dlat, dlon in NEIGHBOUR_OFFSETS:
        lat, lon = CFG.SITE_LATITUDE_DEG + dlat, CFG.SITE_LONGITUDE_DEG + dlon
        era = ReanalysisProvider(latitude=lat, longitude=lon, temp_model=temp_model).get(
            "2010-01-01 00:00", "2010-12-31 23:59")
        j = hourly_alignment(df, era, test_days)
        g = _cmp(j["Gt_e"].to_numpy(), j["Gt"].to_numpy())
        jt = j.loc[j["is_trainable"] & j["is_test_day"] & (j["Gt_e"] >= CFG.GT_DOMAIN_MIN)]
        frame = pd.DataFrame({CFG.TIME_COL: jt[CFG.TIME_COL].to_numpy(), "Gt": jt["Gt_e"].to_numpy(),
                              "Tamb": jt["Tamb_e"].to_numpy(), "WS": jt["WS_e"].to_numpy(),
                              "Temp_Mid_avg": jt["Temp_Mid_avg_e"].to_numpy()})
        pred = _predict(model, meta, meta["feature_set"], frame)
        y = jt[CFG.TARGET].to_numpy(float)
        out.append({"dlat": dlat, "dlon": dlon, "lat": lat, "lon": lon, "chosen": dlat == 0 and dlon == 0,
                    "gt_mae": g["mae"], "gt_bias": g["bias"], "gt_r": g["r"],
                    "tier2_mae_test": float(np.mean(np.abs(y - pred))), "n_test": len(y)})
        log.info("neighbour %+.2f,%+.2f: Gt MAE %.1f, Tier2 MAE %.2f", dlat, dlon, g["mae"], out[-1]["tier2_mae_test"])
    return out


def run(model_name: str) -> dict:
    """Full Tier 2 experiment for one persisted conditional model."""
    from src.clean import load_clean
    from src.models import load_model, save_model
    from src.splits import holdout_days
    from src.utils.io import save_json
    df = load_clean()
    _, test_idx = holdout_days(df)
    test_days = set(df.loc[test_idx, CFG.TIME_COL].dt.normalize())
    mt = module_temperature_eval(df, test_days)
    temp_model = mt["chosen"]
    era = era5_year(temp_model=temp_model)
    j = hourly_alignment(df, era, test_days)
    wx = weather_comparison(j)

    model, meta = load_model(model_name)
    fs = meta["feature_set"]
    jt = j.loc[j["is_trainable"] & j["Gt_hm"].notna() & j["Tamb_hm"].notna() & j["WS_hm"].notna()
               & j["Temp_Mid_avg_hm"].notna()].reset_index(drop=True)
    in_dom = (jt["Gt_e"] >= CFG.GT_DOMAIN_MIN).to_numpy()
    sc = scenarios(jt, temp_model)
    y_all = jt[CFG.TARGET].to_numpy(float)
    # Task 5: corrected ERA5 irradiance (fitted on dev days, evaluated on the same rows)
    corr = fit_monthly_correction(j)
    mon_t = jt[CFG.TIME_COL].dt.month.to_numpy()
    gt_c = apply_correction(jt["Gt_e"], mon_t, corr)
    est = lambda g, a, w: module_temperature(g, a, w, temp_model)  # noqa: E731
    t_ = jt[CFG.TIME_COL].to_numpy()
    sc["S3c_+era5_irradiance_corrected"] = pd.DataFrame({CFG.TIME_COL: t_, "Gt": gt_c, "Tamb": jt["Tamb_hm"],
                                                         "WS": jt["WS_hm"],
                                                         "Temp_Mid_avg": est(gt_c, jt["Tamb_hm"], jt["WS_hm"])})
    sc["S4c_tier2_corrected"] = pd.DataFrame({CFG.TIME_COL: t_, "Gt": gt_c, "Tamb": jt["Tamb_e"], "WS": jt["WS_e"],
                                              "Temp_Mid_avg": est(gt_c, jt["Tamb_e"], jt["WS_e"])})
    preds = {k: _predict(model, meta, fs, f) for k, f in sc.items()}

    def metrics(mask: np.ndarray) -> dict:
        out = {}
        for k, p in preds.items():
            r = regression_metrics(y_all[mask], p[mask])
            out[k] = {**r, "nmae_pct": 100 * r["mae"] / float(np.mean(y_all[mask]))}
        return out

    test = jt["is_test_day"].to_numpy()
    sets = {"test_days": test & in_dom, "all_days": in_dom}
    dec = {k: metrics(m) for k, m in sets.items()}
    for v in dec.values():
        base = v["S0_measured"]["mae"]
        order = ["S0_measured", "S1_hour_mean", "S2_+est_module_temp", "S3_+era5_irradiance", "S4_tier2_full_era5"]
        for a, b in zip(order, order[1:]):
            v[b]["increment_mae"] = v[b]["mae"] - v[a]["mae"]
        v["degradation_factor"] = v["S4_tier2_full_era5"]["mae"] / base
        v["share_of_gap_pct"] = {b: 100 * v[b]["increment_mae"] / (v["S4_tier2_full_era5"]["mae"] - base)
                                 for b in order[1:]}
        gap = v["S4_tier2_full_era5"]["mae"] - base
        systematic = v["S4_tier2_full_era5"]["mae"] - v["S4c_tier2_corrected"]["mae"]
        v["partition"] = {"gap_mae": gap, "systematic_mae": systematic, "random_mae": gap - systematic,
                          "systematic_pct": 100 * systematic / gap, "random_pct": 100 * (gap - systematic) / gap,
                          "corrected_degradation_factor": v["S4c_tier2_corrected"]["mae"] / base}

    # stratified Tier 2 (full ERA5) on held-out days, strata by MEASURED conditions
    m = sets["test_days"]
    strat = {k: evaluate(k, y_all[m], preds[k][m], _ctx(jt.loc[m]))
             for k in ("S0_measured", "S4_tier2_full_era5")}
    # per-regime reliability for expected_mae (regime = gridded input Gt)
    all_rel = tier2_reliability(y_all[in_dom], preds["S4_tier2_full_era5"][in_dom], jt.loc[in_dom, "Gt_e"].to_numpy())
    rel = tier2_reliability(y_all[m], preds["S4_tier2_full_era5"][m], jt.loc[m, "Gt_e"].to_numpy(), fallback=all_rel)
    test_mask = jt["is_test_day"].to_numpy()
    corr["test_irradiance"] = {
        "uncorrected": _cmp(jt.loc[test_mask, "Gt_e"].to_numpy(), jt.loc[test_mask, "Gt"].to_numpy()),
        "corrected": _cmp(gt_c[test_mask], jt.loc[test_mask, "Gt"].to_numpy())}
    corr["test_rows_corrected_below_domain"] = int((gt_c[test_mask] < CFG.GT_DOMAIN_MIN).sum())
    corr["caveat"] = ("Correction is for ERA5 REANALYSIS only. It does NOT transfer to the Open-Meteo forecast API "
                      "and is NOT applied in predict_dayahead. A forecast-specific correction needs its own "
                      "calibration period (forecasts logged against measured output going forward).")
    neighbours = neighbour_sensitivity(df, test_days, model, meta, temp_model)
    summary = {
        "model": model_name, "feature_set": fs, "temp_model": temp_model,
        "bias_correction": corr, "neighbour_sensitivity": neighbours,
        "alignment": "hourly subset: measured samples at whole local hours = ERA5 hour midpoints (UTC+5:30); "
                     "no interpolation of ERA5",
        "n_whole_hour_rows": len(j), "n_scored_rows_all": int(in_dom.sum()), "n_scored_rows_test": int(m.sum()),
        "n_excluded_era5_below_domain": int((~in_dom).sum()),
        "excluded_frac": float((~in_dom).mean()),
        "weather": wx, "module_temperature": mt, "decomposition": dec,
        "stratified": strat, "reliability_by_input_regime": rel,
        "tier1_headline_mae": float(load_model(model_name)[1]["test_metrics"]["mae"]),
    }
    meta["tier2"] = {"reliability_by_input_regime": rel, "temp_model": temp_model,
                     "degradation_factor_test_days": dec["test_days"]["degradation_factor"],
                     "note": "Tier 2 = ERA5 inputs on held-out days; a LOWER BOUND on day-ahead forecast error"}
    save_model(model, meta, model_name)
    save_json(summary, TIER2_JSON)
    return summary
