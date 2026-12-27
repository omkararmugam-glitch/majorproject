"""Replay the full record: the site's own performance model run over every row of its own cleaned record, so every
expectation has a measured actual beside it. Then the hour / day / week aggregates of that replay.

What it is, and what it is not:
  * The model is ``conditional_env``: measured conditions in (irradiance, temperatures, wind), power out, no time
    features, so it cannot memorise a particular week. Without a trained model (the ladder's PVWatts rung) the
    expectation is the physics chain from this site's own fitted capacity and temperature coefficient, with no
    interval.
  * An expectation, not a forecast: it is computed from the conditions measured AT the time, so it is never written
    to the forecast archive, whose rows are forecasts issued before their target.
  * In-sample rows are marked. The model was trained on every day except its whole-day hold-out; each row carries
    ``holdout`` so a reader can see how much of a window the model saw in training. Coverage of the model's interval
    is judged on hold-out rows only, because the interval was calibrated on out-of-fold residuals and in-sample rows
    over-cover by construction.
  * The interval is the model's own: split conformal, Mondrian by irradiance regime (``half_width_by_regime``),
    exactly as ``src.models.interval_coverage`` applies it.

No LLM is called, and nothing outside ``artifacts/sites/<site_id>/replay/`` is written.
"""
from __future__ import annotations

import json
import math
from typing import Optional

import numpy as np
import pandas as pd

from src.config import CFG
from src.schema import AMBIENT_TEMP, IRRADIANCE, MODULE_TEMP, POWER, WIND_SPEED

MODEL = "conditional_env"
REPLAY_DIR = "replay"


def _path(site_id: str, version: str):
    from src.registry import site_dir
    safe = str(version).replace("/", "_").replace("+", "_")
    return site_dir(site_id) / REPLAY_DIR / f"expectation_{safe}.parquet"


def model_version(site_id: str) -> str:
    from src.ingestion.train import current_version
    return current_version(site_id)


def _expect(site_id: str, rows: pd.DataFrame) -> tuple[np.ndarray, Optional[np.ndarray], str, dict]:
    """(expected W, interval half-width W or None, model name, model metadata)."""
    from src.evaluate import gt_regime_label
    from src.registry import has_model, site_dir, site_geometry_or_none
    if has_model(MODEL, site_id):
        from src.features import conditional_features
        from src.models import load_model
        from src.predict import power_bounds
        model, meta = load_model(MODEL, site_id)
        X = conditional_features(rows, meta["feature_set"], features=meta["features"],
                                 site=site_geometry_or_none(site_id))
        lo, hi = power_bounds(meta)
        # a row missing one of the model's inputs (never imputed) gets no expectation, exactly as training dropped it;
        # predicting on it raised "Input X contains NaN" for any site with such a row
        ok = X.notna().all(axis=1).to_numpy()
        pred = np.full(len(X), np.nan)
        if ok.any():
            pred[ok] = np.clip(model.predict(X.loc[ok]).astype(float), lo, hi)
        halves = meta["conformal"]["half_width_by_regime"]
        half = np.array([halves.get(r, halves["global"]) for r in gt_regime_label(rows[IRRADIANCE])], float)
        return pred, half, MODEL, meta
    from src.ingestion.train import physics_chain
    pv = json.loads((site_dir(site_id) / "pvwatts_physics.json").read_text(encoding="utf-8"))
    pred = physics_chain(rows, pv["rated_capacity_w"], pv.get("temp_coefficient"))
    return np.clip(pred, 0.0, None), None, "pvwatts_physics", pv


def replay(site_id: str, force: bool = False) -> pd.DataFrame:
    """Every trainable row of the site's record with its expectation, interval and measured power (cached per model
    version: a second call reads the parquet, and a retrain gives a new file, never an edit of the old one)."""
    from src.ingestion.ladders import dominant_minutes
    from src.site_data import load_site_clean
    from src.splits import day_of, holdout_day_set
    version = model_version(site_id)
    p = _path(site_id, version)
    if p.exists() and not force:
        return pd.read_parquet(p)
    rec = load_site_clean(site_id)
    shift, test_days = holdout_day_set(rec)                  # the model's own whole-day (local solar day) hold-out
    rows = rec.loc[rec["is_trainable"] & rec[POWER].notna()].copy()
    exp, half, name, _ = _expect(site_id, rows)
    step_min = dominant_minutes(rec[CFG.TIME_COL]) or 60.0
    out = pd.DataFrame({
        "local": rows[CFG.TIME_COL].to_numpy(),
        "irradiance": rows[IRRADIANCE].to_numpy(float),
        "module_temp": rows[MODULE_TEMP].to_numpy(float) if MODULE_TEMP in rows else np.nan,
        "ambient_temp": rows[AMBIENT_TEMP].to_numpy(float) if AMBIENT_TEMP in rows else np.nan,
        "wind_speed": rows[WIND_SPEED].to_numpy(float) if WIND_SPEED in rows else np.nan,
        "expected_w": exp, "actual_w": rows[POWER].to_numpy(float),
        "low_w": exp - half if half is not None else np.nan, "high_w": exp + half if half is not None else np.nan,
        "holdout": day_of(rows[CFG.TIME_COL], shift).isin(test_days).to_numpy()})
    out["step_h"] = step_min / 60.0
    out["model_name"], out["model_version"] = name, version
    p.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(p, index=False)
    return out


def summary(site_id: str, rep: Optional[pd.DataFrame] = None) -> dict:
    rep = replay(site_id) if rep is None else rep
    days = rep["local"].dt.normalize().nunique()
    return {"site_id": site_id, "rows": int(len(rep)), "days": int(days),
            "holdout_rows": int(rep["holdout"].sum()), "model_name": str(rep["model_name"].iloc[0]) if len(rep) else None,
            "model_version": str(rep["model_version"].iloc[0]) if len(rep) else None,
            "has_interval": bool(rep["low_w"].notna().any()), "step_minutes": float(rep["step_h"].iloc[0] * 60)
            if len(rep) else None,
            "first": str(rep["local"].min()) if len(rep) else None, "last": str(rep["local"].max()) if len(rep) else None}


def paired(rep: pd.DataFrame) -> pd.DataFrame:
    """Compare the same observations on both sides of every energy total."""
    if rep.empty:
        return rep
    mask = np.isfinite(rep[["expected_w", "actual_w", "step_h"]]).all(axis=1) & (rep["step_h"] > 0)
    return rep if mask.all() else rep.loc[mask]


def valid_intervals(r: pd.DataFrame) -> pd.Series:
    return np.isfinite(r["low_w"]) & np.isfinite(r["high_w"]) & (r["low_w"] <= r["high_w"])


def hourly(rep: pd.DataFrame) -> pd.DataFrame:
    """One row per hour: energy (Wh = sum of P x step) expected and measured over the same rows, plus the counts the
    interval criteria need (``predicted_w`` / ``actual_w`` here hold the hour's Wh)."""
    r = paired(rep).copy()
    r["hour"] = r["local"].dt.floor("h")
    r["exp_wh"], r["act_wh"] = r["expected_w"] * r["step_h"], r["actual_w"] * r["step_h"]
    valid = valid_intervals(r)
    r["scored"] = valid
    r["ho_scored"] = valid & r["holdout"]
    r["below"] = valid & (r["actual_w"] < r["low_w"])
    r["inside"] = valid & (r["actual_w"] >= r["low_w"]) & (r["actual_w"] <= r["high_w"])
    r["ho_inside"] = r["inside"] & r["holdout"]
    g = r.groupby(["model_version", "hour"]).agg(
        predicted_w=("exp_wh", "sum"), actual_w=("act_wh", "sum"), rows=("expected_w", "size"),
        below=("below", "sum"), inside=("inside", "sum"), holdout=("holdout", "sum"),
        scored=("scored", "sum"), ho_scored=("ho_scored", "sum"), holdout_inside=("ho_inside", "sum")).reset_index().rename(columns={"hour": "local"})
    g["paired"] = True
    return g


def period_key(local: pd.Series, granularity: str) -> pd.Series:
    if granularity == "day":
        return local.dt.normalize()
    if granularity == "week":
        return local.dt.to_period("W-SUN").dt.start_time
    if granularity == "month":
        return local.dt.to_period("M").dt.start_time
    raise ValueError(granularity)


def quantile_index(n: int, alpha: float) -> int:
    """Split conformal at miscoverage alpha uses the ceil((n+1)(1-alpha))-th smallest score; it exists iff <= n (A7).
    The same rule as the forecast archive's day / week / month aggregates."""
    return math.ceil((n + 1) * (1 - alpha))


def _periods(h: pd.DataFrame, granularity: str, alpha: float) -> tuple[pd.DataFrame, dict]:
    g = h.assign(period=period_key(h["local"], granularity)).groupby("period").agg(
        predicted_wh=("predicted_w", "sum"), actual_wh=("actual_w", "sum"), hours=("predicted_w", "size"),
        rows=("rows", "sum"), below=("below", "sum"), inside=("inside", "sum"), holdout=("holdout", "sum"),
        scored=("scored", "sum"), ho_scored=("ho_scored", "sum"), holdout_inside=("holdout_inside", "sum")).reset_index()
    g["residual_wh"] = g["predicted_wh"] - g["actual_wh"]
    r = g["residual_wh"].abs().to_numpy()
    n_cal = len(g) - 1                                        # leave-one-period-out
    ok = 0 <= quantile_index(n_cal, alpha) <= n_cal
    low, high = np.full(len(g), np.nan), np.full(len(g), np.nan)
    if ok:
        # Removing a score shifts the requested rank by at most one, including ties.
        k = quantile_index(n_cal, alpha) - 1
        ordered = np.sort(r)
        q = np.where(r <= ordered[k], ordered[k + 1], ordered[k])
        predicted = g["predicted_wh"].to_numpy()
        low, high = predicted - q, predicted + q
    g["interval_low_wh"], g["interval_high_wh"] = low, high
    g["pct_vs_expected"] = 100 * (g["actual_wh"] / g["predicted_wh"] - 1)
    a7 = None if ok else {"code": "A7_NO_VALID_INTERVAL", "n_calibration": n_cal,
                          "needs": math.ceil((1 - alpha) / alpha),
                          "reason": f"{n_cal} calibration {granularity}s; a {100 * (1 - alpha):.0f} % split-conformal "
                                    f"interval needs n >= {(1 - alpha) / alpha:g}: no valid interval exists"}
    return g, {"n_periods": len(g), "n_calibration": n_cal, "a7": a7}


def aggregate(site_id: str, granularity: str, alpha: float = CFG.CONFORMAL_ALPHA,
              rep: Optional[pd.DataFrame] = None) -> dict:
    """Day / week / month totals of the replay, PER MODEL VERSION (never pooled across a retrain), each with a
    leave-one-period-out split-conformal interval on that granularity's own residuals and the A7 rule. Hour returns
    the hourly rows. Every period also carries its row counts below / inside the row-level model interval."""
    rep = replay(site_id) if rep is None else rep
    h = hourly(rep)
    if granularity == "hour":
        rows = h.assign(residual_wh=h["predicted_w"] - h["actual_w"],
                        pct_vs_expected=100 * (h["actual_w"] / h["predicted_w"] - 1))
        return {"rows": rows, "unit": "Wh", "granularity": "hour", "versions": sorted(h["model_version"].unique(), key=_vkey)}
    parts, by = [], {}
    for v in sorted(h["model_version"].unique(), key=_vkey):
        rows, by[v] = _periods(h[h["model_version"] == v], granularity, alpha)
        parts.append(rows.assign(model_version=v))
    return {"rows": pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(), "unit": "Wh",
            "granularity": granularity, "by_version": by, "alpha": alpha, "pooled": False, "versions": sorted(by, key=_vkey)}


def _vkey(v):
    """Model versions in numeric order (1.0.9 before 1.0.10); an unparseable label sorts last, by name."""
    from src.ingestion.train import version_key
    k = version_key(v)
    return (0, k, "") if k else (1, (), str(v))
