"""Hour / day / week / month views of the forecast archive, computed at READ time (nothing is stored per granularity).

* Series: one horizon (default 60 min) of one mode. Replay and live are never mixed: ``mode`` is a required argument.
* Energy: each hourly target stands for one hour, so energy (Wh) = the sum of hourly mean power over the PAIRED hours
  (a forecast and a measured value both present). The daily-energy caveat rides on every aggregate at day level and
  above: the record holds only Gt >= 100 W/m2 within about 06-18 h, so a "daily" total is not a true daily total.
* Intervals do not add. Each granularity gets its own split-conformal interval, calibrated directly on that
  granularity's aggregate residuals |predicted - actual|, leave-one-period-out: period i is calibrated on the others.
* A7: a split-conformal quantile at miscoverage alpha needs n >= (1 - alpha)/alpha calibration periods
  (index ceil((n+1)(1-alpha)) <= n). With fewer, no interval is issued and the reason is A7_NO_VALID_INTERVAL.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd

from app.components import activity
from src.config import CFG

GRANULARITIES = ("hour", "day", "week", "month")
ADJ = {"hour": "hourly", "day": "daily", "week": "weekly", "month": "monthly"}
CAVEAT = ("Excludes hours below 100 W/m² irradiance and outside about 06–18 h (the record holds no others) and any "
          "hour without both a forecast and a measured value: not a true daily, weekly or monthly total.")


def quantile_index(n: int, alpha: float) -> int:
    return math.ceil((n + 1) * (1 - alpha))


def calibration_ok(n: int, alpha: float) -> bool:
    return quantile_index(n, alpha) <= n


def series(site_id: str, mode: str, horizon_min: int = 60) -> pd.DataFrame:
    """The paired hourly series, stamped in site local standard time."""
    from src.registry import site_metadata
    df = activity.forecasts(site_id, mode, horizon_min)
    if df.empty:
        return df
    off = site_metadata(site_id).get("utc_offset_hours", CFG.SITE_UTC_OFFSET_HOURS)
    df["local"] = df["target_time_utc"].dt.tz_localize(None) + pd.Timedelta(hours=off)
    df["paired"] = df["predicted_w"].notna() & df["actual_w"].notna()
    return df


def _key(local: pd.Series, g: str) -> pd.Series:
    if g == "day":
        return local.dt.normalize()
    if g == "week":
        return local.dt.to_period("W-SUN").dt.start_time
    if g == "month":
        return local.dt.to_period("M").dt.start_time
    raise ValueError(g)


def aggregate(site_id: str, mode: str, granularity: str, alpha: float = CFG.CONFORMAL_ALPHA,
              horizon_min: int = 60) -> dict:
    """Rows for one granularity plus the calibration facts. Hour = the archive rows with their own intervals."""
    df = series(site_id, mode, horizon_min)
    if df.empty:
        return {"rows": pd.DataFrame(), "n_periods": 0, "caveat": None, "a7": None}
    if granularity == "hour":
        rows = df[["local", "predicted_w", "interval_low", "interval_high", "actual_w", "model_name"]].copy()
        rows["residual_w"] = rows["predicted_w"] - rows["actual_w"]
        return {"rows": rows, "n_periods": int(df["paired"].sum()), "caveat": None, "a7": None, "unit": "W"}
    p = df[df["paired"]].copy()
    p["period"] = _key(p["local"], granularity)
    g = p.groupby("period").agg(predicted_wh=("predicted_w", "sum"), actual_wh=("actual_w", "sum"),
                                hours=("predicted_w", "size")).reset_index()
    g["residual_wh"] = g["predicted_wh"] - g["actual_wh"]
    r = g["residual_wh"].abs().to_numpy()
    n_cal = len(g) - 1                                           # leave-one-period-out
    ok = calibration_ok(n_cal, alpha)
    low, high = np.full(len(g), np.nan), np.full(len(g), np.nan)
    if ok:
        for i in range(len(g)):
            others = np.sort(np.delete(r, i))
            q = others[quantile_index(len(others), alpha) - 1]
            low[i], high[i] = g["predicted_wh"].iloc[i] - q, g["predicted_wh"].iloc[i] + q
    g["interval_low_wh"], g["interval_high_wh"] = low, high
    covered = (g["actual_wh"] >= g["interval_low_wh"]) & (g["actual_wh"] <= g["interval_high_wh"])
    a7 = None if ok else {
        "code": "A7_NO_VALID_INTERVAL", "n_calibration": n_cal, "needs": math.ceil((1 - alpha) / alpha),
        "reason": f"{n_cal} calibration {granularity}s; a {100 * (1 - alpha):.0f} % split-conformal interval needs "
                  f"ceil((n+1)(1-alpha)) <= n, i.e. n >= {(1 - alpha) / alpha:g}: no valid interval exists"}
    return {"rows": g, "n_periods": len(g), "n_calibration": n_cal, "alpha": alpha, "a7": a7, "caveat": CAVEAT,
            "unit": "Wh", "loo_coverage": float(covered.mean()) if ok else None}


def calibration_table(site_id: str, mode: str, alphas=(0.10, 0.05), horizon_min: int = 60) -> list[dict]:
    out = []
    for gname in ("day", "week", "month"):
        a = aggregate(site_id, mode, gname, alphas[0], horizon_min)
        n = a.get("n_calibration")
        row = {"granularity": gname, "periods": a["n_periods"], "n_calibration (leave-one-out)": n}
        for al in alphas:
            row[f"{100 * (1 - al):.0f} % needs n >= {(1 - al) / al:g}"] = "yes" if n is not None and calibration_ok(n, al) else "A7"
        out.append(row)
    return out
