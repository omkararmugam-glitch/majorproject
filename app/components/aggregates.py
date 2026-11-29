"""Hour / day / week / month views of the forecast archive, computed at READ time (nothing is stored per granularity).

* Series: one horizon (default 60 min) of one mode. Replay and live are never mixed: ``mode`` is a required argument.
* Energy: each hourly target stands for one hour, so energy (Wh) = the sum of hourly mean power over the PAIRED hours
  (a forecast and a measured value both present). The energy caveat is DERIVED from the site's own validity domain
  (src.ingestion.caveats): present when that domain excludes part of the day, absent when it does not.
* Versions are never pooled. Rows of each model version are aggregated and calibrated separately; a view spanning a
  version change gets a boundary at it naming both versions (``boundaries``), and no metric averages across it.
* Intervals do not add. Each granularity gets its own split-conformal interval, calibrated directly on that
  granularity's aggregate residuals |forecast - actual|, leave-one-period-out: period i is calibrated on the others.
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


def caveat(site_id: str) -> str:
    """The aggregate caveat, derived from this site's own record. Only hours with a value are counted, so a total is
    never a true daily / weekly / monthly total; the validity-domain clause is added only when the site has a floor."""
    from src.ingestion.caveats import energy_exclusion
    from src.registry import site_metadata
    try:
        dom = site_metadata(site_id).get("validity_domain") or {}
    except KeyError:
        dom = {}
    floor = (dom.get("irradiance") or {}).get("min")
    below = (f"hours below {floor:.0f} W/m² (outside this site's validity domain) and "
             if energy_exclusion(floor) is not None else "")
    return (f"Excludes {below}any hour without both a forecast and a measured value: not a true daily, weekly or "
            "monthly total.")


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
    off = site_metadata(site_id).get("utc_offset_hours") or 0.0
    df["local"] = df["target_time_utc"].dt.tz_localize(None) + pd.Timedelta(hours=off)
    df["paired"] = df["predicted_w"].notna() & df["actual_w"].notna()
    df["model_version"] = df["model_version"].fillna("unrecorded").astype(str)
    return df


def versions_and_boundaries(df: pd.DataFrame) -> tuple[list[str], list[dict]]:
    """Model versions in order of first issue, and a boundary at each change naming both versions."""
    first = df.groupby("model_version")["issue_time_utc"].min().sort_values()
    order = list(first.index)
    bounds = []
    for prev, cur in zip(order, order[1:]):
        at = df.loc[df["model_version"] == cur, "local"].min()
        bounds.append({"at": at, "from": prev, "to": cur})
    return order, bounds


def _key(local: pd.Series, g: str) -> pd.Series:
    if g == "day":
        return local.dt.normalize()
    if g == "week":
        return local.dt.to_period("W-SUN").dt.start_time
    if g == "month":
        return local.dt.to_period("M").dt.start_time
    raise ValueError(g)


def _aggregate_one(df: pd.DataFrame, granularity: str, alpha: float) -> dict:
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
    return {"rows": g, "n_periods": len(g), "n_calibration": n_cal, "a7": a7,
            "loo_coverage": float(covered.mean()) if ok else None}


def aggregate(site_id: str, mode: str, granularity: str, alpha: float = CFG.CONFORMAL_ALPHA,
              horizon_min: int = 60) -> dict:
    """Rows for one granularity plus the calibration facts, PER MODEL VERSION. Hour = the archive rows themselves.

    ``rows`` carries a ``model_version`` column; ``by_version`` holds each version's own counts, calibration and A7;
    the top-level calibration fields are the most recent version's (``metric_version`` names it). ``pooled`` is always
    False: nothing is averaged across a version change."""
    df = series(site_id, mode, horizon_min)
    if df.empty:
        return {"rows": pd.DataFrame(), "n_periods": 0, "caveat": None, "a7": None, "versions": [], "boundaries": [],
                "by_version": {}, "pooled": False}
    versions, bounds = versions_and_boundaries(df)
    base = {"versions": versions, "boundaries": bounds, "pooled": False, "metric_version": versions[-1]}
    if granularity == "hour":
        rows = df[["local", "predicted_w", "interval_low", "interval_high", "actual_w", "model_name",
                   "model_version"]].copy()
        rows["residual_w"] = rows["predicted_w"] - rows["actual_w"]
        by = {v: {"n_periods": int(df.loc[df["model_version"] == v, "paired"].sum())} for v in versions}
        return {**base, "rows": rows, "n_periods": int(df["paired"].sum()), "caveat": None, "a7": None, "unit": "W",
                "by_version": by}
    parts, by = [], {}
    for v in versions:
        one = _aggregate_one(df[df["model_version"] == v], granularity, alpha)
        parts.append(one["rows"].assign(model_version=v))
        by[v] = {k: one[k] for k in ("n_periods", "n_calibration", "a7", "loo_coverage")}
    latest = by[versions[-1]]
    return {**base, "rows": pd.concat(parts, ignore_index=True), "n_periods": sum(b["n_periods"] for b in by.values()),
            "n_calibration": latest["n_calibration"], "alpha": alpha, "a7": latest["a7"], "caveat": caveat(site_id),
            "unit": "Wh", "loo_coverage": latest["loo_coverage"], "by_version": by}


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
