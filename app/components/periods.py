"""Period comparison: two archive windows side by side, every number labelled with its site, range, model version
and weather tier. Nothing is pooled. A comparison the data cannot support is refused with the reason.

Refused when: the granularities differ; a window has no paired forecast and actual; the two sites' validity domains do
not overlap (their numbers describe different operating conditions). Across model versions, sites or tiers the
difference is reported as exactly that, never as a change in performance. No interval is given for the difference:
none has been calibrated for a difference of two periods.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd


def _utc(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def window_rows(site_id: str, mode: str, start, end) -> pd.DataFrame:
    """The paired archive rows behind one window (60-min horizon), with their labels."""
    from app.components import activity
    df = activity.forecasts(site_id, mode, 60)
    if df.empty:
        return df
    w = df[(df["target_time_utc"] >= _utc(start)) & (df["target_time_utc"] < _utc(end))].copy()
    w["model_version"] = w["model_version"].fillna("unrecorded").astype(str)
    return w[w["predicted_w"].notna() & w["actual_w"].notna()]


def _summary(site_id: str, mode: str, start, end, rows: pd.DataFrame) -> list[dict]:
    out = []
    for (v, tier), g in rows.groupby(["model_version", "weather_tier"]):
        out.append({"site": site_id, "mode": mode, "range": f"{_utc(start):%Y-%m-%d} to {_utc(end):%Y-%m-%d}",
                    "model_version": v, "weather_tier": tier, "paired_hours": int(len(g)),
                    "forecast_wh": round(float(g["predicted_w"].sum())), "actual_wh": round(float(g["actual_w"].sum())),
                    "residual_wh": round(float((g["predicted_w"] - g["actual_w"]).sum()))})
    return out


def _domain(site_id: str) -> Optional[tuple]:
    from src.registry import site_metadata
    d = (site_metadata(site_id).get("validity_domain") or {}).get("irradiance")
    return (d["min"], d["max"]) if d else None


def compare(a: dict, b: dict, granularity_a: str = "window", granularity_b: str = "window") -> dict:
    """``a`` / ``b``: {"site_id", "mode", "start", "end"}. Returns the two labelled windows and their difference, or a
    refusal naming why the comparison cannot be made."""
    if granularity_a != granularity_b:
        return {"refused": f"different granularities ({granularity_a} vs {granularity_b}): totals of different lengths "
                           "are not comparable"}
    if a["mode"] != b["mode"]:
        return {"refused": "replay and live are different claims and are never compared in one view"}
    da, db = _domain(a["site_id"]), _domain(b["site_id"])
    if a["site_id"] != b["site_id"] and da and db and (da[1] < db[0] or db[1] < da[0]):
        return {"refused": f"the sites' validity domains do not overlap (irradiance {da[0]:.0f}-{da[1]:.0f} vs "
                           f"{db[0]:.0f}-{db[1]:.0f} W/m²): their numbers describe different operating conditions"}
    ra, rb = (window_rows(x["site_id"], x["mode"], x["start"], x["end"]) for x in (a, b))
    for name, x, r in (("first", a, ra), ("second", b, rb)):
        if r.empty:
            return {"refused": f"the {name} window ({x['site_id']}, {x['start']} to {x['end']}) has no paired forecast "
                               "and actual: there is nothing to compare"}
    sa, sb = _summary(a["site_id"], a["mode"], a["start"], a["end"], ra), _summary(b["site_id"], b["mode"], b["start"],
                                                                                   b["end"], rb)
    out = {"first": sa, "second": sb, "pooled": False, "difference": None,
           "difference_interval": None, "difference_interval_reason": "no interval has been calibrated for the "
                                                                      "difference of two periods"}
    if len(sa) == 1 and len(sb) == 1:          # one (version, tier) per window: a single labelled difference
        x, y = sa[0], sb[0]
        same = x["site"] == y["site"] and x["model_version"] == y["model_version"] and x["weather_tier"] == y["weather_tier"]
        out["difference"] = {"residual_wh": y["residual_wh"] - x["residual_wh"],
                             "meaning": "difference of residuals between the two periods, same site, model version "
                                        "and tier" if same else
                                        f"difference between {x['site']} / {x['model_version']} / tier "
                                        f"{x['weather_tier']} and {y['site']} / {y['model_version']} / tier "
                                        f"{y['weather_tier']}: NOT a change in performance"}
    else:
        out["difference_refused"] = ("a window spans more than one model version or tier: each part is shown with its "
                                     "label and no single difference is computed")
    return out
