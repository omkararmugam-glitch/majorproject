"""The stored prediction log as display rows. Models shows the performance-model rows (mode ``conditional``), Sites
the forecast rows (every other mode): the two tasks' runs are never listed together.

A hard out-of-domain row is a rejection: no figure in any column."""
from __future__ import annotations

import json

import pandas as pd

from app.components import activity, fmt

PERFORMANCE_MODES = ("conditional", "historical")   # historical: the performance model on a past row


def is_performance(mode) -> bool:
    return str(mode or "") in PERFORMANCE_MODES


def _inputs_text(inputs: dict) -> str:
    bits = []
    if fmt.ok(inputs.get("irradiance")):
        bits.append(f"Gt {fmt.irradiance(inputs['irradiance'])}")
    if fmt.ok(inputs.get("module_temp")):
        bits.append(f"module {fmt.temp(inputs['module_temp'])}")
    if fmt.ok(inputs.get("ambient_temp")):
        bits.append(f"air {fmt.temp(inputs['ambient_temp'])}")
    if fmt.ok(inputs.get("wind_speed")):
        bits.append(f"wind {fmt.wind(inputs['wind_speed'])}")
    if inputs.get("horizon_minutes"):
        bits.append(f"+{inputs['horizon_minutes']} min")
    return ", ".join(bits) or fmt.MISSING


def log_rows(df: pd.DataFrame) -> pd.DataFrame:
    from app.components.prediction_card import short_reasons
    out = []
    for r in df.to_dict("records"):
        inputs = json.loads(r["inputs"] or "{}")
        reasons = "|".join(json.loads(r["ood_reasons"] or "[]"))
        hard = activity.is_hard(r["ood_reasons"])
        has_value = fmt.ok(r["predicted_pmax"]) and not hard
        res = activity.residual(r)
        target = inputs.get("timestamp")
        out.append({
            "made": fmt.stamp(r["ts"]), "mode": str(r["mode"] or "").replace("_", " "),
            "target time": fmt.stamp(target)[:16] if target else fmt.MISSING, "inputs": _inputs_text(inputs),
            "value": fmt.power(r["predicted_pmax"]) if has_value else ("rejected" if hard else "no value"),
            "interval": fmt.interval(r["interval_low"], r["interval_high"]) if has_value else fmt.MISSING,
            "domain": ("rejected: " + short_reasons(reasons).replace(" (rejected)", "")) if hard else
                      ("in domain" if r["in_domain"] else short_reasons(reasons)),
            "actual": fmt.power(r["actual_pmax"]),
            "residual (value − actual)": f"{res:+.1f} W" if res is not None else fmt.MISSING,
            "check": "actual below interval" if activity.materially_below(r) else "",
        })
    return pd.DataFrame(out)


def rows_for(site_id: str, performance: bool, limit: int = 200) -> pd.DataFrame:
    df = activity.predictions(site_id, limit * 4)
    if df.empty:
        return df
    keep = df["mode"].map(is_performance) == performance
    return df[keep].head(limit)
