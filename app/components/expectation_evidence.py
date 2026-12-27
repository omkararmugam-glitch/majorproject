"""DATA evidence for one window of the EXPECTATION replay (src.expectation): the site's own performance model run over
its own record. Same contract as app.components.window_evidence (the forecast archive): each item carries the query
that produced it, and the verification layer re-executes it and compares the value exactly
(src.data_query.verify_by_reexecution routes these ops here).

Items, per model version present in the window (never pooled):
  expectation_residual    measured against expected energy over the window, with how many rows were held out
  expectation_interval    rows below the model's own interval; the window total against its own period interval
  expectation_conditions  mean conditions in the window against the whole replayed record
plus ``events_in_window`` from the forecast-archive evidence (what a person recorded; never proof of an effect).
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

OPS = ("expectation_residual", "expectation_interval", "expectation_conditions")


def _rows(site_id: str, start, end, version: str) -> pd.DataFrame:
    from src import expectation as E
    rep = E.paired(E.replay(site_id))
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    return rep[(rep["local"] >= s) & (rep["local"] < e) & (rep["model_version"].astype(str) == str(version))]


def _residual(site_id, start, end, version) -> Optional[dict]:
    w = _rows(site_id, start, end, version)
    if w.empty:
        return None
    exp, act = float((w["expected_w"] * w["step_h"]).sum()), float((w["actual_w"] * w["step_h"]).sum())
    return {"rows": int(len(w)), "holdout": int(w["holdout"].sum()), "expected_wh": round(exp),
            "actual_wh": round(act), "pct": round(100 * (act / exp - 1), 1) if exp else None}


def _interval(site_id, start, end, version, granularity: str) -> Optional[dict]:
    from src import expectation as E
    w = _rows(site_id, start, end, version)
    w = w.loc[E.valid_intervals(w)]
    if w.empty:
        return None
    out = {"rows": int(len(w)), "below": int((w["actual_w"] < w["low_w"]).sum())}
    a = E.aggregate(site_id, granularity)
    r = a["rows"]
    r = r[(r["model_version"].astype(str) == str(version)) & (r["period"] == pd.Timestamp(start))]
    if len(r) and pd.notna(r["interval_low_wh"].iloc[0]):
        out["period_interval_wh"] = [round(float(r["interval_low_wh"].iloc[0])),
                                     round(float(r["interval_high_wh"].iloc[0]))]
        out["actual_wh"] = round(float(r["actual_wh"].iloc[0]))
    return out


def _means(df: pd.DataFrame) -> dict:
    return {c: round(float(df[c].mean()), 1) for c in ("irradiance", "module_temp", "ambient_temp", "wind_speed")
            if df[c].notna().any()}


def _conditions(site_id, start, end, version) -> Optional[dict]:
    from src import expectation as E
    w = _rows(site_id, start, end, version)
    if w.empty:
        return None
    rep = E.paired(E.replay(site_id))
    return {"window": _means(w), "record": _means(rep[rep["model_version"].astype(str) == str(version)])}


ADJ = {"day": "daily", "week": "weekly", "month": "monthly"}
UNITS = {"irradiance": ("irradiance", "W/m²"), "module_temp": ("module temperature", "°C"),
         "ambient_temp": ("air temperature", "°C"), "wind_speed": ("wind speed", "m/s")}


def items(site_id: str, start, end, granularity: str) -> list[dict]:
    from src import expectation as E
    from src.site_data import labels
    rep = E.paired(E.replay(site_id))
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    inwin = rep[(rep["local"] >= s) & (rep["local"] < e)]
    rec = labels(site_id)["record"]
    last = e - pd.Timedelta(days=1)
    span = f"on {s:%Y-%m-%d}" if last.normalize() == s.normalize() else f"from {s:%Y-%m-%d} to {last:%Y-%m-%d}"
    out = []
    for v in sorted(inwin["model_version"].astype(str).unique(), key=_vkey):
        name = str(inwin.loc[inwin["model_version"].astype(str) == v, "model_name"].iloc[0])
        base = {"site_id": site_id, "start": str(s), "end": str(e), "model_version": v}
        r = _residual(site_id, s, e, v)
        if r and r["pct"] is not None:
            side = "below" if r["pct"] < 0 else "above"
            out.append({"query": {"op": "expectation_residual", **base}, "value": r["pct"], "site_id": site_id,
                        "statement": f"In {rec}, {span}, measured output was {abs(r['pct']):g} % {side} the "
                                     f"expectation of the site's performance model ({name}, version {v}, run over the "
                                     f"conditions measured at the time) across {r['rows']} rows (measured "
                                     f"{r['actual_wh']:,} Wh, expected {r['expected_wh']:,} Wh). {r['holdout']} of "
                                     f"those rows were on days held out from the model's training."})
        iv = _interval(site_id, s, e, v, granularity)
        if iv:
            txt = (f"In {rec}, {span}, {iv['below']} of {iv['rows']} rows fell below the lower bound of the "
                   f"model's own 90 % interval (nominal 5 %).")
            if "period_interval_wh" in iv:
                lo, hi = iv["period_interval_wh"]
                where = "below" if iv["actual_wh"] < lo else "above" if iv["actual_wh"] > hi else "inside"
                txt += (f" The window's measured total, {iv['actual_wh']:,} Wh, is {where} its own 90 % interval for "
                        f"{ADJ[granularity]} totals ({lo:,} to {hi:,} Wh).")
            out.append({"query": {"op": "expectation_interval", "granularity": granularity, **base},
                        "value": iv, "site_id": site_id, "statement": txt})
        c = _conditions(site_id, s, e, v)
        if c:
            parts = [f"mean {UNITS[k][0]} {c['window'][k]:g} {UNITS[k][1]} against {c['record'][k]:g} {UNITS[k][1]} "
                     f"over the whole record" for k in c["window"] if k in c["record"]]
            out.append({"query": {"op": "expectation_conditions", **base}, "value": c, "site_id": site_id,
                        "statement": f"In {rec}, {span}, on the rows the model was run over: "
                                     + "; ".join(parts) + "."})
    return out


def reexecute(result: dict) -> bool:
    q = result["query"]
    if q["op"] == "expectation_residual":
        r = _residual(q["site_id"], q["start"], q["end"], q["model_version"])
        return r is not None and r["pct"] == result["value"]
    if q["op"] == "expectation_interval":
        return _interval(q["site_id"], q["start"], q["end"], q["model_version"], q["granularity"]) == result["value"]
    if q["op"] == "expectation_conditions":
        return _conditions(q["site_id"], q["start"], q["end"], q["model_version"]) == result["value"]
    return False


def evidence(site_id: str, start, end, granularity: str) -> list:
    """The window's DATA evidence (src.evidence.from_data), numbered Q1.., events a person recorded included."""
    from app.components.window_evidence import events_in_window
    from src.evidence import from_data
    from src.registry import site_metadata
    res = items(site_id, start, end, granularity)
    off = site_metadata(site_id).get("utc_offset_hours") or 0.0      # local window -> UTC for the event store
    ev = events_in_window(site_id, pd.Timestamp(start) - pd.Timedelta(hours=off),
                          pd.Timestamp(end) - pd.Timedelta(hours=off))
    if ev:
        res.append(ev)
    return [from_data(r, i + 1) for i, r in enumerate(res)]


from src import data_query as _dq                                     # noqa: E402
_dq.REEXECUTORS.update({op: reexecute for op in OPS})               # the same exact-value rule as any DATA claim


def _vkey(v):
    """Model versions in numeric order (1.0.9 before 1.0.10); an unparseable label sorts last, by name."""
    from src.ingestion.train import version_key
    k = version_key(v)
    return (0, k, "") if k else (1, (), str(v))
