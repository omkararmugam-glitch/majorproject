"""DATA evidence for one archive window: the residual over it (per model version, never pooled) and the events a
person recorded in it. Each item carries the query that produced it, so the verification layer re-executes it exactly
as it does any DATA_QUERY result (src.data_query.verify_by_reexecution routes these ops here).

An event is evidence that something was RECORDED, not proof that it caused a residual: the statement says exactly
that, so a claim of causation finds nothing that entails it.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

OPS = ("window_residual", "events_in_window")


def _utc(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _residual(site_id: str, mode: str, start, end, model_version: str) -> Optional[dict]:
    from app.components import activity
    df = activity.forecasts(site_id, mode, 60)
    if df.empty:
        return None
    w = df[(df["target_time_utc"] >= _utc(start)) & (df["target_time_utc"] < _utc(end))
           & (df["model_version"].fillna("unrecorded").astype(str) == model_version)
           & df["predicted_w"].notna() & df["actual_w"].notna()]
    if w.empty:
        return None
    pred, act = float(w["predicted_w"].sum()), float(w["actual_w"].sum())
    return {"hours": int(len(w)), "forecast_wh": round(pred), "actual_wh": round(act),
            "pct_vs_forecast": round(100 * (act / pred - 1), 1) if pred else None}


def window_residual(site_id: str, mode: str, start, end) -> list[dict]:
    """One result per model version present in the window (a window spanning a retrain gives two, never one)."""
    from app.components import activity
    from src.site_data import labels
    df = activity.forecasts(site_id, mode, 60)
    if df.empty:
        return []
    w = df[(df["target_time_utc"] >= _utc(start)) & (df["target_time_utc"] < _utc(end))]
    out = []
    for v in sorted(w["model_version"].fillna("unrecorded").astype(str).unique(), key=_vkey):
        q = {"op": "window_residual", "site_id": site_id, "mode": mode, "start": str(_utc(start)), "end": str(_utc(end)),
             "model_version": v}
        r = _residual(site_id, mode, start, end, v)
        if r is None or r["pct_vs_forecast"] is None:
            continue
        side = "below" if r["pct_vs_forecast"] < 0 else "above"
        out.append({"query": q, "value": r["pct_vs_forecast"], "site_id": site_id,
                    "statement": f"In {labels(site_id)['record']} ({mode}, model version {v}), across "
                                 f"{_utc(start):%Y-%m-%d} to {_utc(end):%Y-%m-%d}, measured output was "
                                 f"{abs(r['pct_vs_forecast']):g} % {side} the forecast over {r['hours']} paired hours "
                                 f"(actual {r['actual_wh']:,} Wh, forecast {r['forecast_wh']:,} Wh)."})
    return out


def events_in_window(site_id: str, start, end) -> Optional[dict]:
    from app.components import activity
    ev = activity.events(site_id, _utc(start), _utc(end))
    if ev.empty:
        return None
    lines = [f"A {r.kind} event is recorded at site {site_id} from {r.start_utc:%Y-%m-%d %H:%M} to "
             f"{r.end_utc:%Y-%m-%d %H:%M} UTC" + (f" ({r.note})" if r.note else "") +
             f", recorded by {r.recorded_by} on {str(r.recorded_at)[:10]}. The record says the event happened; it does "
             "not say what effect it had." for r in ev.itertuples()]
    return {"query": {"op": "events_in_window", "site_id": site_id, "start": str(_utc(start)), "end": str(_utc(end))},
            "value": sorted(int(i) for i in ev["id"]), "site_id": site_id, "statement": " ".join(lines)}


def reexecute(result: dict) -> bool:
    """Re-run the recorded query; True only if it gives the same value."""
    q = result["query"]
    if q["op"] == "window_residual":
        r = _residual(q["site_id"], q["mode"], q["start"], q["end"], q["model_version"])
        return r is not None and r["pct_vs_forecast"] == result["value"]
    if q["op"] == "events_in_window":
        e = events_in_window(q["site_id"], q["start"], q["end"])
        return e is not None and e["value"] == result["value"]
    return False


def evidence(site_id: str, mode: str, start, end) -> list:
    """The window's DATA evidence items (src.evidence.from_data), numbered Q1.."""
    from src.evidence import from_data
    items = window_residual(site_id, mode, start, end)
    ev = events_in_window(site_id, start, end)
    if ev:
        items.append(ev)
    return [from_data(r, i + 1) for i, r in enumerate(items)]


from src import data_query as _dq                                     # noqa: E402
_dq.REEXECUTORS.update({op: reexecute for op in OPS})               # the same exact-value rule as any DATA claim


def _vkey(v):
    """Model versions in numeric order (1.0.9 before 1.0.10); an unparseable label sorts last, by name."""
    from src.ingestion.train import version_key
    k = version_key(v)
    return (0, k, "") if k else (1, (), str(v))
