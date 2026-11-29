"""The self-description block, shown on every dataset surface, generated from the dataset's own decision trace.

Fields detected and from which columns; parameters derived, with method and confidence; the rung reached on each
ladder; inputs absent and what the model therefore cannot do; every check's state; which numbers are PHYSICS, FITTED
to this dataset, or CONFIG. Nothing here is written per page: it is all read from ``decision_trace.json`` /
``fitted_parameters.json`` (or the in-session graph result before the site exists).
"""
from __future__ import annotations

import json
from typing import Optional

import pandas as pd
import streamlit as st

from app.components import ui

ABSENT_EFFECT = {"module_temp": "no measured thermal term (cell temperature estimated from air, or none)",
                 "ambient_temp": "no air temperature: cell temperature cannot be estimated without module temperature",
                 "wind_speed": "no wind input: convective cooling is not modelled"}


def _fmt(v) -> str:
    if v is None:
        return "not derived"
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, dict):
        return ", ".join(f"{k} {_fmt(x)}" for k, x in v.items() if not isinstance(x, (dict, list)))[:120]
    return str(v)


def load_trace(site_id: str) -> Optional[dict]:
    from src.registry import site_dir
    p = site_dir(site_id) / "decision_trace.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def render(trace: Optional[dict]) -> None:
    if not trace:
        ui.empty_state("No decision trace", "This dataset was not ingested by the automatic graph, so its ladders and "
                       "check states were not recorded.", "ingest it on Data.")
        return
    st.markdown(f"**Detected** · " + " · ".join(f"{k} ← `{v}`" for k, v in trace.get("mapping", {}).items())
                + " · irradiance kind: " + ", ".join(f"{k} {v}" for k, v in trace.get("irradiance_kinds", {}).items()))
    rows = [{"ladder": r["ladder"], "rung": r["rung"], "level": r["level"], "value": _fmt(r.get("value")),
             "CI": "" if not r.get("ci") else f"{r['ci'][0]:.4g} to {r['ci'][1]:.4g}",
             "method": r.get("method", ""), "kind": "FITTED" if r.get("value") is not None else ""}
            for r in trace.get("ladders", [])]
    ui.data_table(pd.DataFrame(rows), wide=["method"])
    absent = [c for c in ABSENT_EFFECT if c not in trace.get("mapping", {})]
    if absent:
        st.markdown("**Absent, so the model cannot:** " + "; ".join(f"`{c}`: {ABSENT_EFFECT[c]}" for c in absent))
    checks = pd.DataFrame(trace.get("checks", []))
    if len(checks):
        counts = checks["state"].value_counts().to_dict()
        st.markdown("**Checks** · " + " · ".join(f"{k}: {v}" for k, v in counts.items()))
        ui.data_table(checks[["name", "state", "source", "n_flagged", "n_evaluated", "action", "reason", "basis"]],
                      wide=["reason", "basis"])
    for f in trace.get("findings", []):
        st.markdown(f"- ASSESS: {f['symptom']} → {f['diagnosis']} → {f['action']}")
    st.markdown("**Number kinds** · PHYSICS: src/physics.py (BSRN limits, PR bounds, STC) · FITTED: the ladder values "
                "above, this dataset only · CONFIG: src/config.py (alpha, MAD k, minimum history)")
