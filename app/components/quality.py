"""The model's quality record, shown wherever its numbers appear (src.quality). A fact about the model, stated
plainly in the outcome tone, never a warning banner:

    (ok)  conditional_env — trained on 17,240 of 18,581 rows · 1,341 excluded · 3 repairs · no wind-speed feature
          · domain covers 86%
       MAE 7.10 W, measured on 2,700 held-out surviving rows.
                                                          [what was excluded and why]

A site whose record could not calibrate an interval anywhere gets the refused outcome with the physics chain offered.
A model trained before quality records were kept shows nothing: no record is invented for it."""
from __future__ import annotations

from typing import Optional

import pandas as pd
import streamlit as st

from app.components import fmt, ui
from src.quality import domain_line, headline

THERMAL = "module_temp"


def record_for(site_id: str, model: str = "conditional_env") -> Optional[dict]:
    from src.registry import site_metadata
    q = site_metadata(site_id).get("quality") or {}
    return q.get(model) or q.get("conditional_env_time") or next(iter(q.values()), None)


def summary_lines(rec: dict) -> list[str]:
    """The one or two lines under the title: the reduced-model statement, the measured error, the domain."""
    out = []
    if any(f["feature"] == THERMAL for f in rec.get("features_absent") or []):
        why = next(f["reason"] for f in rec["features_absent"] if f["feature"] == THERMAL)
        out.append(f"Reduced model: no module temperature ({why}), so no thermal term.")
    err = rec.get("expected_error") or {}
    if err.get("mae_w") is not None:
        out.append(f"MAE {err['mae_w']:.2f} W, measured on {err['measured_on']}.")
    d = domain_line(rec)
    if d:
        out.append(d)
    return out


def details(rec: dict) -> None:
    """Inside 'what was excluded and why': every exclusion with its reason, the repairs, the dropped columns, the absent
    features, the regimes without a valid interval and the rule version."""
    q = rec["rows_quarantined"]["by_reason"]
    rows = [{"rows": "night (not modelled)", "count": rec.get("rows_night", 0)}] if rec.get("rows_night") else []
    rows += [{"rows": k, "count": v} for k, v in sorted(q.items(), key=lambda kv: -kv[1])]
    rows += [{"rows": "trained on", "count": rec["rows_trained"]},
             {"rows": "of which held out to measure the error", "count": rec.get("rows_held_out", 0)},
             {"rows": "ingested", "count": rec["rows_ingested"]}]
    ui.data_table(pd.DataFrame(rows), formats={"count": fmt.count}, wide=["rows"])
    if rec.get("rows_imputed"):
        vals = ", ".join(f"{k} {v:,}" for k, v in (rec.get("values_imputed") or {}).items())
        st.markdown(f"**Gap-filled** — {rec['rows_imputed']:,} trained rows had at least one input filled across a "
                    f"single missing step (values filled: {vals}). The target is never filled.")
    rep = rec.get("repairs_applied") or {}
    if rep.get("total"):
        st.markdown("**Repairs applied** — " + "; ".join(f"{k}: {v}" for k, v in rep["by_type"].items())
                    + f" ({rep['rows']:,} rows changed; each listed with its test under the repair ladder).")
    if rec.get("columns_dropped"):
        st.markdown("**Columns dropped**")
        ui.data_table(pd.DataFrame([{"column": c.get("source") or c["column"], "reason": c["reason"]}
                                    for c in rec["columns_dropped"]]), wide=["reason"])
    if rec.get("features_absent"):
        st.markdown("**Features absent** — " + "; ".join(f"{f['feature']}: {f['reason']}"
                                                          for f in rec["features_absent"]))
    cal = rec.get("calibration") or {}
    if cal.get("rows_by_regime"):
        st.markdown(f"**Interval calibration** (clean rows only; a regime needs {cal['needs']} for a valid interval)")
        ui.data_table(pd.DataFrame([{"irradiance regime (W/m²)": k, "clean calibration rows": v,
                                     "interval": "valid" if v >= cal["needs"] else "none (A7)"}
                                    for k, v in cal["rows_by_regime"].items() if k != "global"]),
                      formats={"clean calibration rows": fmt.count})
    for x in rec.get("domain_exclusions") or []:
        st.markdown(f"**Outside the validity domain: {x['regime']} W/m²** — {x['why']}; predictions there are "
                    "declined.")
    st.markdown(f'<span class="sysnote">rule version {ui.e(rec.get("rule_version", ""))}</span>',
                unsafe_allow_html=True)


def render(rec: Optional[dict], name: str = "", key: str = "") -> bool:
    """The record as an outcome card plus its disclosure. False when there is no record to show."""
    if not rec:
        return False
    ui.outcome(headline(rec, name), summary_lines(rec), tone="ok")
    with st.expander("what was excluded and why"):
        details(rec)
    return True


def _reason(text: str) -> str:
    return text[len("Cannot train: "):] if text.startswith("Cannot train: ") else text


def cannot_train(site_id: str, reason: str, key: str = "") -> None:
    """Cannot train (refused tone): the reason (derived from alpha), and the physics chain, which needs no training."""
    ui.outcome("Cannot train", [_reason(reason)], tone="refused")
    if st.button("Use the physics chain", key=f"use_physics_{key or site_id}"):
        st.session_state["site_id"] = site_id
        st.switch_page("app_pages/sites.py")


def render_site(site_id: str, model: str = "conditional_env") -> bool:
    """On the site: the record of the model whose numbers the page shows, or the cannot-train state."""
    from src.registry import site_metadata
    meta = site_metadata(site_id)
    if meta.get("cannot_train"):
        ui.outcome("Cannot train", [_reason(meta["cannot_train"])], tone="refused")
        return True
    return render(record_for(site_id, model), model)
