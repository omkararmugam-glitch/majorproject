"""The site explains itself: what it is, what its record holds, what its model can and cannot do, where its parameters
came from, and what the analysis is about to do. In sentences, read from THIS site's own files only.

Every number in a sentence is carried with the file and field it came from (``sources``), shown under
"how this was derived". A site with less behind it says less: no trained model means no measured model error, and the
text says what the analysis therefore cannot do instead of showing an error figure.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

INPUT_WORDS = {"irradiance": "irradiance", "module_temp": "module temperature", "ambient_temp": "air temperature",
               "wind_speed": "wind speed"}


@dataclass
class Story:
    title: str
    paragraphs: list[str]
    sources: list[dict] = field(default_factory=list)   # {"number", "file", "field"}
    analysable: bool = True
    validated: bool = False
    has_interval: bool = False


def _json(path) -> Optional[dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _join(words: list[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _how(method: str, source: Optional[str]) -> str:
    """'was fitted from this record' / 'was assumed …' / 'was read from the file' / 'is a default', from the record."""
    m = (method or "").strip()
    low = m.lower()
    if source == "fitted" or any(w in low for w in ("fitted", "stc extrapolation", "fit on", "huber", "bootstrap")):
        return "was fitted from this record, not supplied"
    if "assumed" in low:
        tail = m.split("ASSUMED", 1)[-1].strip() if "ASSUMED" in m else m
        tail = tail.split("(")[0].strip()
        return f"was assumed {tail}" if tail else "was assumed"
    if "default" in low:
        return ("is the PVWatts class default, not fitted" if "pvwatts" in low else "is a default, not fitted")
    if source == "read" or "stated" in low or "in the file" in low:
        return "was read from the file"
    if source == "inferred":
        return "was inferred from the data"
    return f"comes from: {m}" if m else "has no recorded method"


def story(site_id: str) -> Story:
    from src.registry import has_model, site_dir, site_metadata
    from src.site_data import load_site_clean
    from src.site_state import VALIDATED, site_state
    d = site_dir(site_id)
    meta = site_metadata(site_id)
    prov = meta.get("field_provenance") or {}
    fitted = ((_json(d / "fitted_parameters.json") or {}).get("parameters") or {})
    src: list[dict] = []
    name = (meta.get("name") or site_id).replace(" (inferred site)", "")
    paras = []

    # the record
    try:
        rec = load_site_clean(site_id)
        from src.config import CFG
        t = rec[CFG.TIME_COL]
        tod = (t - t.dt.normalize())
        first = tod.min()
        last = tod.max()
        hm = lambda x: f"{int(x.total_seconds() // 3600):02d}:{int(x.total_seconds() % 3600 // 60):02d}"  # noqa: E731
        n, days = len(rec), int(t.dt.normalize().nunique())
        paras.append(f"{n:,} measurements across {days:,} days, {hm(first)} to {hm(last)}.")
        src.append({"number": f"{n:,} measurements, {days:,} days, {hm(first)}–{hm(last)}",
                    "file": "clean_dataset.parquet (this site's cleaned record)", "field": "rows, distinct dates, "
                    "earliest and latest time of day"})
    except Exception:  # noqa: BLE001  (a site without a cleaned record says so)
        paras.append("Its cleaned record could not be read, so there is nothing to analyse.")
        return Story(f"{site_id} — {name}", paras, src, analysable=False)

    # the model
    env = _json(d / "conditional_env.json") if has_model("conditional_env", site_id) else None
    pv = _json(d / "pvwatts_physics.json")
    phys = ((pv or {}).get("test_metrics") or {}).get("mae")
    if phys is None:
        phys = (fitted.get("physics_chain_test_mae_w") or {}).get("value")
    state = site_state(site_id)
    has_interval = False
    if env:
        mae = (env.get("test_metrics") or {}).get("mae")
        n_test = (env.get("test_metrics") or {}).get("n")
        inputs = [INPUT_WORDS[f] for f in env.get("features", []) if f in INPUT_WORDS]
        has_interval = bool((env.get("conformal") or {}).get("half_width_by_regime"))
        beats = mae is not None and phys is not None and mae < phys
        validated = state == VALIDATED
        if not validated:
            reasons = (meta.get("validation") or {}).get("failed") or []
            paras.append("Validation pending. " + (" ".join(reasons) if reasons else
                         "The held-out comparison has not established this model's performance."))
        if beats and not validated:
            paras.append(f"The model averaged {mae:.2f} W absolute error on held-out measurements compared "
                         f"with {phys:.2f} W for the physics chain. This comparison alone cannot validate the site.")
        elif mae is not None and beats:
            paras.append(f"This site has a validated model: it predicts power from {_join(inputs)} to within "
                         f"{mae:.2f} W on average on {n_test:,} held-out measurements, against {phys:.2f} W for the "
                         "physics chain alone.")
        elif mae is not None and phys is not None:
            paras.append(f"This site's model predicts power from {_join(inputs)} to within {mae:.2f} W on average on "
                         f"held-out measurements, which does not beat the physics chain's {phys:.2f} W: the physics "
                         "chain is the better reference here.")
        elif mae is not None:
            paras.append(f"This site's model predicts power from {_join(inputs)} to within {mae:.2f} W on average on "
                         "held-out measurements. No physics-chain error was measured on this site to compare it with.")
        src.append({"number": f"model MAE {mae:.2f} W" if mae is not None else "model MAE: not measured",
                    "file": "conditional_env.json", "field": "test_metrics.mae (whole-day hold-out)"})
        if phys is not None:
            src.append({"number": f"physics chain MAE {phys:.2f} W", "file": "pvwatts_physics.json",
                        "field": "test_metrics.mae (same hold-out)"})
    elif pv:
        validated = False
        paras.append("This site has no trained model, so there is no measured model error. Its expectations come "
                     "from the physics chain alone, which carries no calibrated interval: the analysis can show how "
                     "measured output compares with the physics chain, but cannot say whether a shortfall lies "
                     "outside the model's own uncertainty.")
    else:
        return Story(f"{site_id} — {name}", paras + [
            "This site has no model of any kind, so the analysis cannot compare its output with an expectation. "
            "Upload its record on Data to train one."], src, analysable=False)

    # where the parameters came from
    parts = []
    cap = meta.get("rated_capacity_w")
    if cap is not None:
        p = prov.get("rated_capacity_w") or {}
        method = p.get("method") or (fitted.get("rated_capacity_w") or {}).get("method") or meta.get(
            "rated_capacity_rung") or ""
        parts.append(f"Capacity ({cap:,.0f} W) {_how(method, p.get('source'))}")
        src.append({"number": f"capacity {cap:,.0f} W", "file": "site.json / fitted_parameters.json",
                    "field": f"rated_capacity_w — {method}"})
    gam, gsrc = meta.get("temp_coefficient"), (prov.get("temp_coefficient") or {})
    gmethod = gsrc.get("method") or (fitted.get("temp_coefficient") or {}).get("method")
    if gam is None:
        g = fitted.get("temp_coefficient_physics_chain") or {}
        gam, gmethod = g.get("value"), g.get("method")
        if gam is None and pv:
            gam, gmethod = pv.get("temp_coefficient"), "pvwatts_physics.json"
    if gam is not None:
        signed = f"{100 * gam:+.3f}".replace("-", "−")
        parts.append(f"the temperature coefficient ({signed} %/°C) {_how(gmethod or '', gsrc.get('source'))}")
        src.append({"number": f"temperature coefficient {signed} %/°C",
                    "file": "site.json / fitted_parameters.json / pvwatts_physics.json", "field": gmethod or ""})
    if parts:
        s = "; ".join(parts) + "."
        paras.append(s[0].upper() + s[1:])

    # what the analysis will do
    paras.append("Analysis replays the measured record forward: at every measured step it computes the output the "
                 "model expected from the conditions at that moment and compares it with what was actually produced, "
                 "then highlights unusual windows. Select a window to verify its explanation."
                 + ("" if has_interval else " Without a calibrated interval, no shortfall can be called significant."))
    return Story(f"{site_id} — {name}", paras, src, analysable=True, validated=validated, has_interval=has_interval)


def render(site_id: str) -> Story:
    import pandas as pd
    import streamlit as st

    from app.components import ui
    s = story(site_id)
    st.caption(s.title)
    for p in s.paragraphs:
        st.markdown(f'<p class="story">{ui.e(p)}</p>', unsafe_allow_html=True)
    from app.components import quality                  # the quality record of the model these numbers come from
    quality.render_site(site_id, "conditional_env")
    if s.sources:
        with st.expander("how this was derived"):
            ui.data_table(pd.DataFrame(s.sources), wide=["field"])
    return s
