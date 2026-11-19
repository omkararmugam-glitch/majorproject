"""One component that renders every ``PredictionResult`` the same way.

Three visually distinct states (plus the no-number fallback cases):
  * in domain   — normal presentation;
  * soft OOD    — caution: value shown, error estimate marked unvalidated, reasons listed;
  * hard OOD    — rejection: NO number is displayed, ever.
The state is read from the structured fields (``ood_reasons``, ``predicted_pmax``,
``used_fallback``), never from ``notes``.
"""
from __future__ import annotations

import math
from typing import Optional

import streamlit as st

from app.components import pipeline  # noqa: F401  (puts the project root on sys.path)
from src.contracts import HARD_OOD_REASONS, OODReason, PredictionResult

OOD_PLAIN = {
    OODReason.GT_BELOW_DOMAIN: "Irradiance is below 100 W/m², the model's validity floor. The training data "
                               "contains no samples there, so no prediction is made.",
    OODReason.PHYSICALLY_INCONSISTENT: "The inputs cannot occur physically (a value outside its plausible "
                                       "bounds, such as Gt above 1500 W/m², or a sunlit module colder than the air).",
    OODReason.GT_ABOVE_RANGE: "Irradiance is above the highest value seen in training (about 1100 W/m²). "
                              "Physically possible, but the model's error here is unmeasured.",
    OODReason.TEMP_OUT_OF_RANGE: "A temperature is outside the range seen in training.",
    OODReason.WS_OUT_OF_RANGE: "Wind speed is outside the range seen in training.",
    OODReason.MULTIVARIATE: "This combination of conditions is unusual compared with the training data, even "
                            "though each value alone may be ordinary.",
    OODReason.SITE_EXTRAPOLATION: "The location or array geometry differs from the inferred site. The model "
                                  "was trained on one module at one site; the error is floored at the worst "
                                  "validated band.",
}
OOD_SHORT = {
    OODReason.GT_BELOW_DOMAIN: "below 100 W/m² (rejected)",
    OODReason.PHYSICALLY_INCONSISTENT: "physically impossible (rejected)",
    OODReason.GT_ABOVE_RANGE: "irradiance above training range",
    OODReason.TEMP_OUT_OF_RANGE: "temperature outside training range",
    OODReason.WS_OUT_OF_RANGE: "wind outside training range",
    OODReason.MULTIVARIATE: "unusual combination",
    OODReason.SITE_EXTRAPOLATION: "site not validated",
}


def short_reasons(codes: str) -> str:
    """'gt_below_100|site_not_validated' -> plain-language labels (for tables)."""
    out = []
    for c in filter(None, (codes or "").split("|")):
        if c == OODReason.NONE.value:
            continue
        try:
            out.append(OOD_SHORT.get(OODReason(c), c))
        except ValueError:
            out.append(c)
    return "; ".join(out) or "—"


FALLBACK_PLAIN = {
    "insufficient_history": "The 50 minutes of clean history the forecaster needs were not available (a gap, a "
                            "flagged row, or the start of the day). Plain persistence — the last measured Pmax — "
                            "is shown instead of the trained model.",
    "weather_unavailable": "Forecast weather could not be retrieved, so no prediction was made.",
    "no_model_for_site": "No trained model is registered for this location, and the physics model needs the "
                         "plant's rated capacity, which was not given. No prediction was made.",
}
SOURCE_PLAIN = {"measured": "measured on site (Tier 1)", "reanalysis": "ERA5 reanalysis (Tier 2)",
                "forecast": "Open-Meteo weather forecast (Tier 3)"}


def is_number(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def fmt_w(x, nd: int = 1) -> str:
    """Watts, or an explicit 'not available' — never 'None' or 'nan'."""
    return f"{x:.{nd}f} W" if is_number(x) else "not available"


def state_of(r: PredictionResult) -> str:
    if set(r.ood_reasons) & HARD_OOD_REASONS:
        return "hard"
    if not is_number(r.predicted_pmax):
        return "unavailable"
    if r.used_fallback:
        return "fallback"
    if not r.in_domain:
        return "soft"
    return "in_domain"


def _reasons(r: PredictionResult) -> list[str]:
    return [OOD_PLAIN.get(x, str(getattr(x, "value", x))) for x in r.ood_reasons if x != OODReason.NONE]


def render(r: PredictionResult, *, actual: Optional[float] = None, actual_label: str = "Measured Pmax",
           title: Optional[str] = None) -> None:
    """Render a PredictionResult in its domain state."""
    state = state_of(r)
    with st.container(border=True):
        if title:
            st.markdown(f"**{title}**")

        if state == "hard":
            st.error("**Rejected — no prediction.** The input is outside the model's validity domain, so no "
                     "number is reported.", icon=":material/block:")
            for txt in _reasons(r):
                st.markdown(f"- {txt}")
        elif state == "unavailable":
            st.warning("**No prediction available.** "
                       + FALLBACK_PLAIN.get(r.fallback_reason or "", "The model produced no value for this request."),
                       icon=":material/help:")
        else:
            if state == "in_domain":
                st.success("**In domain** — inputs are inside the training coverage; the error figures are "
                           "validated for this regime.", icon=":material/check_circle:")
            elif state == "soft":
                st.warning("**Caution — outside training coverage (soft out-of-domain).** The prediction is shown "
                           "but its error estimate is unvalidated.", icon=":material/warning:")
                for txt in _reasons(r):
                    st.markdown(f"- {txt}")
            else:  # fallback (persistence)
                st.warning("**Fallback — trained model not applied.** " + FALLBACK_PLAIN.get(r.fallback_reason or "", ""),
                           icon=":material/history:")

            with st.container(horizontal=True):
                st.metric("Predicted Pmax", fmt_w(r.predicted_pmax), border=True)
                if r.prediction_interval and all(is_number(v) for v in r.prediction_interval):
                    lo, hi = r.prediction_interval
                    st.metric("90 % interval", f"{lo:.1f} – {hi:.1f} W", border=True)
                else:
                    st.metric("90 % interval", "not available", border=True)
                if is_number(r.expected_mae):
                    label = "Expected error (extrapolated, unvalidated)" if r.expected_mae_extrapolated \
                        else "Expected error (MAE)"
                    st.metric(label, f"±{r.expected_mae:.1f} W", border=True)
                else:
                    st.metric("Expected error", "not available", border=True)
                if is_number(actual):
                    delta = r.predicted_pmax - actual
                    st.metric(actual_label, fmt_w(actual), f"error {delta:+.1f} W", delta_color="off", border=True)

        if state in ("hard", "unavailable") and is_number(actual):
            st.caption(f"{actual_label}: {fmt_w(actual)} (shown for reference; no prediction to compare).")

        src = getattr(r.weather_source, "value", str(r.weather_source))
        with st.container(horizontal=True):
            st.badge(f"Weather: {SOURCE_PLAIN.get(src, src)}", icon=":material/cloud:", color="gray")
            st.badge(f"Model: {r.model_name} v{r.model_version}", icon=":material/model_training:", color="gray")
            st.badge(f"Mode: {r.mode.value}" + (f", {r.horizon_minutes} min" if r.horizon_minutes else ""),
                     icon=":material/schedule:", color="gray")
            if r.regime:
                st.badge(f"Regime: {r.regime.replace('_', ' ')}", color="gray")

        if r.notes:
            with st.expander("Notes from the model", icon=":material/notes:"):
                for n in r.notes:
                    st.markdown(f"- {n}")
