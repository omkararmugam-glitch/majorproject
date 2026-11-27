"""``prediction_card(result)``: every prediction, rendered one way, in one of three visually distinct states.

* in domain   — a value, its interval and its validated error;
* soft OOD    — the value, marked: the error is borrowed (``expected_mae_extrapolated``), reasons listed;
* hard OOD    — a refusal: NO number at all. Not 'None', not 'nan', not a greyed figure: a greyed number is still
                read, quoted and believed.

It accepts a ``PredictionResult`` or the raw dict an agent answer carries. The state is read from the structured
fields (``ood_reasons``, ``predicted_pmax``, ``used_fallback``), never from the prose ``notes``.
"""
from __future__ import annotations

from typing import Any, Optional

import streamlit as st

from app.components import fmt, ui
from app.components import pipeline  # noqa: F401  (puts the project root on sys.path)
from src.contracts import HARD_OOD_REASONS, OODReason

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
    OODReason.GT_BELOW_DOMAIN: "below 100 W/m² (rejected)", OODReason.PHYSICALLY_INCONSISTENT: "physically impossible (rejected)",
    OODReason.GT_ABOVE_RANGE: "irradiance above training range", OODReason.TEMP_OUT_OF_RANGE: "temperature outside training range",
    OODReason.WS_OUT_OF_RANGE: "wind outside training range", OODReason.MULTIVARIATE: "unusual combination",
    OODReason.SITE_EXTRAPOLATION: "site not validated",
}
FALLBACK_PLAIN = {
    "insufficient_history": "The 50 minutes of clean history the forecaster needs were not available (a gap, a "
                            "flagged row, or the start of the day). Plain persistence, the last measured Pmax, is "
                            "shown instead of the trained model.",
    "weather_unavailable": "Forecast weather could not be retrieved, so no prediction was made.",
    "no_model_for_site": "No trained model is registered for this location, and the physics model needs the "
                         "plant's rated capacity, which was not given. No prediction was made.",
    "input_data_rejected": "A8_INPUT_DATA_REJECTED: the weather this prediction would rest on did not survive the "
                           "cleaning layer (a missing or physically impossible hour). Nothing was predicted; a refetch "
                           "may resolve it. This is not an out-of-domain input (A1).",
}
SOURCE_PLAIN = {"measured": "measured on site (Tier 1)", "reanalysis": "ERA5 reanalysis (Tier 2)",
                "forecast": "Open-Meteo forecast (Tier 3)"}


def is_number(x) -> bool:
    return fmt.ok(x)


def _reason(code) -> OODReason | str:
    try:
        return OODReason(getattr(code, "value", code))
    except ValueError:
        return str(code)


def short_reasons(codes: str) -> str:
    out = [OOD_SHORT.get(_reason(c), c) for c in filter(None, (codes or "").split("|")) if c != OODReason.NONE.value]
    return "; ".join(out) or fmt.MISSING


def _fields(r: Any) -> dict:
    """PredictionResult or agent evidence raw dict -> one plain dict."""
    if isinstance(r, dict):
        return {**r, "ood_reasons": [_reason(x) for x in r.get("ood_reasons", [])],
                "gt": (r.get("inputs") or {}).get("irradiance")}
    return {"gt": getattr(getattr(r, "inputs", None), "gt", None), "predicted_pmax": r.predicted_pmax, "prediction_interval": r.prediction_interval,
            "expected_mae": r.expected_mae, "in_domain": r.in_domain, "ood_reasons": [_reason(x) for x in r.ood_reasons],
            "expected_mae_extrapolated": r.expected_mae_extrapolated, "used_fallback": r.used_fallback,
            "fallback_reason": r.fallback_reason, "model_name": r.model_name, "model_version": r.model_version,
            "_cleaning": getattr(r, "cleaning", None),
            "mode": r.mode.value, "horizon_minutes": r.horizon_minutes, "regime": r.regime, "notes": r.notes,
            "weather_source": getattr(r.weather_source, "value", r.weather_source)}


def state_of(r: Any) -> str:
    """hard | unavailable | fallback | soft | in_domain"""
    f = _fields(r)
    if set(f["ood_reasons"]) & HARD_OOD_REASONS:
        return "hard"
    if not fmt.ok(f.get("predicted_pmax")):
        return "unavailable"
    if f.get("used_fallback"):
        return "fallback"
    return "in_domain" if f.get("in_domain") else "soft"


NEAR_EDGE = 0.10   # within 10 % of an irradiance bound, the card names the bound


def near_domain_edge(gt, reasons) -> str:
    """The irradiance domain, shown only when this input approaches a bound (a crossed bound is an OOD reason)."""
    if not fmt.ok(gt) or set(reasons) & {OODReason.GT_BELOW_DOMAIN, OODReason.GT_ABOVE_RANGE}:
        return ""
    from app.components.artifacts import limit
    dom = limit("irradiance_domain")
    lo, hi, gt = dom.get("min_w_m2"), dom.get("max_trained_w_m2"), float(gt)
    if fmt.ok(lo) and gt < lo * (1 + NEAR_EDGE):
        return f"Irradiance {fmt.irradiance(gt)} is near the {fmt.irradiance(lo)} floor: below it, no prediction."
    if fmt.ok(hi) and gt > hi * (1 - NEAR_EDGE):
        return f"Irradiance {fmt.irradiance(gt)} is near the {fmt.irradiance(hi)} training maximum: above it, the " \
               "error is extrapolated."
    return ""


def _chips(f: dict) -> list[str]:
    out = []
    if f.get("model_name"):
        out.append(f"model {f['model_name']}" + (f" v{f['model_version']}" if f.get("model_version") else ""))
    if f.get("mode"):
        out.append(f"mode {f['mode']}" + (f", {f['horizon_minutes']} min" if f.get("horizon_minutes") else ""))
    src = f.get("weather_source")
    if src:
        out.append(f"weather {SOURCE_PLAIN.get(src, src)}")
    if f.get("regime"):
        out.append(f"regime {str(f['regime']).replace('_', ' ')}")
    return out


def cleaning_record(rec: Optional[dict]) -> None:
    """The cleaning record of the inputs, rendered as DATA evidence. A prediction resting on imputed or partly
    quarantined inputs is marked: it is not the same object as one resting on complete measured data."""
    if not rec:
        return
    imputed, quarantined = rec.get("hours_imputed", 0), rec.get("hours_quarantined_total", 0)
    if rec.get("a8"):
        tone, head = "refused", "Inputs rejected by cleaning (A8)"
    elif imputed or quarantined:
        tone, head = "caution", f"Inputs partly imputed or quarantined ({imputed} imputed, {quarantined} quarantined)"
    else:
        tone, head = "", ""
    if head:
        ui.notice("", tone, "caution" if tone == "caution" else "refused", head)
    with st.expander(f"{ui.provenance_md('data')} Inputs after cleaning · rules {rec.get('rule_version')}"):
        st.html('<div class="ui-row">' + "".join(f'<span class="chip num">{ui.e(x)}</span>' for x in (
            f"{rec.get('provenance', '').lower()}", f"requested {rec.get('hours_requested')}",
            f"clean {rec.get('hours_clean')}", f"imputed {imputed}", f"quarantined {quarantined}",
            f"missing {rec.get('hours_missing', 0)}")) + "</div>")
        for k, v in (rec.get("hours_quarantined") or {}).items():
            st.markdown(f"- quarantined: {k} ({v})")
        for k, v in (rec.get("flags") or {}).items():
            st.markdown(f"- flagged, kept: {k.replace('_', ' ')} ({v})")
        if imputed:
            st.caption(f"Imputed by: {rec.get('impute_method')}")
        if rec.get("note"):
            st.caption(rec["note"])


def prediction_card(result: Any, *, title: Optional[str] = None, actual: Optional[float] = None,
                    actual_label: str = "Measured Pmax") -> None:
    f = _fields(result)
    state = state_of(result)
    reasons = [OOD_PLAIN.get(x, str(x)) for x in f["ood_reasons"] if x != OODReason.NONE]
    tone = {"hard": "refused", "unavailable": "notice", "fallback": "caution", "soft": "caution", "in_domain": "ok"}[state]
    task = "Performance model" if f.get("mode") in (None, "conditional") else "Forecast"
    head = {"hard": f"{task}: rejected, no value",
            "unavailable": f"{task}: no value available",
            "fallback": f"{task}: fallback, the trained model was not applied",
            "soft": f"{task}: outside training coverage, value shown, error unvalidated",
            "in_domain": f"{task}: in domain"}[state]
    # a forecast on forecast weather has no measured error: the performance model's validation MAE is not one
    own_error = not (task == "Forecast" and f.get("weather_source") == "forecast")
    with ui.card(tone):
        ui.card_head(f"{title}: {head}" if title else head, tone, glyph={"notice": "info"}.get(tone),
                     chips=_chips(f))
        if state == "hard":
            st.markdown("The input is outside the model's validity domain, so no number is reported.")
            for t in reasons:
                st.markdown(f"- {t}")
        elif state == "unavailable":
            st.markdown(FALLBACK_PLAIN.get(f.get("fallback_reason") or "", "The model produced no value for this request."))
        else:
            if state == "fallback":
                st.markdown(FALLBACK_PLAIN.get(f.get("fallback_reason") or "", ""))
            for t in reasons if state == "soft" else []:
                st.markdown(f"- {t}")
            iv = f.get("prediction_interval") or (None, None)
            items = [ui.metric_tile(f"{task} Pmax", fmt.power(f["predicted_pmax"]),
                                    tone="caution" if state != "in_domain" else ""),
                     ui.metric_tile("90 % interval", fmt.interval(*iv))]
            if own_error:
                items.append(ui.metric_tile("Expected error (MAE)", fmt.mae(f.get("expected_mae")),
                                            "extrapolated" if f.get("expected_mae_extrapolated") else ""))
            if fmt.ok(actual):
                items.append(ui.metric_tile(actual_label, fmt.power(actual),
                                            f"error {float(f['predicted_pmax']) - float(actual):+.1f} W"))
            ui.tiles(items)
            near = near_domain_edge(f.get("gt"), f["ood_reasons"])
            if near:
                ui.note(near)
        cleaning_record(f.get("_cleaning"))
        # the model's own note on a rejection spells out the Python value ("... are None"): the card already says it
        notes = [n for n in f.get("notes") or [] if not (state == "hard" and str(n).startswith("Hard out-of-domain"))]
        if notes:
            with st.expander("Notes from the model"):
                for n in notes:
                    st.markdown(f"- {n}")


# kept for callers of the previous name
render = prediction_card
