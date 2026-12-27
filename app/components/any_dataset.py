"""Diverse solar plant datasets (with documented limits), on the existing pages: the detected tier and why, the mapping with its confidence, the questions the
system is not confident about, the downloads (cleaned data and cleaning log), and the site's tier badge and state.

No new page and no navigation entry: Data draws ``upload_panel`` beside its "How this was derived" fold, Sites draws
``site_badge``. Everything shown is read from the ingestion state or the site's own record (src.ingestion.tiers,
src.ingestion.metadata, src.ingestion.validation); nothing is computed for display only.
"""
from __future__ import annotations

import json
from typing import Optional

import pandas as pd
import streamlit as st

from app.components import fmt, ui

DECISION_TONE = {"available": "ok", "refused": "refused", "not available": "caution"}


def _records(ds: dict, *, include_metadata=True):
    """(tier record, metadata record) for the bundle's ingestion state; (None, None) when there is no table yet."""
    from src.ingestion import metadata as MD
    from src.ingestion.tiers import classify
    state = ds.get("ingest")
    if not state or state.get("mapping") is None:
        return None, None
    r = state.get("result") or {}
    m = state["mapping"]
    if r.get("status") == "refused" or "power" not in m.columns or "timestamp" not in m.columns:
        return None, None
    meta = None
    sid = ((ds.get("steps") or {}).get("register") or {}).get("site_id")
    if sid:
        from src.registry import site_metadata
        try:
            meta = site_metadata(sid)
        except KeyError:
            meta = None
    if meta and meta.get("tier_record"):
        from src.ingestion.tiers import TierRecord
        tr = meta["tier_record"]
        tier = TierRecord(**{k: tr[k] for k in ("tier", "label", "measured", "why", "next_tier", "next_needs",
                                                "capabilities", "t3_check")})
    else:
        tier = classify(m.columns, dropped=tuple(getattr(state.get("intake"), "dropped_features", []) or []))
    return tier, MD.infer(state, ds.get("table_choice")) if include_metadata else None


def tier_badge(tier: str, label: str) -> str:
    return f"**Tier {tier}** · {label}"


def why_panel(ds: dict) -> None:
    """"Why this tier / why refused": the one place that says what the file supports and what it does not."""
    state = ds.get("ingest") or {}
    r = state.get("result") or {}
    with st.expander("Why this tier / why refused", expanded=False):
        if r.get("status") == "refused":
            x = r.get("refusal") or {}
            ui.notice(f"{x.get('rule')}: {x.get('detail', '')}", "refused", "refused", "Refused")
            st.markdown("Nothing was registered or trained. A refusal names the measurement that is missing or "
                        "unusable; a file with a timestamp and power but no irradiance is NOT refused: it is accepted "
                        "at tier T0 (baselines only).")
            return
        tier, _ = _records(ds, include_metadata=False)
        if tier is None:
            st.markdown("Not decided yet: the file has not been read and mapped.")
            return
        st.markdown(tier_badge(tier.tier, tier.label) + f". {tier.why[:1].upper() + tier.why[1:]}.")
        if tier.next_tier:
            st.markdown(f"To reach **{tier.next_tier}** the file (or site) would need {tier.next_needs}.")
        rows = [{"output": (c["label"] if isinstance(c, dict) else c.label),
                 "decision": (c["decision"] if isinstance(c, dict) else c.decision),
                 "why": (c["reason"] if isinstance(c, dict) else c.reason)} for c in tier.capabilities]
        ui.data_table(pd.DataFrame(rows), wide=["why"])
        st.caption("A refused output is never computed and never shown as a number on any page.")


def mapping_confidence(ds: dict) -> None:
    """Each mapped column with its physics score, and whether the system is confident (CONFIG MAPPING_CONFIDENT_SCORE)
    or asks."""
    _, md = _records(ds)
    if md is None or not md.columns:
        return
    from src.config import CFG
    st.markdown(f"**Mapping confidence** (confident at a physics score of at least {CFG.MAPPING_CONFIDENT_SCORE} and no "
                "tie)")
    ui.data_table(pd.DataFrame([{"field": c["canonical"], "column": c["column"],
                                 "score": "not scored" if c["score"] is None else f"{c['score']:.2f}",
                                 "confident": "yes" if c["confident"] else "asks",
                                 "question": c["question"]} for c in md.columns]), wide=["question"])


def metadata_panel(ds: dict) -> None:
    """The inferred metadata, each item with its confidence; the questions only for what it is not confident about."""
    _, md = _records(ds)
    if md is None:
        return
    st.markdown("**Metadata inferred from the file**")
    ui.data_table(pd.DataFrame([{"item": i.item, "value": json.dumps(i.value, default=str) if isinstance(i.value, dict)
                                 else ("none" if i.value is None else str(i.value)), "confidence": i.confidence,
                                 "source": i.source, "evidence": i.evidence} for i in md.items]), wide=["evidence"])
    qs = [q.question if hasattr(q, "question") else q.get("question") for q in md.questions]
    qs = [q for q in qs if q]
    if qs:
        st.markdown("**Asked of you** (only the items the system is not confident about): "
                    + " ".join(f"{k + 1}. {q}" for k, q in enumerate(qs)).replace("$", "\\$"))


def answers_form(sid: str) -> None:
    """Answer the questions for a REGISTERED site: coordinates and capacity, through the one edit path (recorded as
    edited). Coordinates are asked once and never defaulted to any site."""
    if not sid:
        return
    from src.registry import site_metadata
    from src.site_state import has_geographic_coordinates
    meta = site_metadata(sid)
    need_coords = not has_geographic_coordinates(meta)
    cap_prov = ((meta.get("field_provenance") or {}).get("rated_capacity_w") or {}).get("source")
    need_cap = cap_prov != "edited"
    if not (need_coords or need_cap):
        return
    with st.form(f"answers_{sid}"):
        st.markdown("**Answer to confirm** (nothing is assumed meanwhile)")
        lat = lon = cap = None
        if need_coords:
            c1, c2 = st.columns(2)
            lat = c1.text_input("Latitude (°)", key=f"ans_lat_{sid}")
            lon = c2.text_input("Longitude (°, east positive)", key=f"ans_lon_{sid}")
        if need_cap:
            prop = meta.get("rated_capacity_w") or meta.get("capacity_proposal_w")
            cap = st.text_input("Rated capacity (W)" + (f": proposed {prop:,.0f} W from the data" if prop else ""),
                                key=f"ans_cap_{sid}")
        if st.form_submit_button("Save answers"):
            ans, bad = {}, []
            for k, v, lo, hi in (("latitude", lat, -90, 90), ("longitude", lon, -180, 180), ("rated_capacity_w", cap,
                                                                                            1, 1e10)):
                if v:
                    try:
                        x = float(v)
                        if not lo <= x <= hi:
                            raise ValueError
                        ans[k] = x
                    except ValueError:
                        bad.append(k)
            if bad:
                ui.notice("Not a valid number in range: " + ", ".join(bad) + ". Nothing was saved.", "refused",
                          "refused")
            elif ans:
                from src.ingestion.pipeline import apply_answers
                apply_answers(sid, ans)
                ui.notice("Saved and recorded as edited by you: " + ", ".join(ans) + ".", "ok", "ok")


def downloads(ds: dict) -> None:
    """The cleaned data (every row kept, with its quality flag) and the cleaning log (the decision trace)."""
    state = ds.get("ingest") or {}
    clean, r = state.get("clean"), state.get("result")
    if clean is None or not r:
        return
    c1, c2 = st.columns(2)
    c1.download_button("Cleaned data (CSV, every row with its flag)", clean.to_csv(index=False).encode(),
                       file_name=f"{ds.get('name', 'upload')}_cleaned.csv", mime="text/csv",
                       key=f"dl_clean_{ds.get('key')}")
    c2.download_button("Cleaning log (JSON decision trace)", json.dumps(r, indent=2, default=str).encode(),
                       file_name=f"{ds.get('name', 'upload')}_cleaning_log.json", mime="application/json",
                       key=f"dl_log_{ds.get('key')}")


def quality_score(ds: dict) -> Optional[dict]:
    """The share of daylight rows usable for training, with its n (from the cleaning report: no other formula)."""
    state = ds.get("ingest") or {}
    rep = state.get("report")
    day = state.get("daylight")
    if rep is None or day is None:
        return None
    n_day = int(pd.Series(day).sum())
    if not n_day:
        return None
    return {"score": rep.rows_trainable / n_day, "trainable": int(rep.rows_trainable), "daylight": n_day}


def upload_panel(ds: dict, *, summary_only=False) -> None:
    """Show the tier and quality, with optional explanations. Inside the fold (``inside_fold``): the
    mapping confidence, metadata and downloads."""
    tier, _ = _records(ds, include_metadata=False)
    q = quality_score(ds)
    result = (ds.get("ingest") or {}).get("result") or {}
    signs = result.get("power_signs") or {}
    if signs.get("negative", 0):
        st.warning(f"{fmt.count(signs['negative'])} of {fmt.count(signs['observed'])} power readings "
                   "were negative before cleaning. Check the meter sign convention and whether the column "
                   "measures net export or generation. Nighttime consumption can also cause negative readings. "
                   "These values alone cannot confirm an outage.")
    if tier is not None:
        tiles = [ui.metric_tile("Tier", tier.tier, tier.label)]
        if q:
            tiles.append(ui.metric_tile("Quality", f"{q['score']:.0%}", f"{fmt.count(q['trainable'])} of "
                                        f"{fmt.count(q['daylight'])} daylight rows usable for training"))
        refused = [c for c in tier.capabilities if (c["decision"] if isinstance(c, dict) else c.decision) == "refused"]
        tiles.append(ui.metric_tile("Refused outputs", fmt.count(len(refused)), "See details" if refused else "All available",
                                    tone="refused" if refused else "ok"))
        ui.tiles(tiles)
    if summary_only:
        return
    why_panel(ds)
    setup_panel(ds)


def setup_panel(ds):
    _t3_consent(ds)
    answers_form(((ds.get("steps") or {}).get("register") or {}).get("site_id"))
    from app.components.privacy import settings_box
    settings_box()


def _t3_consent(ds: dict) -> None:
    """The site's T3 check was held back by the coordinate-sharing setting: the notice, and on 'allow' the check runs
    again (the request goes out only then)."""
    sid = ((ds.get("steps") or {}).get("register") or {}).get("site_id")
    if not sid:
        return
    from src.registry import site_metadata
    try:
        probe = site_metadata(sid).get("t3_probe") or {}
    except KeyError:
        return
    if not probe.get("needs_consent"):
        return

    def again():
        from src.ingestion.pipeline import classify_site
        state = ds["ingest"]
        trained = None if state.get("power_only") else bool(((ds.get("steps") or {}).get("train") or {}).get("summary"))
        classify_site(sid, state, trained=trained)
    from app.components.privacy import consent_box
    consent_box(probe["needs_consent"], f"t3_{sid}", on_allow=again)


def inside_fold(ds: dict) -> None:
    mapping_confidence(ds)
    metadata_panel(ds)
    downloads(ds)


# --------------------------------------------------------------------------- Sites
def site_badge(site_id: str) -> None:
    """The site's tier, its own state and the evidence behind it, and the forecasts its tier permits."""
    from src.registry import site_metadata
    from src.site_state import site_state
    try:
        meta = site_metadata(site_id)
    except KeyError:
        return
    tr = meta.get("tier_record") or {}
    state = site_state(site_id)
    ev = meta.get("validation") or {}
    caps = {c["output"]: c for c in tr.get("capabilities", [])}
    horizons = []
    if tr:
        if caps.get("baselines", {}).get("decision") == "available":
            horizons.append("next interval and same time tomorrow (baselines)")
        if caps.get("own_model", {}).get("decision") == "available":
            horizons.append("the model's expectation for measured weather")
        if caps.get("day_ahead", {}).get("decision") == "available":
            horizons.append("day-ahead from forecast weather")
    tiles = [ui.metric_tile("Tier", tr.get("tier", "not classified"), tr.get("label", "registered before tiers")),
             ui.metric_tile("State", state, "on this site's own held-out days")]
    if ev.get("n_rows"):
        tiles.append(ui.metric_tile("Held-out evidence", f"{fmt.count(ev.get('n_days'))} days",
                                    f"{fmt.count(ev.get('n_rows'))} paired rows"))
    ui.tiles(tiles)
    if ev.get("n_rows") is not None and ev.get("n_days") is not None and state != "VALIDATED":
        from src.config import CFG
        rows = max(0, CFG.VALIDATION_MIN_HELDOUT_ROWS - ev["n_rows"])
        days = max(0, CFG.VALIDATION_MIN_HELDOUT_DAYS - ev["n_days"])
        if rows or days:
            missing = ([f"{rows} more paired held-out rows"] if rows else []) + (
                [f"{days} more held-out days"] if days else [])
            st.caption("Validation needs " + " and ".join(missing) + ". Upload a longer record with matching "
                       "power and weather. Baseline comparisons must also pass.")
    if horizons:
        st.caption("Forecasts this tier permits: " + "; ".join(horizons) + ".")
    if ev.get("comparators"):
        rows = [{"comparator": k.replace("expected_w", "own model").replace("_", " "),
                 "MAE (W)": f"{v['mae_w']:.3g}", "n rows": v.get("n_rows"),
                 "95 % interval": "not computed" if not v.get("mae_ci_w") or v["mae_ci_w"][0] is None else
                 f"[{v['mae_ci_w'][0]:.3g}, {v['mae_ci_w'][1]:.3g}]"} for k, v in ev["comparators"].items()]
        with st.expander("Accuracy on this site's own held-out days", expanded=False):
            ui.data_table(pd.DataFrame(rows))
            if ev.get("failed"):
                st.markdown("Not VALIDATED because: " + "; ".join(ev["failed"]))
            st.caption(ev.get("rule", ""))
