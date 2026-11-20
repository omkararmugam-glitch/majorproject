import dataclasses
import json

import altair as alt
import streamlit as st

from app.components import pipeline as P
from app.components.report_tables import render_cleaning_report
import pandas as pd

from src.config import CFG
from src.schema import ColumnMapping
from src.utils.io import _default as json_default

st.caption("Upload a dataset, or use the bundled 2010 dataset. An upload first gets a PROPOSED column mapping "
           "(you confirm it), then passes a three-tier gate: schema, then site, then the full pipeline.")

# --------------------------------------------------------------------------- source
with st.container(border=True):
    c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
    with c1:
        up = st.file_uploader("Upload .xlsx or .csv", type=["xlsx", "csv"])
    with c2:
        use_bundled = st.button("Use the bundled 2010 dataset", icon=":material/dataset:", type="primary")

    if up is not None:
        data = up.getvalue()
        sheet = None
        if up.name.lower().endswith(".xlsx"):
            sheets = P.excel_sheets(data)
            sheet = st.selectbox("Sheet", sheets,
                                 index=sheets.index(CFG.SHEET_NAME) if CFG.SHEET_NAME in sheets else 0)
        if st.button("Profile this file", icon=":material/fact_check:"):
            try:
                raw = P.read_upload(data, up.name, sheet)
            except Exception as exc:
                st.error(f"Could not read the file: {exc}", icon=":material/error:")
            else:
                P.propose_dataset(raw, f"{up.name}" + (f" [{sheet}]" if sheet else ""))
    if use_bundled:
        P.load_bundled_dataset()

ds = P.current()
if ds is None:
    st.info("Load a dataset to begin.", icon=":material/upload_file:")
    st.stop()


# --------------------------------------------------------------------------- step 0: column mapping
def mapping_step(ds: dict) -> None:
    """Editable proposed mapping, unit confirmations, leakage overrides and the profiler verdict."""
    from src.schema import (CANONICAL, CANONICAL_UNITS, DESCRIPTIONS, REQUIRED, apply_choice_units)
    prof = ds["profile"]
    proposal: ColumnMapping = prof.proposed_mapping()
    raw = ds["raw"]
    cols = [str(c) for c in raw.columns]
    NONE = "(not in file)"

    st.subheader(f"Step 0 · Column mapping — {ds['name']}", anchor=False)
    st.caption(f"{prof.n_rows:,} rows × {prof.n_columns} columns"
               + (f" · {prof.date_range[0]} → {prof.date_range[1]}" if prof.date_range else "")
               + (f" · sampling {prof.sampling.get('dominant_minutes'):g} min" if prof.sampling.get("dominant_minutes") else "")
               + ". The mapping below is a proposal from column names and value ranges. Nothing runs until you confirm it.")

    rows = []
    for c in CANONICAL:
        amb = proposal.ambiguities.get(c)
        ev = proposal.evidence.get(c, {})
        rows.append({"canonical": c, "required": c in REQUIRED, "meaning": DESCRIPTIONS[c],
                     "source column": proposal.columns.get(c, NONE),
                     "proposal": ("AMBIGUOUS — choose: " + " / ".join(amb)) if amb else
                                 (ev.get("reason", "") if c in proposal.columns else "no plausible column found")})
    edited = st.data_editor(
        pd.DataFrame(rows), hide_index=True, key=f"map_editor_{ds['key']}", width="stretch",
        disabled=["canonical", "required", "meaning", "proposal"],
        column_config={"source column": st.column_config.SelectboxColumn(options=[NONE] + cols, required=True),
                       "proposal": st.column_config.TextColumn("why proposed", width="large")})

    # rebuild the mapping from the edited table, recording every decision
    m = ColumnMapping.from_dict(proposal.to_dict())
    for _, r in edited.iterrows():
        canon, chosen = r["canonical"], (None if r["source column"] == NONE else r["source column"])
        if canon in m.ambiguities and chosen is None:
            continue                          # an ambiguity stays open until the user picks a column
        if canon in m.ambiguities or chosen != proposal.columns.get(canon):
            m.resolve(canon, chosen)
            apply_choice_units(m, raw, canon)
    m._refresh_auxiliary(cols)
    dupes = sorted({v for v in m.columns.values() if list(m.columns.values()).count(v) > 1})
    if dupes:
        st.error(f"The same file column is mapped to two slots: {dupes}.", icon=":material/error:")

    if m.rejected:
        with st.expander(f"{len(m.rejected)} name match(es) rejected on implausible values"):
            st.dataframe(pd.DataFrame([{"column": x["column"], "looked like": x["canonical"], "why rejected": x["reason"]}
                                       for x in m.rejected]), hide_index=True)

    # units requiring confirmation
    if m.conversions:
        st.markdown("**Unit conversions — confirm each (a wrong one is a silent 1000× error).**")
    for conv in m.conversions:
        evd = conv["evidence"]
        choice = st.radio(
            f"`{conv['column']}` → {conv['canonical']}: {conv['reason']}",
            [f"Convert {conv['from_unit']} → {conv['to_unit']} ({conv['formula']})",
             f"No: the values are already in {CANONICAL_UNITS[conv['canonical']]}"],
            index=None, key=f"conv_{ds['key']}_{conv['canonical']}_{conv['column']}",
            help=f"observed min {evd.get('min')}, max {evd.get('max')}, mean {evd.get('mean')}")
        if choice is not None and choice.startswith("Convert"):
            conv["confirmed"] = True
        elif choice is not None:
            m.units[conv["canonical"]] = CANONICAL_UNITS[conv["canonical"]]
            m.choices[f"unit:{conv['canonical']}"] = {"chosen": "no conversion", "candidates": [conv["from_unit"]]}
            conv["confirmed"] = "rejected"
    m.conversions = [c for c in m.conversions if c.get("confirmed") != "rejected"]

    # leakage, recomputed for the current choices
    m.leakage = P.live_leakage(ds["key"], P._mapping_key(m), raw, m)
    if m.leakage:
        st.markdown("**Suspected leakage — excluded from features by default.** Tick only if you are sure a column "
                    "is NOT measured with the target; the override is recorded.")
        for col, v in sorted(m.leakage.items()):
            if st.checkbox(f"`{col}` is not leakage — {', '.join(v['rule_names'])}: {v['reason']}",
                           key=f"leak_{ds['key']}_{col}"):
                m.leakage_overrides.append(col)
    else:
        st.caption("No leakage detected among the auxiliary columns.")

    cap = st.number_input("Rated capacity of the plant (W)", min_value=1.0, value=None, step=5.0,
                          key=f"cap_{ds['key']}",
                          help="Sets the physical power bound and the efficiency hard cap used by cleaning "
                               "(they scale from the 2010 module's 205 W). Required.")

    v = prof.verdict
    with st.container(border=True):
        st.markdown("**Profiler verdict** (on the proposal): " + v["summary"])
        st.dataframe(pd.DataFrame([{"capability": k, "usable": "yes" if ok else "no",
                                    "why not": "; ".join(v["reasons"].get(k, []))}
                                   for k, ok in v["usable_for"].items()]), hide_index=True)
        if v.get("reduced_feature_set"):
            r = v["reduced_feature_set"]
            st.caption(f"Reduced feature set: absent inputs {r['absent_optional_inputs'] or 'none'}; excluded as "
                       f"leakage {r['excluded_as_leakage'] or 'none'}. Absent columns are never imputed.")
        if prof.night_rows.get("warning"):
            st.warning(prof.night_rows["warning"], icon=":material/dark_mode:")
        if prof.derived_domain:
            st.caption("Derived domain (what a model trained on this file would have seen): "
                       + ", ".join(f"{k} {d['min']:.4g}–{d['max']:.4g}" for k, d in prof.derived_domain.items()))

    open_items = [x for x in m.blocking_reasons() if x != "mapping not yet confirmed"]
    if dupes:
        open_items.append("duplicate column assignment")
    if cap is None:
        open_items.append("enter the rated capacity")
    for x in open_items:
        st.caption(f"• still open: {x}")
    if st.button("Confirm mapping and run cleaning", type="primary", icon=":material/check:",
                 disabled=bool(open_items)):
        m.confirm()
        ds["mapping"], ds["capacity"] = m, float(cap)
        P.confirm_dataset(ds)
        st.rerun()


if ds["gate"]["tier"] == P.MAPPING_PENDING:
    mapping_step(ds)
    st.stop()

with st.expander("Confirmed column mapping", icon=":material/table_edit:"):
    mp: ColumnMapping = ds["mapping"]
    st.dataframe(pd.DataFrame([{"canonical": c, "source column": s_, "unit in file": mp.units.get(c, "")}
                               for c, s_ in mp.columns.items()]), hide_index=True)
    if mp.conversions:
        st.caption("Unit conversions applied: " + "; ".join(f"{c['column']} {c['from_unit']}→{c['to_unit']}"
                                                         for c in mp.conversions))
    if mp.leakage:
        st.caption("Excluded as leakage: " + ", ".join(mp.excluded_columns)
                   + (f" · overridden (not leakage): {', '.join(mp.leakage_overrides)}" if mp.leakage_overrides else ""))
    st.caption("Reviewed configuration file (bundled dataset)" if ds.get("bundled") else "Confirmed in this session")

gate = ds["gate"]
tier = gate["tier"]

# --------------------------------------------------------------------------- gate verdict
st.subheader(f"Gate result — {ds['name']}")
steps = st.columns(3)
schema_ok = tier != P.SCHEMA_INVALID
with steps[0]:
    st.metric("1 · Schema", "valid" if schema_ok else "invalid", border=True,
              help="Confirmed mapping converts cleanly to the canonical schema; timestamps parse and are unique.")
with steps[1]:
    st.metric("2 · Site", "—" if not schema_ok else ("same site" if tier == P.SAME_SITE else "different site"),
              border=True, help="Shared identifier columns (e.g. module id) and the monthly irradiance profile "
                                "compared with the training data.")
with steps[2]:
    st.metric("3 · Enabled", {P.SCHEMA_INVALID: "nothing", P.DIFFERENT_SITE: "clean + EDA",
                              P.SAME_SITE: "clean + EDA + predict"}[tier], border=True)

if tier == P.SCHEMA_INVALID:
    st.error("**Schema invalid — cleaning, EDA and prediction are all disabled.** "
             + ("Fix the problems below and upload the file again." if ds["schema_failures"] else ""),
             icon=":material/block:")
    if ds["schema_failures"]:
        st.dataframe(ds["schema_failures"], hide_index=True,
                     column_config={"column": "Column", "problem": st.column_config.TextColumn("Why it failed",
                                                                                              width="large")})
    if ds["clean_error"]:
        st.error(f"The schema is valid but cleaning stopped: {ds['clean_error']}", icon=":material/error:")
    st.stop()

if tier == P.DIFFERENT_SITE:
    st.warning("**Different site — the 2010 models will not be used here.** Cleaning and EDA ran, but those "
               "models are trained on one module at one location, so their predictions would not be valid for "
               "this data.\n\n" + "\n".join(f"- {r}" for r in gate["reasons"]), icon=":material/location_off:")
    from src.site_training import history_days, volume_assessment
    vol = volume_assessment(history_days(ds["clean"]))
    lc = vol["learning_curve"]
    with st.container(border=True):
        st.subheader("What you can do instead", anchor=False)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Option 1 · Train a model for this site**")
            st.markdown(f"This file has **{vol['n_days']} days** of usable history.")
            if lc:
                st.markdown(f"Expected accuracy at this volume (2010 learning curve, nearest measured volume "
                            f"*{lc['label']}*): test MAE **{lc['mean']:.2f} W** on average, "
                            f"{lc['min']:.2f}–{lc['max']:.2f} W depending on the starting season. The physics model "
                            f"scored {lc['physics_test_mae']:.2f} W; "
                            + ("this volume **beats it on average**." if lc["beats_physics"] else
                               f"this volume **does not beat it on average** (crossover: {lc['crossover_days']} days)."))
                st.caption("Learning curve measured on the 2010 module; another plant's level will differ.")
            if vol["refusal"]:
                st.error(vol["refusal"], icon=":material/block:")
            elif vol["warning"]:
                st.warning(f"Under {vol['warn_days']} days: accuracy at this volume is measurably worse and may not "
                           "beat the physics model.", icon=":material/warning:")
        with c2:
            st.markdown("**Option 2 · Use the physics model now**")
            st.markdown("PVWatts needs only the plant's specification: rated capacity, tilt and azimuth (plus "
                        "location). No history is used. On the 2010 module it scored "
                        + (f"{lc['physics_test_mae']:.2f} W" if lc else "a validated error") + " on held-out days.")

        if not vol["refusal"]:
            with st.form("train_site_form"):
                st.markdown("**Train a site model** — runs the full pipeline (clean, features, whole-day hold-out, "
                            "cross-validated model comparison, evaluation) on this file. This takes a few minutes.")
                f1, f2, f3 = st.columns(3)
                sid = f1.text_input("Site id", value="", placeholder="plant_a", help="Letters, digits, _ or -")
                name = f2.text_input("Name (optional)")
                cap = f3.number_input("Rated capacity (W)", min_value=1.0, value=float(ds.get("capacity") or 205.0), step=5.0)
                g1, g2, g3, g4 = st.columns(4)
                lat = g1.number_input("Latitude (°)", -90.0, 90.0, float(CFG.SITE_LATITUDE_DEG), 0.25)
                lon = g2.number_input("Longitude (°)", -180.0, 180.0, float(CFG.SITE_LONGITUDE_DEG), 0.25)
                tilt = g3.number_input("Tilt (°)", 0.0, 90.0, float(CFG.ARRAY_TILT_DEG), 1.0)
                az = g4.number_input("Azimuth (°)", 0.0, 360.0, float(CFG.ARRAY_AZIMUTH_DEG), 5.0)
                go_train = st.form_submit_button("Train model for this site", type="primary", icon=":material/model_training:")
            if go_train:
                from src.site_training import InsufficientHistory
                with st.status(f"Training models for '{sid}'…", expanded=True) as status:
                    try:
                        P.train_site(ds["raw"], sid.strip(), {"latitude": lat, "longitude": lon, "tilt": tilt,
                                                               "azimuth": az, "rated_capacity_w": cap,
                                                               "name": name or sid, "source_file": ds["name"]},
                                     mapping=ds["mapping"])
                    except (InsufficientHistory, ValueError) as exc:
                        status.update(label="Training refused", state="error")
                        st.error(str(exc))
                    else:
                        status.update(label=f"Site '{sid}' trained and registered", state="complete")
                        st.rerun()

        with st.form("physics_form"):
            st.markdown("**Use the physics model** — enter the plant's specification; the Predict page then offers "
                        "a physics tab and uses physics for day-ahead at this location.")
            h1, h2, h3 = st.columns(3)
            pcap = h1.number_input("Rated capacity (W)", min_value=1.0, value=205.0, step=5.0, key="ph_cap")
            ptilt = h2.number_input("Tilt (°)", 0.0, 90.0, float(CFG.ARRAY_TILT_DEG), 1.0, key="ph_tilt")
            paz = h3.number_input("Azimuth (°)", 0.0, 360.0, float(CFG.ARRAY_AZIMUTH_DEG), 5.0, key="ph_az")
            i1, i2 = st.columns(2)
            plat = i1.number_input("Latitude (°)", -90.0, 90.0, float(CFG.SITE_LATITUDE_DEG), 0.25, key="ph_lat")
            plon = i2.number_input("Longitude (°)", -180.0, 180.0, float(CFG.SITE_LONGITUDE_DEG), 0.25, key="ph_lon")
            if st.form_submit_button("Use the physics model", icon=":material/calculate:"):
                st.session_state[P.PHYSICS_KEY] = {"rated_capacity_w": pcap, "tilt": ptilt, "azimuth": paz,
                                                   "latitude": plat, "longitude": plon}
        if st.session_state.get(P.PHYSICS_KEY):
            st.success("Physics model configured. Open **Predict** to use it.", icon=":material/check_circle:")
            st.page_link("pages/3_Predict.py", label="Go to predict", icon=":material/arrow_forward:")

    last = st.session_state.get("last_training")
    if last:
        with st.container(border=True):
            st.success(f"Site **{last['site_id']}** is registered and selected in the sidebar. Predictions now state "
                       "they use this site's model.", icon=":material/check_circle:")
            if last.get("warning"):
                st.warning(last["warning"], icon=":material/warning:")
            st.dataframe([{"model": k, "algorithm": v["selected"], "CV MAE (W)": round(v["cv_mae"], 2),
                           "test MAE (W)": round(v["test_mae"], 2), "held-out days": v["n_test_days"]}
                          for k, v in last["models"].items()], hide_index=True)
            st.caption("Test MAE is measured on this site's own held-out days. With little history it covers "
                       "few days and only the seasons seen, so it is optimistic for the rest of the year.")
else:
    st.success("**Same site — full pipeline enabled.** The identifier columns match the trained file and the "
               f"monthly irradiance profile correlates at r = {gate['corr']:.3f} "
               f"(threshold {P.SITE_GT_PROFILE_MIN_CORR:.2f}).", icon=":material/check_circle:")

with st.expander("Site check details", icon=":material/location_on:"):
    corr_txt = "n/a" if gate["corr"] is None else f"{gate['corr']:.3f}"
    st.markdown(f"Shared identifiers: `{gate['identifiers'] or 'none'}` · trained file: "
                f"`{gate['trained_identifiers']}` · overlapping months: {gate['n_common_months']} · "
                f"profile correlation: {corr_txt}")
    prof = gate["profile"].melt("month", var_name="dataset", value_name="mean irradiance (W/m²)")
    if not prof.empty:
        st.altair_chart(alt.Chart(prof).mark_line(point=True, strokeWidth=2).encode(
            x=alt.X("month:O", title="Month"), y=alt.Y("mean irradiance (W/m²):Q"),
            color=alt.Color("dataset:N", title=None), tooltip=["month", "dataset", "mean irradiance (W/m²):Q"]
        ).properties(height=220))

# --------------------------------------------------------------------------- cleaning report
st.header("Cleaning report", anchor=False)
report = ds["report"]
render_cleaning_report(report)

st.subheader("Downloads")
with st.container(horizontal=True):
    st.download_button("cleaning_report.json",
                       json.dumps(dataclasses.asdict(report), indent=2, default=json_default),
                       file_name="cleaning_report.json", mime="application/json", icon=":material/download:",
                       on_click="ignore")
    st.download_button("Cleaned dataset (.csv)", ds["clean"].to_csv(index=False).encode("utf-8"),
                       file_name="clean_dataset.csv", mime="text/csv", icon=":material/download:",
                       on_click="ignore")
