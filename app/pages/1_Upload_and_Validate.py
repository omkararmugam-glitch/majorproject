import dataclasses
import json

import altair as alt
import streamlit as st

from app.components import pipeline as P
from app.components.report_tables import render_cleaning_report
from src.config import CFG
from src.utils.io import _default as json_default

st.caption("Upload a dataset, or use the bundled 2010 dataset. Every file passes a three-tier gate before "
           "anything downstream runs: schema, then site, then the full pipeline.")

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
        if st.button("Validate this file", icon=":material/fact_check:"):
            try:
                raw = P.read_upload(data, up.name, sheet)
            except Exception as exc:
                st.error(f"Could not read the file: {exc}", icon=":material/error:")
            else:
                P.load_dataset(raw, f"{up.name}" + (f" [{sheet}]" if sheet else ""))
    if use_bundled:
        P.load_dataset(P.bundled_raw(), f"{CFG.RAW_PATH.name} [{CFG.SHEET_NAME}]")

ds = P.current()
if ds is None:
    st.info("Load a dataset to begin.", icon=":material/upload_file:")
    st.stop()

gate = ds["gate"]
tier = gate["tier"]

# --------------------------------------------------------------------------- gate verdict
st.subheader(f"Gate result — {ds['name']}")
steps = st.columns(3)
schema_ok = tier != P.SCHEMA_INVALID
with steps[0]:
    st.metric("1 · Schema", "valid" if schema_ok else "invalid", border=True,
              help="Columns, dtypes and timestamps match the expected schema.")
with steps[1]:
    st.metric("2 · Site", "—" if not schema_ok else ("same site" if tier == P.SAME_SITE else "different site"),
              border=True, help="Module identifier and monthly irradiance profile compared with the training data.")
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
        with st.expander("Expected schema"):
            st.dataframe(P.expected_schema_table(ds["raw"]), hide_index=True)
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
                cap = f3.number_input("Rated capacity (W)", min_value=1.0, value=205.0, step=5.0)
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
                                                               "name": name or sid, "source_file": ds["name"]})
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
    st.success("**Same site — full pipeline enabled.** The module identifier matches the trained module and the "
               f"monthly irradiance profile correlates at r = {gate['corr']:.3f} "
               f"(threshold {P.SITE_GT_PROFILE_MIN_CORR:.2f}).", icon=":material/check_circle:")

with st.expander("Site check details", icon=":material/location_on:"):
    corr_txt = "n/a" if gate["corr"] is None else f"{gate['corr']:.3f}"
    st.markdown(f"Module identifier(s) in file: `{', '.join(gate['modules'])}` · trained module: "
                f"`{gate['trained_module']}` · overlapping months: {gate['n_common_months']} · "
                f"profile correlation: {corr_txt}")
    prof = gate["profile"].melt("month", var_name="dataset", value_name="mean Gt (W/m²)")
    if not prof.empty:
        st.altair_chart(alt.Chart(prof).mark_line(point=True, strokeWidth=2).encode(
            x=alt.X("month:O", title="Month"), y=alt.Y("mean Gt (W/m²):Q"),
            color=alt.Color("dataset:N", title=None), tooltip=["month", "dataset", "mean Gt (W/m²):Q"]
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
