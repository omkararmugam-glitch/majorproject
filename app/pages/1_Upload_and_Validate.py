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
    st.warning("**Different site — prediction is disabled.** Cleaning and EDA ran, but the models are trained on "
               "one module at one location, and predictions elsewhere would not be valid.\n\n"
               + "\n".join(f"- {r}" for r in gate["reasons"]), icon=":material/location_off:")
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
