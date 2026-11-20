"""Reads persisted Part A outputs only (markdown reports, model sidecars, figures). Recomputes nothing."""
import pandas as pd
import streamlit as st

from app.components import pipeline as P
from src.clean import derived_domain_from_report as _ddr
from src.config import CFG
from src.predict import forecast_model, timed_conditional_model
from src.utils.io import load_json as _lj

_FLOOR = _ddr(_lj(CFG.CLEANING_REPORT_JSON)).get("irradiance", {}).get("min", float("nan"))  # derived (2010 site)

ART = CFG.MODELS_DIR.parent
COMPARISON = P.read_md(CFG.MODEL_COMPARISON_MD)
EXTENSION = P.read_md(ART / "dayahead_extension.md")
SITE = P.read_md(ART / "site_inference.md")

if not COMPARISON:
    st.error("artifacts/model_comparison.md is missing. Run `python scripts/run_pipeline.py all` first.")
    st.stop()

st.caption("Everything on this page is read from the artifacts the pipeline wrote (`artifacts/model_comparison.md`, "
           "`dayahead_extension.md`, `site_inference.md`, the model metadata sidecars). Nothing is recomputed, so it "
           "cannot drift from what was actually run.")

cmp_sections = P.md_sections(COMPARISON)
ext_sections = P.md_sections(EXTENSION)


def subsection(body: str, startswith: str) -> str:
    subs = P.md_sections(body, level=3)
    return next((v for k, v in subs.items() if k.startswith(startswith)), "")


def head_of(body: str) -> str:
    return P.md_sections(body, level=3)["_preamble"]


def filter_table(md: str, prefix: str) -> str:
    """Keep the table header plus the rows whose first cell starts with ``prefix``."""
    out, header_seen = [], 0
    for ln in md.splitlines():
        if ln.startswith("|"):
            header_seen += 1
            if header_seen <= 2 or ln.split("|")[1].strip().startswith(prefix):
                out.append(ln)
        elif not out:
            out.append(ln)
    return "\n".join(out)


# --------------------------------------------------------------------------- active models (sidecars)
st.subheader("Models in use", anchor=False)
active = [("Conditional, no timestamp", "conditional_env"),
          ("Conditional, with timestamp", timed_conditional_model())]
active += [(f"Forecast {h} min", forecast_model(h)) for h in CFG.FORECAST_HORIZONS]
rows = []
for label, name in active:
    m = P.model_metadata(name)
    conf = m.get("conformal", {})
    rows.append({"task": label, "artifact": name, "algorithm": m["model_name"], "feature set": m["feature_set"],
                 "CV scheme": m.get("cv_scheme", "expanding_window").replace("_", " "),
                 "CV MAE (W)": m["cv_mae_mean"], "test MAE (W)": m["test_metrics"]["mae"],
                 "test R²": m["test_metrics"]["r2"],
                 "90 % interval coverage": conf.get("test_coverage"), "target": 1 - conf.get("alpha", 0.1)})
st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
    "CV MAE (W)": st.column_config.NumberColumn(format="%.2f"),
    "test MAE (W)": st.column_config.NumberColumn(format="%.2f"),
    "test R²": st.column_config.NumberColumn(format="%.3f"),
    "90 % interval coverage": st.column_config.ProgressColumn(format="%.3f", min_value=0.0, max_value=1.0),
    "target": st.column_config.NumberColumn(format="%.2f"),
})

LEARNING = P.read_md(ART / "learning_curve.md")

tabs = st.tabs(["Model comparison", "Stratified metrics", "Prediction intervals", "Tier 1 / 2 / 3",
                "Site inference", "Physics and learning curve", "Validity and limitations"])

# --------------------------------------------------------------------------- comparison
with tabs[0]:
    headline = next((k for k in cmp_sections if k.startswith("Task B summary")), None)
    if headline:
        st.markdown(f"#### {headline}")
        st.markdown(cmp_sections[headline])
    solar = next((k for k in ext_sections if k.startswith("Task 2b")), None)
    if solar:
        with st.expander("Forecasters in use: clear-sky-index variants and the promotion gate", expanded=True):
            st.markdown(ext_sections[solar])
    task_keys = [k for k in cmp_sections if k.startswith("Task A") or k.startswith("Task B — forecast")]
    sel = st.selectbox("Full comparison table", task_keys, key="pm_task")
    st.markdown(head_of(cmp_sections[sel]))
    skill = subsection(cmp_sections[sel], "Skill against")
    if skill:
        st.markdown("##### Skill against the best simple baseline")
        st.markdown(skill)

# --------------------------------------------------------------------------- stratified
with tabs[1]:
    c1, c2 = st.columns([3, 2])
    sel = c1.selectbox("Task", task_keys, key="pm_strat_task")
    group = c2.segmented_control("Stratum", ["gt:", "month:", "tod:", "ramp:", "temp:"], default="gt:",
                                 required=True, key="pm_strat_group",
                                 format_func={"gt:": "Irradiance band", "month:": "Month", "tod:": "Time of day",
                                              "ramp:": "Ramping vs stable", "temp:": "Module temp"}.get)
    body = subsection(cmp_sections[sel], "Stratified test MAE")
    if body:
        intro, _, table = body.partition("\n|")
        st.caption(intro.strip())
        st.markdown(filter_table("|" + table, group))
        st.caption("Forecast tables include the three simple baselines (persistence, clear-sky-index persistence, "
                   "climatology) beside the fitted models.")
    else:
        st.info("No stratified table recorded for this task.")

# --------------------------------------------------------------------------- intervals
with tabs[2]:
    st.markdown("Split-conformal 90 % intervals: empirical coverage on the held-out test days against the 0.90 "
                "target (also in the coverage column of *Models in use* above).")
    for k in task_keys:
        iv = next(((h, v) for h, v in P.md_sections(cmp_sections[k], 3).items() if h.startswith("Prediction interval")),
                  None)
        if iv:
            with st.container(border=True):
                st.markdown(f"**{k}** — {iv[0]}")
                st.markdown(iv[1])

# --------------------------------------------------------------------------- tiers
with tabs[3]:
    st.markdown(ext_sections.get("_preamble", "").replace("# Part A extension — day-ahead forecasting (Checkpoint 5)", ""))
    t4 = next((v for k, v in ext_sections.items() if k.startswith("Task 4")), "")
    if t4:
        st.markdown(head_of(t4))
        for start in ("3.", "5.", "6."):
            subs = {k: v for k, v in P.md_sections(t4, 3).items() if k.startswith(start)}
            for h, v in subs.items():
                with st.expander(h, expanded=start == "3."):
                    st.markdown(v)
    else:
        st.info("dayahead_extension.md has no Tier 2 section.")

# --------------------------------------------------------------------------- site
with tabs[4]:
    st.warning("**Inferred from the data, not supplied.** The dataset records no coordinates; these come from "
               "fitting modelled clear-sky irradiance to the clear-day envelope of measured Gt, then ERA5 weather "
               "agreement.", icon=":material/travel_explore:")
    with st.container(horizontal=True):
        st.metric("Latitude", f"{CFG.SITE_LATITUDE_DEG}° N", border=True)
        st.metric("Longitude", f"{CFG.SITE_LONGITUDE_DEG}° E", border=True)
        st.metric("Tilt", f"{CFG.ARRAY_TILT_DEG:.0f}°", border=True)
        st.metric("Azimuth", f"{CFG.ARRAY_AZIMUTH_DEG:.0f}° (south)", border=True)
        st.metric("Clock", f"UTC+{CFG.SITE_UTC_OFFSET_HOURS:g}", border=True)
    site_sections = P.md_sections(SITE)
    if "Result" in site_sections:
        st.markdown(site_sections["Result"])
    env = CFG.FIGURES_DIR / "site_envelope.png"
    if env.exists():
        st.image(str(env), caption="Clear-day envelope of measured Gt against the modelled clear-sky curve at the "
                                   "inferred site and tilt.")
    with st.expander("Full site inference report"):
        st.markdown(SITE.replace("# Site and array inference (Task 1)", ""))

# --------------------------------------------------------------------------- physics + learning curve
with tabs[5]:
    phys = next((v for k, v in cmp_sections.items() if k.startswith("Physics baseline")), "")
    base_tbl = next((v for k, v in cmp_sections.items() if k.startswith("Baselines at a glance")), "")
    if phys:
        st.markdown("#### Physics baseline — PVWatts, zero training data")
        st.markdown(head_of(phys))
        with st.expander("Stratified test MAE — physics"):
            st.markdown(subsection(phys, "Stratified test MAE"))
    if base_tbl:
        st.markdown("#### Baselines at a glance")
        st.markdown(base_tbl)
    if LEARNING:
        st.markdown("#### Learning curve — how much history does a new plant need?")
        lc_fig = CFG.FIGURES_DIR / "learning_curve.png"
        if lc_fig.exists():
            st.image(str(lc_fig))
        st.markdown(LEARNING.split("\n", 1)[1].replace("![learning curve](figures/learning_curve.png)", ""))
    if not (phys or LEARNING):
        st.info("Run `python scripts/run_pipeline.py physics` and `learning-curve` to populate this tab.")

# --------------------------------------------------------------------------- limitations
with tabs[6]:
    lookback = P.model_metadata(forecast_model(CFG.FORECAST_HORIZONS[0])).get("max_lookback_minutes", 50)
    st.markdown(f"""
- **Irradiance ≥ {_FLOOR:.0f} W/m² only.** The source file contains no samples below this, so the models have no
  validity there: such inputs are rejected with no number, and daily energy totals exclude those hours (true energy
  is higher).
- **One module at one site.** Everything was trained on a single HIT module at one location in one year. Another
  site or module is outside what was measured; the upload gate disables prediction for it.
- **Forecasting needs {lookback} minutes of prior clean data.** Without a complete, unflagged window the trained
  forecaster is not applied and plain persistence is returned, marked as a fallback.
- **The final *h* minutes of each day cannot be forecast.** The target would fall in the late-afternoon decline
  below {_FLOOR:.0f} W/m², which the data never contains; absolute forecast errors are optimistic for the
  same reason (censoring).
- **Day-ahead accuracy is unvalidated.** It cannot be measured on 2010 data. Tier 2 (the model on ERA5 reanalysis
  weather) is its lower bound, and day-ahead error figures are always marked extrapolated.
- **Physics model and new sites.** The physics model's error was measured on the 2010 module with an *assumed*
  205 W capacity; elsewhere its error figures are borrowed and marked extrapolated. A site model trained on
  little history covers only the seasons it has seen (see the learning curve).
""")
