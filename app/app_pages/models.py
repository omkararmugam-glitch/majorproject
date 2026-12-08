"""MODELS: the selected site's PV performance model. What would this module produce under these conditions?
Metrics, baselines, the validity domain, and the condition inputs with the three domain states (in domain, soft out of
domain, hard out of domain). Read from artifacts/sites/<site>/; nothing is recomputed. PV power forecasts (a site and a
target time) are on Sites, never here."""
import pandas as pd
import streamlit as st

from app.components import artifacts, states, tools, ui
from app.components import pipeline as P
from src.predict import timed_conditional_model

PERFORMANCE = (("performance model, no timestamp", "conditional_env"),
               ("performance model, with timestamp", None))          # None: timed_conditional_model()


def sections(md: str, level: int = 2) -> dict:
    return P.md_sections(md, level)


def sub(body: str, startswith: str) -> str:
    return next((v for k, v in sections(body, 3).items() if k.startswith(startswith)), "")


def metrics(sid: str) -> bool:
    rows = []
    for label, name in PERFORMANCE:
        name = name or timed_conditional_model()
        try:
            m = P.model_metadata(name, sid)
        except Exception:  # noqa: BLE001  (this site has no such model)
            continue
        cov = (m.get("conformal") or {}).get("test_coverage") or {}
        rows.append({"model": label, "artifact": name, "algorithm": m["model_name"], "version": m.get("model_version"),
                     "CV MAE (W)": m["cv_mae_mean"], "test MAE (W)": (m.get("test_metrics") or {}).get("mae"),
                     "test R²": (m.get("test_metrics") or {}).get("r2"), "90 % interval coverage": cov.get("coverage"),
                     "interval width (W)": cov.get("mean_width")})
    if not rows:
        ui.empty_state(f"No performance model for {sid}", f"{artifacts.rel(artifacts.site_dir(sid))}/ holds no "
                       "trained performance model.", "on Data, upload this site's measured data and run the chain "
                       "to 6. Train.")
        st.page_link(states.DATA_PAGE, label="Go to Data")
        return False
    ui.data_table(pd.DataFrame(rows), formats={"CV MAE (W)": "mae", "test MAE (W)": "mae", "test R²": "ratio",
                                               "90 % interval coverage": "ratio", "interval width (W)": "power"})
    return True


def reports(sid: str) -> None:
    path = artifacts.site_file("model_comparison.md", sid)
    cmp_md = artifacts.read_md(path)
    if not cmp_md:
        ui.empty_state(f"No model comparison for {sid}", f"{artifacts.rel(path)} has not been written.",
                       "train this site's models on Data (6. Train).")
        return
    cmp_s = sections(cmp_md)
    tasks = [k for k in cmp_s if k.startswith("Task A")]
    view = st.segmented_control("Report", ["Comparison", "Baselines", "Stratified", "Interval coverage"],
                                default="Comparison", required=True, key="models_view", label_visibility="collapsed")
    if view == "Comparison":
        sel = st.selectbox("Feature set", tasks, key="pm_task")
        ui.markdown_with_tables(sections(cmp_s[sel], 3)["_preamble"])
    elif view == "Baselines":
        base = next((v for k, v in cmp_s.items() if k.startswith("Baselines at a glance")), "")
        phys = next((v for k, v in cmp_s.items() if k.startswith("Physics baseline")), "")
        if base:
            ui.markdown_with_tables(P.filter_rows(base, lambda c: len(c) > 2 and c[2] == "conditional"))
        if phys:
            st.markdown("**Physics baseline: PVWatts, zero training data**")
            ui.markdown_with_tables(sections(phys, 3)["_preamble"])
        if not (base or phys):
            ui.empty_state(f"No baseline for {sid}", "The physics baseline needs a physics validation run on this "
                           "site's own test rows, and none was written.", "compare against the zoo's simple models "
                           "under Comparison.")
    elif view == "Stratified":
        c1, c2 = st.columns([3, 2])
        sel = c1.selectbox("Feature set", tasks, key="pm_strat_task")
        group = c2.segmented_control("Stratum", ["gt:", "month:", "tod:", "ramp:", "temp:"], default="gt:",
                                     required=True, key="pm_strat_group",
                                     format_func={"gt:": "Irradiance", "month:": "Month", "tod:": "Time of day",
                                                  "ramp:": "Ramping", "temp:": "Module temp"}.get)
        body = sub(cmp_s[sel], "Stratified test MAE")
        if body:
            _, _, table = body.partition("\n|")
            ui.markdown_with_tables(P.filter_rows("|" + table, lambda c: c[0].startswith(group)))
        else:
            ui.empty_state("No stratified table", f"{sel} has no stratified table in the report.",
                           "choose another feature set.")
    else:
        for k in tasks:
            iv = next(((h, v) for h, v in sections(cmp_s[k], 3).items() if h.startswith("Prediction interval")), None)
            if iv:
                st.markdown(f"**{k}**: {iv[0]}")
                ui.markdown_with_tables(iv[1])


def validity(sid: str) -> None:
    try:
        meta = P.model_metadata("conditional_env", sid)
    except Exception:  # noqa: BLE001
        return
    units = {"irradiance": "W/m²", "module_temp": "°C", "ambient_temp": "°C", "wind_speed": "m/s"}
    dom = meta.get("validity_domain") or {}
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Validity domain** (inputs the model has seen)")
        ui.data_table(pd.DataFrame([{"input": k, "unit": units.get(k, ""), "min": v["min"], "max": v["max"]}
                                    for k, v in dom.items()]),
                      formats={"min": lambda v: f"{v:,.1f}", "max": lambda v: f"{v:,.1f}"})
    with c2:
        st.markdown("**Expected error by irradiance regime** (validation MAE)")
        reg = meta.get("validation_mae_by_regime") or {}
        ui.data_table(pd.DataFrame([{"regime (W/m²)": k, "MAE (W)": v} for k, v in reg.items()]),
                      formats={"MAE (W)": "mae"})


def physics(sid: str) -> None:
    """The physics comparators (src.physics_extended): trained, single-diode and PVWatts on the same hold-out rows."""
    import json
    from src.registry import site_dir
    p = site_dir(sid) / "physics" / "physics_models.json"
    if not p.exists():
        ui.empty_state("Not computed", f"No physics comparison for {sid} yet.",
                       f"run python scripts/physics_extended.py {sid}.")
        return
    o = json.loads(p.read_text(encoding="utf-8"))
    sd = o["single_diode"]
    st.markdown(f"**Physics model in force: {'single-diode (De Soto)' if sd['in_force'] == 'single_diode' else 'PVWatts'}**"
                + (f" — {sd['reason']}" if sd.get("reason") else ""))
    ui.data_table(pd.DataFrame([{"model": r["model"], "MAE (W)": r["mae"], "RMSE (W)": r["rmse"],
                                 "nRMSE (%)": r["nrmse_pct"], "rows": r["n"]} for r in o["comparison"]]),
                  formats={"MAE (W)": "mae", "RMSE (W)": "mae", "nRMSE (%)": lambda v: f"{v:.1f}", "rows": "count"},
                  wide=["model"])
    for w in sd.get("warnings") or []:
        st.markdown(f"- {w}")
    st.markdown(f"Same rows for every model: {o['comparison_rows']:,} ({o['comparison_rows_definition']}). Full "
                f"report: `artifacts/sites/{sid}/physics/physics_models.md`.")


LOG_ROWS = 200


def performance_log(sid: str) -> None:
    from app.components.prediction_log import log_rows, rows_for
    df = rows_for(sid, performance=True, limit=LOG_ROWS)
    if df.empty:
        ui.empty_state(f"No performance-model runs logged for {sid}", "Every run of the conditions above is kept "
                       "here, rejections included.", "set the conditions above and press Run the performance model.")
        return
    ui.data_table(log_rows(df), wide=["inputs", "domain"], max_height=420)


def render() -> None:
    sid = P.selected_site()
    st.subheader("Performance model: metrics", anchor=False)
    if not metrics(sid):
        st.subheader("Performance model: where it needs data", anchor=False)
        from app.components import ess_panel
        ess_panel.render(sid)
        ui.provenance_footer(site=sid, model=artifacts.model_version(sid))
        return
    from app.components import failure, working
    for fig, what in ((working.predicted_vs_actual, "predicted against actual"),
                      (working.residuals_by_hour, "residuals by hour")):
        with failure.guard(f"Models: figure ({what})", f"The {what} figure could not be drawn",
                           intact="Nothing was changed: the metrics above are read from the site's own files."):
            fig(sid)                                     # beside the test error and interval coverage just shown
    from app.components import quality
    quality.render(quality.record_for(sid, "conditional_env_time"), "conditional_env_time", key=f"models_{sid}")
    from app.components import self_description
    from src.ingestion.caveats import for_site as caveats_for_site
    trace = self_description.load_trace(sid)
    if trace:
        st.subheader("Performance model: this dataset", anchor=False)
        self_description.render(trace)
    for c in caveats_for_site(sid):                     # derived from this site's own record, one line each
        st.markdown(f"- {c.figure}: {c.text}")
    st.subheader("Performance model: reports", anchor=False)
    reports(sid)
    st.subheader("Performance model: against physics", anchor=False)
    physics(sid)
    st.subheader("Performance model: validity domain", anchor=False)
    validity(sid)
    st.subheader("Performance model: where it needs data", anchor=False)
    from app.components import ess_panel
    ess_panel.render(sid)
    st.subheader("Performance model: conditions", anchor=False)
    tools.what_if(sid)
    st.subheader("Performance model: log", anchor=False)
    performance_log(sid)
    ui.provenance_footer(site=sid, model=artifacts.model_version(sid),
                         computed=artifacts.written(artifacts.site_file("model_comparison.md", sid)))


render()
