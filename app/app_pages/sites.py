"""SITES: the registry and, for the selected site, its PV power forecast. What will this site produce at a target
time? The target control and the forecast with its interval band, forecast skill against the clear-sky-index
persistence reference (CP), and the archive of every forecast issued. PV performance models (conditions in, power
out) are on Models, never here."""
import pandas as pd
import streamlit as st

from app.components import sitekey as K

from app.components import activity, artifacts, fmt, states, tools, ui
from app.components import live_sites as LS
from app.components import pipeline as P
from src.config import CFG


def registry() -> None:
    from src.registry import has_model, site_metadata
    from src.site_state import site_state
    rows = []
    for sid in P.visible_sites():
        m = site_metadata(sid)
        rows.append({"site": sid, "state": site_state(sid), "name": m.get("name"), "latitude (°)": m.get("latitude"),
                     "longitude (°)": m.get("longitude"), "tilt (°)": m.get("tilt"), "azimuth (°)": m.get("azimuth"),
                     "capacity (W)": m.get("rated_capacity_w"),
                     "performance model": "yes" if has_model("conditional_env", sid) else "no",
                     "assumed": ", ".join(m.get("assumed") or []) or ("capacity" if m.get("rated_capacity_assumed") else "")})
    deg2, deg0 = (lambda v: f"{v:.2f}"), (lambda v: f"{v:.0f}")
    ui.data_table(pd.DataFrame(rows), formats={"latitude (°)": deg2, "longitude (°)": deg2, "tilt (°)": deg0,
                                               "azimuth (°)": deg0, "capacity (W)": "power"})


def skill(sid: str) -> None:
    from src.predict import forecast_model
    rows = []
    for h in CFG.FORECAST_HORIZONS:
        try:
            m = P.model_metadata(forecast_model(h, sid), sid)
        except Exception:  # noqa: BLE001  (this site has no forecaster at this horizon)
            continue
        cov = (m.get("conformal") or {}).get("test_coverage") or {}
        rows.append({"forecast": f"{h} min ahead", "algorithm": m["model_name"], "CV MAE (W)": m["cv_mae_mean"],
                     "test MAE (W)": (m.get("test_metrics") or {}).get("mae"),
                     "90 % interval coverage": cov.get("coverage"), "interval width (W)": cov.get("mean_width")})
    if not rows:
        ui.empty_state(f"No forecaster for {sid}", f"{artifacts.rel(artifacts.site_dir(sid))}/ holds no trained "
                       "short-horizon forecaster.", "on Data, train with forecasters selected (6. Train).")
        return
    ui.data_table(pd.DataFrame(rows), formats={"CV MAE (W)": "mae", "test MAE (W)": "mae",
                                               "90 % interval coverage": "ratio", "interval width (W)": "power"})
    cmp_md = artifacts.read_md(artifacts.site_file("model_comparison.md", sid))
    sec = P.md_sections(cmp_md) if cmp_md else {}
    head = next((k for k in sec if k.startswith("Task B summary")), None)
    if head:
        st.markdown("**Forecast skill against the best simple baseline**")
        ui.markdown_with_tables(sec[head])
    base = next((v for k, v in sec.items() if k.startswith("Baselines at a glance")), "")
    if base:
        st.markdown("**Forecast baselines**")
        ui.markdown_with_tables(P.filter_rows(base, lambda c: len(c) > 2 and c[2].startswith("forecast")))


LOG_ROWS = 200


def forecast_log(sid: str) -> None:
    from app.components.prediction_log import log_rows, rows_for
    df = rows_for(sid, performance=False, limit=LOG_ROWS)
    if df.empty:
        ui.empty_state(f"No forecasts logged for {sid}", "Every forecast issued for this site is kept here, "
                       "refusals included.", "forecast a target above.")
    else:
        ui.data_table(log_rows(df), wide=["inputs", "domain"], max_height=420)
    with st.expander("Attach measured power (CSV)"):
        up = st.file_uploader("Measured power", type=["csv"], key=f"actuals_{sid}",
                              help=f"Columns: a timestamp in site local time and measured power in W; an optional site "
                                   f"column keeps only rows for '{sid}'. Each forecast takes the measured value nearest "
                                   f"its target, within {int(activity.ACTUAL_TOLERANCE.total_seconds() // 60)} minutes.")
        if up is not None and st.button("Attach to this site's forecasts", key=f"attach_{sid}"):
            try:
                table = pd.read_csv(up)
            except Exception as exc:  # noqa: BLE001
                ui.notice(f"The file could not be read as CSV: {exc}", "refused", "refused", "Nothing attached")
                return
            got = activity.attach_actuals(table, sid, f"csv: {up.name}")
            if got["error"]:
                ui.notice(got["error"], "refused", "refused", "Nothing attached")
            else:
                st.session_state[f"actuals_result@{sid}"] = got
                st.rerun()
        g = st.session_state.get(f"actuals_result@{sid}")
        if g:
            ui.notice(f"{fmt.count(g['matched'])} forecast(s) matched from {fmt.count(g['rows'])} measured row(s).",
                      "ok" if g["matched"] else "caution", "ok" if g["matched"] else "caution")


def replay(sid: str) -> None:
    from src.registry import replays_measured_record
    from src.site_data import load_site_clean
    if not replays_measured_record(sid):
        return
    st.subheader("Forecast: replay over the measured record", anchor=False)
    tools.short_horizon({"clean": load_site_clean(sid)})      # this site's own record, its own forecasters


def render() -> None:
    sid = P.selected_site()
    st.subheader("Registered sites", anchor=False)
    registry()
    if K.has_selection():
        from app.components import self_description
        trace = self_description.load_trace(sid)
        if trace:                                            # how this site's dataset was ingested, from its own trace
            st.subheader(f"Site: {sid}, from its dataset", anchor=False)
            self_description.render(trace)
        st.subheader(f"Forecast: {sid}", anchor=False)
        LS.target_control(sid)
        st.subheader("Forecast: skill", anchor=False)
        skill(sid)
        st.subheader("Forecast: archive", anchor=False)
        LS.live_view(sid) if LS.is_live_site(sid) else LS.archive_view(sid)
        forecast_log(sid)
        replay(sid)
    else:
        ui.empty_state("No site chosen", "There is no default site: a forecast belongs to one site.",
                       "choose a site in the sidebar.")
    st.subheader("Add a site", anchor=False)
    how = st.segmented_control("How", ["Register by location", "Estimate a plant with no data",
                                       "Train on measured data"], default="Register by location",
                               required=True, key="add_site_how", label_visibility="collapsed")
    if how == "Register by location":
        LS.register_view()
    elif how == "Estimate a plant with no data":
        tools.estimate_site_view()
    else:
        ui.empty_state("Training runs on Data", "A site with measured data is trained and registered by the upload "
                       "chain.", "upload the data on Data and run it to 7. Register.")
        st.page_link(states.DATA_PAGE, label="Go to Data")
    ui.provenance_footer(site=sid, model=artifacts.model_version(sid), computed=artifacts.now())


render()
