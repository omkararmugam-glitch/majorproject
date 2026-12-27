"""My Sites opens on future predictions for located plants. Replay and analysis stay separate."""
import pandas as pd
import streamlit as st

from app.components import sitekey as K

from app.components import activity, artifacts, fmt, states, ui
from app.components import pipeline as P
from src.config import CFG


def registry() -> None:
    from src.registry import has_model, site_metadata
    from src.site_state import site_state
    rows = []
    for sid in P.visible_sites():
        m = site_metadata(sid)
        prov = m.get("field_provenance") or {}
        rows.append({"site": sid, "tier": m.get("tier") or "not classified", "state": site_state(sid),
                     "name": m.get("name"), "latitude (°)": m.get("latitude"),
                     "longitude (°)": m.get("longitude"), "tilt (°)": m.get("tilt"), "azimuth (°)": m.get("azimuth"),
                     "capacity (W)": m.get("rated_capacity_w"),
                     "capacity from": (prov.get("rated_capacity_w") or {}).get("source")
                     or m.get("rated_capacity_rung") or "",
                     "performance model": "yes" if has_model("conditional_env", sid) else "no",
                     "source file": m.get("source_file") or ""})
    if not rows:
        ui.empty_state("No site is registered", "A site is what a dataset describes; there is no form to add one.",
                       "upload the plant's data on Data: the chain registers the site it describes.")
        st.page_link(states.DATA_PAGE, label="Go to Data")
        return
    deg2, deg0 = (lambda v: f"{v:.2f}"), (lambda v: f"{v:.0f}")
    ui.data_table(pd.DataFrame(rows), formats={"latitude (°)": deg2, "longitude (°)": deg2, "tilt (°)": deg0,
                                               "azimuth (°)": deg0, "capacity (W)": "power"})


def derived_record(sid: str) -> None:
    """Every registered field: value, read / fitted / inferred / absent / edited, method and confidence."""
    from src.ingestion.identity import EDITABLE, edit_fields
    from src.registry import site_metadata
    m = site_metadata(sid)
    prov = m.get("field_provenance") or {}
    if not prov:
        ui.notice("This site predates per-field provenance; its record is the decision trace and fitted parameters "
                  "below.", "notice", "info", "No per-field record")
        return
    def show(v):
        return v if isinstance(v, (int, float, str)) or v is None else str(v)[:120]
    ui.data_table(pd.DataFrame([{"field": k, "value": show(v.get("value")), "how": v.get("source"),
                                 "method": v.get("method"), "confidence": show(v.get("confidence"))}
                                for k, v in prov.items()]), wide=["method"])
    with st.expander("Correct a field (recorded as edited, with the value it replaced)"):
        with st.form(f"edit_{sid}"):
            field = st.selectbox("Field", EDITABLE)
            raw = st.text_input("New value", help="a number for every field except name")
            go = st.form_submit_button("Save the correction")
        if go and raw.strip():
            try:
                val = raw.strip() if field in ("name", "timezone") else float(raw)
                edit_fields(sid, {field: val})
                P.predict_cache_clear()
                st.rerun()
            except ValueError as exc:
                ui.notice(str(exc), "refused", "refused", "Not saved")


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
    with st.expander("Attach measured power to legacy prediction log (CSV)"):
        up = st.file_uploader("Measured power", type=["csv"], key=f"actuals_{sid}",
                              help=f"Columns: a timestamp in site local time and measured power in W; an optional site "
                                   f"column keeps only rows for '{sid}'. Each forecast takes the measured value nearest "
                                   f"its target, within {int(activity.ACTUAL_TOLERANCE.total_seconds() // 60)} minutes.")
        if up is not None and st.button("Attach to this site's forecasts", key=f"attach_{sid}"):
            try:
                table = pd.read_csv(up)
            except Exception as exc:  # noqa: BLE001
                ui.error_state("The file could not be read as CSV", f"{type(exc).__name__}: {exc}",
                               "check that it is a .csv table and attach it again; nothing was attached.")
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
    from app.components import tools
    tools.short_horizon({"clean": load_site_clean(sid)})      # this site's own record, its own forecasters


MODEL_METRICS = {"performance_model_test_mae_w"}   # stored with the fitted parameters, but it is a model's error


def fitted_table(sid: str) -> None:
    import json
    from src.registry import site_dir
    fp = site_dir(sid) / "fitted_parameters.json"
    if not fp.exists():
        st.markdown("No fitted-parameter store for this site.")
        return
    params = json.loads(fp.read_text(encoding="utf-8")).get("parameters", {})
    params = {k: v for k, v in params.items() if k not in MODEL_METRICS}   # a metric of a model, shown on Models
    show = lambda v: v if isinstance(v, (int, float, str)) or v is None else str(v)[:120]  # noqa: E731
    ui.data_table(pd.DataFrame([{"parameter": k, "value": show((v or {}).get("value")),
                                 "method": (v or {}).get("method", ""), "rows": (v or {}).get("n_rows")}
                                for k, v in params.items()]), wide=["method"])


def repairs_table(trace) -> None:
    recs = [r for r in (trace or {}).get("repairs", []) if r.get("outcome") != "none found"]
    if not trace:
        st.markdown("This site was not ingested by the automatic graph, so no repair ladder ran on it.")
    elif not recs:
        st.markdown("No repair was needed: every defect the ladder looks for was looked for and none found.")
    else:
        ui.data_table(pd.DataFrame([{"defect": r["defect"], "column": r["column"], "outcome": r["outcome"],
                                     "rows": r["rows"], "detail": r["detail"]} for r in recs]), wide=["detail"])


def regions_note(sid: str) -> None:
    from app.components import analysis
    from src import expectation as E
    reg = analysis.prepare(sid, str(E.model_version(sid)))["findings"].get("regions") or {}
    if reg.get("available"):
        for x in reg["regions"]:
            what = ("no valid interval" if x["kind"] == "median below the requirement"
                    else "no valid interval for some observed states")
            ess = x["ess_median"] if x["kind"] == "median below the requirement" else x["ess_min"]
            st.markdown(f"**{x['irradiance']} at {x['module_temp']}** — {what}: effective calibration sample "
                        f"{ess:g}, needs {x['needs']:g} ({x['n']:,} measured states).")
    elif reg.get("reason"):
        st.markdown(f"Not defined for this site ({reg['reason']}).")


def physics_in_force(sid: str) -> None:
    """Which physics model the site's record supports (src.physics_extended), and why the other one is not used."""
    import json
    from src.registry import site_dir
    p = site_dir(sid) / "physics" / "physics_models.json"
    if not p.exists():
        st.markdown(f"Physics model in force: PVWatts (the single-diode fit has not been run: "
                    f"`python scripts/physics_extended.py {sid}`).")
        return
    sd = json.loads(p.read_text(encoding="utf-8"))["single_diode"]
    if sd["in_force"] == "single_diode":
        st.markdown(f"Physics model in force: **single-diode (De Soto)**, fitted from the record's own I–V columns "
                    f"({', '.join(sd['iv_columns'].values())}) on {sd['fit_rows']:,} clear rows.")
    else:
        st.markdown(f"Physics model in force: **PVWatts** — {sd['reason']}.")


def derivation(sid: str) -> None:
    from app.components import analysis, self_description
    with st.expander("how this analysis was derived", on_change="rerun") as panel:
        if not panel.open:
            return
        st.markdown("**The day archive** (what the dashboard is drawn from)")
        analysis.archive_table(sid)
        st.markdown("**Regions without a valid interval**")
        regions_note(sid)
        trace = self_description.load_trace(sid)
        st.markdown("**Repairs applied at ingestion**")
        repairs_table(trace)
        st.markdown("**Fitted parameters**")
        fitted_table(sid)
        from app.components import failure, working
        with failure.guard("Sites: figure (daylight window)", "The daylight-window figure could not be drawn",
                           intact="Nothing was changed: the fitted parameters above are read from the site's files."):
            working.daylight_window(sid)                 # beside the daylight window in the fitted parameters
        st.markdown(f"**Site {sid}: the record its dataset produced**")
        derived_record(sid)
        physics_in_force(sid)
        if trace:                                            # check states and ladder rungs, from its own trace
            self_description.render(trace)
        st.markdown("**How the analysis runs**")
        st.code(analysis.__doc__.split("What runs, unchanged (src):")[1].strip(), language=None)


def render() -> None:
    sid = P.selected_site()
    if K.has_selection():
        from app.components import analysis, any_dataset, location_confirm, site_story, verification
        from src.registry import replays_measured_record, site_metadata
        from src.site_state import has_geographic_coordinates
        meta = site_metadata(sid)
        key = f"site_section_{sid}"
        located = has_geographic_coordinates(meta)
        live, summary, check, review, location, archive = st.tabs(
            ["Predictions", "Summary", "Verification", "Analysis", "Location", "Archive"],
            default="Predictions" if located else "Summary", key=key, on_change="rerun")
        if summary.open:
            with summary:
                any_dataset.site_badge(sid)
                if not located:
                    st.warning("Confirm the plant coordinates in Location to enable weather forecasts.")
                verification.render(sid, show=False)
                with st.container(horizontal=True, gap="small"):
                    def open_analysis():
                        analysis.opened_on_results(sid)
                        st.session_state[key] = "Analysis"
                        if analysis.state(sid)["status"] == "idle" and site_story.story(sid).analysable:
                            analysis.start(sid)

                    if located:
                        st.button("View predictions", type="primary", icon=":material/trending_up:",
                                  on_click=st.session_state.update, args=({key: "Predictions"},))
                    st.button("View historical analysis" if analysis.state(sid)["status"] == "done"
                              else "Start historical analysis", icon=":material/analytics:", on_click=open_analysis)
                with st.expander("Model details and data sources", on_change="rerun") as details:
                    if details.open:
                        site_story.render(sid)
        elif live.open:
            with live:
                from app.components import live_sites as LS
                if located:
                    from app.components import site_outlook
                    site_outlook.render(sid)
                    with st.expander("Issue a live forecast or choose a specific date", on_change="rerun") as extra:
                        if extra.open:
                            LS.live_view(sid)
                            LS.target_control(sid, future_only=True)
                else:
                    st.info("Confirm this site's coordinates in Location to calculate solar elevation.")
                    st.button("Set location", on_click=st.session_state.update, args=({key: "Location"},))
        elif check.open:
            with check:
                verification.render(sid)
        elif review.open:
            with review:
                story = site_story.story(sid)
                if story.analysable:
                    if analysis.render(sid, story.has_interval, story.validated):
                        derivation(sid)
                else:
                    site_story.render(sid)
        elif location.open:
            with location:
                location_confirm.render(sid)
                with st.expander("Other site fields and corrections", on_change="rerun") as fields:
                    if fields.open:
                        derived_record(sid)
        elif archive.open:
            with archive:
                from app.components import live_sites as LS
                options = ["Prediction log", "Forecast skill", "Registered sites"]
                if replays_measured_record(sid) or not located:
                    options.insert(1, "Replay")
                chosen = st.segmented_control("Archive", options, required=True, default=options[0],
                                              label_visibility="collapsed", key=f"site_archive_{sid}")
                if chosen == "Prediction log":
                    forecast_log(sid)
                elif chosen == "Replay":
                    if replays_measured_record(sid):
                        LS.target_control(sid, key="archive_target")
                    LS.archive_view(sid)
                    replay(sid)
                elif chosen == "Forecast skill":
                    skill(sid)
                else:
                    registry()
    else:
        st.subheader("Registered sites", anchor=False)
        registry()
        if P.visible_sites():
            ui.empty_state("No site chosen", "There is no default site: a forecast belongs to one site.",
                           "choose a site in the sidebar.")
    ui.provenance_footer(site=sid, model=artifacts.model_version(sid), computed=artifacts.now())


from app.components import report_download  # noqa: E402

_reports = report_download.top_right("My Sites")
render()
_reports.caption("Site validation report")
report_download.page_buttons("sites", _reports)
