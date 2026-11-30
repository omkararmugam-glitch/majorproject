"""SITES: read-only. The registry, each site's state, and for the selected site the record its dataset produced and
its PV power forecast: the target control and the forecast with its interval band, forecast skill against the
clear-sky-index persistence reference (CP), and the archive of every forecast issued. PV performance models
(conditions in, power out) are on Models, never here.

There is no way to add a site here. A site is what a dataset describes: uploading a file on Data runs the ingestion
graph, which registers the site from what it derived. Nothing is typed in, so every number stays traceable."""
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
        prov = m.get("field_provenance") or {}
        rows.append({"site": sid, "state": site_state(sid), "name": m.get("name"), "latitude (°)": m.get("latitude"),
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
                val = raw.strip() if field == "name" else float(raw)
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


def findings(sid: str) -> None:
    """Findings first: the notable windows of the replayed record, each opening its evidence and claim ledger. A site
    registered before the chain continued past registration gets them here, once, by the same rule (replay, windows,
    summaries; live LLM only with a key, quota and cached-only off); afterwards they are read from the cache."""
    from app.components import agent as A
    from app.components import findings as F
    from src.registry import has_model, site_dir
    if not (has_model("conditional_env", sid) or (site_dir(sid) / "pvwatts_physics.json").exists()):
        ui.empty_state(f"No performance model for {sid}", "Findings replay the site's own model over its record.",
                       "upload the plant's data on Data.")
        return
    f = F.cached(sid)
    q = A.quota()
    llm = bool(q.get("key")) and bool(q.get("enough")) and not A.cached_only_on()
    missing = f is None or any(s is None for s in f["summaries"])
    unwritten = f is not None and any(s is not None and s.get("answer") is None for s in f["summaries"])
    if missing or (unwritten and llm):                   # computed once; a written summary is added when it can be
        slot = st.empty()
        say = lambda step, info: slot.markdown(ui.live_line(  # noqa: E731
            f"Summarising — {info['window']} ({info['i']} of {info['n']})" if step == "summaries"
            else {"replay": "Replaying the full record", "aggregates": "Computing aggregates",
                  "windows": "Finding the windows that need explaining"}[step]))
        try:
            F.run(sid, live=llm, progress=say)
        except Exception as exc:  # noqa: BLE001  (named, never hidden)
            slot.empty()
            ui.notice(f"{type(exc).__name__}: {exc}", "refused", "refused", "The findings could not be computed")
            return
        slot.empty()
        f = F.cached(sid)
    F.landing(sid, f)


def render() -> None:
    sid = P.selected_site()
    if K.has_selection():
        from app.components import findings as F
        from app.components import self_description
        findings(sid)
        st.subheader(f"Forecast: {sid}", anchor=False)
        LS.target_control(sid)
        with st.expander("Full archive"):
            from src.registry import has_model
            if has_model("conditional_env", sid):
                st.markdown("**Expectation replay** (the performance model over the measured record)")
                F.full_archive(sid)
            st.markdown("**Forecast archive** (forecasts issued ahead of their target)")
            LS.live_view(sid) if LS.is_live_site(sid) else LS.archive_view(sid)
            forecast_log(sid)
        with st.expander("How this was derived"):
            st.markdown(f"**Site {sid}: the record its dataset produced**")
            derived_record(sid)
            trace = self_description.load_trace(sid)
            if trace:                                        # how this site's dataset was ingested, from its own trace
                self_description.render(trace)
            st.markdown("**Forecast skill**")
            skill(sid)
            replay(sid)
        with st.expander("All registered sites"):
            registry()
    else:
        st.subheader("Registered sites", anchor=False)
        registry()
        if P.visible_sites():
            ui.empty_state("No site chosen", "There is no default site: a forecast belongs to one site.",
                           "choose a site in the sidebar.")
    ui.provenance_footer(site=sid, model=artifacts.model_version(sid), computed=artifacts.now())


render()
