"""MODELS, per site: comparison table, the three baselines, stratified metrics, interval coverage, and
the models checked against measured data. Read from the artifacts the pipeline wrote; nothing is recomputed."""
import pandas as pd
import streamlit as st

from app.components import artifacts, fmt, tools, ui
from app.components import pipeline as P
from src.config import CFG
from src.predict import forecast_model, timed_conditional_model

ART = CFG.MODELS_DIR.parent


def sections(md: str, level: int = 2) -> dict:
    return P.md_sections(md, level)


def sub(body: str, startswith: str) -> str:
    return next((v for k, v in sections(body, 3).items() if k.startswith(startswith)), "")


def filter_table(md: str, prefix: str) -> str:
    out, header = [], 0
    for ln in md.splitlines():
        if ln.startswith("|"):
            header += 1
            if header <= 2 or ln.split("|")[1].strip().startswith(prefix):
                out.append(ln)
        elif not out:
            out.append(ln)
    return "\n".join(out)


def models_in_use(sid: str, is_default: bool) -> None:
    rows = []
    for label, name in [("PV performance model, no timestamp", "conditional_env"),
                        ("PV performance model, with timestamp", timed_conditional_model()),
                        *((f"Forecast {h} min", forecast_model(h)) for h in CFG.FORECAST_HORIZONS)]:
        try:
            m = P.model_metadata(name, None if is_default else sid)
        except Exception:
            continue
        conf = m.get("conformal", {})
        rows.append({"task": label, "artifact": name, "algorithm": m["model_name"], "version": m.get("model_version"),
                     "CV MAE (W)": m["cv_mae_mean"], "test MAE (W)": m["test_metrics"]["mae"],
                     "test R²": m["test_metrics"]["r2"],
                     "90 % interval coverage": (conf.get("test_coverage") or {}).get("coverage"),
                     "interval width (W)": (conf.get("test_coverage") or {}).get("mean_width")})
    if not rows:
        ui.empty_state("No trained models for this site", f"Site '{sid}' has no model artifacts.",
                       "train one on Sites, or use the physics model there.")
        return
    ui.data_table(pd.DataFrame(rows), formats={"CV MAE (W)": "mae", "test MAE (W)": "mae", "test R²": "ratio",
                                               "90 % interval coverage": "ratio",
                                               "interval width (W)": "power"})


def reports() -> None:
    cmp_md = artifacts.read_md(CFG.MODEL_COMPARISON_MD)
    if not cmp_md:
        ui.empty_state("No model comparison report", "artifacts/model_comparison.md has not been written.",
                       "run `python scripts/run_pipeline.py all`.")
        return
    cmp_s = sections(cmp_md)
    tasks = [k for k in cmp_s if k.startswith("Task A") or k.startswith("Task B — forecast")]
    view = st.segmented_control("Report", ["Comparison", "Baselines", "Stratified", "Interval coverage"],
                                default="Comparison", required=True, key="models_view", label_visibility="collapsed")
    if view == "Comparison":
        head = next((k for k in cmp_s if k.startswith("Task B summary")), None)
        if head:
            st.markdown(f"**{head}**")
            ui.markdown_with_tables(cmp_s[head])
        sel = st.selectbox("Full comparison table", tasks, key="pm_task")
        ui.markdown_with_tables(sections(cmp_s[sel], 3)["_preamble"])
        skill = sub(cmp_s[sel], "Skill against")
        if skill:
            st.markdown("**Skill against the best simple baseline**")
            ui.markdown_with_tables(skill)
    elif view == "Baselines":
        base = next((v for k, v in cmp_s.items() if k.startswith("Baselines at a glance")), "")
        phys = next((v for k, v in cmp_s.items() if k.startswith("Physics baseline")), "")
        if base:
            ui.markdown_with_tables(base)
        if phys:
            st.markdown("**Physics baseline: PVWatts, zero training data**")
            ui.markdown_with_tables(sections(phys, 3)["_preamble"])
    elif view == "Stratified":
        c1, c2 = st.columns([3, 2])
        sel = c1.selectbox("Task", tasks, key="pm_strat_task")
        group = c2.segmented_control("Stratum", ["gt:", "month:", "tod:", "ramp:", "temp:"], default="gt:", required=True,
                                     key="pm_strat_group",
                                     format_func={"gt:": "Irradiance", "month:": "Month", "tod:": "Time of day",
                                                  "ramp:": "Ramping", "temp:": "Module temp"}.get)
        body = sub(cmp_s[sel], "Stratified test MAE")
        if body:
            intro, _, table = body.partition("\n|")
            ui.markdown_with_tables(filter_table("|" + table, group))
            ui.note(intro.strip().replace("`", ""))                   # defines the strata (ramp threshold, 'unknown')
        else:
            ui.empty_state("No stratified table", "This task has no stratified table in the report.",
                           "choose another task.")
    else:
        for k in tasks:
            iv = next(((h, v) for h, v in sections(cmp_s[k], 3).items() if h.startswith("Prediction interval")), None)
            if iv:
                st.markdown(f"**{k}**: {iv[0]}")
                ui.markdown_with_tables(iv[1])


def check(sid: str, is_default: bool) -> None:
    which = st.segmented_control("Check", ["PV performance model (what-if)", "PV power forecast (replay)"], default="PV performance model (what-if)", required=True,
                                 key="models_check", label_visibility="collapsed")
    if which == "PV performance model (what-if)":
        from src.registry import has_model
        if is_default or has_model("conditional_env", sid):
            tools.what_if(sid, is_default)
        else:                              # a site with no trained model has no what-if; it still has targets
            ui.empty_state("No trained model for this site", f"Site '{sid}' has no history of its own, so it has no "
                           "what-if model (the hit_2010 model never runs on another site).",
                           "ask for a target below: it uses the PVWatts chain.")
        with st.expander("Or ask for a target: next hour, today, tomorrow, a date"):
            from app.components.live_sites import target_control
            target_control(sid, key="models_target")
        return
    if not is_default:
        ui.empty_state("No short-horizon forecasters for this site", "They are trained for the 2010 site and need its "
                       "measured history.", "train them with `scripts/train_site.py --horizons 10 30 60`.")
        return
    ds = P.require_dataset(need_clean=True, need_same_site=True, what="Replaying the forecasters on measured data")
    if ds is not None:
        tools.short_horizon(ds)


def render() -> None:
    sid = P.selected_site()
    is_default = sid == CFG.DEFAULT_SITE_ID
    st.subheader("Models in use", anchor=False)
    models_in_use(sid, is_default)
    st.subheader("Reports", anchor=False)
    if is_default:
        reports()
    else:
        ui.notice(f"Reports are written for {CFG.DEFAULT_SITE_ID} only.", "notice", "info")
    st.subheader("Check the models", anchor=False)
    check(sid, is_default)
    ui.provenance_footer(site=sid, model=artifacts.model_version(sid),
                         computed=artifacts.written(CFG.MODEL_COMPARISON_MD) if is_default else None)


render()
