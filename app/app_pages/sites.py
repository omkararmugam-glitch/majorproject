"""SITES: the registry, each site's validity domain and prediction log, adding a site, and forecasts for a site."""
import pandas as pd
import streamlit as st

from app.components import artifacts, fmt, states, tools, ui
from app.components import pipeline as P
from src.config import CFG


def registry_rows() -> list[dict]:
    from src.predict import forecast_model
    from src.registry import has_model, list_sites, site_metadata
    rows = []
    for sid in list_sites():
        try:
            m = site_metadata(sid)
        except KeyError:
            continue
        trained = [n for n in ("conditional_env", "conditional_env_time", *(forecast_model(h) for h in CFG.FORECAST_HORIZONS))
                   if has_model(n, sid)]
        from src.site_state import VALIDATED, site_state
        state = site_state(sid)
        err = ""                                   # an unvalidated site shows NO error figure: not greyed, absent
        if state == VALIDATED:
            try:
                err = fmt.mae(P.model_metadata("conditional_env_time", None if sid == CFG.DEFAULT_SITE_ID else sid)
                              ["test_metrics"]["mae"])
            except Exception:
                err = ""
        rows.append({"site": sid, "state": state, "name": m.get("name"), "latitude (°)": m.get("latitude"),
                     "longitude (°)": m.get("longitude"), "tilt (°)": m.get("tilt"), "azimuth (°)": m.get("azimuth"),
                     "capacity (W)": m.get("rated_capacity_w"),
                     "geometry": "inferred" if m.get("coordinates_inferred") else "supplied",
                     "capacity source": "assumed" if m.get("rated_capacity_assumed") else "supplied",
                     "trained models": len(trained), "expected error (MAE)": err,
                     "assumed": ", ".join(m.get("assumed") or []) or ("capacity" if m.get("rated_capacity_assumed") else "")})
    return rows


def registry() -> bool:
    rows = registry_rows()
    if not any(r["trained models"] for r in rows):
        states.no_site()
        return False
    deg2, deg0 = (lambda v: f"{v:.2f}"), (lambda v: f"{v:.0f}")
    ui.data_table(pd.DataFrame(rows), formats={"latitude (°)": deg2, "longitude (°)": deg2, "tilt (°)": deg0,
                                               "azimuth (°)": deg0, "capacity (W)": "power", "trained models": "count"})
    return True


def validity(sid: str) -> None:
    is_default = sid == CFG.DEFAULT_SITE_ID
    try:
        meta = P.model_metadata("conditional_env", None if is_default else sid)
    except Exception:
        ui.empty_state("No trained model for this site", f"Site '{sid}' has no conditional model, so it has no "
                       "validity domain.", "train one below, or use the physics model.")
        return
    units = {"irradiance": "W/m²", "module_temp": "°C", "ambient_temp": "°C", "wind_speed": "m/s"}
    dom = meta.get("validity_domain") or {}
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Validity domain** (inputs the model has seen)")
        ui.data_table(pd.DataFrame([{"input": k, "unit": units.get(k, ""), "min": v["min"], "max": v["max"]}
                                    for k, v in dom.items()]), formats={"min": lambda v: f"{v:,.1f}", "max": lambda v: f"{v:,.1f}"})
    with c2:
        st.markdown("**Expected error by irradiance regime** (validation MAE, W)")
        reg = meta.get("validation_mae_by_regime") or {}
        ui.data_table(pd.DataFrame([{"regime (W/m²)": k, "MAE (W)": v} for k, v in reg.items()]),
                      formats={"MAE (W)": "mae"})


LOG_ROWS = 200


def _inputs_text(inputs: dict) -> str:
    bits = []
    if fmt.ok(inputs.get("irradiance")):
        bits.append(f"Gt {fmt.irradiance(inputs['irradiance'])}")
    if fmt.ok(inputs.get("module_temp")):
        bits.append(f"module {fmt.temp(inputs['module_temp'])}")
    if fmt.ok(inputs.get("ambient_temp")):
        bits.append(f"air {fmt.temp(inputs['ambient_temp'])}")
    if fmt.ok(inputs.get("wind_speed")):
        bits.append(f"wind {fmt.wind(inputs['wind_speed'])}")
    if inputs.get("horizon_minutes"):
        bits.append(f"+{inputs['horizon_minutes']} min")
    return ", ".join(bits) or fmt.MISSING


def log_rows(df: pd.DataFrame) -> pd.DataFrame:
    """The prediction log as display strings. A hard out-of-domain row is a rejection: no figure in any column."""
    import json

    from app.components import activity
    from app.components.prediction_card import short_reasons
    out = []
    for r in df.to_dict("records"):
        inputs = json.loads(r["inputs"] or "{}")
        reasons = "|".join(json.loads(r["ood_reasons"] or "[]"))
        hard = activity.is_hard(r["ood_reasons"])
        has_value = fmt.ok(r["predicted_pmax"]) and not hard
        res = activity.residual(r)
        target = inputs.get("timestamp")
        out.append({
            "made": fmt.stamp(r["ts"]), "mode": str(r["mode"] or "").replace("_", " "),
            "target time": fmt.stamp(target)[:16] if target else fmt.MISSING, "inputs": _inputs_text(inputs),
            "predicted": fmt.power(r["predicted_pmax"]) if has_value else ("rejected" if hard else "no prediction"),
            "interval": fmt.interval(r["interval_low"], r["interval_high"]) if has_value else fmt.MISSING,
            "domain": ("rejected: " + short_reasons(reasons).replace(" (rejected)", "")) if hard else
                      ("in domain" if r["in_domain"] else short_reasons(reasons)),
            "actual": fmt.power(r["actual_pmax"]),
            "residual (pred − actual)": f"{res:+.1f} W" if res is not None else fmt.MISSING,
            "check": "actual below interval" if activity.materially_below(r) else "",
        })
    return pd.DataFrame(out)


def prediction_log(sid: str) -> None:
    from app.components import activity
    total = activity.count_predictions(sid)
    if not total:
        ui.empty_state("No predictions logged for this site yet", f"Every prediction made for '{sid}' is kept here, "
                       "rejections included.", "make a day-ahead forecast below, or a what-if on Models.")
    else:
        df = activity.predictions(sid, LOG_ROWS)
        with_actual = df["actual_pmax"].notna()
        below = sum(activity.materially_below(r) for r in df.to_dict("records"))
        st.caption(f"{fmt.count(total)} predictions" + (f", newest {LOG_ROWS} shown" if total > LOG_ROWS else "")
                   + f" · {fmt.count(int(with_actual.sum()))} with a measured actual"
                   + (f" · {fmt.count(below)} with the actual below the interval" if below else ""))
        ui.data_table(log_rows(df), wide=["inputs", "domain"], max_height=420)
        ui.note("Residual = predicted − actual. The model learned healthy output (low-ratio rows were excluded from "
                "training), so a large positive residual may indicate soiling or a fault. It is shown, not acted on.")
    with st.expander("Attach measured power (CSV)"):
        st.caption("Columns: a timestamp in site local time and measured power in W; an optional site column keeps "
                   f"only rows for '{sid}'. Each prediction takes the measured value nearest its target time, within "
                   f"{int(activity.ACTUAL_TOLERANCE.total_seconds() // 60)} minutes.")
        up = st.file_uploader("Measured power", type=["csv"], key=f"actuals_{sid}", label_visibility="collapsed")
        if up is not None and st.button("Attach to this site's predictions", key=f"attach_{sid}"):
            try:
                table = pd.read_csv(up)
            except Exception as exc:  # noqa: BLE001
                ui.notice(f"The file could not be read as CSV: {exc}", "refused", "refused", "Nothing attached")
                return
            got = activity.attach_actuals(table, sid, f"csv: {up.name}")
            if got["error"]:
                ui.notice(got["error"], "refused", "refused", "Nothing attached")
            else:
                st.session_state["actuals_result"] = (sid, got)
                st.rerun()
        last = st.session_state.get("actuals_result")
        if last and last[0] == sid:
            g = last[1]
            ui.notice(f"{fmt.count(g['matched'])} prediction(s) matched from {fmt.count(g['rows'])} measured row(s).",
                      "ok" if g["matched"] else "caution", "ok" if g["matched"] else "caution")


def train(ds: dict) -> None:
    from src.site_training import InsufficientHistory, history_days, volume_assessment
    vol = volume_assessment(history_days(ds["clean"]))
    lc = vol["learning_curve"]
    st.markdown(f"**{ds['name']}** has {fmt.count(vol['n_days'])} days of usable history.")
    if lc:
        st.markdown(f"Expected accuracy at this volume (2010 learning curve, nearest measured volume *{lc['label']}*): "
                    f"test MAE {fmt.mae(lc['mean'])} on average, {fmt.mae(lc['min'])} to {fmt.mae(lc['max'])} by "
                    f"starting season. The physics model scored {fmt.mae(lc['physics_test_mae'])}; "
                    + ("this volume beats it on average." if lc["beats_physics"] else
                       f"this volume does not beat it on average (crossover: {lc['crossover_days']} days)."))
    if vol["refusal"]:
        ui.notice(vol["refusal"], "refused", "refused", "Too little history to train")
        return
    if vol["warning"]:
        ui.notice(f"Under {vol['warn_days']} days: accuracy at this volume is measurably worse and may not beat the "
                  "physics model.", "caution", "caution")
    with st.form("train_site_form"):
        f1, f2, f3 = st.columns(3)
        sid = f1.text_input("Site id", placeholder="plant_a", help="Letters, digits, _ or -")
        name = f2.text_input("Name (optional)")
        cap = f3.number_input("Rated capacity (W)", min_value=1.0, value=float(ds.get("capacity") or 205.0), step=5.0)
        g1, g2, g3, g4 = st.columns(4)
        lat = g1.number_input("Latitude (°)", -90.0, 90.0, float(CFG.SITE_LATITUDE_DEG), 0.25)
        lon = g2.number_input("Longitude (°)", -180.0, 180.0, float(CFG.SITE_LONGITUDE_DEG), 0.25)
        tilt = g3.number_input("Tilt (°)", 0.0, 90.0, float(CFG.ARRAY_TILT_DEG), 1.0)
        az = g4.number_input("Azimuth (°)", 0.0, 360.0, float(CFG.ARRAY_AZIMUTH_DEG), 5.0)
        go = st.form_submit_button("Train models for this site", type="primary")
    if go:
        with states.training_progress(len(ds["clean"]), vol["n_days"]) as status:
            try:
                P.train_site(ds["raw"], sid.strip(), {"latitude": lat, "longitude": lon, "tilt": tilt, "azimuth": az,
                                                      "rated_capacity_w": cap, "name": name or sid,
                                                      "source_file": ds["name"]}, mapping=ds["mapping"])
            except (InsufficientHistory, ValueError) as exc:
                status.update(label="Training refused", state="error")
                ui.notice(str(exc), "refused", "refused")
            else:
                status.update(label=f"Site '{sid}' trained and registered", state="complete")
                st.rerun()
    last = st.session_state.get("last_training")
    if last:
        ui.notice(f"Site {last['site_id']} is registered and selected.", "ok", "ok")
        ui.data_table(pd.DataFrame([{"model": k, "algorithm": v["selected"], "CV MAE (W)": v["cv_mae"],
                                     "test MAE (W)": v["test_mae"], "held-out days": v["n_test_days"]}
                                    for k, v in last["models"].items()]),
                      formats={"CV MAE (W)": "mae", "test MAE (W)": "mae", "held-out days": "count"})
        ui.note("Test MAE: this site's held-out days only, so optimistic for seasons not in the file.")


def physics_spec() -> None:
    with st.form("physics_form"):
        h1, h2, h3 = st.columns(3)
        cap = h1.number_input("Rated capacity (W)", min_value=1.0, value=205.0, step=5.0, key="ph_cap")
        tilt = h2.number_input("Tilt (°)", 0.0, 90.0, float(CFG.ARRAY_TILT_DEG), 1.0, key="ph_tilt")
        az = h3.number_input("Azimuth (°)", 0.0, 360.0, float(CFG.ARRAY_AZIMUTH_DEG), 5.0, key="ph_az")
        i1, i2 = st.columns(2)
        lat = i1.number_input("Latitude (°)", -90.0, 90.0, float(CFG.SITE_LATITUDE_DEG), 0.25, key="ph_lat")
        lon = i2.number_input("Longitude (°)", -180.0, 180.0, float(CFG.SITE_LONGITUDE_DEG), 0.25, key="ph_lon")
        if st.form_submit_button("Use the physics model"):
            st.session_state[P.PHYSICS_KEY] = {"rated_capacity_w": cap, "tilt": tilt, "azimuth": az,
                                               "latitude": lat, "longitude": lon}
    spec = st.session_state.get(P.PHYSICS_KEY)
    if spec:
        ui.notice(f"Physics model configured: {fmt.num(spec['rated_capacity_w'], 'power', 'W')}, tilt "
                  f"{spec['tilt']:.0f}°, azimuth {spec['azimuth']:.0f}°.", "ok", "ok")
        tools.physics(spec)


def render() -> None:
    from src.registry import site_metadata
    st.subheader("Registered sites", anchor=False)
    has_site = registry()

    sid = P.selected_site()
    if has_site:
        st.subheader(f"Validity domain: {sid}", anchor=False)
        validity(sid)
        st.subheader(f"Prediction log: {sid}", anchor=False)
        prediction_log(sid)

    from app.components import live_sites as LS
    st.subheader(f"Forecast archive: {sid}", anchor=False)
    if LS.is_live_site(sid):
        LS.live_view(sid)
    else:
        LS.archive_view(sid)
    st.subheader(f"Ask for a target: {sid}", anchor=False)
    LS.target_control(sid)

    st.subheader("Add a site", anchor=False)
    how = st.segmented_control("How", ["Register by location", "Train on uploaded data",
                                       "Physics model (specification only)",
                                       "Estimate a plant with no data"], default="Register by location",
                               required=True, key="add_site_how", label_visibility="collapsed")
    if how == "Register by location":
        LS.register_view()
    elif how == "Train on uploaded data":
        ds = P.require_dataset(need_clean=True, what="Training a site model")
        if ds is not None:
            if ds["gate"]["tier"] == P.SAME_SITE:
                ui.notice("The loaded dataset is the 2010 site, which already has its models. Upload another plant's "
                          "data on Data to train a model for it.", "notice", "info")
            else:
                train(ds)
    elif how == "Physics model (specification only)":
        physics_spec()
    else:
        tools.estimate_site_view()

    if LS.is_live_site(sid):           # the tier gate: no day-ahead card with a borrowed error for an unvalidated site
        ui.provenance_footer(site=sid, model="pvwatts_live", computed=artifacts.now())
        return
    st.subheader("Forecast for a site", anchor=False)
    physics = st.session_state.get(P.PHYSICS_KEY)
    spec = physics or site_metadata(sid)
    which = st.segmented_control("Forecast", ["Day-ahead", "Day profile"], default="Day-ahead", required=True,
                                 key="site_forecast", label_visibility="collapsed")
    (tools.dayahead if which == "Day-ahead" else tools.day_profile)(spec, bool(physics))
    ui.provenance_footer(site=sid, model=artifacts.model_version(sid), computed=artifacts.now())


render()
