from datetime import datetime, time, timedelta

import altair as alt
import pandas as pd
import streamlit as st

from app.components import pipeline as P
from app.components.prediction_card import is_number, render, short_reasons
from src.config import CFG
from src.physics_model import predict_physics
from src.predict import (format_energy, predict_conditional, predict_day_profile, predict_dayahead,
                         predict_forecast, timed_conditional_model)
from src.registry import has_model, site_metadata

ds = P.require_dataset(need_clean=True)
if ds is None:
    st.stop()

# --------------------------------------------------------------------------- which models may run
sid = P.selected_site()
is_default = sid == CFG.DEFAULT_SITE_ID
site = site_metadata(sid)
physics_site = st.session_state.get(P.PHYSICS_KEY)
same_site = ds["gate"]["tier"] == P.SAME_SITE
# The 2010 models only run on data the gate accepted as the 2010 site; another registered site's
# models were trained and validated on that site's own data.
trained_ok = (is_default and same_site) or not is_default
physics_only = not trained_ok

if physics_only and not physics_site:
    st.error("**Prediction with the 2010 site's models is disabled for this dataset** — "
             + " ".join(ds["gate"]["reasons"]) + " On the upload page you can train a model for this site, or "
             "enter the plant's capacity, tilt and azimuth to use the physics model.", icon=":material/location_off:")
    st.page_link("pages/1_Upload_and_Validate.py", label="Train a site model or use physics",
                 icon=":material/arrow_forward:")
    st.stop()

if physics_only:
    st.info(f"**Physics model only** (PVWatts, rated capacity {physics_site['rated_capacity_w']:g} W, tilt "
            f"{physics_site['tilt']:g}°, azimuth {physics_site['azimuth']:g}°). No trained model is used for this "
            "dataset's site.", icon=":material/calculate:")
else:
    st.info(f"Predictions use the **{P.site_label(sid)}** site model"
            + (" (inferred from data; capacity assumed)." if site.get("coordinates_inferred") else ".")
            + (f" {site['volume_warning']}" if site.get("volume_warning") else ""), icon=":material/location_on:")


# --------------------------------------------------------------------------- cached calls into src.predict
@st.cache_data(ttl=900, show_spinner="Fetching forecast weather and predicting…", max_entries=64)
def dayahead_cached(ts_iso: str, lat: float, lon: float, tilt: float, az: float, cap: float, force: bool):
    return predict_dayahead(pd.Timestamp(ts_iso), lat, lon, tilt, az, rated_capacity_w=cap, force_physics=force)


@st.cache_data(ttl=900, show_spinner="Fetching the day's forecast and predicting every hour…", max_entries=32)
def profile_cached(date_iso: str, lat: float, lon: float, tilt: float, az: float, cap: float, force: bool):
    prof = predict_day_profile(pd.Timestamp(date_iso), lat, lon, tilt, az, rated_capacity_w=cap, force_physics=force)
    return prof, dict(prof.attrs), format_energy(prof)


spec = physics_site if physics_only else site     # defaults for location / geometry / capacity inputs


def site_inputs(prefix: str) -> tuple[float, float, float, float, float]:
    c = st.columns(5)
    lat = c[0].number_input("Latitude (°)", -90.0, 90.0, float(spec["latitude"]), 0.25, key=f"{prefix}_lat")
    lon = c[1].number_input("Longitude (°)", -180.0, 180.0, float(spec["longitude"]), 0.25, key=f"{prefix}_lon")
    tilt = c[2].number_input("Tilt (°)", 0.0, 90.0, float(spec["tilt"]), 1.0, key=f"{prefix}_tilt")
    az = c[3].number_input("Azimuth (°, 180 = south)", 0.0, 360.0, float(spec["azimuth"]), 5.0, key=f"{prefix}_az")
    cap = c[4].number_input("Rated capacity (W)", 1.0, 1e7, float(spec["rated_capacity_w"]), 5.0, key=f"{prefix}_cap",
                            help="Used by the physics model when no trained model is registered at this location.")
    return lat, lon, tilt, az, cap


def site_today():
    return (pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=CFG.SITE_UTC_OFFSET_HOURS)).date()


tier2 = P.model_metadata(timed_conditional_model()).get("tier2", {})
tier2_mae = tier2.get("reliability_by_input_regime", {}).get("global", {}).get("mae")
TIER2_CAVEAT = ("**Day-ahead accuracy is unvalidated.** It cannot be measured on the 2010 data. The closest "
                "measurable proxy, the 2010 model driven by ERA5 reanalysis weather (Tier 2), has a held-out "
                + (f"MAE of {tier2_mae:.1f} W" if is_number(tier2_mae) else "error stored in the model metadata")
                + ", and that is a **lower bound**: real forecasts are worse than reanalysis. Every error figure "
                  "below is therefore marked extrapolated. Physics predictions are floored at the same bound.")

tab_c, tab_f, tab_d, tab_p, tab_x = st.tabs(["Conditional", "Short-horizon forecast", "Day-ahead", "Day profile",
                                             "Physics (no history)"])

# --------------------------------------------------------------------------- conditional
with tab_c:
    if physics_only:
        st.info("No trained model for this site: use the **Physics (no history)** tab.", icon=":material/calculate:")
    else:
        _meta_env = P.model_metadata("conditional_env", None if is_default else sid)
        rng = _meta_env["feature_ranges"]
        used = set(_meta_env["features"])               # reduced feature set: only these inputs are asked for

        def rhelp(col, unit):
            if col not in rng:
                return None
            return (f"Training range at this site {rng[col]['min']:.1f} – {rng[col]['max']:.1f} {unit}. The slider "
                    "goes beyond it so out-of-domain behaviour can be tested.")

        with st.form("conditional"):
            c1, c2 = st.columns(2)
            gt = c1.slider("Irradiance (plane of array, W/m²)", 0.0, 1600.0, 700.0, 10.0, help=rhelp("irradiance", "W/m²"))
            tm = (c1.slider("Module temperature (°C)", -15.0, 95.0, 45.0, 0.5, help=rhelp("module_temp", "°C"))
                  if "module_temp" in used else None)
            ta = (c2.slider("Air temperature (°C)", -15.0, 65.0, 30.0, 0.5, help=rhelp("ambient_temp", "°C"))
                  if "ambient_temp" in used else None)
            ws = (c2.slider("Wind speed (m/s)", 0.0, 45.0, 2.0, 0.1, help=rhelp("wind_speed", "m/s"))
                  if "wind_speed" in used else None)
            missing = [c for c in ("module_temp", "ambient_temp", "wind_speed") if c not in used]
            if missing:
                st.caption(f"This site's model was trained without {', '.join(missing)} (not in its data), so they "
                           "are not asked for. Nothing is imputed.")
            use_ts = st.checkbox("Add a timestamp (enables the time-aware model)")
            t1, t2 = st.columns(2)
            d = t1.date_input("Date", datetime(2010, 6, 15).date(), key="cond_date")
            tt = t2.time_input("Time (site local)", time(12, 0), step=600, key="cond_time")
            go = st.form_submit_button("Predict", type="primary", icon=":material/bolt:")
        st.caption("Try irradiance 50 (hard: below the validity floor), 1300 (soft: above the training range) or "
                   "1550 (hard: physically implausible).")
        if go:
            st.session_state["cond_result"] = predict_conditional(
                gt, tm, ta, ws, datetime.combine(d, tt) if use_ts else None, site_id=None if is_default else sid)
        if "cond_result" in st.session_state:
            render(st.session_state["cond_result"])

# --------------------------------------------------------------------------- short-horizon forecast
with tab_f:
    if not (is_default and same_site):
        st.info("The short-horizon forecasters are trained for the 2010 site and need that site's measured history. "
                + ("Train them for this site with `scripts/train_site.py --horizons 10 30 60`."
                   if not is_default and not has_model("forecast_h30", sid) else
                   "Load the 2010 dataset to use them."), icon=":material/schedule:")
    else:
        df = ds["clean"]
        t_col = df[CFG.TIME_COL]
        days = sorted(t_col.dt.date.unique())
        c1, c2, c3 = st.columns([2, 2, 3])
        day = c1.date_input("Date", days[len(days) // 2], min_value=days[0], max_value=days[-1], key="fc_day")
        day_rows = df.loc[t_col.dt.date == day]
        if day_rows.empty:
            st.info("No data on that date (a missing day). Pick another.", icon=":material/event_busy:")
        else:
            times = day_rows[CFG.TIME_COL].dt.strftime("%H:%M").tolist()
            default = min(range(len(times)), key=lambda i: abs(int(times[i][:2]) * 60 + int(times[i][3:]) - 720))
            t_str = c2.selectbox("Forecast origin t (site time)", times, index=default, key="fc_time")
            h = c3.segmented_control("Horizon", list(CFG.FORECAST_HORIZONS), default=30, required=True,
                                     format_func=lambda m: f"{m} min", key="fc_h")
            origin = pd.Timestamp(datetime.combine(day, datetime.strptime(t_str, "%H:%M").time()))
            target = origin + pd.Timedelta(minutes=h)
            cols = [c for c in (CFG.TIME_COL, "irradiance", CFG.TARGET, "module_temp", "ambient_temp", "wind_speed",
                                "is_trainable") if c in day_rows.columns]
            history = day_rows.loc[day_rows[CFG.TIME_COL] <= origin, cols]
            try:
                res = predict_forecast(history, h)
            except ValueError as exc:
                st.error(str(exc))
            else:
                hit = df.loc[t_col == target, CFG.TARGET]
                actual = float(hit.iloc[0]) if len(hit) and pd.notna(hit.iloc[0]) else None
                render(res, actual=actual, actual_label=f"Measured Pmax at t+{h}")
                if actual is None:
                    st.caption(f"No measured Pmax exists at {target:%H:%M} (no sample, or an instrument outage), so "
                               "there is nothing to compare against.")
                win = day_rows.loc[(day_rows[CFG.TIME_COL] >= origin - pd.Timedelta(minutes=90))
                                   & (day_rows[CFG.TIME_COL] <= target)]
                hist = win.loc[win[CFG.TIME_COL] <= origin, [CFG.TIME_COL, CFG.TARGET]].assign(series="measured history")
                pts = []
                if is_number(res.predicted_pmax):
                    pts.append({CFG.TIME_COL: target, CFG.TARGET: res.predicted_pmax, "series": "prediction"})
                if actual is not None:
                    pts.append({CFG.TIME_COL: target, CFG.TARGET: actual, "series": "measured at t+h"})
                band = pd.DataFrame({"start": [origin - pd.Timedelta(minutes=50)], "end": [origin]})
                scale = alt.Scale(domain=["measured history", "prediction", "measured at t+h"],
                                  range=["#2a78d6", "#eb6834", "#1baf7a"])
                layers = [
                    alt.Chart(band).mark_rect(opacity=0.12, color="#2a78d6").encode(x="start:T", x2="end:T"),
                    alt.Chart(hist).mark_line(point=True, strokeWidth=2).encode(
                        x=alt.X(f"{CFG.TIME_COL}:T", title="Site time"), y=alt.Y(f"{CFG.TARGET}:Q", title="Pmax (W)"),
                        color=alt.Color("series:N", scale=scale, title=None),
                        tooltip=[alt.Tooltip(f"{CFG.TIME_COL}:T", format="%H:%M"), CFG.TARGET]),
                ]
                if pts:
                    layers.append(alt.Chart(pd.DataFrame(pts)).mark_point(size=120, filled=True).encode(
                        x=f"{CFG.TIME_COL}:T", y=f"{CFG.TARGET}:Q",
                        color=alt.Color("series:N", scale=scale, title=None),
                        shape="series:N", tooltip=["series", alt.Tooltip(f"{CFG.TARGET}:Q", format=".1f")]))
                st.altair_chart(alt.layer(*layers).properties(height=300))
                st.caption("Shaded: the 50-minute lag window the forecaster reads. Gt at the target time is never used.")

# --------------------------------------------------------------------------- day-ahead
with tab_d:
    st.warning(TIER2_CAVEAT, icon=":material/info:")
    today = site_today()
    with st.form("dayahead"):
        c1, c2 = st.columns(2)
        d = c1.date_input("Date (site local)", today + timedelta(days=1), min_value=today,
                          max_value=today + timedelta(days=CFG.FORECAST_MAX_DAYS - 1), key="da_date")
        tt = c2.time_input("Time (site local, UTC+5:30)", time(12, 0), step=3600, key="da_time")
        st.caption("Location defaults to the selected site. A location with no registered model uses the physics "
                   "model (with the capacity given) and says so.")
        lat, lon, tilt, az, cap = site_inputs("da")
        go = st.form_submit_button("Get day-ahead prediction", type="primary", icon=":material/cloud_download:")
    if go:
        st.session_state["da_result"] = dayahead_cached(datetime.combine(d, tt).isoformat(), lat, lon, tilt, az,
                                                        cap, physics_only)
    res = st.session_state.get("da_result")
    if res is not None:
        st.markdown("**Forecast weather retrieved**")
        if is_number(res.inputs.gt):
            with st.container(horizontal=True):
                st.metric("Gt (plane of array)", f"{res.inputs.gt:.0f} W/m²", border=True)
                st.metric("Module temp (estimated)", f"{res.inputs.temp_mid_avg:.1f} °C", border=True)
                st.metric("Air temp", f"{res.inputs.tamb:.1f} °C", border=True)
                st.metric("Wind", f"{res.inputs.ws:.1f} m/s", border=True)
        else:
            st.caption("No forecast weather was retrieved.")
        render(res, title=f"Day-ahead for {res.inputs.timestamp:%Y-%m-%d %H:%M} site time")

# --------------------------------------------------------------------------- day profile
with tab_p:
    st.warning(TIER2_CAVEAT, icon=":material/info:")
    today = site_today()
    with st.form("profile"):
        d = st.date_input("Date (site local)", today + timedelta(days=1), min_value=today,
                          max_value=today + timedelta(days=CFG.FORECAST_MAX_DAYS - 1), key="pr_date")
        with st.expander("Location and capacity (defaults to the selected site)"):
            lat, lon, tilt, az, cap = site_inputs("pr")
        go = st.form_submit_button("Predict the day", type="primary", icon=":material/calendar_today:")
    if go:
        st.session_state["pr_result"] = profile_cached(pd.Timestamp(d).isoformat(), lat, lon, tilt, az, cap,
                                                       physics_only)
    if "pr_result" in st.session_state:
        prof, attrs, energy_text = st.session_state["pr_result"]
        # The energy figure ALWAYS travels with its exclusion statement (src.predict.format_energy).
        st.info(energy_text, icon=":material/battery_charging_full:")
        if attrs.get("error"):
            st.error(f"No profile: {attrs['error']}", icon=":material/cloud_off:")
        else:
            st.caption(f"Weather source: {attrs.get('weather_source')} · model **{attrs.get('model_name')}** · "
                       f"{attrs.get('site', '')}. {attrs.get('note', '')}")
            plot = prof.assign(time=pd.to_datetime(prof[CFG.TIME_COL]))
            base = alt.Chart(plot).encode(x=alt.X("time:T", title="Site time (hour midpoint)"))
            chart = alt.layer(
                base.mark_area(opacity=0.18, color="#2a78d6").encode(
                    y=alt.Y("interval_low:Q", title="Pmax (W)"), y2="interval_high:Q"),
                base.mark_line(point=True, strokeWidth=2, color="#2a78d6").encode(
                    y="predicted_pmax:Q",
                    tooltip=[alt.Tooltip("time:T", format="%H:%M"), alt.Tooltip("predicted_pmax:Q", format=".1f"),
                             alt.Tooltip("irradiance:Q", format=".0f")]),
            ).properties(height=320)
            st.altair_chart(chart)
            st.caption("Band: the Tier 2-based interval (a lower bound on real width). Gaps are hours below "
                       "100 W/m²: no prediction, and not counted in the energy total.")

            def num(v, nd=1, none="—"):
                return f"{v:.{nd}f}" if is_number(v) else none

            table = pd.DataFrame({
                "Time": pd.to_datetime(prof[CFG.TIME_COL]).dt.strftime("%H:%M"),
                "Irradiance POA (W/m²)": [num(v, 0) for v in prof["irradiance"]],
                "Air temp (°C)": [num(v) for v in prof["ambient_temp"]],
                "Wind (m/s)": [num(v) for v in prof["wind_speed"]],
                "Module temp est. (°C)": [num(v) for v in prof["module_temp"]],
                "Predicted Pmax (W)": [num(v, none="no prediction") for v in prof["predicted_pmax"]],
                "90 % interval (W)": [f"{lo:.1f} – {hi:.1f}" if is_number(lo) and is_number(hi) else "—"
                                      for lo, hi in zip(prof["interval_low"], prof["interval_high"])],
                "Expected error (W, extrapolated)": [num(v) for v in prof["expected_mae"]],
                "Out-of-domain reasons": [short_reasons(v) for v in prof["ood_reasons"]],
                "Counted in energy": prof["counted_in_energy"].map({True: "yes", False: "no"}),
            })
            st.dataframe(table, hide_index=True)

# --------------------------------------------------------------------------- physics
with tab_x:
    st.caption("PVWatts from the plant's specification alone — no history. On the 2010 module it is measurably "
               "worse than the trained model (see Model performance); it is what a new plant can use on day one.")
    pspec = physics_site or site
    with st.form("physics"):
        kind = st.segmented_control("Irradiance input", ["poa", "ghi"], default="poa", required=True, key="px_kind",
                                    format_func={"poa": "Plane-of-array (Gt)", "ghi": "Horizontal (GHI)"}.get)
        c1, c2, c3 = st.columns(3)
        g = c1.slider("Irradiance (W/m²)", 0.0, 1600.0, 700.0, 10.0, key="px_g")
        ta = c2.slider("Air temperature (°C)", -15.0, 65.0, 30.0, 0.5, key="px_ta")
        ws = c3.slider("Wind speed (m/s)", 0.0, 45.0, 2.0, 0.1, key="px_ws")
        t1, t2, t3 = st.columns(3)
        d = t1.date_input("Date", datetime(2010, 6, 15).date(), key="px_date", help="Needed to transpose GHI")
        tt = t2.time_input("Time (site local)", time(12, 0), step=600, key="px_time")
        gamma = t3.number_input("Temperature coefficient (1/°C)", -0.01, 0.0, CFG.PHYSICS_TEMP_COEFF, 0.0005,
                                format="%.4f", key="px_gamma")
        s1, s2, s3, s4, s5 = st.columns(5)
        plat = s1.number_input("Latitude (°)", -90.0, 90.0, float(pspec["latitude"]), 0.25, key="px_lat")
        plon = s2.number_input("Longitude (°)", -180.0, 180.0, float(pspec["longitude"]), 0.25, key="px_lon")
        ptilt = s3.number_input("Tilt (°)", 0.0, 90.0, float(pspec["tilt"]), 1.0, key="px_tilt")
        paz = s4.number_input("Azimuth (°)", 0.0, 360.0, float(pspec["azimuth"]), 5.0, key="px_az")
        pcap = s5.number_input("Rated capacity (W)", 1.0, 1e7, float(pspec["rated_capacity_w"]), 5.0, key="px_cap")
        go = st.form_submit_button("Predict with physics", type="primary", icon=":material/calculate:")
    if go:
        st.session_state["px_result"] = predict_physics(
            g, ta, ws, datetime.combine(d, tt), plat, plon, ptilt, paz, pcap, gamma, irradiance_is_poa=(kind == "poa"))
    if "px_result" in st.session_state:
        render(st.session_state["px_result"])
