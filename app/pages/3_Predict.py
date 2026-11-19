from datetime import datetime, time, timedelta

import altair as alt
import pandas as pd
import streamlit as st

from app.components import pipeline as P
from app.components.prediction_card import is_number, render, short_reasons
from src.config import CFG
from src.predict import (format_energy, predict_conditional, predict_day_profile, predict_dayahead,
                         predict_forecast, timed_conditional_model)

ds = P.require_dataset(need_clean=True, need_same_site=True)
if ds is None:
    st.stop()


# --------------------------------------------------------------------------- cached calls into src.predict
@st.cache_data(ttl=900, show_spinner="Fetching forecast weather and predicting…", max_entries=64)
def dayahead_cached(ts_iso: str, lat: float, lon: float, tilt: float, az: float):
    return predict_dayahead(pd.Timestamp(ts_iso), lat, lon, tilt, az)


@st.cache_data(ttl=900, show_spinner="Fetching the day's forecast and predicting every hour…", max_entries=32)
def profile_cached(date_iso: str, lat: float, lon: float, tilt: float, az: float):
    prof = predict_day_profile(pd.Timestamp(date_iso), lat, lon, tilt, az)
    return prof, dict(prof.attrs), format_energy(prof)


def site_inputs(prefix: str) -> tuple[float, float, float, float]:
    c = st.columns(4)
    lat = c[0].number_input("Latitude (°)", -90.0, 90.0, float(CFG.SITE_LATITUDE_DEG), 0.25, key=f"{prefix}_lat")
    lon = c[1].number_input("Longitude (°)", -180.0, 180.0, float(CFG.SITE_LONGITUDE_DEG), 0.25, key=f"{prefix}_lon")
    tilt = c[2].number_input("Tilt (°)", 0.0, 90.0, float(CFG.ARRAY_TILT_DEG), 1.0, key=f"{prefix}_tilt")
    az = c[3].number_input("Azimuth (°, 180 = south)", 0.0, 360.0, float(CFG.ARRAY_AZIMUTH_DEG), 5.0,
                           key=f"{prefix}_az")
    return lat, lon, tilt, az


def site_today():
    return (pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=CFG.SITE_UTC_OFFSET_HOURS)).date()


tier2 = P.model_metadata(timed_conditional_model()).get("tier2", {})
tier2_mae = tier2.get("reliability_by_input_regime", {}).get("global", {}).get("mae")
TIER2_CAVEAT = ("**Day-ahead accuracy is unvalidated.** It cannot be measured on the 2010 data. The closest "
                "measurable proxy, the same model driven by ERA5 reanalysis weather (Tier 2), has a held-out "
                + (f"MAE of {tier2_mae:.1f} W" if is_number(tier2_mae) else "error stored in the model metadata")
                + ", and that is a **lower bound**: real forecasts are worse than reanalysis. Every error figure "
                  "below is therefore marked extrapolated.")

tab_c, tab_f, tab_d, tab_p = st.tabs(["Conditional", "Short-horizon forecast", "Day-ahead", "Day profile"])

# --------------------------------------------------------------------------- conditional
with tab_c:
    rng = P.model_metadata("conditional_env")["feature_ranges"]

    def rhelp(col, unit):
        return f"Training range {rng[col]['min']:.1f} – {rng[col]['max']:.1f} {unit}. The slider goes beyond it " \
               "so out-of-domain behaviour can be tested."

    with st.form("conditional"):
        c1, c2 = st.columns(2)
        gt = c1.slider("Gt — plane-of-array irradiance (W/m²)", 0.0, 1600.0, 700.0, 10.0, help=rhelp("Gt", "W/m²"))
        tm = c1.slider("Temp_Mid_avg — module temperature (°C)", -15.0, 95.0, 45.0, 0.5,
                       help=rhelp("Temp_Mid_avg", "°C"))
        ta = c2.slider("Tamb — air temperature (°C)", -15.0, 65.0, 30.0, 0.5, help=rhelp("Tamb", "°C"))
        ws = c2.slider("WS — wind speed (m/s)", 0.0, 45.0, 2.0, 0.1, help=rhelp("WS", "m/s"))
        use_ts = st.checkbox("Add a timestamp (enables the time-aware model)")
        t1, t2 = st.columns(2)
        d = t1.date_input("Date", datetime(2010, 6, 15).date(), key="cond_date")
        tt = t2.time_input("Time (site local, UTC+5:30)", time(12, 0), step=600, key="cond_time")
        go = st.form_submit_button("Predict", type="primary", icon=":material/bolt:")
    st.caption("Try Gt = 50 (hard: below the validity floor), Gt = 1300 (soft: above training range) or "
               "Gt = 1550 (hard: physically implausible).")
    if go:
        st.session_state["cond_result"] = predict_conditional(gt, tm, ta, ws,
                                                              datetime.combine(d, tt) if use_ts else None)
    if "cond_result" in st.session_state:
        render(st.session_state["cond_result"])

# --------------------------------------------------------------------------- short-horizon forecast
with tab_f:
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
        cols = [CFG.TIME_COL, "Gt", CFG.TARGET, "Temp_Mid_avg", "Tamb", "WS", "is_trainable"]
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
                    x=f"{CFG.TIME_COL}:T", y=f"{CFG.TARGET}:Q", color=alt.Color("series:N", scale=scale, title=None),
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
        st.caption("Location defaults to the site inferred from the data (not supplied with it).")
        lat, lon, tilt, az = site_inputs("da")
        go = st.form_submit_button("Get day-ahead prediction", type="primary", icon=":material/cloud_download:")
    if go:
        st.session_state["da_result"] = dayahead_cached(datetime.combine(d, tt).isoformat(), lat, lon, tilt, az)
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
        with st.expander("Location (defaults to the inferred site)"):
            lat, lon, tilt, az = site_inputs("pr")
        go = st.form_submit_button("Predict the day", type="primary", icon=":material/calendar_today:")
    if go:
        st.session_state["pr_result"] = profile_cached(pd.Timestamp(d).isoformat(), lat, lon, tilt, az)
    if "pr_result" in st.session_state:
        prof, attrs, energy_text = st.session_state["pr_result"]
        # The energy figure ALWAYS travels with its exclusion statement (src.predict.format_energy).
        st.info(energy_text, icon=":material/battery_charging_full:")
        if attrs.get("error"):
            st.error(f"Forecast unavailable: {attrs['error']}", icon=":material/cloud_off:")
        else:
            st.caption(f"Weather source: {attrs.get('weather_source')} · model {attrs.get('model_name')} · "
                       f"{attrs.get('site', '')}. {attrs.get('note', '')}")
            plot = prof.assign(time=pd.to_datetime(prof["time"]))
            base = alt.Chart(plot).encode(x=alt.X("time:T", title="Site time (hour midpoint)"))
            chart = alt.layer(
                base.mark_area(opacity=0.18, color="#2a78d6").encode(
                    y=alt.Y("interval_low:Q", title="Pmax (W)"), y2="interval_high:Q"),
                base.mark_line(point=True, strokeWidth=2, color="#2a78d6").encode(
                    y="predicted_pmax:Q",
                    tooltip=[alt.Tooltip("time:T", format="%H:%M"), alt.Tooltip("predicted_pmax:Q", format=".1f"),
                             alt.Tooltip("Gt:Q", format=".0f")]),
            ).properties(height=320)
            st.altair_chart(chart)
            st.caption("Band: the Tier 2-based interval (a lower bound on real width). Gaps are hours below "
                       "100 W/m²: no prediction, and not counted in the energy total.")
            def num(v, nd=1, none="—"):
                return f"{v:.{nd}f}" if is_number(v) else none

            table = pd.DataFrame({
                "Time": pd.to_datetime(prof["time"]).dt.strftime("%H:%M"),
                "Gt (W/m²)": [num(v, 0) for v in prof["Gt"]],
                "Air temp (°C)": [num(v) for v in prof["Tamb"]],
                "Wind (m/s)": [num(v) for v in prof["WS"]],
                "Module temp est. (°C)": [num(v) for v in prof["Temp_Mid_avg"]],
                "Predicted Pmax (W)": [num(v, none="no prediction") for v in prof["predicted_pmax"]],
                "90 % interval (W)": [f"{lo:.1f} – {hi:.1f}" if is_number(lo) and is_number(hi) else "—"
                                      for lo, hi in zip(prof["interval_low"], prof["interval_high"])],
                "Expected error (W, extrapolated)": [num(v) for v in prof["expected_mae"]],
                "Out-of-domain reasons": [short_reasons(v) for v in prof["ood_reasons"]],
                "Counted in energy": prof["counted_in_energy"].map({True: "yes", False: "no"}),
            })
            st.dataframe(table, hide_index=True)
