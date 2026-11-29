"""The interactive performance-model and forecast tools, as components the pages compose.

They call ``src`` and render; nothing is recomputed here. Colours come from theme tokens, numbers from ``fmt``.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta

import altair as alt
import pandas as pd
import streamlit as st

from app.components import activity, fmt, ui
from app.components import pipeline as P
from app.components import sitekey as K
from app.components.prediction_card import prediction_card
from app.theme import token
from src.config import CFG


def what_if(sid: str) -> None:
    """The performance model under conditions the user sets: one site's model, its domain states, nothing borrowed."""
    from src.predict import predict_conditional
    meta = P.model_metadata("conditional_env", sid)
    rng, used = meta["feature_ranges"], set(meta["features"])

    def rhelp(col, unit):
        r = rng.get(col)
        return None if not r else (f"Training range at this site {r['min']:.1f} to {r['max']:.1f} {unit}. The slider "
                                   "goes beyond it so out-of-domain behaviour can be tested: try 50, 1300 or 1550 W/m².")

    with st.form("conditional"):
        c1, c2 = st.columns(2)
        gt = c1.slider("Irradiance (plane of array, W/m²)", 0.0, 1600.0, 700.0, 10.0, help=rhelp("irradiance", "W/m²"))
        tm = c1.slider("Module temperature (°C)", -15.0, 95.0, 45.0, 0.5, help=rhelp("module_temp", "°C")) \
            if "module_temp" in used else None
        ta = c2.slider("Air temperature (°C)", -15.0, 65.0, 30.0, 0.5, help=rhelp("ambient_temp", "°C")) \
            if "ambient_temp" in used else None
        ws = c2.slider("Wind speed (m/s)", 0.0, 45.0, 2.0, 0.1, help=rhelp("wind_speed", "m/s")) \
            if "wind_speed" in used else None
        use_ts = st.checkbox("Add a timestamp (selects the time-aware performance model)")
        t1, t2 = st.columns(2)
        d = t1.date_input("Date", datetime(2010, 6, 15).date(), key="cond_date")
        tt = t2.time_input("Time (site local)", time(12, 0), step=600, key="cond_time")
        go = st.form_submit_button("Run the performance model", type="primary")
    slot = K.skey("cond_result", sid)
    if go:
        st.session_state[slot] = predict_conditional(gt, tm, ta, ws, datetime.combine(d, tt) if use_ts else None,
                                                     site_id=sid)
        activity.record_prediction(st.session_state[slot], site_id=sid)
    if slot in st.session_state:
        prediction_card(st.session_state[slot])


def short_horizon(ds: dict) -> None:
    from src.predict import predict_forecast
    df = ds["clean"]
    t_col = df[CFG.TIME_COL]
    days = sorted(t_col.dt.date.unique())
    c1, c2, c3 = st.columns([2, 2, 3])
    day = c1.date_input("Date", days[len(days) // 2], min_value=days[0], max_value=days[-1], key="fc_day")
    rows = df.loc[t_col.dt.date == day]
    if rows.empty:
        ui.empty_state("No data on that date", "The 2010 record has no samples for this day (a missing day).",
                       "pick another date.")
        return
    times = rows[CFG.TIME_COL].dt.strftime("%H:%M").tolist()
    default = min(range(len(times)), key=lambda i: abs(int(times[i][:2]) * 60 + int(times[i][3:]) - 720))
    t_str = c2.selectbox("Forecast origin t (site time)", times, index=default, key="fc_time")
    h = c3.segmented_control("Horizon", list(CFG.FORECAST_HORIZONS), default=30, required=True,
                             format_func=lambda m: f"{m} min", key="fc_h")
    origin = pd.Timestamp(datetime.combine(day, datetime.strptime(t_str, "%H:%M").time()))
    target = origin + pd.Timedelta(minutes=h)
    cols = [c for c in (CFG.TIME_COL, "irradiance", CFG.TARGET, "module_temp", "ambient_temp", "wind_speed",
                        "is_trainable") if c in rows.columns]
    try:
        res = predict_forecast(rows.loc[rows[CFG.TIME_COL] <= origin, cols], h, site_id=P.selected_site())
    except ValueError as exc:
        ui.notice(str(exc), "refused", "refused", "The forecaster cannot run for this origin")
        return
    hit = df.loc[t_col == target, CFG.TARGET]
    actual = float(hit.iloc[0]) if len(hit) and pd.notna(hit.iloc[0]) else None
    logged = (P.selected_site(), ds.get("name"), str(origin), h)
    if st.session_state.get(K.skey("fc_logged")) != logged:          # once per origin and horizon, not every rerun
        st.session_state[K.skey("fc_logged")] = logged
        activity.record_prediction(res, site_id=P.selected_site(), extra_inputs={"timestamp": str(target),
                                   "origin": str(origin), "dataset": ds.get("name")},
                                   actual=actual, actual_source="dataset (measured)" if actual is not None else None)
    prediction_card(res, actual=actual, actual_label=f"Measured Pmax at t+{h}")
    win = rows.loc[(rows[CFG.TIME_COL] >= origin - pd.Timedelta(minutes=90)) & (rows[CFG.TIME_COL] <= target)]
    hist = win.loc[win[CFG.TIME_COL] <= origin, [CFG.TIME_COL, CFG.TARGET]].assign(series="measured history")
    pts = ([{CFG.TIME_COL: target, CFG.TARGET: res.predicted_pmax, "series": "forecast"}] if fmt.ok(res.predicted_pmax)
           else []) + ([{CFG.TIME_COL: target, CFG.TARGET: actual, "series": "measured at t+h"}] if actual is not None else [])
    scale = alt.Scale(domain=["measured history", "forecast", "measured at t+h"],
                      range=[token("prov_data"), token("prov_model"), token("text")])
    layers = [alt.Chart(pd.DataFrame({"start": [origin - pd.Timedelta(minutes=50)], "end": [origin]}))
              .mark_rect(opacity=0.12, color=token("prov_data")).encode(x="start:T", x2="end:T"),
              alt.Chart(hist).mark_line(point=True, strokeWidth=2).encode(
                  x=alt.X(f"{CFG.TIME_COL}:T", title="Site time"), y=alt.Y(f"{CFG.TARGET}:Q", title="Pmax (W)"),
                  color=alt.Color("series:N", scale=scale, title=None),
                  tooltip=[alt.Tooltip(f"{CFG.TIME_COL}:T", format="%H:%M"), CFG.TARGET])]
    if pts:
        layers.append(alt.Chart(pd.DataFrame(pts)).mark_point(size=120, filled=True).encode(
            x=f"{CFG.TIME_COL}:T", y=f"{CFG.TARGET}:Q", color=alt.Color("series:N", scale=scale, title=None),
            shape="series:N", tooltip=["series", alt.Tooltip(f"{CFG.TARGET}:Q", format=".1f")]))
    st.altair_chart(alt.layer(*layers).properties(height=280))
