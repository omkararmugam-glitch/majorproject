"""The interactive prediction tools, as components the Workspace pages compose.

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
                                                     site_id=None if sid == CFG.DEFAULT_SITE_ID else sid)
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
        res = predict_forecast(rows.loc[rows[CFG.TIME_COL] <= origin, cols], h)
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
    if actual is None:
        st.caption(f"No measured Pmax at {target:%H:%M}.")
    win = rows.loc[(rows[CFG.TIME_COL] >= origin - pd.Timedelta(minutes=90)) & (rows[CFG.TIME_COL] <= target)]
    hist = win.loc[win[CFG.TIME_COL] <= origin, [CFG.TIME_COL, CFG.TARGET]].assign(series="measured history")
    pts = ([{CFG.TIME_COL: target, CFG.TARGET: res.predicted_pmax, "series": "prediction"}] if fmt.ok(res.predicted_pmax)
           else []) + ([{CFG.TIME_COL: target, CFG.TARGET: actual, "series": "measured at t+h"}] if actual is not None else [])
    scale = alt.Scale(domain=["measured history", "prediction", "measured at t+h"],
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


# --------------------------------------------------------------------------- estimate a site with no data
EST_RESULT, EST_PLACE, EST_LABEL = "site_estimate_result", "site_estimate_place", "site_estimate_label"
PERIODS = {"Typical year (annual estimate)": "year", "Tomorrow (forecast)": "day", "Next 7 days (forecast)": "week"}
GENERIC_CAVEATS = ("This is a physics-based estimate", "No measurement from this plant was used")


def _location_value(text: str):
    try:
        lat, lon = (float(x) for x in text.split(","))
        return (lat, lon)
    except ValueError:
        return text.strip()


def estimate_site_view() -> None:
    from src.site_estimate import EFFICIENCY, EstimateError, LocationCandidates, SiteSpec, estimate_site
    with st.form("site_spec"):
        c1, c2 = st.columns(2)
        with c1:
            loc = st.text_input("Location", value=st.session_state.get(EST_PLACE, ""),
                                placeholder="Jaipur, Rajasthan  or  26.92, 75.79",
                                help="A place name ('name, state' narrows it) or latitude, longitude")
            by = st.radio("Size given as", ["Capacity", "Panel area"], horizontal=True)
            cap = st.number_input("Capacity (W DC)", min_value=0.0, value=5000.0, step=100.0)
            area = st.number_input("Panel area (m²)", min_value=0.0, value=25.0, step=1.0)
            tech = st.selectbox("Technology (used with panel area)", list(EFFICIENCY))
        with c2:
            period = st.selectbox("Period", list(PERIODS))
            set_geom = st.checkbox("Set tilt and azimuth myself",
                                   help="Otherwise tilt = |latitude| capped at 35°, azimuth facing the equator")
            tilt = st.number_input("Tilt (°)", min_value=0.0, max_value=90.0, value=25.0)
            az = st.number_input("Azimuth (°, 180 = south)", min_value=0.0, max_value=360.0, value=180.0)
            losses = st.slider("System losses", 0.0, 0.4, 0.14, 0.01, help="Soiling, wiring, inverter and mismatch")
        go = st.form_submit_button("Estimate", type="primary")
    if go:
        if not loc.strip():
            ui.notice("Enter a location.", "caution", "caution")
        else:
            spec = SiteSpec(_location_value(loc), capacity_w=cap if by == "Capacity" else None,
                            panel_area_m2=area if by == "Panel area" else None, technology=tech,
                            tilt_deg=tilt if set_geom else None, azimuth_deg=az if set_geom else None,
                            system_losses=losses)
            with st.spinner("Fetching weather and running PVWatts"):
                try:
                    st.session_state[EST_RESULT] = estimate_site(
                        spec, PERIODS[period], date.today() + timedelta(days=1) if PERIODS[period] != "year" else None)
                except EstimateError as exc:
                    st.session_state[EST_RESULT] = exc
    res = st.session_state.get(EST_RESULT)
    if res is None:
        return
    if isinstance(res, EstimateError):
        offline = res.code in ("weather_unavailable", "geocoding_unavailable", "weather_incomplete")
        (ui.error_state if offline else ui.empty_state)("No estimate", res.message,
                                                         "try again later." if offline else "correct the input above.",
                                                         glyph="offline" if offline else "empty")
        return
    if isinstance(res, LocationCandidates):
        ui.notice(f"Several places match '{res.query}'. Choose one, then press Estimate again.", "notice", "site")
        labels = [f"{c['name']}, {c['admin1']}, {c['country']} ({c['latitude']:.2f}, {c['longitude']:.2f})"
                  + (f", pop. {c['population']:,}" if c.get("population") else "") for c in res.candidates]
        pick = st.radio("Candidates", range(len(labels)), format_func=lambda i: labels[i], label_visibility="collapsed")
        if st.button("Use this place"):
            c = res.candidates[pick]
            st.session_state[EST_PLACE] = f"{c['latitude']:.4f}, {c['longitude']:.4f}"
            st.session_state[EST_LABEL] = (st.session_state[EST_PLACE], labels[pick].split(" (")[0])
            st.session_state.pop(EST_RESULT)
            st.rerun()
        return
    e = res
    loc_ = e.resolved_location
    picked = st.session_state.get(EST_LABEL)
    where = (", ".join(x for x in (loc_.get("name"), loc_.get("admin1"), loc_.get("country")) if x)
             or (picked[1] if picked and picked[0] == f"{loc_['lat']:.4f}, {loc_['lon']:.4f}" else "Coordinates"))
    st.subheader(f"{where} ({loc_['lat']:.4f}, {loc_['lon']:.4f})", anchor=False)
    left, right = st.columns([3, 2], gap="large")
    with left:
        items = []
        if e.annual_energy_kwh is not None:
            items += [ui.metric_tile("Annual energy", fmt.energy(e.annual_energy_kwh)),
                      ui.metric_tile("Specific yield", fmt.specific_yield(e.specific_yield_kwh_per_kwp))]
        items.append(ui.metric_tile("Mean daily energy" if e.period["kind"] != "day" else "Daily energy",
                                    fmt.energy(e.daily_energy_kwh)))
        ui.tiles(items)
        if e.monthly_energy_kwh:
            m = pd.DataFrame({"month": list(e.monthly_energy_kwh), "kWh": list(e.monthly_energy_kwh.values())})
            st.altair_chart(alt.Chart(m).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4,
                                                  color=token("accent")).encode(
                x=alt.X("month:O", sort=list(e.monthly_energy_kwh), title=None), y=alt.Y("kWh:Q", title="kWh per month"),
                tooltip=["month", alt.Tooltip("kWh:Q", format=",.1f")]).properties(height=240))
        h = pd.DataFrame(e.hourly_power_w)
        h["timestamp"] = pd.to_datetime(h["timestamp"])
        if e.period["kind"] == "year":
            h = h[h["timestamp"].dt.month == 6]
            st.caption("June of the typical year")
        st.altair_chart(alt.Chart(h).mark_line(strokeWidth=2, color=token("accent")).encode(
            x=alt.X("timestamp:T", title="Local standard time"), y=alt.Y("power_w:Q", title="Power (W)"),
            tooltip=[alt.Tooltip("timestamp:T", format="%d %b %H:%M"), alt.Tooltip("power_w:Q", format=",.1f")]
        ).properties(height=220))
    with right:
        st.markdown("**Assumptions**")
        ui.data_table(pd.DataFrame(e.assumptions)[["name", "value", "unit", "source", "why"]].astype(str))
        st.markdown(f"**Expected accuracy.** {e.expected_accuracy}")
        # the generic "suitable for planning" / "nothing checked here" lines restate the accuracy statement above
        for c in e.caveats:
            if not c.startswith(GENERIC_CAVEATS):
                st.markdown(f"- {c}")
    ui.note(f"{e.method} (pvlib) · weather {e.weather_source}, {e.period['start'][:10]} to {e.period['end'][:10]}")
