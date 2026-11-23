"""Estimate a site: generation for a plant with no historical data (src.site_estimate). Not an agent tool."""
from datetime import date, timedelta

import altair as alt
import pandas as pd
import streamlit as st

from src.site_estimate import EFFICIENCY, EstimateError, LocationCandidates, SiteSpec, estimate_site

RESULT, PLACE, LABEL = "site_estimate_result", "site_estimate_place", "site_estimate_label"
PERIODS = {"Typical year (annual estimate)": "year", "Tomorrow (forecast)": "day", "Next 7 days (forecast)": "week"}

st.caption("For a plant with no measurements: a physics (PVWatts) estimate from a location and a few "
           "specifications. Every assumption is listed beside the result. Unvalidated outside the 2010 site.")


def location_value(text: str):
    """'lat, lon' -> coordinates; anything else is a place name."""
    try:
        lat, lon = (float(x) for x in text.split(","))
        return (lat, lon)
    except ValueError:
        return text.strip()


with st.form("site_spec"):
    c1, c2 = st.columns(2)
    with c1:
        loc = st.text_input("Location", value=st.session_state.get(PLACE, ""), placeholder="Jaipur, Rajasthan  or  26.92, 75.79",
                            help="A place name ('name, state' narrows it) or latitude, longitude")
        by = st.radio("Size given as", ["Capacity", "Panel area"], horizontal=True)
        cap = st.number_input("Capacity (W DC)", min_value=0.0, value=5000.0, step=100.0)
        area = st.number_input("Panel area (m²)", min_value=0.0, value=25.0, step=1.0)
        tech = st.selectbox("Technology (used with panel area)", list(EFFICIENCY))
    with c2:
        period = st.selectbox("Period", list(PERIODS))
        set_geom = st.checkbox("Set tilt and azimuth myself", help="Otherwise tilt = |latitude| capped at 35°, "
                               "azimuth facing the equator")
        tilt = st.number_input("Tilt (°)", min_value=0.0, max_value=90.0, value=25.0)
        az = st.number_input("Azimuth (°, 180 = south)", min_value=0.0, max_value=360.0, value=180.0)
        losses = st.slider("System losses", 0.0, 0.4, 0.14, 0.01, help="Soiling, wiring, inverter and mismatch")
    go = st.form_submit_button("Estimate", type="primary", icon=":material/solar_power:")

if go:
    if not loc.strip():
        st.warning("Enter a location.")
    else:
        spec = SiteSpec(location_value(loc), capacity_w=cap if by == "Capacity" else None,
                        panel_area_m2=area if by == "Panel area" else None, technology=tech,
                        tilt_deg=tilt if set_geom else None, azimuth_deg=az if set_geom else None, system_losses=losses)
        with st.spinner("Fetching weather and running PVWatts"):
            try:
                st.session_state[RESULT] = estimate_site(spec, PERIODS[period],
                                                         date.today() + timedelta(days=1) if PERIODS[period] != "year"
                                                         else None)
            except EstimateError as exc:
                st.session_state[RESULT] = exc

res = st.session_state.get(RESULT)
if res is None:
    st.stop()

if isinstance(res, EstimateError):
    st.warning(f"**No estimate.** {res.message}", icon=":material/cloud_off:")
    st.stop()

if isinstance(res, LocationCandidates):
    st.info(f"**Several places match '{res.query}'.** Choose one, then press Estimate again.", icon=":material/place:")
    labels = [f"{c['name']}, {c['admin1']}, {c['country']} ({c['latitude']:.2f}, {c['longitude']:.2f})"
              + (f", pop. {c['population']:,}" if c.get("population") else "") for c in res.candidates]
    pick = st.radio("Candidates", range(len(labels)), format_func=lambda i: labels[i], label_visibility="collapsed")
    if st.button("Use this place", icon=":material/check:"):
        c = res.candidates[pick]
        st.session_state[PLACE] = f"{c['latitude']:.4f}, {c['longitude']:.4f}"
        st.session_state[LABEL] = (f"{c['latitude']:.4f}, {c['longitude']:.4f}", labels[pick].split(" (")[0])
        st.session_state.pop(RESULT)
        st.rerun()
    st.stop()

e = res
loc_ = e.resolved_location
picked = st.session_state.get(LABEL)
where = (", ".join(x for x in (loc_.get("name"), loc_.get("admin1"), loc_.get("country")) if x)
         or (picked[1] + " (chosen from the candidates)" if picked and picked[0] == f"{loc_['lat']:.4f}, {loc_['lon']:.4f}"
             else "Coordinates"))
st.subheader(f"{where} ({loc_['lat']:.4f}, {loc_['lon']:.4f})", anchor=False)

left, right = st.columns([3, 2], gap="large")
with left:
    with st.container(horizontal=True):
        if e.annual_energy_kwh is not None:
            st.metric("Annual energy", f"{e.annual_energy_kwh:,.0f} kWh", border=True)
            st.metric("Specific yield", f"{e.specific_yield_kwh_per_kwp:,.0f} kWh/kWp", border=True)
        st.metric("Mean daily energy" if e.period["kind"] != "day" else "Daily energy",
                  f"{e.daily_energy_kwh:,.2f} kWh", border=True)
    if e.monthly_energy_kwh:
        m = pd.DataFrame({"month": list(e.monthly_energy_kwh), "kWh": list(e.monthly_energy_kwh.values())})
        st.altair_chart(alt.Chart(m).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color="#2a78d6").encode(
            x=alt.X("month:O", sort=list(e.monthly_energy_kwh), title=None), y=alt.Y("kWh:Q", title="kWh per month"),
            tooltip=["month", alt.Tooltip("kWh:Q", format=",.0f")]).properties(height=260))
    h = pd.DataFrame(e.hourly_power_w)
    h["timestamp"] = pd.to_datetime(h["timestamp"])
    if e.period["kind"] == "year":                       # 8760 hours are unreadable: June as an example
        h = h[h["timestamp"].dt.month == 6]
        st.caption("Hourly profile, June of the typical year:")
    st.altair_chart(alt.Chart(h).mark_line(strokeWidth=2, color="#2a78d6").encode(
        x=alt.X("timestamp:T", title="Local standard time"), y=alt.Y("power_w:Q", title="Power (W)"),
        tooltip=[alt.Tooltip("timestamp:T", format="%d %b %H:%M"), alt.Tooltip("power_w:Q", format=",.0f")]
    ).properties(height=240))
    st.map(pd.DataFrame({"lat": [loc_["lat"]], "lon": [loc_["lon"]]}), zoom=5, height=220)

with right:
    st.markdown("**Assumptions behind these numbers**")
    st.dataframe(pd.DataFrame(e.assumptions)[["name", "value", "unit", "source", "why"]].astype(str), hide_index=True,
                 column_config={"why": st.column_config.TextColumn(width="medium")})
    st.markdown("**What this estimate is, and is not**")
    for c in e.caveats:
        st.markdown(f"- {c}")
    st.markdown(f"**Expected accuracy.** {e.expected_accuracy}")
    st.caption(f"Method: {e.method}; weather: {e.weather_source}; {e.period['start'][:10]} to {e.period['end'][:10]}.")
