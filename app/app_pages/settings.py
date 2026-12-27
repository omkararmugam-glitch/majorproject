"""Privacy and AI preferences."""
import streamlit as st

from app.components import agent, privacy

st.subheader("Weather access")
privacy.settings_box()
st.caption("Test connectivity from this app without sharing site coordinates. Uses one weather request.")
if st.button("Check Open-Meteo connection", key="check_weather"):
    from src.weather import WeatherUnavailable
    from src.weather.client import check_connection
    try:
        with st.spinner("Contacting Open-Meteo..."):
            seconds = check_connection()
    except WeatherUnavailable as exc:
        if not privacy.handle(exc, "settings_weather"):
            st.warning(str(exc))
    else:
        st.success(f"Open-Meteo responded in {seconds:.2f} seconds. No site coordinates were sent.")
st.subheader("AI responses")
agent.cached_only_toggle("settings_cached_only")
st.caption("These AI preferences apply to this session. Weather permissions are saved on this machine.")

