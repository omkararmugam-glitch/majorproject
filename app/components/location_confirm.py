"""Sites: confirm the location of a site that already exists (created from its data). Not a way to create a site from a
place: it confirms fields on this one, recorded as edited by a person, and decides its tier again (src.ingestion.
pipeline.confirm_location): confirmed coordinates and a forecast source that answers make it T3."""
from __future__ import annotations

import streamlit as st

from app.components import ui

CONVENTIONS = ("pvlib (180 = south)", "Open-Meteo (0 = south)")


def render(site_id: str) -> None:
    from src.registry import site_metadata
    from src.site_state import has_geographic_coordinates
    m = site_metadata(site_id)
    have = has_geographic_coordinates(m)
    title = "Site location (confirmed)" if have else "Confirm this site's location (needed for tomorrow's forecast)"
    with st.container(border=True):
        st.markdown(f"**{title}**")
        if not have:
            ui.notice("This site has no location read from its file or confirmed by a person, so no weather can be "
                      "fetched for it and nothing can be forecast. Enter it here: it is recorded as confirmed by a "
                      "person, with the value it replaced.", "caution", "info")
        with st.form(f"loc_{site_id}"):
            c1, c2 = st.columns(2)
            lat = c1.number_input("Latitude (°)", -90.0, 90.0, value=_num(m.get("latitude")), format="%.4f")
            lon = c2.number_input("Longitude (°)", -180.0, 180.0, value=_num(m.get("longitude")), format="%.4f")
            c3, c4, c5 = st.columns(3)
            tilt = c3.number_input("Tilt (°, optional)", 0.0, 90.0, value=_num(m.get("tilt")), format="%.1f")
            az = c4.number_input("Azimuth (°, optional)", 0.0, 360.0, value=_num(m.get("azimuth")), format="%.1f")
            conv = c5.selectbox("Azimuth convention", CONVENTIONS, help="pvlib: 180 = south. Open-Meteo: 0 = south. "
                                "Stored as pvlib's; a wrong choice models the array facing the other way.")
            tz = st.text_input("Time zone (IANA name)", value=m.get("timezone") or "", placeholder="Asia/Kolkata")
            go = st.form_submit_button("Confirm location")
        if go:
            if lat is None or lon is None:
                ui.notice("Latitude and longitude are both needed.", "refused", "refused", "Not saved")
                return
            from src.ingestion.pipeline import confirm_location
            try:
                out = confirm_location(site_id, lat, lon, tilt=tilt, azimuth=az, azimuth_convention=conv,
                                       timezone=tz.strip() or None)
            except ValueError as exc:
                ui.notice(str(exc), "refused", "refused", "Not saved")
                return
            from app.components import pipeline as P
            P.predict_cache_clear()
            probe = out.get("probe") or {}
            if probe.get("needs_consent"):
                st.session_state[f"loc_consent@{site_id}"] = probe["needs_consent"]
            st.rerun()
        need = st.session_state.get(f"loc_consent@{site_id}")
        if need:
            from app.components.privacy import consent_box

            def again():
                from src.ingestion.pipeline import reclassify
                reclassify(site_id)
                st.session_state.pop(f"loc_consent@{site_id}", None)
            consent_box(need, f"loc_t3_{site_id}", on_allow=again)
        st.caption(f"Tier now: {m.get('tier') or 'not classified'}")


def _num(v):
    return None if v is None else float(v)
