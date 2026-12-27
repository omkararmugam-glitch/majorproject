"""The coordinate-sharing notice and its off switch (src.privacy), on the existing pages: the Data page carries the
setting; wherever a weather request was held back, the notice says what would be sent, to whom and why, with a button
to allow it for that site. No new page and no navigation entry."""
from __future__ import annotations

import streamlit as st

from app.components import ui

LABELS = {"ask": "Ask for each site (default)", "always": "Always send, do not ask", "never": "Never send"}


def settings_box() -> None:
    """The off switch: ask / always / never, and the consents given so far."""
    from src import privacy as P
    with st.expander("Weather service and your site's coordinates", expanded=False):
        st.markdown("Weather for a site's forecast comes from **Open-Meteo** (open-meteo.com). A request sends the "
                    "site's **latitude and longitude** (and the dates and variables asked for), never measured data, "
                    "a file, the site's name or any account detail. By default nothing is sent for a site until you "
                    "allow it here or where the request was held back.")
        cur = P.mode()
        src = P.mode_source()
        if src.startswith("environment"):
            st.caption(f"Set by the {src}: change it there.")
        choice = st.radio("Sending coordinates to the weather service", list(LABELS), format_func=LABELS.get,
                          index=list(LABELS).index(cur), key="privacy_mode", disabled=src.startswith("environment"))
        if choice != cur and not src.startswith("environment"):
            P.set_mode(choice, who="user (Data page)")
            st.rerun()
        g = P._load().get("granted", [])
        if g:
            st.markdown("Allowed so far: " + "; ".join(f"({x['latitude']}, {x['longitude']}) to {x['host']} on "
                                                       f"{x['at'][:10]}" for x in g))
            if st.button("Forget every allowed site", key="privacy_forget"):
                P.revoke_all(who="user (Data page)")
                st.rerun()


def consent_box(notice: dict, key: str, on_allow=None) -> None:
    """What would be sent, to whom and why, BEFORE anything is sent; a button allows it for this site only."""
    from src import privacy as P
    if notice.get("mode") == "never":
        ui.notice(f"Not sent: sending coordinates to {notice['service']} is switched off ({notice['mode_source']}). "
                  "Switch it on under 'Weather service and your site's coordinates' on the Data page.",
                  "refused", "refused", "Coordinates not sent")
        return
    ui.notice(f"To get weather for this site, {notice['sent']} would be sent to **{notice['service']}** "
              f"({notice['url']}), for {notice['purpose']}. Not sent: {notice['not_sent']}. Nothing has been sent "
              "yet.", "caution", "caution", "Allow sending this site's coordinates?")
    c1, c2 = st.columns(2)
    if c1.button("Allow for this site", key=f"privacy_allow_{key}", type="primary"):
        P.grant(notice["host"], notice["latitude"], notice["longitude"], who="user (notice on the page)")
        if on_allow:
            on_allow()
        st.rerun()
    if c2.button("Don't send", key=f"privacy_deny_{key}"):
        st.session_state[f"privacy_denied_{key}"] = True
    if st.session_state.get(f"privacy_denied_{key}"):
        st.caption("Not sent. Weather-dependent outputs for this site stay unavailable, each saying why.")


def handle(exc: BaseException, key: str) -> bool:
    """For a ``WeatherUnavailable`` caught on a page: True (and the notice drawn) when it was held back by the
    coordinate-sharing setting; False for a genuine weather failure (the caller shows its own error)."""
    from src.privacy import needs_consent
    from src.weather.client import WeatherAccessDenied
    if isinstance(exc, WeatherAccessDenied):
        ui.error_state("Weather connection blocked", str(exc),
                       "Run Streamlit with outbound HTTPS access to api.open-meteo.com. "
                       "Your upload and model are unchanged.", glyph="offline")
        return True
    n = needs_consent(exc)
    if n is None:
        return False
    consent_box(n, key)
    return True
