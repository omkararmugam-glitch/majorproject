from pathlib import Path
from streamlit.testing.v1 import AppTest

from app.components import pipeline as P


def test_site_survives_url_reload_and_programmatic_registration(monkeypatch):
    monkeypatch.setattr(P, "visible_sites", lambda: ["alpha", "beta"])
    monkeypatch.setattr(P, "site_option", lambda site: f"Plant {site}")
    code = """
import streamlit as st
from app.components import pipeline as P
P.init_state()
P.site_selector()
st.text(P.selected_site())
"""
    first = AppTest.from_string(code).run()
    first.selectbox[0].select("alpha").run()
    assert first.session_state[P.SITE_KEY] == "alpha"
    # AppTest has no browser to apply outgoing widget-to-URL updates. Assert the
    # native binding and simulate the resulting URL in a new session instead.
    assert first.selectbox[0].proto.query_param_key == "plant"
    fresh = AppTest.from_string(code)
    fresh.query_params["plant"] = "Plant alpha"
    fresh.run()
    assert not fresh.exception and fresh.session_state[P.SITE_KEY] == "alpha"
    fresh.session_state[P.SITE_KEY] = "beta"
    fresh.run()
    assert fresh.selectbox[0].value == "beta"
    invalid = AppTest.from_string(code)
    invalid.query_params["plant"] = "unregistered"
    invalid.run()
    assert not invalid.exception and invalid.session_state[P.SITE_KEY] is None
