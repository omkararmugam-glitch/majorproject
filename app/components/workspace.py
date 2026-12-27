"""Shared navigation for the solar workspace."""
from base64 import b64encode
from pathlib import Path

import streamlit as st

from app.components import agent, artifacts, backend, pipeline, ui

LOGO = b64encode((Path(__file__).parents[1] / "assets" / "logo.svg").read_bytes()).decode()
BRAND = f"""
<div class="gm-brand"><img alt="" width="56" src="data:image/svg+xml;base64,{LOGO}"><div><strong>GridMind AI</strong><small>Solar PV Forecasting<br>&amp; Decision Support</small></div></div>
"""


def sidebar(pages, current):
    st.html(Path(__file__).parents[1] / "assets" / "workspace.css")
    st.html(BRAND)
    with st.container(key="gm_nav", gap="small"):
        for page in pages[:6]:
            if page.title == current.title:
                with st.container(key="gm_current"):
                    st.page_link(page, width="stretch")
            else:
                st.page_link(page, width="stretch")
    with st.expander("More tools", icon=":material/apps:"):
        for page in pages[6:-2]:
            st.page_link(page, width="stretch")
    with st.container(key="gm_site"):
        st.caption("SELECTED SITE")
        pipeline.site_selector()
    st.page_link(pages[-2], width="stretch")
    with st.popover("System status", key="system_status", icon=":material/info:", width="stretch", on_change="rerun") as status:
        if status.open:
            sid = pipeline.selected_site()
            c = artifacts.corpus()
            q = agent.quota()
            ui.status_line(" · ".join([f"{c['docs']} docs" if c["docs"] else "corpus not built",
                                       artifacts.model_version(sid).split(",")[0], f"{q['left']} calls"]),
                           [*pipeline.site_flags(sid), *agent.status_flags(q), *backend.status_flags()])

