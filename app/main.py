"""Solar PV assistant and dashboard — entry point, navigation and shared state.

Run from the project root:  streamlit run app/main.py

The chat is the front door (default page). The agent's trace and evaluation pages, and the four Part A
pages, are secondary navigation. The demo guard stops this process writing to artifacts/evaluation.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.components import demo_guard  # noqa: E402

demo_guard.install()

from app.components import agent, pipeline  # noqa: E402

st.set_page_config(page_title="Solar PV assistant", page_icon=":material/solar_power:", layout="wide")
pipeline.init_state()

PAGES = {
    "Assistant": [
        st.Page("pages/0_Ask.py", title="Ask", icon=":material/forum:", default=True),
        st.Page("pages/5_Trace.py", title="Trace", icon=":material/account_tree:"),
        st.Page("pages/6_Evaluation.py", title="Evaluation", icon=":material/science:"),
    ],
    "Part A — prediction pipeline": [
        st.Page("pages/1_Upload_and_Validate.py", title="Upload and validate", icon=":material/upload_file:"),
        st.Page("pages/2_EDA.py", title="EDA", icon=":material/insights:"),
        st.Page("pages/3_Predict.py", title="Predict", icon=":material/bolt:"),
        st.Page("pages/4_Model_Performance.py", title="Model performance", icon=":material/leaderboard:"),
    ],
    "Extension": [
        st.Page("pages/7_Estimate_a_site.py", title="Estimate a site", icon=":material/travel_explore:"),
    ],
}
page = st.navigation(PAGES, position="sidebar")

with st.sidebar:
    agent.sidebar_status()
    pipeline.site_selector()
    ds = pipeline.current()
    if ds is None:
        st.caption("No dataset loaded.")
    else:
        tier = ds["gate"]["tier"]
        label, color, icon = {
            pipeline.SAME_SITE: ("Same site: full pipeline", "green", ":material/check_circle:"),
            pipeline.DIFFERENT_SITE: ("Different site: train or use physics", "orange", ":material/location_off:"),
            pipeline.SCHEMA_INVALID: ("Invalid: pipeline disabled", "red", ":material/block:"),
        }[tier]
        st.caption(f"Dataset: **{ds['name']}**")
        st.badge(label, color=color, icon=icon)

st.title(page.title, anchor=False)
page.run()
