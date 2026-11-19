"""Solar PV prediction dashboard — entry point, navigation and shared state.

Run from the project root:  streamlit run app/main.py

Part A pages live under "Part A"; Part B adds its own section to ``PAGES`` later, reusing the
same navigation, session state and components.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.components import pipeline  # noqa: E402

st.set_page_config(page_title="Solar PV prediction", page_icon=":material/solar_power:", layout="wide")
pipeline.init_state()

PAGES = {
    "Part A — prediction pipeline": [
        st.Page("pages/1_Upload_and_Validate.py", title="Upload and validate", icon=":material/upload_file:",
                default=True),
        st.Page("pages/2_EDA.py", title="EDA", icon=":material/insights:"),
        st.Page("pages/3_Predict.py", title="Predict", icon=":material/bolt:"),
        st.Page("pages/4_Model_Performance.py", title="Model performance", icon=":material/leaderboard:"),
    ],
}
page = st.navigation(PAGES, position="sidebar")

with st.sidebar:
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
