"""Solar PV assistant: entry point, the three zones, the status strip and the limitations footer.

Run from the project root:  streamlit run app/main.py

    ASK         one conversational surface; the router decides what runs (no capability tabs)
    WORKSPACE   onboarding a site: Sites, Data, Models, Knowledge base
    ASSURANCE   for a reviewer: Evaluation, Limitations, Run log

Pages live in app/app_pages/ (not pages/, which Streamlit would also auto-discover). Each page is a render()
function, so the footer always draws after it. The demo guard stops this process writing to artifacts/evaluation.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.components import demo_guard  # noqa: E402

demo_guard.install()

from app import theme  # noqa: E402
from app.components import agent, artifacts, pipeline, ui  # noqa: E402

st.set_page_config(page_title="Solar PV assistant", layout="wide")
theme.inject_css()
pipeline.init_state()

PAGES = {
    "Ask": [st.Page("app_pages/ask.py", title="Ask", default=True)],
    "Workspace": [
        st.Page("app_pages/sites.py", title="Sites"),
        st.Page("app_pages/data.py", title="Data"),
        st.Page("app_pages/models.py", title="Models"),
        st.Page("app_pages/knowledge.py", title="Knowledge base"),
    ],
    "Assurance": [
        st.Page("app_pages/evaluation.py", title="Evaluation"),
        st.Page("app_pages/limitations.py", title="Limitations"),
        st.Page("app_pages/runlog.py", title="Run log"),
        st.Page("app_pages/states.py", title="State previews", url_path="states", visibility="hidden"),
    ],
}
page = st.navigation(PAGES, position="sidebar")

with st.sidebar:
    pipeline.site_selector()
    sid = pipeline.selected_site()
    ds = pipeline.current()
    data = "none loaded" if ds is None else {
        pipeline.SAME_SITE: "2010 site", pipeline.DIFFERENT_SITE: "different site",
        pipeline.SCHEMA_INVALID: "rejected", pipeline.MAPPING_PENDING: "needs an answer"}[ds["gate"]["tier"]]
    c = artifacts.corpus()
    ui.status_strip([("Site", sid), ("Model version", artifacts.model_version(sid).split(",")[0]),
                     ("Corpus", f"{c['docs']} docs, {c['built'][:10]}" if c["docs"] else "not built"),
                     *agent.status_rows(), ("Dataset", data)])

st.title(page.title, anchor=False)
page.run()
ui.limitations_bar()
