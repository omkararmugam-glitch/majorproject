"""Solar PV assistant: entry point, flat navigation and the one-line sidebar status.

Run from the project root:  streamlit run app/main.py

Six pages, no sections: Ask (landing), Sites, Data, Models, Knowledge base, Evaluation. Constraints appear where
they apply; the full list and the run provenance sit at the bottom of Evaluation.

Pages live in app/app_pages/ (not pages/, which Streamlit would also auto-discover). The demo guard stops this
process writing to artifacts/evaluation.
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

PAGES = [
    st.Page("app_pages/ask.py", title="Ask", default=True),
    st.Page("app_pages/sites.py", title="Sites"),
    st.Page("app_pages/data.py", title="Data"),
    st.Page("app_pages/models.py", title="Models"),
    st.Page("app_pages/knowledge.py", title="Knowledge base"),
    st.Page("app_pages/copilot.py", title="Knowledge Copilot"),
    st.Page("app_pages/evaluation.py", title="Evaluation"),
    st.Page("app_pages/rag_evaluation.py", title="RAG Evaluation"),
    st.Page("app_pages/states.py", title="State previews", url_path="states", visibility="hidden"),
]
page = st.navigation(PAGES, position="sidebar")

with st.sidebar:
    pipeline.site_selector()
    sid = pipeline.selected_site()
    c = artifacts.corpus()
    q = agent.quota()
    ui.status_line(" · ".join([f"{c['docs']} docs" if c["docs"] else "corpus not built",
                               artifacts.model_version(sid).split(",")[0], f"{q['left']} calls"]),
                   [*pipeline.site_flags(sid), *agent.status_flags(q)])

st.title(page.title, anchor=False)
page.run()
