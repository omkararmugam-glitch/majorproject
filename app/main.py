"""GridMind AI solar workspace. Run with streamlit run app/main.py."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import logging  # noqa: E402

import streamlit as st  # noqa: E402

from app.components import demo_guard  # noqa: E402

demo_guard.install()


class _QuietWatcher(logging.Filter):
    """runOnSave's module watcher probes every module's path; lazy transformers submodules raise when probed and the
    watcher logs a full traceback for each. Noise, not an error: the module is simply not watched."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not str(record.msg).startswith("Examining the path of")


_watch_log = logging.getLogger("streamlit.watcher.local_sources_watcher")
if not any(isinstance(f, _QuietWatcher) for f in _watch_log.filters):
    _watch_log.addFilter(_QuietWatcher())

from app import theme  # noqa: E402
from app.components import failure, pipeline, workspace  # noqa: E402

st.set_page_config(page_title="GridMind AI", layout="wide", initial_sidebar_state="auto")
theme.inject_css()
pipeline.init_state()
st.session_state[failure.FAILURES] = []          # this run's failures only (the smoke test reads them)

PAGES = [
    st.Page("app_pages/overview.py", title="Overview", icon=":material/home:", default=True),
    st.Page("app_pages/sites.py", title="My Sites", icon=":material/location_on:"),
    st.Page("app_pages/data.py", title="Data Hub", icon=":material/database:"),
    st.Page("app_pages/forecast.py", title="Forecast", icon=":material/trending_up:"),
    st.Page("app_pages/copilot.py", title="AI Copilot", icon=":material/auto_awesome:"),
    st.Page("app_pages/reports.py", title="Reports", icon=":material/description:"),
    st.Page("app_pages/ask.py", title="Ask", icon=":material/forum:"),
    st.Page("app_pages/models.py", title="Models", icon=":material/model_training:"),
    st.Page("app_pages/knowledge.py", title="Knowledge base", icon=":material/menu_book:"),
    st.Page("app_pages/evaluation.py", title="Evaluation", icon=":material/analytics:"),
    st.Page("app_pages/rag_evaluation.py", title="RAG Evaluation", icon=":material/fact_check:"),
    st.Page("app_pages/settings.py", title="Settings", icon=":material/settings:"),
    st.Page("app_pages/states.py", title="State previews", url_path="states", visibility="hidden"),
]
page = st.navigation(PAGES, position="hidden")
with st.sidebar, failure.guard("Sidebar status", "The sidebar status could not be read"):
    workspace.sidebar(PAGES, page)

if page.title not in ("Overview", "Data Hub", "Forecast", "My Sites"):
    st.title(page.title, anchor=False)
with failure.guard(f"{page.title} page", f"The {page.title} page could not be shown"):
    page.run()
