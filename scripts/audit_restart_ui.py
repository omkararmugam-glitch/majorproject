"""Drive the real Copilot page using local Ollama and an isolated copy of saved history."""
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.audit_restart import OUT, SID, stamp
from app.components import activity
from streamlit.testing.v1 import AppTest

OUT.mkdir(exist_ok=True)
before = stamp()
history = OUT / "ui-history.db"
with closing(sqlite3.connect(activity.db_path().resolve().as_uri() + "?mode=ro", uri=True)) as source:
    with closing(sqlite3.connect(history)) as target:
        source.backup(target)
os.environ[activity.DB_ENV] = str(history)
os.environ["SOLAR_COORDINATE_SHARING"] = "never"
os.environ["GRIDMIND_TRACE_DIR"] = str(OUT / "ui-traces")
os.environ["GRIDMIND_AUDIT_DB_URL"] = "sqlite:///" + (OUT / "ui-audit.db").as_posix()
app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=120)
app.query_params["site"] = SID
app.run()
app.switch_page("app_pages/copilot.py").run()
assert not app.exception and not app.session_state["_ui_failures"]
engine = next(widget for widget in app.selectbox if widget.label == "Answer engine")
assert engine.value == "Local Ollama"
assert app.session_state["copilot_dataset"] == SID
records = []
for question, values in [
    ("What generation does the latest Colorado forecast predict, and what period does it cover?", ["3.156"]),
    ("How does the Colorado model compare with PVWatts and previous-day prediction?", ["7.456", "11.089", "123.323"])]:
    started = time.perf_counter()
    app.chat_input[0].set_value(question).run()
    assert not app.exception and not app.session_state["_ui_failures"]
    result = app.session_state["copilot_turns"][-1]["result"]
    assert result["status"] == "answered" and all(value in result["answer"] for value in values)
    assert "Explanation" in result["answer"] and result["data"]["verification"]["ok"]
    assert result["data"]["explanation"]["method"] == "local_llm"
    records.append(dict(question=question, passed=True, ms=round(1000*(time.perf_counter()-started),2),
                        explanation_cached=result["data"]["explanation"].get("cached",False),
                        answer=result["answer"]))
assert stamp() == before
(OUT / "copilot-ui.json").write_text(json.dumps(dict(engine=engine.value, selected_site=SID, cases=records,
    no_ui_failures=True, model_and_data_unchanged=True), indent=2), encoding="utf8")
print("Real Copilot UI: both questions, checked local LLM explanations and evidence rendering PASS")
