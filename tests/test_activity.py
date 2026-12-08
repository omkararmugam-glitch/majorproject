"""Activity history: the store (app.components.activity) and its three surfaces (Ask, Sites, Knowledge base).
Every test uses a temporary database; the store never writes under artifacts/evaluation."""
import json
import sqlite3
import time
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.components import activity as ACT
from src.contracts import FeatureVector, OODReason, PredictionMode, PredictionResult, WeatherSource

ROOT = Path(__file__).resolve().parents[1]
MAIN = str(ROOT / "app" / "main.py")
TRACES = ROOT / "artifacts" / "evaluation" / "traces" / "dev" / "full"


@pytest.fixture(autouse=True)
def db(monkeypatch, tmp_path):
    path = tmp_path / "activity.db"
    monkeypatch.setenv(ACT.DB_ENV, str(path))
    return path


def _saved_turn(qid: str) -> dict:
    f = TRACES / f"{qid}.json"
    if not f.exists():
        pytest.skip("saved Phase 7 traces not present")
    d = json.loads(f.read_text(encoding="utf-8"))
    return {"question": d["question"], "kind": "ok", "out": d["result"]["graph"], "calls": d["calls"],
            "error": "", "at": time.time()}


def _result(gt, pmax, reasons=(), ts="2026-12-01 12:00:00", interval=(150.0, 170.0), mae=5.0, in_domain=True):
    return PredictionResult(predicted_pmax=pmax, mode=PredictionMode.CONDITIONAL, horizon_minutes=0,
                            inputs=FeatureVector(gt, 45.0, 30.0, 2.0, pd.Timestamp(ts)), model_name="m",
                            model_version="1.0.0", in_domain=in_domain, ood_reasons=list(reasons), expected_mae=mae,
                            prediction_interval=interval, weather_source=WeatherSource.FORECAST)


def _record(turn):
    return ACT.record_turn(turn, site_id="hit_2010", model_version="llm", corpus_version="c1")


# --------------------------------------------------------------------------- store
def test_created_on_first_use_with_the_schema(db):
    assert not db.exists()
    assert ACT.recent_queries() == [] and db.exists()
    con = sqlite3.connect(db)
    for table, cols in ACT.COLUMNS.items():
        assert {r[1] for r in con.execute(f"PRAGMA table_info({table})")} == set(cols), table
    spec = {"queries": "id ts site_id question route route_rationale outcome abstain_code confidence n_claims "
                       "n_verified evidence_ids answer_text calls tokens latency_ms model_version corpus_version trace_id",
            "predictions": "id ts site_id mode inputs predicted_pmax interval_low interval_high expected_mae extrapolated "
                           "in_domain ood_reasons weather_source model_name model_version actual_pmax actual_source",
            "ingestions": "id ts doc_id filename title publisher year tier family pages chunks status reason corpus_version"}
    for table, cols in spec.items():
        assert set(cols.split()) <= set(ACT.COLUMNS[table])


def test_corrupt_database_is_recreated_empty(db):
    db.write_bytes(b"this is not a sqlite database" * 100)
    assert ACT.recent_queries() == []                     # no exception, carries on
    assert ACT.record_prediction(_result(800, 160.0), site_id="s") == 1
    assert list(db.parent.glob("activity.db.corrupt-*"))


def test_store_refuses_artifacts_evaluation(monkeypatch):
    monkeypatch.setenv(ACT.DB_ENV, str(ACT.EVALUATION / "activity.db"))
    assert ACT.record_prediction(_result(800, 160.0), site_id="s") is None
    assert not (ACT.EVALUATION / "activity.db").exists()


def test_completed_query_stores_evidence_ids_not_passages_and_reopens_from_the_store(monkeypatch):
    turn = _saved_turn("T1-06")
    qid = _record(turn)
    con = sqlite3.connect(ACT.db_path())
    row = dict(zip([c[0] for c in con.execute("SELECT * FROM queries").description],
                   con.execute("SELECT * FROM queries").fetchone()))
    assert row["outcome"] in ACT.OUTCOMES and row["route"] and row["trace_id"]
    refs = json.loads(row["evidence_ids"])
    doc = [r for r in refs if r["type"] == "doc"]
    assert doc and all("::" in r["ref"] for r in doc)
    passage = next(e["content"] for e in turn["out"]["answer"]["evidence"] if e["type"] == "doc")
    assert passage[:80] not in row["trace"]               # passage text lives only in the chunk store

    import src.agents.graph as G
    monkeypatch.setattr(G, "run", lambda *a, **k: pytest.fail("reopening re-ran the pipeline"))
    back = ACT.load_turn(qid)
    assert back["from_history"] and back["question"] == turn["question"]
    got = next(e["content"] for e in back["out"]["answer"]["evidence"] if e["type"] == "doc")
    assert got == passage                                   # re-read from the chunk store by chunk_id


def test_api_failure_is_an_error_never_an_abstention():
    failed = {"question": "q", "kind": "llm_error", "out": None, "calls": [], "error": "Synthesis failed", "at": 1.0}
    crashed = {"question": "q", "kind": "failure", "out": None, "calls": [], "error": "RuntimeError: x", "at": 1.0}
    assert _record(failed) is None and _record(crashed) is None
    assert ACT.recent_queries() == [] and ACT.count_errors() == 2
    assert ACT.outcome_of({"status": "abstained", "abstain_code": "LLM_UNAVAILABLE"}) is None
    assert ACT.outcome_of({"status": "error"}) is None
    for kind in ("held_out", "not_cached"):                 # never sent: neither a question nor an error
        assert _record({"question": "q", "kind": kind, "out": None, "calls": [], "error": "", "at": 1.0}) is None
    assert ACT.count_errors() == 2 and ACT.session_stats(1)["asked"] == 0


def test_abstentions_are_recorded_and_counted():
    turn = _saved_turn("T6-04")
    _record(turn)
    s = ACT.session_stats(1)
    assert s["asked"] == 1 and s["abstained"] == 1 and s["abstention_rate"] == 1.0
    r = ACT.recent_queries()[0]
    assert r["outcome"] == "abstained" and r["abstain_code"].startswith("A")


def test_clear_history_removes_questions_only():
    _record(_saved_turn("T1-06"))
    ACT.record_prediction(_result(800, 160.0), site_id="s")
    assert ACT.clear_queries() == 1
    assert ACT.recent_queries() == [] and ACT.count_predictions("s") == 1


def test_hard_out_of_domain_is_stored_without_a_number():
    ACT.record_prediction(_result(50, 12.3, [OODReason.GT_BELOW_DOMAIN], interval=(1.0, 2.0), in_domain=False),
                          site_id="s")
    r = ACT.predictions("s").iloc[0].to_dict()
    assert pd.isna(r["predicted_pmax"]) and pd.isna(r["interval_low"]) and pd.isna(r["expected_mae"])
    assert ACT.is_hard(r["ood_reasons"]) and ACT.residual(r | {"actual_pmax": 10.0}) is None


def test_actuals_attach_by_timestamp_and_site_and_flag_shortfalls():
    ACT.record_prediction(_result(800, 160.0, ts="2026-12-01 12:00:00"), site_id="s")
    ACT.record_prediction(_result(800, 160.0, ts="2026-12-01 13:00:00"), site_id="s")
    ACT.record_prediction(_result(800, 160.0, ts="2026-12-01 12:00:00"), site_id="other")
    csv = pd.DataFrame({"timestamp": ["2026-12-01 12:02", "2026-12-01 13:00", "2026-12-01 12:00"],
                        "measured_power_w": [120.0, 158.0, 1.0], "site": ["s", "s", "other"]})
    got = ACT.attach_actuals(csv, "s", "csv: t.csv")
    assert got == {"matched": 2, "rows": 2, "error": None}
    rows = ACT.predictions("s").to_dict("records")
    by_t = {json.loads(r["inputs"])["timestamp"][11:16]: r for r in rows}
    assert by_t["12:00"]["actual_pmax"] == 120.0 and ACT.residual(by_t["12:00"]) == pytest.approx(40.0)
    assert ACT.materially_below(by_t["12:00"]) and not ACT.materially_below(by_t["13:00"])
    assert pd.isna(ACT.predictions("other").iloc[0]["actual_pmax"])           # the other site's row untouched
    assert ACT.attach_actuals(pd.DataFrame({"a": [1]}), "s", "x")["error"]


def test_ingestions_backfilled_once_with_rejections_listed():
    snap = ACT.corpus_snapshot()
    snap["docs"].append({"doc_id": "missing_doc", "filename": "missing_doc.pdf", "title": "Missing", "publisher": None,
                         "year": None, "tier": None, "family": "D", "pages": None, "chunks": 0, "status": "rejected",
                         "reason": "listed in sources.csv, but the file is not in data/knowledge_base"})
    n = ACT.sync_ingestions(snap)
    assert n == len(snap["docs"]) and ACT.sync_ingestions(snap) == 0          # once
    rec = ACT.ingestions()
    assert (rec["status"] == "indexed").sum() == snap["n_docs_meta"]
    assert rec.loc[rec["doc_id"] == "missing_doc", "reason"].iloc[0].startswith("listed in sources.csv")
    later = snap | {"built_at": "2099-01-01T00:00:00+00:00"}
    assert ACT.sync_ingestions(later) == len(snap["docs"])
    assert (ACT.ingestions(include_superseded=True)["status"] == "superseded").sum() == len(snap["docs"])


# --------------------------------------------------------------------------- surfaces
@pytest.fixture
def offline(monkeypatch, tmp_path):
    import src.llm as L
    from app.components import agent as A
    monkeypatch.setattr(L, "_client", lambda: pytest.fail("the test tried to create an API client"))
    monkeypatch.setattr(A, "quota", lambda: {"left": 300, "limit": 450, "day": "2026-12-19", "key": False,
                                             "enough": True})
    (tmp_path / "evaluation").mkdir()
    monkeypatch.setattr(A, "EVALUATION", tmp_path / "evaluation")


def _question(qid):
    b = json.loads((ROOT / "data" / "benchmark" / "benchmark.json").read_text(encoding="utf-8"))
    return next(q["question"] for q in b["questions"] if q["id"] == qid and q["split"] == "dev")


def _html(at) -> str:
    return "\n".join(n.proto.body for n in at.get("html") if not n.proto.body.lstrip().startswith("<style>"))


def test_ask_writes_history_and_reopens_without_running(offline, monkeypatch):
    at = AppTest.from_file(MAIN, default_timeout=240).run()
    at.chat_input[0].set_value(_question("T6-04")).run()
    assert not at.exception
    rows = ACT.recent_queries()
    assert len(rows) == 1 and rows[0]["outcome"] == "abstained"

    import src.agents.graph as G
    monkeypatch.setattr(G, "run", lambda *a, **k: pytest.fail("reopening re-ran the pipeline"))
    hist = next(b for b in at.sidebar.button if b.key == f"hist_{rows[0]['id']}")
    assert hist.label.startswith("**A2**")
    hist.click().run()
    assert not at.exception and "Reopened from history" in _html(at)
    assert "The evidence does not cover this" in _html(at)

    at.sidebar.button(key="clear_history").click().run()
    assert not at.exception and ACT.recent_queries() == []


def test_performance_model_log_shows_a_hard_rejection_without_a_number(offline):
    ACT.record_prediction(_result(50, 12.3, [OODReason.GT_BELOW_DOMAIN], in_domain=False), site_id="hit_2010")
    ACT.record_prediction(_result(800, 161.7), site_id="hit_2010", actual=120.0, actual_source="csv")
    at = AppTest.from_file(MAIN, default_timeout=240)
    at.session_state["site_id"] = "hit_2010"                    # the site is chosen, as in the sidebar
    at.run()
    at.switch_page("app_pages/models.py").run()
    assert not at.exception
    html = _html(at)
    assert "Performance model: log" in [s.value for s in at.subheader]
    table = html[html.index("<th>made</th>") if "<th>made</th>" in html else html.index(">made<"):]
    table = table[:table.index("</table>")]
    rejected = next(r for r in table.split("<tr>") if "rejected" in r)
    assert "12.3" not in rejected and " W<" not in rejected.split("Gt")[0]
    assert "161.7 W" in table and "+41.7 W" in table and "actual below interval" in table


def test_knowledge_shows_the_ingestion_record(offline):
    at = AppTest.from_file(MAIN, default_timeout=240).run()
    at.switch_page("app_pages/knowledge.py").run()
    assert not at.exception
    html = _html(at)
    assert "Ingestion record" in [s.value for s in at.subheader]
    assert "documents indexed" in html and "last ingestion" in html and ">indexed<" in html
    assert len(ACT.ingestions()) >= 1


def test_no_new_navigation_item_and_src_never_writes_the_store():
    main = (ROOT / "app" / "main.py").read_text(encoding="utf-8")
    # seven visible pages + the hidden State previews; Forecast was added explicitly (the row-level schedule);
    # Knowledge Copilot (GridMind RAG, Part D) and RAG Evaluation were added explicitly too
    assert main.count("st.Page(") == 10
    assert not any("app.components" in p.read_text(encoding="utf-8") or "activity.db" in p.read_text(encoding="utf-8") for p in (ROOT / "src").rglob("*.py"))
