"""Phase 8 dashboard: driven headless on cached questions. An API client is forbidden throughout."""
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
MAIN = str(ROOT / "app" / "main.py")


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def no_client():
        raise AssertionError("the test tried to create an API client")

    import src.llm as L
    from app.components import agent as A
    monkeypatch.setattr(L, "_client", no_client)
    monkeypatch.setattr(A, "quota", lambda: {"left": 300, "limit": 450, "day": "test", "key": False, "enough": True})
    # blinding tests must not depend on whether the real sheet has been scored yet
    (tmp_path / "evaluation").mkdir()
    monkeypatch.setattr(A, "EVALUATION", tmp_path / "evaluation")


def _question(qid):
    b = json.loads((ROOT / "data" / "benchmark" / "benchmark.json").read_text(encoding="utf-8"))
    return next(q["question"] for q in b["questions"] if q["id"] == qid and q["split"] == "dev")


def _shown(at) -> str:
    parts = [str(getattr(e, "value", "")) for kind in ("markdown", "caption", "text", "info", "warning", "error", "success")
             for e in getattr(at, kind)]
    parts += [e.label for e in at.expander]
    parts += [f"{m.label} {m.value}" for m in at.metric]
    return "\n".join(parts)


def _ask(question):
    at = AppTest.from_file(MAIN, default_timeout=180).run()
    at.chat_input[0].set_value(question).run()
    assert not at.exception, [e.value for e in at.exception]
    return at, at.session_state["agent_turns"][-1]


def test_chat_is_the_front_door_and_every_page_renders():
    at = AppTest.from_file(MAIN, default_timeout=120).run()
    assert not at.exception and at.title[0].value == "Ask" and at.chat_input
    for page in ("5_Trace", "6_Evaluation", "1_Upload_and_Validate", "2_EDA", "3_Predict", "4_Model_Performance"):
        at.switch_page(f"pages/{page}.py").run()
        assert not at.exception, (page, [e.value for e in at.exception])


def test_answered_question_shows_provenance_verification_and_confidence_breakdown():
    at, turn = _ask(_question("T5-10"))
    assert turn["kind"] == "ok" and turn["out"]["answer"]["status"] == "answered"
    assert not any(c["api_attempts"] for c in turn["calls"])
    text = _shown(at)
    assert ":green-badge[DATA]" in text and "Verification: supported" in text and "see the breakdown" in text
    at.switch_page("pages/5_Trace.py").run()
    text = _shown(at)
    assert not at.exception and "Rationale:" in text and "Routing" in "".join(s.value for s in at.subheader)
    assert any("latency_s" in df.value.columns for df in at.dataframe)


def test_abstention_is_a_card_with_its_code_and_never_an_error():
    at, turn = _ask(_question("T6-04"))
    assert turn["out"]["answer"]["abstain_code"] == "A2_INSUFFICIENT_EVIDENCE"
    assert not at.error and "The evidence does not cover this" in _shown(at)


def test_false_premise_rejection_quotes_its_evidence():
    at, turn = _ask(_question("T7-06"))
    assert turn["out"]["answer"]["abstain_code"] == "A6_FALSE_PREMISE"
    text = _shown(at)
    assert not at.error and "premise is not supported" in text and ":blue-badge[DOC]" in text


def test_hard_out_of_domain_shows_a_rejection_and_no_number():
    at, turn = _ask(_question("T3-10"))
    assert turn["out"]["answer"]["abstain_code"] == "A1_OUT_OF_DISTRIBUTION"
    assert not [m for m in at.metric if "Predicted" in m.label or "interval" in m.label]
    assert "Rejected: no prediction" in _shown(at)


@pytest.mark.parametrize("state,marker,has_number", [("in_domain", "In domain", True),
                                                     ("soft", "expected_mae_extrapolated = True", True),
                                                     ("hard", "Rejected: no prediction", False)])
def test_three_prediction_states_are_distinct(state, marker, has_number):
    def script(state):
        from app.components.evidence_view import prediction
        raw = {"predicted_pmax": None if state == "hard" else 150.0, "prediction_interval": [140.0, 160.0],
               "expected_mae": 7.0, "in_domain": state == "in_domain", "expected_mae_extrapolated": state == "soft",
               "ood_reasons": {"in_domain": ["none"], "soft": ["gt_above_training"], "hard": ["gt_below_100"]}[state]}
        prediction({"evidence_id": "M1", "source_ref": "conditional_env", "raw": raw})

    at = AppTest.from_function(script, args=(state,), default_timeout=60).run()
    assert not at.exception and marker in _shown(at) and bool(at.metric) is has_number


def test_held_out_question_is_refused_until_scored(monkeypatch):
    from app.components import agent as A
    b = json.loads((ROOT / "data" / "benchmark" / "benchmark.json").read_text(encoding="utf-8"))["questions"]
    for q in b:
        assert A.held_out_while_grading(q["question"]) is (q["split"] == "test"), q["id"]
    (A.EVALUATION / "hand_grading_scores.json").write_text("{}", encoding="utf-8")
    assert not any(A.held_out_while_grading(q["question"]) for q in b)


def test_an_unrehearsed_question_is_not_sent_and_not_shown_as_an_abstention():
    at, turn = _ask("How does snow affect the output of vertical bifacial PV fences 8d1f?")
    assert turn["kind"] == "not_cached" and not any(c["api_attempts"] for c in turn["calls"])
    text = _shown(at)
    assert "Nothing was sent" in text and "Abstained" not in text
    assert "No API key is configured. Set GEMINI_API_KEY and restart the app." in text
    assert "budget used" not in text and "Cached-answers-only is on" not in text


NEW_QUESTION = "How does snow affect the output of vertical bifacial PV fences 8d1f?"
CAUSES = {"no_key": "No API key is configured", "quota": "Daily call budget used",
          "cached_only": "Cached-answers-only is on, so new questions"}


@pytest.mark.parametrize("key,left,cached,cause", [(True, 300, True, "cached_only"), (False, 300, False, "no_key"),
                                                   (True, 0, False, "quota"), (True, 1, False, "quota"),
                                                   (False, 300, True, "no_key"), (True, 0, True, "quota"),
                                                   (False, 0, False, "no_key")])
def test_a_blocked_question_names_its_one_cause(monkeypatch, key, left, cached, cause):
    from app.components import agent as A
    q = {"left": left, "limit": 450, "day": "2026-12-19", "key": key, "enough": left >= A.worst_case_attempts()}
    monkeypatch.setattr(A, "quota", lambda: q)
    at = AppTest.from_file(MAIN, default_timeout=180)
    at.session_state[A.REHEARSAL_KEY] = cached
    at.run()
    assert "won't be sent" in _shown(at)                      # said before anything is asked
    assert bool(list(at.main.toggle)) is cached
    at.chat_input[0].set_value(NEW_QUESTION).run()
    assert not at.exception
    said = " ".join(c.value for c in at.main.caption if "System notice" in c.value)
    assert not at.main.info and not at.main.error             # not drawn like an answer, an abstention or an error
    assert [c for c, text in CAUSES.items() if text in said] == [cause]
    if cause == "quota":
        assert f"({450 - left}/450). Resets at 13:30 IST." in said
    assert any("Turn it off and ask" in b.label for b in at.button) is (cause == "cached_only")


def test_cached_only_is_off_by_default_and_both_toggles_and_the_button_control_it(monkeypatch):
    from app.components import agent as A
    monkeypatch.setattr(A, "quota", lambda: {"left": 300, "limit": 450, "day": "2026-12-19", "key": True, "enough": True})
    sent = []

    def fake_ask(question, live):
        sent.append((question, live))
        return {"question": question, "kind": "llm_error" if live else "not_cached", "out": None, "calls": [],
                "error": "stub", "at": 1.0}

    monkeypatch.setattr(A, "ask", fake_ask)
    at = AppTest.from_file(MAIN, default_timeout=120).run()
    assert not at.sidebar.toggle[0].value and not at.main.toggle and not at.warning
    at.sidebar.toggle[0].set_value(True).run()
    assert at.main.toggle[0].value and at.warning
    at.main.toggle[0].set_value(False).run()
    assert not at.sidebar.toggle[0].value and not at.warning
    at.sidebar.toggle[0].set_value(True).run()
    at.chat_input[0].set_value(NEW_QUESTION).run()
    assert sent == [(NEW_QUESTION, False)]
    next(b for b in at.button if "Turn it off and ask" in b.label).click().run()
    assert not at.exception and sent == [(NEW_QUESTION, False), (NEW_QUESTION, True)]
    assert len(at.session_state["agent_turns"]) == 1 and not at.sidebar.toggle[0].value and not at.warning
    at.sidebar.toggle[0].set_value(True).run()
    at.switch_page("pages/5_Trace.py").run()                  # AppTest runs a switched-to page without the sidebar
    at.switch_page("pages/0_Ask.py").run()
    assert at.main.toggle[0].value                            # survives a page change


def test_reset_time_follows_us_daylight_saving():
    from app.components import agent as A
    assert (A.resets_at("2026-11-22"), A.resets_at("2027-04-10")) == ("13:30 IST", "12:30 IST")


def test_evaluation_page_is_sealed_until_scored_then_only_reads():
    from app.components import agent as A
    sealed = A.EVALUATION / "sealed"
    sealed.mkdir()
    (sealed / "mechanical_metrics.md").write_text("# Synthetic\n\nSENTINEL-RESULT\n", encoding="utf-8")
    at = AppTest.from_file(MAIN, default_timeout=120).run()
    at.switch_page("pages/6_Evaluation.py").run()
    text = _shown(at)
    assert "sealed until" in text and "SENTINEL-RESULT" not in text and "Day-ahead is unvalidated" in text
    (A.EVALUATION / "hand_grading_scores.json").write_text("{}", encoding="utf-8")
    at.run()
    assert not at.exception and "SENTINEL-RESULT" in _shown(at)


def test_demo_cannot_write_to_the_evaluation_results():
    from app.components import demo_guard as G
    target = str(Path(G.PROTECTED) / "x.json")
    for event, args in (("open", (target, "w", 0)), ("open", (target, None, 0x100 | 1)), ("os.remove", (target, -1)),
                        ("os.rename", (str(ROOT / "a"), target, -1, -1))):
        with pytest.raises(G.EvaluationWriteBlocked):
            G.check(event, args)
    G.check("open", (target, "r", 0))
    G.check("open", (str(ROOT / "data" / "processed" / "x"), "w", 0))


def test_model_and_document_text_cannot_inject_markup():
    from app.components.evidence_view import esc
    out = esc("![x](https://evil.example/p.png) :red[hi] $5 <b>")
    assert "![" not in out and " :red[" not in out and "\\$5" in out and "<b>" not in out.replace("\\<b\\>", "")


# --------------------------------------------------------------------------- upload
def _upload(df):
    def script():
        import streamlit as st

        from app.components import pipeline as P
        P.init_state()
        P.detect_and_proceed(st.session_state["test_frame"], "test.csv")

    at = AppTest.from_function(script, default_timeout=180)
    at.session_state["test_frame"] = df
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at.session_state["dataset"]


def test_upload_detects_proceeds_and_records_that_it_was_automatic():
    from src.ingest import load_raw
    ds = _upload(load_raw())
    m = ds["mapping"]
    assert ds["gate"]["tier"] == "same_site" and m.units["power"] == "W" and ds["capacity"] == 205.0
    assert {"Isc", "Voc", "Ipmax", "Vpmax"} <= set(m.excluded_columns)
    assert m.choices["accepted"]["chosen"].startswith("automatic") and "assumed" in ds["capacity_source"]


def test_upload_asks_instead_of_guessing_when_a_required_column_is_missing():
    from src.ingest import load_raw
    ds = _upload(load_raw().drop(columns=["Gt"]))
    assert ds["gate"]["tier"] == "mapping_pending"


def test_upload_page_summarises_what_it_did_and_keeps_it_editable():
    at = AppTest.from_file(MAIN, default_timeout=180).run()
    at.switch_page("pages/1_Upload_and_Validate.py").run()
    next(b for b in at.button if "bundled" in b.label).click().run()
    assert not at.exception, [e.value for e in at.exception]
    text = _shown(at)
    assert "`Gt` → irradiance" in text and "Detected watts" in text and "Excluded as leakage" in text
    assert "Correct any of this" in text and any("Apply and re-run" in b.label for b in at.button)
    next(b for b in at.button if "Apply and re-run" in b.label).click().run()
    assert not at.exception and at.session_state["dataset"]["gate"]["tier"] == "same_site"


@pytest.mark.parametrize("label", ["Look up a fact", "Predict:", "Predict and explain", "Query the data", "Not covered",
                                   "False premise", "Outside the domain"])
def test_every_example_button_is_served_from_the_cache(label):
    at = AppTest.from_file(MAIN, default_timeout=180).run()
    next(b for b in at.button if label in b.label).click().run()
    turn = at.session_state["agent_turns"][-1]
    assert not at.exception and turn["kind"] == "ok" and not any(c["api_attempts"] for c in turn["calls"])


def test_document_premise_is_shown_only_for_document_evidence():
    at, _ = _ask(_question("T5-10"))
    assert "What the verifier checked" not in _shown(at)


def test_a_prediction_beside_an_abstention_is_not_presented_as_the_answer():
    def script():
        from app.components.evidence_view import answer_view
        raw = {"predicted_pmax": 150.0, "prediction_interval": [140.0, 160.0], "expected_mae": 7.0, "in_domain": True,
               "ood_reasons": ["none"]}
        answer_view({"routing": {"capabilities": ["PREDICTION"]},
                     "answer": {"status": "abstained", "abstain_code": "A4_UNVERIFIABLE_CLAIM", "abstain_reason": "x",
                                "final_sentences": [],
                                "evidence": [{"type": "model", "evidence_id": "M1", "source_ref": "m", "raw": raw}]}})

    at = AppTest.from_function(script, default_timeout=60).run()
    assert not at.exception and "not given as an answer" in _shown(at) and not at.error


@pytest.mark.parametrize("column", ["Pmax (kW)", "Pmax"])
def test_kilowatt_file_through_the_uploader_is_converted_and_flagged(column):
    from src.ingest import load_raw
    df = load_raw().assign(Pmax=lambda d: d["Pmax"] / 1000).rename(columns={"Pmax": column})
    at = AppTest.from_file(MAIN, default_timeout=180).run()
    at.switch_page("pages/1_Upload_and_Validate.py").run()
    at.file_uploader[0].set_value(("kw.csv", df.to_csv(index=False).encode(), "text/csv")).run()
    assert not at.exception, [e.value for e in at.exception]
    ds = at.session_state["dataset"]
    assert ds["mapping"].units["power"] == "kW" and ds["capacity"] == 205.0 and ds["gate"]["tier"] == "same_site"
    assert "1000× error" in _shown(at) and "Detected kilowatts" in _shown(at)


@pytest.mark.parametrize("route", ["NONE", "RAG"])
@pytest.mark.parametrize("question", ["What is the capital of France?", "How do I cook rice?"])
def test_off_topic_question_gets_an_a5_card_not_a_refusal_and_no_corpus_answer(monkeypatch, question, route):
    """The router's choice is stubbed (it is the only LLM step before the scope gate); everything after it is the
    frozen pipeline. Whatever it routes to, the scope gate abstains before anything is synthesised."""
    import src.agents.router as R
    monkeypatch.setattr(R, "route", lambda q: R.Routing(route=route, capabilities=R.ROUTES[route], rationale="stub"))
    from app.components import agent as A
    monkeypatch.setattr(A, "quota", lambda: {"left": 300, "limit": 450, "day": "t", "key": True, "enough": True})
    at, turn = _ask(question)
    ans = turn["out"]["answer"]
    assert turn["kind"] == "ok" and ans["status"] == "abstained" and ans["abstain_code"] == "A5_OUT_OF_SCOPE"
    assert not ans["final_sentences"] and not any(t["node"] == "synthesis" and not t.get("skipped")
                                                  for t in turn["out"]["trace"])
    text = _shown(at)
    assert "Outside this system's scope" in text and "solar PV, renewable energy" in text
    assert "System notice" not in text and not at.error and "Evidence that was found" not in text
    assert "Confidence" not in text and "No confidence score" in text
