"""Phase 6: router grounding and the LangGraph structure / control flow (fake router + fake LLM, no API call)."""
import pytest

from src.agents.router import ROUTES, Routing, ground, timestamp_in_question
from src.synthesize import Draft


# --------------------------------------------------------------------------- grounding
def test_conditional_arguments_must_be_written_in_the_question():
    q = "Predict output at 900 W/m² with the module at 65 °C (air 38 °C, wind 1 m/s)."
    tc, dq, errs = ground({"route": "PREDICTION", "prediction": {"mode": "conditional", "irradiance": 900,
                                                                 "module_temp": 65, "air_temp": 38, "wind_speed": 1}}, q)
    assert tc == {"tool": "predict_conditional", "args": {"gt": 900, "temp_mid_avg": 65, "tamb": 38, "ws": 1}}
    assert errs == [] and dq is None
    _, _, errs = ground({"route": "PREDICTION", "prediction": {"mode": "conditional", "irradiance": 900,
                                                               "module_temp": 25}}, q)      # 25 is invented
    assert errs == ["prediction: module_temp=25 is not written in the question"]


def test_timestamps_forecasts_and_data_query_grounding():
    assert timestamp_in_question("2010-12-22 12:00", "Predict output for 22 December 2010 at 12:00 (650 W/m²).")
    assert not timestamp_in_question("2010-12-22 13:00", "Predict output for 22 December 2010 at 12:00.")
    assert not timestamp_in_question("2010-12-23 12:00", "Predict output for 22 December 2010 at 12:00.")
    q = "Forecast power 60 minutes after 10:00 on 20 October 2010."
    tc, _, errs = ground({"route": "PREDICTION", "prediction": {"mode": "forecast", "origin": "2010-10-20 10:00",
                                                                "horizon_minutes": 60}}, q)
    assert errs == [] and tc == {"tool": "predict_forecast", "args": {"origin": "2010-10-20 10:00", "horizon": 60}}
    _, dq, errs = ground({"route": "DATA_QUERY+RAG", "data_query": {"op": "mean_in_month", "value": "module_temp",
                                                                      "month": 5}}, "What was the mean module temperature in May?")
    assert errs == [] and dq == {"op": "mean_in_month", "value": "module_temp", "month": 5}
    _, _, errs = ground({"route": "DATA_QUERY+RAG", "data_query": {"op": "mean_in_band", "value": "power",
                                                                 "band_col": "irradiance", "lo": 800, "hi": 950}},
                        "Mean power between 800 and 900 W/m²?")
    assert errs == ["data_query: hi=950 is not written in the question"]


def test_route_enum_is_the_valid_capability_set():
    assert set(ROUTES) == {"RAG", "PREDICTION", "PREDICTION+RAG", "DATA_QUERY+RAG", "NONE"}


# --------------------------------------------------------------------------- graph
def test_graph_has_conditional_edges_in_exactly_two_places():
    from src.agents.graph import build
    g = build().get_graph()
    conditional_sources = {e.source for e in g.edges if e.conditional}
    assert conditional_sources == {"router", "decision"}
    assert {"router", "prediction", "rag", "data_query", "precheck", "synthesis", "verification", "decision",
            "finalize", "abstain"} <= set(g.nodes)


def _fake_hit(i, text):
    return {"chunk_id": f"doc{i}::0001", "doc_id": f"doc{i}", "text": text, "title": f"Doc {i}", "publisher": "P",
            "year": 2024, "page_start": 1, "page_end": 1, "section_heading": "", "tier": 1,
            "scores": {"rerank_prob": 0.9}, "ranks": {"rerank": i}}


@pytest.fixture
def fake_world(monkeypatch):
    """Fake router, fake retrieval, fake prediction tool and scripted synthesis drafts."""
    import src.agents.graph as G
    import src.agents.router as R
    import src.rag.rerank as RR
    import src.synthesize as S
    from types import SimpleNamespace

    state = {"routing": None, "drafts": [], "searches": []}
    monkeypatch.setattr(R, "route", lambda q: state["routing"])
    monkeypatch.setattr(RR, "search", lambda q: state["searches"].append(q) or
                        [_fake_hit(len(state["searches"]) * 10 + 1, "Cooling raises module efficiency.")])
    pred = SimpleNamespace(
        inputs=SimpleNamespace(gt=800.0, temp_mid_avg=45.0, tamb=30.0, ws=2.0, timestamp=None), predicted_pmax=162.0,
        prediction_interval=(148.8, 175.3), expected_mae=6.8, in_domain=True, ood_reasons=[], observed_pmax=None,
        model_name="conditional_env", model_version="1", mode=SimpleNamespace(value="conditional"), horizon_minutes=0,
        expected_mae_extrapolated=False, notes=[], used_fallback=False)
    monkeypatch.setattr(G, "run_tool", lambda spec, ctx=None: pred)
    import src.attribution as A
    monkeypatch.setattr(A, "shapley_conditional", lambda r: None)
    monkeypatch.setattr(S, "synthesize", lambda q, ev, fb="": state["drafts"].pop(0))
    return state


def _routing(route, tool_call=None):
    return Routing(route=route, capabilities=ROUTES[route], rationale="test", tool_call=tool_call)


NOGATES = dict(scope_check=False, prediction_gate=False, premise_check=False, retrieval_gate=False, conflict_check=False)


def test_prediction_route_answers_from_model_evidence(fake_world):
    from src.agents.graph import run
    from src.answer import Policy
    fake_world["routing"] = _routing("PREDICTION", {"tool": "predict_conditional", "args": {"gt": 800}})
    fake_world["drafts"] = [Draft(sentences=[{"text": "The model predicts 162.0 W.", "evidence_ids": ["M1"]}])]
    out = run("Predict output at 800 W/m².", Policy(**NOGATES))
    nodes = [t["node"] for t in out["trace"]]
    assert out["answer"]["status"] == "answered" and "rag" not in nodes
    assert nodes == ["router", "prediction", "precheck", "synthesis", "verification", "decision", "finalize"]
    assert all("latency_s" in t for t in out["trace"])


def test_parallel_capabilities_join_once_and_retry_goes_back_to_rag(fake_world):
    from src.agents.graph import run
    from src.answer import Policy
    fake_world["routing"] = _routing("PREDICTION+RAG", {"tool": "predict_conditional", "args": {"gt": 800}})
    fake_world["drafts"] = [Draft(sentences=[{"text": "The model predicts 170.0 W.", "evidence_ids": ["M1"]}]),
                            Draft(sentences=[{"text": "The model predicts 162.0 W.", "evidence_ids": ["M1"]}])]
    out = run("Predict output at 800 W/m² and explain it.", Policy(**NOGATES))
    nodes = [t["node"] for t in out["trace"]]
    assert nodes.count("precheck") == 2 and nodes.count("rag") == 2 and out["retries"] == 1   # 2nd precheck: skipped
    assert nodes[-1] == "finalize" and out["answer"]["status"] == "answered" and out["answer"]["retried"]
    assert fake_world["searches"][1] == "The model predicts 170.0 W."          # retry retrieves for the failed claim


def test_second_failure_abstains_a4_after_one_retry(fake_world):
    from src.agents.graph import run
    from src.answer import Policy
    fake_world["routing"] = _routing("PREDICTION", {"tool": "predict_conditional", "args": {"gt": 800}})
    bad = {"text": "The model predicts 170.0 W.", "evidence_ids": ["M1"]}
    fake_world["drafts"] = [Draft(sentences=[bad]), Draft(sentences=[bad])]
    out = run("Predict output at 800 W/m².", Policy(**NOGATES))
    assert out["answer"]["abstain_code"] == "A4_UNVERIFIABLE_CLAIM" and out["retries"] == 1
    assert [t["node"] for t in out["trace"]].count("synthesis") == 2


def test_precheck_abstention_skips_the_llm(fake_world):
    from src.agents.graph import run
    from src.answer import Policy
    fake_world["routing"] = _routing("NONE")
    fake_world["drafts"] = []                                   # any synthesis call would fail (empty list)
    out = run("What is the capital of France?", Policy())
    assert out["answer"]["abstain_code"] == "A5_OUT_OF_SCOPE"
    assert next(t for t in out["trace"] if t["node"] == "synthesis")["skipped"] == "pre-abstention"


def test_ungrounded_arguments_are_a_tool_failure_not_a_guess(fake_world):
    from src.agents.graph import run
    from src.answer import Policy
    r = _routing("PREDICTION", {"tool": "predict_conditional", "args": {}})
    r.grounding_errors = ["prediction: irradiance=750 is not written in the question"]
    fake_world["routing"] = r
    out = run("Predict output on a sunny day.", Policy())
    assert out["tool_errors"] and out["answer"]["status"] == "abstained"
    assert out["answer"]["confidence"]["components"]["tool_success"]["value"] == 0.0


def test_verified_number_with_a_stated_gap_is_a_partial_answer_not_a2(fake_world):
    from src.agents.graph import run
    from src.answer import Policy
    fake_world["routing"] = _routing("PREDICTION", {"tool": "predict_conditional", "args": {"gt": 800}})
    draft = Draft(sentences=[{"text": "The model predicts 162.0 W.", "evidence_ids": ["M1"]},
                             {"text": "The retrieved evidence does not cover the mechanism.", "evidence_ids": []}],
                  insufficient_evidence=True, missing="the mechanism")
    fake_world["drafts"] = [draft, draft]
    out = run("Predict output at 800 W/m² and explain it.", Policy(**NOGATES))
    assert out["answer"]["status"] == "answered" and out["answer"]["partial"] and out["answer"]["missing"] == "the mechanism"
    off = run("Predict output at 800 W/m² and explain it.", Policy(**NOGATES, partial_answers=False))
    assert off["answer"]["abstain_code"] == "A2_INSUFFICIENT_EVIDENCE"
