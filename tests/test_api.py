"""FastAPI service layer: offline (fake weather, cached or stubbed LLM). An API client is forbidden throughout."""
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
NIGHT_AND_DAY = "2026-11-24"


class FakeForecast:
    """Hourly weather like the Open-Meteo provider returns it, with a clear-sky-like irradiance curve."""

    def get(self, start, end):
        t = pd.date_range(pd.Timestamp(start).floor("h") + pd.Timedelta(minutes=30), pd.Timestamp(end), freq="h")
        h = t.hour + t.minute / 60
        g = np.clip(900 * np.sin(np.pi * (h - 6) / 12), 0, None)
        return pd.DataFrame({"timestamp": t, "irradiance": g, "ambient_temp": 30.0, "wind_speed": 2.0,
                             "module_temp": 30 + g / 30,
                             "interval_end_utc": t + pd.Timedelta(minutes=30) - pd.Timedelta(hours=5.5)})


@pytest.fixture(scope="module")
def client():
    os.environ["API_SKIP_VERIFIER_LOAD"] = "1"           # NLI / reranker load lazily on the first /ask instead
    from api import deps
    from api.main import app
    app.dependency_overrides[deps.weather_provider] = lambda: FakeForecast()
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture(autouse=True)
def no_api_client(monkeypatch):
    def forbidden():
        raise AssertionError("the test tried to create an API client")
    import src.llm as L
    monkeypatch.setattr(L, "_client", forbidden)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)


def _dev(qid):
    b = json.loads((ROOT / "data" / "benchmark" / "benchmark.json").read_text(encoding="utf-8"))["questions"]
    return next(q["question"] for q in b if q["id"] == qid and q["split"] == "dev")


SITE = "hit_2010"            # every prediction names its site: there is no default
HARD = {"site_id": SITE, "gt": 50, "temp_mid_avg": 20, "tamb": 18, "ws": 1.0}
from tests.site_calls import geometry as _geometry
HOME = _geometry()           # the site's own registered geometry: a day-ahead request names its location
PHYS = {"tamb": 30, "ws": 2, "irradiance_is_poa": True, **HOME, "rated_capacity_w": 205}   # where its domain was validated


# --------------------------------------------------------------------------- schemas
@pytest.mark.parametrize("path,body", [
    ("/predict/conditional", {"site_id": SITE, "gt": 800, "temp_mid_avg": 50, "tamb": 32, "ws": 2.5}),
    ("/predict/conditional", {"site_id": SITE, "gt": 800, "temp_mid_avg": 50, "tamb": 32, "ws": 2.5, "timestamp": "2010-05-14 12:00"}),
    ("/predict/forecast", {"site_id": SITE, "origin": "2010-05-14 12:00", "horizon_minutes": 30}),
    ("/predict/historical", {"site_id": SITE, "timestamp": "2010-05-14 12:00"}),
    ("/predict/dayahead", {"target_datetime": f"{NIGHT_AND_DAY} 12:30", **HOME}),
    ("/predict/physics", {"gt_or_ghi": 700, **PHYS})])
def test_prediction_endpoints_return_a_valid_prediction_result(client, path, body):
    from api.schemas import PredictionOut
    r = client.post(path, json=body)
    assert r.status_code == 200, r.text
    out = PredictionOut.model_validate(r.json())
    assert out.predicted_pmax is not None and out.model_name and out.model_version and out.weather_source
    assert all(isinstance(x, str) for x in r.json()["ood_reasons"]) and isinstance(r.json()["mode"], str)


def test_read_endpoints_and_openapi(client):
    for p in ("/", "/health", "/budget", "/limitations", "/sites", "/sites/hit_2010"):
        assert client.get(p).status_code == 200, p
    assert "localhost" in client.get("/").json()["notice"]
    h = client.get("/health").json()
    assert h["models_loaded"] and h["index_loaded"] and h["status"] == "ok"
    s = client.get("/sites/hit_2010").json()
    assert s["geometry_source"] == "inferred" and s["validity_domain"]["irradiance"]["min"] > 100
    assert s["forecast_horizons_minutes"] == [10, 30, 60] and s["expected_mae_by_regime_w"]
    assert client.get("/sites/nowhere").status_code == 404
    ids = {x["id"] for x in client.get("/limitations", params={"site_id": SITE}).json()["limitations"]}
    assert {"irradiance_domain", "errors_are_per_site", "forecast_history_requirement", "dayahead_unvalidated",
            "corpus_publication_horizon"} <= ids
    b = client.get("/budget").json()
    assert {"used", "remaining", "limit", "resets_at", "resets_at_ist"} <= set(b)
    assert isinstance(b["key_configured"], bool)                  # whether a key is set, never the key
    paths = set(client.get("/openapi.json").json()["paths"])
    assert {"/predict/conditional", "/predict/forecast", "/predict/historical", "/predict/dayahead", "/predict/physics",
            "/predict/day-profile", "/ask", "/sites", "/sites/{site_id}", "/health", "/budget", "/limitations"} <= paths


# --------------------------------------------------------------------------- out of domain
def test_hard_ood_is_a_200_with_literal_nulls(client):
    r = client.post("/predict/conditional", json=HARD)
    assert r.status_code == 200
    assert '"predicted_pmax":null' in r.text and '"expected_mae":null' in r.text and '"prediction_interval":null' in r.text
    j = r.json()
    assert j["in_domain"] is False and j["ood_reasons"] == ["gt_below_100"] and j["ood_tier"] == "hard"


def test_hard_ood_gives_no_number_in_every_endpoint(client):
    r = client.post("/predict/physics", json={"gt_or_ghi": 50, **PHYS})
    assert r.status_code == 200 and '"predicted_pmax":null' in r.text and r.json()["ood_tier"] == "hard"
    r = client.post("/predict/dayahead", json={"target_datetime": f"{NIGHT_AND_DAY} 02:30", **HOME})      # night
    assert r.status_code == 200 and '"predicted_pmax":null' in r.text and "gt_below_100" in r.json()["ood_reasons"]
    hours = client.post("/predict/day-profile", json={"date": NIGHT_AND_DAY, **HOME}).json()["hours"]
    excluded = [h for h in hours if not h["counted_in_energy"]]
    assert excluded and all(h["predicted_pmax"] is None for h in excluded)


def test_soft_ood_returns_a_number_flagged_extrapolated(client):
    j = client.post("/predict/conditional", json={"site_id": SITE, "gt": 1250, "temp_mid_avg": 60, "tamb": 35, "ws": 2}).json()
    assert j["predicted_pmax"] > 0 and j["expected_mae_extrapolated"] is True and j["ood_tier"] == "soft"
    assert j["in_domain"] is False and "gt_above_training" in j["ood_reasons"]


def test_an_unvalidated_location_gets_no_borrowed_error(client):
    for hour in ("09:30", "12:30", "15:30"):
        away = client.post("/predict/dayahead", json={"target_datetime": f"{NIGHT_AND_DAY} {hour}", "latitude": 19.1,
                                                     "longitude": 72.9, "tilt": 20, "azimuth": 180,
                                                     "rated_capacity_w": 205}).json()
        assert "site_not_validated" in away["ood_reasons"]
        assert away["expected_mae"] is None and away["prediction_interval"] is None, hour


def test_day_profile_energy_carries_its_exclusion_as_a_field(client):
    j = client.post("/predict/day-profile", json={"date": NIGHT_AND_DAY, **HOME}).json()
    e = j["energy"]
    assert e["wh"] > 0 and "100 W/m²" in e["excludes"] and e["hours_excluded"] > 0 and e["hours_counted"] > 0
    assert j["model_name"] and j["model_version"] and j["weather_source"] == "forecast"


# --------------------------------------------------------------------------- malformed input
@pytest.mark.parametrize("path,body,field", [
    ("/predict/conditional", {"site_id": SITE, "gt": "abc"}, "gt"),
    ("/predict/conditional", {"site_id": SITE, "temp_mid_avg": 20}, "gt"),
    ("/predict/conditional", {"site_id": SITE, "gt": 800, "irradiance": 800}, "irradiance"),
    ("/predict/historical", {"site_id": SITE, "timestamp": "not a date"}, "timestamp"),
    ("/predict/physics", {"gt_or_ghi": 700, **PHYS, "rated_capacity_w": -5}, "rated_capacity_w"),
    ("/ask", {"question": ""}, "question")])
def test_malformed_input_is_a_422_that_names_the_field(client, path, body, field):
    r = client.post(path, json=body)
    assert r.status_code == 422 and r.json()["error"] == "invalid_request" and field in r.json()["detail"]


def test_misuse_the_pipeline_rejects_is_a_422_or_404_with_its_message(client):
    r = client.post("/predict/forecast", json={"site_id": SITE, "origin": "2010-05-14 12:00", "horizon_minutes": 45})
    assert r.status_code == 422 and "not trained" in r.json()["detail"]
    r = client.post("/predict/historical", json={"site_id": SITE, "timestamp": "1999-01-01 12:00"})
    assert r.status_code == 404 and "not in the cleaned record" in r.json()["detail"]
    r = client.post("/predict/conditional", json={**HARD, "site_id": "nowhere"})
    assert r.status_code == 404


# --------------------------------------------------------------------------- /ask
def test_ask_returns_the_whole_glass_box_from_one_response(client):
    r = client.post("/ask", json={"question": _dev("T4-10"), "site_id": SITE})
    assert r.status_code == 200, r.text
    j = r.json()
    a = j["answer"]
    assert a["status"] == "answered" and a["text"] and a["final_sentences"][0]["evidence_ids"]
    assert {e["type"] for e in a["evidence"]} >= {"model", "doc"} and all(e["source_ref"] for e in a["evidence"])
    assert a["attempts"][0]["claims"] and a["attempts"][0]["verdicts"][0]["evidence_id"]
    assert a["confidence"]["components"] and a["confidence"]["weights_used"]
    assert j["routing"]["rationale"] and j["routing"]["route"]
    assert [s["node"] for s in j["trace"]][0] == "router" and all("latency_s" in s for s in j["trace"])
    assert j["api_attempts"] == 0 and j["model_name"] and j["model_version"] == "src/ as at run commit fe35867"


def test_abstention_is_a_200_with_its_code(client):
    j = client.post("/ask", json={"question": _dev("T6-04"), "site_id": SITE}).json()
    assert j["answer"]["status"] == "abstained" and j["answer"]["abstain_code"] == "A2_INSUFFICIENT_EVIDENCE"
    j = client.post("/ask", json={"question": _dev("T3-10"), "site_id": SITE}).json()
    assert j["answer"]["abstain_code"] == "A1_OUT_OF_DISTRIBUTION"


def test_off_topic_question_is_an_a5_abstention(client, monkeypatch):
    import src.agents.router as R
    monkeypatch.setattr(R, "route", lambda q: R.Routing(route="NONE", capabilities=(), rationale="stub"))
    r = client.post("/ask", json={"question": "What is the capital of France?"})
    assert r.status_code == 200 and r.json()["answer"]["abstain_code"] == "A5_OUT_OF_SCOPE"
    assert not r.json()["answer"]["final_sentences"]


NEW = "How does snow affect the output of vertical bifacial PV fences 8d1f?"


def test_ask_refuses_cleanly_when_the_budget_is_exhausted_and_still_serves_cached_questions(client, monkeypatch):
    from api import deps
    real = deps.budget
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-value-not-real-0000")
    monkeypatch.setattr(deps, "budget", lambda: {**real(), "key_configured": True, "used": 450, "remaining": 0,
                                                 "enough_for_a_new_question": False})
    r = client.post("/ask", json={"question": NEW})
    assert r.status_code == 429 and r.json()["error"] == "daily_budget_exhausted"
    assert "450/450" in r.json()["detail"] and "Nothing was sent" in r.json()["detail"] and r.json()["budget"]
    assert "test-key-value" not in r.text
    r = client.post("/ask", json={"question": _dev("T5-10"), "site_id": SITE})
    assert r.status_code == 200 and r.json()["api_attempts"] == 0


def test_ask_without_a_key_is_a_503_for_a_new_question(client):
    r = client.post("/ask", json={"question": NEW})
    assert r.status_code == 503 and r.json()["error"] == "no_api_key"


def test_a_failed_llm_is_a_503_not_an_abstention(client, monkeypatch):
    from api.routes import ask
    out = {"answer": {"status": "error", "abstain_code": "LLM_UNAVAILABLE", "abstain_reason": "router failed: 503"}}
    monkeypatch.setattr(ask, "_run", lambda q, live, site_id=None: (out, []))
    r = client.post("/ask", json={"question": NEW})
    assert r.status_code == 503 and r.json()["error"] == "llm_unavailable"


def test_held_out_question_is_closed_until_scored(client, monkeypatch):
    from api import deps
    test_q = next(q["question"] for q in deps._questions() if q["split"] == "test")
    if deps.scored():
        pytest.skip("grading sheet already scored")
    r = client.post("/ask", json={"question": test_q})
    assert r.status_code == 403 and r.json()["error"] == "held_out_while_grading"


def _evaluation_state():
    """Names, sizes and mtimes only: the files themselves are never opened."""
    ev = ROOT / "artifacts" / "evaluation"
    if not ev.exists():
        return {}
    # files by size and mtime; directories by name only (Windows reports a directory's size inconsistently)
    return {str(p.relative_to(ev)): (p.stat().st_size, p.stat().st_mtime_ns) if p.is_file() else "dir"
            for p in ev.rglob("*")}


def test_ask_writes_nothing_to_the_evaluation_folder(client):
    from app.components import demo_guard as G
    before = _evaluation_state()
    assert client.post("/ask", json={"question": _dev("T7-06"), "site_id": SITE}).status_code == 200
    assert _evaluation_state() == before
    with pytest.raises(G.EvaluationWriteBlocked):
        G.check("open", (str(Path(G.PROTECTED) / "probe.json"), "w", 0))


# --------------------------------------------------------------------------- operational
def test_the_key_is_scrubbed_from_anything_returned_or_logged(monkeypatch):
    from api import deps
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyTESTONLY-0123456789abcdef")
    assert "TESTONLY" not in deps.scrub("error calling ...?key=AIzaSyTESTONLY-0123456789abcdef: 400")
    assert "TESTONLY" not in deps.scrub("plain AIzaSyTESTONLY-0123456789abcdef text")
    import logging
    # uvicorn's access log formats with five positional args: the filter must keep them
    rec = logging.LogRecord("uvicorn.access", logging.INFO, __file__, 1, '%s - "%s %s HTTP/%s" %d',
                            ("127.0.0.1:5", "GET", "/x?key=AIzaSyTESTONLY-0123456789abcdef", "1.1", 200), None)
    assert deps.ScrubKey().filter(rec)
    line = logging.Formatter("%(message)s").format(rec)
    assert line.startswith('127.0.0.1:5 - "GET /x?key=') and "TESTONLY" not in line and line.endswith("200")


def test_app_is_not_in_debug_and_src_pipeline_files_are_byte_identical_to_the_run_commit():
    from api import deps
    from api.main import app
    assert app.debug is False
    assert deps.pipeline_changes() == []                      # nothing modified, deleted, renamed or added unlisted
    run_files = subprocess.run(["git", "ls-tree", "-r", "--name-only", "fe35867", "--", "src"], cwd=ROOT,
                               capture_output=True, text=True).stdout.split()
    assert len(run_files) > 40
    for f in run_files:                                       # byte for byte, working copy against the run commit
        blob = subprocess.run(["git", "show", f"fe35867:{f}"], cwd=ROOT, capture_output=True).stdout
        crlf, lf = bytes([13, 10]), bytes([10])               # checkout line endings are not a content change
        assert (ROOT / f).read_bytes().replace(crlf, lf) == blob.replace(crlf, lf), f
