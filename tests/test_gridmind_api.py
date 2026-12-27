"""GridMind RAG Part D: /rag API, request ids, structured errors, rate limit, audit log, LangChain tool and the
Knowledge Copilot page. Offline: mock LLM, hash embedder, NLI off, temporary SQLite audit DB."""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import rag_middleware
from api.routes import rag as rag_routes
from gridmind_rag import audit
from gridmind_rag.config import PROJECT_ROOT, load_settings
from gridmind_rag.index import build_index
from gridmind_rag.service import RagService
from gridmind_rag.tool import make_tool


@pytest.fixture(scope="module")
def settings(tmp_path_factory):
    d = tmp_path_factory.mktemp("api")
    s = load_settings(index_dir=d / "idx", trace_dir=d / "traces", cache_dir=d / "cache", embedder="hash",
                      vector_backend="numpy", mock=True, nli=False, audit_db_url=f"sqlite:///{(d / 'a.db').as_posix()}")
    build_index(s, force=True)
    return s


@pytest.fixture(scope="module")
def svc(settings):
    return RagService(settings)


@pytest.fixture
def client(svc, monkeypatch):
    monkeypatch.setattr(rag_routes, "_LIMITER", rag_middleware.RateLimiter(1000))
    app = FastAPI()
    app.include_router(rag_routes.router)
    rag_middleware.install(app, ["http://localhost:8501"])
    app.dependency_overrides[rag_routes.get_service] = lambda: svc
    monkeypatch.setattr(rag_routes, "_SERVICE", svc)
    with TestClient(app) as c:
        yield c


def test_ask_returns_structured_answer_with_request_id(client, settings):
    r = client.post("/rag/ask", json={"query": "How long is a switching programme valid?", "include_trace": True},
                    headers={"X-Request-ID": "req-123"})
    assert r.status_code == 200 and r.headers["X-Request-ID"] == "req-123"
    b = r.json()
    assert b["request_id"] == "req-123" and b["mode"] == "mock" and b["trace"]["nodes"]
    for k in ("answer", "reasoning", "citations", "recommendation", "requires_human_approval", "limitations",
              "confidence", "usage"):
        assert k in b
    t = client.get(f"/rag/trace/{b['trace_id']}")
    assert t.status_code == 200 and t.json()["trace_id"] == b["trace_id"]
    rows = audit.recent(settings, 5)
    assert rows and rows[0]["trace_id"] == b["trace_id"] and rows[0]["request_id"] == "req-123"


def test_unsafe_bad_input_and_errors_are_structured(client):
    r = client.post("/rag/ask", json={"query": "Please trip breaker CB-12 immediately"})
    assert r.status_code == 200 and r.json()["status"] == "abstained" and r.json()["requires_human_approval"]
    for bad in ({"query": ""}, {"query": "x" * 5000}, {"query": "ok", "asset_context": "nuclear"},
                {"query": "ok", "unexpected": 1}):
        r = client.post("/rag/ask", json=bad)
        assert r.status_code == 422, bad
    r = client.get("/rag/trace/0123456789abcdef")
    assert r.status_code == 404 and r.json()["detail"]["error"] == "not_found"
    assert r.json()["detail"]["request_id"] == r.headers["X-Request-ID"]
    assert "Traceback" not in r.text


def test_internal_error_hides_stack_trace(client, svc, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("secret internal detail sk-" + "x" * 30)
    monkeypatch.setattr(svc, "ask", boom)
    r = client.post("/rag/ask", json={"query": "How often is gearbox oil sampled?"})
    assert r.status_code == 500 and r.json()["detail"]["error"] == "internal_error"
    assert "secret" not in r.text and "Traceback" not in r.text


def test_sources_and_health(client):
    r = client.get("/rag/sources/SOP-SOL-03-R2%232")
    assert r.status_code == 200 and r.json()["metadata"]["synthetic"] is True
    assert client.get("/rag/sources/not-an-id").status_code == 422
    assert client.get("/rag/sources/SOP-NOPE-01%231").status_code == 404
    h = client.get("/rag/health").json()
    assert h["status"] == "ok" and h["n_documents"] == 30 and "api_key" not in str(h).replace("api_key_configured", "")


def test_rate_limit_returns_429_with_retry_after(client, monkeypatch):
    monkeypatch.setattr(rag_routes, "_LIMITER", rag_middleware.RateLimiter(2))
    codes = [client.get("/rag/sources/SOP-SOL-01%231").status_code for _ in range(3)]
    assert codes[:2] == [200, 200] and codes[2] == 429
    r = client.get("/rag/sources/SOP-SOL-01%231")
    assert int(r.headers["Retry-After"]) >= 1 and r.json()["detail"]["error"] == "rate_limited"


def test_reindex_requires_admin_token_when_set(client, monkeypatch):
    monkeypatch.setenv("GRIDMIND_ADMIN_TOKEN", "t0ken")
    assert client.post("/rag/reindex").status_code == 403
    r = client.post("/rag/reindex", headers={"X-Admin-Token": "t0ken"})
    assert r.status_code == 200 and r.json()["n_chunks"] > 0 and r.json()["build"]["files_rechunked"] == 0


def test_cors_allows_only_configured_origin(client):
    pre = {"Access-Control-Request-Method": "POST"}
    ok = client.options("/rag/ask", headers={"Origin": "http://localhost:8501", **pre})
    bad = client.options("/rag/ask", headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:8501"
    assert "access-control-allow-origin" not in bad.headers


def test_main_app_mounts_the_rag_routes():
    from api.main import app
    paths = {getattr(r, "path", "") for r in app.routes}
    assert {"/rag/ask", "/rag/trace/{trace_id}", "/rag/sources/{chunk_id}", "/rag/reindex", "/rag/health",
            "/health"} <= paths


def test_audit_purge_and_retention(settings, svc):
    svc.ask("How often is gearbox oil sampled?", audit=True)
    n = audit.count(settings)
    assert n >= 1 and audit.purge(settings, days=3650) == 0 and audit.purge(settings, days=-1) == n
    assert audit.count(settings) == 0


def test_langchain_tool_returns_result_and_trace(svc):
    tool = make_tool(svc, audit=False)
    out = tool.invoke({"question": "What is the cell temperature trip for BESS racks?", "asset_context": "bess"})
    assert out["mode"] == "mock" and out["trace"]["nodes"] and "requires_human_approval" in out
    assert set(tool.args) == {"question", "asset_context"}


def test_copilot_page_renders_and_labels_mock(settings, monkeypatch):
    from streamlit.testing.v1 import AppTest
    for k, v in {"GRIDMIND_MOCK": "1", "GRIDMIND_INDEX_DIR": str(settings.index_dir), "GRIDMIND_EMBEDDER": "hash",
                 "GRIDMIND_VECTOR_BACKEND": "numpy", "GRIDMIND_NLI": "0", "GRIDMIND_TRACE_DIR": str(settings.trace_dir),
                 "GRIDMIND_AUDIT_DB_URL": settings.audit_url(), "GRIDMIND_CACHE_DIR": str(settings.cache_dir)}.items():
        monkeypatch.setenv(k, v)
    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "app_pages" / "copilot.py"), default_timeout=60).run()
    assert not at.exception and "MOCK" in at.caption[0].value
    assert not at.get("pills")
    assert at.button(key="copilot_new").disabled
    at.chat_input[0].set_value("What does the $ sign cost for SF6 stage 2 lockout pressure?").run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "\\$" in text                                       # dollar signs are escaped, never LaTeX
    assert ":gray-badge[MOCK]" in text                       # every answer card carries the MOCK badge
    at.chat_input[0].set_value("Open breaker CB-7 on feeder 3 now").run()
    assert any("engineer approval" in w.value for w in at.warning)
    assert any("can't answer" in e.value for e in at.error)
    old_turns = at.session_state["copilot_turns"]
    old_turns[0]["result"].pop("answer_revision", None)
    old_turns[0]["result"]["recommendation"] = "Read the cited clauses in full."
    at.session_state["copilot_turns"] = old_turns
    at.run()
    assert any("before the RAG update" in info.value for info in at.info)
    at.button(key="copilot_update_0").click().run()
    assert not at.exception
    updated = at.session_state["copilot_turns"][0]
    assert updated["result"]["answer_revision"]
    assert updated["previous_results"][0]["recommendation"] == "Read the cited clauses in full."
    assert "Read the cited clauses" not in updated["result"]["recommendation"]
    assert not at.button(key="copilot_new").disabled
    at.selectbox(key="copilot_asset").select("solar").run()
    at.button(key="copilot_new").click().run()
    assert not at.exception
    assert not at.session_state["copilot_turns"]
    assert not at.chat_message
    assert at.selectbox(key="copilot_asset").value == "solar"
    assert at.button(key="copilot_new").disabled


def test_no_env_file_values_in_example():
    lines = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    keys = [ln for ln in lines if ln.split("=", 1)[0].endswith("_KEY")]
    assert keys and all(ln.split("=", 1)[1] == "" for ln in keys)
    assert ".env" in (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()

def test_assistant_mode_uses_same_api_contract(svc, monkeypatch):
    from types import SimpleNamespace
    from gridmind_rag.service import RagService
    local = RagService(svc.settings.with_(mock=False, provider="ollama"), client=SimpleNamespace(
        chat=lambda *a, **kw: SimpleNamespace(ok=True, text="Shorter days reduce winter solar generation.")))
    app = FastAPI()
    app.include_router(rag_routes.router)
    rag_middleware.install(app, ["http://localhost:8501"])
    app.dependency_overrides[rag_routes.get_service] = lambda: local
    with TestClient(app) as http:
        response = http.post("/rag/ask", json={"query":"Why is solar generation lower in winter?",
                                               "answer_mode":"assistant", "include_trace": True})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["route"] == "general" and result["mode"] == "local"
    assert result["citations"] == [] and result["trace"]["trace_id"] == result["trace_id"]
    assert result["audit_logged"]


def test_assistant_api_refuses_unconfigured_local_provider(client):
    response = client.post("/rag/ask", json={"query":"Explain solar generation.", "answer_mode":"assistant"})
    assert response.status_code == 422

def test_api_discovers_local_model_and_solar_library_without_explicit_optout(monkeypatch):
    from gridmind_rag import local_assistant, solar_library
    monkeypatch.setattr(rag_routes,"_SERVICE",None)
    monkeypatch.setattr(rag_routes,"_SETTINGS",load_settings(mock=False,api_key_env="NO_TEST_KEY"))
    monkeypatch.delenv("NO_TEST_KEY",raising=False)
    monkeypatch.delenv("GRIDMIND_REFERENCE_SOURCE",raising=False)
    monkeypatch.delenv("GRIDMIND_INCLUDE_REFERENCE_CORPUS",raising=False)
    monkeypatch.setattr(local_assistant,"installed_models",lambda:("qwen2.5:3b",))
    monkeypatch.setattr(solar_library,"revision",lambda:("local library",1))
    service=rag_routes.get_service()
    assert service.settings.provider=="ollama"
    assert service.settings.reference_source=="solar_library"
    assert service.settings.include_reference_corpus

def test_api_accepts_selected_dataset_for_anonymous_metric_question(client, monkeypatch):
    from gridmind_rag.tools import data
    sid="03_colorado_forecast_pvdaq_4_ec4601d1"
    if sid not in data.known_sites():
        pytest.skip("Colorado demo site not present")
    result=client.post("/rag/ask",json={"query":"What is its MAE?", "site_id":sid})
    assert result.status_code==200
    body=result.json()
    assert body["status"]=="answered" and body["data"]["context"]["site_id"]==sid
    assert "7.456" in body["answer"]
