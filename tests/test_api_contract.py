"""API contract (api/main.py, api/ops.py, api/settings.py): every route exists unversioned (existing clients) and
under /api/v1 (documented), health and readiness, request ids, structured errors without stack traces, the body-size
limit, the rate limit, CORS from settings, metrics and the OpenAPI document. No model is loaded: the lifespan is not
run (TestClient without a context manager), so these checks are fast and offline."""
from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("API_SKIP_VERIFIER_LOAD", "1")


@pytest.fixture()
def api(monkeypatch, tmp_path):
    from api import rag_middleware
    from api.main import app
    from api.settings import ApiSettings
    monkeypatch.setenv("SOLAR_ACTIVITY_DB", str(tmp_path / "db" / "activity.db"))
    s = ApiSettings(writable_dirs=str(tmp_path / "w"), rate_limit_per_minute=1000, max_body_bytes=4096,
                    cors_origins="https://team.example")
    monkeypatch.setattr(app.state, "settings", s)
    monkeypatch.setattr(app.state, "limiter", rag_middleware.RateLimiter(1000))
    return app, TestClient(app, raise_server_exceptions=False)


def _paths(app, prefix=""):
    return {(r.path[len(prefix):] or "/", m) for r in app.routes if getattr(r, "methods", None)
            and r.path.startswith(prefix) for m in r.methods if m != "HEAD"}


def test_every_unversioned_route_is_also_served_under_api_v1(api):
    app, _ = api
    legacy = {(p, m) for p, m in _paths(app) if not p.startswith(("/api/v1", "/docs", "/redoc", "/openapi"))
              and p != "/"}
    v1 = _paths(app, "/api/v1")
    assert legacy and legacy <= v1, legacy - v1
    for must in ("/predict/conditional", "/predict/forecast", "/predict/dayahead", "/ask", "/sites", "/health",
                 "/budget", "/limitations", "/rag/ask", "/ready", "/metrics"):
        assert any(p == must for p, _ in v1), must


def test_openapi_documents_v1_and_marks_the_unversioned_paths_deprecated(api):
    _, c = api
    doc = c.get("/openapi.json").json()
    paths = doc["paths"]
    assert "/api/v1/predict/conditional" in paths and "/api/v1/ready" in paths
    assert not paths["/api/v1/predict/conditional"]["post"].get("deprecated")
    assert paths["/predict/conditional"]["post"]["deprecated"] is True
    ids = [op["operationId"] for p in paths.values() for op in p.values()]
    assert len(ids) == len(set(ids))                                          # no duplicate operation id
    assert c.get("/docs").status_code == 200


@pytest.mark.parametrize("path", ["/health", "/api/v1/health"])
def test_health_answers_without_loaded_models(api, path):
    _, c = api
    r = c.get(path)
    assert r.status_code == 200 and r.json()["status"] in ("ok", "degraded") and "pipeline_version" in r.json()


def test_ready_reports_models_database_writable_and_build(api):
    _, c = api
    r = c.get("/api/v1/ready")
    j = r.json()
    assert set(j["checks"]) == {"models", "database", "writable"}
    assert j["build"]["python"] and j["build"]["git_commit"] and "fastapi" in j["build"]["libraries"]
    assert (r.status_code == 200) == (j["status"] == "ready") == all(v["ok"] for v in j["checks"].values())


def test_ready_is_503_and_names_the_check_when_a_volume_is_not_writable(api, monkeypatch, tmp_path):
    app, c = api
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setattr(app.state.settings, "writable_dirs", str(blocker / "sub"))     # cannot create under a file
    r = c.get("/ready")
    assert r.status_code == 503 and r.json()["status"] == "not_ready" and not r.json()["checks"]["writable"]["ok"]


def test_ready_is_503_when_a_frozen_model_differs(api, monkeypatch, tmp_path):
    import json
    import shutil

    from src.config import CFG
    _, c = api
    real = CFG.MODELS_DIR / "FROZEN_MODEL_VERSIONS.json"
    if not real.exists():
        pytest.skip("frozen artifacts not on disk")
    rec = json.loads(real.read_text(encoding="utf-8"))
    name = next(iter(rec["models"]))
    d = tmp_path / "sites"
    (d / rec["site_id"]).mkdir(parents=True)
    shutil.copy(real, d / real.name)
    (d / rec["site_id"] / name).write_bytes(b"not the frozen model")
    old = CFG.MODELS_DIR
    object.__setattr__(CFG, "MODELS_DIR", d)
    try:
        r = c.get("/ready")
    finally:
        object.__setattr__(CFG, "MODELS_DIR", old)
    assert r.status_code == 503 and any("sha256 differs" in p for p in r.json()["checks"]["models"]["problems"])


def test_request_id_is_echoed_or_generated(api):
    _, c = api
    assert c.get("/health", headers={"X-Request-ID": "abc-123"}).headers["X-Request-ID"] == "abc-123"
    gen = c.get("/health", headers={"X-Request-ID": "bad id with spaces"}).headers["X-Request-ID"]
    assert gen != "bad id with spaces" and len(gen) == 32


def test_errors_are_structured_with_the_request_id(api):
    _, c = api
    r = c.get("/api/v1/no-such-route", headers={"X-Request-ID": "r1"})
    assert r.status_code == 404 and r.json() == {"error": "not_found", "detail": "Not Found", "request_id": "r1"}
    r = c.post("/api/v1/predict/conditional", json={"irradiance": "lots"}, headers={"X-Request-ID": "r2"})
    assert r.status_code == 422 and r.json()["error"] == "invalid_request" and r.json()["request_id"] == "r2"


def test_an_internal_error_returns_no_stack_trace_or_message(api):
    app, c = api

    def boom():
        raise RuntimeError("secret internal detail C:/Users/someone/file.py")
    app.add_api_route("/api/v1/_boom", boom)
    try:
        r = c.get("/api/v1/_boom", headers={"X-Request-ID": "r3"})
    finally:
        app.router.routes = [rt for rt in app.router.routes if getattr(rt, "path", "") != "/api/v1/_boom"]
    assert r.status_code == 500 and r.json()["error"] == "internal_error" and r.json()["request_id"] == "r3"
    assert "secret" not in r.text and "Traceback" not in r.text and "RuntimeError" not in r.text


def test_body_larger_than_the_limit_is_413(api):
    _, c = api
    r = c.post("/api/v1/predict/conditional", content=b"{" + b" " * 5000 + b"}",
               headers={"Content-Type": "application/json"})
    assert r.status_code == 413 and r.json()["error"] == "payload_too_large"


def test_rate_limit_is_429_with_retry_after_and_spares_health(api, monkeypatch):
    from api import rag_middleware
    app, c = api
    monkeypatch.setattr(app.state, "limiter", rag_middleware.RateLimiter(2))
    codes = [c.get("/api/v1/budget").status_code for _ in range(3)]
    assert codes[2] == 429
    r = c.get("/api/v1/budget")
    assert r.json()["error"] == "rate_limited" and int(r.headers["Retry-After"]) >= 1 and r.json()["request_id"]
    assert all(c.get("/health").status_code == 200 for _ in range(5))


def test_cors_allows_only_the_configured_origins():
    from api.settings import ApiSettings
    assert ApiSettings(cors_origins="https://a.example, https://b.example").cors_list() == ["https://a.example",
                                                                                           "https://b.example"]
    from api.main import app
    c = TestClient(app)
    origin = app.state.settings.cors_list()[0]
    ok = c.options("/api/v1/health", headers={"Origin": origin, "Access-Control-Request-Method": "GET"})
    bad = c.options("/api/v1/health", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"})
    assert ok.headers.get("access-control-allow-origin") == origin
    assert "access-control-allow-origin" not in bad.headers


def test_settings_come_from_the_environment(monkeypatch):
    from api.settings import ApiSettings
    monkeypatch.setenv("SOLAR_API_MAX_BODY_BYTES", "2048")
    monkeypatch.setenv("SOLAR_API_ENVIRONMENT", "staging")
    monkeypatch.setenv("SOLAR_API_DOCS_ENABLED", "false")
    s = ApiSettings()
    assert s.max_body_bytes == 2048 and s.environment == "staging" and s.docs_enabled is False
    assert "key" not in " ".join(ApiSettings.model_fields).lower()          # no secret is a setting


def test_metrics_counts_requests(api):
    _, c = api
    c.get("/api/v1/health")
    text = c.get("/metrics").text
    assert 'solar_api_requests_total{method="GET",route="/api/v1/health",status="200"}' in text
    assert "solar_api_uptime_seconds" in text
