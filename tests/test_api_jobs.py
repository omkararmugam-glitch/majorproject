import hashlib
import json
import sqlite3

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from api.access import ENV_KEY
from api.main import app
from api.routes import jobs
from app.components import activity
from app.components.outlook_archive import claim, retry


@pytest.fixture
def service(monkeypatch, tmp_path):
    monkeypatch.setattr(jobs, "list_sites", lambda: ["north", "east"])
    path = tmp_path / "jobs.sqlite"
    monkeypatch.setenv(activity.DB_ENV, str(path))
    keys = {}
    policy = {}
    for name, rule in {
        "admin": {"role": "admin"},
        "reader": {"role": "reader", "sites": ["north"]},
        "monitor": {"role": "reader", "sites": ["north"], "job_history": True},
    }.items():
        token = name * 10
        keys[name] = {"Authorization": "Bearer " + token}
        policy[hashlib.sha256(token.encode()).hexdigest()] = rule
    monkeypatch.setenv(ENV_KEY, json.dumps(policy))
    return TestClient(app), keys, path


URL = "/api/v1/sites/north/jobs"


def test_history_requires_explicit_scope_even_if_policy_disabled(service, monkeypatch):
    client, keys, path = service
    assert client.get(URL).status_code == 401
    assert client.get(URL, headers=keys["reader"]).status_code == 403
    for site in ("east", "missing"):
        assert client.get(f"/api/v1/sites/{site}/jobs", headers=keys["monitor"]).status_code == 403
    assert client.get("/api/v1/sites/missing/jobs", headers=keys["admin"]).status_code == 404
    assert client.post(URL, headers=keys["monitor"]).status_code == 403
    assert client.get(URL, headers=keys["monitor"]).json()["events"] == []
    assert not path.exists()
    monkeypatch.delenv(ENV_KEY)
    assert client.get(URL).status_code == 503
    assert client.get(URL, headers=keys["monitor"]).status_code == 503
    assert not path.exists()


def test_history_is_paginated_scoped_and_redacted(service):
    client, keys, _ = service
    now = pd.Timestamp("2026-02-01T15:00Z")
    token = claim("north", "slot", "v1", now, 3)
    claim("east", "confidential", "v2", now, 3)
    retry("north", "slot", "v1", token, now, ValueError("private"))
    assert claim("north", "slot", "v1", now + pd.Timedelta(minutes=3), 3)
    first = client.get(URL + "?limit=2", headers=keys["monitor"])
    assert first.status_code == 200 and first.headers["X-Request-ID"]
    assert "no-store" in first.headers["cache-control"]
    assert all(secret not in first.text for secret in (token, "confidential", "private", "ValueError"))
    assert first.json()["next_offset"] == 2
    assert [e["state"] for e in first.json()["events"]] == ["running", "retry"]
    second = client.get(URL + "?offset=2", headers=keys["admin"]).json()
    assert second["next_offset"] is None
    assert len(second["events"]) == 1 and second["events"][0]["attempt"] == 2
    for query in ("limit=101", "limit=0", "offset=-1", "offset=9223372036854775808"):
        assert client.get(URL + "?" + query, headers=keys["monitor"]).status_code == 422


def test_history_does_not_repair_corrupt_or_legacy_databases(service):
    client, keys, path = service
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE old (x INTEGER)")
    db.close()
    previous = path.read_bytes()
    assert client.get(URL, headers=keys["admin"]).json()["events"] == []
    assert path.read_bytes() == previous
    path.write_bytes(b"invalid sqlite contents")
    error = client.get(URL, headers=keys["admin"])
    assert error.status_code == 503 and error.json()["error"] == "job_history_unavailable"
    assert str(path) not in error.text
    assert path.read_bytes() == b"invalid sqlite contents"


def test_job_history_requires_boolean_scope(service, monkeypatch):
    client, keys, _ = service
    digest = hashlib.sha256(("monitor" * 10).encode()).hexdigest()
    for invalid in ("true", 1, ["north"], None):
        monkeypatch.setenv(ENV_KEY, json.dumps({
            digest: {"role": "reader", "sites": ["north"], "job_history": invalid},
        }))
        response = client.get(URL, headers=keys["monitor"])
        assert response.status_code == 503 and response.json()["error"] == "access_policy_invalid"


def test_browser_bearer_preflight_is_origin_limited(service):
    client, _, _ = service
    allowed = app.state.settings.cors_list()[0]
    headers = {"Origin": allowed, "Access-Control-Request-Method": "GET",
               "Access-Control-Request-Headers": "Authorization"}
    result = client.options(URL, headers=headers)
    assert result.status_code == 200
    assert result.headers["access-control-allow-origin"] == allowed
    assert "authorization" in result.headers["access-control-allow-headers"].lower()
    headers["Origin"] = "https://other.invalid"
    assert "access-control-allow-origin" not in client.options(URL, headers=headers).headers
