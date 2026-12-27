import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from api.access import ENV_KEY
from api.main import app
from api.routes import sites
from src.registry import site_dir


def test_role_boundary(monkeypatch):
    admin, reader = "a" * 44, "b" * 44
    digest = lambda t: hashlib.sha256(t.encode()).hexdigest()
    monkeypatch.setenv(
        ENV_KEY,
        json.dumps(
            {
                digest(admin): {"role": "admin"},
                digest(reader): {"role": "reader", "sites": ["demo"]},
            }
        ),
    )
    monkeypatch.setattr(sites, "_site", lambda sid: {"site": sid})
    client = TestClient(app)
    for prefix in ("", "/api/v1"):
        url = prefix + "/sites/demo"
        assert client.get(url).status_code == 401
        headers = {"Authorization": "Bearer " + reader}
        assert client.get(url, headers=headers).json() == {"site": "demo"}
        for path in ["/sites/other", "/sites", "/ask", "/metrics"]:
            r = client.get(prefix + path, headers=headers)
            assert (
                r.status_code == 403 and r.json()["request_id"] and reader not in r.text
            )
        assert client.post(url, headers=headers).status_code == 403
        assert (
            client.get(url, headers={"Authorization": "Bearer " + admin}).status_code
            == 200
        )
    monkeypatch.setenv(ENV_KEY, "")
    assert client.get("/sites/demo").status_code == 503


@pytest.mark.parametrize(
    "value", ["..", ".", "folder/site", "folder\\site", "C:site", "x."]
)
def test_site_id_is_one_directory(value):
    with pytest.raises(KeyError):
        site_dir(value)


def test_duplicate_principal_or_role_is_rejected(monkeypatch):
    token = "y" * 44
    key = hashlib.sha256(token.encode()).hexdigest()
    client = TestClient(app)
    for policy in [
        '{"%s":{"role":"reader","role":"admin"}}' % key,
        '{"%s":{"role":"reader"},"%s":{"role":"admin"}}' % (key, key),
    ]:
        monkeypatch.setenv(ENV_KEY, policy)
        result = client.get("/sites", headers={"Authorization": "Bearer " + token})
        assert result.status_code == 503
        assert token not in result.text and key not in result.text


def test_scrub_credentials_in_exception_and_access_messages(monkeypatch):
    from api.deps import scrub

    monkeypatch.setenv("GEMINI_API_KEY", "fixture_only_key")
    token = "t" * 46
    for raw in [
        f"Authorization: bEaReR {token}",
        f"GET /?access_token={token}&keep=1",
        f"KEY={token}",
    ]:
        assert token not in scrub(raw)
        assert "[redacted]" in scrub(raw)
    assert scrub("fixture_only_key") == "[redacted]"
