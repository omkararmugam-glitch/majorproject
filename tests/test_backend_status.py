"""The app reaches the API through SOLAR_API_URL (app/components/backend.py) and shows a clear "backend unavailable"
line in the sidebar status when it does not answer; with no address set nothing is checked or shown."""
from __future__ import annotations

import io
import socket
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _closed_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()                                     # nothing listens there now
    return port


def test_no_address_means_no_check(monkeypatch):
    from app.components import backend
    monkeypatch.delenv("SOLAR_API_URL", raising=False)
    assert backend.url() is None and backend.status_flags() == []


def test_unreachable_backend_is_named(monkeypatch):
    from app.components import backend
    backend.probe.clear()
    monkeypatch.setenv("SOLAR_API_URL", f"http://127.0.0.1:{_closed_port()}/")
    flags = backend.status_flags()
    assert len(flags) == 1 and flags[0].startswith("Backend unavailable: the API is unreachable")


def test_not_ready_backend_names_the_failing_checks(monkeypatch):
    from app.components import backend
    backend.probe.clear()
    body = b'{"status": "not_ready", "checks": {"models": {"ok": false}, "database": {"ok": true}}}'

    def fake(url, timeout):
        raise urllib.error.HTTPError(url, 503, "Service Unavailable", {}, io.BytesIO(body))
    monkeypatch.setattr(backend.urllib.request, "urlopen", fake)
    monkeypatch.setenv("SOLAR_API_URL", "http://api:8000")
    assert backend.status_flags() == ["Backend unavailable: the API is not ready (models)"]


def test_the_sidebar_shows_the_unavailable_state(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    from app.components import backend
    backend.probe.clear()
    monkeypatch.setenv("SOLAR_API_URL", f"http://127.0.0.1:{_closed_port()}")
    monkeypatch.setenv("SOLAR_ACTIVITY_DB", str(tmp_path / "activity.db"))
    at = AppTest.from_file(str(ROOT / "app" / "main.py"), default_timeout=300).run()
    at.session_state["system_status"] = True
    at.run()
    sidebar = "\n".join(n.proto.body for n in at.sidebar.get("html"))
    assert "Backend unavailable: the API is unreachable" in sidebar
