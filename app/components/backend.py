"""The API backend, as the app sees it: its address comes from the environment (``SOLAR_API_URL``, e.g.
``http://api:8000`` inside the compose network), never from code. With no address set (a local single-process run)
nothing is checked and nothing is shown. With an address set, the sidebar status gains one line when the backend is
unreachable or not ready, naming the cause.

The pages compute in this process (they import ``src`` directly), so they keep working while the backend is down;
the line says exactly that the API is not answering.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Optional

import streamlit as st

ENV = "SOLAR_API_URL"
TIMEOUT_S = 2.0


def url() -> Optional[str]:
    u = os.environ.get(ENV, "").strip().rstrip("/")
    return u or None


@st.cache_data(ttl=15, show_spinner=False)
def probe(base: str) -> dict:
    """{"ok", "reason"} from GET <base>/api/v1/ready (cached 15 s so a rerun never waits on the network twice)."""
    try:
        with urllib.request.urlopen(f"{base}/api/v1/ready", timeout=TIMEOUT_S) as r:
            return {"ok": True, "reason": ""} if r.status == 200 else {"ok": False, "reason": f"HTTP {r.status}"}
    except urllib.error.HTTPError as exc:
        try:
            checks = json.loads(exc.read() or b"{}").get("checks", {})
            failing = [k for k, v in checks.items() if not v.get("ok")]
        except ValueError:
            failing = []
        return {"ok": False, "reason": f"not ready ({', '.join(failing)})" if failing else f"HTTP {exc.code}"}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        return {"ok": False, "reason": f"unreachable ({type(reason).__name__ if not isinstance(reason, str) else reason})"}


def status_flags() -> list[str]:
    base = url()
    if base is None:
        return []
    p = probe(base)
    return [] if p["ok"] else [f"Backend unavailable: the API is {p['reason']}"]
