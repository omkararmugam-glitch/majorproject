"""Operational plumbing for the API: readiness checks, build information, request metrics, a body-size limit and a
per-client rate limit. Read-only over the pipeline: nothing here loads, trains or writes a model.

/ready answers "can this process serve now?":
  models     every frozen model listed in artifacts/sites/FROZEN_MODEL_VERSIONS.json is on disk with its recorded
             SHA-256 (a changed or missing frozen model is NOT ready), and every registered site's site.json parses
  database   the activity store (SOLAR_ACTIVITY_DB) opens and answers a query (or its folder is writable when the
             file has not been created yet)
  writable   every directory in ``ApiSettings.writable_list()`` accepts a file (created and removed again)
  build      Python and key library versions and the git commit, from the image's BUILD_INFO.json
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sqlite3
import threading
import time
import uuid
from collections import defaultdict
from importlib import metadata
from pathlib import Path

from api.settings import ROOT, ApiSettings

KEY_LIBRARIES = ("fastapi", "uvicorn", "pydantic", "streamlit", "numpy", "pandas", "scikit-learn", "xgboost",
                 "lightgbm", "torch", "pvlib", "sentence-transformers", "fpdf2")
EXEMPT = ("/health", "/ready", "/metrics", "/api/v1/health", "/api/v1/ready", "/api/v1/metrics")
STARTED = time.time()


# --------------------------------------------------------------------------- build info
def build_info(settings: ApiSettings) -> dict:
    """From the image's BUILD_INFO.json when present (written at build time), else from this environment."""
    p = Path(settings.build_info_file)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    libs = {}
    for name in KEY_LIBRARIES:
        try:
            libs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    commit = os.environ.get("SOLAR_GIT_COMMIT", "")
    if not commit:
        import subprocess
        try:
            commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                    timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            commit = ""
    return {"python": platform.python_version(), "libraries": libs, "git_commit": commit or "unknown",
            "source": "running environment (no BUILD_INFO.json)"}


# --------------------------------------------------------------------------- readiness
_HASHES: dict[tuple, str] = {}


def _sha256(p: Path) -> str:
    st = p.stat()
    key = (str(p), st.st_size, st.st_mtime_ns)          # hashed once per file version, not on every probe
    if key not in _HASHES:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        _HASHES[key] = h.hexdigest()
    return _HASHES[key]


def check_models() -> dict:
    from src.config import CFG
    from src.registry import list_sites
    out: dict = {"ok": True, "frozen": {}, "sites": 0, "problems": []}
    rec = CFG.MODELS_DIR / "FROZEN_MODEL_VERSIONS.json"
    if not rec.exists():
        out["ok"] = False
        out["problems"].append("FROZEN_MODEL_VERSIONS.json is missing: the frozen artifacts are not mounted")
        return out
    frozen = json.loads(rec.read_text(encoding="utf-8"))
    sdir = CFG.MODELS_DIR / frozen["site_id"]
    for name, m in frozen.get("models", {}).items():
        p = sdir / name
        if not p.exists():
            state = "missing"
        else:
            state = "ok" if _sha256(p) == m["sha256"] else "sha256 differs from the frozen record"
        out["frozen"][f"{frozen['site_id']}/{name}"] = state
        if state != "ok":
            out["ok"] = False
            out["problems"].append(f"{frozen['site_id']}/{name}: {state}")
    for sid in list_sites():
        try:
            json.loads((CFG.MODELS_DIR / sid / "site.json").read_text(encoding="utf-8"))
            out["sites"] += 1
        except (OSError, ValueError) as exc:
            out["ok"] = False
            out["problems"].append(f"{sid}/site.json unreadable ({type(exc).__name__})")
    return out


def check_database() -> dict:
    from app.components.activity import db_path
    p = db_path()
    if not p.exists():
        ok = _writable(p.parent)
        return {"ok": ok, "engine": "sqlite", "state": "not created yet; folder " + ("writable" if ok else "NOT writable")}
    try:
        con = sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True, timeout=3)
        try:
            con.execute("SELECT count(*) FROM sqlite_master").fetchone()
        finally:
            con.close()
        return {"ok": True, "engine": "sqlite", "state": "answers queries"}
    except sqlite3.Error as exc:
        return {"ok": False, "engine": "sqlite", "state": f"{type(exc).__name__}: {exc}"}


def _writable(d: Path) -> bool:
    try:
        d.mkdir(parents=True, exist_ok=True)
        probe = d / f".ready-probe-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        probe.write_bytes(b"")
        probe.unlink()
        return True
    except OSError:
        return False


def check_writable(settings: ApiSettings) -> dict:
    dirs = {str(d.relative_to(ROOT)) if d.is_relative_to(ROOT) else d.name or str(d): _writable(d)
            for d in settings.writable_list()}
    return {"ok": all(dirs.values()), "dirs": dirs}


def readiness(settings: ApiSettings) -> dict:
    checks = {}
    for name, fn in (("models", check_models), ("database", check_database),
                     ("writable", lambda: check_writable(settings))):
        try:
            checks[name] = fn()
        except Exception as exc:  # noqa: BLE001  (a failed check is a not-ready answer, never a 500)
            checks[name] = {"ok": False, "problems": [f"{type(exc).__name__}"]}
    ready = all(c["ok"] for c in checks.values())
    return {"status": "ready" if ready else "not_ready", "environment": settings.environment, "checks": checks,
            "build": build_info(settings), "uptime_s": round(time.time() - STARTED, 1)}


# --------------------------------------------------------------------------- metrics
class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.count: dict[tuple, int] = defaultdict(int)
        self.seconds: dict[tuple, float] = defaultdict(float)

    def add(self, method: str, route: str, status: int, dt: float) -> None:
        with self.lock:
            self.count[(method, route, status)] += 1
            self.seconds[(method, route)] += dt

    def text(self) -> str:
        lines = ["# HELP solar_api_requests_total Requests by method, route template and status.",
                 "# TYPE solar_api_requests_total counter"]
        with self.lock:
            for (m, r, s), n in sorted(self.count.items()):
                lines.append(f'solar_api_requests_total{{method="{m}",route="{r}",status="{s}"}} {n}')
            lines += ["# HELP solar_api_request_seconds_sum Time spent serving requests, by route template.",
                      "# TYPE solar_api_request_seconds_sum counter"]
            for (m, r), t in sorted(self.seconds.items()):
                lines.append(f'solar_api_request_seconds_sum{{method="{m}",route="{r}"}} {t:.6f}')
        lines += ["# HELP solar_api_uptime_seconds Seconds since the process started.",
                  "# TYPE solar_api_uptime_seconds gauge", f"solar_api_uptime_seconds {time.time() - STARTED:.1f}"]
        return "\n".join(lines) + "\n"


METRICS = Metrics()


# --------------------------------------------------------------------------- body size (pure ASGI: also bounds streamed bodies)
class BodySizeLimit:
    def __init__(self, app, max_bytes_fn):
        self.app, self.max_bytes_fn = app, max_bytes_fn

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        limit = self.max_bytes_fn()
        declared = dict(scope.get("headers") or []).get(b"content-length")
        if declared is not None and declared.isdigit() and int(declared) > limit:
            return await _too_large(scope, send, limit)
        seen = 0

        async def counted():
            nonlocal seen
            msg = await receive()
            if msg["type"] == "http.request":
                seen += len(msg.get("body", b""))
                if seen > limit:
                    raise _TooLarge()
            return msg
        try:
            await self.app(scope, counted, send)
        except _TooLarge:
            await _too_large(scope, send, limit)


class _TooLarge(Exception):
    pass


async def _too_large(scope, send, limit: int):
    rid = dict(scope.get("headers") or []).get(b"x-request-id", b"").decode("latin-1")
    body = json.dumps({"error": "payload_too_large", "detail": f"request body larger than {limit} bytes",
                       "request_id": rid or None}).encode()
    await send({"type": "http.response.start", "status": 413,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})
