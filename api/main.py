"""FastAPI app: the frozen pipeline over HTTP. Additive only; ``src/`` is imported, never modified.

Run from the project root (binds 127.0.0.1 by default):  uvicorn api.main:app --reload

LOCALHOST ONLY. Authentication is optional and off by default. Do not bind it to 0.0.0.0 or expose it on a network.
"""
from __future__ import annotations

import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import time  # noqa: E402

from fastapi import APIRouter, FastAPI, Request  # noqa: E402
from fastapi.exceptions import RequestValidationError  # noqa: E402
from fastapi.responses import JSONResponse, PlainTextResponse  # noqa: E402
from starlette.exceptions import HTTPException as StarletteHTTPException  # noqa: E402

from app.components import demo_guard  # noqa: E402
from api import deps  # noqa: E402
from api import ops  # noqa: E402
from api import rag_middleware  # noqa: E402
from api.routes import ask, jobs, predict, rag, sites, system  # noqa: E402
from api.settings import get_settings  # noqa: E402

demo_guard.install()           # this process cannot write to artifacts/evaluation/ (the evaluated run)
log = logging.getLogger("api")
NOTICE = ("Local bearer policy configured." if "GRIDMIND_ACCESS_POLICY" in os.environ else
          "Unauthenticated and intended for localhost only.")
SETTINGS = get_settings()
API_V1 = "/api/v1"


@asynccontextmanager
async def lifespan(_: FastAPI):
    deps.install_log_scrubber()
    deps.load_all(verifier=os.environ.get("API_SKIP_VERIFIER_LOAD") != "1")
    yield


app = FastAPI(
    title="Solar PV prediction and evidence-grounded decision support",
    version="1.0.0", debug=False, lifespan=lifespan,
    docs_url="/docs" if SETTINGS.docs_enabled else None, redoc_url="/redoc" if SETTINGS.docs_enabled else None,
    openapi_url="/openapi.json" if SETTINGS.docs_enabled else None,
    description=(f"**{NOTICE}** HTTP access to the frozen pipeline: the trained PV power models, the physics "
                 "model, day-ahead forecasting and the agent (`/ask`) with its full evidence trail.\n\n"
                 "* Out-of-domain input is a valid result: **HTTP 200**, `in_domain: false`, reason codes and, on "
                 "hard out-of-domain, `predicted_pmax: null` (a refusal, not zero output).\n"
                 "* An abstention is a normal 200 with its reason code (A1 out of domain, A2 not covered, "
                 "A5 out of scope, A6 false premise, ...).\n"
                 "* `/ask` makes live LLM calls within a daily budget (`GET /budget`); repeated questions are free.\n"
                 "* Constraints as data: `GET /limitations`.\n"
                 f"* Versioned routes live under `{API_V1}`; the unversioned paths remain for existing clients (deprecated).\n"
                 "* `/ready` checks the frozen model files, the database and the writable volumes; `/metrics` is "
                 "plain-text request counters."),
    openapi_tags=[{"name": "prediction", "description": "Part A models; OOD is a 200 with reasons"},
                  {"name": "agent", "description": "The full agent graph, returned whole"},
                  {"name": "sites", "description": "Site registry"},
                  {"name": "system", "description": "Health, budget, limitations"},
                  {"name": "rag", "description": "GridMind knowledge copilot (synthetic corpus): cited answers, "
                                                 "confidence, abstention; decision support only"}])

ops_router = APIRouter(tags=["system"])


@ops_router.get("/ready", summary="Ready to serve: frozen model files, database, writable volumes, build info",
                responses={503: {"description": "Not ready: the failing checks are named"}})
def ready() -> JSONResponse:
    r = ops.readiness(app.state.settings)
    return JSONResponse(status_code=200 if r["status"] == "ready" else 503, content=r)


@ops_router.get("/metrics", summary="Request counters and latency sums (Prometheus text format)",
                response_class=PlainTextResponse)
def metrics() -> str:
    return ops.METRICS.text()


for r in (predict.router, ask.router, sites.router, system.router, rag.router, ops_router):
    app.include_router(r, prefix=API_V1)                         # the versioned contract (documented)
    app.include_router(r, deprecated=True)                       # unversioned: kept for existing clients
app.include_router(jobs.router, prefix=API_V1)
app.state.settings = SETTINGS
app.state.limiter = rag_middleware.RateLimiter(SETTINGS.rate_limit_per_minute or 1)


@app.middleware("http")
async def limit_and_measure(request: Request, call_next):
    """Per-client rate limit on every route but health, readiness, metrics and docs; request counters; one access
    log line with the request id. Runs inside the request-id middleware, so the id is already set."""
    path = request.url.path
    rid = rag_middleware.request_id(request)
    if (app.state.settings.rate_limit_per_minute and request.method != "OPTIONS" and path not in ops.EXEMPT
            and not path.startswith(("/docs", "/redoc", "/openapi"))):
        try:
            app.state.limiter.check(request)
        except StarletteHTTPException as exc:
            return JSONResponse(status_code=429, headers=exc.headers, content={**exc.detail, "request_id": rid})
    from api.access import ENV_KEY, deny
    t = time.perf_counter()
    response = deny(request, rid)
    if response is None:
        response = await call_next(request)
    if ENV_KEY in os.environ:
        response.headers["Cache-Control"] = "private, no-store"
    dt = time.perf_counter() - t
    route = getattr(request.scope.get("route"), "path", "unmatched")
    ops.METRICS.add(request.method, route, response.status_code, dt)
    log.info("%s %s %s %.3fs request_id=%s", request.method, route, response.status_code, dt, rid)
    return response


rag_middleware.install(app, SETTINGS.cors_list())              # CORS and the request id (outer layers)
app.add_middleware(ops.BodySizeLimit, max_bytes_fn=lambda: app.state.settings.max_body_bytes)


@app.get("/", tags=["system"], summary="What this service is")
def root() -> dict:
    return {"service": app.title, "notice": NOTICE, "docs": "/docs", "openapi": "/openapi.json",
            "limitations": "/limitations", "health": "/health", "ready": "/ready", "api_v1": API_V1,
            "pipeline_version": deps.src_version()}


@app.exception_handler(StarletteHTTPException)
async def http_error(request: Request, exc: StarletteHTTPException):
    d = exc.detail if isinstance(exc.detail, dict) else {"error": {404: "not_found", 405: "method_not_allowed"}.get(
        exc.status_code, "http_error"), "detail": str(exc.detail)}
    return JSONResponse(status_code=exc.status_code, headers=getattr(exc, "headers", None),
                        content={**d, "request_id": d.get("request_id") or rag_middleware.request_id(request)})


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    problems = [{"field": ".".join(str(p) for p in e["loc"] if p != "body"), "problem": e["msg"],
                 "got": deps.scrub(repr(e.get("input")))[:200]} for e in exc.errors()]
    text = "; ".join(f"{p['field'] or 'body'}: {p['problem']}" for p in problems)
    return JSONResponse(status_code=422, content={"error": "invalid_request", "detail": text, "problems": problems,
                                                  "request_id": rag_middleware.request_id(request)})


@app.exception_handler(Exception)
async def fault(request: Request, exc: Exception):
    rid = rag_middleware.request_id(request)
    # the type and message go to the server log only (key-scrubbed); the client gets the request id to quote
    log.error("unhandled %s request_id=%s: %s", type(exc).__name__, rid, deps.scrub(str(exc)))
    return JSONResponse(status_code=500, content={"error": "internal_error", "request_id": rid,
                                                  "detail": "internal error; quote the request id to the operator"})
