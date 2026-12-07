"""FastAPI app: the frozen pipeline over HTTP. Additive only; ``src/`` is imported, never modified.

Run from the project root (binds 127.0.0.1 by default):  uvicorn api.main:app --reload

UNAUTHENTICATED AND INTENDED FOR LOCALHOST. Do not bind it to 0.0.0.0 or expose it on a network.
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

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.exceptions import RequestValidationError  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from starlette.exceptions import HTTPException as StarletteHTTPException  # noqa: E402

from app.components import demo_guard  # noqa: E402
from api import deps  # noqa: E402
from api import rag_middleware  # noqa: E402
from api.routes import ask, predict, rag, sites, system  # noqa: E402

demo_guard.install()           # this process cannot write to artifacts/evaluation/ (the evaluated run)
log = logging.getLogger("api")
NOTICE = "Unauthenticated and intended for localhost only."


@asynccontextmanager
async def lifespan(_: FastAPI):
    deps.install_log_scrubber()
    deps.load_all(verifier=os.environ.get("API_SKIP_VERIFIER_LOAD") != "1")
    yield


app = FastAPI(
    title="Solar PV prediction and evidence-grounded decision support",
    version="1.0.0", debug=False, lifespan=lifespan,
    description=(f"**{NOTICE}** HTTP access to the frozen pipeline: the trained PV power models, the physics "
                 "model, day-ahead forecasting and the agent (`/ask`) with its full evidence trail.\n\n"
                 "* Out-of-domain input is a valid result: **HTTP 200**, `in_domain: false`, reason codes and, on "
                 "hard out-of-domain, `predicted_pmax: null` (a refusal, not zero output).\n"
                 "* An abstention is a normal 200 with its reason code (A1 out of domain, A2 not covered, "
                 "A5 out of scope, A6 false premise, ...).\n"
                 "* `/ask` makes live LLM calls within a daily budget (`GET /budget`); repeated questions are free.\n"
                 "* Constraints as data: `GET /limitations`."),
    openapi_tags=[{"name": "prediction", "description": "Part A models; OOD is a 200 with reasons"},
                  {"name": "agent", "description": "The full agent graph, returned whole"},
                  {"name": "sites", "description": "Site registry"},
                  {"name": "system", "description": "Health, budget, limitations"},
                  {"name": "rag", "description": "GridMind knowledge copilot (synthetic corpus): cited answers, "
                                                 "confidence, abstention; decision support only"}])

for r in (predict.router, ask.router, sites.router, system.router, rag.router):
    app.include_router(r)
rag_middleware.install(app, rag.load_settings().cors_origins)


@app.get("/", tags=["system"], summary="What this service is")
def root() -> dict:
    return {"service": app.title, "notice": NOTICE, "docs": "/docs", "openapi": "/openapi.json",
            "limitations": "/limitations", "health": "/health", "pipeline_version": deps.src_version()}


@app.exception_handler(StarletteHTTPException)
async def http_error(_: Request, exc: StarletteHTTPException):
    d = exc.detail if isinstance(exc.detail, dict) else {"error": "http_error", "detail": str(exc.detail)}
    return JSONResponse(status_code=exc.status_code, content=d)


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    problems = [{"field": ".".join(str(p) for p in e["loc"] if p != "body"), "problem": e["msg"],
                 "got": deps.scrub(repr(e.get("input")))[:200]} for e in exc.errors()]
    text = "; ".join(f"{p['field'] or 'body'}: {p['problem']}" for p in problems)
    return JSONResponse(status_code=422, content={"error": "invalid_request", "detail": text, "problems": problems})


@app.exception_handler(Exception)
async def fault(_: Request, exc: Exception):
    log.error("unhandled %s: %s", type(exc).__name__, deps.scrub(str(exc)))     # no traceback text with secrets
    return JSONResponse(status_code=500, content={"error": "internal_error",
                                                  "detail": f"{type(exc).__name__}: {deps.scrub(str(exc))[:300]}"})
