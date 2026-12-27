"""GridMind knowledge copilot over HTTP: /rag/ask, /rag/trace/{id}, /rag/sources/{chunk_id}, /rag/reindex,
/rag/health.

Decision support only: these routes return recommendations with evidence and a confidence score; none of them
operates equipment. Errors are structured ``{"error", "detail", "request_id"}`` with no stack trace.
"""
from __future__ import annotations

import logging
import os
import re
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from api.rag_middleware import RateLimiter, request_id
from gridmind_rag.config import load_settings
from gridmind_rag.llm import scrub

log = logging.getLogger("api.rag")
router = APIRouter(prefix="/rag", tags=["rag"])
_SETTINGS = load_settings()
_LIMITER = RateLimiter(_SETTINGS.api_rpm_per_client)
_SERVICE = None
_CHUNK_ID = re.compile(r"^[A-Z][A-Z0-9-]{1,40}#\d{1,4}$")
Asset = Literal["solar", "wind", "bess", "transformer", "switchgear", "grid", "thermal", "general"]
Arm = Literal["plain", "router", "router_grading", "full"]


def get_service():
    """The process-wide RagService (lazy: the index and models load on the first request)."""
    global _SERVICE
    if _SERVICE is None:
        from gridmind_rag.service import RagService
        settings = _SETTINGS
        if not settings.mock and not settings.api_key():
            from gridmind_rag.local_assistant import installed_models, local_settings
            models = installed_models()
            if models:
                selected = "qwen2.5:3b" if "qwen2.5:3b" in models else models[0]
                settings = local_settings(selected).with_(
                    include_reference_corpus=settings.include_reference_corpus,
                    reference_source=settings.reference_source)
        from gridmind_rag import solar_library
        if (solar_library.revision() and "GRIDMIND_REFERENCE_SOURCE" not in os.environ
                and ("GRIDMIND_INCLUDE_REFERENCE_CORPUS" not in os.environ
                     or settings.include_reference_corpus)):
            settings = settings.with_(include_reference_corpus=True, reference_source="solar_library")
        _SERVICE = RagService(settings)
    return _SERVICE


def rate_limit(request: Request) -> None:
    _LIMITER.check(request)


def _err(request: Request, status: int, code: str, detail: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"error": code, "detail": detail,
                                                     "request_id": request_id(request)})


Service = Annotated[Any, Depends(get_service)]


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    site_id: str | None = Field(None, max_length=160, pattern=r"^[A-Za-z0-9_-]+$")
    answer_mode: Literal["documents", "assistant"] = Field(
        "documents", description="Documents requires evidence. Assistant permits local model knowledge.")
    query: str = Field(min_length=1, max_length=_SETTINGS.max_query_chars,
                       description="The question, in plain language")
    asset_context: Asset | None = Field(None, description="Restrict retrieval to one asset family")
    include_trace: bool = Field(False, description="Return the full step-by-step trace in the response")
    arm: Arm = Field("full", description="Graph variant (ablation); 'full' is the production graph")


class Citation(BaseModel):
    model_config = ConfigDict(extra="allow")
    chunk_id: str
    exists: bool


class AskResponse(BaseModel):
    model_config = ConfigDict(extra="allow")
    request_id: str
    trace_id: str
    status: Literal["answered", "abstained", "chitchat"]
    route: str | None
    mode: Literal["live", "mock", "local"]
    answer: str
    reasoning: str
    citations: list[Citation]
    recommendation: str
    requires_human_approval: bool
    limitations: str
    confidence: dict[str, Any]
    abstention: dict[str, Any] | None
    usage: dict[str, Any]
    trace: dict[str, Any] | None = None


class ReindexRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    force: bool = False


@router.post("/ask", response_model=AskResponse, summary="Ask the knowledge copilot",
             dependencies=[Depends(rate_limit)])
def ask(body: AskRequest, request: Request, svc: Service) -> dict:
    rid = request_id(request)
    try:
        if body.answer_mode == "assistant":
            if svc.settings.provider not in ("local", "ollama") or svc.settings.mock:
                raise ValueError("Assistant mode requires a configured local LLM provider.")
            from gridmind_rag.local_assistant import answer
            r = answer(svc, body.query, asset_context=body.asset_context,
                       include_trace=body.include_trace, audit=True, request_id=rid, active_site_id=body.site_id)
        else:
            r = svc.ask(body.query, asset_context=body.asset_context, arm=body.arm,
                        include_trace=body.include_trace, audit=True, request_id=rid, active_site_id=body.site_id)
    except ValueError as exc:
        raise _err(request, 422, "invalid_request", str(exc)) from None
    except Exception as exc:  # noqa: BLE001  never a stack trace to the client
        log.error("rag ask failed [%s]: %s: %s", rid, type(exc).__name__, scrub(str(exc))[:300])
        raise _err(request, 500, "internal_error", "The question could not be processed; see the server log "
                                                   f"for request {rid}.") from None
    r["request_id"] = rid
    return r


@router.get("/trace/{trace_id}", summary="A saved trace by id", dependencies=[Depends(rate_limit)])
def trace(trace_id: str, request: Request, svc: Service) -> dict:
    t = svc.trace(trace_id)
    if t is None:
        raise _err(request, 404, "not_found", "no trace with that id")
    return t


@router.get("/sources/{chunk_id}", summary="A knowledge-base chunk with its provenance",
            dependencies=[Depends(rate_limit)])
def source(chunk_id: str, request: Request, svc: Service) -> dict:
    if not _CHUNK_ID.match(chunk_id):
        raise _err(request, 422, "invalid_request", "chunk ids look like SOP-SOL-03-R2#2 (URL-encode '#' as %23)")
    s = svc.source(chunk_id)
    if s is None:
        raise _err(request, 404, "not_found", "no chunk with that id")
    return s


@router.post("/reindex", summary="Rebuild the index (incremental unless force)", dependencies=[Depends(rate_limit)])
def reindex(request: Request, svc: Service, body: ReindexRequest | None = None,
            x_admin_token: Annotated[str | None, Header()] = None) -> dict:
    expected = os.environ.get(_SETTINGS.admin_token_env, "")
    host = request.client.host if request.client else ""
    if expected:
        if x_admin_token != expected:
            raise _err(request, 403, "forbidden", "a valid X-Admin-Token header is required")
    elif host not in ("127.0.0.1", "::1", "localhost", "testclient"):
        raise _err(request, 403, "forbidden", f"reindex is local-only unless {_SETTINGS.admin_token_env} is set")
    try:
        if body and body.force:
            from gridmind_rag.index import build_index
            build_index(svc.settings, svc.include_poisoned, force=True)
        m = svc.reload(rebuild=not (body and body.force))
    except Exception as exc:  # noqa: BLE001
        log.error("reindex failed: %s: %s", type(exc).__name__, scrub(str(exc))[:300])
        raise _err(request, 500, "reindex_failed", "the index could not be rebuilt; see the server log") from None
    return {"request_id": request_id(request), "n_documents": m["n_documents"], "n_chunks": m["n_chunks"],
            "embedder": m["embedder"], "build": m.get("build"), "content_hash": m.get("content_hash")}


@router.get("/health", summary="Knowledge copilot status")
def health(request: Request) -> dict:
    from gridmind_rag import audit
    from gridmind_rag.llm import RateLimiter as Quota
    s = _SETTINGS
    out = {"request_id": request_id(request), "mode": "mock" if s.mock else "live", "provider": s.provider,
           "model": s.model, "api_key_configured": bool(s.api_key()), "llm_calls_left_today": Quota(s).remaining(),
           "max_llm_calls_per_question": s.max_llm_calls, "audit_backend": audit.backend(s)}
    try:
        ix = get_service().index
        out.update({"status": "ok", "index_loaded": True, "n_documents": ix.manifest["n_documents"],
                    "n_chunks": ix.manifest["n_chunks"], "embedder": ix.manifest["embedder"],
                    "vector_backend": ix.store.backend})
    except Exception as exc:  # noqa: BLE001
        out.update({"status": "degraded", "index_loaded": False, "error": type(exc).__name__})
    return out
