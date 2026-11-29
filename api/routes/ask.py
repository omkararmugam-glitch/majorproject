"""POST /ask — the full agent graph, returned whole: nothing of the evidence trail is flattened away.

* An answer or an abstention is a normal 200. An abstention carries its reason code (A1-A6) and explanation.
* A question asked before is served from the LLM cache at no cost, even with no key or no budget left.
* A NEW question needs a key and enough of today's budget for its worst case; otherwise a structured
  error (503 no key, 429 budget) and nothing is sent.
* A genuine fault (the language model unreachable mid-run) is a 503, never dressed up as an abstention.
* The process cannot write to artifacts/evaluation/ (``app.components.demo_guard``, installed at import).
"""
from __future__ import annotations

from contextlib import nullcontext

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from api import deps
from api.schemas import AskIn, AskOut, ErrorOut, plain

router = APIRouter(tags=["agent"])


def _error(status: int, error: str, detail: str, **extra) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": error, "detail": deps.scrub(detail), **plain(extra)})


def _run(question: str, live: bool, site_id=None) -> tuple[dict, list]:
    from src.agents.graph import run
    from src.context import for_site
    from src.llm import cache_only, capture
    from src.llm_budget import run_context
    ctx = for_site(site_id) if site_id else None
    with (nullcontext() if live else cache_only()), run_context(deps.RUN_ID, None), capture() as calls:
        out = run(question, ctx=ctx)
    return out, list(calls)


@router.post("/ask", response_model=AskOut, summary="Ask the agent (live LLM calls; budgeted)", responses={
    403: {"model": ErrorOut, "description": "A held-out test question, closed until the grading sheet is scored"},
    429: {"model": ErrorOut, "description": "Not asked before, and today's call budget is used up"},
    503: {"model": ErrorOut, "description": "No API key configured, or the language model failed mid-run"}})
def ask(body: AskIn):
    from src.llm import CACHE_MISS
    q = body.question.strip()
    if not q:
        return _error(422, "invalid_request", "the question is empty")
    if deps.held_out_while_grading(q):
        return _error(403, "held_out_while_grading", "This is a held-out test question. It stays closed until the "
                      "grading sheet is scored, so that grading remains blind.")
    with deps.ASK_LOCK:
        b = deps.budget()
        live = b["key_configured"] and b["enough_for_a_new_question"]
        out, calls = _run(q, live, getattr(body, "site_id", None))
        if any(c["error"] == CACHE_MISS for c in calls):          # not asked before, and live calls are not possible
            if not b["key_configured"]:
                return _error(503, "no_api_key", "No API key is configured. Set GEMINI_API_KEY and restart the "
                              "service. Nothing was sent.")
            return _error(429, "daily_budget_exhausted",
                          f"Daily call budget used ({b['used']}/{b['limit']}); a new question can need up to "
                          f"{b['worst_case_attempts_per_question']}. Resets at {b['resets_at_ist']}. Nothing was sent.",
                          budget=b)
    ans = out["answer"]
    if ans["status"] == "error":
        reason = ans.get("abstain_reason") or "the language model was unavailable"
        if "daily_budget_exhausted" in reason:
            return _error(429, "daily_budget_exhausted", reason, budget=deps.budget())
        return _error(503, "llm_unavailable", f"Technical failure, not an abstention: {reason}")
    return AskOut(answer=plain(ans), routing=plain(out["routing"]), trace=plain(out["trace"]),
                  tool_errors=[deps.scrub(e) for e in out.get("tool_errors", [])], retries=out["retries"],
                  total_s=out["total_s"],
                  llm_calls=[{**{k: c[k] for k in ("purpose", "cached", "api_attempts", "tokens_in", "tokens_out",
                                                   "latency_s")}, "error": c["error"] and deps.scrub(c["error"])}
                             for c in calls],
                  api_attempts=sum(c["api_attempts"] for c in calls),
                  model_name=_llm_model(), model_version=deps.src_version())


def _llm_model() -> str:
    from src.config import CFG
    return CFG.LLM_MODEL
