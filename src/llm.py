"""One thin LLM wrapper, one provider (Gemini, via google-genai). Language only — never numbers.

* Temperature 0 and a fixed seed on every call.
* EVERY call is cached on disk (``CFG.LLM_CACHE_DIR``), keyed by sha256 of (model, system prompt,
  prompt, response schema, generation settings): evaluation is reproducible and re-runs are free.
* Token counts, latency and cache hits are appended to ``CFG.LLM_CALL_LOG`` (JSON lines) for the
  Phase 7 cost / latency metrics.
* Failures (no key, network, quota, malformed JSON) return an ``LLMResult`` with ``error`` set —
  never an exception — so the pipeline can abstain instead of crashing.
* Every API attempt (retries included) is counted against the daily budget (``src.llm_budget``); once
  it is reached, calls are refused with ``error="daily_budget_exhausted"``. A per-DAY quota error (429
  ... "per day") is never retried — retrying it only burns attempts.

The API key is read from the ``GEMINI_API_KEY`` (or ``GOOGLE_API_KEY``) environment variable, stripped of
surrounding whitespace, and never logged or cached. Structured output uses ``response_schema``.
"""
from __future__ import annotations

import contextvars
import hashlib
import json
import os
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, Optional

from src.config import CFG
from src.utils.logging_setup import get_logger

log = get_logger(__name__)
_CACHE_ONLY = contextvars.ContextVar("llm_cache_only", default=False)
_CAPTURE = contextvars.ContextVar("llm_capture", default=None)
CACHE_MISS = "cache_only_miss"


@contextmanager
def cache_only():
    """No API call is possible inside this context: a miss is an error, no client is created, nothing is logged
    to the call log (it feeds the cost metrics) and the budget is untouched."""
    tok = _CACHE_ONLY.set(True)
    try:
        yield
    finally:
        _CACHE_ONLY.reset(tok)


@contextmanager
def capture():
    """Collect one record per logical LLM call (hit, miss or API call) made inside this context."""
    calls: list[dict] = []
    tok = _CAPTURE.set(calls)
    try:
        yield calls
    finally:
        _CAPTURE.reset(tok)


@dataclass
class LLMResult:
    text: str = ""
    data: Optional[Any] = None                 # parsed JSON when a schema was requested
    model: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_thinking: int = 0
    latency_s: float = 0.0
    cached: bool = False
    error: Optional[str] = None
    key: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.error is None


def _cache_key(model: str, system: str, prompt: str, schema: Optional[dict], settings: dict) -> str:
    blob = json.dumps({"model": model, "system": system, "prompt": prompt, "schema": schema, "settings": settings},
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _log_call(res: LLMResult, purpose: str) -> None:
    from src.llm_budget import current_tags
    calls = _CAPTURE.get()
    if calls is not None:
        # tokens of a cache hit are those of the original call (cold-equivalent cost); it makes 0 API attempts
        calls.append({"purpose": purpose, "key": res.key, "cached": res.cached, "error": res.error,
                      "api_attempts": 0 if res.cached else int(res.meta.get("api_attempts", 0)),
                      "tokens_in": res.tokens_in, "tokens_out": res.tokens_out, "latency_s": round(res.latency_s, 3)})
    if _CACHE_ONLY.get():
        return
    CFG.LLM_CALL_LOG.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "purpose": purpose, "model": res.model,
           "key": res.key[:16], "cached": res.cached, "api_attempts": int(res.meta.get("api_attempts", 0)),
           "tokens_in": res.tokens_in, "tokens_out": res.tokens_out, "tokens_thinking": res.tokens_thinking,
           "latency_s": round(res.latency_s, 3), "error": res.error, **current_tags()}
    with CFG.LLM_CALL_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")


@lru_cache(maxsize=1)
def _client():
    from google import genai
    key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not key:
        return None
    return genai.Client(api_key=key)


def to_gemini_schema(schema: dict) -> dict:
    """JSON-schema dict -> Gemini ``response_schema`` (OpenAPI subset: upper-case type enum values)."""
    if not isinstance(schema, dict):
        return schema
    out = {}
    for k, v in schema.items():
        if k == "type" and isinstance(v, str):
            out[k] = v.upper()
        elif k == "properties" and isinstance(v, dict):
            out[k] = {name: to_gemini_schema(sub) for name, sub in v.items()}
        elif k == "items":
            out[k] = to_gemini_schema(v)
        else:
            out[k] = v
    return out


def generate(prompt: str, *, system: str = "", schema: Optional[dict] = None, model: Optional[str] = None,
             purpose: str = "generic", max_output_tokens: int = CFG.LLM_MAX_OUTPUT_TOKENS) -> LLMResult:
    """Generate text (or JSON matching ``schema``) at temperature 0 with disk caching."""
    model = model or CFG.LLM_MODEL
    settings = {"temperature": 0.0, "seed": CFG.RANDOM_SEED, "max_output_tokens": max_output_tokens,
                "thinking_level": CFG.LLM_THINKING_LEVEL}
    key = _cache_key(model, system, prompt, schema, settings)
    path = CFG.LLM_CACHE_DIR / f"{key}.json"
    if path.exists():
        res = LLMResult(**{**json.loads(path.read_text(encoding="utf-8")), "cached": True, "latency_s": 0.0})
        _log_call(res, purpose)
        return res
    if _CACHE_ONLY.get():
        res = LLMResult(model=model, key=key, error=CACHE_MISS)
        _log_call(res, purpose)
        return res
    client = _client()
    if client is None:
        res = LLMResult(model=model, key=key, error="no_api_key: set GEMINI_API_KEY to enable LLM calls")
        _log_call(res, purpose)
        return res
    from src.llm_budget import record_attempt, remaining
    from google.genai import types
    cfg = types.GenerateContentConfig(
        temperature=0.0, seed=CFG.RANDOM_SEED, max_output_tokens=max_output_tokens,
        system_instruction=system or None,
        response_mime_type="application/json" if schema else None,
        response_schema=to_gemini_schema(schema) if schema else None,
        thinking_config=types.ThinkingConfig(thinking_level=CFG.LLM_THINKING_LEVEL))
    t0 = time.perf_counter()
    last_err = None
    attempts = 0
    for attempt in range(CFG.LLM_RETRIES + 1):
        if remaining(model) <= 0:
            res = LLMResult(model=model, key=key, latency_s=time.perf_counter() - t0, meta={"api_attempts": attempts},
                            error=f"daily_budget_exhausted: {CFG.LLM_DAILY_CALL_LIMIT} API calls/day for {model} reached")
            _log_call(res, purpose)
            return res
        attempts += 1
        record_attempt(model)
        try:
            resp = client.models.generate_content(model=model, contents=prompt, config=cfg)
            break
        except Exception as exc:                        # quota, network, server: structured error, bounded retry
            last_err = f"{type(exc).__name__}: {exc}"
            msg = str(exc)
            per_day = "per day" in msg.lower() or "PerDay" in msg
            transient = any(s in msg for s in ("429", "503", "500", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "disconnected"))
            if attempt < CFG.LLM_RETRIES and transient and not per_day:
                time.sleep(CFG.LLM_RETRY_BACKOFF_S * (attempt + 1))
                continue
            res = LLMResult(model=model, key=key, latency_s=time.perf_counter() - t0, error=last_err[:800],
                            meta={"api_attempts": attempts})
            _log_call(res, purpose)
            return res
    um = resp.usage_metadata
    text = resp.text or ""
    res = LLMResult(text=text, model=model, key=key, latency_s=time.perf_counter() - t0,
                    tokens_in=int(getattr(um, "prompt_token_count", 0) or 0),
                    tokens_out=int(getattr(um, "candidates_token_count", 0) or 0),
                    tokens_thinking=int(getattr(um, "thoughts_token_count", 0) or 0), meta={"api_attempts": attempts})
    if schema:
        try:
            res.data = json.loads(text)
        except json.JSONDecodeError as exc:
            res.error = f"malformed_json: {exc}"
    if res.ok:                                          # only successful calls are cached
        CFG.LLM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        d = asdict(res)
        d.pop("cached", None)
        path.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    _log_call(res, purpose)
    return res


def available() -> bool:
    return _client() is not None
