"""LLM client for any OpenAI-compatible chat-completions endpoint (OpenAI by default; Groq, Gemini's OpenAI-compatible
endpoint, a local server ... via ``base_url``), built on httpx.

* Disk cache: every successful response is cached under ``cache_dir/llm/`` keyed by sha256 of
  (base_url, model, messages, temperature, seed, max_tokens, json_mode). Re-runs are free and reproducible.
* Quota: a persisted daily API-call counter (UTC day, across processes) and a minimum spacing of 60/rpm seconds
  between API calls. When the daily limit is reached, calls fail with ``error="daily_quota_exhausted"``.
* 429: the ``Retry-After`` header (seconds or HTTP date) is honoured up to ``max_retry_after_s``; otherwise
  exponential backoff. 5xx and timeouts are retried with backoff; other 4xx are not retried.
* Failures never raise: the response carries ``error`` so the graph can fall back or abstain.
* The API key is read from the environment variable NAMED by ``Settings.api_key_env`` at call time. It is sent only
  in the Authorization header and is never logged, cached, traced or included in an error message.
* Tool calling (``tools=``): OpenAI-style function definitions are sent with the request and the reply's
  ``tool_calls`` are parsed into ``LLMResponse.data = {"tool_calls": [{"name", "arguments"}]}`` (arguments decoded
  from JSON; an undecodable string is kept as ``{"_unparsed": ...}`` so validation refuses it). The tool list is part
  of the cache key.
* Mock mode (``Settings.mock``): no network, no cache, no quota. The caller passes ``mock=`` (a zero-argument
  function returning the response text); the response is marked ``mock=True`` so every output can be labelled.
"""
from __future__ import annotations

import email.utils
import json
import logging
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from gridmind_rag.config import Settings
from gridmind_rag.io_utils import atomic_write_json, read_json, sha256_text

log = logging.getLogger("gridmind_rag.llm")
_SECRETISH = re.compile(r"(sk-[A-Za-z0-9_-]{8,}|gsk_[A-Za-z0-9]{8,}|AIza[0-9A-Za-z_-]{20,}|Bearer\s+\S+)")


def scrub(text: str) -> str:
    return _SECRETISH.sub("[REDACTED]", text or "")


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


@dataclass
class LLMResponse:
    text: str = ""
    data: Any = None
    model: str = ""
    purpose: str = ""
    cached: bool = False
    mock: bool = False
    tokens_in: int = 0
    tokens_out: int = 0
    latency_s: float = 0.0
    api_attempts: int = 0
    error: str | None = None
    key: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.error is None

    def summary(self) -> dict:
        return {"purpose": self.purpose, "model": self.model, "cached": self.cached, "mock": self.mock,
                "tokens_in": self.tokens_in, "tokens_out": self.tokens_out, "latency_s": round(self.latency_s, 3),
                "api_attempts": self.api_attempts, "error": self.error}


def parse_json(text: str) -> Any:
    """Strict JSON parse with light, local repair: code fences stripped, then the outermost {...} block."""
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.IGNORECASE)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        s, e = t.find("{"), t.rfind("}")
        if s >= 0 and e > s:
            return json.loads(t[s:e + 1])
        raise


def parse_tool_calls(calls) -> list[dict]:
    """OpenAI-style ``tool_calls`` -> [{"name", "arguments"}]. Arguments arrive as a JSON string (or a dict)."""
    out = []
    for c in calls or []:
        fn = (c or {}).get("function") or {}
        raw = fn.get("arguments")
        if isinstance(raw, dict):
            args = raw
        else:
            try:
                args = json.loads(raw or "{}")
            except (json.JSONDecodeError, TypeError):
                args = {"_unparsed": str(raw)[:200]}
            if not isinstance(args, dict):
                args = {"_unparsed": str(raw)[:200]}
        out.append({"name": str(fn.get("name") or "")[:80], "arguments": args})
    return out


class QuotaExhausted(RuntimeError):
    pass


class RateLimiter:
    """Persisted daily counter + minimum spacing between API calls (shared by every process using the same cache)."""

    def __init__(self, settings: Settings):
        self.s = settings
        self.path = settings.cache_dir / "quota.json"

    @staticmethod
    def day() -> str:
        return datetime.now(UTC).date().isoformat()

    def used_today(self) -> int:
        return int((read_json(self.path, {}) or {}).get("days", {}).get(self.day(), 0))

    def remaining(self) -> int:
        return max(0, self.s.daily_call_limit - self.used_today())

    def acquire(self) -> float:
        state = read_json(self.path, {}) or {}
        days = state.setdefault("days", {})
        if int(days.get(self.day(), 0)) >= self.s.daily_call_limit:
            raise QuotaExhausted(f"daily limit of {self.s.daily_call_limit} API calls reached ({self.day()} UTC)")
        gap = float(state.get("last_call_epoch", 0.0)) + 60.0 / max(1, self.s.rpm) - time.time()
        slept = 0.0
        if gap > 0:
            time.sleep(gap)
            slept = gap
        days[self.day()] = int(days.get(self.day(), 0)) + 1
        state["last_call_epoch"] = time.time()
        atomic_write_json(self.path, state)
        return slept


def retry_after_seconds(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(value)
        return max(0.0, (dt - datetime.now(dt.tzinfo or UTC)).total_seconds())
    except (TypeError, ValueError):
        return None


Transport = Callable[[str, dict, dict, float], tuple[int, dict, dict]]


def _httpx_transport(url: str, headers: dict, payload: dict, timeout: float) -> tuple[int, dict, dict]:
    import httpx
    r = httpx.post(url, headers=headers, json=payload, timeout=timeout)
    try:
        body = r.json()
    except ValueError:
        body = {"raw": r.text[:500]}
    return r.status_code, dict(r.headers), body


class LLMClient:
    def __init__(self, settings: Settings, transport: Transport | None = None, sleep=time.sleep):
        self.s = settings
        self.transport = transport or _httpx_transport
        self.limiter = RateLimiter(settings)
        self.sleep = sleep

    def cache_key(self, model: str, messages: list[dict], max_tokens: int, json_mode: bool,
                  tools: list | None = None) -> str:
        blob = {"base_url": self.s.base_url, "model": model, "messages": messages, "temperature": self.s.temperature,
                "seed": self.s.seed, "max_tokens": max_tokens, "json_mode": json_mode}
        if tools is not None:                     # absent for every earlier call, so their cache keys are unchanged
            blob["tools"] = tools
        return sha256_text(json.dumps(blob, sort_keys=True, ensure_ascii=False))

    def chat(self, messages: list[dict], *, purpose: str, json_mode: bool = False, model: str | None = None,
             max_tokens: int | None = None, mock: Callable[[], str] | None = None,
             tools: list | None = None) -> LLMResponse:
        model = model or self.s.model
        max_tokens = max_tokens or self.s.max_output_tokens
        prompt_text = "\n".join(m["content"] for m in messages)
        if self.s.mock:
            text = mock() if mock else "{}"
            res = LLMResponse(text=text, model=f"mock:{model}", purpose=purpose, mock=True,
                              tokens_in=estimate_tokens(prompt_text), tokens_out=estimate_tokens(text))
            return self._finish_json(res, json_mode or tools is not None)

        key = self.cache_key(model, messages, max_tokens, json_mode, tools)
        path = self.s.cache_dir / "llm" / key[:2] / f"{key}.json"
        hit = read_json(path)
        if hit is not None:
            res = LLMResponse(**{**hit, "cached": True, "latency_s": 0.0, "api_attempts": 0, "purpose": purpose})
            return self._finish_json(res, json_mode)

        api_key = self.s.api_key()
        if not api_key:
            return LLMResponse(model=model, purpose=purpose, key=key,
                               error=f"no_api_key: set the environment variable {self.s.api_key_env} or use --mock")
        payload = {"model": model, "messages": messages, "temperature": self.s.temperature, "max_tokens": max_tokens}
        if self.s.seed >= 0:                      # GRIDMIND_SEED=-1 omits it (Gemini's endpoint refuses "seed")
            payload["seed"] = self.s.seed
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if tools is not None:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        url = self.s.base_url.rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        t0 = time.perf_counter()
        attempts = 0
        last_err = "unknown"
        for attempt in range(self.s.max_retries + 1):
            try:
                self.limiter.acquire()
            except QuotaExhausted as exc:
                return LLMResponse(model=model, purpose=purpose, key=key, api_attempts=attempts,
                                   latency_s=time.perf_counter() - t0, error=f"daily_quota_exhausted: {exc}")
            attempts += 1
            try:
                status, rheaders, body = self.transport(url, headers, payload, self.s.request_timeout_s)
            except Exception as exc:  # noqa: BLE001  network errors and timeouts: retried with backoff
                last_err = f"transport_error: {type(exc).__name__}: {scrub(str(exc))[:200]}"
                if attempt < self.s.max_retries:
                    self.sleep(self.s.backoff_s * (2 ** attempt))
                    continue
                break
            if status == 200:
                try:
                    message = body["choices"][0]["message"]
                    text = message.get("content") or ""
                except (KeyError, IndexError, TypeError, AttributeError):
                    last_err = "bad_response_shape"
                    break
                usage = body.get("usage") or {}
                res = LLMResponse(text=text, model=body.get("model", model), purpose=purpose, key=key,
                                  tokens_in=int(usage.get("prompt_tokens") or estimate_tokens(prompt_text)),
                                  tokens_out=int(usage.get("completion_tokens") or estimate_tokens(text)),
                                  latency_s=time.perf_counter() - t0, api_attempts=attempts,
                                  meta={"finish_reason": body["choices"][0].get("finish_reason")})
                if tools is not None:
                    res.data = {"tool_calls": parse_tool_calls(message.get("tool_calls"))}
                else:
                    res = self._finish_json(res, json_mode)
                if res.ok:
                    d = asdict(res)
                    for k in ("cached", "latency_s", "api_attempts", "purpose"):
                        d.pop(k, None)
                    atomic_write_json(path, d)
                return res
            low = {k.lower(): v for k, v in (rheaders or {}).items()}
            if status == 429:
                wait = retry_after_seconds(low.get("retry-after"))
                last_err = f"rate_limited: HTTP 429 (retry-after {low.get('retry-after')!s})"
                if wait is not None and wait > self.s.max_retry_after_s:
                    break                                     # e.g. a per-day limit: do not burn the run waiting
                if attempt < self.s.max_retries:
                    self.sleep(wait if wait is not None else self.s.backoff_s * (2 ** attempt))
                    continue
                break
            if status >= 500:
                last_err = f"server_error: HTTP {status}"
                if attempt < self.s.max_retries:
                    self.sleep(self.s.backoff_s * (2 ** attempt))
                    continue
                break
            if isinstance(body, list) and body and isinstance(body[0], dict):   # Gemini wraps errors in a list
                body = body[0]
            msg = body.get("error", {}) if isinstance(body, dict) else {}
            msg = msg.get("message", "") if isinstance(msg, dict) else str(msg)
            last_err = f"http_{status}: {scrub(str(msg))[:200]}"
            break
        return LLMResponse(model=model, purpose=purpose, key=key, api_attempts=attempts,
                           latency_s=time.perf_counter() - t0, error=last_err)

    @staticmethod
    def _finish_json(res: LLMResponse, json_mode: bool) -> LLMResponse:
        if json_mode and res.ok:
            try:
                res.data = parse_json(res.text)
            except (json.JSONDecodeError, ValueError) as exc:
                res.error = f"malformed_json: {exc}"
        return res


@dataclass
class CallBudget:
    """Hard cap on LLM calls for ONE question. Cache hits count too, so the cost profile of a question does not
    depend on cache state. ``call`` returns None when the cap is reached; callers then use their deterministic
    fallback."""
    max_calls: int
    calls: list = field(default_factory=list)

    @property
    def used(self) -> int:
        return len(self.calls)

    @property
    def remaining(self) -> int:
        return max(0, self.max_calls - self.used)

    def call(self, client: LLMClient, messages: list[dict], *, purpose: str, json_mode: bool = False,
             mock: Callable[[], str] | None = None, model: str | None = None,
             tools: list | None = None, max_tokens: int | None = None) -> LLMResponse | None:
        if self.remaining <= 0:
            return None
        kw = {"tools": tools} if tools is not None else {}      # older/fake clients without tool support still work
        if max_tokens is not None:
            kw["max_tokens"] = max_tokens
        res = client.chat(messages, purpose=purpose, json_mode=json_mode, mock=mock, model=model, **kw)
        self.calls.append(res.summary())
        return res

    def totals(self) -> dict:
        return {"llm_calls": self.used, "max_llm_calls": self.max_calls,
                "api_calls": sum(1 for c in self.calls if not c["cached"] and not c["mock"] and c["api_attempts"]),
                "cache_hits": sum(1 for c in self.calls if c["cached"]),
                "tokens_in": sum(c["tokens_in"] for c in self.calls),
                "tokens_out": sum(c["tokens_out"] for c in self.calls),
                "errors": [c["error"] for c in self.calls if c["error"]]}


def installed_models():
    """Discover models on the local Ollama server."""
    import httpx
    try:
        response = httpx.get("http://127.0.0.1:11434/api/tags", timeout=1.5)
        response.raise_for_status()
        return tuple(m["name"] for m in response.json().get("models", []))
    except (httpx.HTTPError, ValueError, KeyError):
        return ()

def stream_local(model, messages, on_text, *, max_tokens=384):
    import httpx
    from types import SimpleNamespace
    from gridmind_rag.config import load_settings
    key = sha256_text(json.dumps({"revision": "complete-stream-1", "model": model,
                                 "messages": messages, "max_tokens": max_tokens}, sort_keys=True))
    path = load_settings().cache_dir / "local_stream" / key[:2] / f"{key}.json"
    saved = read_json(path)
    if isinstance(saved, dict) and isinstance(saved.get("text"), str) and saved["text"].strip():
        if saved.get("sha256") == sha256_text(saved["text"]) and saved.get("finish_reason") == "stop":
            on_text(saved["text"])
            return SimpleNamespace(ok=True, text=saved["text"], cached=True,
                                   meta={"finish_reason": "stop", "continued": saved.get("continued", False)})
    text = ""
    try:
        current = messages
        for attempt in range(2):
            done, reason = False, None
            with httpx.stream("POST", "http://127.0.0.1:11434/api/chat",
                              json={"model": model, "messages": current, "stream": True,
                                    "options": {"num_thread": 4, "num_ctx": 4096,
                                                "num_predict": max_tokens if attempt == 0 else 192,
                                                "temperature": 0}},
                              timeout=httpx.Timeout(300, connect=5)) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    item = json.loads(line)
                    if item.get("error"):
                        raise ValueError(item["error"])
                    text += item.get("message", {}).get("content", "")
                    on_text(text)
                    if item.get("done"):
                        done, reason = True, item.get("done_reason", "stop")
            if not done:
                raise ValueError("The local model connection closed before the answer finished. Please retry.")
            if reason != "length" or attempt:
                break
            current = messages + [{"role": "assistant", "content": text},
                {"role": "user", "content": "Continue exactly where the answer stopped. Finish the remaining parts "
                 "briefly, without repeating the answer or adding an introduction. End with a complete sentence."}]
        if reason == "stop" and text.strip():
            try:
                atomic_write_json(path, {"text": text, "sha256": sha256_text(text),
                                         "finish_reason": reason, "continued": bool(attempt)})
            except OSError:
                pass
        return SimpleNamespace(ok=True, text=text, cached=False,
                               meta={"finish_reason": reason, "continued": bool(attempt)})
    except (httpx.HTTPError, ValueError) as exc:
        return SimpleNamespace(ok=False, text=text, error=str(exc))


