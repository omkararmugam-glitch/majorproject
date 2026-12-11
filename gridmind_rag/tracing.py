"""Lightweight run tracing: one JSON line per Copilot run, appended to ``<trace_dir>/runs.jsonl`` (data/rag_traces/ by
default, git-ignored). No external service.

A record holds: run id, time, question, route, status (and abstain code), retrieved chunks, tool calls with their
arguments and (truncated) results, the verifier outcome, the final answer, latency, tokens, cost and model.

Redaction runs on the whole serialised record before it is written: the key patterns of ``llm.scrub`` and
``safety.redact_text``, plus the literal value of every environment variable whose name ends in _KEY, _TOKEN, _SECRET
or _PASSWORD (so a key that matches no pattern is still never written).

Cost: tokens of API calls only (cache hits and mock calls cost nothing) times ``GRIDMIND_PRICE_IN_PER_MTOK`` /
``GRIDMIND_PRICE_OUT_PER_MTOK``. With no price configured the cost is null ("not computed"), never a guess.
"""

from __future__ import annotations

import json
import os
import re
import threading
from datetime import UTC, datetime
from pathlib import Path

from gridmind_rag.config import Settings
from gridmind_rag.llm import scrub
from gridmind_rag.safety import redact_text

RESULT_CHARS = 1500
ANSWER_CHARS = 4000
_LOCK = threading.Lock()
_SECRET_NAME = re.compile(r"(_KEY|_TOKEN|_SECRET|_PASSWORD)$")


def runs_path(settings: Settings) -> Path:
    return Path(settings.trace_dir) / "runs.jsonl"


def redact(text: str) -> str:
    out = redact_text(scrub(text))
    for name, val in os.environ.items():
        v = (val or "").strip()
        if _SECRET_NAME.search(name) and len(v) >= 8 and v in out:
            out = out.replace(v, "[REDACTED]")
    return out


def cost(calls: list[dict], settings: Settings) -> float | None:
    pin, pout = settings.price_in_per_mtok, settings.price_out_per_mtok
    if pin < 0 or pout < 0:
        return None
    api = [c for c in calls if not c.get("cached") and not c.get("mock") and c.get("api_attempts")]
    return round(sum(c["tokens_in"] * pin + c["tokens_out"] * pout for c in api) / 1e6, 6)


def build(result: dict, trace: dict, settings: Settings) -> dict:
    data = result.get("data") or {}
    nodes = trace.get("nodes") or []
    retrieved = []
    for n in nodes:
        for h in n.get("hits") or []:
            if h.get("chunk_id") not in [r["chunk_id"] for r in retrieved]:
                retrieved.append({"chunk_id": h.get("chunk_id"), "title": h.get("title")})
    results = data.get("results") or []
    tool_calls = []
    for i, a in enumerate(data.get("tool_calls") or []):
        r = results[i] if i < len(results) else None
        tool_calls.append({**a, "result": json.dumps(r, default=str, ensure_ascii=False)[:RESULT_CHARS]})
    ver = data.get("verification")
    if ver is None and trace.get("verification"):
        v = trace["verification"]
        ver = {"kind": "document support", "n_claims": v.get("n_claims"), "n_supported": v.get("n_supported")}
    elif ver is not None:
        ver = {"kind": "numbers against tool results", **ver}
    calls = trace.get("llm_calls") or []
    usage = result.get("usage") or {}
    ab = result.get("abstention") or {}
    return {
        "run_id": result.get("trace_id"),
        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
        "question": result.get("question"),
        "route": result.get("route"),
        "status": result.get("status"),
        "abstain_code": ab.get("code"),
        "mode": result.get("mode"),
        "model": "mock" if result.get("mode") == "mock" else settings.model,
        "retrieved_chunks": retrieved[:20],
        "kept_chunks": trace.get("kept") or [],
        "tool_calls": tool_calls,
        "verifier": ver,
        "verification_failed": bool(ver and ver.get("ok") is False)
        or ab.get("code") in ("unverified_numbers", "unsupported_answer"),
        "answer": str(result.get("answer") or "")[:ANSWER_CHARS],
        "latency_ms": usage.get("latency_ms"),
        "llm_calls": usage.get("llm_calls"),
        "tokens_in": usage.get("tokens_in"),
        "tokens_out": usage.get("tokens_out"),
        "cost_usd": cost(calls, settings),
    }


def append(record: dict, settings: Settings) -> bool:
    """Append one record (redacted). Returns False instead of raising when the folder is not writable."""
    line = redact(json.dumps(record, default=str, ensure_ascii=False))
    p = runs_path(settings)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        with _LOCK, p.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        return True
    except OSError:
        return False


def read(settings: Settings, limit: int = 300) -> list[dict]:
    """The newest ``limit`` records, newest first; unreadable lines are skipped."""
    p = runs_path(settings)
    if not p.exists():
        return []
    out = []
    for ln in p.read_text(encoding="utf-8").splitlines()[-limit:]:
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return out[::-1]
