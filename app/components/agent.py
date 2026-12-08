"""Bridge between the dashboard and the frozen agent: it CALLS ``src.agents.graph.run`` and changes nothing.

* Live calls need a key, enough of today's quota for one worst-case question, and "Cached answers only" off
  (the default; switch it on while grading). Otherwise only cached questions are answered, and the one cause
  is named. A rehearsed question is served from the cache for free.
* Calls are tagged ``run_id="demo"``. Evaluation numbers come from saved traces, which the demo cannot write
  (``app.components.demo_guard``).
* Until the grading sheet is scored, held-out test questions are refused: showing the system's answer to one
  would unblind the grader.
"""
from __future__ import annotations

import difflib
import json
import re
import time
from datetime import datetime, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

import streamlit as st

from app.components import pipeline as P  # puts the project root on sys.path
from app.components.sitekey import SiteKey
from app.components.sitekey import key as site_key
from src.config import CFG, PROJECT_ROOT

EVALUATION = PROJECT_ROOT / "artifacts" / "evaluation"
BENCH = PROJECT_ROOT / "data" / "benchmark" / "benchmark.json"
TURNS_KEY = "agent_turns"
REHEARSAL_KEY = "agent_rehearsal"
RUN_ID = "demo"
NEAR_DUPLICATE = 0.95

# DEV questions of the ablation subset and the hard out-of-domain example: rehearsed, so served from the cache
EXAMPLE_IDS = {"T1-06": "Look up a fact", "T3-03": "Run the performance model", "T4-10": "Performance model, explained", "T5-10": "Query the data",
               "T6-04": "Not covered", "T7-06": "False premise", "T3-10": "Performance model outside its domain"}


def scored() -> bool:
    return (EVALUATION / "hand_grading_scores.json").exists()


@st.cache_data(show_spinner=False)
def _questions_at(mtime: float, k: SiteKey) -> list[dict]:
    return json.loads(BENCH.read_text(encoding="utf-8"))["questions"]


def _questions() -> list[dict]:
    return _questions_at(BENCH.stat().st_mtime, site_key())


def examples() -> list[tuple[str, str]]:
    dev = {q["id"]: q["question"] for q in _questions() if q["split"] == "dev"}
    return [(label, dev[i]) for i, label in EXAMPLE_IDS.items() if i in dev]


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9.]+", text.lower())).rstrip(". ")


def held_out_while_grading(question: str) -> bool:
    if scored():
        return False
    q = _norm(question)
    qs = _questions()
    if any(q == _norm(x["question"]) for x in qs if x["split"] == "dev"):
        return False                                  # several dev questions closely resemble test questions
    return any(difflib.SequenceMatcher(None, q, _norm(x["question"]), autojunk=False).ratio() >= NEAR_DUPLICATE
               for x in qs if x["split"] == "test")


def worst_case_attempts() -> int:
    """One question: the router, a synthesis and one re-synthesis, each with its retry."""
    return (2 + CFG.GRAPH_MAX_RETRIES) * (1 + CFG.LLM_RETRIES)


def quota() -> dict:
    from src.llm import available
    from src.llm_budget import quota_day, remaining
    left = remaining()
    return {"left": left, "limit": CFG.LLM_DAILY_CALL_LIMIT, "day": quota_day(), "key": available(),
            "enough": left >= worst_case_attempts()}


def cached_only_on() -> bool:
    return st.session_state.get(REHEARSAL_KEY, False)


def set_cached_only(on: bool) -> None:
    # not a widget key: two toggles show this value, and Streamlit deletes the state of a widget that is not drawn
    st.session_state[REHEARSAL_KEY] = on


def cached_only_toggle(key: str) -> None:
    st.session_state[key] = cached_only_on()
    st.toggle("Cached answers only", key=key, on_change=lambda: set_cached_only(st.session_state[key]),
              help="For blind grading: guarantees that no API call is made.")


def blocker(q: dict) -> Optional[str]:
    """The one reason a new question would not be sent. What the toggle cannot fix is named first, so that
    "turn it off and ask" is only offered when it would work."""
    if not q["key"]:
        return "no_key"
    if not q["enough"]:
        return "quota"
    return "cached_only" if cached_only_on() else None


def resets_at(day: str) -> str:
    """The end of a Pacific quota day, in IST (13:30 in winter, 12:30 during US daylight saving)."""
    midnight = (datetime.fromisoformat(day) + timedelta(days=1)).replace(tzinfo=ZoneInfo("America/Los_Angeles"))
    return midnight.astimezone(ZoneInfo("Asia/Kolkata")).strftime("%H:%M IST")


def blocked_message(cause: str, q: dict) -> str:
    if cause == "no_key":
        return "No API key is configured. Set GEMINI_API_KEY and restart the app."
    if cause == "quota":
        text = f"Daily call budget used ({q['limit'] - q['left']}/{q['limit']}). Resets at {resets_at(q['day'])}."
        if q["left"]:
            text += f" The {q['left']} left are too few: one question can need up to {worst_case_attempts()}."
        return text
    return "Cached-answers-only is on, so new questions aren't sent. Turn it off in the sidebar to ask this."


def ask(question: str, live: bool, site_id=None) -> dict:
    """One question through the agent. Never raises: an infrastructure failure is reported as a failure, never
    shown as an abstention."""
    turn: dict = {"question": question, "kind": "ok", "out": None, "calls": [], "error": "", "at": time.time()}
    if held_out_while_grading(question):
        turn["kind"] = "held_out"
        return turn
    try:
        from contextlib import nullcontext

        from src.agents.graph import run
        from src.llm import CACHE_MISS, cache_only, capture
        from src.llm_budget import run_context

        from src.context import for_site
        ctx = for_site(site_id) if site_id else None          # no site selected: corpus-only answers
        with (nullcontext() if live else cache_only()), run_context(RUN_ID, None), capture() as calls:
            out = run(question, ctx=ctx)
        turn["out"], turn["calls"] = out, list(calls)
        if any(c["error"] == CACHE_MISS for c in calls):
            turn["kind"] = "not_cached"
        elif out["answer"]["status"] == "error":
            from src.errors import TOOL_ERROR
            turn.update(kind="tool_error" if out["answer"].get("abstain_code") == TOOL_ERROR else "llm_error",
                        error=out["answer"]["abstain_reason"])
    except Exception as exc:
        turn.update(kind="failure", error=f"{type(exc).__name__}: {exc}")
    return turn


def turns() -> list[dict]:
    return st.session_state.setdefault(TURNS_KEY, [])


def last_traced() -> Optional[dict]:
    return next((t for t in reversed(turns()) if t["out"]), None)


def api_attempts(turn: dict) -> int:
    return sum(c["api_attempts"] for c in turn["calls"])


def failure_kind(error: str) -> str:
    """What a technical failure was, from the error text: 'quota' (this app's budget), 'provider_quota' (the
    provider refused although the app had calls left) or 'unreachable' (no answer from the service)."""
    t = (error or "").lower()
    if "daily_budget_exhausted" in t:
        return "quota"
    if "429" in t or "resource_exhausted" in t or "quota" in t:
        return "provider_quota"
    return "unreachable"


LOW_QUOTA = 0.20   # below this share of the daily budget, the sidebar shows when it resets


def status_flags(q: dict) -> list[str]:
    """The LLM lines of the sidebar status, each shown only when it is not the normal state."""
    out = []
    if not q["key"]:
        out.append("No API key: cached answers only")
    elif cached_only_on():
        out.append("Cached only")
    if q["left"] < LOW_QUOTA * q["limit"]:
        out.append(f"Calls reset at {resets_at(q['day'])}")
    last = turns()[-1] if turns() else None
    if last and last["kind"] == "llm_error":
        out.append("API error on the last question")
    elif last and last["kind"] in ("failure", "tool_error"):
        out.append("The last question failed (an error, not an abstention)")
    return out


__all__ = ["P", "ask", "blocked_message", "blocker", "cached_only_on", "cached_only_toggle", "examples",
           "failure_kind", "last_traced", "quota", "scored", "set_cached_only", "status_flags", "turns"]
