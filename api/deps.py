"""Load once, share everywhere: models, the retrieval index and the local verifier models are loaded at startup
(``load_all``). The pipeline's own loaders are ``lru_cache``d, so later calls reuse the same objects.

Also: the API key scrubber, the daily budget view, and the held-out guard that keeps grading blind.
"""
from __future__ import annotations

import difflib
import json
import logging
import os
import re
import subprocess
import threading
import time
from datetime import datetime, timedelta
from functools import lru_cache
from typing import Optional
from zoneinfo import ZoneInfo

from src.config import CFG, PROJECT_ROOT

STATE: dict = {"models": {}, "index": None, "verifier": None, "errors": {}, "loaded_at": None}
ASK_LOCK = threading.Lock()          # one agent run at a time: the budget file is read-modify-write
RUN_ID = "api"
NEAR_DUPLICATE = 0.95                # as the dashboard's guard
CONDITIONAL_MODELS = ("conditional_env", "conditional_env_time")
FORECAST_HORIZONS = (10, 30, 60)


def model_names() -> tuple:
    """The models the pipeline actually uses (a promoted variant replaces its incumbent, e.g. forecast_h10_solar)."""
    from src.predict import forecast_model, timed_conditional_model
    return tuple(dict.fromkeys(CONDITIONAL_MODELS + (timed_conditional_model(),)
                               + tuple(forecast_model(h) for h in FORECAST_HORIZONS)))


# --------------------------------------------------------------------------- secrets
def _key() -> str:
    return (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()


def scrub(text: str) -> str:
    """Remove the API key from any text that could be logged or returned."""
    k = _key()
    text = str(text)
    if k and len(k) >= 8:
        text = text.replace(k, "[redacted]")
    return re.sub(r"(key=)[A-Za-z0-9_\-.]{12,}", r"\1[redacted]", text)


class ScrubKey(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # scrub the format string and each argument in place: formatters (uvicorn's access log) need the args
        if isinstance(record.msg, str):
            record.msg = scrub(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(scrub(a) if isinstance(a, str) else a for a in record.args)
        elif isinstance(record.args, dict):
            record.args = {k: scrub(v) if isinstance(v, str) else v for k, v in record.args.items()}
        if record.exc_text:
            record.exc_text = scrub(record.exc_text)
        return True


def install_log_scrubber() -> None:
    for name in ("", "uvicorn", "uvicorn.error", "uvicorn.access", "fastapi"):
        lg = logging.getLogger(name)
        if not any(isinstance(f, ScrubKey) for f in lg.filters):
            lg.addFilter(ScrubKey())
        for h in lg.handlers:
            if not any(isinstance(f, ScrubKey) for f in h.filters):
                h.addFilter(ScrubKey())


# --------------------------------------------------------------------------- startup
def _timed(fn):
    t = time.perf_counter()
    fn()
    return round(time.perf_counter() - t, 2)


def load_all(verifier: bool = True) -> dict:
    """Load the trained models, the retrieval index and (optionally) the reranker / NLI models once."""
    from src.predict import _model
    from src.rag.retrieve import default_retriever
    for name in model_names():
        try:
            STATE["models"][name] = _timed(lambda n=name: _model(n))
        except Exception as exc:
            STATE["errors"][name] = scrub(f"{type(exc).__name__}: {exc}")
    try:
        STATE["index"] = _timed(default_retriever)
    except Exception as exc:
        STATE["errors"]["index"] = scrub(f"{type(exc).__name__}: {exc}")
    if verifier:
        try:
            from src.rag.rerank import cross_encoder
            from src.verify.verify import _nli
            STATE["verifier"] = _timed(lambda: (cross_encoder(), _nli()))
        except Exception as exc:
            STATE["errors"]["verifier"] = scrub(f"{type(exc).__name__}: {exc}")
    STATE["loaded_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    return STATE


# --------------------------------------------------------------------------- provenance
@lru_cache(maxsize=1)
def src_version() -> str:
    """Git tree id of src/ at HEAD (the frozen pipeline), marked if the working copy differs."""
    try:
        tree = subprocess.run(["git", "rev-parse", "HEAD:./src"], cwd=PROJECT_ROOT, capture_output=True, text=True,
                              timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=PROJECT_ROOT, capture_output=True,
                               text=True, timeout=10).stdout.strip()
        return f"src-tree {tree[:12]}" + (" + uncommitted changes" if dirty else "") if tree else "unknown"
    except Exception:
        return "unknown"


# --------------------------------------------------------------------------- budget
def worst_case_attempts() -> int:
    """One question: the router, a synthesis and one re-synthesis, each with its retry."""
    return (2 + CFG.GRAPH_MAX_RETRIES) * (1 + CFG.LLM_RETRIES)


def resets_at(day: str) -> datetime:
    return (datetime.fromisoformat(day) + timedelta(days=1)).replace(tzinfo=ZoneInfo("America/Los_Angeles"))


def budget() -> dict:
    from src.llm_budget import calls_today, quota_day, remaining
    day = quota_day()
    reset = resets_at(day)
    left = remaining()
    return {"model": CFG.LLM_MODEL, "quota_day": day, "used": calls_today(), "remaining": left,
            "limit": CFG.LLM_DAILY_CALL_LIMIT, "resets_at": reset.isoformat(),
            "resets_at_ist": reset.astimezone(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d %H:%M IST"),
            "worst_case_attempts_per_question": worst_case_attempts(),
            "enough_for_a_new_question": left >= worst_case_attempts(),
            "min_interval_s": CFG.LLM_MIN_INTERVAL_S, "key_configured": bool(_key()),
            "counts": "API attempts, retries included; cache hits are free"}


# --------------------------------------------------------------------------- blind grading
def scored() -> bool:
    return (PROJECT_ROOT / "artifacts" / "evaluation" / "hand_grading_scores.json").exists()


@lru_cache(maxsize=1)
def _questions() -> tuple:
    p = PROJECT_ROOT / "data" / "benchmark" / "benchmark.json"
    return tuple(json.loads(p.read_text(encoding="utf-8"))["questions"])


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9.]+", text.lower())).rstrip(". ")


def held_out_while_grading(question: str) -> bool:
    """Until the grading sheet is scored, a held-out test question is not answered (it would unblind the grader)."""
    if scored():
        return False
    q = _norm(question)
    qs = _questions()
    if any(q == _norm(x["question"]) for x in qs if x["split"] == "dev"):
        return False
    return any(difflib.SequenceMatcher(None, q, _norm(x["question"]), autojunk=False).ratio() >= NEAR_DUPLICATE
               for x in qs if x["split"] == "test")


# --------------------------------------------------------------------------- weather (overridable in tests)
def weather_provider() -> Optional[object]:
    """None = the pipeline's own provider (Open-Meteo forecast, cached on disk)."""
    return None
