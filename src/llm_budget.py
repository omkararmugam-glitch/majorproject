"""Global daily LLM call budget (free-tier quota guard) and per-question call accounting.

* Every API ATTEMPT (retries included; cache hits excluded) is counted against a per-model daily budget,
  ``CFG.LLM_DAILY_CALL_LIMIT``. The day is the Pacific-time calendar day, matching when the Gemini
  free-tier quota resets.
* ``preflight(n)`` raises ``BudgetExceeded`` BEFORE a run starts if its worst-case number of new calls
  would exceed what is left today — a run fails before burning quota, not halfway through.
* ``generate`` additionally refuses any single call once the budget is reached (defence in depth).
* ``record_attempt`` first waits until ``CFG.LLM_MIN_INTERVAL_S`` has passed since the previous attempt
  (timestamp persisted in the budget file, so the spacing holds across processes).
* ``run_context(run_id, question_id)`` tags every logged call, so calls and tokens per question
  (the primary efficiency metrics) can be computed from ``CFG.LLM_CALL_LOG``.

Counts persist in ``CFG.LLM_BUDGET_FILE``.
"""
from __future__ import annotations

import contextvars
import json
from contextlib import contextmanager
from datetime import datetime
from typing import Optional
from zoneinfo import ZoneInfo

from src.config import CFG

_RUN = contextvars.ContextVar("llm_run", default={"run_id": None, "question_id": None})


class BudgetExceeded(RuntimeError):
    pass


def quota_day() -> str:
    """Today's date in the quota's reset timezone (Pacific)."""
    return datetime.now(ZoneInfo("America/Los_Angeles")).date().isoformat()


def _load() -> dict:
    if CFG.LLM_BUDGET_FILE.exists():
        return json.loads(CFG.LLM_BUDGET_FILE.read_text(encoding="utf-8"))
    return {}


def calls_today(model: Optional[str] = None) -> int:
    return int(_load().get(quota_day(), {}).get(model or CFG.LLM_MODEL, 0))


def remaining(model: Optional[str] = None) -> int:
    return max(0, CFG.LLM_DAILY_CALL_LIMIT - calls_today(model))


def wait_for_slot() -> float:
    """Sleep until ``CFG.LLM_MIN_INTERVAL_S`` has passed since the previous API attempt (any process).
    Returns the seconds slept."""
    import time
    last = float(_load().get("_last_attempt_epoch", 0.0))
    gap = last + CFG.LLM_MIN_INTERVAL_S - time.time()
    if gap > 0:
        time.sleep(gap)
        return gap
    return 0.0


def record_attempt(model: Optional[str] = None) -> int:
    """Wait for the minimum interval, then count one API attempt (call immediately before the request)."""
    import time
    wait_for_slot()
    data = _load()
    data["_last_attempt_epoch"] = time.time()
    day = data.setdefault(quota_day(), {})
    m = model or CFG.LLM_MODEL
    day[m] = int(day.get(m, 0)) + 1
    CFG.LLM_BUDGET_FILE.parent.mkdir(parents=True, exist_ok=True)
    CFG.LLM_BUDGET_FILE.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return day[m]


def preflight(n_calls: int, what: str = "run", model: Optional[str] = None) -> dict:
    """Refuse to start ``what`` if its worst-case ``n_calls`` new API calls exceed today's remaining budget."""
    m = model or CFG.LLM_MODEL
    used, left = calls_today(m), remaining(m)
    status = {"model": m, "day": quota_day(), "used_today": used, "limit": CFG.LLM_DAILY_CALL_LIMIT,
              "remaining": left, "requested": n_calls}
    if n_calls > left:
        raise BudgetExceeded(f"{what} needs up to {n_calls} new API calls but only {left} of {CFG.LLM_DAILY_CALL_LIMIT} "
                             f"remain today ({quota_day()} Pacific) for {m}; nothing was started.")
    return status


@contextmanager
def run_context(run_id: Optional[str] = None, question_id: Optional[str] = None):
    tok = _RUN.set({"run_id": run_id, "question_id": question_id})
    try:
        yield
    finally:
        _RUN.reset(tok)


def current_tags() -> dict:
    return dict(_RUN.get())
