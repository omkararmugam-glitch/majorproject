"""Section 8, before the demo: warm every cache on the path, prove a revisit spends no quota, time each page, report
the quota.

    python scripts/fully_automatic/prewarm.py SITE [SITE ...]   -> artifacts/fully_automatic/prewarm.json

For each site: the findings chain with live summaries (replay, aggregates, windows, summaries; already-cached parts are
read, not recomputed). Then the same chain again with the LLM client replaced by one that raises: it must complete,
which proves every summary is served from the cache. Then the Data-free pages are rendered headlessly (AppTest) and
timed: Sites for each site, and Evaluation. Streamlit's in-process caches do not survive into a later ``streamlit run``
process, so "warm" for a page means: everything it reads is already on disk.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def page_time(page: str, site: str | None) -> dict:
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "main.py"), default_timeout=900)
    if site:
        at.session_state["site_id"] = site
    t = time.perf_counter()
    at.run()
    if page != "ask":
        at.switch_page(f"app_pages/{page}.py").run()
    from app.components import agent as A
    return {"page": page, "site": site, "seconds": round(time.perf_counter() - t, 1),
            "exceptions": [str(e.value) for e in at.exception],
            "cached_only_default": bool(at.session_state[A.REHEARSAL_KEY])
            if A.REHEARSAL_KEY in at.session_state else False}


def main(sites: list[str]) -> dict:
    import src.llm as L
    from app.components import findings as F
    from src.llm_budget import quota_day, remaining
    out = {"quota_day": quota_day(), "remaining_before": remaining(), "sites": {}}
    for sid in sites:
        t = time.perf_counter()
        r = F.run(sid, live=True)
        warm = {"seconds": round(time.perf_counter() - t, 1), "timings_s": r["timings_s"],
                "windows": [{"label": F._label(w), "pct_vs_expected": w["pct_vs_expected"],
                             "criteria_met": w["criteria_met"]} for w in r["windows"]],
                "summaries": [{"answered": bool(s and s.get("answer")), "from_cache": bool(s and s.get("from_cache")),
                               "status": (s.get("answer") or {}).get("status") if s else None,
                               "missing": s.get("answer_missing") if s else None,
                               "explained": (s.get("hypotheses") or {}).get("explained") if s else None,
                               "refused_causes": (s.get("hypotheses") or {}).get("refused_causes") if s else None,
                               "no_explanation": ((s.get("hypotheses") or {}).get("no_explanation") or {}).get(
                                   "verdict") if s else None} for s in r["summaries"]]}
        real_client, real_generate = L._client, L.generate

        def boom(*a, **k):
            raise RuntimeError("an LLM call was attempted on a revisit")
        L._client, L.generate = boom, boom
        try:
            before = remaining()
            t = time.perf_counter()
            again = F.run(sid, live=True)
            warm["revisit"] = {"seconds": round(time.perf_counter() - t, 1), "llm_calls": before - remaining(),
                               "all_from_cache": all(s and s.get("from_cache") for s in again["summaries"])}
        except RuntimeError as exc:
            warm["revisit"] = {"error": str(exc)}
        finally:
            L._client, L.generate = real_client, real_generate
        out["sites"][sid] = warm
    out["pages"] = [page_time("sites", s) for s in sites] + [page_time("evaluation", sites[0]),
                                                              page_time("data", None)]
    out["remaining_after"] = remaining()
    out["calls_used_by_this_run"] = out["remaining_before"] - out["remaining_after"]
    dest = ROOT / "artifacts" / "fully_automatic" / "prewarm.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    return out


def keep_awake(on: bool) -> None:
    """Windows: ask the OS not to idle into standby while this script runs (ES_CONTINUOUS | ES_SYSTEM_REQUIRED).
    No power setting is changed; the request ends with the process. A laptop in Modern Standby stops the run."""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)


if __name__ == "__main__":
    keep_awake(True)
    print(json.dumps(main(sys.argv[1:]), indent=1, default=str, ensure_ascii=False))
