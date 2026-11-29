"""System health, at the bottom of Evaluation. READ-ONLY: every row is a fact already recorded somewhere (site.json,
fitted_parameters.json, decision_trace.json, the activity store, the corpus index metadata, the LLM call log, the last
recorded test run). Nothing is computed here beyond counting recorded rows.

The rule that gives it value: a row in its normal state is quiet (blank status); anything else is marked —
``attention`` for an abnormal state, ``expected`` for a documented known failure. A page where everything is always
green is decoration.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import CFG, PROJECT_ROOT

ATTENTION, EXPECTED, OK = "attention", "expected", ""


def _json(p: Path) -> Optional[dict]:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def sites() -> list[dict]:
    from src.registry import list_sites, site_dir, site_metadata
    from src.site_state import UNVALIDATED, site_state
    out = []
    for sid in list_sites():
        d, m = site_dir(sid), site_metadata(sid)
        side = _json(d / "conditional_env_time.json") or {}
        fitted = (_json(d / "fitted_parameters.json") or {}).get("parameters", {})
        trace = _json(d / "decision_trace.json") or {}
        lim = (fitted.get("cleaning_limits") or {}).get("value") or {}
        hist = m.get("version_history") or []
        rows = (trace.get("rows") or {}).get("in") or (fitted.get("cleaning_limits") or {}).get("n_rows")
        state = site_state(sid)
        why = []
        if state == UNVALIDATED:
            why.append("unvalidated")
        if not side:
            why.append("no trained model")
        if not fitted:
            why.append("no fitted parameters")
        out.append({"site": sid, "state": state, "rows": rows,
                    "last ingestion": trace.get("created_utc") or (hist[-1]["at"] if hist else m.get("registered_at")),
                    "model version": side.get("model_version") or "none", "rule version": lim.get("rule_version") or "none",
                    "versions recorded": len(hist), "status": ATTENTION if why else OK, "why": "; ".join(why)})
    return out


def replay() -> list[dict]:
    from app.components import activity
    from src.registry import list_sites, replays_measured_record
    runs = activity.replay_runs()
    counts = pd.DataFrame(activity.forecast_counts())
    out = []
    for sid in list_sites():
        r = runs[runs["site_id"] == sid] if len(runs) else runs
        n = int(counts.loc[counts["site_id"] == sid, "n"].sum()) if len(counts) else 0
        if r is None or r.empty:
            replays = replays_measured_record(sid)
            out.append({"site": sid, "last run": "none recorded", "range": "", "rows written": None,
                        "archive rows": n, "completed": "", "status": ATTENTION if replays and not n else OK,
                        "why": "replays a measured record but has no archive" if replays and not n else ""})
            continue
        last = r.iloc[-1]
        bad = not int(last["completed"])
        out.append({"site": sid, "last run": last["ended_at"], "range": f"{last['range_start_utc']} to "
                    f"{last['range_end_utc']}", "rows written": int(last["inserted"] or 0), "archive rows": n,
                    "completed": "yes" if not bad else "no", "status": ATTENTION if bad else OK,
                    "why": str(last["error"]) if bad else ""})
    return out


def checks_and_degradations() -> tuple[list[dict], list[dict]]:
    from src.registry import list_sites, site_dir
    checks, degr = [], []
    for sid in list_sites():
        t = _json(site_dir(sid) / "decision_trace.json")
        if not t:
            checks.append({"site": sid, "ran": None, "not applicable": None, "could not run": None, "suppressed": None,
                           "which": "no decision trace (not ingested by the automatic graph)", "status": OK})
            continue
        c = pd.DataFrame(t.get("checks", []))
        n = c["state"].value_counts().to_dict() if len(c) else {}
        odd = c[c["state"].isin(["could not run", "suppressed"])] if len(c) else c
        checks.append({"site": sid, "ran": n.get("ran", 0), "not applicable": n.get("not applicable", 0),
                       "could not run": n.get("could not run", 0), "suppressed": n.get("suppressed", 0),
                       "which": "; ".join(f"{r['name']}: {r['reason']}" for _, r in odd.iterrows()),
                       "status": ATTENTION if len(odd) else OK})
        for r in t.get("ladders", []):
            if r.get("level", 1) > 1:
                degr.append({"site": sid, "ladder": r["ladder"], "rung": r["rung"], "level": r["level"],
                             "status": ATTENTION})
    return checks, degr


def corpus() -> list[dict]:
    meta = _json(CFG.KB_INDEX_META) or {}
    cov = PROJECT_ROOT / "artifacts" / "corpus_probe" / "coverage.csv"
    thin = []
    if cov.exists():
        c = pd.read_csv(cov)
        thin = c.loc[c["verdict"] != "covered", "topic"].tolist()
    plan_min = 30                      # scripts/check_kb.py TOTAL_MIN: the corpus plan's lower target
    n = meta.get("n_docs")
    why = ([f"{n} documents against a plan of at least {plan_min}"] if n is not None and n < plan_min else []) + (
        [f"thin topics (corpus probe): {', '.join(thin)}"] if thin else [])
    return [{"documents": n, "chunks": meta.get("n_chunks"), "index built": meta.get("built_at"),
             "embedding model": meta.get("embed_model"), "status": ATTENTION if why else OK, "why": "; ".join(why)}]


def budget() -> list[dict]:
    from src.llm_budget import calls_today, quota_day, remaining
    calls = cached = 0
    if CFG.LLM_CALL_LOG.exists():
        for line in CFG.LLM_CALL_LOG.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("ts", "")[:10] == quota_day():
                calls += 1
                cached += bool(r.get("cached"))
    left = remaining()
    low = left < 0.1 * CFG.LLM_DAILY_CALL_LIMIT
    return [{"model": CFG.LLM_MODEL, "API attempts today": calls_today(), "remaining": left,
             "limit": CFG.LLM_DAILY_CALL_LIMIT, "quota day": quota_day(),
             "cache hits today": f"{cached} of {calls}" if calls else "no calls today",
             "status": ATTENTION if low else OK, "why": "under 10 % of the daily quota left" if low else ""}]


def tests() -> tuple[list[dict], dict]:
    s = _json(PROJECT_ROOT / "artifacts" / "production" / "test_status.json")
    if not s:
        return [], {"ran_at": None}
    rows = [{"test": t, "status": EXPECTED, "reason": s["known"][t]} for t in s["known"]]
    rows += [{"test": t, "status": ATTENTION, "reason": "not in tests/known_failures.json"} for t in s["unexpected"]]
    rows += [{"test": t, "status": ATTENTION, "reason": "listed as known-failing but now passes: update the list"}
             for t in s.get("known_but_passing", [])]
    return rows, s


def render() -> None:
    import streamlit as st

    from app.components import ui
    groups = {"Sites": sites(), "Replay": replay()}
    chk, degr = checks_and_degradations()
    groups.update({"Checks": chk, "Degradations": degr, "Corpus": corpus(), "Budget": budget()})
    trows, ts = tests()
    n_att = sum(r.get("status") == ATTENTION for g in groups.values() for r in g) + \
        sum(r["status"] == ATTENTION for r in trows)
    st.markdown(f"**{n_att} item{'s' if n_att != 1 else ''} need attention.** Normal states are left blank.")
    for name, rows in groups.items():
        st.markdown(f"**{name}**")
        if rows:
            ui.data_table(pd.DataFrame(rows), wide=[c for c in ("why", "which") if c in rows[0]])
        else:
            st.markdown("none")
    st.markdown("**Tests**")
    if ts.get("ran_at"):
        st.markdown(f"Last recorded run {ts['ran_at']}: {ts['passed']} passed of {ts['tests']}, {len(ts['failed'])} "
                    f"failed ({len(ts['known'])} expected, {len(ts['unexpected'])} unexpected).")
        if trows:
            ui.data_table(pd.DataFrame(trows), wide=["reason"])
    else:
        st.markdown("No test run recorded (scripts/production/record_tests.py).")
