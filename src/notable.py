"""Which windows of a replayed record need explaining, decided by the data and the model's own calibration.

Candidates are every day and every week of the expectation replay (``src.expectation``). Three criteria, each with a
threshold that comes from the model or from a stated test, never from a number picked to make a window appear:

  residual    the period's total is outside its own leave-one-period-out conformal interval at that granularity
              (the |residual| a well-calibrated model exceeds 10 % of the time). Magnitude: |residual| / q.
  shortfall   more of its rows fall BELOW the model's own row-level interval than the nominal alpha / 2, by a
              one-sided exact binomial test at ``CFG.FINDINGS_TEST_LEVEL``. On every row, in-sample included (in-sample
              rows understate a shortfall; they never invent one).
  coverage    on its HOLD-OUT rows only, the model's interval covers a share outside the nominal 1 - alpha, by a
              two-sided exact binomial test at the same level. In-sample rows are excluded: the interval was
              calibrated on out-of-fold residuals, so on rows the model trained on it over-covers by construction.

Rows inside a day are autocorrelated, so the binomial p-values are optimistic; the tests rank and flag, they are not
reported as significance. Ranking: windows meeting more criteria first, then the larger |residual| / q. A window
that shares a calendar week with an already-chosen one is the same episode and is skipped. The top
``CFG.FINDINGS_TOP`` are returned.

A fourth kind of finding is not a time window: regions of the condition space where the effective calibration sample
is below what a valid interval needs (``src.ess_map``, A7). Those are listed beside the windows, with their numbers;
a site without a context-aware calibration set gets the reason instead.

No LLM is called. The output is cached per model version in ``artifacts/sites/<site_id>/replay/notable_<v>.json``.
"""
from __future__ import annotations

import json
from typing import Optional

import numpy as np
import pandas as pd

from src.config import CFG


def _binom_p(k: int, n: int, p: float, alternative: str) -> Optional[float]:
    from scipy.stats import binomtest
    return float(binomtest(int(k), int(n), p, alternative=alternative).pvalue) if n > 0 else None


def _criteria(r: pd.Series, alpha: float) -> list[dict]:
    level = CFG.FINDINGS_TEST_LEVEL
    out = []
    has_iv = pd.notna(r["interval_low_wh"])
    if has_iv:
        q = (r["interval_high_wh"] - r["interval_low_wh"]) / 2
        out.append({"name": "residual outside its own interval", "met": bool(abs(r["residual_wh"]) > q),
                    "value": round(float(abs(r["residual_wh"]) / q), 3) if q > 0 else None,
                    "detail": f"|residual| {abs(r['residual_wh']):,.0f} Wh against the {100 * (1 - alpha):.0f} % "
                              f"half-width {q:,.0f} Wh"})
    else:
        out.append({"name": "residual outside its own interval", "met": False, "value": None,
                    "detail": "no valid interval at this granularity (A7)"})
    n, k = int(r.get("scored", r["rows"])), int(r["below"])
    if r.get("has_row_interval", True) and n:
        p = _binom_p(k, n, alpha / 2, "greater")
        out.append({"name": "shortfall against the model's interval", "met": bool(p is not None and p < level),
                    "value": round(k / n, 4), "p": p,
                    "detail": f"{k} of {n} rows below the model's interval (nominal {100 * alpha / 2:g} %)"})
    nh, kh = int(r.get("ho_scored", r["holdout"])), int(r["holdout_inside"])
    if r.get("has_row_interval", True) and nh:
        p = _binom_p(kh, nh, 1 - alpha, "two-sided")
        out.append({"name": "coverage outside nominal (hold-out rows)", "met": bool(p is not None and p < level),
                    "value": round(kh / nh, 4), "p": p,
                    "detail": f"{kh} of {nh} hold-out rows inside the interval (nominal {100 * (1 - alpha):.0f} %)"})
    else:
        out.append({"name": "coverage outside nominal (hold-out rows)", "met": False, "value": None,
                    "detail": "no hold-out rows in this window: coverage is not judged on rows the model trained on"})
    return out


def _span(g: str, start: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    return start, start + (pd.Timedelta(days=1) if g == "day" else pd.Timedelta(days=7))


def windows(site_id: str, rep: Optional[pd.DataFrame] = None, alpha: float = CFG.CONFORMAL_ALPHA,
            *, aggregates: Optional[dict] = None) -> list[dict]:
    """Every candidate day and week with its criteria, ranked (most in need of explaining first)."""
    from src import expectation as E
    rep = E.replay(site_id) if rep is None else rep
    has_row_iv = bool(rep["low_w"].notna().any())
    cands = []
    for g in ("day", "week"):
        a = aggregates[g] if aggregates is not None else E.aggregate(site_id, g, alpha, rep)
        for _, r in a["rows"].iterrows():
            r = r.copy()
            r["has_row_interval"] = has_row_iv
            crit = _criteria(r, alpha)
            met = [c for c in crit if c["met"]]
            if not met:
                continue
            s, e = _span(g, pd.Timestamp(r["period"]))
            mag = crit[0]["value"] or 0.0
            cands.append({
                "granularity": g, "start": str(s.date()), "end": str(e.date()), "model_version": r["model_version"],
                "expected_wh": round(float(r["predicted_wh"]), 1), "actual_wh": round(float(r["actual_wh"]), 1),
                "residual_wh": round(float(r["residual_wh"]), 1), "pct_vs_expected": round(float(r["pct_vs_expected"]), 1),
                "interval_wh": None if pd.isna(r["interval_low_wh"]) else
                [round(float(r["interval_low_wh"]), 1), round(float(r["interval_high_wh"]), 1)],
                "rows": int(r["rows"]), "holdout_rows": int(r["holdout"]), "criteria": crit,
                "criteria_met": [c["name"] for c in met], "rank_key": [len(met), mag]})
    cands.sort(key=lambda c: (-c["rank_key"][0], -c["rank_key"][1], c["start"]))
    return cands


def _week_span(w: dict) -> tuple[str, str]:
    """The calendar weeks (W-SUN, as the aggregates use) a window touches."""
    s = pd.Timestamp(w["start"]).to_period("W-SUN").start_time
    e = (pd.Timestamp(w["end"]) - pd.Timedelta(days=1)).to_period("W-SUN").end_time
    return str(s.date()), str((e + pd.Timedelta(seconds=1)).date())


def _overlaps(a: dict, b: dict) -> bool:
    """Same finding: the windows share a calendar week (two bad days of one week are one episode)."""
    (a0, a1), (b0, b1) = _week_span(a), _week_span(b)
    return a0 < b1 and b0 < a1


def top(site_id: str, k: int = None, rep: Optional[pd.DataFrame] = None) -> list[dict]:
    return _select(windows(site_id, rep), k or CFG.FINDINGS_TOP)


def _select(candidates: list[dict], k: int) -> list[dict]:
    chosen: list[dict] = []
    for c in candidates:
        if any(_overlaps(c, x) for x in chosen):
            continue
        chosen.append(c)
        if len(chosen) == k:
            break
    return chosen


def regions(site_id: str, k: int = None) -> dict:
    """Condition-space regions without a valid interval (A7), from the site's own ESS map."""
    from src import ess_map
    k = k or CFG.FINDINGS_TOP
    m = ess_map.load(site_id)
    if m is None:
        m = ess_map.compute(site_id)
    if not m.get("available"):
        return {"available": False, "reason": m.get("reason"), "regions": []}
    need = [d for d in m["data_needs"] if d["kind"] != "reachable but never measured"][:k]
    return {"available": True, "ess_required": m["ess_required"], "regions": need,
            "never_measured": sum(d["kind"] == "reachable but never measured" for d in m["data_needs"])}


def findings(site_id: str, force: bool = False, *, rep=None, aggregates=None) -> dict:
    """The replay summary, the top windows and the regions (cached per model version)."""
    from src import expectation as E
    from src.registry import site_dir
    version = E.model_version(site_id)
    p = site_dir(site_id) / E.REPLAY_DIR / f"notable_paired_{str(version).replace('+', '_')}.json"
    if p.exists() and not force:
        return json.loads(p.read_text(encoding="utf-8"))
    rep = E.replay(site_id) if rep is None else rep
    rep = E.paired(rep)
    all_w = windows(site_id, rep, aggregates=aggregates)
    out = {"site_id": site_id, "model_version": version, "replay": E.summary(site_id, rep),
           "candidates": len(all_w), "windows": _select(all_w, CFG.FINDINGS_TOP), "regions": regions(site_id),
           "rule": {"test_level": CFG.FINDINGS_TEST_LEVEL, "alpha": CFG.CONFORMAL_ALPHA, "top": CFG.FINDINGS_TOP},
           "llm_calls": 0}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    return out
