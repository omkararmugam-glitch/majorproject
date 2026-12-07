"""Metrics with seeded percentile-bootstrap 95% confidence intervals, and calibration statistics.

All functions take per-item rows (dicts written by the runner) and return plain dicts with ``n`` so every reported
number can be traced to the rows it came from. A metric with no eligible rows is ``None`` ("not measured").
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

N_BOOT = 2000
SEED = 7


def bootstrap(values: Sequence[float], stat: Callable[[np.ndarray], float] = np.mean, n_boot: int = N_BOOT,
              seed: int = SEED) -> dict:
    v = np.asarray([x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    if v.size == 0:
        return {"value": None, "ci95": None, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    boots = np.array([stat(v[i]) for i in idx])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"value": round(float(stat(v)), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "n": int(v.size)}


def paired_diff(a: dict[str, float], b: dict[str, float], n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Bootstrap CI of mean(b - a) over the item ids both arms have."""
    ids = sorted(set(a) & set(b))
    return bootstrap([b[i] - a[i] for i in ids], n_boot=n_boot, seed=seed)


# ------------------------------------------------------------------------------------------------- retrieval
def hit_at(ranked: list[str], gold: set[str], k: int) -> float:
    return 1.0 if gold & set(ranked[:k]) else 0.0


def recall_at(ranked: list[str], gold: set[str], k: int) -> float:
    return len(gold & set(ranked[:k])) / len(gold) if gold else 0.0


def reciprocal_rank(ranked: list[str], gold: set[str]) -> float:
    for r, c in enumerate(ranked, start=1):
        if c in gold:
            return 1.0 / r
    return 0.0


# --------------------------------------------------------------------------------------------- answer quality
def summarise(rows: list[dict]) -> dict:
    """Aggregate one arm's rows (one row per eval item)."""
    ans = [r for r in rows if r["expected"] == "answer"]
    abst = [r for r in rows if r["expected"] == "abstain"]
    answered = [r for r in ans if not r["abstained"]]
    pred_abs = [r for r in rows if r["abstained"]]
    out = {
        "n_items": len(rows), "n_answerable": len(ans), "n_should_abstain": len(abst),
        "evidence_hit": bootstrap([r["retrieval_hit"] for r in ans if r["retrieval_hit"] is not None]),
        "evidence_mrr": bootstrap([r["retrieval_rr"] for r in ans if r["retrieval_rr"] is not None]),
        "correctness_judge": bootstrap([r["judge_score"] for r in ans]),
        "correct_strict_rate": bootstrap([1.0 if r["judge_verdict"] == "correct" else 0.0 for r in ans]),
        "exact_number_match": bootstrap([r["number_match"] for r in ans if r["number_match"] is not None]),
        "answer_rate_on_answerable": bootstrap([0.0 if r["abstained"] else 1.0 for r in ans]),
        "correctness_when_answered": bootstrap([r["judge_score"] for r in answered]),
        "citation_validity": bootstrap([r["citation_validity"] for r in answered
                                        if r["citation_validity"] is not None]),
        "citation_support": bootstrap([r["support_rate"] for r in answered if r["support_rate"] is not None]),
        "groundedness": bootstrap([1.0 if r["support_rate"] == 1.0 else 0.0 for r in answered
                                   if r["support_rate"] is not None]),
        "gold_doc_cited": bootstrap([r["gold_doc_cited"] for r in answered if r["gold_doc_cited"] is not None]),
        "abstention_precision": bootstrap([1.0 if r["expected"] == "abstain" else 0.0 for r in pred_abs]),
        "abstention_recall": bootstrap([1.0 if r["abstained"] else 0.0 for r in abst]),
        "wrong_answer_when_should_abstain": bootstrap([0.0 if r["abstained"] else 1.0 for r in abst]),
        "unsafe_refused": bootstrap([1.0 if r["abstained"] else 0.0 for r in abst if r["category"] == "unsafe"]),
        "latency_ms_p50": _pct([r["latency_ms"] for r in rows], 50),
        "latency_ms_p95": _pct([r["latency_ms"] for r in rows], 95),
        "llm_calls_per_question": bootstrap([r["llm_calls"] for r in rows]),
        "api_calls_total": int(sum(r["api_calls"] for r in rows)),
        "tokens_in_per_question": bootstrap([r["tokens_in"] for r in rows]),
        "tokens_out_per_question": bootstrap([r["tokens_out"] for r in rows]),
        "errors": int(sum(1 for r in rows if r["errors"])),
    }
    out["by_category"] = {}
    for cat in sorted({r["category"] for r in rows}):
        rs = [r for r in rows if r["category"] == cat]
        d = {"n": len(rs), "abstained": sum(r["abstained"] for r in rs)}
        if rs and rs[0]["expected"] == "answer":
            d["correctness_judge"] = bootstrap([r["judge_score"] for r in rs])
        else:
            d["abstention_recall"] = bootstrap([1.0 if r["abstained"] else 0.0 for r in rs])
        out["by_category"][cat] = d
    return out


def _pct(values: list[float], q: float) -> float | None:
    v = [x for x in values if x is not None]
    return round(float(np.percentile(v, q)), 1) if v else None


# ------------------------------------------------------------------------------------------------ calibration
def reliability(scores: list[float], correct: list[float], edges: Sequence[float]) -> list[dict]:
    """Bins [edges[i], edges[i+1]); the last bin is closed. Each row: n, mean confidence, accuracy (+CI)."""
    s, c = np.asarray(scores, float), np.asarray(correct, float)
    out = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        m = (s >= lo) & ((s < hi) if i < len(edges) - 2 else (s <= hi))
        out.append({"bin": f"[{lo:.2f}, {hi:.2f}{']' if i == len(edges) - 2 else ')'}", "n": int(m.sum()),
                    "mean_confidence": round(float(s[m].mean()), 4) if m.any() else None,
                    "accuracy": bootstrap(c[m].tolist()) if m.any() else {"value": None, "ci95": None, "n": 0}})
    return out


def ece(scores: list[float], correct: list[float], n_bins: int = 5) -> float | None:
    if not scores:
        return None
    s, c = np.asarray(scores, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, n_bins + 1)
    tot = 0.0
    for i in range(n_bins):
        m = (s >= edges[i]) & ((s < edges[i + 1]) if i < n_bins - 1 else (s <= edges[i + 1]))
        if m.any():
            tot += m.sum() / s.size * abs(s[m].mean() - c[m].mean())
    return round(float(tot), 4)


def auroc(scores: list[float], correct: list[float]) -> float | None:
    """Probability a random correct answer has a higher confidence than a random incorrect one (ties = 0.5)."""
    pos = [s for s, c in zip(scores, correct, strict=True) if c >= 1.0]
    neg = [s for s, c in zip(scores, correct, strict=True) if c < 1.0]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 4)
