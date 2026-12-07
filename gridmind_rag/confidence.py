"""Confidence score: a heuristic combination of evidence signals. It is NOT a probability.

    score = sum(w_i * x_i for the available components) / sum(w_i for the available components)

    R  retrieval strength  mean over kept chunks of rrf / rrf_max, where rrf_max = 2 / (rrf_k + 1) is the fused
                           score of a chunk ranked first by both retrievers (rank-based, so it does not depend on the
                           embedding model's score scale)                                                weight 0.25
    G  grader agreement    (relevant + 0.5 * ambiguous) / graded chunks; absent when grading is off      weight 0.25
    S  citation support    supported claims / claims (verifier); absent when verification is off       weight 0.35
    C  coverage            mean of (share of (sub-)questions with at least one kept chunk) and
                           (share of answer sentences with a valid citation)                           weight 0.15

Buckets: high >= Settings.conf_high (0.75), medium >= Settings.conf_medium (0.50), else low.
Whether these buckets separate right from wrong answers is measured in Part E (calibration); until then the score
must be read as a ranking signal, not as "x % likely to be right".
"""
from __future__ import annotations

WEIGHTS = {"retrieval": 0.25, "grading": 0.25, "support": 0.35, "coverage": 0.15}
FORMULA = ("score = weighted mean of available components; retrieval 0.25 (rank-based RRF strength), grading 0.25 "
           "(relevant + 0.5 x ambiguous share), support 0.35 (supported claims share), coverage 0.15 (questions "
           "covered x cited sentences); heuristic, not a calibrated probability")


def compute(kept: list[dict], rrf_k: int, grades: list[str] | None, verification: dict | None,
            n_questions: int, n_questions_covered: int, cited_rate: float, high: float, medium: float) -> dict:
    comps: dict[str, float | None] = {}
    rrf_max = 2.0 / (rrf_k + 1)
    comps["retrieval"] = (sum(min(1.0, c["rrf_score"] / rrf_max) for c in kept) / len(kept)) if kept else 0.0
    if grades is None:
        comps["grading"] = None
    else:
        comps["grading"] = ((sum(1 for g in grades if g == "relevant") + 0.5 * sum(1 for g in grades if g ==
                                                                                    "ambiguous")) / len(grades)
                            if grades else 0.0)
    comps["support"] = None if verification is None else float(verification.get("support_rate", 0.0))
    q_cov = (n_questions_covered / n_questions) if n_questions else 0.0
    comps["coverage"] = (q_cov + cited_rate) / 2
    avail = {k: v for k, v in comps.items() if v is not None}
    wsum = sum(WEIGHTS[k] for k in avail)
    score = sum(WEIGHTS[k] * v for k, v in avail.items()) / wsum if wsum else 0.0
    bucket = "high" if score >= high else "medium" if score >= medium else "low"
    return {"score": round(score, 4), "bucket": bucket,
            "components": {k: (round(v, 4) if v is not None else None) for k, v in comps.items()},
            "weights": WEIGHTS, "calibrated": False, "formula": FORMULA}
