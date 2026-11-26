"""Answer confidence from MEASURABLE signals only — the LLM is never asked how confident it is.

Components (each in [0, 1], or ``None`` when it does not apply to the question):

    verification_pass_rate  share of non-exempt claims SUPPORTED (final attempt). For an A6 answer from the
                            NLI detector: the contradiction probability of the quoted evidence.
    citation_correctness    share of non-exempt claims whose OWN cited evidence is what supports them.
    retrieval_relevance     0.5 * mean + 0.5 * min reranker probability of the DOC chunks that support the
                            answer; for a doc-only question with no supporting chunk, of the retrieved chunks.
    prediction_reliability  MODEL evidence only: 0 for hard OOD (no number); else
                            max(0, 1 - (expected_mae / |predicted|) / CFG.A1_MAE_RATIO_MAX), halved when the
                            input is soft out-of-domain or the error estimate is extrapolated.
                            Prediction v2 (branch only), when the evidence carries ``_interval``: REPLACED by the
                            measured conditional coverage of the interval in force in the query's cell (hour with
                            a timestamp, else Gt regime) on the dev calibration surface; not applicable for a cell
                            with < 100 points. The formula above is kept as ``prediction_reliability_old``
                            (not weighted).
    supporting_breadth      min(1, distinct supporting documents / 2): two independent documents = full.
    source_quality          mean tier score of the supporting documents (CFG.TIER_SCORE; tier 1 best).
    tool_success            1 if every tool / data query returned without error, else 0.

Weights (``CFG.CONFIDENCE_WEIGHTS``) are renormalised over the components that apply, so a prediction-only
answer is not penalised for having no documents. Rationale for the initial weights:
  * verification (0.25) and citation correctness (0.15) are the most direct evidence that the answer's
    content is grounded — together 0.40;
  * retrieval relevance (0.20): the reranker probability separated answerable from unanswerable dev
    questions cleanly (Type 6 max 0.068 vs answerable doc-only min 0.357);
  * prediction reliability (0.15) carries Part A's own error model into the answer;
  * breadth (0.10) and source quality (0.10) matter less here: 1,621 of 1,654 chunks are tier 1, so tier
    barely discriminates, and many correct answers legitimately rest on one document;
  * tool success (0.05) is almost always 1 (bounded tools), so it only matters when it fails.
These are design choices, not fitted values. Phase 7 measures which components actually predict
correctness (per-component correlation, reliability diagram, ECE, risk–coverage) and reports them; every
component is persisted per question so that analysis needs no re-run.

Buckets (``CFG.CONFIDENCE_BUCKETS``): High >= 0.75, Medium >= 0.50, else Low.
"""
from __future__ import annotations

from typing import Optional

from src.config import CFG
from src.evidence import Evidence, EvidenceType


def bucket(score: float) -> str:
    for name, lo in CFG.CONFIDENCE_BUCKETS:
        if score >= lo:
            return name
    return CFG.CONFIDENCE_BUCKETS[-1][0]


def _relevance(docs: list[Evidence]) -> Optional[float]:
    p = [e.retrieval_score for e in docs if e.retrieval_score is not None]
    return None if not p else 0.5 * (sum(p) / len(p)) + 0.5 * min(p)


def compute(evidence: list[Evidence], verdicts: list[dict], supporting_ids: Optional[list[str]] = None,
            tool_ok: Optional[bool] = None, verification_override: Optional[float] = None) -> dict:
    """``verdicts``: Verdict dicts of the final attempt. ``supporting_ids``: evidence ids that back the final
    answer (default: the supporters of SUPPORTED verdicts)."""
    by_id = {e.evidence_id: e for e in evidence}
    counted = [v for v in verdicts if v.get("verdict") != "EXEMPT"]
    if supporting_ids is None:
        supporting_ids = [i for v in counted if v.get("verdict") == "SUPPORTED"
                          for i in (v.get("support_ids") or [v.get("evidence_id")]) if i]   # joint support: every passage
    sup_docs = [by_id[i] for i in dict.fromkeys(supporting_ids) if i in by_id and by_id[i].type is EvidenceType.DOC]
    docs = [e for e in evidence if e.type is EvidenceType.DOC]
    doc_only = not any(e.type in (EvidenceType.MODEL, EvidenceType.DATA, EvidenceType.TOOL) for e in evidence)
    comp: dict[str, dict] = {}

    def put(name, value, detail=""):
        comp[name] = {"value": None if value is None else round(float(value), 4), "applies": value is not None,
                      "detail": detail}

    if verification_override is not None:
        put("verification_pass_rate", verification_override, "A6 detector: NLI contradiction of the quoted evidence")
    else:
        put("verification_pass_rate", (sum(v["verdict"] == "SUPPORTED" for v in counted) / len(counted)) if counted else None,
            f"{sum(v['verdict'] == 'SUPPORTED' for v in counted)}/{len(counted)} non-exempt claims supported")
    if verification_override is not None:
        put("citation_correctness", 1.0 if sup_docs else None, "verbatim quotes cite their own source")
    else:
        put("citation_correctness", (sum(bool(v.get("cited_supports")) for v in counted) / len(counted)) if counted else None,
            f"{sum(bool(v.get('cited_supports')) for v in counted)}/{len(counted)} claims supported by their own citation")
    if sup_docs:
        put("retrieval_relevance", _relevance(sup_docs), f"supporting chunks {[e.evidence_id for e in sup_docs]}")
    elif doc_only and docs:
        put("retrieval_relevance", _relevance(docs), "no supporting chunk: retrieved chunks")
    else:
        put("retrieval_relevance", None, "no document evidence used")

    model = [e for e in evidence if e.type is EvidenceType.MODEL]
    if model:
        r = model[0].raw
        if r.get("predicted_pmax") is None:
            put("prediction_reliability", 0.0, f"hard out-of-domain: {r.get('ood_reasons')}")
        else:
            ratio = abs(r["expected_mae"]) / abs(r["predicted_pmax"]) if r.get("expected_mae") is not None and r["predicted_pmax"] else 1.0
            val = max(0.0, 1.0 - ratio / CFG.A1_MAE_RATIO_MAX)
            soft = (not r.get("in_domain", True)) or bool(r.get("expected_mae_extrapolated"))
            old_val, old_detail = val * (0.5 if soft else 1.0),                 f"mae/pred={ratio:.3f}" + (f"; soft OOD {r.get('ood_reasons')} (x0.5)" if soft else "")
            cell = ((r.get("_interval") or {}).get("coverage_cell")) or {}
            if r.get("_interval") is None:
                put("prediction_reliability", old_val, old_detail)          # no v2 artifacts: unchanged behaviour
            elif cell.get("picp") is not None:
                # prediction v2: the conditional coverage of the interval in force, in this query's cell. Labelled:
                # "by construction" (split interval, its own Gt stratum: nominal by design) vs "measured" (closeout 7)
                by_c = cell.get("basis") == "by_construction"
                put("prediction_reliability", cell["picp"],
                    ("by construction: " if by_c else "measured: ")
                    + f"coverage {cell['picp']:.3f} of the {r['_interval']['scheme']} interval in "
                    f"{cell['by']} {cell['cell']} (n = {cell['n']}, dev calibration surface)"
                    + ("; the split interval is calibrated per Gt regime, so this is ~0.90 by design, not a measurement"
                       if by_c else ""))
                comp["prediction_reliability"]["basis"] = "by_construction" if by_c else "measured"
            else:
                put("prediction_reliability", None, f"{cell.get('by')} {cell.get('cell')}: {cell.get('status')}")
            comp["prediction_reliability_old"] = {"value": round(float(old_val), 4), "applies": False,
                                                  "detail": "pre-v2 component, kept for comparison; not weighted: "
                                                            + old_detail}
    else:
        put("prediction_reliability", None, "no model evidence")
    rec = (model[0].raw.get("_cleaning") if model else None) or None
    if rec and rec.get("hours_requested"):
        share = rec["hours_clean"] / rec["hours_requested"]
        put("input_data", share, f"{rec['hours_clean']}/{rec['hours_requested']} inputs survived cleaning "
                                 f"({rec.get('hours_imputed', 0)} imputed, {rec.get('hours_quarantined_total', 0)} "
                                 f"quarantined; rules {rec.get('rule_version')})")
    else:
        put("input_data", None, "no cleaning record")

    if sup_docs or doc_only:
        n = len({e.raw.get("doc_id") for e in sup_docs})
        put("supporting_breadth", min(1.0, n / 2.0), f"{n} distinct supporting document(s)")
        tiers = dict(CFG.TIER_SCORE)
        put("source_quality", (sum(tiers.get(e.tier, 0.3) for e in sup_docs) / len(sup_docs)) if sup_docs else None,
            f"tiers {[e.tier for e in sup_docs]}")
    else:
        put("supporting_breadth", None, "no document evidence used")
        put("source_quality", None, "no document evidence used")

    # a FAILED tool leaves no evidence item behind, so tool_ok=False must count even without tool evidence
    has_tools = any(e.type in (EvidenceType.MODEL, EvidenceType.DATA, EvidenceType.TOOL) for e in evidence)
    put("tool_success", 0.0 if tool_ok is False else (1.0 if has_tools else None),
        "a tool call failed" if tool_ok is False else ("" if has_tools else "no tool used"))

    w = dict(CFG.CONFIDENCE_WEIGHTS)
    used = {k: w[k] for k, c in comp.items() if c["applies"]}
    tot = sum(used.values())
    score = sum(comp[k]["value"] * wk for k, wk in used.items()) / tot if tot else 0.0
    return {"score": round(score, 4), "bucket": bucket(score), "components": comp,
            "weights_used": {k: round(v / tot, 4) for k, v in used.items()} if tot else {}}
