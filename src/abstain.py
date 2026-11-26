"""Abstention with explicit, structured reason codes (Phase 5).

An abstention is a FULL response, never a bare refusal: the code, a human-readable explanation, whatever
partial evidence was found, and what would be needed to answer.

    A1_OUT_OF_DISTRIBUTION   the prediction input is hard out-of-domain (the model returned no number), or the
                             expected error is so large relative to the prediction that the number carries no
                             information (expected_mae / |predicted| >= CFG.A1_MAE_RATIO_MAX; Part A rule).
                             SOFT out-of-domain inputs are answered, flagged, with lower confidence.
    A2_INSUFFICIENT_EVIDENCE a doc-only question whose best reranker probability is below CFG.A2_MIN_RERANK_PROB
                             (checked BEFORE synthesis: no API call), or the synthesis itself reports that the
                             evidence does not cover the question.
    A3_CONFLICTING_SOURCES   a verified claim is contradicted by a similar passage of a different document.
    A4_UNVERIFIABLE_CLAIM    claims failed verification and one re-synthesis did not fix it.
    A5_OUT_OF_SCOPE          the question is not about PV, solar, renewable energy or the measured dataset.
    A6_FALSE_PREMISE         the question presupposes something the evidence contradicts: detected locally by
                             NLI before synthesis (src/premise.py), or reported by the synthesis (prompt rule 5)
                             with verified contradicting sentences. ``route`` records which.
    A8_INPUT_DATA_REJECTED   (cleaning layer) the inputs this prediction would rest on did not survive cleaning:
                             the target hour quarantined or missing and not imputable, or more of the window
                             quarantined than artifacts/cleaning/rules_v1.json allows. Kept distinct from A1 (a
                             requested input outside the physical domain): A8 may resolve on a refetch, A1 never will.
    A7_NO_VALID_INTERVAL     (prediction v2, branch only) a claim about the predicted quantity cannot be checked:
                             too few comparable calibration residuals exist to issue the conformal interval at the
                             stated level (effective sample size < (1 - alpha)/alpha), or the weighted calibration
                             mass cannot reach that level. Narrower than A1, which stays for hard physical-domain
                             violations; A7 is a measured statement about the calibration data.
                             Verdicts of the interval verifier, for reference: NOT_REFUTED (inside a valid interval:
                             cannot be ruled out, not shown to be correct), REFUTED (outside), A7 (no valid interval).

Every gate here is local and deterministic; only synthesis calls the LLM.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Optional

from src.config import CFG
from src.evidence import Evidence, EvidenceType

A1, A2, A3, A4, A5, A6 = ("A1_OUT_OF_DISTRIBUTION", "A2_INSUFFICIENT_EVIDENCE", "A3_CONFLICTING_SOURCES",
                          "A4_UNVERIFIABLE_CLAIM", "A5_OUT_OF_SCOPE", "A6_FALSE_PREMISE")
A7 = "A7_NO_VALID_INTERVAL"
A8 = "A8_INPUT_DATA_REJECTED"
CODES = (A1, A2, A3, A4, A5, A6, A7, A8)

NEEDED = {
    A1: "Inputs inside the model's validated domain (irradiance >= 100 W/m², within the training ranges of "
        "temperature, wind and irradiance, physically consistent), or a model validated for these conditions.",
    A2: "A vetted source covering this topic in the knowledge base.",
    A3: "A more authoritative or more recent source that resolves the disagreement, or the conditions under "
        "which each source's statement holds.",
    A4: "Evidence that directly states the claims, or a narrower question the retrieved evidence can answer.",
    A5: "A question about solar PV, renewable energy or the measured 2010 PV dataset.",
    A6: "None: the premise itself is contradicted. Rephrase the question without the assumption.",
    A7: "More measured observations under comparable conditions (time of day, season, sky state, output level), "
        "so that at least (1 - alpha)/alpha comparable calibration residuals exist; or a claim about the model's "
        "output rather than the physical quantity.",
    A8: "The same request again later: the inputs it would rest on did not survive cleaning (a missing or "
        "physically impossible weather hour), which a refetch may resolve. Distinct from A1, which no refetch fixes.",
}


@dataclass
class Abstention:
    code: str
    reason: str                                   # one line, for logs and tables
    explanation: str                              # human-readable, shown to the user
    route: str = ""                               # which gate decided (e.g. "retrieval_gate", "nli_detector", "llm_prompt")
    partial_evidence: list[dict] = field(default_factory=list)   # [{evidence_id, type, source_ref, excerpt}]
    needed: str = ""
    detail: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def partial(evidence: list[Evidence], ids: Optional[list[str]] = None, n: int = 3) -> list[dict]:
    pick = [e for e in evidence if ids is None or e.evidence_id in ids][:n]
    return [{"evidence_id": e.evidence_id, "type": e.type.value, "source_ref": e.source_ref,
             "excerpt": e.content[:300] + ("…" if len(e.content) > 300 else "")} for e in pick]


# --------------------------------------------------------------------------- A5 scope
_DOMAIN = re.compile(
    r"\b(solar|photovoltaics?|pv|irradian\w*|insolation|sun(light|shine)?|modules?|panels?|cells?|inverters?|"
    r"renewables?|energy|electricity|power|generation|grid|wind|hydro\w*|tidal|geothermal|biomass|nuclear|reactors?|"
    r"batter(y|ies)|storage|tariffs?|lcoe|feed-in|net metering|nem|capacity|degradation|soiling|pyranometers?|"
    r"pyrheliometers?|forecast\w*|emissions?|carbon|climate|decarboni\w*|chargers?|charging|electric vehicles?|ev|"
    r"temperature|wafers?|silicon|thin[- ]film|perovskite|kwh|mwh|gwh|twh|kw|mw|gw|w/m²|w/m2|watts?|pmax|gt|tamb|"
    r"dataset|2010 data|measured data|correlation|curtail\w*|cop\d+|albedo|bifacial|tracker\w*|mppt|"
    r"anemometers?|meteorolog\w*|weather|clouds?|clear[- ]sky|"
    # instruments and irradiance components
    r"irradiometers?|radiometers?|thermopiles?|photodiodes?|ghi|dni|dhi|gti|poa|shadowband|"
    # institutions behind the knowledge base
    r"nise|mnre|nrel|iea|irena|sandia|fraunhofer|ministry of new and renewable energy|"
    # the measured dataset and the model
    r"outputs?|measured|measurements?|rows?|flag(s|ged)?|cleaning|model(s|led)?|predict\w*|reconstruct\w*)\b", re.I)


def in_scope(question: str) -> tuple[bool, list[str]]:
    """Lexical domain check: a question with no PV / energy / dataset term is out of scope (A5)."""
    hits = sorted({m.group(0).lower() for m in _DOMAIN.finditer(question)})
    return bool(hits), hits


def scope_abstention(question: str) -> Abstention:
    return Abstention(A5, "no PV / energy / dataset term in the question",
                      "This system answers questions about solar PV, renewable energy and the measured 2010 PV "
                      "dataset; the question appears to be outside that scope.", route="scope_check", needed=NEEDED[A5])


# --------------------------------------------------------------------------- A1 prediction
def prediction_gate(evidence: list[Evidence]) -> Optional[Abstention]:
    for e in evidence:
        if e.type is not EvidenceType.MODEL:
            continue
        r = e.raw
        if r.get("fallback_reason") == "input_data_rejected":           # A8 before A1: transient, not permanent
            a8 = (r.get("_cleaning") or {}).get("a8") or {}
            return Abstention(A8, f"input data rejected by the cleaning layer: {a8.get('reason', 'see record')}",
                              "No prediction was made because the data it would rest on did not survive cleaning "
                              f"({a8.get('reason', 'see the cleaning record')}). This is not an out-of-domain input "
                              "and may resolve on a refetch.", route="cleaning_layer",
                              partial_evidence=partial(evidence, [e.evidence_id]), needed=NEEDED[A8],
                              detail={"a8": a8, "rule_version": a8.get("rule_version"), "evidence_id": e.evidence_id})
        if r.get("predicted_pmax") is None:
            reasons = ", ".join(r.get("ood_reasons") or []) or "unknown"
            return Abstention(A1, f"hard out-of-domain input ({reasons}): the model returned no prediction",
                              f"The model gives no prediction for these inputs because they are outside its "
                              f"validated domain ({reasons}). {e.content}", route="prediction_gate",
                              partial_evidence=partial(evidence, [e.evidence_id]), needed=NEEDED[A1],
                              detail={"ood_reasons": r.get("ood_reasons"), "evidence_id": e.evidence_id})
        mae, pred = r.get("expected_mae"), r.get("predicted_pmax")
        if mae is not None and pred and abs(mae) / abs(pred) >= CFG.A1_MAE_RATIO_MAX:
            ratio = abs(mae) / abs(pred)
            return Abstention(A1, f"uninformative prediction: expected error / prediction = {ratio:.2f}",
                              f"The model's expected error ({mae} W) is comparable to the prediction itself "
                              f"({pred} W), so the number carries no useful information.", route="prediction_gate",
                              partial_evidence=partial(evidence, [e.evidence_id]), needed=NEEDED[A1],
                              detail={"ratio": ratio, "threshold": CFG.A1_MAE_RATIO_MAX, "evidence_id": e.evidence_id})
    return None


# --------------------------------------------------------------------------- A2 retrieval gate
def retrieval_stats(evidence: list[Evidence]) -> dict:
    p = [e.retrieval_score for e in evidence if e.type is EvidenceType.DOC and e.retrieval_score is not None]
    return {"n_docs": len(p), "max_rerank_prob": max(p) if p else 0.0, "mean_rerank_prob": sum(p) / len(p) if p else 0.0}


def doc_only(evidence: list[Evidence]) -> bool:
    return not any(e.type in (EvidenceType.MODEL, EvidenceType.DATA, EvidenceType.TOOL) for e in evidence)


def retrieval_gate(question: str, evidence: list[Evidence]) -> Optional[Abstention]:
    """Doc-only questions only: MODEL / DATA evidence answers Types 3-5 even when no passage is relevant."""
    if not doc_only(evidence):
        return None
    st = retrieval_stats(evidence)
    if not st["n_docs"] and any(e.type is EvidenceType.DOC for e in evidence):
        return None             # passages without reranker scores (the no-reranking ablation): the gate cannot apply
    if st["max_rerank_prob"] >= CFG.A2_MIN_RERANK_PROB:
        return None
    return Abstention(A2, f"best reranker probability {st['max_rerank_prob']:.3f} < {CFG.A2_MIN_RERANK_PROB}",
                      "The knowledge base does not appear to cover this question: none of the retrieved passages is "
                      "relevant enough to answer from. The closest passages are listed for reference.",
                      route="retrieval_gate", partial_evidence=partial(evidence), needed=NEEDED[A2], detail=st)


# --------------------------------------------------------------------------- A6 response (detector route)
def _lc_first(s: str) -> str:
    """Lower-case the first letter unless the first word is an acronym ('PV panels', not 'pV panels')."""
    return s[0].lower() + s[1:] if len(s) > 1 and s[1].islower() else s


def premise_abstention(premise, evidence: list[Evidence]) -> Abstention:
    """A6 from the local NLI detector: say what the question assumes and QUOTE what the evidence says."""
    c = premise.contradicted
    wins = premise.contradicting_windows()
    quotes = " ".join(f"[{w['evidence_id']}] {w['source_ref'].split(' (')[0]}: \"{w.get('quote', w['text'])}\"" for w in wins)
    return Abstention(A6, f"presupposition contradicted (NLI {c.contradiction:.2f} >= {premise.threshold})",
                      f"The question assumes that {_lc_first(c.hypothesis)} The retrieved evidence "
                      f"does not support this assumption. What the evidence says: {quotes}",
                      route="nli_detector", partial_evidence=partial(evidence, [w["evidence_id"] for w in wins]),
                      needed=NEEDED[A6], detail={"hypothesis": c.hypothesis, "contradiction": c.contradiction,
                                                 "entailment": c.entailment, "windows": wins})


def premise_sentences(premise) -> list[dict]:
    """Final-answer sentences for a detector A6: a coverage statement (EXEMPT) + verbatim quotes."""
    c = premise.contradicted
    out = [{"text": f"The question assumes that {_lc_first(c.hypothesis)} The retrieved evidence "
                    f"does not support this assumption.", "evidence_ids": [], "type": "META", "verdict": "EXEMPT",
            "supported_by": None}]
    for w in premise.contradicting_windows():
        out.append({"text": f"{w['source_ref'].split(' (')[0]} states: \"{w.get('quote', w['text'])}\"", "evidence_ids": [w["evidence_id"]],
                    "type": "QUOTE", "verdict": "SUPPORTED", "supported_by": w["evidence_id"],
                    "method": "verbatim_quote", "premise_contradiction": w["contradiction"]})
    return out


# --------------------------------------------------------------------------- A3 conflicts
def conflicts(claims, verdicts, evidence: list[Evidence], pool=None) -> list[dict]:
    """For each SUPPORTED non-numerical claim backed by a DOC, look for a contradicting window in a DIFFERENT
    document (similarity-ranked, as in the A6 check). Returns one record per conflicting claim."""
    from src.premise import WindowPool, score_hypothesis
    by_id = {e.evidence_id: e for e in evidence}
    pool = pool or WindowPool.build(evidence)
    out = []
    for c, v in zip(claims, verdicts):
        sup = by_id.get(v.evidence_id or "")
        if v.verdict != "SUPPORTED" or c.type in ("NUMERICAL", "META") or sup is None or sup.type is not EvidenceType.DOC:
            continue
        scored = score_hypothesis(c.text, pool, CFG.A3_TOP_WINDOWS, exclude_doc_ids=frozenset({sup.raw.get("doc_id")}))
        if not scored:
            continue
        best = max(scored, key=lambda w: (w["contradiction"], w["sim"]))
        if best["contradiction"] >= CFG.VERIFY_CONTRADICTION_THRESHOLD and best["contradiction"] > max(w["entailment"] for w in scored):
            out.append({"claim_id": c.claim_id, "claim": c.text, "supported_by": sup.evidence_id,
                        "contradicted_by": best["evidence_id"], "contradiction": best["contradiction"],
                        "window": best["text"], "source_ref": best["source_ref"]})
    return out


def conflict_abstention(found: list[dict], evidence: list[Evidence]) -> Abstention:
    f = found[0]
    return Abstention(A3, f"{len(found)} verified claim(s) contradicted by another document",
                      f"The sources disagree. \"{f['claim']}\" is supported by [{f['supported_by']}] but "
                      f"[{f['contradicted_by']}] {f['source_ref'].split(' (')[0]} states: \"{f['window']}\"",
                      route="conflict_check",
                      partial_evidence=partial(evidence, sorted({x['supported_by'] for x in found} |
                                                                {x['contradicted_by'] for x in found})),
                      needed=NEEDED[A3], detail={"conflicts": found})
