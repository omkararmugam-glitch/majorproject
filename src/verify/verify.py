"""Claim-type-aware verification — the project's core contribution.

Number rule (quoted versus computed): a claim may QUOTE a number verbatim from any evidence item,
including DOC, but the pipeline never accepts a COMPUTED one (arithmetic, unit conversion, rounding,
interpolation or other derivation). Exact matching enforces "no computation"; for DOC numbers the
counterfactual-number probe additionally enforces "same subject" — the dangerous class is a real figure
attached to the wrong subject (IRENA's onshore-wind LCOE USD 0.034/kWh stated as solar's).

Routing (one verifier per claim type, not one verifier for everything):

    NUMERICAL    every number must appear in an evidence item, matched EXACTLY (formatting only: the
                 evidence value rounded to the claim's decimals must equal the claim's value).
                   * MODEL / TOOL evidence: exact match is sufficient (deterministic payload).
                   * DATA evidence: exact match AND the recorded query re-executes to the same value.
                   * DOC evidence: exact match in the passage AND NLI entailment of the claim by the
                     window containing the number AND a counterfactual-number probe: the claim is
                     re-scored with every other comparable number of that window substituted in, and
                     the original must score at least as high as each substitute. NLI alone does not
                     bind numbers to subjects (it entailed "solar LCOE USD 0.034/kWh" from a sentence
                     giving wind 0.034 and solar 0.043); the probe exposes such misattribution.
                 A number with no matching evidence item fails.
    MECHANISTIC  local NLI cross-encoder: entailment >= threshold passes; contradiction (>= the VERIFICATION
                 threshold, CFG.VERIFY_CONTRADICTION_THRESHOLD; A6 premise checks use their own, lower one) fails;
                 neutral fails.
    DEFINITIONAL same NLI path.
    PROCEDURAL   same NLI path, supported only by Tier 1-2 documents.
    META         exempt (a statement about the evidence, not the world).
    unroutable   fails.

Non-numerical claims are checked against DOC evidence; a claim citing only MODEL / DATA evidence (e.g.
"the input is outside the validity domain") is checked by NLI against that evidence's statement.

Each verdict returns the SUPPORTING evidence id, its score and the premise window — not just a
scalar — because the system must display citations. ``cited_supports`` records whether the evidence
the draft itself cited is what supports the claim (citation correctness).
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from typing import Optional

import numpy as np

from src.config import CFG
from src.evidence import NUMBER_RE, Evidence, EvidenceType
from src.verify.extract_claims import Claim

SUPPORTED, UNSUPPORTED, CONTRADICTED, EXEMPT = "SUPPORTED", "UNSUPPORTED", "CONTRADICTED", "EXEMPT"
_SENT = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9(•\-])")
_TOK = re.compile(r"[a-z0-9]+")
_DEGENERATE_RANGE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*%?\s*(?:to|–)\s*[-−]?\1(?!\.?\d)")


@dataclass
class Verdict:
    claim_id: str
    claim: str
    type: str
    verdict: str
    evidence_id: Optional[str] = None
    score: float = 0.0
    method: str = ""
    cited_supports: Optional[bool] = None
    premise: str = ""
    detail: str = ""
    nli: dict = field(default_factory=dict)
    support_ids: list = field(default_factory=list)    # >1 id when a claim is supported JOINTLY by several passages
    strength: str = ""                                  # interval verifier only: NOT_REFUTED | REFUTED | A7_NO_VALID_INTERVAL

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- NLI
@lru_cache(maxsize=1)
def _nli():
    from sentence_transformers import CrossEncoder
    ce = CrossEncoder(CFG.NLI_MODEL, device="cpu", max_length=512)
    id2label = {int(k): v.lower() for k, v in ce.model.config.id2label.items()}
    return ce, id2label


def nli_scores(pairs: list[tuple[str, str]]) -> list[dict]:
    """[(premise, hypothesis)] -> [{"entailment", "contradiction", "neutral"} probabilities]."""
    if not pairs:
        return []
    import torch
    ce, id2label = _nli()
    logits = np.asarray(ce.predict(pairs, batch_size=32, show_progress_bar=False, activation_fn=torch.nn.Identity()))
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    return [{id2label[j]: float(p[j]) for j in range(p.shape[0])} for p in probs]


def windows(text: str, claim: str, k: int = 4, size: int = CFG.NLI_WINDOW_SENTENCES, must: Optional[list[str]] = None
            ) -> list[str]:
    """Sentence windows of a passage most lexically related to the claim (bounded NLI cost): the ``k`` best
    windows of EACH length 1..``size`` sentences. ``must``: only windows containing one of these strings
    (numbers) are kept.

    Why every length (measured on dev, Phase 6 run of 2026-11-22): the NLI model entailed a claim copied
    verbatim from one sentence at 0.99 when given that sentence alone, but returned NEUTRAL 1.00 when the
    same sentence sat inside a 3-sentence window with other figures (T1-05, T1-06: verbatim claims rejected).
    Longer windows are still needed for claims that span sentences."""
    sents = [s.strip() for s in _SENT.split(text) if s.strip()] or [text]
    ct = set(_TOK.findall(claim.lower()))
    out: list[str] = []
    for n in range(1, max(1, size) + 1):
        wins = [" ".join(sents[i:i + n]) for i in range(0, max(1, len(sents) - n + 1))]
        if must:
            wins = [w for w in wins if any(m in w for m in must)] or wins
        for w in sorted(wins, key=lambda w: -len(ct & set(_TOK.findall(w.lower()))))[:k]:
            if w not in out:
                out.append(w)
    return out


# --------------------------------------------------------------------------- numbers
def _parse(n: str) -> Optional[float]:
    n = n.replace("−", "-").replace("–", "-").strip()
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+", n):          # thousands separator
        n = n.replace(",", "")
    else:
        n = n.replace(",", ".")
    try:
        return float(n)
    except ValueError:
        return None


def _decimals(n: str) -> int:
    n = n.replace(",", ".") if not re.fullmatch(r"-?\d{1,3}(,\d{3})+", n) else n.replace(",", "")
    return len(n.split(".")[1]) if "." in n else 0


def number_matches(claim_num: str, evidence_nums: list[str]) -> bool:
    """Exact up to formatting: the evidence value rounded to the claim's decimals equals the claim's value.

    Magnitudes are compared: "falls by 0.47 %/°C" and "-0.47 %/°C" state the same figure; the direction
    is carried by the words, which the NLI step checks for DOC numbers.
    """
    c = _parse(claim_num)
    if c is None:
        return False
    d = _decimals(claim_num)
    for e in evidence_nums:
        v = _parse(e)
        if v is not None and round(abs(v), d) == round(abs(c), d):
            return True
    return False


# --------------------------------------------------------------------------- routing
def _swap_variants(claim: str, claim_nums: list[str], window: str) -> list[str]:
    """Claim variants with each claim number replaced by another comparable number from the window."""
    out = []
    win_nums = {n for n in NUMBER_RE.findall(window)}
    for cn in claim_nums:
        base = cn.lstrip("-")
        dec = _decimals(base)
        for wn in win_nums:
            w = wn.lstrip("-").replace("−", "").replace("–", "")
            if w == base or _parse(w) is None or _parse(base) is None:
                continue
            same_format = _decimals(w) == dec and (abs(_parse(w)) < 1) == (abs(_parse(base)) < 1)
            if same_format and re.search(rf"(?<![\d.]){re.escape(base)}(?![\d])", claim):
                variant = re.sub(rf"(?<![\d.]){re.escape(base)}(?![\d])", w, claim, count=1)
                if _DEGENERATE_RANGE.search(variant) and not _DEGENERATE_RANGE.search(claim):
                    continue            # "-0.3 to -0.5" -> "-0.5 to -0.5" is no competing reading of the passage
                out.append(variant)
    return sorted(set(out))


def number_binding(claim: str, claim_nums: list[str], window: str, entail: float) -> tuple[bool, dict]:
    """Counterfactual probe: the claim as written must be entailed at least as strongly as any swap."""
    variants = _swap_variants(claim, claim_nums, window)
    if not variants:
        return True, {"variants": 0}
    sc = [s.get("entailment", 0) for s in nli_scores([(window, v) for v in variants])]
    best = max(sc)
    return entail >= best, {"variants": len(variants), "best_variant": variants[int(np.argmax(sc))],
                            "best_variant_entailment": best, "original_entailment": entail}


def _order(evidence: list[Evidence], cited: list[str]) -> list[Evidence]:
    return sorted(evidence, key=lambda e: (e.evidence_id not in cited, e.evidence_id))


# --------------------------------------------------------------------------- model-attribution claims
_ONE_THERMAL = re.compile(r"\b(air|ambient|module|cell) temperatures?\b", re.I)
_JOINT_THERMAL = re.compile(r"\b(combined|jointly|together)\b|\bmodule and (air|ambient)\b|\b(air|ambient) and module\b", re.I)
_EFFECT = re.compile(r"\b(lower(ed|s|ing)|reduc\w+|rais\w+|increas\w+|decreas\w+|account\w*|contribut\w+|attribut\w+|"
                     r"responsible|cut(s|ting)?|add(ed|s)|subtract\w*)\b", re.I)


def attribution_error(c: Claim, e: Evidence) -> str:
    """Why a claim misreports this MODEL evidence's attribution ('' = it does not).

    An exact magnitude match cannot protect an attribution: before this check "air temperature lowered it by
    9.3 W", the same with the sign flipped, and "wind lowered it by 79.0 W" were all SUPPORTED.
      1. a single thermal input must not be named as a model effect: the two are only reported jointly
         (a mechanism sentence citing a document is a claim about physics, not about the attribution);
      2. a quoted attribution value must be entailed, input and direction, by the attribution sentence.
    """
    attr = e.raw.get("attribution")
    if e.type is not EvidenceType.MODEL or not attr:
        return ""
    r = e.raw
    other = [x for x in (r.get("predicted_pmax"), r.get("expected_mae"), *(r.get("prediction_interval") or []))
             if x is not None]
    # a value that also is the prediction, its error or a bound is ambiguous and not treated as an attribution quote
    values = [f"{abs(v):.1f}" for v in attr["attributions"].values() if all(abs(abs(v) - abs(x)) > 0.05 for x in other)]
    quoted = any(re.search(rf"(?<![\d.]){re.escape(v)}\s*W\b", c.text) for v in values)
    single = _ONE_THERMAL.search(c.text) and _EFFECT.search(c.text) and not _JOINT_THERMAL.search(c.text)
    if single and (quoted or not any(i.startswith("D") for i in c.cited)):
        return "names one thermal input: module and air temperature are attributed only jointly"
    if quoted:
        from src.attribution import attribution_sentence
        premise = attribution_sentence(e.content)
        if not premise or nli_scores([(premise, c.text)])[0].get("entailment", 0) < CFG.NLI_ENTAIL_MIN:
            return "quotes an attribution value with a different input or direction"
    return ""


# --------------------------------------------------------------------------- multi-document claims
def _cited_docs(c: Claim, evidence: list[Evidence]) -> list[Evidence]:
    by_id = {e.evidence_id: e for e in evidence}
    return [by_id[i] for i in dict.fromkeys(c.cited) if i in by_id and by_id[i].type is EvidenceType.DOC]


def joint_premise(c: Claim, docs: list[Evidence], must: Optional[list[str]] = None) -> str:
    """THE premise of a claim that cites several passages: the most related SENTENCE of each cited passage (one
    holding the claim's number, where the passage has it), concatenated in citation order.

    One premise, deliberately. Measured on 4 true and 10 hand-written false multi-document dev claims (2026-11-22):
      * whole passages concatenated         0/4 true recovered, 0/10 false accepted (truncation + long-premise effect)
      * max over 9 window combinations      4/4 true recovered, 3/10 false accepted (the model gave entailment 0.97
                                            and contradiction 1.00 for one false claim on different combinations)
      * one sentence per passage (this)     3/4 true recovered, 0/10 false accepted
    The rule was chosen on those same 14 cases, so these figures are not an independent estimate."""
    parts = []
    for e in docs:
        m = [n for n in (must or []) if n in e.content] or None
        parts.append(windows(e.content, c.text, k=1, size=1, must=m)[0])
    return " ".join(parts)


def _verify_joint(c: Claim, docs: list[Evidence], numbers: Optional[list[str]] = None) -> Verdict:
    """Verdict of a multi-document claim against the JOINT premise of its cited passages. Contradiction is
    taken only from the joint premise: a single passage cannot contradict a claim that combines sources
    (observed on dev: T7-03, a D2 + D3 claim scored contradicted by D3 alone)."""
    ids = [e.evidence_id for e in docs]
    method = "joint_nli" if numbers is None else "numeric_exact+joint_nli+swap_probe"
    if numbers is not None:
        union = [n for e in docs for n in e.numbers()]
        if not all(number_matches(n, union) for n in numbers):
            return Verdict(c.claim_id, c.text, c.type, UNSUPPORTED, ids[0], 0.0, method, False, "",
                           f"the cited passages together do not contain all of {numbers}", support_ids=ids)
    prem = joint_premise(c, docs, must=[n.lstrip("-") for n in numbers] if numbers else None)
    s = nli_scores([(prem, c.text)])[0]
    ent, con = s.get("entailment", 0), s.get("contradiction", 0)
    if ent >= CFG.NLI_ENTAIL_MIN:
        if numbers:
            bound, probe = number_binding(c.text, numbers, prem, ent)
            if not bound:
                return Verdict(c.claim_id, c.text, c.type, UNSUPPORTED, ids[0], ent, method, True, prem,
                               f"misattributed number: '{probe['best_variant']}' is entailed more strongly",
                               {**s, **probe}, support_ids=ids)
        return Verdict(c.claim_id, c.text, c.type, SUPPORTED, ids[0], ent, method, True, prem,
                       f"entailed jointly by {'+'.join(ids)}", s, support_ids=ids)
    if con >= CFG.VERIFY_CONTRADICTION_THRESHOLD:
        return Verdict(c.claim_id, c.text, c.type, CONTRADICTED, ids[0], con, method, True, prem,
                       f"contradicted by the joint premise of {'+'.join(ids)}", s, support_ids=ids)
    return Verdict(c.claim_id, c.text, c.type, UNSUPPORTED, ids[0], ent, method, False, prem,
                   f"neutral: the joint premise of {'+'.join(ids)} does not entail the claim", s, support_ids=ids)


def _verify_numerical(c: Claim, evidence: list[Evidence]) -> Verdict:
    v = Verdict(c.claim_id, c.text, c.type, UNSUPPORTED, method="numeric_exact")
    for e in _order(evidence, c.cited):
        nums = e.numbers()
        if not all(number_matches(n, nums) for n in c.numbers):
            continue
        if e.type in (EvidenceType.MODEL, EvidenceType.TOOL):
            err = attribution_error(c, e)
            if err:
                return Verdict(c.claim_id, c.text, c.type, UNSUPPORTED, e.evidence_id, 0.0, "numeric_exact+attribution",
                               e.evidence_id in c.cited, e.content[:600], err)
            return Verdict(c.claim_id, c.text, c.type, SUPPORTED, e.evidence_id, 1.0, "numeric_exact",
                           e.evidence_id in c.cited, e.content[:400], f"all numbers {c.numbers} match {e.type.value} payload")
        if e.type is EvidenceType.DATA:
            from src.data_query import verify_by_reexecution
            ok = verify_by_reexecution(e.raw)
            return Verdict(c.claim_id, c.text, c.type, SUPPORTED if ok else UNSUPPORTED, e.evidence_id, 1.0 if ok else 0.0,
                           "numeric_exact+reexecution", e.evidence_id in c.cited, e.content[:400],
                           "query re-executed to the same value" if ok else "re-execution gave a different value")
        # DOC: number present -> the statement must also be entailed by the window holding it
        wins = windows(e.content, c.text, must=[n.lstrip("-") for n in c.numbers])
        scores = nli_scores([(w, c.text) for w in wins])
        if not scores:
            continue
        best = int(np.argmax([s.get("entailment", 0) for s in scores]))
        s = scores[best]
        if s.get("entailment", 0) >= CFG.NLI_ENTAIL_MIN:
            bound, probe = number_binding(c.text, c.numbers, wins[best], s["entailment"])
            if bound:
                return Verdict(c.claim_id, c.text, c.type, SUPPORTED, e.evidence_id, s["entailment"],
                               "numeric_exact+nli+swap_probe", e.evidence_id in c.cited, wins[best],
                               "number found, statement entailed, and the number binds to it", {**s, **probe})
            v = Verdict(c.claim_id, c.text, c.type, UNSUPPORTED, e.evidence_id, s["entailment"],
                        "numeric_exact+nli+swap_probe", e.evidence_id in c.cited, wins[best],
                        f"misattributed number: '{probe['best_variant']}' is entailed more strongly", {**s, **probe})
            continue
        worst = max(scores, key=lambda x: x.get("contradiction", 0))
        if worst.get("contradiction", 0) >= CFG.VERIFY_CONTRADICTION_THRESHOLD and v.verdict != CONTRADICTED:
            v = Verdict(c.claim_id, c.text, c.type, CONTRADICTED, e.evidence_id, worst["contradiction"], "numeric_exact+nli",
                        e.evidence_id in c.cited, wins[scores.index(worst)],
                        "number found but the passage contradicts the statement (wrong attribution?)", worst)
    cited_docs = _cited_docs(c, evidence)
    if len(cited_docs) >= 2:
        # a claim combining several cited passages: judged on their JOINT premise (replaces single-passage verdicts)
        jv = _verify_joint(c, cited_docs, numbers=c.numbers)
        if v.verdict == CONTRADICTED and jv.verdict != CONTRADICTED:
            jv.detail += f"; single-passage contradiction by {v.evidence_id} ignored (the claim combines sources)"
        return jv
    if v.verdict == UNSUPPORTED and not v.detail:
        v.detail = f"no evidence item contains all of {c.numbers} with an entailed statement"
    return v


def _verify_nli(c: Claim, evidence: list[Evidence]) -> Verdict:
    docs = [e for e in evidence if e.type is EvidenceType.DOC]
    if c.type == "PROCEDURAL":
        docs = [e for e in docs if e.tier is not None and e.tier <= CFG.PROCEDURAL_MAX_TIER]
    pool = docs
    if not pool or (c.cited and not any(e.evidence_id in c.cited for e in docs)):
        pool = pool + [e for e in evidence if e.type is not EvidenceType.DOC and e.evidence_id in c.cited]
    pairs, owners = [], []
    for e in _order(pool, c.cited):
        for w in windows(e.content, c.text):
            pairs.append((w, c.text))
            owners.append(e)
    scores = nli_scores(pairs)
    if not scores:
        return Verdict(c.claim_id, c.text, c.type, UNSUPPORTED, method="nli", detail="no eligible evidence")
    ent = [s.get("entailment", 0) for s in scores]
    i = int(np.argmax(ent))
    # prefer a cited supporter when one clears the threshold
    cited_ok = [j for j, o in enumerate(owners) if o.evidence_id in c.cited and ent[j] >= CFG.NLI_ENTAIL_MIN]
    if cited_ok:
        i = max(cited_ok, key=lambda j: ent[j])
    if ent[i] >= CFG.NLI_ENTAIL_MIN:
        o = owners[i]
        err = attribution_error(c, o)
        if err:
            return Verdict(c.claim_id, c.text, c.type, UNSUPPORTED, o.evidence_id, 0.0, "nli+attribution",
                           o.evidence_id in c.cited, pairs[i][0], err, scores[i])
        return Verdict(c.claim_id, c.text, c.type, SUPPORTED, o.evidence_id, ent[i], "nli", o.evidence_id in c.cited,
                       pairs[i][0], "entailed", scores[i])
    cited_docs = [e for e in _cited_docs(c, evidence) if e in docs]
    if len(cited_docs) >= 2:
        # no single window entails it and it cites several passages: the joint premise decides, including
        # whether it is contradicted (a single passage cannot contradict a claim that combines sources)
        return _verify_joint(c, cited_docs)
    con = [s.get("contradiction", 0) for s in scores]
    j = int(np.argmax(con))
    if con[j] >= CFG.VERIFY_CONTRADICTION_THRESHOLD:
        o = owners[j]
        return Verdict(c.claim_id, c.text, c.type, CONTRADICTED, o.evidence_id, con[j], "nli", o.evidence_id in c.cited,
                       pairs[j][0], "contradicted by evidence", scores[j])
    o = owners[i]
    return Verdict(c.claim_id, c.text, c.type, UNSUPPORTED, o.evidence_id, ent[i], "nli", False, pairs[i][0],
                   "neutral: best window does not entail the claim", scores[i])


REFUTED_BY_LEDGER = "REFUTED"            # strength of a NO_EXPLANATION clause that a supported cause contradicts


def _causal_supported(v: Verdict) -> bool:
    """A causal claim counts as SUPPORTED when it was verified, or NOT_REFUTED by the interval verifier."""
    return v.verdict == SUPPORTED or v.strength == "NOT_REFUTED"


def apply_no_explanation(claims: list[Claim], verdicts: list[Verdict], evidence: list[Evidence]) -> list[Verdict]:
    """Verify every NO_EXPLANATION claim against THIS answer's ledger (deterministic: no LLM, no retrieval).

    The clause asserts that the evidence does not identify why the observed outcome happened. It is
      * SUPPORTED iff no causal-attribution claim in the ledger was verified (none at all is the honest case);
      * CONTRADICTED with strength REFUTED iff any causal claim was SUPPORTED or NOT_REFUTED: the answer would
        say "nothing explains it" beside a cause it verified, so the sentence is false and says so.
    Every causal claim considered, with its verdict, is recorded in ``nli["considered_causal_claims"]``, so the
    verdict is auditable rather than asserted. A clause carrying numbers must also pass the numeric check."""
    from src.verify.extract_claims import is_causal_attribution
    causal = [(c, v) for c, v in zip(claims, verdicts)
              if c.type != "NO_EXPLANATION" and is_causal_attribution(c.text)]
    considered = [{"claim_id": c.claim_id, "claim": c.text, "verdict": v.verdict, "strength": v.strength,
                   "evidence_id": v.evidence_id, "method": v.method, "supported": _causal_supported(v)}
                  for c, v in causal]
    supported = [x for x in considered if x["supported"]]
    out = []
    for c, v in zip(claims, verdicts):
        if c.type != "NO_EXPLANATION":
            out.append(v)
            continue
        record = {"rule": "SUPPORTED iff no causal claim in this answer's ledger is SUPPORTED or NOT_REFUTED",
                  "considered_causal_claims": considered}
        if supported:
            ids = [x["claim_id"] for x in supported]
            out.append(Verdict(c.claim_id, c.text, c.type, CONTRADICTED, supported[0]["evidence_id"], 1.0,
                               "no_explanation_ledger", False, "",
                               f"refuted: the ledger verifies a cause ({', '.join(ids)})", record,
                               [x["evidence_id"] for x in supported if x["evidence_id"]], strength=REFUTED_BY_LEDGER))
            continue
        if c.numbers:                                    # "...the 6.3 % shortfall has no identified cause"
            nv = _verify_numerical(c, evidence)
            if nv.verdict != SUPPORTED:
                out.append(Verdict(c.claim_id, c.text, c.type, UNSUPPORTED, nv.evidence_id, 0.0,
                                   "no_explanation_ledger+numeric_exact", nv.cited_supports, "",
                                   f"no cause is verified, but its number is not: {nv.detail}", record))
                continue
        why = (f"no causal claim among {len(considered)} considered is supported" if considered
               else "the ledger holds no causal claim")
        out.append(Verdict(c.claim_id, c.text, c.type, SUPPORTED, None, 1.0, "no_explanation_ledger", None, "",
                           why, record))
    return out


def verify_claim(c: Claim, evidence: list[Evidence]) -> Verdict:
    if c.type == "NO_EXPLANATION":                       # needs the whole ledger: settled by apply_no_explanation
        return Verdict(c.claim_id, c.text, c.type, UNSUPPORTED, method="no_explanation_pending",
                       detail="verified against the answer's ledger (apply_no_explanation), not alone")
    if c.type == "META":
        return Verdict(c.claim_id, c.text, c.type, EXEMPT, method="meta", detail="statement about evidence coverage")
    if c.type == "NUMERICAL":
        if not c.numbers:
            return _verify_nli(Claim(c.claim_id, c.text, c.cited, "MECHANISTIC"), evidence)
        return _verify_numerical(c, evidence)
    if c.type in ("MECHANISTIC", "DEFINITIONAL", "PROCEDURAL"):
        return _verify_nli(c, evidence)
    return Verdict(c.claim_id, c.text, c.type, UNSUPPORTED, method="unroutable", detail=f"unknown claim type {c.type!r}")


def verify_all(claims: list[Claim], evidence: list[Evidence]) -> list[Verdict]:
    return apply_no_explanation(claims, [verify_claim(c, evidence) for c in claims], evidence)


def verify_uniform(claims: list[Claim], evidence: list[Evidence]) -> list[Verdict]:
    """ABLATION "minus claim-type routing": one NLI verifier for every claim, every evidence item as a passage
    (no exact number match, re-execution, swap probe, attribution check or tier rule). META stays exempt: it is
    not a claim about the world."""
    as_passages = [replace(e, type=EvidenceType.DOC) for e in evidence]
    return [verify_claim(c, evidence) if c.type == "META"
            else _verify_nli(replace(c, type="MECHANISTIC"), as_passages) for c in claims]


def verify_off(claims: list[Claim], evidence: list[Evidence]) -> list[Verdict]:
    """ABLATION "minus verification": every claim is accepted as drafted."""
    return [verify_claim(c, evidence) if c.type == "META"
            else Verdict(c.claim_id, c.text, c.type, SUPPORTED, c.cited[0] if c.cited else None, 1.0, "disabled", True)
            for c in claims]


def verify_interval(claims: list[Claim], evidence: list[Evidence]) -> list[Verdict]:
    """Prediction v2 (branch only): ``typed`` plus interval-grounded verification of WORLD claims about a model
    output (src.verify.interval). Restatements and every other claim take the ``typed`` path unchanged."""
    from src.verify.interval import verify_interval_all
    return verify_interval_all(claims, evidence)


VERIFIERS = {"typed": verify_all, "uniform": verify_uniform, "off": verify_off, "interval": verify_interval}
