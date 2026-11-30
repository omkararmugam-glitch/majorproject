"""Claim extraction and LOCAL claim typing (no API call).

One claim per draft sentence (sentences are already short and carry their own evidence ids). Each
claim is typed by deterministic rules, applied in this order:

    NUMERICAL    the sentence contains a number not echoed from the question (digit override, first)
    META         a statement about the evidence set's COVERAGE only ("the retrieved evidence does not address
                 X") — it asserts nothing about the world, so it is exempt from verification (an addition to
                 the four specified types: without it every abstention sentence would be "unroutable" and
                 removed). Strict boundary (``is_meta``): a coverage negation, no numbers, no continuation
                 clause ("..., but output is low") and no AFFIRMATIVE evidential verb ("the evidence
                 suggests/shows ..."; a negated one such as "does not state" is a coverage statement).
                 "The evidence suggests output is low" is a claim about the world and is verified.
    PROCEDURAL   recommends an action (modal / recommendation verbs, or an imperative opening)
    MECHANISTIC  asserts a causal or physical relationship (causal verbs and connectives, co-variation)
    DEFINITIONAL states what something is (copula / definition patterns); also the default.
    NO_EXPLANATION asserts that the evidence does NOT identify why an observed outcome happened ("... and the
                 available evidence does not identify why"). Checked first: it would otherwise be typed META and
                 exempted, or ride on a NUMERICAL sentence unchecked. It is a claim about the ABSENCE of a supported
                 cause, so it is verified against this answer's own ledger (src.verify.verify.apply_no_explanation):
                 SUPPORTED iff no causal-attribution claim in the ledger was verified; REFUTED otherwise. A compound
                 sentence is split: the clause is NO_EXPLANATION, the rest is typed by the rules below.

Causal attribution (``is_causal_attribution``) is a rule-based property of a claim, like the types: it asserts that
something caused / explains / accounts for / is responsible for the OBSERVED outcome (a shortfall, a drop, this
window's output). A general mechanism ("soiling reduces output") is not an attribution about the window.

Typing was moved off the LLM to stay inside the free-tier request quota (each LLM typing call was one
of 20 daily requests). For verification only three distinctions change the route — NUMERICAL (exact
match), META (exempt) and PROCEDURAL (Tier 1-2 support only); MECHANISTIC and DEFINITIONAL take the
same NLI path, so confusing those two does not change a verdict.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from src.evidence import NUMBER_RE

TYPES = ("NUMERICAL", "MECHANISTIC", "DEFINITIONAL", "PROCEDURAL", "META", "NO_EXPLANATION")

_NO_EXPL = re.compile(
    # the EVIDENCE as subject, negated, with the why / cause / reason as object, whatever the verb ("the evidence does
    # not identify / explain / cover / address / say / contain why ..."): the claim is that no explanation is
    # available, not that a topic is uncovered ("does not address warranties" stays META) and not a negated cause
    # about the world ("temperature is not the reason modules degrade" is MECHANISTIC)
    r"\b(?:evidence|data|records?|documents?|sources?|passages?|information|knowledge base|archive)\b[^.;]{0,40}?"
    r"\b(?:(?:does|do|did|can|could) not|doesn't|don't|didn't|cannot|can't)\b"
    r"[^.;]{0,60}?\b(?:why\b|what (?:caused|explains|drove)|(?:the|a|any|an|its|their) "
    r"(?:[a-z-]+ ){0,2}(?:cause|causes|reason|reasons|explanation)\b)"     # "a specific cause", "any clear reason"
    r"|\bno (?:supported |identified |known |clear |recorded )?(?:cause|explanation|reason)s? "
    r"(?:is|was|were|has been|have been|could be|can be) (?:found|identified|established|supported|given|recorded)"
    r"|\b(?:cause|reason) (?:is|was|remains) (?:unknown|unexplained|unidentified|not identified)"
    r"|\bnothing in the (?:evidence|data|records?) (?:explains|identifies|accounts for)"
    r"|\b(?:remains|is|was) unexplained\b", re.I)
_NO_EXPL_SPLIT = re.compile(r"^(?P<head>.{8,}?)(?:,\s*|\s*;\s*|\s+)(?:and|but|while|yet)\s+(?P<clause>.+)$", re.I)
_CAUSE_LINK = re.compile(
    r"\b(because|due to|caused|causing|cause of|the cause|explain(s|ed)?|accounts? for|accounted for|"
    r"responsible for|attributable to|attributed to|the result of|result(ed)? from|owing to|led to|reason for)\b", re.I)
_NEGATED_CAUSE = re.compile(r"\b(not|no|never|neither|nor)\b[^.]{0,30}\b(because|due to|caused|explain|account|"
                            r"responsible|attribut|result|led to|reason)", re.I)
_OBSERVED = re.compile(
    r"\b(shortfall|deficit|residual|underperform\w*|(output|power|generation|production|yield|energy)\s+"
    r"(was|were|fell|dropped|declined|decreased|went down|stayed|remained)|fell|dropped|declined|was \S+ ?%? below|"
    r"below (the )?(forecast|expectation|expected)|lower than (expected|forecast)|this (week|window|period|day|month)|"
    r"during (the|this))\b", re.I)


def is_no_explanation(text: str) -> bool:
    return bool(_NO_EXPL.search(text))


def is_causal_attribution(text: str) -> bool:
    """A claim that something caused / explains / accounts for the OBSERVED outcome (rule-based, like the types).
    Not: a no-explanation statement, a negated cause, or a general mechanism with no observed outcome."""
    if is_no_explanation(text) or _NEGATED_CAUSE.search(text):
        return False
    return bool(_CAUSE_LINK.search(text) and _OBSERVED.search(text))


def split_no_explanation(text: str) -> Optional[tuple[str, str]]:
    """'Output was 6.3 % below expectation and the evidence does not identify why.' -> (claim, clause)."""
    m = _NO_EXPL_SPLIT.match(text.strip())
    if not m or not is_no_explanation(m.group("clause")) or is_no_explanation(m.group("head")):
        return None
    head = m.group("head").strip().rstrip(",;") + "."
    clause = m.group("clause").strip()
    return head, clause[0].upper() + clause[1:]

_META = re.compile(r"\b((provided|retrieved|available|supplied|cited) )?(evidence|documents?|passages?|sources?|"
                   r"knowledge base|context)( provided| retrieved| supplied)?\b.{0,60}"
                   r"\b(does not|do not|doesn't|don't|cannot|can't|no information|not (cover|contain|include|address))", re.I)
# "the premise that X is not supported / is contradicted by the evidence" is also a statement about the evidence;
# a rejection is only accepted as A6 when a separate SUPPORTED sentence says what the evidence states
_META_NOT_SUPPORTED = re.compile(r"\b(is|are) (not (supported|backed|confirmed|established)|contradicted) by the "
                                 r"((retrieved|provided|available|supplied) )?(evidence|documents?|sources?|passages?|"
                                 r"knowledge base)\b", re.I)
_WORLD_CONTINUATION = re.compile(r"\b(but|however|although|whereas|while|though)\b|;|:", re.I)
# affirmative evidential verb = a claim about the world in disguise; "does not state" is NOT affirmative
_EVIDENTIAL = re.compile(r"(?<!not )(?<!n't )\b(suggests?|shows?|indicates?|confirms?|demonstrates?|states?|"
                         r"reports?|implies|means|proves?|reveals?|notes?)\b", re.I)
_PROC = re.compile(r"\b(should|recommend(ed|s|ation)?|must|advis(e|ed|able)|it is best|need(s)? to|ought to|"
                   r"is (essential|important|necessary) to|are (essential|important|necessary) to|prefer(ably)?)\b", re.I)
_IMPERATIVE = re.compile(r"^\s*(clean|use|inspect|check|install|avoid|ensure|monitor|replace|measure|calibrate|"
                         r"keep|apply|consider|schedule|verify|wash|tilt|choose|select)\b", re.I)
_MECH = re.compile(r"\b(because|cause[sd]?|causing|due to|lead(s)? to|led to|result(s|ed)? in|reduc(e|es|ed|ing)|"
                   r"increas(e|es|ed|ing)|decreas(e|es|ed|ing)|lower(s|ed|ing)?|rais(e|es|ed|ing)|cool(s|ed|ing)?|"
                   r"heat(s|ed|ing)?|depend(s|ing)? on|affect(s|ed|ing)?|so that|therefore|thus|hence|drives?|"
                   r"driven by|degrad(e|es|ed|ing)|improv(e|es|ed|ing)|boost(s|ed)?|limit(s|ed)?|prevent(s|ed)?|"
                   r"falls? as|rises? as|as .{1,40} (rises|falls|increases|decreases)|the (higher|lower|more|less) .{1,40} the)\b",
                   re.I)
_DEF = re.compile(r"\b(is an?|are an?|is the|are the|refers? to|is defined as|are defined as|is called|means|"
                  r"consists? of|denotes|is classified as|are classified as|is a type of|are types of)\b", re.I)


@dataclass
class Claim:
    claim_id: str
    text: str
    cited: list[str]
    type: str
    numbers: list[str] = field(default_factory=list)       # numbers in the claim NOT echoed from the question
    classified_by: str = "rules"

    @property
    def causal(self) -> bool:
        return is_causal_attribution(self.text)


def claim_numbers(text: str, question: str = "") -> list[str]:
    q = {n.replace("−", "-").replace("–", "-") for n in NUMBER_RE.findall(question)}
    out = []
    for n in NUMBER_RE.findall(text):
        n2 = n.replace("−", "-").replace("–", "-")
        if n2 not in q and n2.lstrip("-") not in q:
            out.append(n2)
    return out


def is_meta(text: str, question: str = "") -> bool:
    """True only for a pure statement about the evidence set's coverage. Numbers echoed from the question
    (e.g. a premise's "30 %") do not disqualify it; any other number does."""
    return (bool(_META.search(text) or _META_NOT_SUPPORTED.search(text)) and not claim_numbers(text, question)
            and not _WORLD_CONTINUATION.search(text) and not _EVIDENTIAL.search(text))


def classify(text: str, question: str = "") -> tuple[str, str]:
    """Local rule-based type and the rule that fired."""
    if is_no_explanation(text):
        return "NO_EXPLANATION", "no_explanation"
    if claim_numbers(text, question):
        return "NUMERICAL", "digit"
    if is_meta(text, question):
        return "META", "meta_coverage"
    if _PROC.search(text) or _IMPERATIVE.search(text):
        return "PROCEDURAL", "procedural"
    if _MECH.search(text):
        return "MECHANISTIC", "causal"
    if _DEF.search(text):
        return "DEFINITIONAL", "definition"
    return "DEFINITIONAL", "default"


# A premise rejection that also says what the evidence states: "The premise that X is not supported, as Y" /
# "... is contradicted by the evidence, which states that Y". Verified whole, the sentence CONTAINS the false
# premise X, so NLI scores it as contradicted and a correct rejection is stripped (observed on dev T7-02 and
# T7-06, Phase 5 run of 2026-11-22). It is split: the rejection clause is META (about the evidence), and Y is
# the claim about the world, verified on its own.
_REJECTION = re.compile(
    r"^(?P<meta>(?:the |this |that )?(?:premise|assumption|claim|idea|notion|statement|suggestion)\b.{0,200}?"
    r"\b(?:is|are) (?:not supported|contradicted|incorrect|false|wrong|not correct|not accurate|unsupported)"
    r"(?: by (?:the )?(?:retrieved |provided |available |supplied )?(?:evidence|documents?|sources?|passages?))?)"
    r"\s*(?:[,;:]\s*|\s+)(?:as|because|since|which (?:states|shows|indicates|says|reports|notes)(?: that)?|"
    r"the evidence (?:states|shows|indicates|says)(?: that)?|instead|rather)\s*,?\s+(?P<rest>.{12,})$", re.I)


def split_rejection(text: str) -> Optional[tuple[str, str]]:
    m = _REJECTION.match(text.strip())
    if not m:
        return None
    rest = m.group("rest").strip()
    meta = m.group("meta").strip().rstrip(",;:") + "."
    return meta[0].upper() + meta[1:], rest[0].upper() + rest[1:]


def extract(draft, question: str = "") -> list[Claim]:
    claims = []
    for s in draft.sentences:
        cited = list(s.get("evidence_ids", []))
        parts = split_rejection(s["text"])
        if parts:
            meta, rest = parts
            claims.append(Claim(claim_id=f"C{len(claims) + 1}", text=meta, cited=[], type="META",
                                classified_by="rules:premise_rejection"))
            texts = [rest]
        else:
            ne = split_no_explanation(s["text"])
            texts = list(ne) if ne else [s["text"]]
        for text in texts:
            t, rule = classify(text, question)
            claims.append(Claim(claim_id=f"C{len(claims) + 1}", text=text, cited=cited, type=t,
                                numbers=claim_numbers(text, question), classified_by=f"rules:{rule}"))
    return claims
