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

Typing was moved off the LLM to stay inside the free-tier request quota (each LLM typing call was one
of 20 daily requests). For verification only three distinctions change the route — NUMERICAL (exact
match), META (exempt) and PROCEDURAL (Tier 1-2 support only); MECHANISTIC and DEFINITIONAL take the
same NLI path, so confusing those two does not change a verdict.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.evidence import NUMBER_RE

TYPES = ("NUMERICAL", "MECHANISTIC", "DEFINITIONAL", "PROCEDURAL", "META")

_META = re.compile(r"\b((provided|retrieved|available|supplied|cited) )?(evidence|documents?|passages?|sources?|"
                   r"knowledge base|context)( provided| retrieved| supplied)?\b.{0,60}"
                   r"\b(does not|do not|doesn't|don't|cannot|can't|no information|not (cover|contain|include|address))", re.I)
# "the premise that X is not supported by the evidence" is also a coverage statement
_META_NOT_SUPPORTED = re.compile(r"\b(is|are) not (supported|backed|confirmed|established) by the "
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


def extract(draft, question: str = "") -> list[Claim]:
    claims = []
    for i, s in enumerate(draft.sentences):
        t, rule = classify(s["text"], question)
        claims.append(Claim(claim_id=f"C{i + 1}", text=s["text"], cited=list(s.get("evidence_ids", [])), type=t,
                            numbers=claim_numbers(s["text"], question), classified_by=f"rules:{rule}"))
    return claims
