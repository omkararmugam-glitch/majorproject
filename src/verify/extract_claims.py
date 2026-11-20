"""Claim extraction and typing from a structured draft.

One claim per draft sentence (sentences are already short and carry their own evidence ids). Each
claim is typed:

    NUMERICAL    contains a quantity, rate or comparison of magnitudes
    MECHANISTIC  asserts a causal or physical relationship
    DEFINITIONAL states what something is
    PROCEDURAL   recommends an action
    META         a statement about the evidence set's COVERAGE only ("the retrieved evidence does not address
                 X") — it asserts nothing about the world, so it is exempt from verification (an addition to
                 the four specified types: without it every abstention sentence would be "unroutable" and
                 removed). Strict boundary, enforced by ``is_meta`` whatever the classifier says: a coverage
                 negation, no numbers, no continuation clause ("..., but output is low") and no affirmative
                 evidential verb. "The evidence suggests output is low" is a claim about the world
                 (MECHANISTIC) and is verified — otherwise META would be an escape hatch.

Classification: an LLM call with a constrained enum schema; then a regex pre-pass overrides it — a
claim containing a digit (other than digits echoed from the question) is NUMERICAL regardless. If the
LLM is unavailable, a keyword fallback classifies, and ``classified_by`` records which was used.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.evidence import NUMBER_RE

TYPES = ("NUMERICAL", "MECHANISTIC", "DEFINITIONAL", "PROCEDURAL", "META")
_META = re.compile(r"\b((provided|retrieved|available|supplied|cited) )?(evidence|documents?|passages?|sources?|"
                   r"knowledge base|context)( provided| retrieved| supplied)?\b.{0,60}"
                   r"\b(does not|do not|doesn't|don't|cannot|can't|no information|not (cover|contain|include|address))", re.I)
_WORLD_CONTINUATION = re.compile(r"\b(but|however|although|whereas|while|though)\b|;|:", re.I)
_EVIDENTIAL = re.compile(r"\b(suggests?|shows?|indicates?|confirms?|demonstrates?|states?|reports?|implies|"
                         r"means|proves?|reveals?)\b", re.I)
_PROC = re.compile(r"\b(should|recommend(ed|s)?|must|advis(e|ed|able)|it is best|need(s)? to|ought)\b", re.I)
_MECH = re.compile(r"\b(because|cause[sd]?|due to|lead(s)? to|result(s|ed)? in|reduce[sd]?|increase[sd]?|lower(s|ed)?|"
                   r"raise[sd]?|cool(s|ed|ing)?|heat(s|ed)?|depend(s)? on|affect(s|ed)?|so that|therefore|drives?)\b", re.I)
_DEF = re.compile(r"\b(is|are|refers to|means|is defined as|is called)\b", re.I)

SCHEMA = {"type": "object", "properties": {"labels": {"type": "array", "items": {
    "type": "object", "properties": {"index": {"type": "integer"}, "type": {"type": "string", "enum": list(TYPES)}},
    "required": ["index", "type"]}}}, "required": ["labels"]}

PROMPT = """Classify each numbered sentence into exactly one type:
NUMERICAL = states a quantity, rate, measurement or a comparison of magnitudes;
MECHANISTIC = asserts a cause-effect or physical relationship;
DEFINITIONAL = states what something is or how it is defined/classified;
PROCEDURAL = recommends or prescribes an action;
META = talks about the evidence/knowledge itself (e.g. "the evidence does not cover X"), not about the world.
Return JSON {"labels": [{"index": i, "type": T}, ...]} with one label per sentence.

SENTENCES:
"""


@dataclass
class Claim:
    claim_id: str
    text: str
    cited: list[str]
    type: str
    numbers: list[str] = field(default_factory=list)       # numbers in the claim NOT echoed from the question
    classified_by: str = "llm"


def claim_numbers(text: str, question: str = "") -> list[str]:
    q = {n.replace("−", "-").replace("–", "-") for n in NUMBER_RE.findall(question)}
    out = []
    for n in NUMBER_RE.findall(text):
        n2 = n.replace("−", "-").replace("–", "-")
        if n2 not in q and n2.lstrip("-") not in q:
            out.append(n2)
    return out


def is_meta(text: str) -> bool:
    """True only for a pure statement about the evidence set's coverage."""
    return (bool(_META.search(text)) and not NUMBER_RE.search(text) and not _WORLD_CONTINUATION.search(text)
            and not _EVIDENTIAL.search(text))


def heuristic_type(text: str, allow_meta: bool = True) -> str:
    if allow_meta and is_meta(text):
        return "META"
    if _PROC.search(text):
        return "PROCEDURAL"
    if _MECH.search(text):
        return "MECHANISTIC"
    if _DEF.search(text):
        return "DEFINITIONAL"
    return "MECHANISTIC"


def extract(draft, question: str = "", use_llm: bool = True) -> list[Claim]:
    sents = draft.sentences
    if not sents:
        return []
    labels: dict[int, str] = {}
    by = "heuristic"
    if use_llm:
        from src.llm import generate
        res = generate(PROMPT + "\n".join(f"{i}. {s['text']}" for i, s in enumerate(sents)), schema=SCHEMA,
                       purpose="claim_classification")
        if res.ok and isinstance(res.data, dict):
            labels = {int(x["index"]): x["type"] for x in res.data.get("labels", []) if x.get("type") in TYPES}
            by = "llm"
    claims = []
    for i, s in enumerate(sents):
        nums = claim_numbers(s["text"], question)
        t = labels.get(i) or heuristic_type(s["text"])
        cb = by if i in labels else "heuristic"
        if t == "META" and not is_meta(s["text"]):
            t, cb = heuristic_type(s["text"], allow_meta=False), cb + "+meta_rejected"
        elif t != "META" and is_meta(s["text"]):
            t, cb = "META", cb + "+meta_rule"
        if nums:                                             # regex pre-pass: digits => NUMERICAL
            if t != "NUMERICAL":
                cb += "+digit_override"
            t = "NUMERICAL"
        claims.append(Claim(claim_id=f"C{i + 1}", text=s["text"], cited=list(s.get("evidence_ids", [])), type=t,
                            numbers=nums, classified_by=cb))
    return claims
