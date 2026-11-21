"""A6 false-premise detection — local, before any answer is written (no API call).

Two steps, both deterministic:

1. ``presuppositions(question)`` extracts the propositions a question takes for granted, by rules:
     * a stated reason clause:  "Since X, why Y?" / "Given that X, ..." / "As X, why ..." /
       "X, so why Y?" / "X; why Y?"                                         -> X
     * the body of a why-question: "Why does S V ...?" -> "S V ..."; "Why is S P?" -> "S is P";
       "Why should S V?" -> "S should V"; also "how come", "explain why", "what explains/causes ...".
   For a why-question body containing a magnitude ("by around 30 %"), the same proposition without the
   magnitude is added as a second hypothesis, so a wrong DIRECTION is not masked by a wrong NUMBER.
   The auxiliary "does" is dropped without re-conjugating the verb ("high wind speed reduce ..."): the
   NLI model is insensitive to that agreement error, and avoiding a parser keeps the step dependency-free.

   Presuppositions led by a bare pronoun ("it is far below ...") are skipped: their subject is not
   recoverable from the clause, so no passage can be checked against them.

2. ``check(question, evidence)`` scores every presupposition (hypothesis) with the local NLI model
   (``CFG.NLI_MODEL``, the same one verification uses) against the ``CFG.A6_TOP_WINDOWS`` windows of the DOC
   evidence most SIMILAR to it (single sentences and sentence pairs, ranked by the retrieval embedding
   model). A presupposition is CONTRADICTED when the strongest contradiction is >= ``CFG.A6_CONTRADICTION_THRESHOLD``
   AND exceeds the strongest entailment among the same windows (a premise one passage supports and
   another contradicts is a conflict, not a false premise). The A6 threshold is deliberately lower than
   the verification one; see the rationale at ``CFG.A6_CONTRADICTION_THRESHOLD``.

   Why similarity-ranked sentences, not lexically chosen 3-sentence windows (measured on the dev split,
   2026-11-22): with 3-sentence windows the NLI model returned contradiction ~1.00 for topically
   UNRELATED passages, flagging the sound premises of T4-03 and T4-09 and "detecting" T7-01 from a
   dust-sedimentation passage. Ranking single sentences by embedding similarity removed those false
   positives while keeping the genuine contradictions. A second retrieval with the presupposition as the
   query was also tried and added no contradicting passage, so it is not used.

   Known limit: NLI detects DIRECT contradictions ("thin film dominates" vs "Si wafers ~95 % of
   production") but not ones needing an inference step ("wind -> convective cooling -> higher
   efficiency" against "wind reduces output"). Those fall through to synthesis, where prompt rule 5
   can still reject the premise; both routes count as A6 and are reported separately.

The result carries the contradicting window and its evidence id, because the A6 response must say what
the evidence actually says, not merely refuse.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Optional

from src.config import CFG
from src.evidence import Evidence, EvidenceType

_REASON = [
    re.compile(r"^\s*(?:since|given that|because|as|now that)\s+(?P<p>[^,;?]{6,}?)\s*,\s*(?:so\s+)?(?:why|how|what)\b", re.I),
    re.compile(r"^\s*(?P<p>[^,;?]{6,}?)\s*(?:,\s*so|;|,\s*then)\s+(?:why|how come)\b", re.I),
]
_WHY = re.compile(r"(?:^|[,;.]\s*|\band\s+|\bexplain\s+)(?:why|how come)\s+(?P<body>[^?]+)", re.I)
_WHAT_CAUSES = re.compile(r"\bwhat\s+(?:explains|causes|is the reason)\s+(?:the fact\s+)?(?:that\s+)?(?P<body>[^?]+)", re.I)
_DO = re.compile(r"^(?:do|does|did)\s+(?P<rest>.+)$", re.I)
_AUX = re.compile(r"^(?P<aux>is|are|was|were|should|must|can|could|would|will|has|have|had)\s+(?P<rest>.+)$", re.I)
# words that start a PREDICATE (so the subject ended just before them)
_PRED_START = re.compile(
    r"^(the|a|an|so|too|very|more|most|less|least|still|always|never|not|often|usually|only|now|being|be|been|"
    r"become|get|have|over|under|in|on|at|by|for|to|from|with|than|proportional|higher|lower|better|worse|"
    r"cheaper|dearer|faster|slower|greater|smaller|larger|bigger|cleaned|used|considered|required|needed|"
    r"\w+(ed|en|al|ive|ent|ant|ous|able|ible|ful|less|est|ier|ic|ing)|\w{3,}er)$", re.I)
# a stated proportion ("by around 30 %", "about 5 % of"): stripped for the direction-only hypothesis
_MAGNITUDE = re.compile(r"\s*\b(?:by\s+)?(?:about|around|roughly|approximately|nearly|almost|over|up to|some)?\s*"
                        r"[-−–]?\d+(?:[.,]\d+)?\s*(?:%|per ?cent\b|percent\b)(?:\s+of\b)?", re.I)
_PRONOUN_ONLY = re.compile(r"^(it|this|that|they|these|those)\b", re.I)


def _sentence(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip(" ,;.?")
    return (s[:1].upper() + s[1:] + ".") if s else ""


def _invert(body: str) -> Optional[str]:
    """'does S V' -> 'S V'; 'is S P' -> 'S is P'. None when the subject boundary cannot be found."""
    body = body.strip()
    m = _DO.match(body)
    if m:
        return m.group("rest")
    m = _AUX.match(body)
    if not m:
        return body                       # already declarative ("why output falls ...")
    aux, words = m.group("aux"), m.group("rest").split()
    for k in range(1, min(len(words), 8)):
        if _PRED_START.match(words[k].strip(",;")):
            return " ".join(words[:k] + [aux] + words[k:])
    return None


def presuppositions(question: str) -> list[str]:
    q = question.strip()
    out: list[str] = []
    for rx in _REASON:
        m = rx.search(q)
        if m:
            out.append(_sentence(m.group("p")))
    for rx in (_WHY, _WHAT_CAUSES):
        for m in rx.finditer(q):
            body = re.split(r"\s+(?:and|but)\s+(?:explain|predict|forecast|what|how)\b", m.group("body"), flags=re.I)[0]
            prop = _invert(body)
            if not prop:
                continue
            out.append(_sentence(prop))
            stripped = _MAGNITUDE.sub("", prop)
            if stripped != prop and len(stripped.split()) >= 3:
                out.append(_sentence(stripped))
    seen, uniq = set(), []
    for p in out:
        if p and p.lower() not in seen:
            seen.add(p.lower())
            uniq.append(p)
    return uniq


@dataclass
class PremiseCheck:
    hypothesis: str
    contradiction: float = 0.0            # strongest contradiction among the top windows
    entailment: float = 0.0               # strongest entailment among the same windows
    evidence_id: Optional[str] = None     # the window with the strongest contradiction (ties: most similar)
    window: str = ""
    source_ref: str = ""
    contradicted: bool = False
    windows: list[dict] = field(default_factory=list)   # every scored window: evidence_id, sim, contradiction, entailment, text


@dataclass
class PremiseResult:
    presuppositions: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)     # pronoun-led: not checkable
    checks: list[PremiseCheck] = field(default_factory=list)
    threshold: float = CFG.A6_CONTRADICTION_THRESHOLD

    @property
    def contradicted(self) -> Optional[PremiseCheck]:
        # ties (NLI saturates near 1.00) go to the EARLIER presupposition: a stated reason clause ("Since X, ...")
        # is listed first and is the premise the question asserts; the why-body is the thing to be explained
        hits = [(i, c) for i, c in enumerate(self.checks) if c.contradicted]
        return max(hits, key=lambda ic: (round(ic[1].contradiction, 2), -ic[0]))[1] if hits else None

    @property
    def max_contradiction(self) -> float:
        return max((c.contradiction for c in self.checks), default=0.0)

    def contradicting_windows(self, n: int = 2) -> list[dict]:
        """Up to ``n`` contradicting windows from DISTINCT evidence items, strongest first (for the A6 response)."""
        c = self.contradicted
        if c is None:
            return []
        out, seen = [], set()
        for w in sorted(c.windows, key=lambda w: (-w["contradiction"], -w["sim"])):
            if w["contradiction"] >= self.threshold and w["contradiction"] > c.entailment and w["evidence_id"] not in seen:
                seen.add(w["evidence_id"])
                out.append(w)
            if len(out) == n:
                break
        return out

    def to_dict(self) -> dict:
        return {"presuppositions": self.presuppositions, "skipped": self.skipped, "threshold": self.threshold,
                "checks": [asdict(c) for c in self.checks], "max_contradiction": self.max_contradiction,
                "contradicted": None if self.contradicted is None else self.contradicted.hypothesis}


def sentence_windows(text: str) -> list[str]:
    from src.verify.verify import _SENT
    s = [x.strip() for x in _SENT.split(text) if x.strip()]
    out = []
    for i in range(len(s)):
        out.append(s[i])
        if i + 1 < len(s):
            out.append(s[i] + " " + s[i + 1])
    return out


@dataclass
class WindowPool:
    """Sentence windows of DOC evidence with their embeddings (built once per question)."""
    texts: list[str]
    owners: list[Evidence]
    emb: object = None

    @classmethod
    def build(cls, evidence: list[Evidence]) -> "WindowPool":
        texts, owners = [], []
        for e in evidence:
            if e.type is EvidenceType.DOC:
                for w in sentence_windows(e.content):
                    texts.append(w)
                    owners.append(e)
        emb = None
        if texts:
            from src.rag.embed import embed_passages
            emb = embed_passages(texts)
        return cls(texts, owners, emb)


def score_hypothesis(h: str, pool: WindowPool, k: int, exclude_doc_ids: frozenset = frozenset()) -> list[dict]:
    """NLI of ``h`` against the ``k`` windows most similar to it (optionally excluding some documents)."""
    from src.rag.embed import embed_query
    from src.verify.verify import nli_scores
    idx = [i for i, o in enumerate(pool.owners) if o.raw.get("doc_id") not in exclude_doc_ids]
    if not idx:
        return []
    sim = pool.emb @ embed_query(h)
    top = sorted(idx, key=lambda i: (-float(sim[i]), i))[:k]
    sc = nli_scores([(pool.texts[i], h) for i in top])
    return [{"evidence_id": pool.owners[i].evidence_id, "doc_id": pool.owners[i].raw.get("doc_id"),
             "source_ref": pool.owners[i].source_ref, "sim": round(float(sim[i]), 4),
             "contradiction": s.get("contradiction", 0.0), "entailment": s.get("entailment", 0.0),
             "text": pool.texts[i]} for i, s in zip(top, sc)]


def _refine_quotes(h: str, scored: list[dict], thr: float) -> None:
    """A contradicting sentence PAIR is quoted as its single contradicting sentence when that sentence alone
    clears the threshold (a pair can drag in a chart caption or an unrelated lead-in). Sets ``quote``."""
    from src.verify.verify import _SENT, nli_scores
    for w in scored:
        w["quote"] = w["text"]
        if w["contradiction"] < thr:
            continue
        parts = [p.strip() for p in _SENT.split(w["text"]) if p.strip()]
        if len(parts) < 2:
            continue
        sc = [s.get("contradiction", 0.0) for s in nli_scores([(p, h) for p in parts])]
        j = max(range(len(parts)), key=lambda i: (sc[i], -i))
        if sc[j] >= thr:
            w["quote"] = parts[j]


def check(question: str, evidence: list[Evidence], threshold: Optional[float] = None,
          top_windows: Optional[int] = None, pool: Optional[WindowPool] = None) -> PremiseResult:
    thr = CFG.A6_CONTRADICTION_THRESHOLD if threshold is None else threshold
    k = CFG.A6_TOP_WINDOWS if top_windows is None else top_windows
    hyps = presuppositions(question)
    res = PremiseResult(presuppositions=[h for h in hyps if not _PRONOUN_ONLY.match(h)],
                        skipped=[h for h in hyps if _PRONOUN_ONLY.match(h)], threshold=thr)
    if not res.presuppositions:
        return res
    pool = pool or WindowPool.build(evidence)
    for h in res.presuppositions:
        scored = score_hypothesis(h, pool, k) if pool.texts else []
        if not scored:
            res.checks.append(PremiseCheck(h))
            continue
        best = max(scored, key=lambda w: (w["contradiction"], w["sim"]))
        c = PremiseCheck(h, best["contradiction"], max(w["entailment"] for w in scored), best["evidence_id"],
                         best["text"], best["source_ref"], windows=scored)
        c.contradicted = c.contradiction >= thr and c.contradiction > c.entailment
        if c.contradicted:
            _refine_quotes(h, scored, thr)
        res.checks.append(c)
    return res
