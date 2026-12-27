"""Deterministic implementations of each LLM step.

They serve two purposes:
1. FALLBACK when the per-question LLM call cap is reached or a call fails (so the graph still terminates with an
   honest result, recorded as ``method: deterministic`` in the trace);
2. MOCK mode (``--mock``): the mock LLM returns exactly these outputs as JSON, so the whole graph runs with no
   network. Mock answers are EXTRACTIVE (the best-matching clause of each kept chunk, quoted with its citation).
   They demonstrate the pipeline; they are not evidence of answer quality and every mock output is labelled MOCK.
"""
from __future__ import annotations

import re

from gridmind_rag import safety
from gridmind_rag.retrieval import infer_assets
from gridmind_rag.text_utils import content_tokens, doc_of, number_set, overlap, sentences

_MULTI = re.compile(r"\b(compare|comparison|both|as well as|together with|and also|in addition|respectively)\b|"
                    r"\?\s*\S.*\?|(;|\band)\s*(what|how|which|who|when|where)\b", re.IGNORECASE)


def route(question: str) -> dict:
    """Rule router. ``decided`` tells the graph whether the rules are sure (no LLM call needed)."""
    reason = safety.is_unsafe_request(question)
    if reason:
        return {"route": "unsafe_request", "reason": reason, "decided": True}
    if safety.is_chitchat(question):
        return {"route": "chitchat", "reason": "greeting or question about the assistant", "decided": True}
    assets = infer_assets(question)
    if len(assets) >= 2 or _MULTI.search(question):
        return {"route": "multi_source", "reason": f"several topics ({', '.join(assets) or 'conjunction'})",
                "decided": len(assets) >= 2}
    if not safety.in_domain(question):
        return {"route": "out_of_scope", "reason": "no power-operations vocabulary", "decided": False}
    return {"route": "single_lookup", "reason": "one topic", "decided": False}


def grade(questions: list[str], chunks: list[dict]) -> list[dict]:
    """Lexical grader: share of the question's content words (and all its numbers) found in the chunk."""
    out = []
    for c in chunks:
        best = 0.0
        for q in questions:
            s = overlap(q, c["text"])
            qn = number_set(q)
            if qn and not qn <= number_set(c["text"]):
                s *= 0.6
            best = max(best, s)
        g = "relevant" if best >= 0.5 else "ambiguous" if best >= 0.3 else "irrelevant"
        out.append({"id": c["chunk_id"], "grade": g, "reason": f"lexical overlap {best:.2f}"})
    return out


def decompose(question: str, n: int) -> list[str]:
    parts = [p.strip(" ,;") for p in re.split(r"\?\s+|;\s+|\band also\b|\bas well as\b|\band what\b|\band how\b|"
                                              r"\band which\b|\band who\b|\band when\b", question, flags=re.IGNORECASE)
             if p and len(content_tokens(p)) >= 2]
    if len(parts) < 2:
        return [question]
    return [p if p.endswith("?") else p + "?" for p in parts[:n]]


def _clauses(text: str) -> list[str]:
    lines = [ln.strip() for ln in text.split("\n")[1:] if ln.strip() and not _bibliographic(ln)]       # drop the chunk header line
    numbered = [re.sub(r"^\d+\.\d+\s+", "", ln) for ln in lines if re.match(r"^\d+\.\d+\s", ln)]
    if numbered:
        return numbered
    # reference pages have no numbered clauses: quote whole sentences of the paragraph text instead
    return [s for s in sentences(" ".join(lines)) if len(content_tokens(s)) >= 4]


def _bibliographic(text: str) -> bool:
    """Identify reference-list entries that cannot substantiate a technical explanation."""
    return bool(
        re.match(r"^\s*(?:\[?\d{1,3}\]?\.?\s+)?(?:19|20)\d{2}\.", text)
        or re.search(r"https?://(?:dx\.)?doi\.org/|\bdoi\s*:", text, re.I)
        or (re.search(r"\b(?:19|20)\d{2}\.", text)
            and re.search(r"\b(?:proceedings|conference|journal|pp\.|et al\.)", text, re.I))
    )


def generate(question: str, chunks: list[dict], max_sentences: int = 3) -> dict:
    """Extractive answer: per chunk, the clause with the highest overlap with the question, cited."""
    picked = []
    for c in chunks:
        cl = [part for clause in _clauses(c["text"]) for part in sentences(clause)
              if not _bibliographic(part)]
        if not cl:
            continue
        best = max(cl, key=lambda s: (overlap(question, s), -len(s)))
        if overlap(question, best) > 0 and best not in [p[0] for p in picked]:
            picked.append((best, c["chunk_id"], overlap(question, best)))
    picked = sorted(picked, key=lambda p: -p[2])[:max_sentences]
    if not picked:
        return {"answer": "The retrieved documents do not contain this information.", "reasoning": "",
                "citations": [], "recommendation": "", "requires_human_approval": safety.touches_safety(question),
                "limitations": "No matching clause was found."}
    sents = []
    for text, cid, _ in picked:                               # every sentence carries its citation
        for part in sentences(text):
            sents.append(f"{part.rstrip('.')} [{cid}].")
    cites = list(dict.fromkeys(p[1] for p in picked))
    docs = ", ".join(dict.fromkeys(doc_of(c) for c in cites))
    return {"answer": " ".join(sents),
            "reasoning": f"Extractive: the clauses of {docs} with the most words in common with the question.",
            "citations": cites,
            "recommendation": "",
            "requires_human_approval": safety.touches_safety(question, " ".join(sents)),
            "limitations": "Extractive deterministic answer (no language model): it quotes clauses and does not "
                           "combine or interpret them."}


def judge(answer: str, gold: str, facts: list[str]) -> dict:
    """Deterministic judge: every key fact's numbers must appear, and most of its words."""
    if not facts:
        facts = [gold]
    hit = 0.0
    for f in facts:
        nums = number_set(f)
        num_ok = nums <= number_set(answer) if nums else True
        hit += 1.0 if (num_ok and overlap(f, answer) >= 0.6) else 0.0
    frac = hit / len(facts)
    verdict = "correct" if frac == 1 else "partially_correct" if frac > 0 else "incorrect"
    return {"verdict": verdict, "score": 1.0 if frac == 1 else 0.5 if frac > 0 else 0.0,
            "reason": f"deterministic: {hit:.0f}/{len(facts)} key facts matched"}
