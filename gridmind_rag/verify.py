"""Citation verification.

For every sentence (claim) of the answer:
1. Citation validity: each cited id must be one of the chunks given to the generator. A claim with no valid citation
   is ``uncited``.
2. Numeric check (deterministic): every number in the claim must appear in at least one cited chunk.
3. Entailment: the maximum entailment probability of the claim over windows (one or two consecutive lines) of the
   cited chunks, from a local NLI cross-encoder (``Settings.nli_model``). If the model cannot be loaded, a lexical
   fallback is used (share of the claim's content words found in the cited chunk >= 0.6) and the method is recorded.
A claim is ``supported`` when it has a valid citation, passes the numeric check and is entailed.
"""
from __future__ import annotations

import logging
import re
from functools import lru_cache

import numpy as np

from gridmind_rag.text_utils import citations_in, content_tokens, number_set, sentences, strip_citations

log = logging.getLogger("gridmind_rag.verify")


@lru_cache(maxsize=2)
def _nli(name: str):
    from sentence_transformers import CrossEncoder
    model = CrossEncoder(name, device="cpu", local_files_only=True)
    labels = {int(k): str(v).lower() for k, v in model.model.config.id2label.items()}
    ent = next(i for i, v in labels.items() if v.startswith("entail"))
    return model, ent


def _windows(text: str) -> list[str]:
    """Premise windows: every sentence, every line, and every pair of adjacent lines of the chunk (header dropped).
    Single sentences are needed: the small NLI model can score a verbatim sentence as not entailed when another
    sentence follows it in the premise (observed: 0.98 alone vs 0.00 with a second sentence)."""
    lines = [re.sub(r"^\d+\.\d+\s+", "", ln.strip()) for ln in text.split("\n")[1:] if ln.strip()] or [text]
    sents = [s for ln in lines for s in sentences(ln)]
    pairs = [lines[i] + " " + lines[i + 1] for i in range(len(lines) - 1)]
    return list(dict.fromkeys(sents + lines + pairs))


def entailment(claim: str, premises: list[str], settings) -> tuple[float, str]:
    if settings.nli:
        try:
            model, ent = _nli(settings.nli_model)
            wins = [w for p in premises for w in _windows(p)]
            logits = np.asarray(model.predict([(w, claim) for w in wins], show_progress_bar=False))
            logits = logits.reshape(len(wins), -1)
            e = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs = e / e.sum(axis=1, keepdims=True)
            return float(probs[:, ent].max()), "nli"
        except Exception as exc:  # noqa: BLE001  model not cached / torch failure -> lexical fallback
            log.warning("NLI unavailable (%s); lexical support check", type(exc).__name__)
    ct = set(content_tokens(claim))
    if not ct:
        return 0.0, "lexical"
    best = max((len(ct & set(content_tokens(p))) / len(ct) for p in premises), default=0.0)
    return best, "lexical"


def verify_answer(answer: str, provided: dict[str, dict], settings) -> dict:
    """provided: chunk_id -> chunk dict (with 'text') that the generator was given."""
    claims = []
    for s in sentences(answer):
        cited = citations_in(s)
        valid = [c for c in cited if c in provided]
        invalid = [c for c in cited if c not in provided]
        claim = strip_citations(s)
        rec = {"sentence": s, "claim": claim, "citations": cited, "valid_citations": valid,
               "invalid_citations": invalid, "numbers_ok": None, "entailment": None, "method": None,
               "supported": False, "status": "uncited"}
        if not claim:
            continue
        if valid:
            prem = [provided[c]["text"] for c in valid]
            nums = number_set(claim)
            have = set().union(*(number_set(p) for p in prem))
            rec["numbers_ok"] = nums <= have
            p, method = entailment(claim, prem, settings)
            rec["entailment"], rec["method"] = round(p, 4), method
            thr = settings.nli_entail_threshold if method == "nli" else 0.6
            rec["supported"] = bool(rec["numbers_ok"] and p >= thr)
            rec["status"] = "supported" if rec["supported"] else (
                "number_mismatch" if not rec["numbers_ok"] else "not_entailed")
        claims.append(rec)
    n = len(claims)
    n_cited = sum(1 for c in claims if c["valid_citations"])
    all_cites = [x for c in claims for x in c["citations"]]
    return {"claims": claims, "n_claims": n, "n_supported": sum(c["supported"] for c in claims),
            "support_rate": (sum(c["supported"] for c in claims) / n) if n else 0.0,
            "cited_rate": (n_cited / n) if n else 0.0,
            "citation_validity": (sum(1 for x in all_cites if x in provided) / len(all_cites)) if all_cites else 0.0,
            "invalid_citations": sorted({x for c in claims for x in c["invalid_citations"]})}


def supported_answer(report: dict) -> str:
    return " ".join(c["sentence"] for c in report["claims"] if c["supported"])
