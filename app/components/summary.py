"""The window summary: what happened in a selected archive window, and only what the evidence supports about why.

NOT a new reasoning path. Evidence is gathered deterministically — the window's residual per model version and any
events a person recorded (app.components.window_evidence, DATA), plus corpus passages (DOC) — and handed to the existing
synthesis + claim-type-aware verification pipeline (src.answer.answer). Every sentence carries its verdict and
evidence id, in the same shape as an Ask answer. The agent graph is not touched.

Rules carried by the evidence itself:
  * An event is evidence that something was recorded, never that it caused the residual: the event statement says so,
    so a causal claim finds nothing that entails it and is removed as UNSUPPORTED.
  * When nothing in the data or the corpus explains a residual, the verified content is the residual alone: the
    answer states the shortfall and that the evidence does not identify why.
Cached by window (site, mode, start, end, model versions, event ids): re-selecting a window re-renders the stored
summary and spends no quota.
"""
from __future__ import annotations

import hashlib
import json
from typing import Optional

QUESTION = ("What happened to output at site {site} between {start} and {end}, and what does the recorded evidence "
            "say about why? Do not state a cause the evidence does not support.")
DOC_QUERY = "causes of photovoltaic output falling below its forecast: soiling, shading, outages, inverter faults"


def _key(site_id: str, mode: str, start, end, evidence) -> str:
    sig = json.dumps({"s": site_id, "m": mode, "a": str(start), "b": str(end),
                      "q": [e.raw.get("query") for e in evidence], "v": [e.raw.get("value") for e in evidence]},
                     sort_keys=True, default=str)
    return hashlib.sha1(sig.encode()).hexdigest()[:16]


def summarize(site_id: str, mode: str, start, end, *, live: bool = False) -> dict:
    """Summary of one window (cached). ``live``: allow LLM calls; otherwise cache-only (nothing is sent)."""
    from contextlib import nullcontext

    from src.answer import Policy, answer
    from src.registry import site_dir
    from app.components.window_evidence import evidence as window_evidence
    ev = window_evidence(site_id, mode, start, end)
    if not ev:
        return {"status": "no_data", "reason": "no paired forecast and actual in this window"}
    key = _key(site_id, mode, start, end, ev)
    path = site_dir(site_id) / "summaries" / f"{key}.json"
    if path.exists():
        out = json.loads(path.read_text(encoding="utf-8"))
        out["from_cache"] = True
        return out
    from src.evidence import from_chunk
    from src.llm import cache_only
    from src.rag.rerank import search
    n = len(ev)
    ev += [from_chunk(h, n + i + 1) for i, h in enumerate(search(DOC_QUERY))]
    q = QUESTION.format(site=site_id, start=str(start)[:10], end=str(end)[:10])
    with (nullcontext() if live else cache_only()):
        a = answer(q, ev, Policy()).to_dict()
    out = {"window": {"site_id": site_id, "mode": mode, "start": str(start), "end": str(end)}, "key": key,
           "answer": a, "from_cache": False}
    if a.get("status") in ("answered", "abstained", "partial") and a.get("abstain_code") != "LLM_UNAVAILABLE":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    return out


def check_claims(site_id: str, mode: str, start, end, claims: list[tuple[str, str]]) -> list[dict]:
    """Verify candidate summary sentences against the window's evidence with the existing verifier, deterministically
    (no LLM: the claims are given). ``claims``: [(text, type)] with type NUMERICAL / MECHANISTIC / ... ."""
    from src.verify.extract_claims import Claim, claim_numbers
    from src.verify.verify import verify_all
    from app.components.window_evidence import evidence as window_evidence
    ev = window_evidence(site_id, mode, start, end)
    cited = [e.evidence_id for e in ev]
    cs = [Claim(f"C{i + 1}", t, cited, k, claim_numbers(t)) for i, (t, k) in enumerate(claims)]
    return [{"claim": c.text, "type": c.type, **{k: v for k, v in vd.to_dict().items()
                                                   if k in ("verdict", "evidence_id", "method", "detail", "score")}}
            for c, vd in zip(cs, verify_all(cs, ev))]
