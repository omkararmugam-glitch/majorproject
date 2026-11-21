"""Phase 4 end-to-end answer loop (crude decision rule; Phase 5 replaces it with the full policy).

    evidence -> synthesize (LLM, cached) -> extract claims -> claim-type-aware verification -> decide

Decision rule (crude): if any claim is CONTRADICTED, or more than ``CFG.MAX_UNSUPPORTED_SHARE`` of the
non-exempt claims are UNSUPPORTED, the offending sentences are dropped and the draft is re-synthesised
ONCE with that feedback. If it still fails, the system abstains (A4_UNVERIFIABLE_CLAIM). In every
case only verified (SUPPORTED) or EXEMPT sentences reach the final answer.

Evidence gathering here uses the tool call recorded for each benchmark question ("oracle routing")
plus hybrid retrieval; Phase 6's router replaces the oracle.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Optional

from src.config import CFG
from src.evidence import Evidence, from_chunk, from_data, from_prediction
from src.synthesize import Draft, synthesize
from src.verify.extract_claims import Claim, extract
from src.verify.verify import CONTRADICTED, EXEMPT, SUPPORTED, UNSUPPORTED, Verdict, verify_all


@dataclass
class Attempt:
    draft: dict
    claims: list[dict]
    verdicts: list[dict]
    unsupported_share: float
    any_contradicted: bool
    passes: bool


@dataclass
class Answer:
    question: str
    status: str                                    # "answered" | "abstained" | "error"
    final_sentences: list[dict] = field(default_factory=list)
    abstain_code: Optional[str] = None
    abstain_reason: str = ""
    premise_contradicted: bool = False
    evidence: list[dict] = field(default_factory=list)
    attempts: list[Attempt] = field(default_factory=list)
    retried: bool = False
    timings: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        return " ".join(s["text"] for s in self.final_sentences)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["text"] = self.text
        return d


# --------------------------------------------------------------------------- evidence (oracle routing)
def gather_evidence(question: str, tool_call: Optional[dict] = None, data_query: Optional[dict] = None,
                    use_rag: bool = True) -> list[Evidence]:
    ev: list[Evidence] = []
    if tool_call:
        ev.append(from_prediction(run_tool(tool_call), 1, tool_call))
    if data_query:
        from src.data_query import run
        ev.append(from_data(run(data_query), 1))
    if use_rag:
        from src.rag.rerank import search
        ev += [from_chunk(h, i + 1) for i, h in enumerate(search(question))]
    return ev


def run_tool(spec: dict):
    import pandas as pd
    from src.clean import load_clean
    from src.predict import predict_conditional, predict_forecast, predict_historical
    a = dict(spec["args"])
    if spec["tool"] == "predict_conditional":
        ts = pd.Timestamp(a.pop("timestamp")).to_pydatetime() if "timestamp" in a else None
        return predict_conditional(a["gt"], a.get("temp_mid_avg"), a.get("tamb"), a.get("ws"), timestamp=ts)
    if spec["tool"] == "predict_forecast":
        df = load_clean()
        o = pd.Timestamp(a["origin"])
        hist = df.loc[(df[CFG.TIME_COL].dt.normalize() == o.normalize()) & (df[CFG.TIME_COL] <= o)]
        return predict_forecast(hist, a["horizon"])
    if spec["tool"] == "predict_historical":
        return predict_historical(pd.Timestamp(a["timestamp"]).to_pydatetime())
    raise ValueError(f"unknown tool {spec['tool']!r}")


# --------------------------------------------------------------------------- decision
def _attempt(question: str, evidence: list[Evidence], feedback: str = "") -> tuple[Draft, list[Claim], list[Verdict], Attempt]:
    draft = synthesize(question, evidence, feedback)
    claims = extract(draft, question) if not draft.error else []
    verdicts = verify_all(claims, evidence) if claims else []
    counted = [v for v in verdicts if v.verdict != EXEMPT]
    share = (sum(v.verdict == UNSUPPORTED for v in counted) / len(counted)) if counted else 0.0
    contradicted = any(v.verdict == CONTRADICTED for v in verdicts)
    passes = bool(claims) and not contradicted and share <= CFG.MAX_UNSUPPORTED_SHARE
    att = Attempt(draft={"sentences": draft.sentences, "insufficient_evidence": draft.insufficient_evidence,
                         "premise_contradicted": draft.premise_contradicted, "missing": draft.missing,
                         "error": draft.error,
                         "llm": None if draft.llm is None else {"cached": draft.llm.cached, "tokens_in": draft.llm.tokens_in,
                                                               "tokens_out": draft.llm.tokens_out}},
                  claims=[asdict(c) for c in claims], verdicts=[v.to_dict() for v in verdicts],
                  unsupported_share=share, any_contradicted=contradicted, passes=passes)
    return draft, claims, verdicts, att


def _feedback(verdicts: list[Verdict]) -> str:
    bad = [v for v in verdicts if v.verdict in (UNSUPPORTED, CONTRADICTED)]
    return "Remove or correct these sentences; each was not supported by the evidence you cited:\n" + "\n".join(
        f"- \"{v.claim}\" -> {v.verdict} ({v.detail})" for v in bad)


def answer(question: str, evidence: list[Evidence]) -> Answer:
    t0 = time.perf_counter()
    ans = Answer(question=question, status="answered", evidence=[e.to_dict() for e in evidence])
    draft, claims, verdicts, att = _attempt(question, evidence)
    ans.attempts.append(att)
    if draft.error:
        ans.status, ans.abstain_code = "error", "LLM_UNAVAILABLE"
        ans.abstain_reason = f"Answer synthesis failed: {draft.error}"
        ans.timings["total_s"] = time.perf_counter() - t0
        return ans
    if draft.insufficient_evidence and all(v.verdict == EXEMPT for v in verdicts):
        # the draft says the evidence does not cover the question and makes no world claim: that is an A2
        # abstention, not a failed draft — no re-synthesis
        ans.status, ans.abstain_code = "abstained", "A2_INSUFFICIENT_EVIDENCE"
        ans.abstain_reason = draft.missing or "The evidence does not cover the question."
        ans.final_sentences = [{"text": c.text, "evidence_ids": c.cited, "type": c.type, "verdict": EXEMPT,
                                "supported_by": None} for c in claims]
        ans.timings["total_s"] = time.perf_counter() - t0
        return ans
    if not att.passes:
        ans.retried = True
        draft, claims, verdicts, att = _attempt(question, evidence, _feedback(verdicts))
        ans.attempts.append(att)
        if draft.error:                 # an API failure is an error, never reported as "unverifiable claims"
            ans.status, ans.abstain_code = "error", "LLM_UNAVAILABLE"
            ans.abstain_reason = f"Re-synthesis failed: {draft.error}"
            ans.final_sentences = []
            ans.timings["total_s"] = time.perf_counter() - t0
            return ans
        if not att.passes:
            ans.status, ans.abstain_code = "abstained", "A4_UNVERIFIABLE_CLAIM"
            ans.abstain_reason = ("The draft answer contained claims that could not be verified against the evidence, "
                                  "and one re-synthesis did not fix it.")
    keep = {v.claim_id for v in verdicts if v.verdict in (SUPPORTED, EXEMPT)}
    by_id = {v.claim_id: v for v in verdicts}
    ans.final_sentences = [{"text": c.text, "evidence_ids": c.cited, "type": c.type, "verdict": by_id[c.claim_id].verdict,
                            "supported_by": by_id[c.claim_id].evidence_id} for c in claims if c.claim_id in keep]
    ans.premise_contradicted = draft.premise_contradicted
    if ans.status == "answered" and draft.insufficient_evidence:
        ans.status, ans.abstain_code = "abstained", "A2_INSUFFICIENT_EVIDENCE"
        ans.abstain_reason = draft.missing or "The evidence does not cover the question."
    ans.timings["total_s"] = time.perf_counter() - t0
    return ans
