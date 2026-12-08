"""End-to-end answer loop with the Phase 5 confidence and abstention policy.

    scope (A5) -> prediction gate (A1) -> premise check (A6, local NLI) -> retrieval gate (A2)
      -> synthesize (LLM, cached) -> extract claims -> claim-type-aware verification
      -> decide: A4 after one failed re-synthesis | A2 if the draft reports no coverage
                 | A6 if the draft rejects the premise with verified evidence | A3 if sources conflict
      -> confidence (always, with its component breakdown)

Every gate before synthesis is local and deterministic, so an abstention decided there costs NO API call.
Only verified (SUPPORTED) or EXEMPT sentences ever reach the final answer.

``Policy`` switches each gate on or off. ``Policy.phase4()`` turns them all off and reproduces the Phase 4
pipeline exactly (prompt-only premise handling, crude decision rule): its synthesis prompt is unchanged, so
it re-runs from the LLM cache at zero cost. It is the ablation baseline for the Phase 5 gates (the user's
instruction, 2026-11-22: carry the T7-01 prompt-only result forward as that baseline).

Evidence gathering here uses the tool call recorded for each benchmark question ("oracle routing")
plus hybrid retrieval; Phase 6's router replaces the oracle.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Optional

from src import abstain as AB
from src.config import CFG
from src.evidence import Evidence, from_chunk, from_data, from_prediction
from src.synthesize import Draft, synthesize
from src.verify.extract_claims import Claim, extract
from src.verify.verify import CONTRADICTED, EXEMPT, SUPPORTED, UNSUPPORTED, Verdict, verify_all


@dataclass(frozen=True)
class Policy:
    scope_check: bool = True          # A5
    prediction_gate: bool = True      # A1
    premise_check: bool = True        # A6, local NLI detector (before synthesis)
    premise_from_llm: bool = True     # A6, the draft's own premise rejection (prompt rule 5)
    retrieval_gate: bool = True       # A2 before synthesis
    conflict_check: bool = True       # A3
    partial_answers: bool = True      # verified content + a stated gap is answered (partial), not abstained A2

    @classmethod
    def phase4(cls) -> "Policy":
        return cls(False, False, False, False, False, False, False)

    def to_dict(self) -> dict:
        return asdict(self)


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
    abstention: Optional[dict] = None              # full structured abstention (src.abstain.Abstention)
    premise_contradicted: bool = False
    partial: bool = False                          # answered with verified content AND a stated gap
    missing: str = ""                              # the stated gap of a partial answer
    premise: Optional[dict] = None                 # A6 detector record (every presupposition and its scores)
    gates: dict = field(default_factory=dict)      # what each pre-synthesis gate saw
    confidence: dict = field(default_factory=dict)
    policy: dict = field(default_factory=dict)
    evidence: list[dict] = field(default_factory=list)
    attempts: list[Attempt] = field(default_factory=list)
    retried: bool = False
    timings: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        return " ".join(s["text"] for s in self.final_sentences)

    @property
    def llm_calls(self) -> int:
        return sum(1 for a in self.attempts if a.draft.get("llm") and not a.draft["llm"].get("cached"))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["text"] = self.text
        return d


# --------------------------------------------------------------------------- evidence (oracle routing)
def gather_evidence(question: str, tool_call: Optional[dict] = None, data_query: Optional[dict] = None,
                    use_rag: bool = True, errors: Optional[list] = None, ctx=None) -> list[Evidence]:
    """``errors``: if given, tool / query failures are appended to it instead of raised (tool_success signal)."""
    ev: list[Evidence] = []
    for kind, spec in (("tool", tool_call), ("data", data_query)):
        if not spec:
            continue
        try:
            if kind == "tool":
                res = run_tool(spec, ctx)
                ev.append(from_prediction(res, 1, spec))
                from src.evidence import quality_evidence
                q = quality_evidence(res.model_name)
                if q is not None:
                    ev.append(q)
            else:
                from src.data_query import run
                ev.append(from_data(run(spec, ctx), 1))
        except Exception as exc:
            if errors is None:
                raise
            errors.append(f"{kind}: {type(exc).__name__}: {exc}")
    if use_rag:
        from src.rag.rerank import search
        ev += [from_chunk(h, i + 1) for i, h in enumerate(search(question))]
    return ev


def run_tool(spec: dict, ctx=None):
    """Run one prediction tool against the ACTIVE site. Without an ActiveContext it raises: there is no default site."""
    import pandas as pd
    from dataclasses import replace

    from src.context import require
    from src.predict import predict_conditional, predict_forecast, predict_historical
    from src.registry import site_metadata
    from src.site_data import load_site_clean
    from src.targets import resolve_target
    ctx = require(ctx, f"tool {spec.get('tool')!r}")
    sid = ctx.site_id
    offset = site_metadata(sid).get("utc_offset_hours") or 0.0
    a = dict(spec["args"])

    def when(text):
        """Every timestamp goes through the ONE resolver (the same as the Sites target control), in THIS site's clock.
        Instant mode keeps the exact time; the echo travels with the result."""
        tg = resolve_target(text, sid, granularity="instant", check_horizon=False)
        local = pd.Timestamp(tg.start_utc).tz_convert("UTC").tz_localize(None) + pd.Timedelta(hours=offset)
        return local, tg.to_dict()

    if spec["tool"] == "predict_conditional":
        ts, tg = when(a.pop("timestamp")) if "timestamp" in a else (None, None)
        r = predict_conditional(a["gt"], a.get("temp_mid_avg"), a.get("tamb"), a.get("ws"),
                                timestamp=None if ts is None else ts.to_pydatetime(), site_id=sid)
        return replace(r, target=tg) if tg else r
    if spec["tool"] == "predict_forecast":
        df = load_site_clean(sid)
        o, tg = when(a["origin"])
        hist = df.loc[(df[CFG.TIME_COL].dt.normalize() == o.normalize()) & (df[CFG.TIME_COL] <= o)]
        return replace(predict_forecast(hist, a["horizon"], site_id=sid), target=tg)
    if spec["tool"] == "predict_historical":
        ts, tg = when(a["timestamp"])
        return replace(predict_historical(ts.to_pydatetime(), site_id=sid), target=tg)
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


def _set_abstention(ans: Answer, a: AB.Abstention) -> None:
    ans.status, ans.abstain_code, ans.abstain_reason, ans.abstention = "abstained", a.code, a.explanation, a.to_dict()


def _finish(ans: Answer, evidence: list[Evidence], t0: float, tool_ok: Optional[bool], verdicts: Optional[list[dict]] = None,
            supporting_ids: Optional[list[str]] = None, verification_override: Optional[float] = None) -> Answer:
    from src.confidence import compute
    if verdicts is None:
        verdicts = ans.attempts[-1].verdicts if ans.attempts else []
    ans.confidence = compute(evidence, verdicts, supporting_ids, tool_ok, verification_override)
    ans.timings["total_s"] = time.perf_counter() - t0
    return ans


def answer(question: str, evidence: list[Evidence], policy: Policy = Policy(), tool_ok: Optional[bool] = None) -> Answer:
    t0 = time.perf_counter()
    ans = Answer(question=question, status="answered", evidence=[e.to_dict() for e in evidence], policy=policy.to_dict())

    # ---- pre-synthesis gates (local, no API call) -------------------------------------------------
    if policy.scope_check:
        ok, terms = AB.in_scope(question)
        ans.gates["scope"] = {"in_scope": ok, "terms": terms}
        if not ok:
            _set_abstention(ans, AB.scope_abstention(question))
            return _finish(ans, evidence, t0, tool_ok)
    if policy.prediction_gate:
        a = AB.prediction_gate(evidence)
        ans.gates["prediction"] = {"abstain": a is not None}
        if a:
            _set_abstention(ans, a)
            return _finish(ans, evidence, t0, tool_ok)
    pool = None
    if policy.premise_check:
        from src.premise import WindowPool, check
        tp = time.perf_counter()
        pool = WindowPool.build(evidence)
        pr = check(question, evidence, pool=pool)
        ans.premise = pr.to_dict()
        ans.timings["premise_check_s"] = time.perf_counter() - tp
        if pr.contradicted is not None:
            a = AB.premise_abstention(pr, evidence)
            _set_abstention(ans, a)
            ans.premise_contradicted = True
            ans.final_sentences = AB.premise_sentences(pr)
            quoted = [w["evidence_id"] for w in pr.contradicting_windows()]
            return _finish(ans, evidence, t0, tool_ok, verdicts=[], supporting_ids=quoted,
                           verification_override=pr.contradicted.contradiction)
    if policy.retrieval_gate:
        ans.gates["retrieval"] = AB.retrieval_stats(evidence)
        a = AB.retrieval_gate(question, evidence)
        if a:
            _set_abstention(ans, a)
            return _finish(ans, evidence, t0, tool_ok)

    # ---- synthesis -> verification -> decision ----------------------------------------------------
    draft, claims, verdicts, att = _attempt(question, evidence)
    ans.attempts.append(att)
    if draft.error:
        ans.status, ans.abstain_code = "error", "LLM_UNAVAILABLE"
        ans.abstain_reason = f"Answer synthesis failed: {draft.error}"
        return _finish(ans, evidence, t0, tool_ok)
    if draft.insufficient_evidence and all(v.verdict == EXEMPT for v in verdicts):
        # the draft says the evidence does not cover the question and makes no world claim: an A2 abstention,
        # not a failed draft — no re-synthesis
        _set_abstention(ans, AB.Abstention(AB.A2, "the synthesis reports that the evidence does not cover the question",
                                           draft.missing or "The evidence does not cover the question.", route="synthesis",
                                           partial_evidence=AB.partial(evidence), needed=AB.NEEDED[AB.A2]))
        ans.final_sentences = [{"text": c.text, "evidence_ids": c.cited, "type": c.type, "verdict": EXEMPT,
                                "supported_by": None} for c in claims]
        return _finish(ans, evidence, t0, tool_ok)
    if not att.passes:
        ans.retried = True
        draft, claims, verdicts, att = _attempt(question, evidence, _feedback(verdicts))
        ans.attempts.append(att)
        if draft.error:                 # an API failure is an error, never reported as "unverifiable claims"
            ans.status, ans.abstain_code = "error", "LLM_UNAVAILABLE"
            ans.abstain_reason = f"Re-synthesis failed: {draft.error}"
            ans.final_sentences = []
            return _finish(ans, evidence, t0, tool_ok)
        if not att.passes:
            _set_abstention(ans, AB.Abstention(AB.A4, "claims failed verification after one re-synthesis",
                                               "The draft answer contained claims that could not be verified against the "
                                               "evidence, and one re-synthesis did not fix it.", route="verification",
                                               partial_evidence=AB.partial(evidence), needed=AB.NEEDED[AB.A4]))
    keep = {v.claim_id for v in verdicts if v.verdict in (SUPPORTED, EXEMPT)}
    by_id = {v.claim_id: v for v in verdicts}
    ans.final_sentences = [{"text": c.text, "evidence_ids": c.cited, "type": c.type, "verdict": by_id[c.claim_id].verdict,
                            "supported_by": by_id[c.claim_id].evidence_id} for c in claims if c.claim_id in keep]
    ans.premise_contradicted = draft.premise_contradicted
    supported_world = [s for s in ans.final_sentences if s["verdict"] == SUPPORTED]
    if ans.status == "answered" and policy.premise_from_llm and draft.premise_contradicted and supported_world:
        _set_abstention(ans, AB.Abstention(AB.A6, "the synthesis rejected the premise with verified evidence",
                                           ans.text, route="llm_prompt",
                                           partial_evidence=AB.partial(evidence, [s["supported_by"] for s in supported_world]),
                                           needed=AB.NEEDED[AB.A6]))
    if ans.status == "answered" and draft.insufficient_evidence:
        if supported_world and policy.partial_answers:
            # verified content plus a stated gap is a PARTIAL answer (dev Phase 6 run: 5/12 Type 4 questions had a
            # verified model number and were abstained as A2 only because the mechanism was not covered)
            ans.partial, ans.missing = True, draft.missing
        else:
            _set_abstention(ans, AB.Abstention(AB.A2, "the synthesis reports that the evidence does not cover the question",
                                               draft.missing or "The evidence does not cover the question.",
                                               route="synthesis", partial_evidence=AB.partial(evidence),
                                               needed=AB.NEEDED[AB.A2]))
    if ans.status == "answered" and policy.conflict_check:
        tc = time.perf_counter()
        found = AB.conflicts(claims, verdicts, evidence, pool)
        ans.gates["conflicts"] = found
        ans.timings["conflict_check_s"] = time.perf_counter() - tc
        if found:
            a = AB.conflict_abstention(found, evidence)
            a.detail["withheld_sentences"] = ans.final_sentences
            _set_abstention(ans, a)
            ans.final_sentences = []
    return _finish(ans, evidence, t0, tool_ok)
