"""Phase 6 — LangGraph orchestration.

                      ROUTER                       (LLM, constrained schema; conditional edge #1)
                        |
      +--------+--------+--------+
      |        |        |        |
  PREDICTION  RAG   DATA_QUERY  (none)            (selected subset runs in parallel)
      |        |        |        |
      +--------+--------+--------+
                |
            PRECHECK                               (Phase 5 gates A5/A1/A6/A2: local, no API call)
                |
            SYNTHESIS                              (LLM; skipped when PRECHECK already abstained)
                |
           VERIFICATION                            (claim-type-aware; skipped likewise)
                |
             DECISION                              (conditional edge #2)
            /    |    \
      finalize  retry  abstain
          |       |       |
         END    (->RAG)  END

Conditional edges exist in exactly two places — the router's capability selection and the decision —
as specified. PRECHECK is an unconditional node: when a gate abstains it records the abstention and the
synthesis / verification nodes pass through without an LLM call, so the decision routes to ``abstain``.

ActiveContext (src.context): ``state["ctx"]`` names the ONE site every site-scoped node reads. PREDICTION and
DATA_QUERY fail without it (recorded as a tool error, so the decision abstains); RAG needs none, because the corpus is
shared general PV knowledge that does not change per site. Every DATA / MODEL evidence item carries ``site_id``, and a
final answer resting on site evidence names its site in the answer text itself.

Bounded agency: one retry at most (``CFG.GRAPH_MAX_RETRIES``), then abstain; no tool is invented (the
router's enum), no loop other than that single retry. On retry, RAG retrieves additional passages for
the (at most ``CFG.RETRY_QUERIES_MAX``) claims that failed verification and synthesis re-runs with the
verifier's feedback.

State (``AgentState``): question, routing decision and rationale, evidence, draft, claims with verdicts,
confidence components, abstention, final response, and a step trace with per-node latency.
"""
from __future__ import annotations

import operator
import time
from dataclasses import asdict
from typing import Annotated, Any, Optional, TypedDict

from src import abstain as AB
from src.answer import Answer, Attempt, Policy, run_tool
from src.config import CFG
from src.evidence import Evidence, from_chunk, from_data, from_prediction
from src.verify.verify import CONTRADICTED, EXEMPT, SUPPORTED, UNSUPPORTED


# prediction v2 (branch only): the pre-registered default rule made the interval verifier the default for world
# claims (artifacts/prediction_v2/final_test.json). "typed" remains runnable and is unchanged.
DEFAULT_VERIFIER = "interval"


class AgentState(TypedDict, total=False):
    question: str
    ctx: Any                                               # src.context.ActiveContext (None: corpus-only questions)
    policy: dict
    retrieval: str                                         # src.rag.rerank.MODES (ablations)
    verifier: str                                          # src.verify.verify.VERIFIERS (ablations)
    routing: dict                                          # Routing.to_dict()
    evidence: Annotated[list, operator.add]                # Evidence objects (parallel branches merge)
    tool_errors: Annotated[list, operator.add]
    tool_internal: Annotated[list, operator.add]           # tool failures that are ERRORS (src.errors), not refusals
    trace: Annotated[list, operator.add]                   # [{"node", "latency_s", ...}]
    premise: Optional[dict]
    gates: dict
    pre_abstention: Optional[dict]
    draft: Any                                             # synthesize.Draft
    feedback: str
    claims: list
    verdicts: list
    attempts: Annotated[list, operator.add]                # Attempt dicts
    retries: int
    failed_claims: list
    decision: str
    answer: dict                                           # final Answer.to_dict()


def _timed(name: str):
    def deco(fn):
        def node(state: AgentState) -> dict:
            t = time.perf_counter()
            out = fn(state) or {}
            entry = {"node": name, "latency_s": round(time.perf_counter() - t, 4), **out.pop("_trace", {})}
            out["trace"] = [entry]
            return out
        node.__name__ = name
        return node
    return deco


def _policy(state: AgentState) -> Policy:
    return Policy(**state.get("policy", {}))


# --------------------------------------------------------------------------- nodes
@_timed("router")
def router_node(state: AgentState) -> dict:
    from src.agents.router import route
    r = route(state["question"])
    return {"routing": r.to_dict(), "retries": 0,
            "_trace": {"route": r.route, "llm": r.llm, "grounding_errors": r.grounding_errors, "error": r.error}}


def select_capabilities(state: AgentState) -> list[str]:
    """Conditional edge #1: the router's capability subset (parallel), or straight to PRECHECK."""
    caps = state["routing"].get("capabilities") or ()
    nodes = [{"PREDICTION": "prediction", "RAG": "rag", "DATA_QUERY": "data_query"}[c] for c in caps]
    return nodes or ["precheck"]


@_timed("prediction")
def prediction_node(state: AgentState) -> dict:
    from src.attribution import shapley_conditional
    r = state["routing"]
    bad = [e for e in r["grounding_errors"] if e.startswith("prediction:")]
    if bad:
        return {"tool_errors": [f"prediction: ungrounded arguments: {bad}"], "_trace": {"error": "ungrounded arguments"}}
    try:
        res = run_tool(r["tool_call"], state.get("ctx"))
        attr = shapley_conditional(res)
        ev = from_prediction(res, 1, r["tool_call"], attribution=attr)
        from src.interval_runtime import annotate          # prediction v2: the interval in force, ESS, coverage cell
        iv = annotate(res)
        if iv is not None:
            ev.raw["_interval"] = iv
    except Exception as exc:
        return _tool_failure("prediction", exc)
    from src.evidence import quality_evidence             # the quality record travels with the model's numbers
    q = quality_evidence(res.model_name)
    return {"evidence": [ev] + ([q] if q else []), "_trace": {"tool": r["tool_call"]["tool"],
                                                              "attribution": attr is not None,
                                                              "in_domain": res.in_domain,
                                                              "quality_record": q is not None}}


@_timed("data_query")
def data_query_node(state: AgentState) -> dict:
    from src.data_query import run
    r = state["routing"]
    bad = [e for e in r["grounding_errors"] if e.startswith("data_query:")]
    if bad:
        return {"tool_errors": [f"data_query: ungrounded arguments: {bad}"], "_trace": {"error": "ungrounded arguments"}}
    try:
        ev = from_data(run(r["data_query"], state.get("ctx")), 1)
    except Exception as exc:
        return _tool_failure("data_query", exc)
    return {"evidence": [ev], "_trace": {"op": r["data_query"].get("op")}}


def _tool_failure(tool: str, exc: Exception) -> dict:
    """A tool that raised. A domain refusal (a ValueError: no site, no geometry, a target refused) leaves the evidence
    missing and the retrieval gate abstains, naming it. Anything else (a missing file, a path that exists, a permission,
    a defect) is an ERROR (src.errors): it is recorded apart and the answer becomes a TOOL_ERROR, never an abstention."""
    from src.errors import is_internal
    msg = f"{tool}: {type(exc).__name__}: {exc}"
    out = {"tool_errors": [msg], "_trace": {"error": str(exc)[:200]}}
    if is_internal(exc):
        out["tool_internal"] = [msg]
    return out


@_timed("rag")
def rag_node(state: AgentState) -> dict:
    from functools import partial

    from src.rag import rerank
    mode = state.get("retrieval", "hybrid_rerank")
    search = rerank.search if mode == "hybrid_rerank" else partial(rerank.search, mode=mode)
    if not state.get("retries"):
        hits = search(state["question"])
        return {"evidence": [from_chunk(h, i + 1) for i, h in enumerate(hits)], "_trace": {"chunks": len(hits)}}
    # retry: additional passages for the claims that failed verification
    have = {e.raw.get("chunk_id") for e in state.get("evidence", []) if e.type.value == "doc"}
    n = sum(e.type.value == "doc" for e in state.get("evidence", []))
    new = []
    for claim in state.get("failed_claims", [])[:CFG.RETRY_QUERIES_MAX]:
        for h in search(claim):
            if h["chunk_id"] not in have:
                have.add(h["chunk_id"])
                n += 1
                new.append(from_chunk(h, n))
    return {"evidence": new, "_trace": {"retry": True, "new_chunks": len(new)}}


@_timed("precheck")
def precheck_node(state: AgentState) -> dict:
    if state.get("retries"):
        return {"_trace": {"skipped": "retry"}}
    q, ev, pol = state["question"], state.get("evidence", []), _policy(state)
    gates: dict = {}
    a = None
    if state["routing"].get("error"):
        return {"pre_abstention": {"code": "LLM_UNAVAILABLE", "reason": f"router failed: {state['routing']['error']}"},
                "_trace": {"error": "router"}}
    if state.get("tool_internal"):                         # an ERROR, decided before any abstention gate can count it
        from src.errors import TOOL_ERROR
        return {"pre_abstention": {"code": TOOL_ERROR, "reason": "a tool failed (an error, not an abstention): "
                                   + "; ".join(state["tool_internal"])}, "_trace": {"error": "tool"}}
    if pol.scope_check:
        ok, terms = AB.in_scope(q)
        gates["scope"] = {"in_scope": ok, "terms": terms}
        a = None if ok else AB.scope_abstention(q)
    if a is None and pol.prediction_gate:
        a = AB.prediction_gate(ev)
    premise = None
    if a is None and pol.premise_check:
        from src.premise import check
        pr = check(q, ev)
        premise = pr.to_dict()
        if pr.contradicted is not None:
            a = AB.premise_abstention(pr, ev)
            a.detail["final_sentences"] = AB.premise_sentences(pr)
            a.detail["quoted"] = [w["evidence_id"] for w in pr.contradicting_windows()]
    if a is None and pol.retrieval_gate:
        gates["retrieval"] = AB.retrieval_stats(ev)
        a = AB.retrieval_gate(q, ev)
    if a is not None and state.get("tool_errors"):
        # say WHY the evidence is missing when a routed tool failed (e.g. an argument not written in the question)
        a.reason += f"; a required tool failed: {state['tool_errors']}"
        a.explanation += (" A capability the question needs could not run: "
                          + "; ".join(e.split(": ", 1)[-1] for e in state["tool_errors"]) + ".")
        a.detail["tool_errors"] = state["tool_errors"]
    return {"gates": gates, "premise": premise, "pre_abstention": a.to_dict() if a else None,
            "_trace": {"abstain": a.code if a else None, "route": a.route if a else None}}


@_timed("synthesis")
def synthesis_node(state: AgentState) -> dict:
    from src.synthesize import synthesize
    if state.get("pre_abstention"):
        return {"_trace": {"skipped": "pre-abstention"}}
    d = synthesize(state["question"], state.get("evidence", []), state.get("feedback", ""))
    return {"draft": d, "_trace": {"llm": None if d.llm is None else {"cached": d.llm.cached, "tokens_in": d.llm.tokens_in,
                                                                     "tokens_out": d.llm.tokens_out},
                                   "error": d.error}}


@_timed("verification")
def verification_node(state: AgentState) -> dict:
    from src.verify.extract_claims import extract
    from src.verify.verify import VERIFIERS
    if state.get("pre_abstention") or state["draft"].error:
        return {"claims": [], "verdicts": [], "_trace": {"skipped": True}}
    d, ev = state["draft"], state.get("evidence", [])
    claims = extract(d, state["question"])
    verifier = state.get("verifier", DEFAULT_VERIFIER)
    verdicts = VERIFIERS[verifier](claims, ev) if claims else []
    counted = [v for v in verdicts if v.verdict != EXEMPT]
    share = (sum(v.verdict == UNSUPPORTED for v in counted) / len(counted)) if counted else 0.0
    contradicted = any(v.verdict == CONTRADICTED for v in verdicts)
    passes = verifier == "off" or (bool(claims) and not contradicted and share <= CFG.MAX_UNSUPPORTED_SHARE)
    att = Attempt(draft={"sentences": d.sentences, "insufficient_evidence": d.insufficient_evidence,
                         "premise_contradicted": d.premise_contradicted, "missing": d.missing, "error": d.error,
                         "llm": None if d.llm is None else {"cached": d.llm.cached, "tokens_in": d.llm.tokens_in,
                                                           "tokens_out": d.llm.tokens_out}},
                  claims=[asdict(c) for c in claims], verdicts=[v.to_dict() for v in verdicts],
                  unsupported_share=share, any_contradicted=contradicted, passes=passes)
    return {"claims": claims, "verdicts": verdicts, "attempts": [asdict(att)],
            "_trace": {"claims": len(claims), "supported": sum(v.verdict == SUPPORTED for v in verdicts),
                       "unsupported_share": round(share, 3), "contradicted": contradicted, "passes": passes}}


@_timed("decision")
def decision_node(state: AgentState) -> dict:
    if state.get("pre_abstention"):
        return {"decision": "abstain", "_trace": {"decision": "abstain", "why": "precheck"}}
    d = state["draft"]
    if d.error:
        return {"decision": "abstain", "_trace": {"decision": "abstain", "why": "llm error"}}
    verdicts = state.get("verdicts", [])
    if d.insufficient_evidence and all(v.verdict == EXEMPT for v in verdicts):
        return {"decision": "abstain", "_trace": {"decision": "abstain", "why": "A2 from synthesis"}}
    if any(v.method == "interval_a7" for v in verdicts):        # no retry can create calibration data
        return {"decision": "abstain", "_trace": {"decision": "abstain", "why": "A7 no valid interval",
                                                  "a7": [v.nli for v in verdicts if v.method == "interval_a7"]}}
    att = state["attempts"][-1]
    if not att["passes"]:
        if state.get("retries", 0) < CFG.GRAPH_MAX_RETRIES:
            bad = [v for v in verdicts if v.verdict in (UNSUPPORTED, CONTRADICTED)]
            fb = ("Remove or correct these sentences; each was not supported by the evidence you cited:\n"
                  + "\n".join(f"- \"{v.claim}\" -> {v.verdict} ({v.detail})" for v in bad))
            return {"decision": "retry", "retries": state.get("retries", 0) + 1, "feedback": fb,
                    "failed_claims": [v.claim for v in bad], "_trace": {"decision": "retry", "failed": len(bad)}}
        return {"decision": "abstain", "_trace": {"decision": "abstain", "why": "A4 after retry"}}
    return {"decision": "finalize", "_trace": {"decision": "finalize"}}


def choose(state: AgentState) -> str:
    """Conditional edge #2."""
    return state["decision"]


def _answer(state: AgentState) -> Answer:
    ev: list[Evidence] = state.get("evidence", [])
    ans = Answer(question=state["question"], status="answered", evidence=[e.to_dict() for e in ev],
                 policy=state.get("policy", {}), premise=state.get("premise"), gates=state.get("gates", {}))
    ans.attempts = [Attempt(**a) for a in state.get("attempts", [])]
    ans.retried = bool(state.get("retries"))
    return ans


def _sentences(state: AgentState) -> list[dict]:
    keep = {v.claim_id: v for v in state.get("verdicts", []) if v.verdict in (SUPPORTED, EXEMPT)}
    return [{"text": c.text, "evidence_ids": c.cited, "type": c.type, "verdict": keep[c.claim_id].verdict,
             "supported_by": keep[c.claim_id].evidence_id} for c in state.get("claims", []) if c.claim_id in keep]


def _confidence(state: AgentState, ans: Answer, **kw) -> dict:
    from src.confidence import compute
    verdicts = kw.pop("verdicts", [v.to_dict() for v in state.get("verdicts", [])])
    return compute(state.get("evidence", []), verdicts, tool_ok=not state.get("tool_errors"), **kw)


@_timed("finalize")
def finalize_node(state: AgentState) -> dict:
    """Answer, unless a post-verification policy turns it into an abstention (A6 from the draft, A2, A3)."""
    ans, d, pol, ev = _answer(state), state["draft"], _policy(state), state.get("evidence", [])
    ans.final_sentences = _sentences(state)
    ans.premise_contradicted = d.premise_contradicted
    world = [s for s in ans.final_sentences if s["verdict"] == SUPPORTED]
    a = None
    if pol.premise_from_llm and d.premise_contradicted and world:
        a = AB.Abstention(AB.A6, "the synthesis rejected the premise with verified evidence", ans.text, route="llm_prompt",
                          partial_evidence=AB.partial(ev, [s["supported_by"] for s in world]), needed=AB.NEEDED[AB.A6])
    elif d.insufficient_evidence and not (world and pol.partial_answers):
        a = AB.Abstention(AB.A2, "the synthesis reports that the evidence does not cover the question",
                          d.missing or "The evidence does not cover the question.", route="synthesis",
                          partial_evidence=AB.partial(ev), needed=AB.NEEDED[AB.A2])
    elif pol.conflict_check:
        found = AB.conflicts(state.get("claims", []), state.get("verdicts", []), ev)
        ans.gates["conflicts"] = found
        if found:
            a = AB.conflict_abstention(found, ev)
            a.detail["withheld_sentences"] = ans.final_sentences
            ans.final_sentences = []
    if a:
        ans.status, ans.abstain_code, ans.abstain_reason, ans.abstention = "abstained", a.code, a.explanation, a.to_dict()
    else:
        # verified content plus a stated gap ("the evidence does not cover X") is a PARTIAL answer, not an A2
        ans.partial = bool(d.insufficient_evidence)
        ans.missing = d.missing if d.insufficient_evidence else ""
    ans.confidence = _confidence(state, ans)
    out = ans.to_dict()
    sites = sorted({e.site_id for e in ev if getattr(e, "site_id", None)})
    out["site_ids"] = sites
    if sites and out.get("final_sentences") and not any(sid in out["text"] for sid in sites):
        lead = f"Site {', '.join(sites)}: "                     # every answer names its dataset, in the answer itself
        out["final_sentences"][0] = {**out["final_sentences"][0], "text": lead + out["final_sentences"][0]["text"]}
        out["text"] = lead + out["text"]
    return {"answer": out, "_trace": {"status": ans.status, "code": ans.abstain_code, "partial": ans.partial,
                                      "site_ids": sites}}


@_timed("abstain")
def abstain_node(state: AgentState) -> dict:
    ans, ev = _answer(state), state.get("evidence", [])
    pre = state.get("pre_abstention")
    kw: dict = {}
    from src.errors import ERROR_CODES
    if pre and pre.get("code") in ERROR_CODES:
        ans.status, ans.abstain_code, ans.abstain_reason = "error", pre["code"], pre["reason"]
    elif pre:
        ans.status, ans.abstain_code, ans.abstain_reason, ans.abstention = "abstained", pre["code"], pre["explanation"], pre
        if pre["code"] == AB.A6:
            ans.premise_contradicted = True
            ans.final_sentences = pre["detail"]["final_sentences"]
            kw = {"verdicts": [], "supporting_ids": pre["detail"]["quoted"],
                  "verification_override": pre["detail"]["contradiction"]}
    elif state["draft"].error:
        ans.status, ans.abstain_code, ans.abstain_reason = "error", "LLM_UNAVAILABLE", f"Synthesis failed: {state['draft'].error}"
    elif state["draft"].insufficient_evidence and all(v.verdict == EXEMPT for v in state.get("verdicts", [])):
        d = state["draft"]
        a = AB.Abstention(AB.A2, "the synthesis reports that the evidence does not cover the question",
                          d.missing or "The evidence does not cover the question.", route="synthesis",
                          partial_evidence=AB.partial(ev), needed=AB.NEEDED[AB.A2])
        ans.status, ans.abstain_code, ans.abstain_reason, ans.abstention = "abstained", a.code, a.explanation, a.to_dict()
        ans.final_sentences = _sentences(state)
    elif any(v.method == "interval_a7" for v in state.get("verdicts", [])):
        a7 = [v.nli for v in state["verdicts"] if v.method == "interval_a7"]
        a = AB.Abstention(AB.A7, "no valid conformal interval for this query's conditions",
                          "A number in the draft states the predicted quantity, but too few comparable calibration "
                          "observations exist to issue an interval at the stated level, so the claim can be neither "
                          "verified nor refuted.", route="interval_verifier",
                          partial_evidence=AB.partial(ev), needed=AB.NEEDED[AB.A7],
                          detail={"a7": a7, "ess": [x.get("ess") for x in a7],
                                  "ess_threshold": a7[0].get("ess_threshold"), "level": a7[0].get("level")})
        ans.status, ans.abstain_code, ans.abstain_reason, ans.abstention = "abstained", a.code, a.explanation, a.to_dict()
        ans.final_sentences = _sentences(state)
    else:
        a = AB.Abstention(AB.A4, "claims failed verification after one retry",
                          "The draft answer contained claims that could not be verified against the evidence, and one "
                          "retry (more retrieval plus re-synthesis) did not fix it.", route="verification",
                          partial_evidence=AB.partial(ev), needed=AB.NEEDED[AB.A4])
        ans.status, ans.abstain_code, ans.abstain_reason, ans.abstention = "abstained", a.code, a.explanation, a.to_dict()
        ans.final_sentences = _sentences(state)
    ans.confidence = _confidence(state, ans, **kw)
    return {"answer": ans.to_dict(), "_trace": {"status": ans.status, "code": ans.abstain_code}}


# --------------------------------------------------------------------------- graph
def build():
    from langgraph.graph import END, START, StateGraph
    g = StateGraph(AgentState)
    for name, fn in (("router", router_node), ("prediction", prediction_node), ("rag", rag_node),
                     ("data_query", data_query_node), ("precheck", precheck_node), ("synthesis", synthesis_node),
                     ("verification", verification_node), ("decision", decision_node), ("finalize", finalize_node),
                     ("abstain", abstain_node)):
        g.add_node(name, fn)
    g.add_edge(START, "router")
    g.add_conditional_edges("router", select_capabilities, ["prediction", "rag", "data_query", "precheck"])
    for n in ("prediction", "rag", "data_query"):
        g.add_edge(n, "precheck")
    g.add_edge("precheck", "synthesis")
    g.add_edge("synthesis", "verification")
    g.add_edge("verification", "decision")
    g.add_conditional_edges("decision", choose, {"finalize": "finalize", "retry": "rag", "abstain": "abstain"})
    g.add_edge("finalize", END)
    g.add_edge("abstain", END)
    return g.compile()


_GRAPH = None


def run(question: str, policy: Policy = Policy(), retrieval: str = "hybrid_rerank", verifier: str = None,
        ctx=None) -> dict:
    """Run the graph once for the site named by ``ctx`` (an ActiveContext; None answers from the shared corpus only,
    and any site-scoped tool the router picks fails). Returns {"answer", "routing", "trace", "tool_errors", "site_id"}."""
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build()
    t = time.perf_counter()
    verifier = verifier or DEFAULT_VERIFIER
    s = _GRAPH.invoke({"question": question, "policy": policy.to_dict(), "retrieval": retrieval, "verifier": verifier,
                       "ctx": ctx}, {"recursion_limit": 25})
    return {"answer": s["answer"], "routing": s["routing"], "trace": s.get("trace", []),
            "site_id": getattr(ctx, "site_id", None),
            "tool_errors": s.get("tool_errors", []), "tool_internal": s.get("tool_internal", []),
            "retries": s.get("retries", 0),
            "total_s": round(time.perf_counter() - t, 3)}
