"""Phase 7 systems and ablation configurations, all returning one result shape.

Systems (test split):
    llm_only   the question straight to the LLM: no retrieval, no tools.
    rag_llm    retrieve -> synthesise: no verification, confidence, abstention policy or routing.
    proposed   the full graph.

Ablations (fixed 30-question dev subset), each the full system minus one thing:
    no_verification           every drafted claim accepted; no retry, no A3 (it needs verified claims)
    no_reranking              fused top-5; the A2 gate cannot apply (it thresholds a reranker probability)
    dense_only                no BM25 fusion; reranking kept
    no_claim_type_routing     one NLI verifier for every claim
    no_confidence_abstention  the three gates driven by confidence signals off: A1 (prediction reliability),
                              A2 (retrieval relevance), A3 (corroboration). A4, A5 and A6 stay.

Result: {status, outcome, abstain_code, answer, missing, citations, premise_rejected, sentences, evidence,
route, confidence, retries, graph}. ``outcome`` is answered | partial | abstained | error. An A6 rejection
counts as abstained (it is an abstention code) and is also reported as a premise rejection.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.answer import Policy
from src.evidence import Evidence
from src.llm import generate

LLM_ONLY_SYSTEM = ("You answer questions about solar photovoltaic (PV) systems and renewable energy. Answer concisely, "
                   "in at most 6 sentences of plain language. If you do not know, say so.")


@dataclass(frozen=True)
class Config:
    name: str
    removed: str = ""
    policy: Policy = field(default_factory=Policy)
    retrieval: str = "hybrid_rerank"
    verifier: str = "typed"


FULL = Config("full")
ABLATIONS = (
    Config("no_verification", "verification", Policy(conflict_check=False), verifier="off"),
    Config("no_reranking", "reranking", retrieval="hybrid"),
    Config("dense_only", "hybrid retrieval (dense only)", retrieval="dense_rerank"),
    Config("no_claim_type_routing", "claim-type routing", verifier="uniform"),
    Config("no_confidence_abstention", "confidence-based abstention",
           Policy(prediction_gate=False, retrieval_gate=False, conflict_check=False)),
)
SYSTEMS = ("llm_only", "rag_llm", "proposed")


def _citations(sentences: list[dict], evidence: list[dict]) -> list[dict]:
    ids = dict.fromkeys(i for s in sentences for i in (*(s.get("evidence_ids") or []), s.get("supported_by")) if i)
    by_id = {e["evidence_id"]: e for e in evidence}
    return [{"evidence_id": i, "source_ref": by_id[i]["source_ref"], "text": by_id[i]["content"]}
            for i in ids if i in by_id]


def _result(**kw) -> dict:
    base = {"status": "answered", "outcome": "answered", "abstain_code": None, "answer": "", "missing": "",
            "citations": [], "premise_rejected": False, "sentences": [], "evidence": [], "route": None,
            "confidence": {}, "retries": 0, "error": None, "graph": None}
    return {**base, **kw}


def llm_only(question: str) -> dict:
    r = generate(question, system=LLM_ONLY_SYSTEM, purpose="llm_only")
    if not r.ok:
        return _result(status="error", outcome="error", error=r.error)
    return _result(answer=r.text.strip())


def rag_llm(question: str) -> dict:
    """The standard pipeline. Its outcome comes from the draft's own flags; nothing is checked."""
    from src.evidence import from_chunk
    from src.rag import rerank
    from src.synthesize import synthesize
    from src.verify.extract_claims import classify

    evidence: list[Evidence] = [from_chunk(h, i + 1) for i, h in enumerate(rerank.search(question))]
    ev = [e.to_dict() for e in evidence]
    d = synthesize(question, evidence)
    if d.error:
        return _result(status="error", outcome="error", error=d.error, evidence=ev)
    content = [s for s in d.sentences if classify(s["text"], question)[0] != "META"]
    status = outcome = "answered"
    if d.insufficient_evidence:
        if content:
            outcome = "partial"
        else:
            status = outcome = "abstained"
    return _result(status=status, outcome=outcome, missing=d.missing, evidence=ev, sentences=d.sentences,
                   answer=" ".join(s["text"] for s in d.sentences) or d.missing,
                   citations=_citations(d.sentences, ev),
                   premise_rejected=bool(d.premise_contradicted and content))


# The benchmark's questions were written about one site's record (a fact about the benchmark, not a default for the
# system): every benchmark run names it explicitly.
BENCHMARK_SITE_ID = "hit_2010"


def graph_system(question: str, cfg: Config = FULL, site_id: str = BENCHMARK_SITE_ID) -> dict:
    from src.agents.graph import run
    from src.context import for_site
    out = run(question, cfg.policy, retrieval=cfg.retrieval, verifier=cfg.verifier, ctx=for_site(site_id))
    a = out["answer"]
    outcome = "partial" if a["status"] == "answered" and a["partial"] else a["status"]
    return _result(status=a["status"], outcome=outcome, abstain_code=a["abstain_code"],
                   answer=a["text"] or a["abstain_reason"], missing=a["missing"], sentences=a["final_sentences"],
                   evidence=a["evidence"], citations=_citations(a["final_sentences"], a["evidence"]),
                   premise_rejected=a["abstain_code"] == "A6_FALSE_PREMISE", route=out["routing"],
                   confidence=a["confidence"], retries=out["retries"],
                   error=a["abstain_reason"] if a["status"] == "error" else None, graph=out)


def execute(name: str, question: str) -> dict:
    if name == "llm_only":
        return llm_only(question)
    if name == "rag_llm":
        return rag_llm(question)
    cfg = {"proposed": FULL, "full": FULL, **{c.name: c for c in ABLATIONS}}[name]
    return graph_system(question, cfg)
