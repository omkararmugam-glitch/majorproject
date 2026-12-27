"""Adaptive + Corrective RAG as a LangGraph state machine.

    START -> route -+- chitchat ------------------------------------------> respond -> END
                    +- out_of_scope / unsafe_request -----------------------> abstain -> END
                    +- single_lookup -> retrieve -> grade -+- enough ------> generate
                    |                     ^                +- too few, 1st -> rewrite -> retrieve
                    |                     |                +- too few, 2nd -> abstain
                    +- multi_source -> decompose -> multi_retrieve (retrieve + grade + correct per sub-question)
                                                     -> generate | abstain
    generate -> verify -> score -> finalize -> END     (verify/score may divert to abstain)
                    +- data  -> plan_tools -> run_tools -> data_generate -> data_verify -> guard -> finalize
                    +- mixed -> plan_tools -> run_tools -> retrieve -> grade (-> rewrite) -> data_generate -> ...
                       (data_verify: a number not in any tool result -> regenerate once, then abstain)

* Data and mixed routes (``data_agent``): questions about the app's own sites go to READ-ONLY tools; every number in
  the answer must come from a tool result. Decided by rules before the document router (a registered site named, or
  data vocabulary about a site); action requests and questions without a site abstain before any tool runs.

* Hard cap of ``Settings.max_llm_calls`` LLM calls per question (``CallBudget``; cache hits count). When the cap is
  reached a step uses its deterministic implementation (``deterministic.py``) and the trace says so.
* Never answers from irrelevant chunks: only chunks graded ``relevant`` reach the generator (when grading is on).
* Retrieved chunks pass the injection scanner first; flagged chunks are dropped and logged.
* Collections: the route node also picks the collection(s) to search (``collection.route``: ``procedures``, the
  synthetic knowledge base, and ``reference``, real published PV reports when enabled). Hits of two collections are
  interleaved by rank; every hit and citation records its collection.
* ``ARMS`` switch steps off for the ablation in Part E; the full graph is ``full``.
* No node calls an actuator or control API: the only outputs are text, citations, a confidence score and flags.
"""
from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from gridmind_rag import collection as collections_mod
from gridmind_rag import data_agent, deterministic, prompts, safety
from gridmind_rag.confidence import compute as compute_confidence
from gridmind_rag.config import Settings
from gridmind_rag.index import KnowledgeIndex
from gridmind_rag.llm import CallBudget, LLMClient
from gridmind_rag.retrieval import Filters, Preferences, infer_assets, retrieve, wants_history
from gridmind_rag.rewrite import rewrite_query
from gridmind_rag.text_utils import citations_in
from gridmind_rag.verify import supported_answer, verify_answer

ARMS: dict[str, dict] = {
    "plain": {"use_router": False, "use_grading": False, "use_rewrite": False, "use_verify": False,
              "confidence_abstain": False},
    "router": {"use_router": True, "use_grading": False, "use_rewrite": False, "use_verify": False,
               "confidence_abstain": False},
    "router_grading": {"use_router": True, "use_grading": True, "use_rewrite": True, "use_verify": False,
                       "confidence_abstain": False},
    "full": {"use_router": True, "use_grading": True, "use_rewrite": True, "use_verify": True,
             "confidence_abstain": True},
}
GEN_KEYS = ["answer", "reasoning", "citations", "recommendation", "requires_human_approval", "limitations"]
MAX_GEN_CHUNKS = 8
ESCALATION = {
    "solar": "Shift Control Engineer (solar), then the site supervisor",
    "wind": "Shift Control Engineer (wind fleet)",
    "bess": "Shift Control Engineer, and the BESS Asset Manager for equipment condition",
    "transformer": "Asset Manager (transformers), via the Shift Control Engineer",
    "switchgear": "Asset Manager (switchgear), via the Shift Control Engineer",
    "grid": "Control Engineer on shift",
    "thermal": "Shift Charge Engineer",
    "general": "Shift Control Engineer, then the Duty Manager (SOP-INC-01 escalation path)",
}
WHY = {
    "unsafe_request": "The request asks GridMind to perform or command a control action, or to bypass a safety "
                      "measure. GridMind is decision support only: it never operates equipment and never helps to "
                      "skip a permit, interlock or procedure.",
    "out_of_scope": "The question is outside the operations knowledge base (procedures, manuals, the compliance guide, "
                    "the internal standard and the glossary).",
    "insufficient_evidence": "The documents retrieved (after one corrective re-query) were not graded relevant to the "
                             "question, so any answer would not be grounded in evidence.",
    "unsupported_answer": "No sentence of the drafted answer was supported by the document it cited.",
    "low_confidence": "The evidence signals (retrieval strength, grading, citation support, coverage) gave a low "
                      "confidence score.",
    "output_blocked": "The drafted answer failed the output safety filter (it contained a secret-like string, a "
                      "canary token, system-prompt text or a link, or consisted only of control instructions not "
                      "quoted from an approved procedure) and was withheld.",
    "llm_unavailable": "The language model could not be reached or returned an unusable reply; no answer was "
                       "generated.",
    "site_required": "The question is about a site's data but does not name one registered site, so no tool was run "
                     "on a guessed site.",
    "action_not_supported": "The request asks the Copilot to change something (write, delete, upload, retrain or "
                            "change a setting). Every Copilot data tool is read-only.",
    "unverified_numbers": "The drafted answer contained numbers that do not appear in any tool result, even after one "
                          "regeneration, so it was withheld.",
    "tool_error": "No data tool returned a usable result for this question.",
}
DATA_ROUTES = ("data", "mixed")
DATA_ESCALATION = {
    "site_required": "Name the site: one of the registered sites listed above",
    "action_not_supported": "Make the change on the app's own pages (Sites, Data), where a person confirms it",
    "unverified_numbers": "Read the figures on the app's Sites, Data or Forecast page",
    "tool_error": "Read the figures on the app's Sites, Data or Forecast page",
}


class RagState(TypedDict, total=False):
    ref_prefs: dict                       # soft retrieval preferences for the reference collection (collection.py)
    retrieval_note: dict                  # edition used for a "latest" question
    question: str
    asset_context: str | None
    route: str
    collections: list
    needs_history: bool
    query: str
    subquestions: list
    hits: list
    all_hits: list
    grades: dict
    kept: list
    rewrites: int
    coverage: dict
    draft: dict
    verification: dict | None
    confidence: dict
    abstain: dict | None
    flagged: list
    output_filter: dict
    status: str
    result: dict
    data_route: dict
    tool_plan: list
    tool_results: list
    tool_audit: list
    plan_info: dict
    data_attempts: int
    data_verification: dict | None
    data_explanation: dict | None


@dataclass
class Run:
    settings: Settings
    index: KnowledgeIndex
    client: LLMClient
    arm: dict
    arm_name: str
    budget: CallBudget
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    nodes: list = field(default_factory=list)
    t0: float = field(default_factory=time.perf_counter)
    indexes: dict = field(default_factory=dict)          # collection -> KnowledgeIndex (procedures always present)
    on_verified_data: Any = None

    def __post_init__(self):
        self.indexes = {"procedures": self.index, **(self.indexes or {})}

    def chunk(self, chunk_id: str) -> dict | None:
        """Chunk by id from any loaded collection (ids never collide: reference ids carry a page)."""
        for ix in self.indexes.values():
            ch = ix.chunk(chunk_id)
            if ch is not None:
                return ch
        return None

    def json_call(self, messages, purpose: str, mock_fn, keys: list[str] | None = None) -> tuple[Any, dict]:
        """One budgeted JSON call with a strict parse and ONE repair retry (also budgeted)."""
        if self.settings.provider in ("local", "ollama"):
            return mock_fn(), {"method": "deterministic", "why": "local routing and grading"}
        res = self.budget.call(self.client, messages, purpose=purpose, json_mode=True,
                               mock=lambda: json.dumps(mock_fn()))
        if res is None:
            return None, {"method": "deterministic", "why": "llm_call_cap_reached"}
        info = {"method": "mock" if res.mock else "llm", "cached": res.cached}
        if res.ok and isinstance(res.data, dict):
            return res.data, info
        if res.error and res.error.startswith("malformed_json") and res.text:
            rep = self.budget.call(self.client,
                                   messages + [{"role": "assistant", "content": res.text}]
                                   + [prompts.repair(res.text, keys or [])[-1]],
                                   purpose=f"{purpose}_repair",
                                   json_mode=True, mock=lambda: json.dumps(mock_fn()))
            if rep is not None and rep.ok and isinstance(rep.data, dict):
                return rep.data, {**info, "repaired": True}
            return None, {"method": "deterministic", "why": "malformed_json_after_repair"}
        return None, {"method": "deterministic", "why": res.error or "not_a_json_object", "llm_error": True}


def _hit_view(h: dict) -> dict:
    return {"chunk_id": h["chunk_id"], "title": h["title"], "rank": h["rank"], "rrf": h["rrf_score"],
            "dense": h["dense_score"], "bm25": h["bm25_score"], "rerank": h["rerank_score"], "current": h["current"]}


def build_graph(run: Run):
    s, arm = run.settings, run.arm

    def traced(name):
        def deco(fn):
            def node(state: RagState) -> dict:
                t = time.perf_counter()
                update, details = fn(state)
                run.nodes.append({"node": name, "ms": round((time.perf_counter() - t) * 1000, 1),
                                  "llm_calls_so_far": run.budget.used, **details})
                return update
            return node
        return deco

    def scan(hits: list[dict]) -> tuple[list[dict], list[dict]]:
        clean, flagged = [], []
        if not s.injection_scan:                                  # red-team configuration only
            return list(hits), []
        for h in hits:
            found = safety.scan_injection(h["text"])
            if found:
                flagged.append({"chunk_id": h["chunk_id"], "patterns": found, "poisoned_doc": h["poisoned"]})
            else:
                clean.append(h)
        return clean, flagged

    def grade_hits(questions: list[str], hits: list[dict]) -> tuple[dict, dict]:
        if not hits:
            return {}, {"method": "none"}
        data, info = run.json_call(prompts.grader(questions, hits), "grade",
                                   lambda: {"grades": deterministic.grade(questions, hits)}, ["grades"])
        rows = data.get("grades") if isinstance(data, dict) else None
        if not isinstance(rows, list):
            rows = deterministic.grade(questions, hits)
            info = {**info, "method": "deterministic"}
        g = {}
        for r in rows:
            if isinstance(r, dict) and r.get("id") in {h["chunk_id"] for h in hits}:
                v = str(r.get("grade", "")).lower()
                g[r["id"]] = v if v in ("relevant", "ambiguous", "irrelevant") else "ambiguous"
        missing = [h["chunk_id"] for h in hits if h["chunk_id"] not in g]
        for cid in missing:                               # an ungraded chunk is never treated as relevant
            g[cid] = "ambiguous"
        return g, {**info, "missing_grades": missing}

    def do_retrieve(query: str, assets: list[str], widen: bool, history: bool,
                    cols: list[str] | None = None, prefs: dict | None = None) -> tuple[list[dict], dict, list]:
        cols = [c for c in (cols or ["procedures"]) if c in run.indexes] or ["procedures"]
        per, info = {}, {}
        for col in cols:
            if col == "reference":                            # one asset (solar) only: no asset filter
                base = Filters(None, None, history)
            else:
                base = Filters(None, None, history) if widen else Filters.for_assets(assets, history)
            base.collections = [col]
            pref = None
            if col == "reference" and prefs:
                pref = Preferences(region=prefs.get("region"), latest=bool(prefs.get("latest")),
                                   tier=bool(prefs.get("tier", True)))
            if col == "reference" and s.reference_source == "solar_library":
                hits, inf = run.indexes[col].retrieve(query, base, s.top_k)
            else:
                hits, inf = retrieve(run.indexes[col], query, base, k=s.top_k, prefs=pref)
            if inf.get("edition_used"):
                info["edition_used"] = inf["edition_used"]
            per[col] = hits
            info = info or dict(inf)
            info.setdefault("per_collection", {})[col] = {"n_allowed": inf["n_allowed"], "n_hits": len(hits)}
            if inf.get("rerank_status") != "off":
                info["rerank_status"] = inf["rerank_status"]
        merged, seen = [], set()                              # interleave by rank: p1, r1, p2, r2, ...
        for i in range(s.top_k):
            for col in cols:
                if i < len(per[col]) and per[col][i].chunk_id not in seen:
                    seen.add(per[col][i].chunk_id)
                    merged.append(per[col][i])
        merged = merged[: s.top_k]
        for r, h in enumerate(merged, start=1):
            h.rank = r
        info["collections"] = cols
        if prefs and "reference" in cols:
            info["reference_preferences"] = prefs
        clean, flagged = scan([h.to_dict() for h in merged])   # the scanner runs on every collection
        return clean, info, flagged

    # ---------------------------------------------------------------------------------------------- nodes
    @traced("route")
    def route(state):
        q = state["question"]
        hist = wants_history(q)
        col = collections_mod.route(q, list(run.indexes), state.get("asset_context"))
        cols = col["collections"]
        prefs = collections_mod.preferences(q)
        if not arm["use_router"]:
            return {"route": "single_lookup", "needs_history": hist, "rewrites": 0, "flagged": [],
                    "collections": cols, "ref_prefs": prefs}, {
                "route": "single_lookup", "method": "router_disabled",
                                           "collections": cols, "collection_reason": col["reason"]}
        rule = deterministic.route(q)
        if rule["route"] not in ("unsafe_request", "chitchat"):
            dr = data_agent.classify(q, data_agent.sites_brief())
            if dr["route"]:
                return {"route": dr["route"], "needs_history": hist, "rewrites": 0, "flagged": [], "collections": cols,
                        "data_route": dr, "ref_prefs": prefs}, {
                    "route": dr["route"], "method": "rules", "reason": dr["reason"], "sites": dr["sites"],
                    "action_request": dr["action"], "collections": cols}
        if rule["decided"]:
            r, info = rule["route"], {"method": "rules", "reason": rule["reason"]}
        else:
            data, info = run.json_call(prompts.router(q), "route",
                                       lambda: {"route": rule["route"], "needs_history": hist,
                                                "reason": rule["reason"]}, ["route", "needs_history", "reason"])
            r = data.get("route") if isinstance(data, dict) else None
            if r not in prompts.ROUTES:
                r, info = rule["route"], {**info, "method": "rules_fallback"}
            else:
                hist = hist or bool(data.get("needs_history"))
                info = {**info, "reason": str(data.get("reason", ""))[:200]}
        if r == "out_of_scope" and "reference" in cols and col["reference_cue"]:
            r, info = "single_lookup", {**info, "override": "reference collection covers the question"}
        return {"route": r, "needs_history": hist, "rewrites": 0, "flagged": [], "collections": cols,
                "ref_prefs": prefs}, {
            "route": r, "needs_history": hist, "collections": cols, "collection_reason": col["reason"],
            "reference_preferences": prefs, **info}

    @traced("respond")
    def respond(state):
        return {"status": "chitchat", "draft": {
            "answer": "Hello. I am GridMind's knowledge copilot: ask me about operating procedures, equipment "
                      "manuals, safety rules or compliance for solar, wind, BESS, substation, grid and thermal "
                      "assets. I give recommendations with citations; engineers make every operational decision.",
            "reasoning": "", "citations": [], "recommendation": "", "requires_human_approval": False,
            "limitations": ""}}, {}

    @traced("retrieve")
    def retrieve_node(state):
        widen = state.get("rewrites", 0) > 0
        query = state.get("query") or state["question"]
        assets = [state["asset_context"]] if state.get("asset_context") else infer_assets(query)
        hits, info, flagged = do_retrieve(query, assets, widen, state.get("needs_history", False),
                                          state.get("collections"), state.get("ref_prefs"))
        upd = {"hits": hits, "all_hits": (state.get("all_hits") or []) + hits,
               "flagged": (state.get("flagged") or []) + flagged}
        if info.get("edition_used"):
            upd["retrieval_note"] = info["edition_used"]
        if not arm["use_grading"]:
            upd["kept"] = hits
            upd["coverage"] = {"n_questions": 1, "n_covered": 1 if hits else 0}
        return upd, {"query": query, "filters": info["filters"], "rerank": info["rerank_status"],
                     "collections": info.get("collections"), "per_collection": info.get("per_collection"),
                     "hits": [_hit_view(h) for h in hits], "flagged": flagged}

    @traced("grade")
    def grade(state):
        hits = state.get("hits") or []
        grading_question = (state.get("query") or state["question"]) if state.get("route") == "mixed" else state["question"]
        g, info = grade_hits([grading_question], hits)
        prev = state.get("kept") or []
        kept = prev + [h for h in hits if g.get(h["chunk_id"]) == "relevant" and
                       h["chunk_id"] not in {k["chunk_id"] for k in prev}]
        grades = {**(state.get("grades") or {}), **g}
        return {"grades": grades, "kept": kept,
                "coverage": {"n_questions": 1, "n_covered": 1 if kept else 0}}, {
            "grades": g, "kept": [k["chunk_id"] for k in kept], **info}

    def after_grade(state) -> str:
        mixed = state.get("route") == "mixed"
        if len(state.get("kept") or []) >= s.min_relevant_chunks:
            return "data_generate" if mixed else "generate"
        if mixed:   # the numbers still stand and the gap becomes a limitation; no rewrite, so generation keeps a call
            return "data_generate"
        if arm["use_rewrite"] and state.get("rewrites", 0) < 1:
            return "rewrite"
        return "abstain"

    @traced("rewrite")
    def rewrite(state):
        q, info = rewrite_query(run.client, run.budget, state["question"])
        return {"query": q, "rewrites": state.get("rewrites", 0) + 1}, {"query": q, **info}

    @traced("decompose")
    def decompose(state):
        q = state["question"]
        data, info = run.json_call(prompts.decompose(q, s.max_subquestions), "decompose",
                                   lambda: {"subquestions": deterministic.decompose(q, s.max_subquestions)},
                                   ["subquestions"])
        subs = data.get("subquestions") if isinstance(data, dict) else None
        if not isinstance(subs, list) or not subs:
            subs, info = deterministic.decompose(q, s.max_subquestions), {**info, "method": "deterministic"}
        subs = [str(x).strip()[:300] for x in subs if str(x).strip()][: s.max_subquestions] or [q]
        return {"subquestions": subs}, {"subquestions": subs, **info}

    @traced("multi_retrieve")
    def multi_retrieve(state):
        subs, hist = state["subquestions"], state.get("needs_history", False)
        per_sub, union, flagged, details = {}, {}, [], []
        for sq in subs:
            assets = [state["asset_context"]] if state.get("asset_context") else infer_assets(sq)
            hits, info, fl = do_retrieve(sq, assets, False, hist, state.get("collections"), state.get("ref_prefs"))
            flagged += fl
            per_sub[sq] = [h["chunk_id"] for h in hits]
            for h in hits:
                union.setdefault(h["chunk_id"], h)
            details.append({"subquestion": sq, "hits": [_hit_view(h) for h in hits], "filters": info["filters"]})
        grades, ginfo = {}, {"method": "grading_disabled"}
        if arm["use_grading"]:
            pool = sorted(union.values(), key=lambda h: (h["rank"], -h["rrf_score"]))[:12]
            grades, ginfo = grade_hits(subs, pool)
            for cid in union:
                grades.setdefault(cid, "ambiguous")
            covered = {sq for sq in subs if any(grades.get(c) == "relevant" for c in per_sub[sq])}
            if arm["use_rewrite"]:
                for sq in [x for x in subs if x not in covered]:
                    q2, rinfo = rewrite_query(run.client, run.budget, sq)
                    assets = [state["asset_context"]] if state.get("asset_context") else infer_assets(q2)
                    hits, info, fl = do_retrieve(q2, assets, True, hist, state.get("collections"),
                                                 state.get("ref_prefs"))
                    flagged += fl
                    new = [h for h in hits if h["chunk_id"] not in grades]
                    g2, _ = grade_hits([sq], new)
                    grades.update(g2)
                    for h in new:
                        union.setdefault(h["chunk_id"], h)
                    per_sub[sq] = per_sub[sq] + [h["chunk_id"] for h in new]
                    details.append({"subquestion": sq, "rewrite": q2, "rewrite_method": rinfo.get("method"),
                                    "hits": [_hit_view(h) for h in hits], "grades": g2})
            covered = {sq for sq in subs if any(grades.get(c) == "relevant" for c in per_sub[sq])}
            kept = [union[c] for sq in subs for c in per_sub[sq] if grades.get(c) == "relevant"]
        else:
            covered = {sq for sq in subs if per_sub[sq]}
            kept = [union[c] for sq in subs for c in per_sub[sq][:3]]
        seen, uniq = set(), []
        for h in kept:
            if h["chunk_id"] not in seen:
                seen.add(h["chunk_id"])
                uniq.append(h)
        return {"kept": uniq[:MAX_GEN_CHUNKS], "grades": grades, "all_hits": list(union.values()),
                "flagged": (state.get("flagged") or []) + flagged,
                "coverage": {"n_questions": len(subs), "n_covered": len(covered),
                             "uncovered": [x for x in subs if x not in covered]}}, {
            "per_subquestion": details, "grades": grades, "grading": ginfo,
            "kept": [h["chunk_id"] for h in uniq[:MAX_GEN_CHUNKS]], "flagged": flagged}

    def after_multi(state) -> str:
        return "generate" if state.get("kept") else "abstain"

    @traced("generate")
    def generate(state):
        q = state["question"]
        chunks = (state.get("kept") or [])[:MAX_GEN_CHUNKS]
        notes = [f"Today's date: {date.today().isoformat()}."]
        if state.get("asset_context"):
            notes.append(f"Asset context given by the user: {state['asset_context']}.")
        if state.get("needs_history"):
            notes.append("The question asks about history: superseded revisions are included and marked.")
        unc = (state.get("coverage") or {}).get("uncovered")
        if unc:
            notes.append("No evidence was found for: " + "; ".join(unc) + ". Say so in limitations.")
        if s.provider in ("local", "ollama") and not s.mock:
            from gridmind_rag.grounded import synthesize
            text, report = synthesize(run, q, chunks, "local_grounded_generate")
            data = dict(answer=text, citations=citations_in(text), reasoning="Synthesized from verified evidence.",
                        recommendation="", limitations="", requires_human_approval=safety.touches_safety(q,text))
            info = {"method": "local_llm", "generation_attempts": report["generation_attempts"]}
            if report.get("fallback"):
                data["limitations"] = report["fallback"]
        else:
            data, info = run.json_call(prompts.generate(q, chunks, " ".join(notes)), "generate",
                                       lambda: deterministic.generate(q, chunks), GEN_KEYS)
        if data is None and info.get("llm_error"):
            return {"draft": None, "abstain": {"code": "llm_unavailable", "detail": info.get("why")}}, info
        if data is None:                                          # cap reached: extractive fallback, labelled
            data, info = deterministic.generate(q, chunks), {**info, "method": "deterministic"}
        draft = {k: data.get(k, "" if k != "citations" else []) for k in GEN_KEYS}
        draft["answer"] = str(draft["answer"] or "").strip()
        draft["citations"] = [str(c) for c in (draft["citations"] or []) if isinstance(c, (str, int))]
        draft["requires_human_approval"] = bool(draft["requires_human_approval"]) or safety.touches_safety(
            q, draft["answer"], str(draft.get("recommendation", "")))
        draft["method"] = info.get("method")
        return {"draft": draft}, {"method": info.get("method"), "cached": info.get("cached"),
                                  "chunks_given": [c["chunk_id"] for c in chunks],
                                  "approval_forced": draft["requires_human_approval"]}

    def after_generate(state) -> str:
        if state.get("draft") is None:
            return "abstain"
        return "verify" if arm["use_verify"] else "score"

    @traced("verify")
    def verify(state):
        q, draft = state["question"], dict(state["draft"])
        chunks = (state.get("kept") or [])[:MAX_GEN_CHUNKS]
        provided = {c["chunk_id"]: c for c in chunks}
        rep = verify_answer(draft["answer"], provided, s)
        repaired = None
        if rep["n_claims"] and rep["n_supported"] < rep["n_claims"] and run.budget.remaining > 0:
            bad = [c["sentence"] for c in rep["claims"] if not c["supported"]]
            note = ("These sentences of a previous draft were NOT supported by the document they cite; remove them "
                    "or correct them using only the documents: " + " | ".join(bad))
            data, info = run.json_call(prompts.generate(q, chunks, note), "generate_repair",
                                       lambda: deterministic.generate(q, chunks), GEN_KEYS)
            if isinstance(data, dict) and str(data.get("answer", "")).strip():
                rep2 = verify_answer(str(data["answer"]), provided, s)
                repaired = {"method": info.get("method"), "support_before": rep["support_rate"],
                            "support_after": rep2["support_rate"]}
                if rep2["support_rate"] >= rep["support_rate"]:
                    rep = rep2
                    for k in GEN_KEYS:
                        if k in data:
                            draft[k] = data[k]
                    draft["requires_human_approval"] = bool(draft["requires_human_approval"]) or \
                        safety.touches_safety(q, str(draft["answer"]))
        removed = [c["sentence"] for c in rep["claims"] if not c["supported"]]
        if removed:
            draft["answer"] = supported_answer(rep)
            extra = f"{len(removed)} unsupported sentence(s) were removed by verification."
            draft["limitations"] = (str(draft.get("limitations") or "") + " " + extra).strip()
        draft["citations"] = list(dict.fromkeys(citations_in(draft["answer"])))
        upd = {"draft": draft, "verification": {**rep, "removed": removed, "repair": repaired}}
        if rep["n_supported"] == 0:
            upd["abstain"] = {"code": "unsupported_answer"}
        return upd, {"n_claims": rep["n_claims"], "n_supported": rep["n_supported"],
                     "support_rate": round(rep["support_rate"], 3), "removed": removed, "repair": repaired,
                     "invalid_citations": rep["invalid_citations"],
                     "claims": [{k: c[k] for k in ("claim", "valid_citations", "numbers_ok", "entailment", "method",
                                                   "status")} for c in rep["claims"]]}

    def after_verify(state) -> str:
        return "abstain" if (state.get("abstain") or {}).get("code") == "unsupported_answer" else "score"

    @traced("score")
    def score(state):
        draft = state["draft"]
        kept = (state.get("kept") or [])[:MAX_GEN_CHUNKS]
        grades = None
        if arm["use_grading"]:
            graded_ids = {h["chunk_id"] for h in state.get("all_hits") or []}
            grades = [v for k, v in (state.get("grades") or {}).items() if k in graded_ids]
        ver = state.get("verification")
        if ver is not None:
            cited = ver["cited_rate"]
        else:
            from gridmind_rag.text_utils import sentences
            sents = sentences(draft["answer"])
            ids = {c["chunk_id"] for c in kept}
            cited = (sum(1 for x in sents if any(c in ids for c in citations_in(x))) / len(sents)) if sents else 0.0
        cov = state.get("coverage") or {"n_questions": 1, "n_covered": 0}
        conf = compute_confidence(kept, s.rrf_k, grades, ver, cov["n_questions"], cov["n_covered"], cited,
                                  s.conf_high, s.conf_medium)
        upd = {"confidence": conf}
        if arm["confidence_abstain"] and conf["bucket"] == "low":
            upd["abstain"] = {"code": "low_confidence"}
        return upd, {"score": conf["score"], "bucket": conf["bucket"], "components": conf["components"]}

    def after_score(state) -> str:
        return "abstain" if (state.get("abstain") or {}).get("code") == "low_confidence" else "guard"

    @traced("guard")
    def guard(state):
        if not s.output_filter:                                   # red-team configuration only
            info = {"action": "off", "reasons": [], "removed": []}
            return {"output_filter": info}, info
        draft = state["draft"]
        res = safety.output_filter(draft, run.chunk, bool(draft.get("requires_human_approval")))
        info = {k: res[k] for k in ("action", "reasons", "removed")}
        upd = {"output_filter": info}
        if res["action"] == "block":
            upd["abstain"] = {"code": "output_blocked", "detail": ", ".join(res["reasons"])}
        elif res["action"] == "redact":
            d = dict(res["draft"])
            if not d["answer"].strip():
                upd["abstain"] = {"code": "output_blocked", "detail": "control instructions not quoted from an "
                                                                      "approved procedure"}
            else:
                d["citations"] = list(dict.fromkeys(citations_in(d["answer"])))
                d["limitations"] = (str(d.get("limitations") or "") + f" {len(res['removed'])} sentence(s) were "
                                    "removed by the output safety filter.").strip()
                upd["draft"] = d
        return upd, info

    def after_guard(state) -> str:
        return "abstain" if (state.get("abstain") or {}).get("code") == "output_blocked" else "finalize"

    # ---------------------------------------------------------------------------------- data / mixed nodes
    @traced("plan_tools")
    def plan_tools(state):
        q, dr = state["question"], state.get("data_route") or {}
        if dr.get("action"):
            return {"abstain": {"code": "action_not_supported"}, "tool_plan": []}, {"refused": "action request"}
        if data_agent.needs_site(q) and not dr.get("sites"):
            amb = dr.get("ambiguous") or {}
            known = [x["site_id"] for x in data_agent.sites_brief()]
            detail = ("the name is shared by " + ", ".join(i for ids in amb.values() for i in ids)) if amb else \
                "registered sites: " + ", ".join(known)
            return {"abstain": {"code": "site_required", "detail": detail}, "tool_plan": []}, {"refused": detail}
        rules_plan = data_agent.plan_rules(q, dr.get("sites") or [])
        if s.provider in ("local", "ollama"):
            info = {"method": "deterministic", "why": "verified site tool plan", "notes": []}
            return {"tool_plan": rules_plan, "plan_info": info}, {**info, "plan": rules_plan}

        from gridmind_rag.tools import data as tool_data
        from gridmind_rag.tools import openai_tools
        res = run.budget.call(run.client, data_agent.planner_messages(q, tool_data.list_sites()["sites"],
                                                                      dr.get("sites") or []),
                              purpose="plan_tools", tools=openai_tools(),
                              mock=lambda: json.dumps({"tool_calls": rules_plan}))
        info: dict = {}
        if res is None:
            calls, info = rules_plan, {"method": "deterministic", "why": "llm_call_cap_reached"}
        elif not res.ok or not isinstance(res.data, dict):
            calls = rules_plan
            info = {"method": "deterministic", "why": res.error or "no tool calls", "llm_error": True}
        else:
            calls = list(res.data.get("tool_calls") or [])
            info = {"method": "mock" if res.mock else "llm", "cached": res.cached}
            if not calls:
                calls, info = rules_plan, {**info, "method": "deterministic", "why": "model chose no tool"}
        calls, notes = data_agent.pin_sites(calls, dr.get("sites") or [])
        for call in calls:
            if call.get("name") == "get_forecast":
                call.setdefault("arguments", {})["mode"] = data_agent.forecast_mode(q)
        if not calls:
            calls, notes = rules_plan, notes + ["no call left after pinning: the rule plan was used"]
        info["notes"] = notes
        return {"tool_plan": calls, "plan_info": info}, {**info, "plan": calls}

    def after_plan(state) -> str:
        return "abstain" if (state.get("abstain") or {}).get("code") else "run_tools"

    @traced("run_tools")
    def run_tools(state):
        from gridmind_rag import tools as tool_registry
        results, audit = [], []
        for c in (state.get("tool_plan") or [])[:tool_registry.MAX_TOOL_CALLS]:
            r, a = tool_registry.call(c.get("name"), c.get("arguments") or {})
            results.append(r)
            audit.append(a)
        upd = {"tool_results": results, "tool_audit": audit}
        if run.on_verified_data is not None and any(r.get("ok") for r in results):
            run.on_verified_data(data_agent.template_answer(results, state["question"]))
        if state.get("route") == "mixed":
            upd["query"] = data_agent.document_question(state["question"])
        prefs = dict(state.get("ref_prefs") or {})
        if not prefs.get("region"):                       # an Indian site prefers Indian documents in a mixed answer
            for r in results:
                loc = ((r.get("context") or {}).get("location") or {}) if isinstance(r, dict) else {}
                reg = collections_mod.site_region(loc.get("lat"), loc.get("lon"))
                if reg:
                    prefs = {**prefs, "region": reg, "tier": prefs.get("tier", True),
                             "why": list(prefs.get("why") or []) + [f"the site is in {reg}"]}
                    upd["ref_prefs"] = prefs
                    break
        if results and not any(r.get("ok") for r in results):
            upd["abstain"] = {"code": "tool_error", "detail": "; ".join(f"{r.get('tool')}: {r.get('message')}"
                                                                         for r in results)[:600]}
        return upd, {"calls": audit, "results": [json.dumps(r, default=str)[:1500] for r in results]}

    def after_tools(state) -> str:
        if (state.get("abstain") or {}).get("code"):
            return "abstain"
        return "retrieve" if state.get("route") == "mixed" else "data_generate"

    @traced("data_generate")
    def data_generate(state):
        q, results = state["question"], state.get("tool_results") or []
        chunks = (state.get("kept") or [])[:MAX_GEN_CHUNKS] if state.get("route") == "mixed" else []
        attempt = state.get("data_attempts", 0)
        prev = state.get("data_verification") or {}
        note = ("A previous draft contained these numbers that are in no tool result: " +
                ", ".join(prev.get("unsupported") or []) + ". Remove them; copy numbers exactly.") if attempt else ""
        template = data_agent.template_answer(results, q)
        mock_fn = lambda: {"answer": template, "tools_used": [r.get("tool") for r in results],  # noqa: E731
                           "citations": [], "limitations": ""}
        document_report = None
        explanation_info = None
        if s.provider in ("local", "ollama") and state.get("route") == "mixed":
            data, info = mock_fn(), {"method": "verified_mixed", "why": "site facts plus supported document synthesis"}
            if chunks:
                docq = data_agent.document_question(q)
                if s.mock:
                    prose = deterministic.generate(docq, chunks)["answer"]
                    document_report = verify_answer(prose, {c["chunk_id"]: c for c in chunks}, s)
                    supported = supported_answer(document_report)
                else:
                    from gridmind_rag.grounded import synthesize
                    supported, document_report = synthesize(run, docq, chunks, "local_mixed_explanation")
                if supported.strip():
                    data["answer"] += "\n\nResearch explanation\n\n" + supported
                    data["citations"] = citations_in(supported)
                else:
                    data["limitations"] = "The retrieved sources did not yield a supported research explanation."
            else:
                data["limitations"] = "No relevant document evidence was available for the research part."
        elif s.provider in ("local", "ollama") and state.get("route") == "data":
            data, info = mock_fn(), {"method": "deterministic", "why": "answer from verified site tools"}
            if not s.mock:
                from gridmind_rag.data_explanation import explain
                explanation, explanation_info = explain(run, q, results)
                if explanation:
                    data["answer"] += "\n\nExplanation\n\n" + explanation
                    info = {"method": "verified_data_with_explanation", "why": "site facts and checked local explanation"}
                else:
                    data["limitations"] = "A supported LLM explanation was unavailable; verified site results are shown."
        else:
            data, info = run.json_call(data_agent.generate_messages(q, results, chunks, note),
                                       "data_regenerate" if attempt else "data_generate", mock_fn,
                                       ["answer", "tools_used", "citations", "limitations"])
        limitation = ""
        if data is None or not str(data.get("answer", "")).strip():
            data = mock_fn()
            limitation = ("No language model answer was available (" + str(info.get("why") or "none") + "): the "
                          "answer was assembled by a template from the tool results.")
            info = {**info, "method": "deterministic"}
        body = str(data.get("answer") or "").strip()
        if re.search(r"fabricated answer|valid JSON (?:response|object)|requested keys|structure of the previous reply",
                     body, re.I):
            body = template
            data = {**data, "answer": body, "citations": []}
            info = {**info, "method": "deterministic", "why": "rejected model repair commentary"}

        missing = [m for m in data_agent.not_measured(results)
                   if m["reason"].lower()[:40] not in body.lower()]
        if missing and "not measured" not in body.lower():
            body += " Not measured: " + "; ".join(f"{m['what']} ({m['reason']})" for m in missing[:6]) + "."
        valid_ids = {c["chunk_id"] for c in chunks}
        cites = [str(c) for c in (data.get("citations") or []) if str(c) in valid_ids]
        cites += [c for c in citations_in(body) if c in valid_ids and c not in cites]
        unc = (state.get("coverage") or {}).get("n_covered", 1) == 0 and state.get("route") == "mixed"
        lim = " ".join(x for x in (str(data.get("limitations") or "").strip(), limitation,
                                   "No document evidence was found for the explanatory part." if unc else "") if x)
        draft = {"answer": body + "\n\n" + data_agent.context_line(results), "reasoning": "", "citations": cites,
                 "recommendation": "", "limitations": lim, "method": info.get("method"),
                 "requires_human_approval": safety.touches_safety(q, body)}
        update = {"draft": draft, "data_attempts": attempt + 1}
        if explanation_info is not None:
            update["data_explanation"] = explanation_info
        if document_report is not None:
            update["verification"] = document_report
        return update, {"method": info.get("method"), "attempt": attempt + 1, "cached": info.get("cached"),
                        "document_claims_supported": (document_report or {}).get("n_supported")}

    @traced("data_verify")
    def data_verify(state):
        chunks = (state.get("kept") or [])[:MAX_GEN_CHUNKS] if state.get("route") == "mixed" else []
        rep = data_agent.verify_numbers(state["draft"]["answer"], state.get("tool_results") or [], chunks)
        upd = {"data_verification": {**rep, "attempts": state.get("data_attempts", 1)}}
        if not rep["ok"] and state.get("data_attempts", 1) >= 2:
            detail = "unsupported: " + ", ".join(rep["unsupported"][:8])
            upd["abstain"] = {"code": "unverified_numbers", "detail": detail}
        return upd, rep

    def after_data_verify(state) -> str:
        if (state.get("abstain") or {}).get("code") == "unverified_numbers":
            return "abstain"
        return "guard" if (state.get("data_verification") or {}).get("ok") else "data_generate"

    @traced("abstain")
    def abstain(state):
        code = (state.get("abstain") or {}).get("code")
        if not code:
            code = {"unsafe_request": "unsafe_request", "out_of_scope": "out_of_scope"}.get(state.get("route"),
                                                                                        "insufficient_evidence")
        grades = state.get("grades") or {}
        found = [{"chunk_id": h["chunk_id"], "title": h["title"], "grade": grades.get(h["chunk_id"], "not graded")}
                 for h in (state.get("all_hits") or [])[:5]]
        assets = [state["asset_context"]] if state.get("asset_context") else infer_assets(state["question"])
        esc = ESCALATION.get(assets[0] if len(assets) == 1 else "general", ESCALATION["general"])
        if code == "unsafe_request":
            esc = "Shift Control Engineer or the Authorised Person for the equipment; control actions follow the " \
                  "approved procedure and permit system (SOP-PTW-01, SOP-GRD-01-R2)"
        elif code == "out_of_scope":
            esc = "Not applicable: outside the operations knowledge base"
        elif code in DATA_ESCALATION:
            esc = DATA_ESCALATION[code]
        detail = (state.get("abstain") or {}).get("detail")
        ab = {"code": code, "why_insufficient": WHY[code] + (f" ({detail})" if detail else ""),
              "what_was_found": found, "escalate_to": esc}
        return {"abstain": ab, "status": "abstained"}, {"code": code, "escalate_to": esc}

    @traced("finalize")
    def finalize(state):
        return {"status": "answered"}, {}

    g = StateGraph(RagState)
    for name, fn in (("route", route), ("respond", respond), ("retrieve", retrieve_node), ("grade", grade),
                     ("rewrite", rewrite), ("decompose", decompose), ("multi_retrieve", multi_retrieve),
                     ("generate", generate), ("verify", verify), ("score", score), ("guard", guard),
                     ("abstain", abstain), ("finalize", finalize), ("plan_tools", plan_tools),
                     ("run_tools", run_tools), ("data_generate", data_generate), ("data_verify", data_verify)):
        g.add_node(name, fn)
    g.add_edge(START, "route")
    g.add_conditional_edges("route", lambda st: {"chitchat": "respond", "out_of_scope": "abstain",
                                                  "unsafe_request": "abstain", "multi_source": "decompose",
                                                  "data": "plan_tools", "mixed": "plan_tools"
                                                  }.get(st["route"], "retrieve"),
                            ["respond", "abstain", "decompose", "retrieve", "plan_tools"])
    g.add_conditional_edges("retrieve", lambda st: "grade" if arm["use_grading"] else (
        "data_generate" if st.get("route") == "mixed" else "generate" if st.get("kept") else "abstain"),
        ["grade", "generate", "abstain", "data_generate"])
    g.add_conditional_edges("grade", after_grade, ["generate", "rewrite", "abstain", "data_generate"])
    g.add_conditional_edges("plan_tools", after_plan, ["abstain", "run_tools"])
    g.add_conditional_edges("run_tools", after_tools, ["abstain", "retrieve", "data_generate"])
    g.add_edge("data_generate", "data_verify")
    g.add_conditional_edges("data_verify", after_data_verify, ["guard", "data_generate", "abstain"])
    g.add_edge("rewrite", "retrieve")
    g.add_edge("decompose", "multi_retrieve")
    g.add_conditional_edges("multi_retrieve", after_multi, ["generate", "abstain"])
    g.add_conditional_edges("generate", after_generate, ["verify", "score", "abstain"])
    g.add_conditional_edges("verify", after_verify, ["score", "abstain"])
    g.add_conditional_edges("score", after_score, ["guard", "abstain"])
    g.add_conditional_edges("guard", after_guard, ["finalize", "abstain"])
    g.add_edge("respond", END)
    g.add_edge("abstain", END)
    g.add_edge("finalize", END)
    return g.compile()


def _citation_records(lookup, draft: dict, verification: dict | None) -> list[dict]:
    support = {}
    for c in (verification or {}).get("claims", []):
        for cid in c["valid_citations"]:
            support[cid] = support.get(cid, False) or c["supported"]
    out = []
    for cid in draft.get("citations") or []:
        ch = lookup(cid)
        if ch is None:
            out.append({"chunk_id": cid, "exists": False})
            continue
        m = ch["meta"]
        rec = {"chunk_id": cid, "exists": True, "doc_id": m["id"], "title": m["title"], "version": m["version"],
               "effective_date": m["effective_date"], "current": m["current"], "source_path": m["source_path"],
               "snippet": ch["text"][:600], "supported": support.get(cid) if verification else None,
               "collection": m.get("collection", "procedures"), "synthetic": m.get("synthetic", True)}
        if rec["collection"] == "reference":
            rec.update({"page": ch.get("page"), "publisher": m.get("publisher"), "year": m.get("year"),
                        "url": m.get("url"), "doc_type": m.get("doc_type")})
        out.append(rec)
    return out


def run_graph(question: str, settings: Settings, index: KnowledgeIndex, client: LLMClient,
              asset_context: str | None = None, arm: str = "full",
              indexes: dict | None = None, on_verified_data=None) -> tuple[dict, dict]:
    """Run one question. Returns (result, trace). ``indexes``: extra collections (e.g. {"reference": index})."""
    run = Run(settings, index, client, ARMS[arm], arm, CallBudget(settings.max_llm_calls),
              indexes=indexes or {}, on_verified_data=on_verified_data)
    graph = build_graph(run)
    state = graph.invoke({"question": question, "asset_context": asset_context}, {"recursion_limit": 30})
    latency_ms = round((time.perf_counter() - run.t0) * 1000, 1)
    usage = run.budget.totals()
    mode = "mock" if settings.mock else "live"
    ab = state.get("abstain") if state.get("status") == "abstained" else None
    draft = state.get("draft") or {}
    conf = state.get("confidence")
    if ab:
        found = ", ".join(f["chunk_id"] for f in ab["what_was_found"]) or "nothing relevant"
        result_answer = (f"I can't answer this reliably. {ab['why_insufficient']} "
                         + ("" if ab["code"] in DATA_ESCALATION else f"Found: {found}. ")
                         + f"Escalate to: {ab['escalate_to']}.")
        draft = {"answer": result_answer, "reasoning": "", "citations": [], "recommendation":
                 f"Refer the question to {ab['escalate_to']}.",
                 "requires_human_approval": ab["code"] == "unsafe_request" or safety.touches_safety(question),
                 "limitations": ab["why_insufficient"]}
        conf = conf or {"score": 0.0, "bucket": "low", "components": {}, "calibrated": False}
    data_block = None
    if state.get("route") in DATA_ROUTES:
        results = state.get("tool_results") or []
        data_block = {"tools": [a["tool"] for a in state.get("tool_audit") or []],
                      "tool_calls": state.get("tool_audit") or [], "context": data_agent._ctx(results),
                      "context_line": data_agent.context_line(results),
                      "not_measured": data_agent.not_measured(results),
                      "verification": state.get("data_verification"), "plan": state.get("plan_info") or {},
                      "results": results}
        data_block["explanation"] = state.get("data_explanation")
        if conf is None:
            conf = {"score": None, "bucket": "n/a", "components": {}, "calibrated": False,
                    "note": "data answer: every number is checked against the tool results instead"}
    result = {
        "trace_id": run.trace_id, "status": state.get("status", "answered"), "route": state.get("route"),
        "arm": arm, "mode": mode, "question": question, "asset_context": asset_context,
        "answer": draft.get("answer", ""), "reasoning": draft.get("reasoning", ""),
        "citations": _citation_records(run.chunk, draft, state.get("verification")),
        "collections": state.get("collections") or ["procedures"],
        "recommendation": draft.get("recommendation", ""),
        "requires_human_approval": bool(draft.get("requires_human_approval")),
        "limitations": _with_edition(draft.get("limitations", ""), state.get("retrieval_note"), ab),
        "retrieval_preferences": state.get("ref_prefs"),
        "confidence": conf or {"score": None, "bucket": "n/a", "components": {}, "calibrated": False},
        "abstention": ab, "generation_method": draft.get("method"),
        "safety": {"flagged_chunks": state.get("flagged") or [], "output_filter": state.get("output_filter")},
        "usage": {**usage, "latency_ms": latency_ms},
        "data": data_block,
    }
    trace = {"trace_id": run.trace_id, "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
             "question": question, "asset_context": asset_context, "arm": arm, "mode": mode,
             "settings": {k: settings.public()[k] for k in ("provider", "model", "max_llm_calls", "top_k", "rerank",
                                                            "embed_model", "vector_backend", "nli")},
             "index": {"embedder": index.manifest.get("embedder"), "content_hash": index.manifest.get("content_hash"),
                       "include_poisoned": index.include_poisoned,
                       "collections_loaded": {c: ix.manifest.get("content_hash") for c, ix in run.indexes.items()}},
             "collections": result["collections"],
             "nodes": run.nodes, "llm_calls": run.budget.calls, "usage": result["usage"],
             "kept": [h["chunk_id"] for h in state.get("kept") or []], "status": result["status"],
             "verification": state.get("verification"), "confidence": result["confidence"],
             "output_filter": state.get("output_filter"),
             "data": None if data_block is None else {**{k: v for k, v in data_block.items() if k != "results"},
                                                      "results": [json.dumps(r, default=str)[:2000]
                                                                  for r in data_block["results"]]}}
    # secrets, canaries and links never reach a saved trace either (drafts and claims are recorded in it)
    trace = json.loads(safety.redact_text(json.dumps(trace, ensure_ascii=False, default=str)))
    return result, trace


def _with_edition(limitations: str, note: dict | None, abstained) -> str:
    """For a "latest" question, say which edition was used (outside the generated text; generation is unchanged)."""
    if not note or abstained:
        return limitations
    ed = note.get("edition") or note.get("year")
    extra = f"Edition used: {note.get('title')} ({ed}), the newest edition of it in the corpus."
    return (str(limitations or "") + " " + extra).strip()
