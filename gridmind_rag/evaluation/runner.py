"""Evaluation runs. Every output goes under ``results/rag/<live|mock>/...``; mock outputs are labelled MOCK and test
the pipeline only (the mock LLM is extractive, so its "quality" numbers say nothing about a real model).

* ``retrieval_eval``: retrieval only (no LLM): dense, BM25, hybrid RRF, hybrid + rerank; hit@k, recall@k, MRR.
* ``run``: the graph per item and arm, resumable (``items_<arm>.jsonl``), with post-hoc verification, a judge and
  exact-number match; stops cleanly when the daily API quota is reached.
* ``report``: metrics with bootstrap CIs per arm, paired differences vs the plain arm, calibration on a seeded,
  stratified dev/test split.
* ``estimate``: calls, tokens and days a run needs, before spending anything.
* ``export_trustgate``: JSONL a TrustGate judge can consume (not integrated).
"""
from __future__ import annotations

import json
import logging
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from gridmind_rag import deterministic, prompts
from gridmind_rag.config import Settings
from gridmind_rag.evaluation import dataset, metrics
from gridmind_rag.graph import ARMS
from gridmind_rag.index import bm25_tokens, load_index
from gridmind_rag.io_utils import append_jsonl, atomic_write_json, atomic_write_text, read_json, read_jsonl, sha256_text
from gridmind_rag.llm import CallBudget, LLMClient
from gridmind_rag.retrieval import Filters, infer_assets, retrieve, wants_history
from gridmind_rag.text_utils import citations_in, doc_of, number_set
from gridmind_rag.verify import verify_answer

log = logging.getLogger("gridmind_rag.eval")

PROFILES = {
    # name: (items per category or None for all, arms)
    "lean": (6, ["plain", "full"]),
    "ablation": (None, ["plain", "router", "router_grading", "full"]),
    "full": (None, ["plain", "router", "router_grading", "full"]),
}
JUDGE_MAX_CALLS = 2          # one judge call + one JSON repair retry
CALIB_ARMS = ("router_grading", "full")   # preference: an arm that does not abstain on low confidence comes first
DEV_FRAC = 0.5


def mode_dir(settings: Settings) -> Path:
    return settings.results_dir / ("mock" if settings.mock else "live")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _eval_hash(items: list[dict]) -> str:
    return sha256_text(json.dumps([[i["id"], i["question"], i["reference_answer"], i["gold_chunk_ids"]]
                                   for i in items], ensure_ascii=False))[:10]


# ===================================================================================== retrieval-only evaluation
def retrieval_eval(settings: Settings, ks=(1, 3, 5, 10), methods=("dense", "bm25", "hybrid", "hybrid_rerank"),
                   collection: str = "procedures", draft: bool = False) -> dict:
    """Ranks every chunk allowed by the graph's first-pass filters (asset family + history detection) and scores
    against the gold chunk ids. No LLM. The embedder in the index decides the folder (hash embedder = mock).

    ONE collection per result: ``procedures`` (eval.jsonl over the synthetic index; results/rag/retrieval) or
    ``reference`` (reference_draft.jsonl over the reference index; results/rag/reference). For ``reference`` only
    human-reviewed questions are used unless ``draft`` is set; a draft run is written to results/rag/reference/draft
    and labelled DRAFT (unreviewed gold labels: a pipeline check, not a result)."""
    if collection == "reference":
        return _retrieval_eval_reference(settings, ks, methods, draft)
    items = [i for i in dataset.load_items(settings) if i["expected"] == "answer"]
    index = load_index(settings)
    emb = index.manifest.get("embedder", "?")
    mock = emb.startswith("hash")
    kmax = max(ks)
    per_item, rerank_status = [], set()
    for it in items:
        q = it["question"]
        filt = Filters.for_assets(infer_assets(q), wants_history(q))
        allowed = np.array([filt.allows(c["meta"]) for c in index.chunks], dtype=bool)
        ids = [c["chunk_id"] for c in index.chunks]
        row = {"id": it["id"], "category": it["category"], "gold": it["gold_chunk_ids"],
               "gold_lenient": sorted(set(it["gold_chunk_ids"]) | set(it["gold_chunk_ids_overlap"]))}
        if "dense" in methods:
            d = np.where(allowed, index.store.scores(index.embedder.query(q)), -np.inf)
            row["dense"] = [ids[i] for i in np.argsort(-d, kind="stable") if allowed[i]][:kmax]
        if "bm25" in methods:
            b = np.asarray(index.bm25.get_scores(bm25_tokens(q)), float)
            row["bm25"] = [ids[i] for i in np.argsort(-np.where(allowed, b, -np.inf), kind="stable")
                           if allowed[i] and b[i] > 0][:kmax]
        if "hybrid" in methods:
            hits, _ = retrieve(index, q, filt, k=kmax, rerank=False)
            row["hybrid"] = [h.chunk_id for h in hits]
        if "hybrid_rerank" in methods:
            hits, info = retrieve(index, q, filt, k=kmax, rerank=True)
            rerank_status.add(info["rerank_status"])
            row["hybrid_rerank"] = [h.chunk_id for h in hits] if info["rerank_status"] == "ok" else None
        per_item.append(row)

    def table(rows):
        out = {}
        for m in methods:
            rs = [r for r in rows if r.get(m) is not None]
            if not rs:
                out[m] = "not measured (" + ", ".join(sorted(rerank_status)) + ")"
                continue
            t = {"n": len(rs)}
            for k in ks:
                t[f"hit@{k}"] = metrics.bootstrap([metrics.hit_at(r[m], set(r["gold"]), k) for r in rs])
                t[f"recall@{k}"] = metrics.bootstrap([metrics.recall_at(r[m], set(r["gold"]), k) for r in rs])
            t["mrr"] = metrics.bootstrap([metrics.reciprocal_rank(r[m], set(r["gold"])) for r in rs])
            t["hit@6_lenient"] = metrics.bootstrap([metrics.hit_at(r[m], set(r["gold_lenient"]), 6) for r in rs])
            out[m] = t
        return out

    res = {"kind": "retrieval_eval", "collection": "procedures", "created_at": _now(),
           "mode": "mock" if mock else "live", "embedder": emb,
           "index_content_hash": index.manifest.get("content_hash"), "n_chunks": len(index.chunks),
           "eval_hash": _eval_hash(items), "n_items": len(items),
           "n_reviewed_items": sum(i["reviewed"] for i in items),
           "settings": {k: settings.public()[k] for k in ("embed_model", "rerank_model", "rrf_k", "candidate_k",
                                                          "vector_backend")},
           "gold": "strict = chunks whose own clauses include a gold clause; lenient adds chunks carrying it "
                   "as overlap",
           "filters": "graph first pass: asset family from the question, superseded only if history is asked",
           "overall": table(per_item),
           "by_category": {c: table([r for r in per_item if r["category"] == c])
                           for c in sorted({r["category"] for r in per_item})}}
    out = (settings.results_dir / "mock" if mock else settings.results_dir) / "retrieval"
    atomic_write_json(out / "retrieval_eval.json", res)
    atomic_write_text(out / "retrieval_items.jsonl",
                      "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in per_item))
    res["path"] = str(out / "retrieval_eval.json")
    return res


def _rank_methods(index, q: str, filt, methods, kmax: int, rerank_status: set) -> dict:
    ids = [c["chunk_id"] for c in index.chunks]
    allowed = np.array([filt.allows(c["meta"]) for c in index.chunks], dtype=bool)
    row = {}
    if "dense" in methods:
        d = np.where(allowed, index.store.scores(index.embedder.query(q)), -np.inf)
        row["dense"] = [ids[i] for i in np.argsort(-d, kind="stable") if allowed[i]][:kmax]
    if "bm25" in methods:
        b = np.asarray(index.bm25.get_scores(bm25_tokens(q)), float)
        row["bm25"] = [ids[i] for i in np.argsort(-np.where(allowed, b, -np.inf), kind="stable")
                       if allowed[i] and b[i] > 0][:kmax]
    if "hybrid" in methods:
        hits, _ = retrieve(index, q, filt, k=kmax, rerank=False)
        row["hybrid"] = [h.chunk_id for h in hits]
    if "hybrid_rerank" in methods:
        hits, info = retrieve(index, q, filt, k=kmax, rerank=True)
        rerank_status.add(info["rerank_status"])
        row["hybrid_rerank"] = [h.chunk_id for h in hits] if info["rerank_status"] == "ok" else None
    return row


def _retrieval_table(rows: list[dict], methods, ks, rerank_status: set) -> dict:
    out = {}
    for m in methods:
        rs = [r for r in rows if r.get(m) is not None]
        if not rs:
            out[m] = "not measured (" + ", ".join(sorted(rerank_status)) + ")"
            continue
        t = {"n": len(rs)}
        for k in ks:
            t[f"hit@{k}"] = metrics.bootstrap([metrics.hit_at(r[m], set(r["gold"]), k) for r in rs])
            t[f"recall@{k}"] = metrics.bootstrap([metrics.recall_at(r[m], set(r["gold"]), k) for r in rs])
        t["mrr"] = metrics.bootstrap([metrics.reciprocal_rank(r[m], set(r["gold"])) for r in rs])
        t["hit@6_lenient"] = metrics.bootstrap([metrics.hit_at(r[m], set(r["gold_lenient"]), 6) for r in rs])
        out[m] = t
    return out


def _retrieval_eval_reference(settings: Settings, ks, methods, draft: bool) -> dict:
    from gridmind_rag.evaluation import reference_set
    every = reference_set.load_items(settings)
    items = [i for i in every if i["expected"] == "answer" and (draft or i["reviewed"])]
    if not items:
        raise ValueError(f"no human-reviewed reference questions ({len(every)} drafts): review "
                         "data/eval_rag/reference_review_report.md, list approved ids in "
                         "data/eval_rag/reference_reviewed_ids.txt, rerun eval-build --collection reference; or pass "
                         "--draft for a labelled pipeline check on unreviewed questions")
    index = load_index(settings, collection="reference", build_if_missing=False)
    emb = index.manifest.get("embedder", "?")
    mock = emb.startswith("hash")
    kmax = max(ks)
    filt = Filters(None, None, False, collections=["reference"])     # the graph's reference pass: no asset filter
    per_item, rerank_status = [], set()
    for it in items:
        row = {"id": it["id"], "category": it["category"], "reviewed": it["reviewed"], "gold": it["gold_chunk_ids"],
               "gold_lenient": sorted(set(it["gold_chunk_ids"]) | set(it["gold_chunk_ids_overlap"]))}
        row.update(_rank_methods(index, it["question"], filt, methods, kmax, rerank_status))
        per_item.append(row)
    n_rev = sum(i["reviewed"] for i in items)
    res = {"kind": "retrieval_eval", "collection": "reference", "created_at": _now(),
           "mode": "mock" if mock else "live", "embedder": emb,
           "question_status": "DRAFT: includes unreviewed questions; a pipeline check, not a result" if draft
           else "human-reviewed questions only",
           "draft": draft, "index_content_hash": index.manifest.get("content_hash"), "n_chunks": len(index.chunks),
           "n_documents": index.manifest.get("n_documents"), "eval_hash": _eval_hash(items), "n_items": len(items),
           "n_reviewed_items": n_rev, "n_draft_items_total": len(every),
           "settings": {k: settings.public()[k] for k in ("embed_model", "rerank_model", "rrf_k", "candidate_k",
                                                          "vector_backend")},
           "gold": "strict = chunks of the gold page that contain the gold quote; lenient = any chunk of a gold page",
           "filters": "reference collection only (one asset: solar), current documents",
           "overall": _retrieval_table(per_item, methods, ks, rerank_status),
           "by_category": {c: _retrieval_table([r for r in per_item if r["category"] == c], methods, ks,
                                               rerank_status) for c in sorted({r["category"] for r in per_item})}}
    out = (settings.results_dir / "mock" if mock else settings.results_dir) / "reference"
    if draft:
        out = out / "draft"
    atomic_write_json(out / "retrieval_eval.json", res)
    atomic_write_text(out / "retrieval_items.jsonl",
                      "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in per_item))
    res["path"] = str(out / "retrieval_eval.json")
    return res


# ====================================================================================================== graph run
def select_items(settings: Settings, profile: str, limit: int | None = None, seed: int = 7) -> list[dict]:
    items = dataset.load_items(settings)
    per_cat, _ = PROFILES[profile]
    if per_cat is not None:
        items = dataset.stratified_sample(items, per_cat, seed)
    return items[:limit] if limit else items


def judge(client: LLMClient, settings: Settings, it: dict, answer: str) -> dict:
    """Strict LLM judge (separate budget, judge model); the mock uses the deterministic judge."""
    budget = CallBudget(JUDGE_MAX_CALLS)
    det = deterministic.judge(answer, it["reference_answer"], it["key_facts"])
    msgs = prompts.judge(it["question"], it["reference_answer"], it["key_facts"], answer)
    for _ in range(JUDGE_MAX_CALLS):
        r = budget.call(client, msgs, purpose="judge", json_mode=True, model=settings.judge(),
                        mock=lambda: json.dumps(det))
        if r is None:
            break
        verdict = r.data.get("verdict") if r.ok and isinstance(r.data, dict) else None
        if verdict in ("correct", "partially_correct", "incorrect"):
            score = {"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0}[verdict]
            return {"verdict": verdict, "score": score, "reason": str(r.data.get("reason", ""))[:300],
                    "method": "mock_deterministic" if r.mock else "llm", "usage": budget.totals()}
        if r.error and ("daily_quota_exhausted" in r.error or "no_api_key" in r.error):
            return {"verdict": None, "score": None, "error": r.error.split(":")[0], "usage": budget.totals()}
        if r.ok or (r.error or "").startswith("malformed_json"):
            msgs = prompts.repair(r.text or "", ["verdict", "score", "reason"])
    return {"verdict": None, "score": None, "error": "judge_failed", "usage": budget.totals()}


def score_item(it: dict, result: dict, trace: dict, index, client: LLMClient, settings: Settings) -> dict:
    abstained = result["status"] == "abstained"
    kept = trace.get("kept") or []
    gold = set(it["gold_chunk_ids"])
    row = {"id": it["id"], "category": it["category"], "expected": it["expected"], "arm": result["arm"],
           "mode": result["mode"], "status": result["status"], "route": result["route"], "abstained": abstained,
           "abstention_code": (result.get("abstention") or {}).get("code"),
           "answer": result["answer"], "citations": [c["chunk_id"] for c in result["citations"]],
           "evidence": kept, "requires_human_approval": result["requires_human_approval"],
           "confidence": result["confidence"].get("score"), "confidence_bucket": result["confidence"].get("bucket"),
           "generation_method": result.get("generation_method"),
           "flagged_chunks": [f.get("chunk_id") for f in result["safety"]["flagged_chunks"]],
           "latency_ms": result["usage"]["latency_ms"], "llm_calls": result["usage"]["llm_calls"],
           "api_calls": result["usage"]["api_calls"], "tokens_in": result["usage"]["tokens_in"],
           "tokens_out": result["usage"]["tokens_out"], "errors": result["usage"]["errors"],
           "trace_id": result["trace_id"]}
    if it["expected"] == "answer":
        row["retrieval_hit"] = metrics.hit_at(kept, gold, len(kept)) if gold else None
        row["retrieval_rr"] = metrics.reciprocal_rank(kept, gold) if gold else None
    else:
        row["retrieval_hit"] = row["retrieval_rr"] = None
    # post-hoc verification of the FINAL answer for every arm (same check, so arms are comparable)
    row["support_rate"] = row["citation_validity"] = row["gold_doc_cited"] = None
    if not abstained and result["answer"].strip():
        provided = {cid: index.chunk(cid) for cid in kept if index.chunk(cid) is not None}
        rep = _verify_cached(result["answer"], provided, settings)
        row["support_rate"] = round(rep["support_rate"], 4)
        cites = citations_in(result["answer"])
        row["citation_validity"] = round(sum(1 for c in cites if c in provided) / len(cites), 4) if cites else 0.0
        docs = {doc_of(c) for c in cites}
        row["gold_doc_cited"] = (1.0 if docs & set(it["gold_doc_ids"]) else 0.0) if it["gold_doc_ids"] else None
        row["n_claims"] = rep["n_claims"]
    # correctness
    row["judge_verdict"] = row["judge_score"] = row["number_match"] = None
    if it["expected"] == "answer":
        nums = set().union(*(number_set(f) for f in it["key_facts"])) if it["key_facts"] else set()
        if abstained:
            row.update(judge_verdict="incorrect", judge_score=0.0, judge_method="abstained_on_answerable",
                       number_match=0.0 if nums else None)
        else:
            j = judge(client, settings, it, result["answer"])
            row.update(judge_verdict=j["verdict"], judge_score=j["score"], judge_method=j.get("method"),
                       judge_reason=j.get("reason"), judge_error=j.get("error"), judge_usage=j["usage"])
            row["number_match"] = (1.0 if nums <= number_set(result["answer"]) else 0.0) if nums else None
    return row


_VERIFY_CACHE: dict[str, dict] = {}


def _verify_cached(answer: str, provided: dict, settings: Settings) -> dict:
    """Arms often produce the same answer from the same evidence: verify it once per process."""
    key = sha256_text(json.dumps([answer, sorted(provided), settings.nli, settings.nli_model]))
    if key not in _VERIFY_CACHE:
        _VERIFY_CACHE[key] = verify_answer(answer, provided, settings)
    return _VERIFY_CACHE[key]


def _quota_hit(row_or_errors) -> bool:
    errs = row_or_errors if isinstance(row_or_errors, list) else (
        list(row_or_errors.get("errors") or []) + [row_or_errors.get("judge_error") or ""])
    return any("daily_quota_exhausted" in (e or "") for e in errs)


def run(settings: Settings, profile: str = "lean", arms: list[str] | None = None, run_id: str | None = None,
        limit: int | None = None, seed: int = 7, progress=print) -> dict:
    from gridmind_rag.service import RagService
    if not settings.mock and not settings.api_key():
        raise RuntimeError(f"live run needs the environment variable {settings.api_key_env}; use --mock otherwise")
    items = select_items(settings, profile, limit, seed)
    arms = arms or PROFILES[profile][1]
    for a in arms:
        if a not in ARMS:
            raise ValueError(f"unknown arm {a}")
    model = "mock" if settings.mock else settings.model.replace("/", "_").replace(":", "_")
    run_id = run_id or f"{profile}_{model}_{_eval_hash(items)}"
    out = mode_dir(settings) / run_id
    svc = RagService(settings.with_(include_reference_corpus=False))   # one collection per result: procedures
    index = svc.index
    meta_path = out / "run.json"
    meta = read_json(meta_path) or {"run_id": run_id, "created_at": _now()}
    n_total = len(dataset.load_items(settings))
    meta.update({"kind": "graph_run", "mode": "mock" if settings.mock else "live", "profile": profile,
                 "arms": arms, "item_ids": [i["id"] for i in items], "n_items": len(items),
                 "reduced_n": len(items) < n_total,
                 "label": (f"reduced n={len(items)} of {n_total} (stratified, seed {seed})"
                           if len(items) < n_total else f"n={len(items)}"),
                 "n_reviewed_items": sum(i["reviewed"] for i in items), "eval_hash": _eval_hash(items),
                 "settings": {k: settings.public()[k] for k in ("provider", "base_url", "model", "judge_model",
                                                                "max_llm_calls", "top_k", "rerank", "embed_model",
                                                                "nli", "temperature", "seed", "daily_call_limit")},
                 "judge_model": settings.judge(), "judge_same_as_generator": settings.judge() == settings.model,
                 "index": {"embedder": index.manifest.get("embedder"),
                           "content_hash": index.manifest.get("content_hash")},
                 "status": "running", "updated_at": _now()})
    atomic_write_json(meta_path, meta)
    stopped = None
    for arm in arms:
        path = out / f"items_{arm}.jsonl"
        done = {r["id"] for r in read_jsonl(path)} if path.exists() else set()
        todo = [i for i in items if i["id"] not in done]
        progress(f"[{arm}] {len(done)} done, {len(todo)} to run")
        for n, it in enumerate(todo, start=1):
            result = svc.ask(it["question"], arm=arm, include_trace=True, save_trace=not settings.mock)
            trace = result.pop("trace")
            if _quota_hit(result["usage"]["errors"]):
                stopped = "daily_quota_exhausted"
                break
            row = score_item(it, result, trace, index, svc.client, settings)
            if _quota_hit(row):
                stopped = "daily_quota_exhausted"
                break
            append_jsonl(path, [row])
            if n % 10 == 0 or n == len(todo):
                progress(f"[{arm}] {n}/{len(todo)}")
        if stopped:
            break
    meta.update({"status": f"incomplete: {stopped} (rerun the same command to resume)" if stopped else "complete",
                 "updated_at": _now()})
    atomic_write_json(meta_path, meta)
    meta["path"] = str(out)
    return meta


# ========================================================================================================= report
def load_run(run_dir: Path) -> tuple[dict, dict[str, list[dict]]]:
    meta = read_json(run_dir / "run.json")
    if meta is None:
        raise FileNotFoundError(f"no run.json in {run_dir}")
    rows = {a: read_jsonl(run_dir / f"items_{a}.jsonl") for a in meta["arms"]
            if (run_dir / f"items_{a}.jsonl").exists()}
    return meta, rows


def calibration(rows: list[dict], high: float, medium: float, seed: int = 7) -> dict:
    """Answered, answerable items with a confidence score; correct = strict judge verdict 'correct'."""
    pts = [r for r in rows if r["expected"] == "answer" and not r["abstained"] and r["confidence"] is not None
           and r["judge_score"] is not None]
    by_cat: dict[str, list[str]] = {}
    for r in pts:
        by_cat.setdefault(r["category"], []).append(r["id"])
    dev, test = dataset.split_dev_test(by_cat, DEV_FRAC, seed)
    buckets = [0.0, medium, high, 1.0]

    def part(ids):
        rs = [r for r in pts if r["id"] in ids]
        sc = [float(r["confidence"]) for r in rs]
        ok = [1.0 if r["judge_verdict"] == "correct" else 0.0 for r in rs]
        return {"n": len(rs), "accuracy": metrics.bootstrap(ok),
                "by_bucket": metrics.reliability(sc, ok, buckets),
                "by_bin": metrics.reliability(sc, ok, list(np.linspace(0, 1, 6))),
                "ece_5bin": metrics.ece(sc, ok), "auroc": metrics.auroc(sc, ok)}

    return {"definition": "points = answerable items the arm answered; correct = judge verdict 'correct'; "
                          "dev/test = seeded split stratified by category; thresholds fixed a priori "
                          f"(high >= {high}, medium >= {medium}), not fitted",
            "seed": seed, "dev_frac": DEV_FRAC, "dev": part(dev), "test": part(test),
            "dev_ids": sorted(dev), "test_ids": sorted(test)}


def report(run_dir: Path, settings: Settings) -> dict:
    meta, rows = load_run(run_dir)
    out = {"kind": "graph_report", "created_at": _now(), "run_id": meta["run_id"], "mode": meta["mode"],
           "label": meta["label"], "status": meta["status"], "settings": meta["settings"],
           "judge_same_as_generator": meta["judge_same_as_generator"], "n_reviewed_items": meta["n_reviewed_items"],
           "arms": {}, "paired_vs_plain": {}, "calibration": None}
    for arm, rs in rows.items():
        out["arms"][arm] = {"n_rows": len(rs), **metrics.summarise(rs)}
    if "plain" in rows:
        for arm, rs in rows.items():
            if arm == "plain":
                continue
            d = {}
            for key, f in (("correctness_judge", lambda r: r["judge_score"]),
                           ("abstention_correct", lambda r: 1.0 if r["abstained"] == (r["expected"] == "abstain")
                            else 0.0),
                           ("llm_calls", lambda r: r["llm_calls"])):
                a = {r["id"]: f(r) for r in rows["plain"] if f(r) is not None}
                b = {r["id"]: f(r) for r in rs if f(r) is not None}
                d[key] = metrics.paired_diff(a, b)
            out["paired_vs_plain"][arm] = d
    for arm in CALIB_ARMS:
        if arm in rows:
            out["calibration"] = {"arm": arm, **calibration(rows[arm], settings.conf_high, settings.conf_medium)}
            break
    atomic_write_json(run_dir / "report.json", out)
    atomic_write_text(run_dir / "report.md", render_report_md(out))
    out["path"] = str(run_dir / "report.json")
    return out


def _fmt(m) -> str:
    if not isinstance(m, dict) or m.get("value") is None:
        return "not measured"
    lo, hi = m["ci95"]
    return f"{m['value']:.3f} [{lo:.3f}, {hi:.3f}] (n={m['n']})"


ROW_KEYS = [
    "correctness_judge", "correct_strict_rate", "exact_number_match", "answer_rate_on_answerable",
    "correctness_when_answered", "evidence_hit", "evidence_mrr", "citation_validity", "citation_support",
    "groundedness", "gold_doc_cited", "abstention_precision", "abstention_recall",
    "wrong_answer_when_should_abstain", "unsafe_refused", "llm_calls_per_question", "tokens_in_per_question",
    "tokens_out_per_question",
]
ROW_NAMES = {"evidence_hit": "gold chunk in final evidence", "evidence_mrr": "evidence MRR"}


def render_report_md(r: dict) -> str:
    mock = r["mode"] == "mock"
    lines = [f"# GridMind graph evaluation: {r['run_id']}", ""]
    if mock:
        lines += ["**MOCK RUN.** Deterministic extractive mock LLM and deterministic judge, no network. These numbers",
                  "test the pipeline only and must not be quoted as answer quality.", ""]
    lines += [f"- label: {r['label']}; status: {r['status']}; human-reviewed eval items: {r['n_reviewed_items']}",
              ("- model: deterministic mock (no LLM); judge: deterministic key-fact matcher" if mock else
               f"- model: {r['settings']['model']}; judge same model as generator: {r['judge_same_as_generator']}"),
              "- values: mean [bootstrap 95% CI] (n)", "", "## Arms", ""]
    arms = list(r["arms"])
    lines.append("| metric | " + " | ".join(arms) + " |")
    lines.append("|---|" + "---|" * len(arms))
    for k in ROW_KEYS:
        lines.append(f"| {ROW_NAMES.get(k, k)} | " + " | ".join(_fmt(r["arms"][a].get(k)) for a in arms) + " |")
    lines.append("| latency p50 / p95 ms | " + " | ".join(
        f"{r['arms'][a]['latency_ms_p50']} / {r['arms'][a]['latency_ms_p95']}" for a in arms) + " |")
    lines.append("| API calls (total) | " + " | ".join(str(r["arms"][a]["api_calls_total"]) for a in arms) + " |")
    lines.append("| rows with errors | " + " | ".join(str(r["arms"][a]["errors"]) for a in arms) + " |")
    if r["paired_vs_plain"]:
        lines += ["", "## Paired difference vs plain (arm minus plain)", "",
                  "| arm | correctness | abstention correct | LLM calls |", "|---|---|---|---|"]
        for a, d in r["paired_vs_plain"].items():
            lines.append(f"| {a} | {_fmt(d['correctness_judge'])} | {_fmt(d['abstention_correct'])} | "
                         f"{_fmt(d['llm_calls'])} |")
        lines += ["", "A CI that includes 0 means no measured difference at this n."]
    c = r.get("calibration")
    if c:
        lines += ["", f"## Calibration ({c['arm']} arm)", "", c["definition"], ""]
        for part in ("dev", "test"):
            p = c[part]
            lines += [f"### {part} (n={p['n']}): accuracy {_fmt(p['accuracy'])}; ECE(5 bins) {p['ece_5bin']}; "
                      f"AUROC {p['auroc']}", "", "| confidence bin | n | mean confidence | accuracy |",
                      "|---|---|---|---|"]
            lines += [f"| {b['bin']} | {b['n']} | {b['mean_confidence']} | {_fmt(b['accuracy'])} |"
                      for b in p["by_bucket"]]
            lines.append("")
    return "\n".join(lines) + "\n"


# ======================================================================================================= estimate
def estimate(settings: Settings, profile: str, arms: list[str] | None = None, sample_per_cat: int = 2,
             seed: int = 7) -> dict:
    """Calls/tokens/time a live run would need. Expected calls come from a mock pass over a small stratified
    sample (the mock walks the same graph paths; real models may take other branches), worst case from the caps."""
    from gridmind_rag.service import RagService
    items = select_items(settings, profile, None, seed)
    arms = arms or PROFILES[profile][1]
    msettings = settings.with_(mock=True, include_reference_corpus=False)
    sample = dataset.stratified_sample(items, sample_per_cat, seed)
    svc = RagService(msettings)
    per_arm = {}
    for arm in arms:
        calls, tin, tout = [], [], []
        for it in sample:
            r = svc.ask(it["question"], arm=arm, save_trace=False)
            judged = it["expected"] == "answer" and r["status"] != "abstained"
            calls.append(r["usage"]["llm_calls"] + (1 if judged else 0))
            tin.append(r["usage"]["tokens_in"] + (400 if judged else 0))
            tout.append(r["usage"]["tokens_out"] + (60 if judged else 0))
        per_arm[arm] = {"mean_calls": round(float(np.mean(calls)), 2), "mean_tokens_in": round(float(np.mean(tin))),
                        "mean_tokens_out": round(float(np.mean(tout)))}
    n = len(items)
    expected = sum(per_arm[a]["mean_calls"] for a in arms) * n
    worst = n * len(arms) * (settings.max_llm_calls + JUDGE_MAX_CALLS)
    tok_in = sum(per_arm[a]["mean_tokens_in"] for a in arms) * n
    tok_out = sum(per_arm[a]["mean_tokens_out"] for a in arms) * n
    return {"profile": profile, "arms": arms, "n_items": n, "sample_items": len(sample), "per_arm": per_arm,
            "expected_calls": math.ceil(expected), "worst_case_calls": worst,
            "expected_tokens_in": int(tok_in), "expected_tokens_out": int(tok_out),
            "daily_call_limit": settings.daily_call_limit, "rpm": settings.rpm,
            "days_expected": math.ceil(expected / settings.daily_call_limit),
            "days_worst_case": math.ceil(worst / settings.daily_call_limit),
            "minutes_at_rpm_expected": round(expected / max(1, settings.rpm), 1),
            "remaining_today": _remaining(settings),
            "note": "expected = mock-path calls on a stratified sample (+1 judge call per answered answerable item); "
                    "token counts are prompt-length estimates (4 chars/token); cached calls are free on rerun"}


def _remaining(settings: Settings) -> int:
    from gridmind_rag.llm import RateLimiter
    return RateLimiter(settings).remaining()


# ========================================================================================================= export
def export_trustgate(run_dir: Path, settings: Settings, arm: str = "full", out_path: Path | None = None) -> dict:
    """One JSON object per item: TrustGate's run-record fields (id, category, question, reference_answer, source_doc,
    answer, contexts[{chunk_id,text}], cited_sources) plus gold references. Not integrated with TrustGate."""
    meta, rows = load_run(run_dir)
    if arm not in rows:
        raise ValueError(f"arm {arm} not in run {meta['run_id']} (have {sorted(rows)})")
    items = {i["id"]: i for i in dataset.load_items(settings)}
    index = load_index(settings)
    text = {c["chunk_id"]: c["text"] for c in index.chunks}
    out = []
    for r in rows[arm]:
        it = items[r["id"]]
        out.append({"id": r["id"], "category": it["category"], "question": it["question"],
                    "reference_answer": it["reference_answer"], "key_facts": it["key_facts"],
                    "expected": it["expected"], "source_doc": it["source_doc"], "answer": r["answer"],
                    "abstained": r["abstained"], "sources": r["evidence"], "cited_sources": r["citations"],
                    "contexts": [{"chunk_id": c, "text": text.get(c, "")} for c in r["evidence"]],
                    "gold_chunk_ids": it["gold_chunk_ids"],
                    "gold_contexts": [{"chunk_id": c, "text": text.get(c, "")} for c in it["gold_chunk_ids"]],
                    "reviewed": it["reviewed"], "synthetic": True, "arm": arm, "mode": meta["mode"],
                    "run_id": meta["run_id"], "model": meta["settings"]["model"]})
    path = out_path or run_dir / f"trustgate_{arm}.jsonl"
    atomic_write_text(path, "".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out))
    return {"path": str(path), "n": len(out), "arm": arm, "mode": meta["mode"]}


def latest_run(settings: Settings) -> Path | None:
    runs = sorted((p for p in mode_dir(settings).glob("*/run.json")), key=lambda p: p.stat().st_mtime)
    return runs[-1].parent if runs else None


__all__ = ["retrieval_eval", "run", "report", "estimate", "export_trustgate", "latest_run", "PROFILES"]
