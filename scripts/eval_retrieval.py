"""Phase 2.7 — retrieval evaluation: dense only, BM25 only, hybrid (RRF), hybrid + rerank.

Usage:
    python scripts/eval_retrieval.py

Metrics per configuration over data/benchmark/retrieval_testset.json: Recall@5, Recall@10 (share of
a question's relevant chunks found in the top k, averaged over questions), Hit@5, and MRR (1/rank of
the first relevant chunk, 0 if none in the top 20). Rerank re-orders the fused top-20, so its
Recall@10 is measured on the reranked list. Writes artifacts/retrieval_eval.md and
artifacts/results/retrieval_eval.json, plus three example queries with top-5 chunks and scores.
"""
from __future__ import annotations

import json
import re
import time

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from src.config import CFG
from src.rag.rerank import rerank
from src.rag.retrieve import HybridRetriever
from src.utils.io import save_json

OUT_MD = CFG.MODELS_DIR.parent / "retrieval_eval.md"
OUT_JSON = CFG.MODELS_DIR.parent / "results" / "retrieval_eval.json"
EXAMPLES = ("R01", "R06", "R09")
BGE, MINILM = "BAAI/bge-reranker-base", "cross-encoder/ms-marco-MiniLM-L-6-v2"   # fixed, independent of CFG default


def resolve_labels(chunks: pd.DataFrame, q: dict, pooled: bool = False) -> set[str]:
    rel = set()
    for spec in q["relevant"] + (q.get("relevant_pooled_additions", []) if pooled else []):
        pat = re.compile(spec["pattern"], re.I)
        sub = chunks.loc[chunks["doc_id"] == spec["doc"]]
        rel |= {cid for cid, t in zip(sub["chunk_id"], sub["text"]) if pat.search(t)}
    return rel


def metrics(ranked: list[str], rel: set[str]) -> dict:
    first = next((i + 1 for i, c in enumerate(ranked) if c in rel), None)
    return {"recall@5": len(set(ranked[:5]) & rel) / len(rel), "recall@10": len(set(ranked[:10]) & rel) / len(rel),
            "hit@5": float(bool(set(ranked[:5]) & rel)), "mrr": 1.0 / first if first else 0.0, "first_rank": first}


def main() -> None:
    from pathlib import Path
    ts = json.loads((Path(__file__).resolve().parents[1] / "data" / "benchmark" / "retrieval_testset.json")
                    .read_text(encoding="utf-8"))
    r = HybridRetriever()
    labels = {q["id"]: resolve_labels(r.chunks, q) for q in ts["questions"]}
    labels_pooled = {q["id"]: resolve_labels(r.chunks, q, pooled=True) for q in ts["questions"]}
    empty = [k for k, v in labels.items() if not v]
    if empty:
        raise SystemExit(f"labels resolve to no chunk for {empty}: fix the test set before evaluating")
    rows, rows_pooled, examples, timing = [], [], {}, {k: [] for k in ("dense", "bm25", "hybrid", "hybrid+rerank",
                                                                       "hybrid+rerank_minilm")}
    warm = r.hybrid("warm up")                                  # load both cross-encoders before timing
    rerank("warm up", warm, r, keep=None, model=BGE)
    rerank("warm up", r.hybrid("warm up"), r, keep=None, model=MINILM)
    for q in ts["questions"]:
        rel, rel_p = labels[q["id"]], labels_pooled[q["id"]]
        t0 = time.perf_counter(); dense = [h.chunk_id for h in r.dense(q["question"])]; timing["dense"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); sparse = [h.chunk_id for h in r.sparse(q["question"])]; timing["bm25"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); fused_hits = r.hybrid(q["question"]); timing["hybrid"].append(time.perf_counter() - t0)
        fused = [h.chunk_id for h in fused_hits]
        t0 = time.perf_counter(); rr_hits = rerank(q["question"], fused_hits, r, keep=None, model=BGE)
        timing["hybrid+rerank"].append(time.perf_counter() - t0 + timing["hybrid"][-1])
        rr = [h.chunk_id for h in rr_hits]
        fresh = r.hybrid(q["question"])                          # rerank mutates hits: separate copy for MiniLM
        t0 = time.perf_counter(); mm = [h.chunk_id for h in rerank(q["question"], fresh, r, keep=None,
                                                                     model=MINILM)]
        timing["hybrid+rerank_minilm"].append(time.perf_counter() - t0 + timing["hybrid"][-1])
        for name, ranked in (("dense", dense), ("bm25", sparse), ("hybrid", fused), ("hybrid+rerank", rr),
                             ("hybrid+rerank_minilm", mm)):
            rows.append({"qid": q["id"], "config": name, "n_relevant": len(rel), **metrics(ranked, rel)})
            rows_pooled.append({"qid": q["id"], "config": name, "n_relevant": len(rel_p), **metrics(ranked, rel_p)})
        if q["id"] in EXAMPLES:
            examples[q["id"]] = {"question": q["question"], "relevant": sorted(rel), "top5": [
                {"chunk_id": h.chunk_id, "relevant": h.chunk_id in rel, "relevant_pooled": h.chunk_id in rel_p, "rerank_prob": round(h.scores["rerank_prob"], 4),
                 "rerank_logit": round(h.scores["rerank_logit"], 3), "rrf": round(h.scores["rrf"], 5),
                 "dense_rank": h.ranks.get("dense"), "bm25_rank": h.ranks.get("bm25"),
                 "page": f"{r.chunk(h.chunk_id)['page_start']}-{r.chunk(h.chunk_id)['page_end']}",
                 "heading": r.chunk(h.chunk_id)["section_heading"][:70],
                 "text": r.chunk(h.chunk_id)["text"][:260]} for h in rr_hits[:5]]}
    df, dfp = pd.DataFrame(rows), pd.DataFrame(rows_pooled)
    order = ["dense", "bm25", "hybrid", "hybrid+rerank", "hybrid+rerank_minilm"]
    summ = df.groupby("config")[["recall@5", "recall@10", "hit@5", "mrr"]].mean().loc[order]
    summ_p = dfp.groupby("config")[["recall@5", "recall@10", "hit@5", "mrr"]].mean().loc[order]
    # bootstrap 95% CI of MRR difference (rerank - hybrid), paired over questions, both label sets
    rng = np.random.default_rng(CFG.RANDOM_SEED)

    def boot(d, a="hybrid+rerank", b="hybrid"):
        m_ = d.pivot(index="qid", columns="config", values="mrr")
        diff = (m_[a] - m_[b]).to_numpy()
        bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(5000)]
        return {"mean": float(diff.mean()), "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]}
    ci = {"original": boot(df), "pooled": boot(dfp)}
    ci_mini = {"original": boot(df, "hybrid+rerank_minilm"), "pooled": boot(dfp, "hybrid+rerank_minilm")}
    ci_bge_vs_mini = {"original": boot(df, "hybrid+rerank", "hybrid+rerank_minilm"), "pooled": boot(dfp, "hybrid+rerank", "hybrid+rerank_minilm")}
    per_q = df.pivot(index="qid", columns="config", values="first_rank")[order]
    lat = {k: {"p50_ms": 1000 * float(np.median(v)), "p95_ms": 1000 * float(np.quantile(v, 0.95))} for k, v in timing.items()}
    # paired comparison: rerank vs hybrid on MRR
    m = df.pivot(index="qid", columns="config", values="mrr")
    better, worse = int((m["hybrid+rerank"] > m["hybrid"]).sum()), int((m["hybrid+rerank"] < m["hybrid"]).sum())
    mp = dfp.pivot(index="qid", columns="config", values="mrr")
    better_p, worse_p = int((mp["hybrid+rerank"] > mp["hybrid"]).sum()), int((mp["hybrid+rerank"] < mp["hybrid"]).sum())
    per_q_p = dfp.pivot(index="qid", columns="config", values="first_rank")[order]
    chunks = r.chunks
    out = {"n_questions": len(ts["questions"]), "n_relevant_chunks": {k: len(v) for k, v in labels.items()},
           "n_relevant_chunks_pooled": {k: len(v) for k, v in labels_pooled.items()},
           "summary": summ.round(4).to_dict(orient="index"), "summary_pooled": summ_p.round(4).to_dict(orient="index"),
           "first_relevant_rank": per_q.to_dict(orient="index"),
           "first_relevant_rank_pooled": per_q_p.to_dict(orient="index"),
           "rerank_vs_hybrid_mrr": {"better": better, "worse": worse, "tied": len(m) - better - worse},
           "rerank_vs_hybrid_mrr_pooled": {"better": better_p, "worse": worse_p, "tied": len(mp) - better_p - worse_p},
           "rerank_minus_hybrid_mrr_bootstrap": ci, "minilm_minus_hybrid_mrr_bootstrap": ci_mini,
           "bge_minus_minilm_mrr_bootstrap": ci_bge_vs_mini,
           "rerankers": {"hybrid+rerank": BGE, "hybrid+rerank_minilm": MINILM, "pipeline_default": CFG.RERANK_MODEL},
           "latency": lat, "examples": examples,
           "index": json.loads(CFG.KB_INDEX_META.read_text(encoding="utf-8")),
           "chunk_tokens": {q: float(chunks["n_tokens"].quantile(q)) for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)}}
    save_json(out, OUT_JSON)
    L = ["# Retrieval evaluation (Phase 2.7)", "",
         f"{len(ts['questions'])} questions, passage-level relevance labels (`data/benchmark/retrieval_testset.json`). "
         f"Index: {out['index']['n_docs']} documents, {out['index']['n_chunks']} chunks, `{CFG.EMBED_MODEL}`, exact "
         f"numpy cosine search. Rerankers: `hybrid+rerank` = `{BGE}`, `hybrid+rerank_minilm` = `{MINILM}` "
         f"(pipeline default: `{CFG.RERANK_MODEL}`). Top-{CFG.RETRIEVE_K} per ranker, RRF k = {CFG.RRF_K}.", "",
         "### Original labels (v1: one passage per answer, written before any retrieval run)", "",
         "| Configuration | Recall@5 | Recall@10 | Hit@5 | MRR | p50 latency (ms) |", "|---|---:|---:|---:|---:|---:|"]
    for c in order:
        s = summ.loc[c]
        L.append(f"| {c} | {s['recall@5']:.3f} | {s['recall@10']:.3f} | {s['hit@5']:.3f} | {s['mrr']:.3f} | "
                 f"{lat[c]['p50_ms']:.0f} |")
    L += ["", "### Pooled labels (v2: + passages found by judging the union of all configurations' top 5)", "",
          "| Configuration | Recall@5 | Recall@10 | Hit@5 | MRR |", "|---|---:|---:|---:|---:|"]
    for c in order:
        s = summ_p.loc[c]
        L.append(f"| {c} | {s['recall@5']:.3f} | {s['recall@10']:.3f} | {s['hit@5']:.3f} | {s['mrr']:.3f} |")
    L += ["", f"Rerank vs hybrid, per question (MRR): original labels better on {better}, worse on {worse}, tied on "
              f"{len(m) - better - worse}; pooled labels better on {better_p}, worse on {worse_p}, tied on "
              f"{len(mp) - better_p - worse_p}. Paired bootstrap (5000 resamples) of the mean MRR gain: original "
              f"{ci['original']['mean']:+.3f} [95% CI {ci['original']['ci95'][0]:+.3f}, {ci['original']['ci95'][1]:+.3f}], "
              f"pooled {ci['pooled']['mean']:+.3f} [{ci['pooled']['ci95'][0]:+.3f}, {ci['pooled']['ci95'][1]:+.3f}].",
          "", "Reranker trade-off: `hybrid+rerank` = `" + BGE + "`, `hybrid+rerank_minilm` = `" + MINILM +
          f"`. MRR gain of bge over MiniLM: original {ci_bge_vs_mini['original']['mean']:+.3f} "
          f"[95% CI {ci_bge_vs_mini['original']['ci95'][0]:+.3f}, {ci_bge_vs_mini['original']['ci95'][1]:+.3f}], "
          f"pooled {ci_bge_vs_mini['pooled']['mean']:+.3f} "
          f"[{ci_bge_vs_mini['pooled']['ci95'][0]:+.3f}, {ci_bge_vs_mini['pooled']['ci95'][1]:+.3f}]. "
          f"Latency p50 / p95: bge {lat['hybrid+rerank']['p50_ms']:.0f} / {lat['hybrid+rerank']['p95_ms']:.0f} ms, "
          f"MiniLM {lat['hybrid+rerank_minilm']['p50_ms']:.0f} / {lat['hybrid+rerank_minilm']['p95_ms']:.0f} ms per query (20 candidates, CPU).",
          "", "First relevant rank per question, original labels (blank = not in top 20):", "",
          "| Q | " + " | ".join(order) + " |", "|---|" + "---:|" * len(order)]
    for qid, row in per_q.iterrows():
        L.append(f"| {qid} | " + " | ".join("" if pd.isna(row[c]) else str(int(row[c])) for c in order) + " |")
    L += ["", "## Example queries (hybrid + rerank, top 5)", ""]
    for qid, ex in examples.items():
        L += [f"**{qid}. {ex['question']}**", "", "| # | chunk | pages | relevant (v1 / pooled) | rerank p | dense rank | BM25 rank |",
              "|---:|---|---|---|---:|---:|---:|"]
        for i, h in enumerate(ex["top5"], 1):
            rel_txt = ("yes" if h["relevant"] else "no") + " / " + ("yes" if h["relevant_pooled"] else "no")
            L.append(f"| {i} | `{h['chunk_id']}` | {h['page']} | {rel_txt} | {h['rerank_prob']:.3f} | "
                     f"{h['dense_rank'] or '—'} | {h['bm25_rank'] or '—'} |")
        L.append("")
    L += ["## Vector store: exact numpy search replaced Chroma", "",
          "Dense retrieval originally used Chroma, whose HNSW index is approximate. On 4 of the 25 questions "
          "(R04, R18, R19, R20) Chroma's top 20 dropped a true nearest neighbour near the cutoff (e.g. a chunk at "
          "cosine 0.653 replaced by one at 0.627); an exact numpy search agreed with an independent brute-force "
          "computation on all 25 questions and Chroma did not. At about 1.6k chunks x 384 dimensions (2.5 MB) an "
          "approximate index was both unnecessary and degrading, so the index is now a normalised numpy matrix "
          "searched by one exact mat-vec, with ties broken by chunk id.", "",
          "## Known pending step (before the Phase 7 final evaluation)", "",
          "The pooled relevance labels were judged on the index built BEFORE column-aware extraction. Relevant chunks "
          "that only became retrievable after the re-extraction are therefore missing from the pool, so current "
          "post-fix pooled numbers are understated. Before the final evaluation: re-pool by judging the union of the "
          "top 5 of every configuration on the CURRENT index and add anything newly relevant.", "",
          "## Notes", "",
          "- **Pooling caveat.** Pooled labels were judged only on chunks that at least one of the four configurations "
          "evaluated at the time (dense, BM25, hybrid, hybrid + bge rerank) placed in its top 5. They cannot credit a "
          "system that would retrieve relevant chunks none of those configurations found, so pooled scores favour "
          "systems similar to the pooled ones and are an upper-bound-style view of recall relative to that pool, not "
          "of recall over the whole corpus. The MiniLM reranker reorders the same fused candidates, so it is covered "
          "by the pool only where its top 5 overlaps the pooled sets. The pool was also judged on the index built before "
          "column-aware extraction; labels are phrase-based and still resolve, but chunks that only became "
          "retrievable after the re-extraction were never pooled."] + [f"- {n}" for n in ts["notes"]]
    OUT_MD.write_text("\n".join(L), encoding="utf-8")
    print("ORIGINAL LABELS"); print(summ.round(3).to_string())
    print("POOLED LABELS"); print(summ_p.round(3).to_string())
    print(f"rerank vs hybrid MRR: original better {better} worse {worse}; pooled better {better_p} worse {worse_p}")
    print("bootstrap rerank-hybrid", json.dumps(ci)); print("bootstrap minilm-hybrid", json.dumps(ci_mini))
    print("bootstrap bge-minilm", json.dumps(ci_bge_vs_mini))
    print(per_q.to_string())
    print("latency", json.dumps(lat))
    print("wrote", OUT_MD)


if __name__ == "__main__":
    main()
