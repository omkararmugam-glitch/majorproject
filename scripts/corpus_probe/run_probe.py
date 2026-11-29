"""Corpus coverage probe: which PV topics the corpus can answer, measured by RETRIEVAL ONLY.

Usage:  python scripts/corpus_probe/run_probe.py

Reads artifacts/corpus_probe/probe_questions.csv (a set kept apart from every evaluation: it enters no metric, no
grading and no results table). For each probe question it runs the existing retrieval (hybrid + rerank, the same
search Ask uses) and records the best rerank probability, how many of the kept passages clear the A2 gate
(CFG.A2_MIN_RERANK_PROB) and which documents they come from. No answer is generated and no LLM is called.

Topic verdict, from the existing gate only (no new number):
  covered  a majority of the topic's questions clear the gate (median best rerank >= gate)
  absent   no question in the topic clears the gate
  thin     otherwise

Duplication check: every probe question against every benchmark question (dev and test), by normalised token
Jaccard and by cosine similarity of the corpus's own query embeddings (bge, local). Flagged pairs fail the run.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import CFG  # noqa: E402

OUT = ROOT / "artifacts" / "corpus_probe"
PROBE = OUT / "probe_questions.csv"
BENCH = ROOT / "data" / "benchmark" / "benchmark.json"
# Duplication flags (a probe question this close to an evaluation question is rewritten, never kept):
DUP_JACCARD = 0.5            # half the content words shared
DUP_COSINE = 0.85            # bge cosine; a paraphrase scores above this, a same-topic question below it
STOP = {"a", "an", "the", "of", "in", "on", "to", "and", "or", "is", "are", "does", "do", "how", "what", "why", "when",
        "which", "can", "for", "with", "by", "from", "at", "be", "it", "its", "this", "that", "much", "more", "than"}


def tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP}


def duplication_check(probe: pd.DataFrame, bench: list[dict]) -> dict:
    from src.rag.embed import embed_query
    bq = [q["question"] for q in bench]
    pv = np.vstack([embed_query(q) for q in probe["question"]])
    bv = np.vstack([embed_query(q) for q in bq])
    cos = pv @ bv.T                                        # normalised embeddings: dot = cosine
    rows, flagged = [], []
    for i, q in enumerate(probe["question"]):
        jac = [len(tokens(q) & tokens(b)) / max(len(tokens(q) | tokens(b)), 1) for b in bq]
        j = int(np.argmax(cos[i]))
        k = int(np.argmax(jac))
        r = {"probe_id": probe["probe_id"].iloc[i], "max_cosine": round(float(cos[i, j]), 3),
             "nearest_by_cosine": f"{bench[j]['id']} ({bench[j]['split']}): {bq[j]}",
             "max_jaccard": round(float(jac[k]), 3), "nearest_by_jaccard": f"{bench[k]['id']} ({bench[k]['split']})"}
        rows.append(r)
        if r["max_cosine"] >= DUP_COSINE or r["max_jaccard"] >= DUP_JACCARD:
            flagged.append(r)
    return {"n_probe": len(probe), "n_benchmark": len(bq), "thresholds": {"jaccard": DUP_JACCARD, "cosine": DUP_COSINE},
            "flagged": flagged, "max_cosine_overall": max(r["max_cosine"] for r in rows),
            "max_jaccard_overall": max(r["max_jaccard"] for r in rows), "per_question": rows}


def probe_retrieval(probe: pd.DataFrame) -> pd.DataFrame:
    from src.rag.rerank import search
    gate = CFG.A2_MIN_RERANK_PROB
    out = []
    for _, p in probe.iterrows():
        hits = search(p["question"])
        probs = [h["scores"].get("rerank_prob") or 0.0 for h in hits]
        above = [h for h, pr in zip(hits, probs) if pr >= gate]
        out.append({"probe_id": p["probe_id"], "topic": p["topic"], "question": p["question"],
                    "best_rerank": round(max(probs, default=0.0), 4), "n_above_gate": len(above),
                    "clears_gate": max(probs, default=0.0) >= gate,
                    "documents_above_gate": "; ".join(sorted({h["doc_id"] for h in above})),
                    "best_document": hits[int(np.argmax(probs))]["doc_id"] if hits else ""})
    return pd.DataFrame(out)


def coverage(per_q: pd.DataFrame) -> pd.DataFrame:
    gate = CFG.A2_MIN_RERANK_PROB
    rows = []
    for topic, g in per_q.groupby("topic", sort=False):
        med = float(g["best_rerank"].median())
        share = float(g["clears_gate"].mean())
        verdict = "covered" if med >= gate else ("absent" if share == 0 else "thin")
        docs = sorted({d for s in g["documents_above_gate"] for d in s.split("; ") if d})
        rows.append({"topic": topic, "n": len(g), "max_rerank": round(float(g["best_rerank"].max()), 3),
                     "median_rerank": round(med, 3), "share_above_gate": round(share, 2),
                     "documents_hit": ", ".join(docs) or "none", "verdict": verdict})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    probe = pd.read_csv(PROBE)
    bench = json.loads(BENCH.read_text(encoding="utf-8"))["questions"]
    dup = duplication_check(probe, bench)
    (OUT / "duplication_check.json").write_text(json.dumps(dup, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"duplication: {len(dup['flagged'])} flagged; max cosine {dup['max_cosine_overall']}, "
          f"max Jaccard {dup['max_jaccard_overall']}")
    if dup["flagged"]:
        for f in dup["flagged"]:
            print("  FLAGGED", f)
        raise SystemExit("rewrite the flagged probe questions before running retrieval")
    per_q = probe_retrieval(probe)
    per_q.to_csv(OUT / "probe_results.csv", index=False)
    cov = coverage(per_q)
    cov.to_csv(OUT / "coverage.csv", index=False)
    print(cov.to_string(index=False))
