"""Place each graded A2 abstention against the probe's coverage table. RUNS ONLY AFTER THE SHEET IS SCORED.

Usage:  python scripts/corpus_probe/a2_crossref.py

Refuses until artifacts/evaluation/hand_grading_scores.json exists (the same test the app uses to unseal the
evaluation). Before then, listing which questions the proposed system abstained on would tell the grader which
blinded rows came from which system.

For every evaluated question the proposed system answered with A2_INSUFFICIENT_EVIDENCE:
  * its topic: the probe topic whose questions are nearest in the corpus's own query-embedding space (mean cosine)
  * its own best rerank probability (re-run retrieval only, no LLM)
  * verdict: a corpus gap when the topic is thin or absent; a RETRIEVAL FAILURE when the topic is covered
Reads artifacts/evaluation/ (never writes it); writes artifacts/corpus_probe/a2_crossref.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

EVAL = ROOT / "artifacts" / "evaluation"
OUT = ROOT / "artifacts" / "corpus_probe"
A2 = "A2_INSUFFICIENT_EVIDENCE"


def main() -> None:
    if not (EVAL / "hand_grading_scores.json").exists():
        raise SystemExit("REFUSED: the grading sheet is not scored yet (artifacts/evaluation/hand_grading_scores.json "
                         "is absent). Listing the proposed system's abstentions now would unblind the sheet.")
    from src.config import CFG
    from src.rag.embed import embed_query
    from src.rag.rerank import search
    bench = {q["id"]: q for q in json.loads((ROOT / "data/benchmark/benchmark.json").read_text(encoding="utf-8"))["questions"]}
    rows = [json.loads(l) for l in (EVAL / "answers" / "proposed.jsonl").read_text(encoding="utf-8").splitlines() if l]
    a2 = [r for r in rows if r.get("abstain_code") == A2]
    probe = pd.read_csv(OUT / "probe_questions.csv")
    cov = pd.read_csv(OUT / "coverage.csv").set_index("topic")
    pv = np.vstack([embed_query(q) for q in probe["question"]])
    out = []
    for r in a2:
        q = bench[r["qid"]]["question"]
        sims = pv @ embed_query(q)
        topic_sim = pd.Series(sims, index=probe["topic"]).groupby(level=0).mean().sort_values(ascending=False)
        topic = topic_sim.index[0]
        best = max((h["scores"].get("rerank_prob") or 0.0 for h in search(q)), default=0.0)
        verdict = cov.loc[topic, "verdict"]
        out.append({"qid": r["qid"], "question": q, "topic": topic, "topic_similarity": round(float(topic_sim.iloc[0]), 3),
                    "topic_verdict": verdict, "question_best_rerank": round(best, 4),
                    "clears_gate_now": best >= CFG.A2_MIN_RERANK_PROB,
                    "reading": "corpus gap (the system worked)" if verdict != "covered"
                               else "RETRIEVAL FAILURE: the topic is covered but this question was not served"})
    df = pd.DataFrame(out)
    df.to_csv(OUT / "a2_crossref.csv", index=False)
    print(df.to_string(index=False) if len(df) else "no A2 abstentions in the graded set")


if __name__ == "__main__":
    main()
