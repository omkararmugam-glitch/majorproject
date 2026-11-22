"""Phase 7 A4: re-pool retrieval relevance on the CURRENT (column-aware) index. Judgements are AI-judged.

    python scripts/repool_retrieval.py pool     # union of every configuration's top 5 -> the pool
    python scripts/repool_retrieval.py score    # pool + judgements -> artifacts/retrieval_repool.md
    python scripts/repool_retrieval.py export   # 30 random judgements, verdicts stripped -> CSV for a human
    python scripts/repool_retrieval.py agree    # filled CSV -> raw agreement and Cohen's kappa

Judgements: data/benchmark/retrieval_pool_judgements.json, made by the AI assistant that developed the
system, rule "the chunk itself states the answer". The human checker should not open that file first.
"""
from __future__ import annotations

import argparse
import csv
import json
import random

import _bootstrap  # noqa: F401
import numpy as np

from src.config import CFG, PROJECT_ROOT

TESTSET = PROJECT_ROOT / "data" / "benchmark" / "retrieval_testset.json"
JUDGED = PROJECT_ROOT / "data" / "benchmark" / "retrieval_pool_judgements.json"
RESULTS = PROJECT_ROOT / "artifacts" / "results"
POOL = RESULTS / "retrieval_pool_current_index.json"
OUT_MD = PROJECT_ROOT / "artifacts" / "retrieval_repool.md"
CHECK_DIR = PROJECT_ROOT / "artifacts" / "label_check"
SAMPLE_CSV = CHECK_DIR / "retrieval_judgement_sample.csv"
CONFIGS = ("dense", "bm25", "hybrid", "hybrid+rerank", "hybrid+rerank_minilm")
SAMPLE_N, SAMPLE_SEED = 30, 43
RULE = "Relevant (Y) only if this passage itself states the answer to the question; on the same topic is not enough."


def pool() -> None:
    from eval_retrieval import BGE, MINILM, resolve_labels
    from src.rag.rerank import rerank
    from src.rag.retrieve import HybridRetriever

    ts = json.loads(TESTSET.read_text(encoding="utf-8"))
    r = HybridRetriever()
    out = []
    for q in ts["questions"]:
        text = q["question"]
        ids = lambda hits: [h.chunk_id for h in hits]
        ranked = {"dense": ids(r.dense(text)), "bm25": ids(r.sparse(text)), "hybrid": ids(r.hybrid(text)),
                  "hybrid+rerank": ids(rerank(text, r.hybrid(text), r, keep=None, model=BGE)),
                  "hybrid+rerank_minilm": ids(rerank(text, r.hybrid(text), r, keep=None, model=MINILM))}
        out.append({"qid": q["id"], "question": text, "ranked": ranked,
                    "pool": sorted({c for v in ranked.values() for c in v[:5]}),
                    "v1": sorted(resolve_labels(r.chunks, q)), "v2": sorted(resolve_labels(r.chunks, q, pooled=True))})
    meta = json.loads(CFG.KB_INDEX_META.read_text(encoding="utf-8"))
    POOL.write_text(json.dumps({"index": meta, "questions": out}, indent=1, default=str), encoding="utf-8")
    print("pool pairs", sum(len(q["pool"]) for q in out))


def judgements(pooled: list[dict]) -> dict[str, set[str]]:
    """qid -> relevant chunk ids. Refuses a pool that is not fully judged."""
    j = json.loads(JUDGED.read_text(encoding="utf-8"))["judgements"]
    missing = [(q["qid"], c) for q in pooled for c in q["pool"] if c not in j.get(q["qid"], {})]
    if missing:
        raise SystemExit(f"{len(missing)} pool pairs are not judged, first: {missing[:3]}")
    return {qid: {c for c, v in d.items() if v} for qid, d in j.items()}


def score() -> None:
    from eval_retrieval import metrics

    data = json.loads(POOL.read_text(encoding="utf-8"))
    qs = data["questions"]
    yes = judgements(qs)
    # v3 = the v1 label set + everything judged relevant in the current pool + v2 labels outside that pool
    labels = {"v1 original": {q["qid"]: set(q["v1"]) for q in qs}, "v2 pooled on the old index": {q["qid"]: set(q["v2"]) for q in qs},
              "v3 re-pooled on the current index": {
                  q["qid"]: set(q["v1"]) | yes[q["qid"]] | (set(q["v2"]) - set(q["pool"])) for q in qs}}
    names = ("recall@5", "recall@10", "hit@5", "mrr")
    res: dict = {}
    L = ["# Retrieval re-pooling on the current index (Phase 7, A4)", "",
         f"**AI-judged.** The AI assistant that developed the system judged the {sum(len(q['pool']) for q in qs)} "
         "question-passage pairs in the union of five configurations' top 5. No human has judged them; a random 30 "
         "are exported for an independent human check. " + RULE, "",
         "v3 adds to the v1 labels every pair judged relevant in the current pool, and keeps v2 labels that fall "
         "outside it. Judgements were made on each passage's most question-similar sentences plus a search of its full "
         "text for the answer-bearing terms, opening borderline passages."]
    for label, rel in labels.items():
        res[label] = {}
        L += ["", f"## Labels: {label} ({sum(map(len, rel.values()))} relevant pairs)", "",
              "| Configuration | Recall@5 | Recall@10 | Hit@5 | MRR |", "|---|---:|---:|---:|---:|"]
        for cfg in CONFIGS:
            m = [metrics(q["ranked"][cfg], rel[q["qid"]]) for q in qs]
            res[label][cfg] = {"mean": {k: float(np.mean([x[k] for x in m])) for k in names}, "mrr": [x["mrr"] for x in m]}
            L.append(f"| {cfg} | " + " | ".join(f"{res[label][cfg]['mean'][k]:.3f}" for k in names) + " |")
    L += ["", "## Paired bootstrap of the MRR difference, v3 labels (5000 resamples)", "",
          "| Comparison | mean | 95 % CI |", "|---|---:|---|"]
    v3 = res["v3 re-pooled on the current index"]
    for a, b in (("hybrid", "dense"), ("hybrid+rerank_minilm", "hybrid"), ("hybrid+rerank", "hybrid+rerank_minilm")):
        d = np.array(v3[a]["mrr"]) - np.array(v3[b]["mrr"])
        rng = np.random.default_rng(CFG.RANDOM_SEED)
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        L.append(f"| {a} minus {b} | {d.mean():+.3f} | {np.quantile(bs, .025):+.3f} to {np.quantile(bs, .975):+.3f} |")
    L += ["", "Pooling is relative: a passage that no configuration ranked in its top 5 was never judged."]
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    (RESULTS / "retrieval_repool.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("wrote", OUT_MD)


def export() -> None:
    import pandas as pd

    if SAMPLE_CSV.exists():
        raise SystemExit(f"{SAMPLE_CSV} exists and may contain human verdicts: not overwritten")
    qs = json.loads(POOL.read_text(encoding="utf-8"))["questions"]
    judgements(qs)                          # refuse to sample from an unjudged pool
    pairs = [(q, c) for q in qs for c in q["pool"]]
    kb = pd.read_parquet(CFG.KB_CHUNKS_PARQUET).set_index("chunk_id")
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    with SAMPLE_CSV.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["pair_id", "qid", "chunk_id", "question", "passage", "rule", "relevant_Y_or_N", "notes"])
        for i, (q, c) in enumerate(random.Random(SAMPLE_SEED).sample(pairs, SAMPLE_N), 1):
            w.writerow([f"P{i:02d}", q["qid"], c, q["question"], kb.loc[c, "text"], RULE, "", ""])
    print("wrote", SAMPLE_CSV)


def cohen_kappa(a: list, b: list, weights: str | None = None) -> float | None:
    """Cohen's kappa (``weights="linear"`` for ordinal values); None when it is undefined."""
    cats = sorted(set(a) | set(b))
    if not a or len(cats) < 2:
        return None
    ix = {c: i for i, c in enumerate(cats)}
    obs = np.zeros((len(cats), len(cats)))
    for x, y in zip(a, b):
        obs[ix[x], ix[y]] += 1
    obs /= obs.sum()
    exp = np.outer(obs.sum(1), obs.sum(0))
    if weights == "linear":
        v = np.array(cats, dtype=float)
        w = np.abs(v[:, None] - v[None, :])
    else:
        w = 1 - np.eye(len(cats))
    d = float((w * exp).sum())
    return None if d == 0 else 1 - float((w * obs).sum()) / d


def agree() -> dict:
    j = json.loads(JUDGED.read_text(encoding="utf-8"))["judgements"]
    with SAMPLE_CSV.open(newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    bad = [r["pair_id"] for r in rows if r["relevant_Y_or_N"].strip().upper() not in ("Y", "N")]
    if bad or len(rows) != SAMPLE_N:
        raise SystemExit(f"human check incomplete: {bad}")
    human = [r["relevant_Y_or_N"].strip().upper() == "Y" for r in rows]
    ai = [bool(j[r["qid"]][r["chunk_id"]]) for r in rows]
    out = {"n": len(rows), "raw_agreement": float(np.mean([a == b for a, b in zip(human, ai)])),
           "cohen_kappa": cohen_kappa(human, ai), "human_relevant": sum(human), "ai_relevant": sum(ai),
           "ai_relevant_human_not": sum(a and not h for h, a in zip(human, ai)),
           "human_relevant_ai_not": sum(h and not a for h, a in zip(human, ai))}
    (RESULTS / "retrieval_label_agreement.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["pool", "score", "export", "agree"])
    {"pool": pool, "score": score, "export": export, "agree": agree}[ap.parse_args().command]()
