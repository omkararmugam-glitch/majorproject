"""Full-index smoke checks using weak title labels and historical reranking diagnostics."""

import csv
import hashlib
import json
import math
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter

from gridmind_rag.solar_library import connect, search


def quality(actual: list[str], gold: set[str], k: int = 5) -> dict:
    if not gold or k < 1:
        raise ValueError("Need positive judgments and a positive cutoff")
    ranks = [
        i + 1 for i, d in enumerate(actual[:k]) if d in gold and d not in actual[:i]
    ]
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(gold))))
    return dict(
        hit1=int(1 in ranks),
        hit_k=int(bool(ranks)),
        precision=len(ranks) / k,
        recall=len(ranks) / len(gold),
        mrr=1 / ranks[0] if ranks else 0.0,
        ndcg=sum(1 / math.log2(i + 1) for i in ranks) / ideal,
    )


def transitions(path: Path) -> dict:
    counts, categories, lost = Counter(), {}, []
    for line in path.read_text(encoding="utf8").splitlines():
        item = json.loads(line)
        a, b = [
            quality(item[m], set(item["gold"]))["hit1"]
            for m in ("hybrid", "hybrid_rerank")
        ]
        label = {(1, 0): "lost", (0, 1): "gained", (1, 1): "kept", (0, 0): "missed"}[
            a, b
        ]
        counts[label] += 1
        categories.setdefault(item["category"], Counter())[label] += 1
        if label == "lost":
            lost.append(item["id"])
    return dict(changes=counts, categories=categories, lost_ids=lost)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--per-topic", type=int, choices=range(1, 101), default=6)
    args = p.parse_args()
    with connect() as con:
        records = [
            json.loads(r[0]) for r in con.execute("SELECT meta FROM docs ORDER BY id")
        ]
        locations = con.execute("SELECT COUNT(*) FROM locations").fetchone()[0]
    rows = []
    for topic in sorted({m["topic"] for m in records}):
        group = sorted(
            (m for m in records if m["topic"] == topic), key=lambda m: m["sha256"]
        )
        for i, m in enumerate(group[: args.per_topic]):
            query = " ".join(m["title"].split()[:8])
            start = perf_counter()
            ids = [h["doc_id"] for h in search(query, 5)]
            elapsed = (perf_counter() - start) * 1000
            rows.append(
                dict(
                    topic=topic,
                    doc=m["id"],
                    query=query,
                    split="review" if i % 3 == 0 else "dev",
                    label="auto-title",
                    latency_ms=round(elapsed, 2),
                    retrieved="|".join(ids),
                    **quality(ids, {m["id"]}),
                )
            )
    stats = {
        k: mean(r[k] for r in rows)
        for k in ["hit1", "hit_k", "precision", "recall", "mrr", "ndcg", "latency_ms"]
    }
    old = transitions(Path("results/rag/retrieval/retrieval_items.jsonl"))
    digest = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    result = dict(
        documents=len(records),
        locations=locations,
        metadata_sha256=digest,
        count=len(rows),
        auto_title_only=stats,
        historical_rerank=old,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "probes.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: (
                        chr(39) + v
                        if isinstance(v, str) and v.startswith(("=", "+", "-", "@"))
                        else v
                    )
                    for k, v in row.items()
                }
            )
    (args.output / "summary.json").write_text(
        json.dumps(result, indent=2), encoding="utf8"
    )
    print(result)


if __name__ == "__main__":
    main()
