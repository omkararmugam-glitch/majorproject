"""Retrieval quality of the scaled reference corpus at three corpus sizes: ~50 (core only), ~300, and the full corpus.

    python -m gridmind_rag.evaluation.kb_scale [--k 10]

Questions: the 40 reference questions (``data/eval_rag/reference_draft.jsonl``, not yet human-reviewed) plus the 60 in
``data/eval_rag/kb_scale.jsonl`` (question wording hand-written for this task, marked ``hand_written``; every gold
quote is checked to occur in the gold document's extracted text before the run, and a question whose quote is not
found is dropped and listed). Unanswerable items are not retrieval items and are skipped.

Corpus sizes are built from ONE full index (same chunks, same vectors; BM25 is refit on each subset):

* ``core``: the accepted documents with tier ``core``;
* ``s300``: core + the gold documents of every scorable question + a seeded random sample of the rest, to ~300;
* ``full``: every accepted document.

A question is scored on a subset only when all its gold documents are in it (n differs per subset and is reported).
Modes on the full corpus: ``plain`` (no preferences), ``prefs`` (the router's region/tier/latest preferences),
``prefs+region_filter`` (India questions also hard-filtered to region = India).

Metrics (document level): hit@1 = the top chunk is from a gold document; hit@5 = a gold document among the top 5
chunks; MRR = mean of 1/rank of the first gold-document chunk (0 if not in the top k); all@k for cross-document
questions = every gold document within the top k. Wilson 95 % intervals for rates; MRR has no interval. Every number
is DRAFT until the questions are human-reviewed. Results: ``results/rag/kb_scale/draft/<stamp>/``.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from statistics import mean

from gridmind_rag.config import PROJECT_ROOT, load_settings
from gridmind_rag.evaluation.agent_common import wilson
from gridmind_rag.io_utils import atomic_write_json, atomic_write_text

REF_Q = PROJECT_ROOT / "data" / "eval_rag" / "reference_draft.jsonl"
NEW_Q = PROJECT_ROOT / "data" / "eval_rag" / "kb_scale.jsonl"
OUT = PROJECT_ROOT / "results" / "rag" / "kb_scale" / "draft"
REF_DOMAIN = {
    "T13-21": "om",
    "T13-30": "pv_faults",
    "T13-06": "forecasting",
    "NREL-FLEET-2024": "om",
    "NREL-SRD-2024": "solar_resource",
    "NREL-DEG-2010": "pv_faults",
    "SAND2016-5284": "solar_resource",
    "SAND2015-5487C": "forecasting",
    "SAND-FTR-2015": "forecasting",
    "NISE-AR-2025": "regulation_india",
}


def load_questions() -> tuple[list[dict], list[dict]]:
    qs, dropped = [], []
    for line in REF_Q.read_text(encoding="utf-8").splitlines():
        q = json.loads(line)
        if q.get("expected") != "answer":
            continue
        qs.append(
            {
                "id": q["id"],
                "question": q["question"],
                "gold_doc_ids": q["gold_doc_ids"],
                "category": q["category"],
                "domain": REF_DOMAIN.get(q["gold_doc_ids"][0], "other"),
                "set": "reference40",
                "hand_written": False,
                "cross_document": len(q["gold_doc_ids"]) > 1,
                "india": False,
            }
        )
    if NEW_Q.exists():
        for line in NEW_Q.read_text(encoding="utf-8").splitlines():
            if line.strip():
                q = json.loads(line)
                qs.append({**q, "set": "kb_scale60"})
    return qs, dropped


def subset(index, doc_ids: set[str]):
    from gridmind_rag.index import KnowledgeIndex

    keep = [i for i, c in enumerate(index.chunks) if c["doc_id"] in doc_ids]
    return KnowledgeIndex([index.chunks[i] for i in keep], index.vectors[keep], index.manifest, index.settings)


def score(index, qs: list[dict], k: int, mode: str) -> list[dict]:
    from gridmind_rag.collection import preferences
    from gridmind_rag.retrieval import Filters, Preferences, retrieve

    rows = []
    for q in qs:
        prefs, filt = None, Filters()
        if mode.startswith("prefs"):
            p = preferences(q["question"])
            prefs = Preferences(region=p["region"], latest=p["latest"], tier=True)
            if mode == "prefs+region_filter" and q.get("india"):
                filt = Filters(regions=["India"])
        t0 = time.perf_counter()
        hits, _ = retrieve(index, q["question"], filt, k=k, prefs=prefs)
        ms = (time.perf_counter() - t0) * 1000
        gold = set(q["gold_doc_ids"])
        docs = [h.doc_id for h in hits]
        first = next((r for r, d in enumerate(docs, start=1) if d in gold), None)
        rows.append(
            {
                "id": q["id"],
                "set": q["set"],
                "domain": q["domain"],
                "cross_document": q["cross_document"],
                "hit1": bool(docs[:1] and docs[0] in gold),
                "hit5": first is not None and first <= 5,
                "rr": 1.0 / first if first else 0.0,
                "all_k": gold <= set(docs),
                "latency_ms": round(ms, 1),
                "top_docs": list(dict.fromkeys(docs))[:5],
            }
        )
    return rows


def summarise(rows: list[dict]) -> dict:
    def block(rs):
        n = len(rs)
        cross = [r for r in rs if r["cross_document"]]
        return {
            "n": n,
            "hit@1": wilson(sum(r["hit1"] for r in rs), n),
            "hit@5": wilson(sum(r["hit5"] for r in rs), n),
            "mrr": round(mean(r["rr"] for r in rs), 3) if n else None,
            "cross_document_all@k": wilson(sum(r["all_k"] for r in cross), len(cross)),
            "mean_latency_ms": round(mean(r["latency_ms"] for r in rs), 1) if n else None,
        }

    by_dom = defaultdict(list)
    for r in rows:
        by_dom[r["domain"]].append(r)
    return {
        "all": block(rows),
        "by_domain": {d: block(v) for d, v in sorted(by_dom.items())},
        "by_set": {s: block([r for r in rows if r["set"] == s]) for s in sorted({r["set"] for r in rows})},
    }


def run(k: int = 10, s300: int = 300, seed: int = 7) -> dict:
    from gridmind_rag.index import load_index
    from gridmind_rag.kb import manifest as M
    from gridmind_rag.kb.sources import doc_short_id

    s = load_settings(reference_source="kb")
    full = load_index(s, collection="reference", build_if_missing=False)
    acc = M.accepted(M.read())
    tier = {doc_short_id(r): r["tier"] for r in acc}
    in_index = {c["doc_id"] for c in full.chunks}
    qs, dropped = load_questions()
    scorable, unscorable = [], []
    for q in qs:
        missing = [d for d in q["gold_doc_ids"] if d not in in_index]
        (unscorable if missing else scorable).append({**q, "missing": missing} if missing else q)
    core = {d for d, t in tier.items() if t == "core" and d in in_index}
    gold_all = {d for q in scorable for d in q["gold_doc_ids"]}
    rest = sorted(in_index - core - gold_all)
    random.Random(seed).shuffle(rest)
    mid = core | gold_all | set(rest[: max(0, s300 - len(core | gold_all))])
    sizes = {"core": core, "s300": mid, "full": in_index}
    out = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "status": "DRAFT",
        "draft_reason": "the 40 reference questions and the 60 new ones are not human-reviewed",
        "k": k,
        "embedder": full.manifest.get("embedder"),
        "corpus_hash": full.manifest.get("content_hash"),
        "sizes": {},
        "unscorable": [{"id": q["id"], "missing_gold": q["missing"]} for q in unscorable],
        "dropped_questions": dropped,
    }
    for name, ids in sizes.items():
        ix = full if name == "full" else subset(full, ids)
        qn = [q for q in scorable if set(q["gold_doc_ids"]) <= ids]
        modes = ("plain", "prefs", "prefs+region_filter") if name == "full" else ("plain", "prefs")
        out["sizes"][name] = {"documents": len(ids), "chunks": len(ix.chunks), "questions": len(qn), "modes": {}}
        for mode in modes:
            rows = score(ix, qn, k, mode)
            out["sizes"][name]["modes"][mode] = {"summary": summarise(rows), "rows": rows}
            h1 = out["sizes"][name]["modes"][mode]["summary"]["all"]["hit@1"]["value"]
            print(f"{name:5} {mode:20} n={len(rows):3} hit@1={h1}", flush=True)
    # the clean scaling comparison: the same questions at every size (those whose gold docs are core)
    fixed = [q for q in scorable if set(q["gold_doc_ids"]) <= core]
    out["fixed_questions"] = {"n": len(fixed), "ids": [q["id"] for q in fixed], "by_size": {}}
    for name, ids in sizes.items():
        ix = full if name == "full" else subset(full, ids)
        out["fixed_questions"]["by_size"][name] = {
            m: summarise(score(ix, fixed, k, m))["all"] for m in ("plain", "prefs")
        }
    return out


def fmt(m) -> str:
    if not isinstance(m, dict) or m.get("value") is None:
        return "n/a"
    return f"{100 * m['value']:.1f} % ({m['k']}/{m['n']}; {100 * m['ci95'][0]:.1f}-{100 * m['ci95'][1]:.1f})"


def report(res: dict) -> str:
    L = [
        "# Scaled reference corpus: retrieval at three corpus sizes (DRAFT)",
        "",
        f"DRAFT: {res['draft_reason']}. Generated {res['generated_at']}; embedder {res['embedder']}; corpus hash "
        f"`{(res['corpus_hash'] or '')[:16]}`; k = {res['k']}. Document-level hits; Wilson 95 % intervals.",
        "",
        "| size | documents | chunks | mode | n | hit@1 | hit@5 | MRR | mean latency |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, sz in res["sizes"].items():
        for mode, m in sz["modes"].items():
            a = m["summary"]["all"]
            L.append(
                f"| {name} | {sz['documents']} | {sz['chunks']} | {mode} | {a['n']} | {fmt(a['hit@1'])} | "
                f"{fmt(a['hit@5'])} | {a['mrr']} | {a['mean_latency_ms']} ms |"
            )
    fq = res["fixed_questions"]
    L += [
        "",
        f"## Same questions at every size (n = {fq['n']}: gold documents are core)",
        "",
        "| size | mode | hit@1 | hit@5 | MRR |",
        "|---|---|---|---|---|",
    ]
    for name, modes in fq["by_size"].items():
        for mode, a in modes.items():
            L.append(f"| {name} | {mode} | {fmt(a['hit@1'])} | {fmt(a['hit@5'])} | {a['mrr']} |")
    full = res["sizes"]["full"]["modes"]
    L += [
        "",
        "## Full corpus by domain",
        "",
        "| domain | mode | n | hit@1 | hit@5 | MRR |",
        "|---|---|---|---|---|---|",
    ]
    for mode in full:
        for d, a in full[mode]["summary"]["by_domain"].items():
            L.append(f"| {d} | {mode} | {a['n']} | {fmt(a['hit@1'])} | {fmt(a['hit@5'])} | {a['mrr']} |")
    a = full["plain"]["summary"]["all"]["cross_document_all@k"]
    L += [
        "",
        f"Cross-document questions, every gold document in the top {res['k']} (full, plain): {fmt(a)}.",
        "",
        f"Not scorable (gold document not in the licensed corpus): {len(res['unscorable'])} "
        + ", ".join(f"{u['id']} ({'/'.join(u['missing_gold'])})" for u in res["unscorable"]),
    ]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args(argv)
    res = run(a.k)
    d = OUT / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    d.mkdir(parents=True, exist_ok=True)
    atomic_write_json(d / "results.json", res)
    atomic_write_text(d / "report.md", report(res))
    print(f"wrote {d.relative_to(PROJECT_ROOT)}")
    print(report(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
