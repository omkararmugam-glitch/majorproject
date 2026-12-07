"""Old retrieval (``src/rag``, behind the Ask page) vs new retrieval (gridmind_rag reference collection) on the
reference questions, side by side.

Both systems index the same 12 PDFs with different chunkers, so chunk ids are not comparable. Scoring is at PAGE
level: a retrieved chunk "covers" the pages it spans (old: ``page_start..page_end``; new: its one page), and a hit
is a retrieved chunk that covers a gold page (``T13-21 p.31``). Also reported: document hit (any gold document in
the top 5) and, for multi-document questions, whether EVERY gold document appears in the top 5.

Systems (all top 5, the old pipeline's fixed output size):
* ``old_hybrid_rerank``  the old default (hybrid -> cross-encoder rerank, top 5)
* ``old_hybrid``         the old hybrid without rerank
* ``new_hybrid``         gridmind hybrid (dense + BM25, RRF) on the reference index
* ``new_hybrid_rerank``  the same with the cross-encoder

Only human-reviewed questions are used unless ``draft`` is set (then the report is labelled DRAFT and written to
``results/rag/reference/draft``). Nothing calls a language model; no number is written that was not computed here.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime

from gridmind_rag.config import Settings
from gridmind_rag.evaluation import metrics, reference_set
from gridmind_rag.io_utils import atomic_write_json, atomic_write_text
from gridmind_rag.reference import short_id

K = 5
SYSTEMS = ("old_hybrid_rerank", "old_hybrid", "new_hybrid", "new_hybrid_rerank")
PAIRS = (("old_hybrid_rerank", "new_hybrid_rerank"), ("old_hybrid", "new_hybrid"),
         ("old_hybrid_rerank", "new_hybrid"))


def old_pages(hit: dict) -> list[str]:
    doc = short_id(str(hit["doc_id"]))
    a, b = int(hit["page_start"]), int(hit.get("page_end") or hit["page_start"])
    return [f"{doc} p.{p}" for p in range(a, max(a, b) + 1)]


def new_pages(hit) -> list[str]:
    return [f"{hit.doc_id} p.{hit.page}"]


def score(ranked_pages: list[list[str]], gold_pages: set[str], gold_docs: set[str]) -> dict:
    """ranked_pages: per rank, the pages that result covers."""
    first = next((r for r, pages in enumerate(ranked_pages[:K], start=1) if gold_pages & set(pages)), None)
    docs_top = {p.split(" p.")[0] for pages in ranked_pages[:K] for p in pages}
    return {"page_hit@1": 1.0 if first == 1 else 0.0, "page_hit@3": 1.0 if first and first <= 3 else 0.0,
            "page_hit@5": 1.0 if first else 0.0, "page_mrr": 1.0 / first if first else 0.0,
            "doc_hit@5": 1.0 if gold_docs & docs_top else 0.0,
            "all_docs@5": 1.0 if gold_docs and gold_docs <= docs_top else 0.0}


def _old_search():
    from src.rag.rerank import search  # import only: src/ is not modified
    from src.rag.retrieve import default_retriever
    r = default_retriever()
    return lambda q, mode: search(q, r, mode)


def compare(settings: Settings, draft: bool = False, old_search=None, new_index=None) -> dict:
    """Run both retrievers; return the result dict (also written as JSON + markdown)."""
    from gridmind_rag.index import load_index
    from gridmind_rag.retrieval import Filters, retrieve
    every = reference_set.load_items(settings)
    items = [i for i in every if i["expected"] == "answer" and (draft or i["reviewed"])]
    if not items:
        raise ValueError(f"no human-reviewed reference questions ({len(every)} drafts): list approved ids in "
                         "data/eval_rag/reference_reviewed_ids.txt and rerun eval-build --collection reference "
                         "(or pass --draft for a labelled pipeline check)")
    old = old_search or _old_search()
    index = new_index or load_index(settings, collection="reference", build_if_missing=False)
    filt = Filters(None, None, False, collections=["reference"])
    rows = []
    for it in items:
        gold_pages, gold_docs = set(it["gold_refs"]), set(it["gold_doc_ids"])
        row = {"id": it["id"], "category": it["category"], "reviewed": it["reviewed"],
               "gold_pages": sorted(gold_pages), "top": {}, "scores": {}}
        for mode in ("hybrid_rerank", "hybrid"):
            hits = old(it["question"], mode)[:K]
            pages = [old_pages(h) for h in hits]
            row["top"][f"old_{mode}"] = [p[0] if len(p) == 1 else f"{p[0]}-{p[-1].split(' p.')[1]}" for p in pages]
            row["scores"][f"old_{mode}"] = score(pages, gold_pages, gold_docs)
        for name, rr in (("new_hybrid", False), ("new_hybrid_rerank", True)):
            hits, info = retrieve(index, it["question"], filt, k=K, rerank=rr)
            if rr and info["rerank_status"] != "ok":
                row["top"][name], row["scores"][name] = None, None
                row["rerank_status"] = info["rerank_status"]
                continue
            pages = [new_pages(h) for h in hits]
            row["top"][name] = [p[0] for p in pages]
            row["scores"][name] = score(pages, gold_pages, gold_docs)
        rows.append(row)

    keys = ("page_hit@1", "page_hit@3", "page_hit@5", "page_mrr", "doc_hit@5")
    summary = {}
    for s in SYSTEMS:
        rs = [r["scores"][s] for r in rows if r["scores"].get(s)]
        summary[s] = ({k: metrics.bootstrap([x[k] for x in rs]) for k in keys} if rs
                      else "not measured (reranker unavailable)")
        multi = [x for r, x in ((r, r["scores"].get(s)) for r in rows) if x and r["category"] == "multi_document"]
        if multi and isinstance(summary[s], dict):
            summary[s]["all_docs@5 (multi_document)"] = metrics.bootstrap([x["all_docs@5"] for x in multi])
    diffs = {}
    for a, b in PAIRS:
        for k in ("page_hit@5", "page_mrr"):
            av = {r["id"]: r["scores"][a][k] for r in rows if r["scores"].get(a)}
            bv = {r["id"]: r["scores"][b][k] for r in rows if r["scores"].get(b)}
            if av and bv:
                diffs[f"{b} - {a}: {k}"] = metrics.paired_diff(av, bv)
    res = {"kind": "compare_old_new_retrieval", "collection": "reference",
           "created_at": datetime.now(UTC).isoformat(timespec="seconds"), "draft": draft,
           "question_status": "DRAFT: includes unreviewed questions; a pipeline check, not a result" if draft
           else "human-reviewed questions only",
           "n_items": len(rows), "n_reviewed": sum(r["reviewed"] for r in rows), "k": K,
           "scoring": "page level: a retrieved chunk hits when it covers a gold page",
           "new_index": {"content_hash": index.manifest.get("content_hash"), "n_chunks": len(index.chunks),
                         "embedder": index.manifest.get("embedder")},
           "summary": summary, "paired_differences": diffs, "items": rows}
    out = settings.results_dir / "reference" / ("draft" if draft else "")
    atomic_write_json(out / "compare_old_new.json", res)
    atomic_write_text(out / "compare_old_new.md", render_md(res))
    res["path"] = str(out / "compare_old_new.md")
    return res


def _fmt(b) -> str:
    if not isinstance(b, dict) or b.get("value") is None:
        return "not measured"
    return f"{b['value']:.3f} [{b['ci95'][0]:.3f}, {b['ci95'][1]:.3f}]"


def render_md(res: dict) -> str:
    title = "Old vs new retrieval on the reference questions" + (" (DRAFT)" if res["draft"] else "")
    lines = [f"# {title}", "",
             "Generated by `python scripts/gridmind/compare_reference_retrieval.py`"
             + (" --draft" if res["draft"] else "") + f" at {res['created_at']}. Do not edit by hand.", ""]
    if res["draft"]:
        lines += ["> DRAFT: the questions and gold pages have NOT been reviewed by a human. These numbers check the",
                  "> pipeline; they are not results and must not be quoted.", ""]
    lines += [f"- Questions: {res['n_items']} ({res['question_status']}; reviewed: {res['n_reviewed']}).",
              f"- Scoring: {res['scoring']}; top {res['k']} for every system (the old pipeline returns 5).",
              "- Old: `src/rag` (its own chunker and index of the same PDFs). New: gridmind_rag reference "
              f"collection ({res['new_index']['n_chunks']} page/paragraph chunks, {res['new_index']['embedder']}).",
              "- 95% bootstrap confidence intervals in brackets.", "", "## Summary", "",
              "| System | page hit@1 | page hit@3 | page hit@5 | page MRR | doc hit@5 |", "|---|---|---|---|---|---|"]
    for s, t in res["summary"].items():
        if isinstance(t, str):
            lines.append(f"| {s} | {t} | | | | |")
            continue
        lines.append(f"| {s} | " + " | ".join(_fmt(t[k]) for k in ("page_hit@1", "page_hit@3", "page_hit@5",
                                                                     "page_mrr", "doc_hit@5")) + " |")
    multi = {s: t.get("all_docs@5 (multi_document)") for s, t in res["summary"].items() if isinstance(t, dict)}
    if any(multi.values()):
        lines += ["", "Multi-document questions, every gold document in the top 5: " +
                  "; ".join(f"{s} {_fmt(v)}" for s, v in multi.items() if v)]
    lines += ["", "## Paired differences (new minus old, same questions)", ""]
    lines += [f"- {k}: {_fmt(v)}" for k, v in res["paired_differences"].items()] or ["- none"]
    lines += ["", "## Side by side (top 3 pages)", "",
              "| Id | Category | Gold pages | Old (hybrid+rerank) | New (hybrid) | New (hybrid+rerank) |",
              "|---|---|---|---|---|---|"]
    for r in res["items"]:
        def cell(name, r=r):
            top, sc = r["top"].get(name), r["scores"].get(name)
            if top is None:
                return "not measured"
            mark = "hit" if sc and sc["page_hit@5"] else "miss"
            return f"{mark}: " + ", ".join(top[:3])
        lines.append(f"| {r['id']} | {r['category']} | {', '.join(r['gold_pages'])} | {cell('old_hybrid_rerank')} | "
                     f"{cell('new_hybrid')} | {cell('new_hybrid_rerank')} |")
    return "\n".join(lines) + "\n"


def to_json(res: dict) -> str:
    return json.dumps(res, indent=1, ensure_ascii=False)
