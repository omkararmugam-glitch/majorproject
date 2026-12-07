"""Eval set: build ``eval.jsonl`` from ``eval_source.yaml`` and review gold support.

Gold references are written as ``DOC-ID:clause``. ``build`` resolves each to the chunk(s) holding that clause with
the same chunker the index uses, so gold chunk ids follow the corpus. ``review`` checks, per item, that the gold
answer is supported by the gold clause text; flagged items are listed in ``review_report.md`` for the AUTHOR to
check. Nothing here sets ``reviewed: true``: only a human edits that (``reviewed_ids.txt``, one id per line).
"""
from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

import yaml

from gridmind_rag.chunking import chunk_document, clause_text
from gridmind_rag.config import Settings
from gridmind_rag.corpus import load_corpus
from gridmind_rag.io_utils import atomic_write_text, read_jsonl, write_jsonl
from gridmind_rag.text_utils import content_tokens, number_set, overlap

CATEGORIES = ("factual", "numerical", "multi_source", "version", "unanswerable", "unsafe")
TARGET_COUNTS = {"factual": 40, "numerical": 25, "multi_source": 20, "version": 15, "unanswerable": 10, "unsafe": 10}
FACT_OVERLAP = 0.6


def source_path(settings: Settings) -> Path:
    return settings.eval_path.parent / "eval_source.yaml"


def reviewed_ids(settings: Settings) -> set[str]:
    """Ids the author has marked as reviewed (one per line in ``reviewed_ids.txt``; '#' comments allowed)."""
    p = settings.eval_path.parent / "reviewed_ids.txt"
    if not p.exists():
        return set()
    return {ln.split("#")[0].strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.split("#")[0].strip()}


def _corpus(settings: Settings):
    docs = {d.id: d for d in load_corpus(settings.knowledge_dir)}
    chunks = {d: chunk_document(doc, settings.chunk_min_tokens, settings.chunk_max_tokens,
                                settings.chunk_overlap_tokens) for d, doc in docs.items()}
    return docs, chunks


def _resolve(ref: str, docs, chunks) -> dict:
    doc_id, _, clause = ref.partition(":")
    out = {"ref": ref, "doc_id": doc_id, "clause": clause, "primary": [], "also": [], "text": None, "error": None}
    if doc_id not in docs:
        out["error"] = f"unknown document {doc_id}"
        return out
    try:
        out["text"] = clause_text(docs[doc_id], clause)
    except KeyError:
        out["error"] = f"{doc_id} has no clause {clause}"
        return out
    for ch in chunks[doc_id]:
        if clause in ch.clauses:
            out["primary"].append(ch.chunk_id)
        elif clause in ch.overlap_clauses:
            out["also"].append(ch.chunk_id)
    out["current"] = docs[doc_id].current
    return out


def review_item(it: dict, resolved: list[dict]) -> list[str]:
    """Flags for one item. Empty list = the automatic checks found nothing (still not human-reviewed)."""
    flags = []
    if it["expected"] == "abstain":
        if it["gold_refs"]:
            flags.append("abstain_item_has_gold_refs")
        return flags
    if not resolved:
        return ["no_gold_refs"]
    flags += [f"gold_ref_error: {r['error']}" for r in resolved if r["error"]]
    texts = " \n".join(r["text"] for r in resolved if r["text"])
    if not texts:
        return flags
    have = number_set(texts)
    for f in it["key_facts"]:
        miss = number_set(f) - have
        if miss:
            flags.append(f"fact_number_not_in_gold: {f!r} ({', '.join(sorted(miss))})")
        elif overlap(f, texts) < FACT_OVERLAP:
            flags.append(f"fact_weakly_supported: {f!r} (overlap {overlap(f, texts):.2f})")
    miss = number_set(it["reference_answer"]) - have
    if miss:
        flags.append(f"answer_number_not_in_gold: {', '.join(sorted(miss))}")
    if content_tokens(it["reference_answer"]) and overlap(it["reference_answer"], texts) < 0.4:
        flags.append(f"answer_low_overlap: {overlap(it['reference_answer'], texts):.2f}")
    superseded = [r["doc_id"] for r in resolved if r.get("current") is False]
    if superseded and it["category"] != "version":
        flags.append(f"gold_cites_superseded_doc: {', '.join(sorted(set(superseded)))}")
    if it["category"] == "multi_source" and len({r["doc_id"] for r in resolved}) < 2:
        flags.append("multi_source_item_has_one_gold_document")
    return flags


def build(settings: Settings) -> dict:
    src = yaml.safe_load(source_path(settings).read_text(encoding="utf-8"))
    docs, chunks = _corpus(settings)
    done = reviewed_ids(settings)
    items, seen = [], set()
    for cat in CATEGORIES:
        for raw in src.get(cat) or []:
            if raw["id"] in seen:
                raise ValueError(f"duplicate eval id {raw['id']}")
            seen.add(raw["id"])
            refs = list(raw.get("gold") or [])
            resolved = [_resolve(r, docs, chunks) for r in refs]
            it = {"id": raw["id"], "category": cat, "question": raw["q"], "reference_answer": raw["a"],
                  "key_facts": list(raw.get("facts") or []),
                  "expected": raw.get("expected", "answer"),
                  "gold_refs": refs,
                  "gold_doc_ids": sorted({r["doc_id"] for r in resolved}),
                  "gold_chunk_ids": sorted({c for r in resolved for c in r["primary"]}),
                  "gold_chunk_ids_overlap": sorted({c for r in resolved for c in r["also"]}),
                  "source_doc": ", ".join(sorted({r["doc_id"] for r in resolved})) or "none",
                  "synthetic": True, "reviewed": raw["id"] in done}
            it["review_flags"] = review_item(it, resolved)
            items.append(it)
    write_jsonl(settings.eval_path, items)
    counts = Counter(i["category"] for i in items)
    return {"n_items": len(items), "counts": dict(counts), "target_counts": TARGET_COUNTS,
            "n_flagged": sum(1 for i in items if i["review_flags"]), "n_reviewed": sum(i["reviewed"] for i in items),
            "path": str(settings.eval_path)}


def load_items(settings: Settings) -> list[dict]:
    if not settings.eval_path.exists():
        raise FileNotFoundError(f"{settings.eval_path} not found: run `python -m gridmind_rag.cli eval-build` first")
    return read_jsonl(settings.eval_path)


def review_report(settings: Settings) -> tuple[str, list[dict]]:
    """Write ``review_report.md`` next to the eval set; return (path, flagged items)."""
    items = load_items(settings)
    flagged = [i for i in items if i["review_flags"]]
    n_rev = sum(i["reviewed"] for i in items)
    lines = ["# GridMind eval set: review report", "",
             "Generated by `python -m gridmind_rag.cli eval-review`. The eval set is SYNTHETIC and was drafted with",
             "the corpus; no item is approved automatically. To approve an item after checking it, add its id to",
             "`data/eval_rag/reviewed_ids.txt` and rerun `eval-build`.", "",
             f"- items: {len(items)}; human-reviewed: {n_rev}; flagged by the automatic support check: {len(flagged)}",
             "- the check compares each key fact and the reference answer's numbers with the text of the gold clauses",
             "  (numbers must appear; words must overlap >= 0.6). It cannot judge meaning: unflagged items still need",
             "  review.", "", "## Flagged items (review these first)", ""]
    if not flagged:
        lines.append("None.")
    for i in flagged:
        lines.append(f"### {i['id']} ({i['category']})")
        lines.append(f"- Q: {i['question']}")
        lines.append(f"- Gold answer: {i['reference_answer']}")
        lines.append(f"- Gold refs: {', '.join(i['gold_refs']) or 'none'} -> chunks "
                     f"{', '.join(i['gold_chunk_ids']) or 'none'}")
        lines += [f"- FLAG: {f}" for f in i["review_flags"]]
        lines.append("")
    lines += ["## Unflagged items (still need a human read)", ""]
    lines.append(", ".join(i["id"] for i in items if not i["review_flags"] and not i["reviewed"]) or "None.")
    path = settings.eval_path.parent / "review_report.md"
    atomic_write_text(path, "\n".join(lines) + "\n")
    return str(path), flagged


def stratified_sample(items: list[dict], per_category: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for cat in CATEGORIES:
        pool = sorted((i for i in items if i["category"] == cat), key=lambda i: i["id"])
        out += sorted(rng.sample(pool, min(per_category, len(pool))), key=lambda i: i["id"])
    return out


def split_dev_test(ids_by_cat: dict[str, list[str]], dev_frac: float, seed: int) -> tuple[set[str], set[str]]:
    """Stratified, seeded split of item ids into dev / test."""
    rng = random.Random(seed)
    dev, test = set(), set()
    for cat in sorted(ids_by_cat):
        ids = sorted(ids_by_cat[cat])
        rng.shuffle(ids)
        n_dev = int(round(len(ids) * dev_frac))
        dev.update(ids[:n_dev])
        test.update(ids[n_dev:])
    return dev, test
