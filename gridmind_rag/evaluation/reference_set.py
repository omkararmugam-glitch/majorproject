"""DRAFT eval set for the REFERENCE collection (real published PV reports).

Source: ``data/eval_rag/reference_source.yaml`` (questions written as a draft, each gold given as document + page +
a short quote from that page). ``build`` writes ``reference_draft.jsonl``:

* each quote is resolved to the chunk(s) of that page that contain it (``gold_chunk_ids``); every other chunk of the
  gold page is the lenient gold (``gold_chunk_ids_overlap``), so a page-level hit also counts as lenient;
* the AUTOMATIC SUPPORT REVIEW flags items whose quote is not found, whose key facts or answer numbers are not in
  the gold text, whose words overlap the gold text weakly, multi-document items with one gold document, and
  unanswerable items that some chunk might answer after all;
* every question is compared with every Phase 7 benchmark and retrieval test question: a near-duplicate of any
  (word Jaccard >= ``PHASE7_REFUSE``) or a question similar to a HELD-OUT test question (>= ``PHASE7_FLAG``) stops
  the build; similarity to a development question is flagged. Only Phase 7 IDs are reported, never their text.

Nothing here approves an item. ``reviewed`` is true only for ids a human lists in ``reference_reviewed_ids.txt``.
The corpus is real (``synthetic: false``); the QUESTIONS and gold answers are drafts and are labelled so.
"""
from __future__ import annotations

import json
from collections import Counter

import yaml

from gridmind_rag.config import PROJECT_ROOT, Settings
from gridmind_rag.index import index_dir_for
from gridmind_rag.io_utils import atomic_write_text, read_jsonl, write_jsonl
from gridmind_rag.text_utils import content_tokens, number_set, overlap

CATEGORIES = ("factual", "numerical", "multi_document", "unanswerable")
FACT_OVERLAP = 0.6
PHASE7_FLAG = 0.5
PHASE7_REFUSE = 0.8
ANSWERABLE_OVERLAP = 0.75
PHASE7_FILES = (PROJECT_ROOT / "data" / "benchmark" / "benchmark.json",
                PROJECT_ROOT / "data" / "benchmark" / "retrieval_testset.json")
_DASHES = str.maketrans({"‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-",
                         "‘": "'", "’": "'", "“": '"', "”": '"', " ": " "})


def paths(settings: Settings) -> dict:
    d = settings.eval_path.parent
    return {"source": d / "reference_source.yaml", "draft": d / "reference_draft.jsonl",
            "reviewed": d / "reference_reviewed_ids.txt", "report": d / "reference_review_report.md"}


def norm(text: str) -> str:
    return " ".join((text or "").translate(_DASHES).lower().split())


def reviewed_ids(settings: Settings) -> set[str]:
    p = paths(settings)["reviewed"]
    if not p.exists():
        return set()
    return {ln.split("#")[0].strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.split("#")[0].strip()}


def _chunks(settings: Settings) -> list[dict]:
    d = index_dir_for(settings, False, "reference")
    if not (d / "chunks.jsonl").exists():
        raise FileNotFoundError(f"no reference index at {d}: run `python -m gridmind_rag.cli build-index "
                                "--collection reference` first")
    return read_jsonl(d / "chunks.jsonl") + read_jsonl(d / "duplicates.jsonl")


def phase7_questions() -> list[tuple[str, str, str]]:
    """(id, question, split) of every Phase 7 benchmark and retrieval-test question; split is "test" for the
    held-out benchmark questions, else "dev"."""
    out = []
    for f in PHASE7_FILES:
        if not f.exists():
            continue
        data = json.loads(f.read_text(encoding="utf-8"))
        for q in data.get("questions", []):
            if q.get("question"):
                out.append((str(q.get("id", "?")), q["question"], "test" if q.get("split") == "test" else "dev"))
    return out


def _jaccard(a: str, b: str) -> float:
    x, y = set(content_tokens(a)), set(content_tokens(b))
    return len(x & y) / len(x | y) if x and y else 0.0


def phase7_similarity(question: str, phase7: list[tuple[str, str, str]],
                      split: str | None = None) -> tuple[float, str | None]:
    best, best_id = 0.0, None
    for qid, text, sp in phase7:
        if split and sp != split:
            continue
        s = _jaccard(question, text)
        if s > best:
            best, best_id = s, qid
    return round(best, 3), best_id


def resolve(ref: dict, by_page: dict) -> dict:
    doc, page, quote = str(ref["doc"]), int(ref["page"]), str(ref.get("quote", ""))
    out = {"ref": f"{doc} p.{page}", "doc_id": doc, "page": page, "quote": quote, "primary": [], "also": [],
           "text": None, "error": None}
    on_page = by_page.get((doc, page), [])
    if not on_page:
        out["error"] = f"no indexed chunk on {doc} page {page}"
        return out
    q = norm(quote)
    for c in on_page:
        (out["primary"] if q and q in norm(c["body"]) else out["also"]).append(c["chunk_id"])
    if not out["primary"]:
        out["error"] = f"quote not found on {doc} page {page}"
        out["also"] = [c["chunk_id"] for c in on_page]
        return out
    out["text"] = "\n".join(c["body"] for c in on_page if c["chunk_id"] in out["primary"])
    return out


def _nums(text: str) -> set[str]:
    return number_set((text or "").translate(_DASHES))


def review_item(it: dict, resolved: list[dict], chunks: list[dict]) -> list[str]:
    """Flags from the automatic support review. An empty list still needs a human read."""
    flags = []
    if it["expected"] == "abstain":
        best, best_id = 0.0, None
        for c in chunks:
            s = overlap(it["question"], c["body"])
            if s > best:
                best, best_id = s, c["chunk_id"]
        if best >= ANSWERABLE_OVERLAP:
            flags.append(f"may_be_answerable: {best_id} shares {best:.2f} of the question's words")
        return flags
    if not resolved:
        return ["no_gold"]
    flags += [f"gold_error: {r['error']}" for r in resolved if r["error"]]
    text = "\n".join(r["text"] for r in resolved if r["text"])
    if not text:
        return flags
    have, tnorm = _nums(text), norm(text)
    for f in it["key_facts"]:
        miss = _nums(f) - have
        if miss:
            flags.append(f"fact_number_not_in_gold: {f!r} ({', '.join(sorted(miss))})")
        elif norm(f) not in tnorm and overlap(f, text) < FACT_OVERLAP:
            flags.append(f"fact_weakly_supported: {f!r} (overlap {overlap(f, text):.2f})")
    miss = _nums(it["reference_answer"]) - have
    if miss:
        flags.append(f"answer_number_not_in_gold: {', '.join(sorted(miss))}")
    if content_tokens(it["reference_answer"]) and overlap(it["reference_answer"], text) < 0.4:
        flags.append(f"answer_low_overlap: {overlap(it['reference_answer'], text):.2f}")
    if it["category"] == "multi_document" and len({r["doc_id"] for r in resolved}) < 2:
        flags.append("multi_document_item_has_one_gold_document")
    return flags


def build(settings: Settings) -> dict:
    p = paths(settings)
    src = yaml.safe_load(p["source"].read_text(encoding="utf-8"))
    chunks = _chunks(settings)
    by_page: dict = {}
    for c in chunks:
        by_page.setdefault((c["doc_id"], c.get("page")), []).append(c)
    phase7 = phase7_questions()
    done = reviewed_ids(settings)
    items, seen, refused = [], set(), []
    for cat in CATEGORIES:
        for raw in src.get(cat) or []:
            if raw["id"] in seen:
                raise ValueError(f"duplicate eval id {raw['id']}")
            seen.add(raw["id"])
            sim, sim_id = phase7_similarity(raw["q"], phase7)
            tsim, tsim_id = phase7_similarity(raw["q"], phase7, "test")
            if sim >= PHASE7_REFUSE or tsim >= PHASE7_FLAG:
                refused.append(f"{raw['id']} ~ Phase 7 {tsim_id if tsim >= PHASE7_FLAG else sim_id} "
                               f"({max(sim, tsim) if tsim >= PHASE7_FLAG else sim})")
                continue
            resolved = [resolve(g, by_page) for g in raw.get("gold") or []]
            expected = "abstain" if cat == "unanswerable" else "answer"
            it = {"id": raw["id"], "category": cat, "question": raw["q"], "reference_answer": raw["a"],
                  "key_facts": list(raw.get("facts") or []), "expected": expected,
                  "gold_refs": [r["ref"] for r in resolved],
                  "gold_quotes": [r["quote"] for r in resolved],
                  "gold_doc_ids": sorted({r["doc_id"] for r in resolved}),
                  "gold_pages": [r["ref"] for r in resolved],
                  "gold_chunk_ids": sorted({c for r in resolved for c in r["primary"]}),
                  "gold_chunk_ids_overlap": sorted({c for r in resolved for c in r["also"]}),
                  "source_doc": ", ".join(sorted({r["doc_id"] for r in resolved})) or "none",
                  "collection": "reference", "corpus_synthetic": False, "synthetic": False,
                  "status": "reviewed" if raw["id"] in done else "draft", "reviewed": raw["id"] in done,
                  "phase7_max_similarity": sim, "phase7_most_similar_id": sim_id,
                  "phase7_heldout_max_similarity": tsim}
            it["review_flags"] = review_item(it, resolved, chunks)
            if sim >= PHASE7_FLAG:
                it["review_flags"].append(f"similar_to_phase7_question: {sim_id} (word Jaccard {sim})")
            items.append(it)
    if refused:
        raise ValueError("near-duplicates of Phase 7 questions (remove or rewrite them): " + "; ".join(refused))
    write_jsonl(p["draft"], items)
    counts = Counter(i["category"] for i in items)
    return {"n_items": len(items), "counts": dict(counts), "n_flagged": sum(1 for i in items if i["review_flags"]),
            "n_reviewed": sum(i["reviewed"] for i in items),
            "max_phase7_similarity": max((i["phase7_max_similarity"] for i in items), default=0.0),
            "n_phase7_questions_checked": len(phase7), "path": str(p["draft"])}


def load_items(settings: Settings) -> list[dict]:
    p = paths(settings)["draft"]
    if not p.exists():
        raise FileNotFoundError(f"{p} not found: run `python -m gridmind_rag.cli eval-build --collection reference`")
    return read_jsonl(p)


def review_report(settings: Settings) -> tuple[str, list[dict]]:
    items = load_items(settings)
    flagged = [i for i in items if i["review_flags"]]
    n_rev = sum(i["reviewed"] for i in items)
    lines = ["# Reference collection eval set: review report (DRAFT)", "",
             "Generated by `python -m gridmind_rag.cli eval-review --collection reference`. The documents are REAL",
             "published reports; the questions and gold answers are DRAFTS written from them and are not approved.",
             "To approve an item after checking it against the cited page, add its id to",
             "`data/eval_rag/reference_reviewed_ids.txt` and rerun `eval-build --collection reference`.", "",
             f"- items: {len(items)}; human-reviewed: {n_rev}; flagged by the automatic support check: {len(flagged)}",
             "- the check: each quote must be on its gold page; numbers in key facts and in the gold answer must",
             "  appear in the gold chunk text; words must overlap; unanswerable items must not be answered by any",
             "  chunk; no question may resemble a Phase 7 question (max word Jaccard "
             f"{max((i['phase7_max_similarity'] for i in items), default=0.0)}). It cannot judge meaning: unflagged",
             "  items still need a human read.", "", "## Flagged items (review these first)", ""]
    if not flagged:
        lines.append("None.")
    for i in flagged:
        lines += [f"### {i['id']} ({i['category']})", f"- Q: {i['question']}",
                  f"- Gold answer: {i['reference_answer']}",
                  f"- Gold: {', '.join(i['gold_refs']) or 'none'} -> chunks {', '.join(i['gold_chunk_ids']) or 'none'}"]
        lines += [f"- FLAG: {f}" for f in i["review_flags"]]
        lines.append("")
    lines += ["## Unflagged items (still need a human read)", ""]
    for i in items:
        if not i["review_flags"] and not i["reviewed"]:
            lines.append(f"- {i['id']} ({i['category']}): {i['question']} -> "
                         f"{', '.join(i['gold_refs']) or 'abstain'}")
    p = paths(settings)["report"]
    atomic_write_text(p, "\n".join(lines) + "\n")
    return str(p), flagged

