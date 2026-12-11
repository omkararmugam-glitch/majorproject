"""``kb build``: the quality pipeline over every downloaded document, then the index.

downloaded -> text extraction (existing loader, parallel processes, page text cached per file hash) -> language and
length checks -> exact dedupe (file sha256, normalised-text hash) -> near dedupe (MinHash, ``quality.py``) ->
accepted. Then ``gridmind_rag.index.build_index(collection="reference")`` with ``reference_source="kb"`` chunks the
accepted documents with the reference collection's page/paragraph chunker, attaches the manifest metadata to every
chunk, embeds them (the configured bge-small) and writes the BM25 + dense index under ``<cache>/index``.

The build is restartable: extraction results are cached, and the index reuses unchanged documents' chunks and
vectors.
"""

from __future__ import annotations

import gzip
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from . import cache_dir
from . import manifest as M
from . import quality as Q
from .files import doc_path, local_seed

log = logging.getLogger("gridmind_rag.kb.build")
TIER_RANK = {"core": 0, "supporting": 1, "background": 2, "": 3}


def pages_path(sha: str) -> Path:
    return cache_dir() / "pages" / f"{sha}.json.gz"


def load_pages(sha: str) -> list[str] | None:
    p = pages_path(sha)
    if not p.exists():
        return None
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        d = json.load(fh)
    return d.get("pages")


def file_for(row: dict) -> Path:
    seed = local_seed(row)
    return seed if seed is not None else doc_path(row["id"])


def extract_all(rows: list[dict], workers: int) -> dict[str, dict]:
    """sha256 -> {"pages": [...]} or {"error": ...}; cached on disk (errors too)."""
    out: dict[str, dict] = {}
    todo = []
    for r in rows:
        p = pages_path(r["sha256"])
        if p.exists():
            with gzip.open(p, "rt", encoding="utf-8") as fh:
                out[r["sha256"]] = json.load(fh)
        elif r["sha256"] not in {t[0] for t in todo}:
            todo.append((r["sha256"], str(file_for(r))))
    (cache_dir() / "pages").mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(Q.extract, path): sha for sha, path in todo}
        for n, f in enumerate(as_completed(futs), start=1):
            sha = futs[f]
            try:
                res = f.result()
            except Exception as exc:  # noqa: BLE001  (a worker crash on one file)
                res = {"error": f"unreadable (worker {type(exc).__name__})"}
            res.pop("stats", None)
            with gzip.open(pages_path(sha), "wt", encoding="utf-8") as fh:
                json.dump(res, fh)
            out[sha] = res
            if n % 25 == 0 or n == len(todo):
                log.info("extracted %d/%d (%.0f s)", n, len(todo), time.perf_counter() - t0)
    return out


def _year(r: dict) -> int:
    try:
        return int(r["year"])
    except (TypeError, ValueError):
        return 0


def quality(workers: int = 12) -> dict:
    rows = M.read()
    pool = [
        r
        for r in M.real(rows)
        if r["status"] in ("downloaded", "accepted")
        or r["status"].startswith("skipped:near_duplicate")
        or r["status"].startswith("skipped:duplicate")
    ]
    ext = extract_all(pool, workers)
    skips, info = [], {}
    by_sha: dict[str, str] = {}
    by_text: dict[str, str] = {}
    sigs = {}
    keep_key = {}
    # keeper preference: better tier, newer year, longer text; ties by id (deterministic)
    for r in sorted(pool, key=lambda r: (TIER_RANK.get(r["tier"], 3), -_year(r), r["id"])):
        res = ext.get(r["sha256"]) or {"error": "unreadable (no extraction result)"}
        if "error" in res:
            _skip(r, res["error"].split(" ")[0], res["error"], skips)
            if res.get("n_pages"):
                r["pages"] = res["n_pages"]
            continue
        pages = res["pages"]
        ws = Q.words(" ".join(pages))
        r["pages"] = len(pages)
        bad = Q.check(ws)
        if bad:
            _skip(r, bad.split(" ")[0], bad, skips)
            continue
        r["language"] = "en"
        if r["sha256"] in by_sha:
            _skip(r, "duplicate", f"duplicate (same file as {by_sha[r['sha256']]})", skips)
            continue
        th = Q.text_hash(ws)
        if th in by_text:
            _skip(r, "duplicate", f"duplicate (same text as {by_text[th]})", skips)
            continue
        by_sha[r["sha256"]], by_text[th] = r["id"], r["id"]
        sigs[r["id"]] = Q.minhash(ws)
        keep_key[r["id"]] = (TIER_RANK.get(r["tier"], 3), -_year(r), -len(ws), r["id"])
        info[r["id"]] = len(ws)
    dropped = set()
    pairs = Q.near_duplicates(sigs)
    for a, b, j in pairs:
        if a in dropped or b in dropped:
            continue
        keep, lose = (a, b) if keep_key[a] <= keep_key[b] else (b, a)
        dropped.add(lose)
        r = next(x for x in pool if x["id"] == lose)
        _skip(
            r,
            "near_duplicate",
            f"near_duplicate_of:{keep} (estimated Jaccard {j:.2f} >= {Q.NEAR_DUP_THRESHOLD})",
            skips,
        )
    accepted = 0
    for r in pool:
        if r["id"] in sigs and r["id"] not in dropped:
            r["status"] = "accepted"
            accepted += 1
    with M.LOCK:
        cur = {x["id"]: x for x in M.read()}
        for r in pool:
            cur[r["id"]] = r
        M.write(list(cur.values()))
        M.add_skipped(skips)
    return {
        "checked": len(pool),
        "accepted": accepted,
        "skipped": len(skips),
        "near_duplicate_pairs": len(pairs),
        "near_dup_threshold": Q.NEAR_DUP_THRESHOLD,
    }


def _skip(r: dict, code: str, reason: str, skips: list[dict]) -> None:
    r["status"] = f"skipped:{code}"
    skips.append(
        {
            "id": r["id"],
            "title": r["title"],
            "source_url": r["source_url"],
            "collector": r["collector"],
            "stage": "quality",
            "reason": reason,
        }
    )


def build(workers: int = 12, skip_index: bool = False) -> dict:
    q = quality(workers)
    if skip_index:
        return {"quality": q}
    from gridmind_rag.config import load_settings
    from gridmind_rag.index import Progress, build_index

    s = load_settings(reference_source="kb")
    man = build_index(s, collection="reference", progress=Progress(lambda m: log.info(m)))
    return {
        "quality": q,
        "index": {k: man.get(k) for k in ("n_documents", "n_chunks", "built_at", "content_hash", "embedder", "build")},
    }
