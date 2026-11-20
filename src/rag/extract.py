"""PDF text extraction, page by page (citations must point to a page).

Scanned documents are REJECTED LOUDLY: if the extracted text averages fewer than
``CFG.KB_MIN_CHARS_PER_PAGE`` non-whitespace characters per page, the file is reported as needing
OCR or removal instead of silently producing empty chunks — the most common way a RAG pipeline
fails invisibly.

Two-column layouts: pdfplumber's line-by-line text merges the left and right columns of a page into
one interleaved line. A page is two-column when a vertical gutter in the central band is crossed by
almost no word while both sides hold substantial text. In documents where at least
``CFG.KB_TWO_COLUMN_MIN_SHARE`` of pages are two-column (papers, slide decks, annual reports), those
pages are read band by band: full-width lines (titles, headers) in place, and between them the left
column, then the right. Documents with only isolated gutter pages keep line order there — those
pages are mostly tables and figures, where a column split would break table rows.

Extraction is cached per document in ``CFG.KB_PAGES_PARQUET`` keyed by ``doc_id`` + content hash +
``EXTRACTOR_VERSION``, so adding documents later re-extracts only the new or changed files.
"""
from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CFG
from src.utils.logging_setup import get_logger

log = get_logger(__name__)


class ScannedDocumentError(ValueError):
    """The PDF has (almost) no extractable text: it needs OCR or must be removed."""


@dataclass(frozen=True)
class SourceDoc:
    doc_id: str
    path: Path
    title: str
    publisher: str
    year: int
    tier: int
    family: str
    url: str
    content_hash: str


def file_hash(path: Path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:16]


def discover(kb_dir: Path = CFG.KB_DIR) -> tuple[list[SourceDoc], list[dict]]:
    """Documents present in family folders that have a ``sources.csv`` row.

    Returns ``(docs, problems)``; a file without metadata (or metadata without a file) is a
    problem, never silently indexed — tier and family feed the confidence score.
    """
    meta: dict[str, dict] = {}
    src = kb_dir / "sources.csv"
    if src.exists():
        with src.open(newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh, skipinitialspace=True):
                r = {k.strip(): (v or "").strip() for k, v in r.items() if k}
                if r.get("filename"):
                    meta[Path(r["filename"]).name] = r
    docs, problems = [], []
    for fam_dir in sorted(p for p in kb_dir.iterdir() if p.is_dir() and p.name[:1].isalpha() and "_" in p.name):
        for pdf in sorted(fam_dir.glob("*.pdf")):
            r = meta.get(pdf.name)
            if r is None:
                problems.append({"file": str(pdf.relative_to(kb_dir)), "problem": "no sources.csv row: not indexed"})
                continue
            try:
                docs.append(SourceDoc(doc_id=pdf.stem, path=pdf, title=r["title"], publisher=r["publisher"],
                                      year=int(r["year"]), tier=int(r["tier"]), family=fam_dir.name,
                                      url=r.get("url", ""), content_hash=file_hash(pdf)))
            except (KeyError, ValueError) as exc:
                problems.append({"file": str(pdf.relative_to(kb_dir)), "problem": f"bad sources.csv row: {exc}"})
    if len(docs) > CFG.KB_MAX_DOCUMENTS:
        problems.append({"file": "*", "problem": f"{len(docs)} documents exceed the scope cap {CFG.KB_MAX_DOCUMENTS}; "
                                                  "only the first by family/name order are indexed"})
        docs = docs[:CFG.KB_MAX_DOCUMENTS]
    return docs, problems


EXTRACTOR_VERSION = "2-columns"
_TEXT_KW = {"x_tolerance": 1.5, "y_tolerance": 3}


def find_gutter(words: list[dict], width: float) -> float | None:
    """x position of a two-column gutter, or None. Crossed by <= 2 % of words, >= 25 % of words each side."""
    if len(words) < 80:
        return None
    x0 = np.array([w["x0"] for w in words])
    x1 = np.array([w["x1"] for w in words])
    xs = np.arange(0.30 * width, 0.70 * width, 2.0)
    cross = ((x0[None, :] < xs[:, None]) & (x1[None, :] > xs[:, None])).sum(axis=1)
    g = float(xs[int(np.argmin(cross))])
    n = len(words)
    if cross.min() <= 0.02 * n and (x1 <= g).sum() >= 0.25 * n and (x0 >= g).sum() >= 0.25 * n:
        return g
    return None


def column_text(page, words: list[dict], gutter: float) -> str:
    """Text of a two-column page: full-width bands in place, left then right column between them."""
    def text(bbox):
        x0, top, x1, bottom = bbox
        if bottom - top < 1:
            return ""
        return page.within_bbox((x0, top, x1, bottom)).extract_text(**_TEXT_KW) or ""

    wide = sorted((w["top"], w["bottom"]) for w in words if w["x0"] < gutter < w["x1"])
    bands: list[list[float]] = []                       # merged vertical extents of full-width lines
    for t, b in wide:
        if bands and t <= bands[-1][1] + 2:
            bands[-1][1] = max(bands[-1][1], b)
        else:
            bands.append([t, b])
    parts, y = [], 0.0
    for t, b in bands + [[page.height, page.height]]:
        top, bottom = y, max(y, t - 0.5)
        parts += [text((0, top, gutter, bottom)), text((gutter, top, page.width, bottom))]
        if b > t:
            parts.append(text((0, max(0.0, t - 0.5), page.width, min(page.height, b + 0.5))))
        y = min(page.height, b + 0.5)
    return "\n".join(p for p in parts if p.strip())


def extract_pages(path: Path) -> tuple[list[str], dict]:
    """Text of every page (index 0 = page 1) and layout stats.

    Pages are read in pdfplumber line order unless the document is two-column (see module docstring).
    """
    import pdfplumber
    out, gutters = [], []
    with pdfplumber.open(str(path)) as pdf:
        pages = list(pdf.pages)
        words = []
        for page in pages:
            try:
                w = page.extract_words(**_TEXT_KW)
            except Exception:
                w = []
            words.append(w)
            gutters.append(find_gutter(w, page.width))
        share = sum(g is not None for g in gutters) / max(len(pages), 1)
        columnar = share >= CFG.KB_TWO_COLUMN_MIN_SHARE
        for page, w, g in zip(pages, words, gutters):
            try:
                out.append(column_text(page, w, g) if (columnar and g is not None) else
                           (page.extract_text(**_TEXT_KW) or ""))
            except Exception as exc:                    # one broken page must not lose the document
                log.warning("page %d of %s failed: %s", page.page_number, Path(path).name, exc)
                out.append("")
    stats = {"two_column_pages": int(sum(g is not None for g in gutters)), "two_column_share": share,
             "column_extraction": columnar}
    return out, stats


def check_extractable(pages: list[str], name: str) -> dict:
    """Raise ``ScannedDocumentError`` when text per page is below the threshold."""
    n = max(len(pages), 1)
    chars = sum(len("".join(p.split())) for p in pages)
    empty = sum(1 for p in pages if len("".join(p.split())) < 20)
    stats = {"pages": len(pages), "chars": chars, "chars_per_page": chars / n, "empty_pages": empty}
    if chars / n < CFG.KB_MIN_CHARS_PER_PAGE:
        raise ScannedDocumentError(f"{name}: {chars / n:.0f} extractable characters per page "
                                   f"(threshold {CFG.KB_MIN_CHARS_PER_PAGE:g}) — scanned image? Needs OCR or removal.")
    return stats


def extract_all(docs: list[SourceDoc]) -> tuple[pd.DataFrame, list[dict]]:
    """Per-page text for every doc, reusing cached pages whose content hash is unchanged.

    Returns ``(pages_df, rejected)`` where pages_df has doc_id, content_hash, page (1-based), text.
    """
    cols = ["doc_id", "content_hash", "page", "text", "extractor", "column_extraction"]
    cache = pd.read_parquet(CFG.KB_PAGES_PARQUET) if CFG.KB_PAGES_PARQUET.exists() else pd.DataFrame(columns=cols)
    if "extractor" not in cache:
        cache = cache.assign(extractor="1", column_extraction=False)
    keep, rejected, frames = [], [], []
    for d in docs:
        hit = cache.loc[(cache["doc_id"] == d.doc_id) & (cache["content_hash"] == d.content_hash)
                        & (cache["extractor"] == EXTRACTOR_VERSION)]
        if len(hit):
            frames.append(hit)
            keep.append(d.doc_id)
            continue
        log.info("extracting %s", d.path.name)
        pages, layout = extract_pages(d.path)
        try:
            stats = check_extractable(pages, d.path.name)
        except ScannedDocumentError as exc:
            log.error("REJECTED %s", exc)
            rejected.append({"doc_id": d.doc_id, "file": d.path.name, "reason": str(exc)})
            continue
        log.info("  %d pages, %.0f chars/page, %d empty pages; two-column pages %d (%.0f%%) -> %s",
                 stats["pages"], stats["chars_per_page"], stats["empty_pages"], layout["two_column_pages"],
                 100 * layout["two_column_share"], "column-aware" if layout["column_extraction"] else "line order")
        frames.append(pd.DataFrame({"doc_id": d.doc_id, "content_hash": d.content_hash,
                                    "page": range(1, len(pages) + 1), "text": pages, "extractor": EXTRACTOR_VERSION,
                                    "column_extraction": layout["column_extraction"]}))
    out = pd.concat(frames, ignore_index=True) if frames else cache.iloc[0:0]
    CFG.KB_PAGES_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(CFG.KB_PAGES_PARQUET, index=False)
    return out, rejected
