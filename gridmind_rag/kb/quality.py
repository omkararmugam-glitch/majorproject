"""Quality checks between download and indexing. Each check returns a reason or None; thresholds are constants here
and are printed in the report.

* extraction: the existing loader (``src.rag.extract.extract_pages``, pdfplumber, two-column aware), imported only.
  A file it cannot open is ``unreadable``; one below the loader's own characters-per-page threshold
  (``check_extractable``) is ``low_text`` (a scanned PDF: OCR is out of scope, so it is skipped).
* language: English is required (the eval and the answer prompts are English). Detected from the share of the most
  common English function words among the first ``LANG_WORDS`` words (``EN_MIN_SHARE``); this replaces a language
  model and is stated as such. A Hindi or bilingual-first-pages document is skipped as ``language``.
* length: at least ``MIN_WORDS`` words of extracted text (a one-page notice or cover-only file is skipped).
* exact duplicates: the same file bytes (sha256) or the same normalised text.
* near duplicates: MinHash (``NUM_PERM`` permutations over word ``SHINGLE``-grams) with LSH banding; a pair whose
  estimated Jaccard similarity is at least ``NEAR_DUP_THRESHOLD`` is the same content (another URL, version or
  translation with the same text). The kept document is the one with the better tier, then the newer year, then the
  longer text; the other is skipped as ``near_duplicate_of:<id>``.
"""

from __future__ import annotations

import hashlib
import re
import struct
import zlib

import numpy as np

LANG_WORDS = 3000
EN_MIN_SHARE = 0.15
MIN_WORDS = 1500
NUM_PERM = 128
BANDS = 32  # 32 bands x 4 rows: candidate pairs from Jaccard ~0.42 upwards
SHINGLE = 5
MAX_SHINGLES = 60000  # cap per document (the first ~60k word positions) for speed
NEAR_DUP_THRESHOLD = 0.80
EN_WORDS = set(
    [
        "the",
        "of",
        "and",
        "to",
        "in",
        "a",
        "is",
        "that",
        "for",
        "are",
        "as",
        "with",
        "be",
        "by",
        "this",
        "on",
        "or",
        "which",
        "from",
        "at",
        "an",
        "it",
        "not",
        "can",
        "these",
        "have",
        "has",
        "was",
        "were",
        "their",
        "its",
        "also",
        "been",
        "such",
        "than",
        "more",
        "into",
        "other",
        "may",
        "between",
        "other",
        "used",
        "using",
        "will",
        "when",
        "each",
        "all",
        "both",
        "only",
        "should",
    ]
)
_WORD = re.compile(r"[A-Za-zÀ-ɏऀ-ॿ]+")
_rng = np.random.default_rng(20261211)
_A = _rng.integers(1, 2**63, NUM_PERM, dtype=np.uint64) | np.uint64(1)  # odd multipliers
_B = _rng.integers(0, 2**63, NUM_PERM, dtype=np.uint64)


def extract(path: str) -> dict:
    """Run in a worker process. {"pages": [...]} or {"error": reason}."""
    from pathlib import Path

    from src.rag.extract import ScannedDocumentError, check_extractable, extract_pages

    try:
        pages, _layout = extract_pages(Path(path))
    except Exception as exc:  # noqa: BLE001  (corrupt, encrypted or not a PDF)
        return {"error": f"unreadable ({type(exc).__name__})"}
    if not pages:
        return {"error": "empty (no pages)"}
    try:
        stats = check_extractable(pages, Path(path).name)
    except ScannedDocumentError as exc:
        return {"error": "low_text (" + str(exc).split(": ", 1)[-1].split(" —")[0] + ")", "n_pages": len(pages)}
    return {"pages": pages, "stats": stats}


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def language(ws: list[str]) -> tuple[str | None, float]:
    head = ws[:LANG_WORDS]
    if not head:
        return None, 0.0
    share = sum(w in EN_WORDS for w in head) / len(head)
    return ("en" if share >= EN_MIN_SHARE else None), round(share, 3)


def check(ws: list[str]) -> str | None:
    lang, share = language(ws)
    if lang != "en":
        return f"language (English function-word share {share} < {EN_MIN_SHARE})"
    if len(ws) < MIN_WORDS:
        return f"too_short ({len(ws)} words < {MIN_WORDS})"
    return None


def text_hash(ws: list[str]) -> str:
    return hashlib.sha256(" ".join(ws).encode()).hexdigest()


def minhash(ws: list[str]) -> np.ndarray:
    """MinHash signature: NUM_PERM multiply-shift hashes ((a*x + b) mod 2^64, top 32 bits) of the shingle hashes."""
    n = max(len(ws) - SHINGLE + 1, 1)
    sh = {zlib.crc32(" ".join(ws[i : i + SHINGLE]).encode()) for i in range(min(n, MAX_SHINGLES))}
    x = np.fromiter(sh, dtype=np.uint64, count=len(sh))
    out = np.full(NUM_PERM, np.iinfo(np.uint64).max, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for s0 in range(0, len(x), 8192):
            h = (_A[:, None] * x[None, s0 : s0 + 8192] + _B[:, None]) >> np.uint64(32)
            out = np.minimum(out, h.min(axis=1))
    return out


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(a == b))


def near_duplicates(sigs: dict[str, np.ndarray]) -> list[tuple[str, str, float]]:
    """Pairs (id_a, id_b, estimated Jaccard) at or above NEAR_DUP_THRESHOLD, via LSH banding."""
    rows = NUM_PERM // BANDS
    buckets: dict[tuple[int, bytes], list[str]] = {}
    for did, s in sigs.items():
        for b in range(BANDS):
            key = (b, struct.pack(f"{rows}Q", *s[b * rows : (b + 1) * rows].tolist()))
            buckets.setdefault(key, []).append(did)
    pairs: dict[tuple[str, str], float] = {}
    for ids in buckets.values():
        if len(ids) < 2:
            continue
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                k = tuple(sorted((ids[i], ids[j])))
                if k not in pairs:
                    pairs[k] = jaccard(sigs[k[0]], sigs[k[1]])
    return [(a, b, j) for (a, b), j in sorted(pairs.items()) if j >= NEAR_DUP_THRESHOLD]
