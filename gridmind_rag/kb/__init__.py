"""The scaled ``reference`` knowledge base: real, openly licensed documents, collected and quality-checked.

    python -m scripts.kb_collect collect [osti|openalex|iea_pvps|india|nist|seed|all]  # candidates (network)
    python -m scripts.kb_collect download [--limit N]                    # polite, cached, resumable (network)
    python -m gridmind_rag.kb build                                                  # quality pipeline + index
    python -m gridmind_rag.kb status | report

The network side lives in ``scripts/kb_collect`` because ``gridmind_rag`` holds no network code outside its
LLM client (a hard rule with a test).

Layout:
* ``kb/manifest.csv`` (tracked): one row per document with its licence and where the licence was read; ``status``
  says what happened to it (candidate, downloaded, accepted, or a skip reason). Unknown fields are empty (null).
* ``kb/skipped.csv`` (tracked): every candidate not ingested, with the reason.
* ``kb/state/`` (tracked): each collector's progress (restart point) and its log of what it skipped and why.
* The downloaded files live OUTSIDE the OneDrive project folder by default (``GRIDMIND_KB_CACHE``, default
  ``%LOCALAPPDATA%/gridmind_kb_cache``): several GB of PDFs must not sync, and they are never committed.
* The index is ``<GRIDMIND_KB_CACHE>/index``; the reference collection reads it when
  ``GRIDMIND_REFERENCE_SOURCE=kb`` (default ``sources_csv``: the 12-document collection, unchanged).

Only documents whose licence permits storing and indexing them are ingested (``licence.py``); synthetic documents
are listed with ``synthetic = true`` and never count toward the document total.
"""

from __future__ import annotations

import os
from pathlib import Path

from gridmind_rag.config import PROJECT_ROOT

KB_DIR = PROJECT_ROOT / "kb"
MANIFEST = KB_DIR / "manifest.csv"
SKIPPED = KB_DIR / "skipped.csv"
STATE_DIR = KB_DIR / "state"
USER_AGENT = "GridMind-KB-Builder/1.0 (non-commercial research corpus builder; honours robots.txt and crawl delays)"


def cache_dir() -> Path:
    env = os.environ.get("GRIDMIND_KB_CACHE")
    if env:
        return Path(env)
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".cache")
    return Path(base) / "gridmind_kb_cache"


def index_dir() -> Path:
    return cache_dir() / "index"
