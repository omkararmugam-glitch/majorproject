"""Where kb documents live on disk (no network code here: downloads are in ``scripts/kb_collect``)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from gridmind_rag.config import PROJECT_ROOT

from . import cache_dir


def doc_path(row_id: str) -> Path:
    return cache_dir() / "docs" / f"{row_id}.pdf"


def local_seed(row: dict) -> Path | None:
    ext = row.get("external_id") or ""
    if not ext.startswith("local:"):
        return None
    name = ext.split(":", 1)[1]
    hits = list((PROJECT_ROOT / "data" / "knowledge_base").rglob(name))
    return hits[0] if hits else None


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
