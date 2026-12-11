"""Accepted kb documents as index sources for the ``reference`` collection (``reference_source = "kb"``).

Every chunk carries the manifest metadata: domain, region, year, publisher, doc_type, tier, licence,
licence_source, source_url, synthetic (always false here), plus the fields the retriever already uses
(collection, asset_type, version, current). A seed document keeps its existing short id (``T13-21``...) so the
existing reference questions and citations still resolve; other documents use the manifest id.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from gridmind_rag.config import Settings

from . import manifest as M

DOMAIN_ASSET = {
    "solar_pv": "solar",
    "pv_forecasting": "solar",
    "pv_faults": "solar",
    "solar_resource": "solar",
    "om": "solar",
    "bess": "bess",
    "wind": "wind",
    "grid_integration": "grid",
    "grid_cybersecurity": "grid",
    "regulation": "general",
    "ai_safety": "general",
    "general_energy": "general",
}


@dataclass
class KbSource:
    doc_id: str
    path: Path
    sha256: str
    meta: dict = field(default_factory=dict)

    @property
    def source_path(self) -> str:
        return self.meta["source_path"]


def doc_short_id(row: dict) -> str:
    from gridmind_rag.reference import short_id

    ext = row.get("external_id") or ""
    if row.get("collector") == "seed" and ext.startswith("local:"):
        return short_id(ext.split(":", 1)[1].rsplit(".", 1)[0])
    return row["id"].upper()


def meta_for(row: dict, sid: str) -> dict:
    year = int(row["year"]) if (row.get("year") or "").isdigit() else None
    return {
        "id": sid,
        "title": row["title"] or sid,
        "doc_type": row["doc_type"] or None,
        "asset_type": DOMAIN_ASSET.get(row["domain"], "general"),
        "version": row["edition"] or str(year or ""),
        "effective_date": "",
        "supersedes": None,
        "synthetic": False,
        "source_path": f"kb/{row['id']}",
        "poisoned": False,
        "superseded_by": None,
        "current": True,
        "collection": "reference",
        "publisher": row["publisher"] or None,
        "year": year,
        "url": row["source_url"] or None,
        "source_url": row["source_url"] or None,
        "tier": row["tier"] or None,
        "domain": row["domain"] or None,
        "region": row["region"] or None,
        "edition": row["edition"] or None,
        "licence": row["licence"] or None,
        "licence_source": row["licence_source"] or None,
        "kb_id": row["id"],
        "file_stem": row["id"],
        "topic": row["domain"] or None,
        "topic_family": row["domain"] or None,
    }


def kb_sources(s: Settings, out_dir: Path) -> tuple[list, dict]:
    """Same contract as ``index._reference_sources``: (sources with make_chunks, extra)."""
    from gridmind_rag.index import _Source
    from gridmind_rag.reference import chunk_pages

    from .build import file_for, load_pages

    rows = M.accepted(M.read())
    extra = {"n_documents": len(rows), "problems": [], "rejected": [], "page_origin": {}}
    out, seen = [], set()
    for r in rows:
        sid = doc_short_id(r)
        if sid in seen:
            extra["problems"].append({"file": r["id"], "problem": f"short id {sid} already used"})
            continue
        seen.add(sid)
        src = KbSource(sid, file_for(r), r["sha256"], meta_for(r, sid))

        def make(src=src, r=r):
            pages = load_pages(r["sha256"])
            if pages is None:
                extra["rejected"].append({"doc_id": src.doc_id, "file": r["id"], "reason": "no extracted pages"})
                return []
            extra["page_origin"][src.doc_id] = "kb page cache"
            chunks = chunk_pages(src, pages, s.chunk_max_tokens)
            for c in chunks:
                c["meta"] = dict(src.meta)
            return chunks

        out.append(_Source(src.source_path, r["sha256"], sid, None, src.meta, make))
    return out, extra
