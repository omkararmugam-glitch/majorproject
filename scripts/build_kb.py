"""Build (or incrementally update) the knowledge-base index from data/knowledge_base/.

Usage:
    python scripts/build_kb.py

Only new or changed documents are extracted, chunked and embedded; removed documents are dropped
from the index. Scanned PDFs are rejected loudly (data/processed/kb_rejected.json).
"""
import json

import _bootstrap  # noqa: F401

from src.config import CFG
from src.rag.chunk import build_chunks
from src.rag.embed import build_index
from src.rag.extract import discover, extract_all
from src.utils.io import save_json

if __name__ == "__main__":
    docs, problems = discover()
    pages, rejected = extract_all(docs)
    chunks = build_chunks(docs, pages)
    meta = build_index(chunks)
    save_json({"rejected_scanned": rejected, "metadata_problems": problems}, CFG.KB_REJECTED_JSON)
    print(f"documents found: {len(docs)} | rejected as scanned: {len(rejected)} | metadata problems: {len(problems)}")
    for r in rejected:
        print("  REJECTED", r["file"], "-", r["reason"])
    for p in problems:
        print("  PROBLEM ", p["file"], "-", p["problem"])
    print(json.dumps(meta, indent=2))
