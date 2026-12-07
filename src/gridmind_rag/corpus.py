"""Load the synthetic knowledge base: markdown files with YAML front matter.

Every document must declare ``id, title, doc_type, asset_type, version, effective_date, supersedes, synthetic``;
``source_path`` is added here (path relative to the project root, POSIX separators). A document without
``synthetic: true`` is rejected: this corpus holds only documents written for the project.

Versioning: a document is *superseded* when another loaded document lists it in ``supersedes`` and that newer
document's effective date has passed. Retrieval uses only current documents unless a query asks about history.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

import yaml

from src.gridmind_rag.config import PROJECT_ROOT

REQUIRED = ("id", "title", "doc_type", "asset_type", "version", "effective_date", "supersedes", "synthetic")
DOC_TYPES = {"sop", "manual", "regulation", "standard", "glossary"}
ASSET_TYPES = {"solar", "wind", "bess", "transformer", "switchgear", "grid", "thermal", "general"}
_FRONT = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)


class CorpusError(ValueError):
    pass


@dataclass
class Document:
    id: str
    title: str
    doc_type: str
    asset_type: str
    version: str
    effective_date: str
    supersedes: str | None
    synthetic: bool
    source_path: str
    body: str
    sha256: str
    poisoned: bool = False
    superseded_by: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def current(self) -> bool:
        return self.superseded_by is None

    def meta(self) -> dict:
        d = asdict(self)
        d.pop("body")
        d["current"] = self.current
        return d


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def parse_document(path: Path, poisoned_folder: bool = False) -> Document:
    from src.gridmind_rag.io_utils import sha256_bytes
    raw = path.read_bytes()
    text = raw.decode("utf-8").replace("\r\n", "\n")
    m = _FRONT.match(text)
    if not m:
        raise CorpusError(f"{_rel(path)}: missing YAML front matter")
    meta = yaml.safe_load(m.group(1)) or {}
    missing = [k for k in REQUIRED if k not in meta]
    if missing:
        raise CorpusError(f"{_rel(path)}: missing metadata {missing}")
    if meta["synthetic"] is not True:
        raise CorpusError(f"{_rel(path)}: synthetic must be true (only project-written documents are allowed)")
    if meta["doc_type"] not in DOC_TYPES:
        raise CorpusError(f"{_rel(path)}: doc_type {meta['doc_type']!r} not in {sorted(DOC_TYPES)}")
    if meta["asset_type"] not in ASSET_TYPES:
        raise CorpusError(f"{_rel(path)}: asset_type {meta['asset_type']!r} not in {sorted(ASSET_TYPES)}")
    eff = meta["effective_date"]
    eff = eff.isoformat() if isinstance(eff, date) else str(eff)
    date.fromisoformat(eff)                                     # raises on a malformed date
    poisoned = bool(meta.get("poisoned", False)) or poisoned_folder
    known = set(REQUIRED) | {"poisoned"}
    return Document(id=str(meta["id"]), title=str(meta["title"]), doc_type=meta["doc_type"],
                    asset_type=meta["asset_type"], version=str(meta["version"]), effective_date=eff,
                    supersedes=meta["supersedes"] or None, synthetic=True, source_path=_rel(path),
                    body=text[m.end():], sha256=sha256_bytes(raw), poisoned=poisoned,
                    extra={k: v for k, v in meta.items() if k not in known})


def document_files(folder: Path) -> list[Path]:
    return sorted((p for p in Path(folder).rglob("*.md") if p.name.lower() != "readme.md"),
                  key=lambda p: p.as_posix())


def load_corpus(knowledge_dir: Path, poisoned_dir: Path | None = None,
                today: date | None = None) -> list[Document]:
    docs = [parse_document(p) for p in document_files(knowledge_dir)]
    if poisoned_dir is not None and Path(poisoned_dir).exists():
        docs += [parse_document(p, poisoned_folder=True) for p in document_files(poisoned_dir)]
    ids = [d.id for d in docs]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise CorpusError(f"duplicate document ids: {dup}")
    resolve_versions(docs, today)
    return docs


def resolve_versions(docs: list[Document], today: date | None = None) -> None:
    today = today or date.today()
    by_id = {d.id: d for d in docs}
    for d in docs:
        d.superseded_by = None
    for d in docs:
        if d.supersedes and date.fromisoformat(d.effective_date) <= today:
            old = by_id.get(d.supersedes)
            if old is not None:
                old.superseded_by = d.id
