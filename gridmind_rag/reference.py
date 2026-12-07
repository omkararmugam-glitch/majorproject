"""The REFERENCE collection: real published PV reports (PDFs in ``data/knowledge_base/``), never synthetic.

Unlike the ``procedures`` collection (synthetic markdown written for the project), these documents are real
publications by IEA PVPS, NREL, Sandia, Fraunhofer ISE, IRENA and NISE. They are:

* listed in ``data/knowledge_base/sources.csv`` (title, publisher, year, URL, tier, topic family); a PDF without a
  row is not indexed and is reported as a problem;
* NOT tracked in git (licensing): only ``sources.csv`` is, and every citation carries the publisher's URL;
* searched only when ``GRIDMIND_INCLUDE_REFERENCE_CORPUS`` is on and the router selects the collection;
* never an "approved SOP" for the output filter (``doc_type: reference``, ``synthetic: false``).

Text extraction reuses the old pipeline's code by IMPORT (``src.rag.extract``, ``src.rag.clean_text``); nothing in
``src/`` is modified. Page text is cached in ``<index dir>/pages.parquet`` keyed by document, file hash and
extractor version. When this cache has no entry, the old pipeline's own extraction cache
(``data/processed/kb_pages.parquet``) is read, never written, before falling back to extracting the PDF.

Chunking is by page and paragraph: a chunk never crosses a page; within a page, paragraphs (a heading is attached to
the paragraph after it) are packed up to ``chunk_max_tokens``; a paragraph longer than that is split at sentence
boundaries. Chunk ids are ``<SHORT-ID> p.<page>#<n>`` (n counts the chunks of that page from 1), so a citation reads
``[T13-21 p.14#2]`` and names the page.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from gridmind_rag.chunking import n_tokens
from gridmind_rag.config import PROJECT_ROOT, Settings

log = logging.getLogger("gridmind_rag.reference")

COLLECTION = "reference"
DOC_TYPE = "reference"
CHUNK_ALGO = "ref-page-para-1"
MIN_CHUNK_TOKENS = 12                      # smaller page remnants (title pages, figure labels) are not indexed
# short, citable ids; a file not listed here gets an id derived from its file name
SHORT_IDS = {
    "iea_pvps_t13-06_pv_performance_modeling_2017": "T13-06",
    "iea_pvps_t13-21_soiling_losses_2022": "T13-21",
    "iea_pvps_t13-30_degradation_failure_modes_2025": "T13-30",
    "nrel_best_practices_solar_resource_data_4th_ed_2024": "NREL-SRD-2024",
    "nrel_jordan_kurtz_degradation_rate_determination_2010": "NREL-DEG-2010",
    "nrel_pv_fleet_availability_performance_loss_2024": "NREL-FLEET-2024",
    "sandia_sapm_coefficients_procedure_sand2016-5284_2016": "SAND2016-5284",
    "sandia_pvlib_loss_factors_model_sand2015-5487c_2015": "SAND2015-5487C",
    "sandia_increasing_prediction_accuracy_ftr_2015": "SAND-FTR-2015",
    "fraunhofer_ise_photovoltaics_report_2026": "ISE-PV-2026",
    "irena_renewable_power_generation_costs_2024": "IRENA-COST-2024",
    "nise_annual_report_2024-25": "NISE-AR-2025",
}
TOPICS = {"A": "generation physics", "B": "problems and failures", "C": "diagnosis and remedies",
          "D": "forecasting and metrics", "E": "technology and costs", "F": "grid", "G": "India"}
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'])")


def short_id(stem: str) -> str:
    if stem in SHORT_IDS:
        return SHORT_IDS[stem]
    return re.sub(r"[^A-Z0-9]+", "-", stem.upper()).strip("-")[:24] or "REF"


def _rel(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


@dataclass
class RefSource:
    """One reference PDF with its sources.csv metadata (what ``build_index`` needs to decide on reuse)."""
    doc_id: str                    # short id, e.g. T13-21
    stem: str                      # file stem, the old pipeline's doc id
    path: Path
    sha256: str
    content_hash: str              # the old pipeline's file hash (page-cache key)
    meta: dict

    @property
    def source_path(self) -> str:
        return self.meta["source_path"]


def make_meta(sid: str, title: str, publisher: str, year: int, url: str, tier: int, family: str, source_path: str,
              stem: str) -> dict:
    """Document metadata shared by every chunk of one reference PDF (same keys as a procedures document, plus the
    publication fields). ``synthetic`` is False and ``doc_type`` is ``reference`` for every reference document."""
    fam = family.split("_", 1)[0]
    return {"id": sid, "title": title, "doc_type": DOC_TYPE, "asset_type": "solar", "version": str(year),
            "effective_date": "", "supersedes": None, "synthetic": False, "source_path": source_path,
            "poisoned": False, "superseded_by": None, "current": True, "collection": COLLECTION,
            "publisher": publisher, "year": year, "url": url, "tier": tier, "topic_family": family,
            "topic": TOPICS.get(fam, family), "file_stem": stem}


def discover(settings: Settings) -> tuple[list[RefSource], list[dict]]:
    """Reference PDFs that have a ``sources.csv`` row, and the problems found (never silently skipped)."""
    from gridmind_rag.io_utils import sha256_bytes
    from src.rag.extract import discover as src_discover  # import only: src/ is not modified
    folder = Path(settings.reference_dir)
    if not folder.exists():
        return [], [{"file": _rel(folder), "problem": "reference folder not found"}]
    docs, problems = src_discover(folder)
    out, seen = [], {}
    for d in docs:
        sid = short_id(d.doc_id)
        if sid in seen:
            problems.append({"file": d.path.name, "problem": f"short id {sid} already used by {seen[sid]}"})
            continue
        seen[sid] = d.path.name
        meta = make_meta(sid, d.title, d.publisher, d.year, d.url, d.tier, d.family, _rel(d.path), d.doc_id)
        out.append(RefSource(sid, d.doc_id, d.path, sha256_bytes(d.path.read_bytes()), d.content_hash, meta))
    return sorted(out, key=lambda r: r.source_path), problems


# --------------------------------------------------------------------------------------------------- page text
class PageCache:
    """Per-document page text keyed by (stem, content hash, extractor version)."""

    COLS = ["doc_id", "content_hash", "extractor", "page", "text"]

    def __init__(self, path: Path):
        import pandas as pd
        self.path = Path(path)
        self.df = pd.read_parquet(self.path) if self.path.exists() else pd.DataFrame(columns=self.COLS)
        self.dirty = False
        self._seed = None

    def _lookup(self, df, src: RefSource, extractor: str) -> list[str] | None:
        if df is None or not len(df):
            return None
        hit = df.loc[(df["doc_id"] == src.stem) & (df["content_hash"] == src.content_hash)
                     & (df["extractor"] == extractor)].sort_values("page")
        return [str(t or "") for t in hit["text"]] if len(hit) else None

    def _seed_df(self):
        """The old pipeline's extraction cache, READ ONLY (never written from here)."""
        if self._seed is None:
            import pandas as pd

            from src.config import CFG
            p = Path(CFG.KB_PAGES_PARQUET)
            self._seed = pd.read_parquet(p, columns=self.COLS) if p.exists() else pd.DataFrame(columns=self.COLS)
        return self._seed

    def pages(self, src: RefSource) -> tuple[list[str], str]:
        """(page texts, where they came from: cache | old_pipeline_cache | extracted)."""
        import pandas as pd

        from src.rag.extract import EXTRACTOR_VERSION, check_extractable, extract_pages
        got = self._lookup(self.df, src, EXTRACTOR_VERSION)
        if got is not None:
            return got, "cache"
        origin = "old_pipeline_cache"
        got = self._lookup(self._seed_df(), src, EXTRACTOR_VERSION)
        if got is None:
            got, _layout = extract_pages(src.path)
            origin = "extracted"
        check_extractable(got, src.path.name)                       # raises ScannedDocumentError: rejected loudly
        keep = self.df.loc[self.df["doc_id"] != src.stem]
        new = pd.DataFrame({"doc_id": src.stem, "content_hash": src.content_hash, "extractor": EXTRACTOR_VERSION,
                            "page": range(1, len(got) + 1), "text": got})
        self.df = pd.concat([keep, new], ignore_index=True) if len(keep) else new
        self.dirty = True
        return got, origin

    def prune(self, stems: set[str]) -> None:
        mask = self.df["doc_id"].isin(stems)
        if not mask.all():
            self.df = self.df.loc[mask]
            self.dirty = True

    def save(self) -> None:
        if self.dirty:
            import io
            buf = io.BytesIO()
            self.df.reset_index(drop=True).to_parquet(buf, index=False)
            from gridmind_rag.io_utils import atomic_write_bytes
            atomic_write_bytes(self.path, buf.getvalue())
            self.dirty = False


# ---------------------------------------------------------------------------------------------------- chunking
def _split_long(text: str, budget: int) -> list[str]:
    parts, cur = [], []
    for s in _SENT.split(text):
        if cur and n_tokens(" ".join(cur + [s])) > budget:
            parts.append(" ".join(cur))
            cur = []
        if n_tokens(s) > budget:                                  # one very long "sentence" (a table row dump)
            words = s.split()
            step = max(20, int(len(words) * budget / max(n_tokens(s), 1)))
            parts += [" ".join(words[i:i + step]) for i in range(0, len(words), step)]
            continue
        cur.append(s)
    if cur:
        parts.append(" ".join(cur))
    return [p for p in parts if p.strip()]


def page_units(blocks: list[dict]) -> dict[int, list[str]]:
    """Paragraph units per page; a heading is joined to the paragraph after it on the same page."""
    out: dict[int, list[str]] = {}
    pending: tuple[int, str] | None = None
    for b in blocks:
        page, text = int(b["page"]), b["text"].strip()
        if not text:
            continue
        if pending and pending[0] != page:
            out.setdefault(pending[0], []).append(pending[1])
            pending = None
        if b["kind"] == "heading":
            pending = (page, f"{pending[1]}\n{text}" if pending else text)
            continue
        if pending:
            text = f"{pending[1]}\n{text}"
            pending = None
        out.setdefault(page, []).append(text)
    if pending:
        out.setdefault(pending[0], []).append(pending[1])
    return out


def chunk_pages(src: RefSource, pages: list[str], max_tokens: int) -> list[dict]:
    """Chunk dicts in the index's format (``clauses`` holds the page label, e.g. ``["p.14"]``)."""
    from src.rag.clean_text import clean_document  # import only: src/ is not modified
    m = src.meta
    out = []
    for page, units in sorted(page_units(clean_document(pages)).items()):
        header = f"[{src.doc_id} p.{page}] {m['title']} ({m['publisher']}, {m['year']}). Real published source."
        budget = max(60, max_tokens - n_tokens(header))
        pieces: list[str] = []
        for u in units:
            pieces += [u] if n_tokens(u) <= budget else _split_long(u, budget)
        groups, cur, cur_tok = [], [], 0
        for p in pieces:
            t = n_tokens(p)
            if cur and cur_tok + t > budget:
                groups.append(cur)
                cur, cur_tok = [], 0
            cur.append(p)
            cur_tok += t
        if cur:
            groups.append(cur)
        n = 0
        for g in groups:
            body = "\n".join(g)
            if n_tokens(body) < MIN_CHUNK_TOKENS:
                continue
            n += 1
            text = header + "\n" + body
            out.append({"chunk_id": f"{src.doc_id} p.{page}#{n}", "doc_id": src.doc_id, "seq": len(out) + 1,
                        "text": text, "body": body, "clauses": [f"p.{page}"], "overlap_clauses": [],
                        "sections": [], "tokens": n_tokens(text), "page": page, "meta": dict(m)})
    return out
