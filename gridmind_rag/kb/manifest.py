"""``kb/manifest.csv`` and ``kb/skipped.csv``: read, merge and write (atomic). Unknown values are empty cells.

Status values: ``candidate`` (found by a collector), ``downloaded``, ``accepted`` (passed every quality check and is
in the index), or a skip reason prefixed ``skipped:`` (the same reason is in skipped.csv). A synthetic document has
``synthetic = true`` and status ``synthetic``; it is never counted as a document of the corpus.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
import threading

from gridmind_rag.io_utils import atomic_write_bytes

from . import MANIFEST, SKIPPED

COLUMNS = [
    "id",
    "title",
    "publisher",
    "source_url",
    "doc_type",
    "domain",
    "region",
    "year",
    "edition",
    "licence",
    "licence_source",
    "language",
    "tier",
    "synthetic",
    "sha256",
    "pages",
    "status",
    # provenance of the row (not in the brief's list, kept for traceability)
    "collector",
    "landing_url",
    "external_id",
    "notes",
]
class _Lock:
    """Re-entrant across threads (RLock) and exclusive across processes (an O_EXCL lock file next to the manifest;
    one older than STALE_S seconds is a crashed holder's and is taken over)."""

    STALE_S = 300

    def __init__(self):
        self.rl = threading.RLock()
        self.depth = 0

    def _path(self):
        return MANIFEST.with_suffix(".lock")

    def __enter__(self):
        import os
        import time
        self.rl.acquire()
        self.depth += 1
        if self.depth == 1:
            p = self._path()
            p.parent.mkdir(parents=True, exist_ok=True)
            while True:
                try:
                    os.close(os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                    break
                except FileExistsError:
                    try:
                        if time.time() - p.stat().st_mtime > self.STALE_S:
                            p.unlink(missing_ok=True)
                            continue
                    except FileNotFoundError:
                        continue
                    time.sleep(0.2)
        return self

    def __exit__(self, *exc):
        self.depth -= 1
        if self.depth == 0:
            self._path().unlink(missing_ok=True)
        self.rl.release()


LOCK = _Lock()   # every read-modify-write of the manifest or skipped list holds it (threads and processes)
SKIP_COLUMNS = ["id", "title", "source_url", "collector", "stage", "reason"]
DOMAINS = (
    "solar_pv",
    "pv_forecasting",
    "pv_faults",
    "grid_integration",
    "bess",
    "wind",
    "grid_cybersecurity",
    "ai_safety",
    "regulation",
    "solar_resource",
    "om",
    "general_energy",
)


def make_id(collector: str, external_id: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", f"{collector}-{external_id}".lower()).strip("-")[:60]
    return slug or hashlib.sha1(external_id.encode()).hexdigest()[:12]


def read(path=MANIFEST) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as fh:
        return [{c: (r.get(c) or "") for c in COLUMNS} for r in csv.DictReader(fh)]


def write(rows: list[dict], path=MANIFEST) -> None:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    w.writeheader()
    for r in sorted(rows, key=lambda r: r["id"]):
        w.writerow({c: _cell(r.get(c)) for c in COLUMNS})
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(path, buf.getvalue().encode("utf-8"))


def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    return re.sub(r"\s+", " ", str(v)).strip()


def merge(new: list[dict]) -> tuple[int, int]:
    """Add candidates (new ids only; a known id keeps its row and status). Returns (added, already known)."""
    with LOCK:
        return _merge(new)


def _merge(new: list[dict]) -> tuple[int, int]:
    rows = read()
    have = {r["id"] for r in rows}
    urls = {r["source_url"] for r in rows if r["source_url"]}
    added = known = 0
    for r in new:
        if r["id"] in have or (r.get("source_url") and r["source_url"] in urls):
            known += 1
            continue
        rows.append({c: r.get(c) for c in COLUMNS})
        have.add(r["id"])
        if r.get("source_url"):
            urls.add(r["source_url"])
        added += 1
    write(rows)
    return added, known


def read_skipped() -> list[dict]:
    if not SKIPPED.exists():
        return []
    with open(SKIPPED, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def add_skipped(items: list[dict]) -> None:
    """Append-or-replace by (id or url, stage)."""
    with LOCK:
        _add_skipped(items)


def _add_skipped(items: list[dict]) -> None:
    rows = read_skipped()
    key = {(r["id"] or r["source_url"], r["stage"]): i for i, r in enumerate(rows)}
    for it in items:
        k = (it.get("id") or it.get("source_url") or "", it["stage"])
        rec = {c: _cell(it.get(c)) for c in SKIP_COLUMNS}
        if k in key:
            rows[key[k]] = rec
        else:
            key[k] = len(rows)
            rows.append(rec)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=SKIP_COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    SKIPPED.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(SKIPPED, buf.getvalue().encode("utf-8"))


def real(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["synthetic"] != "true"]


def accepted(rows: list[dict]) -> list[dict]:
    """The documents that count: real, accepted (unique and readable by construction of the build)."""
    return [r for r in real(rows) if r["status"] == "accepted"]
