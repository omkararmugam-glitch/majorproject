"""Read-only reports over what the app has already computed: Data (quality & cleaning), Sites (site status) and
Forecast (Replay or Live). One context per (kind, site, run, page options), rendered as PDF, HTML and JSON, plus the
CSV downloads. Offline: no weather fetch, no LLM call, nothing written.

    from reports import report_bytes, csv_bytes, filename
    report_bytes("sites", "hit_2010", None, {}, "pdf")
"""
from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from datetime import datetime
from typing import Optional

from reports._util import clean_json, local_now
from reports.context import KINDS, TITLES, NothingToReport, build_context

FORMATS = {"pdf": "application/pdf", "html": "text/html", "json": "application/json", "csv": "text/csv"}
CSVS = {"cleaned": "cleaned-data", "quarantine": "quarantine", "predictions": "predictions"}
_CACHE: "OrderedDict[tuple, object]" = OrderedDict()
_LOCK = threading.Lock()
_MAX = 24

__all__ = ["KINDS", "TITLES", "NothingToReport", "build_context", "build", "report_bytes", "csv_bytes", "filename",
           "opts_key", "FORMATS"]


def opts_key(opts: Optional[dict]) -> str:
    """A stable key for the page options (a live profile is hashed by its rows)."""
    o = dict(opts or {})
    live = dict(o.get("live") or {})
    if live.get("profile") is not None:
        import pandas as pd
        live["profile"] = hashlib.sha1(pd.DataFrame(live["profile"]).to_json(date_format="iso").encode()).hexdigest()
        o["live"] = live
    if o.get("forecast") is not None:                  # tomorrow's rows: hashed whole, never by their repr
        import pandas as pd
        o["forecast_meta"] = getattr(o["forecast"], "attrs", {})
        o["forecast"] = hashlib.sha1(pd.DataFrame(o["forecast"]).to_json(date_format="iso").encode()).hexdigest()
    return hashlib.sha1(json.dumps(clean_json(o), sort_keys=True, default=str).encode()).hexdigest()[:16]


def revision(site_id: str, kind: str = "") -> tuple:
    """Include verification writes even when SQLite has yet to checkpoint the WAL."""
    from reports._util import site_dir
    paths = [site_dir(site_id) / "site.json"]
    if kind == "sites":
        from app.components.activity import db_path
        db = db_path()
        paths.extend([db, db.with_name(db.name + "-wal")])
    stamps = []
    for path in paths:
        try:
            stat = path.stat()
            stamps.append((str(path), stat.st_ino, stat.st_mtime_ns, stat.st_size))
        except FileNotFoundError:
            stamps.append((str(path), None))
    return tuple(stamps)


def _cached(key: tuple, make):
    with _LOCK:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
    val = make()
    with _LOCK:
        _CACHE[key] = val
        while len(_CACHE) > _MAX:
            _CACHE.popitem(last=False)
    return val


def build(kind: str, site_id: str, run_id: Optional[str] = None, opts: Optional[dict] = None) -> dict:
    """The context with its figures, cached per (kind, site, run, options)."""
    from reports.figures import attach

    def make():
        return attach(build_context(kind, site_id, run_id, opts))
    return _cached(("ctx", kind, site_id, run_id, opts_key(opts), revision(site_id, kind)), make)


def report_bytes(kind: str, site_id: str, run_id: Optional[str], opts: Optional[dict], fmt: str) -> bytes:
    from reports import render
    fn = {"pdf": render.to_pdf, "html": render.to_html, "json": render.to_json}[fmt]
    return _cached(("bytes", kind, site_id, run_id, opts_key(opts), fmt, revision(site_id, kind)),
                   lambda: fn(build(kind, site_id, run_id, opts)))


def csv_bytes(which: str, site_id: str, run_id: Optional[str] = None, opts: Optional[dict] = None) -> bytes:
    from reports import exports
    fn = {"cleaned": lambda: exports.cleaned_csv(site_id, run_id),
          "quarantine": lambda: exports.quarantine_csv(site_id, run_id),
          "predictions": lambda: exports.predictions_csv(site_id, run_id, opts)}[which]
    return _cached(("csv", which, site_id, run_id, opts_key(opts), revision(site_id)), fn)


def filename(site_id: str, kind: str, ext: str, when: Optional[datetime] = None,
             utc_offset_hours: Optional[float] = None) -> str:
    """``<site>_<kind>_<YYYYMMDD-HHMM>.<ext>`` (site-local time when the site's offset is known, else UTC)."""
    t = local_now(utc_offset_hours, when)
    return f"{site_id}_{kind}_{t:%Y%m%d-%H%M}.{ext}"
