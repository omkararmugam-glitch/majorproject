"""Shared helpers for the reports: value text that never reads "None" or "nan", site-local time, the code commit, the
site's own files (current version or a named run), and table truncation.

Nothing here computes a result: every value is read from the site's stored record and only formatted.
"""
from __future__ import annotations

import json
import math
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

ROOT = Path(__file__).resolve().parents[1]

NOT_RECORDED = "not recorded"
NOT_MEASURED = "not measured"
MAX_ROWS = 200                      # rows of any table embedded in a report; the full table is a CSV download


def missing(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and not math.isfinite(v):
        return True
    try:
        import pandas as pd
        return bool(pd.isna(v)) if not isinstance(v, (list, tuple, dict, set)) else False
    except (TypeError, ValueError):
        return False


def text(v: Any, empty: str = NOT_RECORDED, nd: Optional[int] = None) -> str:
    """A cell or value as text. Missing values become ``empty`` (never "None" or "nan"); floats keep their digits
    unless ``nd`` is given (no rounding up, no padding)."""
    if missing(v):
        return empty
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        if nd is not None:
            return f"{v:,.{nd}f}"
        return f"{v:.6g}" if abs(v) < 1e6 else f"{v:,.0f}"
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, (dict, list, tuple)):
        return json.dumps(clean_json(v), ensure_ascii=False, default=str)
    s = str(v)
    return s if s.strip() else empty


def clean_json(o: Any) -> Any:
    """A JSON-safe copy: NaN/inf become null, numpy and pandas scalars become Python values, timestamps ISO text."""
    import numpy as np
    import pandas as pd
    if isinstance(o, dict):
        return {str(k): clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [clean_json(v) for v in o]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, (pd.Timestamp, datetime)):
        return None if pd.isna(o) else o.isoformat()
    if o is None or isinstance(o, (str, int, bool)):
        return o
    try:
        if pd.isna(o):
            return None
    except (TypeError, ValueError):
        pass
    return str(o)


# --------------------------------------------------------------------------- time
def offset_text(off: Optional[float]) -> str:
    if off is None:
        return "UTC offset not established"
    h, m = int(abs(off)), int(round(abs(off) % 1 * 60))
    return f"UTC{'+' if off >= 0 else '-'}{h:02d}:{m:02d}"


def tzinfo(off: Optional[float]):
    return timezone(timedelta(hours=off)) if off is not None else None


def local_now(off: Optional[float], now: Optional[datetime] = None) -> datetime:
    now = now or datetime.now(timezone.utc)
    return now.astimezone(tzinfo(off)) if off is not None else now.astimezone(timezone.utc)


def stamp_text(dt: datetime, off: Optional[float]) -> str:
    if off is None:
        return f"{dt.astimezone(timezone.utc):%Y-%m-%d %H:%M} UTC (site offset not established)"
    return f"{dt:%Y-%m-%d %H:%M} site local ({offset_text(off)})"


# --------------------------------------------------------------------------- code commit
_COMMIT: Optional[str] = None


def commit() -> str:
    """The app's git commit (short hash), with "+ uncommitted changes" when the working tree differs. No path."""
    global _COMMIT
    if _COMMIT is None:
        try:
            h = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                               timeout=10).stdout.strip()
            dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "src", "app",
                                    "reports"], cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
            _COMMIT = (h + (" + uncommitted changes to the app's code" if dirty else "")) if h else NOT_RECORDED
        except (OSError, subprocess.SubprocessError):
            _COMMIT = NOT_RECORDED
    return _COMMIT


# --------------------------------------------------------------------------- the site's own files
def site_dir(site_id: str) -> Path:
    from src.registry import site_dir as sd
    return sd(site_id)


def run_dir(site_id: str, run_id: Optional[str]) -> Path:
    """The stored version ``run_id`` (versions/<run_id>/) when it exists, else the site's current files."""
    d = site_dir(site_id)
    if run_id and (d / "versions" / str(run_id)).is_dir():
        return d / "versions" / str(run_id)
    return d


def read_json(site_id: str, run_id: Optional[str], name: str) -> Optional[dict]:
    for base in (run_dir(site_id, run_id), site_dir(site_id)):
        p = base / name
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def current_run(site_id: str, meta: dict) -> str:
    v = meta.get("current_version") or meta.get("model_version")
    if v:
        return str(v)
    side = read_json(site_id, None, "conditional_env.json") or {}
    return str(side.get("model_version") or NOT_RECORDED)


# --------------------------------------------------------------------------- tables
def table(columns: list[str], rows: Iterable[Iterable[Any]], *, limit: int = MAX_ROWS, note: str = "",
          csv_hint: str = "", empty: str = NOT_RECORDED) -> dict:
    """A table block with at most ``limit`` rows; says how many were omitted and where the full table is."""
    rows = [[text(c, empty) for c in r] for r in rows]
    shown = rows[:limit]
    omitted = len(rows) - len(shown)
    if omitted:
        note = (note + " " if note else "") + (f"{omitted:,} of {len(rows):,} rows omitted here"
                                                + (f"; the full table is the {csv_hint} download." if csv_hint else "."))
    return {"type": "table", "columns": list(columns), "rows": shown, "total_rows": len(rows), "omitted": omitted,
            "note": note.strip()}


def kv(items: Iterable[tuple[str, Any]], empty: str = NOT_RECORDED) -> dict:
    return {"type": "kv", "items": [[str(k), text(v, empty)] for k, v in items]}


def para(s: str) -> dict:
    return {"type": "text", "text": s}


def notice(s: str, tone: str = "caution") -> dict:
    return {"type": "notice", "tone": tone, "text": s}


def section(title: str, *blocks: dict) -> dict:
    return {"title": title, "blocks": [b for b in blocks if b]}


import re  # noqa: E402

_ABS_PATH = re.compile(r"(?:(?<![A-Za-z])[A-Za-z]:[\\/]|\\\\|(?<![\w.])/(?:home|Users|tmp|var|mnt)/)[^\s'\"<>|,;)]*")


def scrub(s: str) -> str:
    """Remove absolute local paths (a drive letter, a UNC share or a home directory) from report text."""
    return _ABS_PATH.sub("<local path>", s)


def pct(n: float, d: float) -> str:
    return f"{100 * n / d:.2f} %" if d else NOT_RECORDED
