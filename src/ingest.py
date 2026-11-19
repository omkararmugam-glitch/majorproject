"""Section 7 — read the raw Excel file. Ingest only reads; it never modifies values."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import CFG
from src.utils.io import load_parquet, save_parquet
from src.utils.logging_setup import get_logger

log = get_logger(__name__)


def parse_raw(df: pd.DataFrame, errors: str = "raise") -> pd.DataFrame:
    """Parse ``time`` and sort ascending (stable). Values are otherwise unchanged.

    Shared by :func:`load_raw` and the dashboard upload path, so an uploaded file is
    parsed exactly like the bundled one. ``errors="coerce"`` turns unparseable
    timestamps into NaT (so a caller can report them) instead of raising.
    """
    df = df.copy()
    df[CFG.TIME_COL] = pd.to_datetime(df[CFG.TIME_COL], errors=errors)
    return df.sort_values(CFG.TIME_COL, kind="stable").reset_index(drop=True)


def load_raw(path: Path = CFG.RAW_PATH, sheet: str = CFG.SHEET_NAME,
             use_cache: bool = True) -> pd.DataFrame:
    """Load the raw sheet, parse ``time``, sort ascending and assert strictly increasing.

    The parsed frame is cached to ``data/interim/raw.parquet``; the cache is
    reused only when it is newer than the source file.

    Returns:
        The raw DataFrame with values unchanged (only row order is normalised).
    """
    path = Path(path)
    cache = CFG.INTERIM_RAW_PARQUET
    if use_cache and cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        log.info("Loading cached raw frame from %s", cache)
        df = load_parquet(cache)
    else:
        log.info("Reading Excel %s [sheet=%s] (slow)", path, sheet)
        df = parse_raw(pd.read_excel(path, sheet_name=sheet))
        save_parquet(df, cache)
        log.info("Cached parsed frame to %s", cache)

    t = df[CFG.TIME_COL]
    assert t.is_monotonic_increasing and t.is_unique, "time must be strictly increasing"

    log.info("Raw shape: %s rows x %s cols", *df.shape)
    log.info("Dtypes: %s", {c: str(d) for c, d in df.dtypes.items()})
    log.info("Time range: %s -> %s", t.min(), t.max())
    return df
