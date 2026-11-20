"""Section 7 — read raw data and bring it into the canonical schema. Ingest never modifies values
(apart from confirmed unit conversions, which are logged).

Two layers:
  * ``load_raw`` / ``parse_raw`` — the file in its OWN vocabulary (sorted by its timestamp column).
  * ``prepare`` / ``load_bundled`` — rename to canonical names through a confirmed
    :class:`~src.schema.ColumnMapping`, apply its unit conversions and attach leakage findings.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import CFG
from src.schema import TIMESTAMP, ColumnMapping, detect_schema, to_canonical
from src.utils.io import load_parquet, save_parquet
from src.utils.logging_setup import get_logger

log = get_logger(__name__)


@lru_cache(maxsize=1)
def _bundled_mapping_cached() -> ColumnMapping:
    return ColumnMapping.load(CFG.DATASET_MAPPING_JSON)


def bundled_mapping() -> ColumnMapping:
    """The reviewed, confirmed mapping of the bundled 2010 file (a fresh copy each call)."""
    return ColumnMapping.from_dict(_bundled_mapping_cached().to_dict())


def parse_raw(df: pd.DataFrame, time_col: Optional[str] = None, errors: str = "raise") -> pd.DataFrame:
    """Parse the timestamp column and sort ascending (stable). Values are otherwise unchanged.

    ``time_col`` is the SOURCE timestamp column (default: the bundled mapping's). Shared by
    :func:`load_raw` and the dashboard upload path. ``errors="coerce"`` turns unparseable
    timestamps into NaT (so a caller can report them) instead of raising.
    """
    time_col = time_col or bundled_mapping().source(TIMESTAMP)
    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col], errors=errors)
    return df.sort_values(time_col, kind="stable").reset_index(drop=True)


def load_raw(path: Path = CFG.RAW_PATH, sheet: str = CFG.SHEET_NAME,
             use_cache: bool = True) -> pd.DataFrame:
    """Load the bundled raw sheet in its own column names, parse and sort by its timestamp.

    The parsed frame is cached to ``data/interim/raw.parquet``; the cache is reused only when it
    is newer than the source file.
    """
    path = Path(path)
    cache = CFG.INTERIM_RAW_PARQUET
    time_col = bundled_mapping().source(TIMESTAMP)
    if use_cache and cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        log.info("Loading cached raw frame from %s", cache)
        df = load_parquet(cache)
    else:
        log.info("Reading Excel %s [sheet=%s] (slow)", path, sheet)
        df = parse_raw(pd.read_excel(path, sheet_name=sheet), time_col)
        save_parquet(df, cache)
        log.info("Cached parsed frame to %s", cache)

    t = df[time_col]
    assert t.is_monotonic_increasing and t.is_unique, "time must be strictly increasing"
    log.info("Raw shape: %s rows x %s cols; time range %s -> %s", *df.shape, t.min(), t.max())
    return df


def prepare(raw: pd.DataFrame, mapping: ColumnMapping, detect_leakage: bool = True
            ) -> tuple[pd.DataFrame, list[dict]]:
    """Raw frame (own vocabulary) -> canonical frame, sorted by timestamp.

    Requires a READY mapping (confirmed, unambiguous, conversions confirmed). Leakage findings are
    written into ``mapping.leakage`` (kept overrides are preserved).

    Returns:
        ``(canonical_df, unit_conversion_log)``.
    """
    df, conv_log = to_canonical(raw, mapping)
    if not pd.api.types.is_datetime64_any_dtype(df[TIMESTAMP]):
        df = df.copy()
        df[TIMESTAMP] = pd.to_datetime(df[TIMESTAMP], errors="raise")
    if not df[TIMESTAMP].is_monotonic_increasing:
        df = df.sort_values(TIMESTAMP, kind="stable").reset_index(drop=True)
    if detect_leakage:
        from src.leakage import annotate_mapping
        annotate_mapping(df, mapping)
    for c in conv_log:
        log.info("unit conversion %s: %s -> %s (%s); before %s after %s", c["canonical"], c["from_unit"],
                 c["to_unit"], c["formula"], c["before"], c["after"])
    return df, conv_log


def check_bundled_mapping(raw: pd.DataFrame) -> ColumnMapping:
    """Detect the bundled file's schema and require it to equal the reviewed confirmation file.

    Raises:
        ValueError: detection disagrees with ``CFG.DATASET_MAPPING_JSON`` (file changed, or the
        detector regressed) — the pipeline stops rather than guessing.
    """
    proposed = detect_schema(raw, source_name=CFG.RAW_PATH.name)
    confirmed = bundled_mapping()
    if not proposed.same_assignment(confirmed) or proposed.ambiguities:
        raise ValueError(f"detected mapping {proposed.columns} / units {proposed.units} differs from the confirmed "
                         f"{confirmed.columns} / {confirmed.units} in {CFG.DATASET_MAPPING_JSON}")
    return confirmed


def load_bundled(use_cache: bool = True) -> tuple[pd.DataFrame, ColumnMapping]:
    """The bundled 2010 dataset in canonical form, with its confirmed mapping (leakage annotated)."""
    raw = load_raw(use_cache=use_cache)
    mapping = check_bundled_mapping(raw)
    df, _ = prepare(raw, mapping)
    return df, mapping
