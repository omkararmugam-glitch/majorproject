"""The origin of every row, and the one rule that keeps the system from training on itself.

The automatic leakage detector (src/leakage.py) works on COLUMNS: can the target be reconstructed from the features
(correlation, products, sums, shared missingness). Training on the system's own predictions is a ROW-provenance
failure and passes every one of those checks. This module closes that gap:

    the training path accepts MEASURED rows only; IMPUTED rows only where explicitly permitted (and counted);
    a PREDICTED row never reaches training or cleaning statistics.

A frame without a ``provenance`` column is refused at the training gate: origin is never assumed.
"""
from __future__ import annotations

from enum import Enum
from typing import Iterable

import pandas as pd

PROVENANCE_COL = "provenance"


class Provenance(str, Enum):
    MEASURED = "MEASURED"        # on-site instrument
    REANALYSIS = "REANALYSIS"    # Open-Meteo archive
    FORECAST = "FORECAST"        # Open-Meteo forecast
    SATELLITE = "SATELLITE"      # Himawari / IODC
    IMPUTED = "IMPUTED"          # gap-filled, with the method named
    PREDICTED = "PREDICTED"      # model output


class ProvenanceError(PermissionError):
    """A row of the wrong origin reached the training path or the cleaning statistics."""


def tag(df: pd.DataFrame, origin: Provenance) -> pd.DataFrame:
    """A copy with every row tagged ``origin`` (a frame that already carries provenance keeps it)."""
    if PROVENANCE_COL in df.columns:
        return df
    out = df.copy()
    out[PROVENANCE_COL] = Provenance(origin).value
    return out


def counts(df: pd.DataFrame) -> dict:
    if PROVENANCE_COL not in df.columns:
        return {"untagged": len(df)}
    return {str(k): int(v) for k, v in df[PROVENANCE_COL].value_counts().items()}


def assert_training(df: pd.DataFrame, allow_imputed: bool = False, where: str = "training") -> dict:
    """Refuse loudly unless every row is MEASURED (or IMPUTED when ``allow_imputed``). Returns the counts."""
    if PROVENANCE_COL not in df.columns:
        raise ProvenanceError(f"{where}: rows carry no provenance; origin is never assumed (tag the source first)")
    allowed: Iterable[str] = {Provenance.MEASURED.value} | ({Provenance.IMPUTED.value} if allow_imputed else set())
    bad = df.loc[~df[PROVENANCE_COL].isin(allowed), PROVENANCE_COL]
    if len(bad):
        raise ProvenanceError(f"{where} accepts {sorted(allowed)} only; refused {bad.value_counts().to_dict()}")
    return counts(df)


def assert_no_predicted(df: pd.DataFrame, where: str) -> None:
    """For cleaning statistics and metrics: a PREDICTED row must never enter."""
    if PROVENANCE_COL in df.columns and (df[PROVENANCE_COL] == Provenance.PREDICTED.value).any():
        raise ProvenanceError(f"{where}: PREDICTED rows may never enter ({int((df[PROVENANCE_COL] == 'PREDICTED').sum())})")
