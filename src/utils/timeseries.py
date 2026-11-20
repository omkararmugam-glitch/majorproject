"""Gap-safe time-series lookups shared by cleaning, features and evaluation."""
from __future__ import annotations

import pandas as pd


def value_at_offset(df: pd.DataFrame, col: str, minutes: int, time_col: str = "timestamp") -> pd.Series:
    """Value of ``col`` exactly ``minutes`` earlier (negative = later), by timestamp lookup.

    Gap-safe by construction: if that timestamp was not observed the result is
    NaN, so no lookup ever spans a gap, a missing day or a night.

    Returns:
        Series aligned to ``df.index``.
    """
    s = df.set_index(time_col)[col]
    target = df[time_col] - pd.Timedelta(minutes=minutes)
    return pd.Series(s.reindex(target).to_numpy(), index=df.index)
