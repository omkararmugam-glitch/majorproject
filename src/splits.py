"""Section 11.4 — time-aware splitting. There is no shuffled split anywhere in this project.

Protocol:
  1. ``holdout_days``: a final test set of whole days, stratified by month so
     every season is tested (not simply the last chronological block).
  2. ``month_blocked_rolling_origin`` on the remaining (dev) rows: expanding
     window, train on months 1..k, validate on month k+1.
"""
from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd

from src.config import CFG
from src.utils.logging_setup import get_logger

log = get_logger(__name__)


class SplitLeakageError(AssertionError):
    """Raised when splits overlap or a test lag window reaches training data."""


def holdout_days(df: pd.DataFrame, frac: float = CFG.HOLDOUT_DAY_FRAC,
                 seed: int = CFG.RANDOM_SEED) -> tuple[pd.Index, pd.Index]:
    """Hold out ``frac`` of the calendar days of every month (at least one day each).

    Whole days only, so no lag window can straddle the split.

    Returns:
        ``(dev_index, test_index)`` — index labels of ``df``.
    """
    rng = np.random.default_rng(seed)
    t = df[CFG.TIME_COL]
    days = pd.Series(t.dt.normalize().unique())
    test_days: list[pd.Timestamp] = []
    for _, month_days in days.groupby(days.dt.month):
        k = max(1, int(round(frac * len(month_days))))
        test_days.extend(rng.choice(month_days.to_numpy(), size=k, replace=False))
    is_test = t.dt.normalize().isin(pd.DatetimeIndex(test_days))
    dev_idx, test_idx = df.index[~is_test], df.index[is_test]
    assert_disjoint(dev_idx, test_idx)
    log.info("Hold-out: %d test days (%d rows), %d dev rows", len(test_days), len(test_idx), len(dev_idx))
    return dev_idx, test_idx


def month_blocked_rolling_origin(df: pd.DataFrame, n_splits: int | None = None
                                 ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window CV over calendar months present in ``df``.

    Fold k trains on all months before validation month m_k and validates on
    m_k. Months are whole blocks, so the July gap simply yields a smaller July
    fold and no window ever spans it. ``n_splits`` = the last n months are
    validation months (default: every month after ``CV_MIN_TRAIN_MONTHS``).

    Yields:
        ``(train_positions, val_positions)`` — positional indices into ``df``.
    """
    month = df[CFG.TIME_COL].dt.month.to_numpy()
    months = np.unique(month)
    val_months = months[CFG.CV_MIN_TRAIN_MONTHS:]
    if n_splits is not None:
        val_months = val_months[-n_splits:]
    for m in val_months:
        tr = np.flatnonzero(month < m)
        va = np.flatnonzero(month == m)
        yield tr, va


def day_blocked_kfold(df: pd.DataFrame, k: int = CFG.CV_KFOLD_SPLITS, seed: int = CFG.RANDOM_SEED
                      ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Day-blocked K-fold over the days present in ``df`` (Task 1, PV performance model).

    Whole days only, never individual rows. Same construction as the hold-out: within every
    month the days are shuffled and dealt round-robin to the ``k`` folds (the deal continues
    across months so short months do not always land in fold 0). Every day is validated
    exactly once.

    Yields:
        ``(train_positions, val_positions)`` — positional indices into ``df``.
    """
    rng = np.random.default_rng(seed)
    day = df[CFG.TIME_COL].dt.normalize()
    days = pd.Series(day.unique())
    k = min(k, len(days))             # fewer days than folds: one day per fold (leave-one-day-out), none empty
    fold_of: dict[pd.Timestamp, int] = {}
    offset = 0
    for _, month_days in days.groupby(days.dt.month):
        for i, d in enumerate(rng.permutation(month_days.to_numpy())):
            fold_of[pd.Timestamp(d)] = (i + offset) % k
        offset += len(month_days)
    f = day.map(fold_of).to_numpy()
    for i in range(k):
        yield np.flatnonzero(f != i), np.flatnonzero(f == i)


def cv_folds(task: str, df: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Folds for ``task`` under ``CFG.CV_SCHEME_BY_TASK``."""
    scheme = CFG.CV_SCHEME_BY_TASK[task]
    if scheme == "day_blocked_kfold":
        return list(day_blocked_kfold(df))
    if scheme == "expanding_window":
        return list(month_blocked_rolling_origin(df))
    raise ValueError(f"unknown CV scheme {scheme!r}")


def assert_disjoint(*index_sets: pd.Index) -> None:
    """Raise ``SplitLeakageError`` if any index label appears in more than one split."""
    seen: set = set()
    for idx in index_sets:
        s = set(idx)
        if seen & s:
            raise SplitLeakageError(f"{len(seen & s)} rows appear in more than one split")
        seen |= s


def assert_no_lag_overlap(df: pd.DataFrame, train_idx: pd.Index, test_idx: pd.Index,
                          max_lag_minutes: int) -> None:
    """Raise if any test row's lag window [t - max_lag, t] contains a training timestamp."""
    train_t = set(df.loc[train_idx, CFG.TIME_COL])
    test_t = df.loc[test_idx, CFG.TIME_COL]
    for k in range(0, max_lag_minutes + 1, CFG.SAMPLING_MINUTES):
        hits = (test_t - pd.Timedelta(minutes=k)).isin(train_t)
        if hits.any():
            raise SplitLeakageError(f"{int(hits.sum())} test rows have a training row {k} min earlier")
