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


def solar_day_shift(df: pd.DataFrame) -> int:
    """Whole hours from the clock's midnight to LOCAL SOLAR midnight, read from the record's own sun: the
    irradiance-weighted (else power-weighted) circular mean time of day is solar noon on this clock, and solar midnight
    is 12 h from it. 0 when that lies within ``SOLAR_DAY_SHIFT_MIN_H`` of the clock's midnight (a local clock, whose
    calendar day already splits at night) or when the frame has no sun to read. A clock logging in UTC far from
    Greenwich (solar noon at 19:00 UTC in Colorado) has its calendar day end mid-afternoon: split there, a test day's
    afternoon would sit minutes after a training day's, which no lag window can survive."""
    from src.schema import IRRADIANCE, POWER
    col = next((c for c in (IRRADIANCE, POWER, CFG.TARGET) if c in df.columns), None)
    if col is None or CFG.TIME_COL not in df.columns or df.empty:
        return 0
    t = pd.to_datetime(df[CFG.TIME_COL])
    w = pd.to_numeric(df[col], errors="coerce").clip(lower=0).fillna(0.0).to_numpy(float)
    if not np.isfinite(w).all() or w.sum() <= 0:
        return 0
    ang = 2 * np.pi * ((t - t.dt.normalize()).dt.total_seconds().to_numpy(float) / 86400.0)
    noon = float(np.degrees(np.arctan2((w * np.sin(ang)).sum(), (w * np.cos(ang)).sum())) / 15.0 % 24.0)
    midnight = (noon + 12.0) % 24.0
    midnight = midnight - 24.0 if midnight > 12.0 else midnight          # (-12, 12]
    return 0 if abs(midnight) < CFG.SOLAR_DAY_SHIFT_MIN_H else int(round(midnight))


def day_of(t: pd.Series, shift_h: int = 0) -> pd.Series:
    """The split day of each timestamp: the calendar day of ``t - shift_h`` (local solar day when ``shift_h`` comes from
    :func:`solar_day_shift`)."""
    t = pd.to_datetime(t)
    return (t - pd.Timedelta(hours=shift_h)).dt.normalize() if shift_h else t.dt.normalize()


def holdout_day_set(df: pd.DataFrame) -> tuple[int, set]:
    """``(shift_h, held-out days)`` of :func:`holdout_days` on ``df``, for callers that select the same days in another
    frame of the same record (``day_of(t, shift_h).isin(days)``)."""
    shift = solar_day_shift(df)
    _, test_idx = holdout_days(df)
    return shift, set(day_of(df.loc[test_idx, CFG.TIME_COL], shift))


class SplitLeakageError(AssertionError):
    """Raised when splits overlap or a test lag window reaches training data."""


def holdout_days(df: pd.DataFrame, frac: float = CFG.HOLDOUT_DAY_FRAC,
                 seed: int = CFG.RANDOM_SEED) -> tuple[pd.Index, pd.Index]:
    """Hold out ``frac`` of the calendar days of every month (at least one day each).

    Whole days only, so no lag window can straddle the split. A day runs from local SOLAR midnight
    (:func:`solar_day_shift`): the calendar day for a local clock, shifted for a clock logging in UTC.

    Returns:
        ``(dev_index, test_index)`` — index labels of ``df``.
    """
    rng = np.random.default_rng(seed)
    t = df[CFG.TIME_COL]
    shift = solar_day_shift(df)                  # local solar days (0 for a local clock: the calendar day)
    day = day_of(t, shift)
    days = pd.Series(day.unique())
    test_days: list[pd.Timestamp] = []
    for _, month_days in days.groupby(days.dt.month):
        k = max(1, int(round(frac * len(month_days))))
        test_days.extend(rng.choice(month_days.to_numpy(), size=k, replace=False))
    is_test = day.isin(pd.DatetimeIndex(test_days))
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
    day = day_of(df[CFG.TIME_COL], solar_day_shift(df))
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
    """Raise if any test row's lag window [t - max_lag, t] contains a training timestamp, at ANY resolution: the
    nearest training time at or before each test time is found directly (a check on multiples of the 10-min sampling
    step alone let a 5-min record's alternate-row split through)."""
    train_t = np.sort(pd.to_datetime(df.loc[train_idx, CFG.TIME_COL]).dropna().unique().astype("datetime64[ns]"))
    test_t = pd.to_datetime(df.loc[test_idx, CFG.TIME_COL]).to_numpy("datetime64[ns]")
    if not len(train_t) or not len(test_t):
        return
    pos = np.searchsorted(train_t, test_t, side="right") - 1
    has = pos >= 0
    gap = np.full(len(test_t), np.timedelta64(10 ** 4, "D"), dtype="timedelta64[ns]")  # no training time before: never a hit
    gap[has] = test_t[has] - train_t[pos[has]]
    hits = gap <= np.timedelta64(int(max_lag_minutes * 60), "s")
    if hits.any():
        k = int(np.round(gap[hits].min() / np.timedelta64(1, "m")))
        raise SplitLeakageError(f"{int(hits.sum())} test rows have a training row {k} min earlier (lag window "
                                f"{max_lag_minutes} min)")
