"""Offline walk-forward tests of hourly generation. Labels use interval ending times."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.research_ml import interval

OPSD_SHA = "15956440b27465686eae2abf5895cbc3dab80f934a891bcb2f4f944428e97d60"
LEADS = (1, 3, 6, 12, 24, 48, 168, 336, 720)
HOUR = pd.Timedelta(hours=1)


def generation(raw: pd.DataFrame, col: str) -> pd.Series:
    """Conservatively discard intervals touching either flagged meter endpoint."""
    times = pd.DatetimeIndex(pd.to_datetime(raw.utc_timestamp, utc=True))
    if times.hasnans or times.has_duplicates or not times.is_monotonic_increasing:
        raise ValueError("Invalid time sequence")
    marked = raw.interpolated.fillna("").str.contains(col, regex=False)
    counter = pd.to_numeric(raw[col], errors="coerce").mask(marked)
    change = counter.diff()
    change.index = times
    valid = times.to_series().diff().eq(HOUR)
    return change.where(valid & np.isfinite(change) & change.ge(0)).asfreq("h")


def opsd(path: Path) -> dict[str, pd.Series]:
    if hashlib.sha256(path.read_bytes()).hexdigest() != OPSD_SHA:
        raise ValueError(
            "Expected OPSD 2020-04-15 household hourly single-index release"
        )
    raw = pd.read_csv(
        path, usecols=lambda c: "_pv" in c or c in ("utc_timestamp", "interpolated")
    )
    return {c: generation(raw, c) for c in raw if "_pv" in c}


def forecasts(y: pd.Series, lead: int, *, delay: int = 0) -> pd.DataFrame:
    """Each row at target t uses exactly the information up to t minus lead."""
    if (
        lead not in LEADS
        or not isinstance(y.index, pd.DatetimeIndex)
        or y.index.hasnans
        or not (y.index.to_series().diff().iloc[1:] == HOUR).all()
    ):
        raise ValueError(
            "Expected supported whole-hour lead and regular hourly UTC grid"
        )
    if type(delay) is not int or delay < 0:
        raise ValueError("Telemetry delay must be a nonnegative integer number of hours")
    # Extend the observation cutoff before rounding to the same clock hour.
    lead += delay
    lag = y.shift(lead)
    daily = y.shift(24 * math.ceil(lead / 24))
    weekly = y.shift(168 * math.ceil(lead / 168))
    history = pd.concat([daily.shift(i * 24) for i in range(28)], axis=1)
    climate = history.mean(axis=1).where(history.count(axis=1) >= 14)
    return pd.DataFrame(
        {"persistence": lag, "daily": daily, "weekly": weekly, "climate": climate}
    )


def assess(y: pd.Series, lead: int) -> dict:
    """Calibrate on its own block. Exclude lead overlaps on both boundaries."""
    if y.count() < 24 * 180:
        raise ValueError("Need at least 180 days worth of observations")
    y = y.loc[y.first_valid_index() : y.last_valid_index()]
    p = forecasts(y, lead)
    # Reserve 20% validation, 15% calibration, 20% test by elapsed time.
    start, cal, test = [y.index[int(len(y) * v)].floor("D") for v in (0.45, 0.65, 0.80)]
    issue = y.index - lead * HOUR
    common = p.notna().all(axis=1) & y.notna()
    tune = common & (issue >= start) & (y.index < cal)
    calibrate = common & (issue >= cal) & (y.index < test)
    hold = issue >= test
    score = hold & common
    if min(tune.sum(), calibrate.sum(), score.sum()) < 240:
        raise ValueError("Insufficient matched rows after embargo")
    p["fixed"] = (p.daily + p.climate) / 2

    def mix(w):
        return p.daily * w + p.climate * (1 - w)

    weight = min(
        np.linspace(0, 1, 21), key=lambda w: (mix(w)[tune] - y[tune]).abs().mean()
    )
    p["adaptive"] = mix(weight)
    loss = p[score].sub(y[score], axis=0).abs()
    residual = (p.adaptive[calibrate] - y[calibrate]).abs()
    radius = float(np.sort(residual)[math.ceil(0.9 * (len(residual) + 1)) - 1])
    low = (p.adaptive[score] - radius).clip(lower=0)
    high = p.adaptive[score] + radius
    observed = y[score]
    penalty = (low - observed).clip(lower=0) + (observed - high).clip(lower=0)
    bounds = interval(loss.adaptive - loss.fixed)
    return dict(
        lead_h=lead,
        tuning_start=str(start),
        calibration_start=str(cal),
        test_issue_start=str(test),
        n_tune=int(tune.sum()),
        n_cal=int(calibrate.sum()),
        matched=int(score.sum()),
        scheduled=int(hold.sum()),
        observed=int((hold & y.notna()).sum()),
        daily_weight=weight,
        delta_low=bounds[0],
        delta_high=bounds[1],
        coverage90=float((penalty == 0).mean()),
        width_kwh=float((high - low).mean()),
        interval_score=float((high - low + 20 * penalty).mean()),
        **{f"{name}_mae_kwh": float(v) for name, v in loss.mean().items()},
    )
