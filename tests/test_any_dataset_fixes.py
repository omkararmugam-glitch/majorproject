"""Fixes for the failures the conformance suite found (one section per failure)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import CFG
from src.schema import IRRADIANCE, POWER


def _sunny(start: str, days: int, lon: float, clock_offset_h: float, step_min: int = 5, night: bool = True,
           afternoon_cloud: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """A plant at ``lon`` logged on a clock at UTC``clock_offset_h`` (naive). Irradiance is a half-sine between
    sunrise and sunset around true solar noon; ``afternoon_cloud`` dims the afternoon by that fraction."""
    rng = np.random.default_rng(seed)
    t = pd.date_range(start, periods=days * 24 * 60 // step_min, freq=f"{step_min}min")
    utc_h = ((t - t.normalize()).total_seconds() / 3600.0 - clock_offset_h) % 24
    solar_h = (utc_h + lon / 15.0) % 24                       # local solar time
    g = np.clip(1000 * np.sin(np.pi * (solar_h - 6) / 12), 0, None)
    g = np.where(solar_h > 12, g * (1 - afternoon_cloud * rng.uniform(0.5, 1.0, len(t))), g)
    df = pd.DataFrame({CFG.TIME_COL: t, IRRADIANCE: g, POWER: 3.0 * g, "is_trainable": True})
    return df if night else df.loc[df[IRRADIANCE] >= CFG.NIGHT_IRRADIANCE_W].reset_index(drop=True)


# ---------------------------------------------------------------- (a) UTC-logging plants
def test_a_utc_clock_days_split_at_local_solar_midnight_and_the_guard_passes():
    from src.splits import assert_no_lag_overlap, day_of, holdout_days, solar_day_shift
    df = _sunny("2012-05-01", 40, lon=-105.1, clock_offset_h=0.0, night=False)   # Colorado, logged in UTC
    shift = solar_day_shift(df)
    assert shift == 7                                          # solar midnight ~07:00 UTC
    # every sunlit stretch lies inside one split day (no day boundary while the sun is up)
    d = day_of(df[CFG.TIME_COL], shift)
    assert (df[CFG.TIME_COL].diff().dt.total_seconds().fillna(0)[d.diff().dt.days.fillna(0) != 0] > 3600).all()
    dev, test = holdout_days(df)
    assert_no_lag_overlap(df, dev, test, 30)


def test_a_the_calendar_day_split_of_a_utc_clock_is_a_genuine_leak_and_still_caught():
    from src.splits import SplitLeakageError, assert_no_lag_overlap
    df = _sunny("2012-05-01", 40, lon=-105.1, clock_offset_h=0.0, night=False)
    day = df[CFG.TIME_COL].dt.normalize()                       # the old split: calendar (UTC) days
    test_days = day.drop_duplicates().iloc[::6]
    is_test = day.isin(test_days)
    with pytest.raises(SplitLeakageError):
        assert_no_lag_overlap(df, df.index[~is_test], df.index[is_test], 30)


def test_a_the_guard_stays_strict_for_a_row_level_split():
    from src.splits import SplitLeakageError, assert_no_lag_overlap
    df = _sunny("2012-05-01", 10, lon=-105.1, clock_offset_h=-7.0, night=False)
    with pytest.raises(SplitLeakageError):
        assert_no_lag_overlap(df, df.index[::2], df.index[1::2], 30)


def test_a_a_local_clock_keeps_the_calendar_day():
    from src.splits import solar_day_shift
    assert solar_day_shift(_sunny("2012-05-01", 10, lon=-105.1, clock_offset_h=-7.0)) == 0
    assert solar_day_shift(_sunny("2010-05-01", 10, lon=77.2, clock_offset_h=5.5)) == 0
    assert solar_day_shift(pd.DataFrame({CFG.TIME_COL: pd.date_range("2010", periods=3, freq="h")})) == 0


def test_a_clock_offset_is_read_from_the_sunrise_sunset_midpoint_not_the_cloud_biased_centroid():
    import pvlib
    from src.cleaning.repair import daily_centroid, daily_midpoint
    df = _sunny("2012-05-01", 30, lon=-105.1, clock_offset_h=0.0, step_min=1, afternoon_cloud=0.6)
    t, g = df[CFG.TIME_COL], df[IRRADIANCE]

    def off(c):
        eot = pvlib.solarposition.equation_of_time_spencer71(c.index.dayofyear.to_numpy())
        return float(np.median((c.to_numpy() - (12 + 105.1 / 15 - np.asarray(eot) / 60) + 12) % 24 - 12))
    # the synthetic sun ignores the equation of time, so compare the two estimators, not either with zero
    assert abs(off(daily_midpoint(t, g)) - off(daily_midpoint(*_clear()))) < 0.05
    assert abs(off(daily_centroid(t, g)) - off(daily_centroid(*_clear()))) > 0.2


def _clear():
    df = _sunny("2012-05-01", 30, lon=-105.1, clock_offset_h=0.0, step_min=1)
    return df[CFG.TIME_COL], df[IRRADIANCE]
