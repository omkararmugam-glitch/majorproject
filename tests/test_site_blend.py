import numpy as np
import pandas as pd
import pytest

from scripts.check_five_sites import predict
from src.site_outlook import HOUR, blend_first_day


def test_recent_day_is_causal_bounded_and_local():
    t = pd.Timestamp("2024-06-01T00:00:00+05:30")
    idx = pd.date_range(t - 365 * 24 * HOUR, t + 720 * HOUR, freq="h")
    y = pd.Series(np.maximum(0, np.sin((idx.hour - 6)*np.pi/12)), index=idx)
    y.loc[t - 24 * HOUR:t - 2 * HOUR] *= .4
    meta = dict(latitude=25, longitude=75, rated_capacity_w=1000)
    control, _ = predict(y, t, meta)
    new, _ = predict(y, t, meta, blend=True)
    y.loc[t - HOUR:] = 5000
    changed, _ = predict(y, t, meta, blend=True)
    pd.testing.assert_frame_equal(new, changed)
    pd.testing.assert_frame_equal(new.iloc[24:], control.iloc[24:])
    assert new.gridmind.iloc[12] == pytest.approx(.35*control.gridmind.iloc[12] + .35*.4 + .3)
    assert new.gridmind.between(0, 1).all()
    assert new.gridmind.iloc[0] == 0
    assert (new.low <= new.gridmind).all() and (new.high >= new.gridmind).all()


def test_missing_stale_or_impossible_readings_preserve_original():
    t = pd.Timestamp("2024-06-01T12:00:00Z")
    frame = pd.DataFrame(dict(kWh=1., low=.2, high=2., source="Site history"),
                         index=pd.date_range(t, periods=24, freq="h"))
    frame.attrs["capacity"] = 2
    week = pd.Series(.4, index=pd.date_range(t-168*HOUR, periods=167, freq="h"))
    for history in (week.iloc[:-24], week.iloc[-48:], week * 10):
        copy = frame.copy()
        blend_first_day(copy, history)
        pd.testing.assert_frame_equal(frame, copy)
    blend_first_day(frame, week)
    assert frame.kWh.iloc[0] < 1
    assert frame.kWh.iloc[-1] == 1
