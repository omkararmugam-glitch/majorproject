from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.check_weather_skill import features
from src.site_outlook import apply_weather


@pytest.mark.parametrize("minute, expected", [(0, 1.), (30, 1.5), (15, 1.375)])
def test_average_power_for_full_hour(minute, expected):
    times = pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC")
    frame = pd.DataFrame(dict(kWh=.1, low=0., high=3., source="Site history", weather=False),
                         index=times + pd.Timedelta(minutes=minute))
    wx = pd.DataFrame(dict(time_utc=times, averaging="instant", ghi=[0., 1000., 0., np.nan]))
    apply_weather(frame, SimpleNamespace(power=lambda w: w.ghi * 2), wx)
    assert frame.kWh.iloc[0] == pytest.approx(expected)
    assert not frame.weather.iloc[2:].any()
    assert frame.kWh.iloc[-1] == .1


def test_weather_inputs_exclude_power_and_reset_accumulations():
    g = pd.DataFrame(dict(TIMESTAMP=pd.date_range("2014-01-01 01:00", periods=48, freq="h")
                          .strftime("%Y%m%d %H:%M"), VAR169=np.tile(np.arange(1,25)*3600,2),
                          VAR178=1., VAR167=280., VAR164=.3, VAR165=3., VAR166=4., POWER=0.))
    x, _ = features(g)
    g["POWER"] = 1.
    pd.testing.assert_frame_equal(x, features(g)[0])
    assert x.ghi.eq(1).all() and x.wind.eq(5).all()
    with pytest.raises(ValueError):
        features(g.drop(12))
