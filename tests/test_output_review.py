import numpy as np
import pandas as pd
import pytest

from src.site_outlook import low_output_days


@pytest.mark.parametrize("zone", ["UTC", "America/Denver", "Asia/Kolkata"])
def test_complete_days_only(zone):
    t = pd.date_range("2026-02-10", "2026-03-10", freq="h", tz=zone, inclusive="left")
    sun = np.asarray((t.hour >= 9) & (t.hour < 16), dtype=float)
    power = pd.Series(sun * 200.0, index=t)
    start = pd.Timestamp("2026-03-10", tz=zone)
    assert low_output_days(power, sun, start) == 0
    power.loc["2026-03-07":] = 0
    assert low_output_days(power, sun, start) == 3
    assert low_output_days(power, sun, start - pd.Timedelta(hours=2)) == 2
    assert low_output_days(power, np.zeros(len(t)), start) == 0
    assert low_output_days(power.iloc[-96:], sun[-96:], start) == 0
    power.iloc[-16:-8] = np.nan
    assert low_output_days(power, sun, start) == 0
