import numpy as np
import pandas as pd
import pytest

from src.forward_study import LEADS, assess, forecasts, generation


def test_exclude_counter_resets_interpolation_and_gaps():
    t = pd.date_range("2020-01-01", periods=8, freq="h").delete(5)
    data = pd.DataFrame(
        dict(
            utc_timestamp=t,
            pv=[1, 2, 3, 4, 0, 4, 6],
            interpolated=["", "", "pv", "", "", "", ""],
        )
    )
    assert generation(data, "pv").dropna().tolist() == [1, 2]
    with pytest.raises(ValueError):
        generation(data.iloc[::-1], "pv")


def test_no_future_access_and_native_frequency():
    y = pd.Series(
        np.arange(2500.0),
        index=pd.date_range("2020-01-01", periods=2500, freq="h", tz="UTC"),
    )
    altered = y.copy()
    altered.iloc[1601:] = -1000
    for h in LEADS:
        pd.testing.assert_frame_equal(
            forecasts(y, h).iloc[: 1601 + h], forecasts(altered, h).iloc[: 1601 + h]
        )
    with pytest.raises(ValueError):
        forecasts(y, 0.5)
    with pytest.raises(ValueError):
        forecasts(y.iloc[::2], 1)


def test_calibration_precedes_test():
    t = pd.date_range("2020-01-01", periods=24 * 365, freq="h", tz="UTC")
    y = pd.Series(np.asarray(t.hour, float), index=t)
    first = assess(y, 24)
    y.loc[y.index > pd.Timestamp(first["test_issue_start"])] *= 2
    second = assess(y, 24)
    assert first["adaptive_mae_kwh"] == 0 and first["coverage90"] == 1
    assert second["daily_weight"] == first["daily_weight"]
    assert second["adaptive_mae_kwh"] > 0 and second["coverage90"] < 1
