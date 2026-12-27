import numpy as np
import pandas as pd
import pytest

from scripts.research_pvdaq import LEADS, hourly, inputs, radius, score


def test_meter_integrity():
    t = pd.date_range("2020-01-01 00:15", periods=12, freq="15min")
    raw = pd.Series(
        [-1.0, 2.0, 2.0, 4.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 20.0], index=t
    )
    series = hourly(raw.drop(t[5]), 15, 10.0)
    assert series.iloc[0] == 0.2 and series.iloc[1:].isna().all()
    with pytest.raises(ValueError):
        hourly(pd.concat([raw, raw]), 15, 10.0)
    with pytest.raises(ValueError):
        hourly(raw, 5, 0)


@pytest.mark.parametrize("lead", LEADS)
def test_embargo_includes_telemetry_delay(lead):
    t = pd.date_range("2020", periods=24 * 120, freq="h")
    base = pd.Series(np.arange(len(t), dtype=float), index=t)
    x = inputs(base, lead)
    assert x.daily.iloc[-1] == base.iloc[-1 - 24 * (lead // 24 + 1)]
    assert x.weekly.iloc[-1] == base.iloc[-1 - 168 * (lead // 168 + 1)]
    future = base.copy()
    future.iloc[-lead - 1 :] = -100.0
    pd.testing.assert_series_equal(
        inputs(base, lead).iloc[-1], inputs(future, lead).iloc[-1]
    )
    assert radius(base, lead).iloc[-1] == radius(future, lead).iloc[-1]
    assert radius(base, lead).iloc[: 24 * 19].isna().all()


def test_transfer_evaluates_all_hours_with_equal_pairs():
    class Perfect:
        def predict(self, x):
            return x.daily.to_numpy()

    t = pd.date_range("2021-01-01", periods=365 * 48, freq="h")
    y = pd.Series(t.hour / 24.0, index=t)
    row = score(y, 24, Perfect(), 100, "2022-01-01")
    assert row["matched"] == 8760 and row["mae_kw"]["ml"] == 0
    assert not row["calibration_pass"] and not row["improvement_pass"]
