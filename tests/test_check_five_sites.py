import numpy as np
import pandas as pd
import pytest

from scripts.check_five_sites import HOUR, metrics, predict


@pytest.mark.parametrize("zone", ["-08:00", "+01:00"])
def test_no_access_to_embargoed_or_future_generation(zone):
    start = pd.Timestamp("2022-03-01T00:00:00" + zone)
    index = pd.date_range(start - 60 * 24 * HOUR, start + 720 * HOUR, freq="h")
    y = pd.Series(np.maximum(0, np.sin((index.hour - 6) * np.pi / 12)) * 2, index=index)
    meta = dict(latitude=40, longitude=-120 if zone.startswith("-") else 10)
    before, last = predict(y, start, meta)
    y.loc[start - HOUR:] = 90000
    after, _ = predict(y, start, meta)
    pd.testing.assert_frame_equal(before, after)
    assert last == start - 2 * HOUR
    assert len(before) == 720
    assert before.baseline.iloc[12] == pytest.approx(2)
    assert before.gridmind.sum() > 0


def test_zero_generation_counts_in_error_and_excluded_from_relative_tolerance():
    row = metrics(pd.DataFrame(dict(actual=[0, 100, 200], gridmind=[20, 105, 180], baseline=[10, 90, 200])))
    assert row["wape"] == pytest.approx(45 / 300)
    assert row["bias"] == pytest.approx(5 / 300)
    assert row["positive"] == 2
    assert row["within_5"] == 1
    assert row["wins"] == 1
