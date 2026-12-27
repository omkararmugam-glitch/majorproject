import numpy as np
import pandas as pd
import pytest

from scripts.research_quantiles import features, score


def test_quantiles_and_native_grid():
    a = score(np.array([2.0, 4.0]), np.array([[3.0, 2.0, 1.0], [1.0, 2.0, 3.0]]))
    assert a["crossed"] == 1 and a["coverage80"] == 0.5 and a["score80"] == 7
    with pytest.raises(ValueError):
        score(np.array([1.0]), np.zeros((1, 2)))
    y = pd.Series(
        np.arange(2000.0),
        index=pd.date_range("2026-01-01", freq="h", periods=2000, tz="UTC"),
    )
    x = features(y)
    y.iloc[-23:] = 0
    pd.testing.assert_frame_equal(x, features(y))
