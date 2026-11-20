"""THE LOUDEST TEST IN THE PROJECT: no leakage column may ever reach a feature matrix."""
import pytest

from src.config import CFG
from src.features import (LeakageError, assert_no_leakage, build_conditional_matrix,
                          build_forecast_matrix)
from tests.conftest import skip_if_not_implemented


def test_leakage_guard_rejects_every_detected_leakage_column(leakage_columns):
    assert leakage_columns == {"Isc", "Voc", "Ipmax", "Vpmax"}
    for col in sorted(leakage_columns) + [CFG.TARGET]:
        with pytest.raises(LeakageError):
            assert_no_leakage(["irradiance", col])


def test_leakage_guard_rejects_excluded_canonical_column():
    """A canonical input the detector flagged for THIS dataset is refused too."""
    with pytest.raises(LeakageError):
        assert_no_leakage(["irradiance", "module_temp"], excluded=["module_temp"])


@skip_if_not_implemented
def test_no_leakage_in_conditional_matrix(cleaned, leakage_columns):
    X, _, names = build_conditional_matrix(cleaned[0])
    assert not (set(X.columns) | set(names)) & (leakage_columns | {CFG.TARGET})


@skip_if_not_implemented
def test_no_leakage_in_forecast_matrices(cleaned, leakage_columns):
    for h in CFG.FORECAST_HORIZONS:
        X, _, names = build_forecast_matrix(cleaned[0], h)
        assert not (set(X.columns) | set(names)) & (leakage_columns | {CFG.TARGET})


def test_forecast_lags_never_cross_day_gap_or_flag(cleaned):
    """Every surviving origin's whole lag window and its target exist, are same-day and trainable."""
    import pandas as pd
    from src.features import MAX_LOOKBACK_MIN
    df = cleaned[0]
    ok_times = set(df.loc[df["is_trainable"], CFG.TIME_COL])
    for h in CFG.FORECAST_HORIZONS:
        X, _, _ = build_forecast_matrix(df, h)
        t = df.loc[X.index, CFG.TIME_COL]
        for k in range(-h, MAX_LOOKBACK_MIN + 1, CFG.SAMPLING_MINUTES):
            if -h < k < 0:
                continue                      # samples between t and t+h are not used
            s = t - pd.Timedelta(minutes=k)
            assert s.isin(ok_times).all(), f"h={h}: offset {k} min hits a gap or flagged row"
            assert (s.dt.normalize() == t.dt.normalize()).all(), f"h={h}: offset {k} crosses midnight"


def test_forecast_never_uses_future_irradiance(cleaned):
    """No forecast feature column equals Gt(t+h)."""
    import numpy as np
    from src.utils.timeseries import value_at_offset
    df = cleaned[0]
    for h in CFG.FORECAST_HORIZONS:
        X, _, _ = build_forecast_matrix(df, h)
        future_gt = value_at_offset(df, "irradiance", -h).loc[X.index].to_numpy()
        for c in X.columns:
            assert not np.allclose(X[c].to_numpy(), future_gt), f"{c} equals Gt(t+{h})"
