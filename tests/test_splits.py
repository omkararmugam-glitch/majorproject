"""No timestamp in two splits; no test lag window overlaps training."""
from src.config import CFG
from src.splits import holdout_days
from tests.conftest import skip_if_not_implemented


@skip_if_not_implemented
def test_holdout_is_disjoint_whole_days(cleaned):
    df = cleaned[0]
    dev, test = holdout_days(df, frac=0.15, seed=CFG.RANDOM_SEED)
    assert not set(dev) & set(test)
    days = df[CFG.TIME_COL].dt.date
    assert not set(days[dev]) & set(days[test])


@skip_if_not_implemented
def test_no_test_lag_window_overlaps_training(cleaned):
    from src.features import MAX_LOOKBACK_MIN
    from src.splits import assert_no_lag_overlap
    df = cleaned[0]
    dev, test = holdout_days(df, frac=CFG.HOLDOUT_DAY_FRAC, seed=CFG.RANDOM_SEED)
    assert_no_lag_overlap(df, dev, test, MAX_LOOKBACK_MIN + max(CFG.FORECAST_HORIZONS))


def test_climatology_baseline_is_fitted_per_fold_not_globally(cleaned):
    """A fold's clear-sky envelope may only contain that fold's training months."""
    from src.features import build_forecast_matrix, forecast_context
    from src.models import ClearSkyIndexPersistence
    from src.splits import month_blocked_rolling_origin
    df = cleaned[0]
    X, y, _ = build_forecast_matrix(df, 30)
    ctx = forecast_context(df, 30).loc[X.index]
    for tr, va in list(month_blocked_rolling_origin(ctx))[:3]:
        est = ClearSkyIndexPersistence(30).fit(X.iloc[tr], y.iloc[tr])
        train_months = set(ctx[CFG.TIME_COL].dt.month.iloc[tr])
        assert set(est.months_) == train_months
        assert not {m for m, _ in est.cell_} - train_months
        est.predict(X.iloc[va])
        assert est.diagnostics_["lookup_numerator"]["exact_cell"] == 0   # validation month unseen in fit
