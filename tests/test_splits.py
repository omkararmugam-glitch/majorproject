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


def test_day_blocked_kfold_whole_days_each_validated_once(cleaned):
    """Conditional CV: whole days only, every dev day validated exactly once, folds span all months."""
    import pandas as pd
    from src.splits import day_blocked_kfold, holdout_days
    df = cleaned[0]
    dev_idx, _ = holdout_days(df)
    dev = df.loc[dev_idx].reset_index(drop=True)
    day = dev[CFG.TIME_COL].dt.normalize()
    seen = pd.Series(0, index=day.unique())
    for tr, va in day_blocked_kfold(dev):
        assert not set(day.iloc[tr]) & set(day.iloc[va])                   # no day split across train/val
        assert dev[CFG.TIME_COL].iloc[va].dt.month.nunique() >= 10          # stratified across months
        for d in day.iloc[va].unique():
            seen[d] += 1
    assert (seen == 1).all()


def test_cv_scheme_is_explicit_per_task():
    assert CFG.CV_SCHEME_BY_TASK["conditional"] == "day_blocked_kfold"
    assert CFG.CV_SCHEME_BY_TASK["forecast"] == "expanding_window"
