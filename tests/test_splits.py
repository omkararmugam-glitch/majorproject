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
