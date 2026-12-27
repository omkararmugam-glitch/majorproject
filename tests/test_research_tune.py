import pandas as pd

from scripts.research_tune import folds
from src.research_ml import split_days


def test_tuning_never_sees_validation_or_test_days():
    t = pd.date_range("2025-01-01", periods=120 * 24, freq="h")
    boundary, _ = split_days(t)
    for train, valid in folds(t):
        assert t[train].max().date() < t[valid].min().date()
        assert t[valid].max() < boundary
