"""predict_* returns PredictionResult, never raises on out-of-domain input, and exposes
decision signals as structured fields."""
import math

import pandas as pd

from src.config import CFG
from src.contracts import OODReason, PredictionMode, PredictionResult, SOFT_OOD_REASONS
from tests.site_calls import predict_conditional, predict_forecast, predict_historical
from tests.conftest import skip_if_not_implemented

TS = pd.Timestamp("2010-06-15 12:00")


def _finite_in_bounds(r: PredictionResult) -> bool:
    lo, hi = 0.0, 300.0           # hit_2010's model record: power_bounds
    return math.isfinite(r.predicted_pmax) and lo <= r.predicted_pmax <= hi


@skip_if_not_implemented
def test_expected_mae_three_states_without_raising():
    for ts in (None, TS):
        # hard: no estimate at all
        r = predict_conditional(gt=50.0, temp_mid_avg=30.0, tamb=20.0, ws=1.0, timestamp=ts)
        assert isinstance(r, PredictionResult)
        assert r.in_domain is False and OODReason.GT_BELOW_DOMAIN in r.ood_reasons
        assert r.expected_mae is None and r.prediction_interval is None and not r.expected_mae_extrapolated
        assert r.predicted_pmax is None                       # hard OOD: no number at all
        r = predict_conditional(gt=1600.0, temp_mid_avg=60.0, tamb=40.0, ws=2.0, timestamp=ts)
        assert OODReason.PHYSICALLY_INCONSISTENT in r.ood_reasons and r.expected_mae is None
        assert r.predicted_pmax is None
        # soft: nearest-regime estimate, flagged as extrapolated
        r = predict_conditional(gt=1500.0, temp_mid_avg=60.0, tamb=40.0, ws=2.0, timestamp=ts)
        assert r.in_domain is False and OODReason.GT_ABOVE_RANGE in r.ood_reasons
        assert set(r.ood_reasons) <= SOFT_OOD_REASONS
        assert r.expected_mae is not None and r.prediction_interval is not None and r.expected_mae_extrapolated
        assert _finite_in_bounds(r)


@skip_if_not_implemented
def test_physical_inconsistency_is_hard_and_distinct_from_multivariate():
    r = predict_conditional(1000.0, 35.0, 40.0, 1.0, timestamp=TS)        # module colder than air in sun
    assert OODReason.PHYSICALLY_INCONSISTENT in r.ood_reasons
    assert OODReason.MULTIVARIATE not in r.ood_reasons
    assert r.predicted_pmax is None and r.prediction_interval is None
    r = predict_conditional(700.0, 75.0, 40.0, 15.0, timestamp=TS)        # hot module, strong wind: possible
    assert r.in_domain is False and set(r.ood_reasons) <= SOFT_OOD_REASONS
    assert _finite_in_bounds(r) and r.expected_mae_extrapolated           # soft: still a number


@skip_if_not_implemented
def test_in_domain_result_is_complete():
    r = predict_conditional(800.0, 50.0, 35.0, 2.0, timestamp=TS)
    assert r.in_domain and r.ood_reasons == [OODReason.NONE] and _finite_in_bounds(r)
    assert r.expected_mae > 0 and r.prediction_interval[0] <= r.predicted_pmax <= r.prediction_interval[1]
    assert r.expected_mae_extrapolated is False
    assert r.used_fallback is False and r.in_sample is None


@skip_if_not_implemented
def test_forecast_fallback_and_historical_signals(cleaned):
    df = cleaned[0]
    day = df.loc[df[CFG.TIME_COL].dt.normalize() == pd.Timestamp("2010-04-12")]
    hist = day.loc[day[CFG.TIME_COL] <= pd.Timestamp("2010-04-12 11:00")]
    for h in CFG.FORECAST_HORIZONS:
        r = predict_forecast(hist, h)
        assert r.mode is PredictionMode.FORECAST and r.horizon_minutes == h and _finite_in_bounds(r)
        assert r.used_fallback is False
    short = predict_forecast(day.iloc[:1], 30)                 # no lag history: must not raise
    assert short.used_fallback is True and short.fallback_reason == "insufficient_history"
    assert short.in_domain is False and short.model_name == "persistence" and short.expected_mae is None

    r = predict_historical(pd.Timestamp("2010-04-12 12:00").to_pydatetime())     # held-out day
    assert r.mode is PredictionMode.HISTORICAL and _finite_in_bounds(r)
    assert r.in_sample is False and r.measured_actual_available is True and r.observed_pmax is not None
    null_ts = df.loc[df[CFG.TARGET].isna(), CFG.TIME_COL].iloc[0]
    r = predict_historical(null_ts.to_pydatetime())
    assert r.measured_actual_available is False and r.observed_pmax is None
