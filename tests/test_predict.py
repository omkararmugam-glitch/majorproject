"""predict_* returns PredictionResult and never raises on out-of-domain input."""
import math

import pandas as pd

from src.config import CFG
from src.contracts import OODReason, PredictionMode, PredictionResult
from src.predict import predict_conditional, predict_forecast, predict_historical
from tests.conftest import skip_if_not_implemented


def _finite_in_bounds(r: PredictionResult) -> bool:
    lo, hi = CFG.PMAX_BOUNDS
    return math.isfinite(r.predicted_pmax) and lo <= r.predicted_pmax <= hi


@skip_if_not_implemented
def test_out_of_domain_flags_without_raising():
    for ts in (None, pd.Timestamp("2010-06-15 12:00")):
        r = predict_conditional(gt=50.0, temp_mid_avg=30.0, tamb=20.0, ws=1.0, timestamp=ts)
        assert isinstance(r, PredictionResult)
        assert r.in_domain is False and OODReason.GT_BELOW_DOMAIN in r.ood_reasons
        assert _finite_in_bounds(r)
        r = predict_conditional(gt=1500.0, temp_mid_avg=60.0, tamb=40.0, ws=2.0, timestamp=ts)
        assert r.in_domain is False and OODReason.GT_ABOVE_RANGE in r.ood_reasons
        assert _finite_in_bounds(r)


@skip_if_not_implemented
def test_in_domain_result_is_complete():
    r = predict_conditional(800.0, 50.0, 35.0, 2.0, timestamp=pd.Timestamp("2010-06-15 12:00"))
    assert r.in_domain and r.ood_reasons == [OODReason.NONE] and _finite_in_bounds(r)
    assert r.expected_mae > 0 and r.prediction_interval[0] <= r.predicted_pmax <= r.prediction_interval[1]


@skip_if_not_implemented
def test_forecast_and_historical_return_results(cleaned):
    df = cleaned[0]
    day = df.loc[df[CFG.TIME_COL].dt.normalize() == pd.Timestamp("2010-04-12")]
    hist = day.loc[day[CFG.TIME_COL] <= pd.Timestamp("2010-04-12 11:00")]
    for h in CFG.FORECAST_HORIZONS:
        r = predict_forecast(hist, h)
        assert r.mode is PredictionMode.FORECAST and r.horizon_minutes == h and _finite_in_bounds(r)
    short = predict_forecast(day.iloc[:1], 30)                 # no lag history: must not raise
    assert short.in_domain is False and short.model_name == "persistence"
    r = predict_historical(pd.Timestamp("2010-04-12 12:00").to_pydatetime())
    assert r.mode is PredictionMode.HISTORICAL and _finite_in_bounds(r)
