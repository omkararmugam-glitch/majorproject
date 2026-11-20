"""Day-ahead extension: solar geometry, weather providers, Tier 3 prediction contract.

No test touches the network: providers are stubbed or urlopen is patched to fail.
"""
import math
import urllib.error

import numpy as np
import pandas as pd
import pytest

from src.config import CFG
from src.contracts import HARD_OOD_REASONS, OODReason, PredictionMode, WeatherSource


# --------------------------------------------------------------------------- solar geometry
def test_inferred_site_is_recorded_and_geometry_is_sane():
    from src.solar import solar_features
    assert CFG.SITE_LATITUDE_DEG is not None and CFG.SITE_LONGITUDE_DEG is not None
    assert CFG.ARRAY_TILT_DEG is not None and CFG.GT_IS_POA
    t = pd.date_range("2010-03-21 06:00", "2010-03-21 19:00", freq="10min")
    sf = solar_features(t, gt=np.full(len(t), 500.0))
    noon = t[int(np.argmax(sf["solar_elevation"].to_numpy()))]
    assert pd.Timestamp("2010-03-21 12:00") <= noon <= pd.Timestamp("2010-03-21 12:50")   # ~12:25 clock time
    assert sf["clearsky_index"].between(*CFG.CLEARSKY_INDEX_CLIP).all()
    dec = solar_features(pd.date_range("2010-12-21 12:00", periods=1, freq="h"))
    assert dec["clearsky_poa"].iloc[0] > dec["clearsky_ghi"].iloc[0]       # tilted plane gains in winter


def test_solar_feature_sets_are_leakage_free(cleaned, leakage_columns):
    from src.features import build_conditional_matrix, build_forecast_matrix
    for fs in ("env_solar", "env_time_solar"):
        X, _, names = build_conditional_matrix(cleaned[0], fs)
        assert not set(names) & (leakage_columns | {CFG.TARGET}) and X.notna().all().all()
    from src.utils.timeseries import value_at_offset
    df = cleaned[0]
    X, _, _ = build_forecast_matrix(df, 30, "lags_solar")
    future_gt = value_at_offset(df, "irradiance", -30).loc[X.index].to_numpy()
    for c in X.columns:
        assert not np.allclose(X[c].to_numpy(), future_gt), f"{c} equals Gt(t+30)"


# --------------------------------------------------------------------------- providers
def test_network_failure_raises_typed_error_and_is_not_cached(monkeypatch, tmp_path):
    from src import weather
    monkeypatch.setattr(weather.time, "sleep", lambda s: None)
    monkeypatch.setattr(weather, "_cache_file", lambda provider, params: tmp_path / "x.json")

    def boom(*a, **k):
        raise urllib.error.URLError("offline")
    monkeypatch.setattr(weather.urllib.request, "urlopen", boom)
    with pytest.raises(weather.WeatherUnavailable):
        weather.ReanalysisProvider().get("2010-06-01 00:00", "2010-06-01 23:00")
    assert not (tmp_path / "x.json").exists()


def test_forecast_cache_key_includes_issue_date():
    from datetime import date
    from src.weather import ForecastProvider, _cache_file
    a, b = ForecastProvider(issued=date(2026, 1, 1)), ForecastProvider(issued=date(2026, 1, 2))
    pa = a._params(date(2026, 1, 3), date(2026, 1, 3))
    assert _cache_file("forecast", {**pa, **a._cache_tag()}) != _cache_file("forecast", {**pa, **b._cache_tag()})


class _StubProvider:
    """Hourly forecast rows on whole site hours with a bell-shaped irradiance day."""

    source = WeatherSource.FORECAST

    def __init__(self, fail: bool = False):
        self.fail = fail

    def get(self, start, end):
        from src.solar import module_temperature
        from src.weather import WeatherUnavailable
        if self.fail:
            raise WeatherUnavailable("stub outage")
        t = pd.date_range(pd.Timestamp(start).ceil("h"), pd.Timestamp(end).floor("h"), freq="h")
        hrs = t.hour.to_numpy() + t.minute.to_numpy() / 60
        gt = np.clip(900 * np.sin(np.pi * (hrs - 6.5) / 12), 0, None)
        tamb, ws = np.full(len(t), 25.0), np.full(len(t), 2.0)
        return pd.DataFrame({"timestamp": t, "irradiance": gt, "ambient_temp": tamb, "wind_speed": ws,
                             "module_temp": module_temperature(gt, tamb, ws), "ghi": gt * 0.8,
                             "interval_end_utc": t + pd.Timedelta(minutes=30) - pd.Timedelta(hours=5.5)})


NOW = pd.Timestamp("2026-11-19 09:00")
TOMORROW = pd.Timestamp("2026-11-20")


def test_dayahead_contract_in_domain():
    from src.predict import predict_dayahead
    r = predict_dayahead(TOMORROW + pd.Timedelta(hours=12), provider=_StubProvider(), now=NOW)
    assert r.mode is PredictionMode.FORECAST and r.weather_source is WeatherSource.FORECAST
    assert r.horizon_minutes == 27 * 60
    assert math.isfinite(r.predicted_pmax) and not r.used_fallback
    if r.expected_mae is not None:                       # Tier 2 figures present after the experiment
        assert r.expected_mae_extrapolated is True and r.prediction_interval is not None
    assert any("lower bound" in n.lower() for n in r.notes)


def test_dayahead_below_domain_is_hard_ood():
    from src.predict import predict_dayahead
    r = predict_dayahead(TOMORROW + pd.Timedelta(hours=5), provider=_StubProvider(), now=NOW)  # Gt = 0
    assert r.in_domain is False and OODReason.GT_BELOW_DOMAIN in r.ood_reasons
    assert r.expected_mae is None and r.prediction_interval is None and r.predicted_pmax is None


def test_dayahead_weather_failure_returns_result():
    from src.predict import predict_day_profile, predict_dayahead
    r = predict_dayahead(TOMORROW + pd.Timedelta(hours=12), provider=_StubProvider(fail=True), now=NOW)
    assert r.used_fallback and r.fallback_reason == "weather_unavailable" and r.predicted_pmax is None
    assert r.weather_source is WeatherSource.FORECAST and r.expected_mae is None
    prof = predict_day_profile(TOMORROW, provider=_StubProvider(fail=True), now=NOW)
    assert prof.empty and "EXCLUDES" in prof.attrs["energy"]["excludes"]


def test_unregistered_location_falls_back_to_physics_explicitly():
    """No registered site there: physics is used and SAYS so (model_name + notes), soft site reason."""
    from src.predict import predict_dayahead
    r = predict_dayahead(TOMORROW + pd.Timedelta(hours=12), latitude=13.08, longitude=80.27,
                         provider=_StubProvider(), now=NOW, rated_capacity_w=5000.0)
    assert r.model_name == "pvwatts_physics" and any("PHYSICS FALLBACK" in n for n in r.notes)
    assert OODReason.SITE_EXTRAPOLATION in r.ood_reasons and r.in_domain is False
    assert not set(r.ood_reasons) & HARD_OOD_REASONS and math.isfinite(r.predicted_pmax)
    assert r.predicted_pmax > CFG.PMAX_BOUNDS[1]                # a 5 kW plant is not clipped to the 2010 module


def test_unregistered_location_without_capacity_makes_no_prediction():
    from src.predict import predict_day_profile, predict_dayahead
    r = predict_dayahead(TOMORROW + pd.Timedelta(hours=12), latitude=13.08, longitude=80.27,
                         provider=_StubProvider(), now=NOW)
    assert r.predicted_pmax is None and r.used_fallback and r.fallback_reason == "no_model_for_site"
    assert r.model_name == "pvwatts_physics" and any("rated_capacity_w" in n for n in r.notes)
    prof = predict_day_profile(TOMORROW, latitude=13.08, longitude=80.27, provider=_StubProvider(), now=NOW)
    assert prof.empty and "rated_capacity_w" in prof.attrs["error"]


def test_unvalidated_site_never_reports_lower_error_than_inferred_site():
    """Same weather at both places, same capacity: the unregistered site's expected_mae and interval
    (physics fallback, floored at the trained model's worst Tier 2 band) are >= the inferred site's."""
    from src.predict import predict_dayahead
    for hour in (9, 12, 16):
        t = TOMORROW + pd.Timedelta(hours=hour)
        home = predict_dayahead(t, provider=_StubProvider(), now=NOW)
        away = predict_dayahead(t, latitude=26.24, longitude=73.02, provider=_StubProvider(), now=NOW,
                                rated_capacity_w=CFG.RATED_CAPACITY_W)
        assert OODReason.SITE_EXTRAPOLATION in away.ood_reasons and away.model_name == "pvwatts_physics"
        if home.expected_mae is None:
            assert away.expected_mae is None
            continue
        assert away.expected_mae is not None and away.expected_mae_extrapolated
        assert away.expected_mae >= home.expected_mae
        hw = lambda r: (r.prediction_interval[1] - r.prediction_interval[0]) / 2  # noqa: E731
        assert hw(away) >= hw(home) - 1e-9 or away.prediction_interval[1] >= CFG.PMAX_BOUNDS[1]


def test_day_profile_energy_carries_exclusion():
    from src.predict import format_energy, predict_day_profile
    prof = predict_day_profile(TOMORROW, provider=_StubProvider(), now=NOW)
    assert len(prof) == 24
    from src.predict import _model, domain_min
    low = prof["irradiance"] < domain_min(_model("conditional_env_time")[1])
    assert low.any() and not prof.loc[low, "counted_in_energy"].any()
    assert prof.loc[low, "predicted_pmax"].isna().all()                  # hard OOD rows carry no number
    e = prof.attrs["energy"]
    assert e["wh"] == pytest.approx(prof.loc[prof["counted_in_energy"], "predicted_pmax"].sum())
    assert "100 W/m²" in e["excludes"] and "EXCLUDES" in format_energy(prof)


def test_every_result_carries_weather_source():
    from src.predict import predict_conditional
    r = predict_conditional(800.0, 50.0, 35.0, 2.0)
    assert r.weather_source is WeatherSource.MEASURED
