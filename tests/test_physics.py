"""PVWatts physics model: contract, domain rule, reuse of the pvlib chain, validation metadata."""
import math

import numpy as np
import pandas as pd
import pvlib
import pytest

from src.config import CFG
from src.contracts import HARD_OOD_REASONS, OODReason, PredictionMode, PredictionResult

SITE = dict(latitude=CFG.SITE_LATITUDE_DEG, longitude=CFG.SITE_LONGITUDE_DEG, tilt=CFG.ARRAY_TILT_DEG,
            azimuth=CFG.ARRAY_AZIMUTH_DEG)


def test_contract_and_identity():
    from src.physics_model import predict_physics
    r = predict_physics(800.0, 30.0, 2.0, None, **SITE, rated_capacity_w=205.0, irradiance_is_poa=True)
    assert isinstance(r, PredictionResult) and r.model_name == "pvwatts_physics"
    assert r.model_version == pvlib.__version__ and r.mode is PredictionMode.CONDITIONAL
    assert r.in_domain and r.ood_reasons == [OODReason.NONE] and math.isfinite(r.predicted_pmax)
    # PVWatts by hand: P = Pdc0 * G/1000 * (1 + gamma (Tcell - 25)), Tcell from Faiman
    from src.solar import module_temperature
    tc = float(module_temperature([800.0], [30.0], [2.0])[0])
    assert r.predicted_pmax == pytest.approx(205.0 * 0.8 * (1 + CFG.PHYSICS_TEMP_COEFF * (tc - 25)), rel=1e-9)
    assert r.inputs.temp_mid_avg == pytest.approx(tc)


def test_domain_rule_matches_trained_models():
    """Gt < 100 W/m² -> in_domain False, GT_BELOW_DOMAIN, no number — exactly as predict_conditional."""
    from src.physics_model import predict_physics
    from src.predict import predict_conditional
    p = predict_physics(60.0, 25.0, 2.0, None, **SITE, rated_capacity_w=205.0, irradiance_is_poa=True)
    c = predict_conditional(60.0, 26.0, 25.0, 2.0)
    for r in (p, c):
        assert r.in_domain is False and OODReason.GT_BELOW_DOMAIN in r.ood_reasons
        assert r.predicted_pmax is None and r.expected_mae is None and r.prediction_interval is None
    imp = predict_physics(1600.0, 25.0, 2.0, None, **SITE, rated_capacity_w=205.0, irradiance_is_poa=True)
    assert OODReason.PHYSICALLY_INCONSISTENT in imp.ood_reasons and imp.predicted_pmax is None


def test_ghi_path_transposes_and_needs_a_timestamp():
    from src.physics_model import poa_from_ghi, predict_physics
    t = pd.Timestamp("2010-12-21 12:00")
    r = predict_physics(500.0, 20.0, 1.0, t, **SITE, rated_capacity_w=205.0)
    poa = float(poa_from_ghi([500.0], pd.DatetimeIndex([t]), **SITE)[0])
    assert r.inputs.gt == pytest.approx(poa) and poa > 500.0          # tilted plane gains in winter
    assert r.inputs.extras["ghi"] == 500.0
    with pytest.raises(ValueError):
        predict_physics(500.0, 20.0, 1.0, None, **SITE, rated_capacity_w=205.0)
    with pytest.raises(ValueError):
        predict_physics(500.0, 20.0, 1.0, t, **SITE, rated_capacity_w=0)


def test_expected_mae_from_validation_bands_and_scaled():
    from src.physics_model import physics_metadata, predict_physics
    meta = physics_metadata()
    if meta is None:
        pytest.skip("physics validation not run (scripts/run_physics_validation.py)")
    r = predict_physics(450.0, 30.0, 2.0, None, **SITE, rated_capacity_w=205.0, irradiance_is_poa=True)
    assert r.expected_mae == pytest.approx(meta["reliability_by_band"]["300-600"]["mae"])
    assert r.expected_mae_extrapolated is False
    big = predict_physics(450.0, 30.0, 2.0, None, **SITE, rated_capacity_w=410.0, irradiance_is_poa=True)
    assert big.predicted_pmax == pytest.approx(2 * r.predicted_pmax)
    assert big.expected_mae == pytest.approx(2 * r.expected_mae) and big.expected_mae_extrapolated
    away = predict_physics(450.0, 30.0, 2.0, None, latitude=13.0, longitude=80.0, tilt=13.0, azimuth=180.0,
                           rated_capacity_w=205.0, irradiance_is_poa=True)
    assert OODReason.SITE_EXTRAPOLATION in away.ood_reasons and not set(away.ood_reasons) & HARD_OOD_REASONS
    worst = max(v["mae"] for k, v in meta["reliability_by_band"].items() if k != "global")
    assert away.expected_mae == pytest.approx(worst) and away.expected_mae_extrapolated


def test_vectorised_core_matches_scalar_api():
    from src.physics_model import predict_physics, pvwatts_power
    g = np.array([150.0, 500.0, 950.0])
    p, _ = pvwatts_power(g, np.full(3, 30.0), np.full(3, 2.0), 205.0)
    for gi, pi in zip(g, p):
        r = predict_physics(gi, 30.0, 2.0, None, **SITE, rated_capacity_w=205.0, irradiance_is_poa=True)
        assert r.predicted_pmax == pytest.approx(pi)
