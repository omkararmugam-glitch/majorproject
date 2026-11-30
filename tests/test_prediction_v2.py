"""Prediction v2 (branch only): context-aware conformal, ESS, the physics block and the interval verifier."""
import math

import numpy as np
import pandas as pd
import pytest

from src.conformal_context import (ContextConformal, context_frame, ess_threshold, solar_day_position,
                                   weighted_halfwidths)
from src.contracts import FeatureVector, OODReason, PredictionMode, PredictionResult
from src.evidence import from_prediction
from src.verify.extract_claims import Claim, claim_numbers
from src.verify.interval import A7, NOT_REFUTED, REFUTED, IntervalInfo, route, verify_claim_interval


def test_ess_threshold_is_the_split_conformal_minimum():
    assert ess_threshold(0.10) == pytest.approx(9.0)
    assert ess_threshold(0.05) == pytest.approx(19.0)


def test_weighted_quantile_matches_the_unweighted_one_and_knn_ess_is_k():
    rng = np.random.default_rng(0)
    Zc, s, Zq = rng.normal(size=(3000, 7)), np.abs(rng.normal(size=3000)), rng.normal(size=(50, 7))
    hw, ess = weighted_halfwidths(Zq, Zc, s, "knn", 3000)           # every point weighted 1 = plain split conformal
    n = len(s)
    expected = np.sort(s)[int(np.ceil((n + 1) * 0.9)) - 1]
    assert np.allclose(hw, expected) and np.allclose(ess, 3000)
    _, ess_k = weighted_halfwidths(Zq, Zc, s, "knn", 100)
    assert np.allclose(ess_k, 100)                                   # KNN's ESS is k by construction


def test_thin_calibration_mass_gives_an_infinite_interval_not_a_number():
    Zc, s = np.zeros((5, 7)), np.arange(5.0)
    hw, ess = weighted_halfwidths(np.zeros((1, 7)), Zc, s, "knn", 5)  # 5 < (1 - a)/a = 9
    assert math.isinf(hw[0]) and ess[0] == pytest.approx(5)


def test_solar_day_position_runs_sunrise_to_sunset():
    from src.registry import site_geometry
    g = site_geometry("hit_2010")
    pos = solar_day_position(pd.to_datetime(["2010-06-15 04:00", "2010-06-15 12:21", "2010-06-15 21:00"]),
                             g["lat"], g["lon"], g["utc_offset_hours"])
    assert pos[0] == 0.0 and pos[2] == 1.0 and 0.45 < pos[1] < 0.55


def test_context_conformal_standardises_with_calibration_statistics():
    t = pd.date_range("2010-03-01 08:00", periods=400, freq="10min")
    from src.registry import site_geometry
    ctx = context_frame(t, np.linspace(0.2, 1.1, 400), np.linspace(10, 180, 400), site_geometry("hit_2010"))
    cc = ContextConformal("rbf", 1.0, 1.0).fit(ctx, np.linspace(0, 20, 400))
    assert np.allclose(cc.transform(ctx).mean(0), 0, atol=1e-9)
    assert cc.halfwidth(ctx.iloc[:3]).shape == (3,) and cc.ess(ctx.iloc[:3]).min() > 0


def test_physics_block_has_no_target_and_passes_the_leakage_guard():
    from src.features import CONDITIONAL_FEATURE_SETS, PHYSICS_BLOCK, assert_no_leakage, conditional_features
    from src.config import CFG
    assert CFG.TARGET not in PHYSICS_BLOCK
    assert_no_leakage(CONDITIONAL_FEATURE_SETS["env_time_physics"])
    df = pd.DataFrame({CFG.TIME_COL: pd.to_datetime(["2010-06-15 12:00"]), "irradiance": [800.0],
                       "module_temp": [50.0], "ambient_temp": [32.0], "wind_speed": [2.0]})
    from src.registry import site_geometry
    X = conditional_features(df, "env_time_physics", site=site_geometry("hit_2010"))
    assert 1320 < X["extra_radiation"].iloc[0] < 1420 and 40 < X["faiman_cell_temp"].iloc[0] < 70


def _evidence(p=162.0, hw=12.0):
    r = PredictionResult(predicted_pmax=p, mode=PredictionMode.CONDITIONAL, horizon_minutes=0,
                         inputs=FeatureVector(800.0, 50.0, 32.0, 2.0, pd.Timestamp("2010-06-15 12:00")),
                         model_name="m", model_version="v2", in_domain=True, ood_reasons=[OODReason.NONE],
                         expected_mae=None, prediction_interval=(p - hw, p + hw))
    return from_prediction(r, 1, {"tool": "prediction", "args": {}})


def _claim(text):
    return Claim("c1", text, ["M1"], "NUMERICAL", claim_numbers(text))


def test_restatements_keep_exact_match_and_world_claims_use_the_interval():
    ev = _evidence()
    info = IntervalInfo(point=162.0, half_width=12.0, ess=300.0)
    assert route(_claim("The model predicts 175.0 W."), [ev]) == "restatement"
    assert verify_claim_interval(_claim("The model predicts 175.0 W."), [ev], info).verdict != "SUPPORTED"  # misreport
    assert verify_claim_interval(_claim("The model predicts 162.0 W."), [ev], info).verdict == "SUPPORTED"
    assert verify_claim_interval(_claim("The module will produce 170.4 W at noon."), [ev], info).verdict == NOT_REFUTED
    v = verify_claim_interval(_claim("The module will produce 190.0 W at noon."), [ev], info)
    assert v.verdict == REFUTED and v.level == pytest.approx(0.9) and v.interval == (150.0, 174.0)


def test_a7_on_low_ess_and_on_an_infinite_interval():
    ev = _evidence()
    low = verify_claim_interval(_claim("The module will produce 165.0 W."), [ev],
                                IntervalInfo(point=162.0, half_width=12.0, ess=4.0))
    assert low.verdict == A7 and low.a7_condition == "ess_below_threshold" and low.ess_threshold == 9.0
    inf = verify_claim_interval(_claim("The module will produce 500.0 W."), [ev],
                                IntervalInfo(point=162.0, half_width=math.inf, ess=50.0))
    assert inf.verdict == A7 and inf.a7_condition == "calibration_mass_below_threshold"
    none = verify_claim_interval(_claim("The module will produce 165.0 W."), [ev],
                                 IntervalInfo(point=162.0, half_width=12.0, ess=None))
    assert none.verdict == NOT_REFUTED and "context unavailable" in none.detail


def test_agent_interval_verifier_maps_verdicts_and_flags_a7():
    from src.verify.interval import verify_interval_all
    ev = _evidence()
    ev.raw["_interval"] = {"point": 162.0, "half_width": 12.0, "finite": True, "level": 0.9, "scheme": "knn:200",
                           "ess": 300.0, "ess_threshold": 9.0, "context_available": True}
    ok, bad, restate = verify_interval_all([_claim("The module will produce 170.0 W."),
                                            _claim("The module will produce 190.0 W."),
                                            _claim("The model predicts 162.0 W.")], [ev])
    assert (ok.verdict, ok.method, ok.strength) == ("SUPPORTED", "interval_not_refuted", "NOT_REFUTED")
    assert ok.nli["level"] == 0.9 and "cannot distinguish" in ok.detail          # the weaker verdict says so
    assert bad.strength == "REFUTED" and bad.method == "interval_refuted"
    assert bad.verdict == "UNSUPPORTED" and restate.method == "numeric_exact"
    ev.raw["_interval"]["ess"] = 3.0
    (a7,) = verify_interval_all([_claim("The module will produce 170.0 W.")], [ev])
    assert a7.method == "interval_a7" and a7.nli["ess"] == 3.0
    assert "300.0" not in ev.numbers() and "3.0" not in ev.numbers()     # verifier metadata is not citable


def test_confidence_uses_measured_coverage_and_keeps_the_old_value():
    from src.confidence import compute
    ev = _evidence()
    base = compute([ev], [])["components"]["prediction_reliability"]
    ev.raw["_interval"] = {"scheme": "knn:200", "coverage_cell": {"by": "hour", "cell": 12, "picp": 0.872, "n": 1606,
                                                                  "status": "scored"}}
    comp = compute([ev], [])["components"]
    assert comp["prediction_reliability"]["value"] == 0.872 and "hour 12" in comp["prediction_reliability"]["detail"]
    assert comp["prediction_reliability_old"]["value"] == base["value"] and not comp["prediction_reliability_old"]["applies"]
    ev.raw["_interval"]["coverage_cell"] = {"by": "hour", "cell": 6, "picp": None, "n": 4, "status": "insufficient (n = 4)"}
    assert not compute([ev], [])["components"]["prediction_reliability"]["applies"]


def test_typed_verification_keeps_its_own_verdict():
    from src.verify.verify import verify_claim
    v = verify_claim(_claim("The model predicts 162.0 W."), [_evidence()])
    assert v.verdict == "SUPPORTED" and v.strength == ""          # exact match earns the strong verdict


def test_confidence_component_is_labelled_by_construction_or_measured():
    from src.confidence import compute
    ev = _evidence()
    ev.raw["_interval"] = {"scheme": "split", "coverage_cell": {"by": "gt_regime", "cell": "600-900", "picp": 0.9003,
                                                                "n": 4000, "status": "scored", "basis": "by_construction"}}
    c = compute([ev], [])["components"]["prediction_reliability"]
    assert c["basis"] == "by_construction" and c["detail"].startswith("by construction:") and "not a measurement" in c["detail"]
    ev.raw["_interval"] = {"scheme": "knn:200", "coverage_cell": {"by": "hour", "cell": 12, "picp": 0.8898, "n": 1606,
                                                                  "status": "scored", "basis": "measured"}}
    c = compute([ev], [])["components"]["prediction_reliability"]
    assert c["basis"] == "measured" and c["detail"].startswith("measured:")
