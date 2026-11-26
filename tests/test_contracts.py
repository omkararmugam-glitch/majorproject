"""Contracts are frozen where specified and carry the agreed field names."""
import dataclasses

import pytest

from src.contracts import (HARD_OOD_REASONS, SOFT_OOD_REASONS, FeatureVector, OODReason, PredictionMode,
                           PredictionResult)


def test_prediction_result_is_frozen_with_agreed_fields():
    fv = FeatureVector(gt=500.0, temp_mid_avg=40.0, tamb=25.0, ws=1.0)
    r = PredictionResult(predicted_pmax=100.0, mode=PredictionMode.CONDITIONAL, horizon_minutes=0,
                         inputs=fv, model_name="m", model_version="0", in_domain=True,
                         ood_reasons=[OODReason.NONE], expected_mae=1.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.predicted_pmax = 0.0  # type: ignore[misc]
    names = {f.name for f in dataclasses.fields(PredictionResult)}
    names = names - {"cleaning", "target"}          # cleaning layer: the inputs' cleaning record, an appended optional field
    assert names == {"predicted_pmax", "mode", "horizon_minutes", "inputs", "model_name",
                     "model_version", "in_domain", "ood_reasons", "expected_mae",
                     "prediction_interval", "regime", "feature_contributions", "notes",
                     "expected_mae_extrapolated", "used_fallback", "fallback_reason", "in_sample", "measured_actual_available",
                     "observed_pmax", "weather_source"}


def test_ood_tiering_is_a_partition_of_real_reasons():
    assert not SOFT_OOD_REASONS & HARD_OOD_REASONS
    assert SOFT_OOD_REASONS | HARD_OOD_REASONS == set(OODReason) - {OODReason.NONE}
