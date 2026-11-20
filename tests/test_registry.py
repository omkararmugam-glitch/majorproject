"""Site-keyed model registry, legacy load paths and the per-site training guards."""
import dataclasses

import joblib
import pytest

from src.config import CFG


@pytest.fixture()
def tmp_registry(tmp_path, monkeypatch):
    """Point the registry at an empty temporary models directory."""
    import src.registry as R
    monkeypatch.setattr(R, "CFG", dataclasses.replace(CFG, MODELS_DIR=tmp_path / "models"))
    monkeypatch.setattr(R, "RESULTS_ROOT", tmp_path / "results")
    return R


def bundled_time_col() -> str:
    from src.ingest import bundled_mapping
    return bundled_mapping().source("timestamp")


def test_2010_site_is_registered_and_existing_load_paths_work():
    from src.models import load_model
    from src.registry import list_sites, site_metadata
    assert list_sites()[0] == CFG.DEFAULT_SITE_ID
    m = site_metadata()
    assert (m["latitude"], m["longitude"], m["tilt"]) == (CFG.SITE_LATITUDE_DEG, CFG.SITE_LONGITUDE_DEG,
                                                          CFG.ARRAY_TILT_DEG)
    assert m["rated_capacity_w"] == CFG.RATED_CAPACITY_W and m["rated_capacity_assumed"]
    for name in ("conditional_env", "conditional_env_time"):           # pre-registry call signature
        _, meta = load_model(name)
        assert meta["feature_ranges"] and meta["validation_mae_by_regime"]


def test_save_load_roundtrip_is_site_keyed(tmp_registry):
    from src.models import load_model, save_model
    tmp_registry.register_site("plant_a", {"latitude": 20.0, "longitude": 80.0, "tilt": 20.0, "azimuth": 180.0,
                                           "rated_capacity_w": 5000.0})
    save_model({"w": 1}, {"model_name": "x", "feature_ranges": {}}, "conditional_env_time", site_id="plant_a")
    assert (tmp_registry.site_dir("plant_a") / "conditional_env_time.joblib").exists()
    model, meta = load_model("conditional_env_time", site_id="plant_a")
    assert model == {"w": 1} and meta["model_name"] == "x"
    assert tmp_registry.list_sites() == [CFG.DEFAULT_SITE_ID, "plant_a"]
    assert tmp_registry.match_site(20.05, 80.05, 21.0, 178.0) == "plant_a"
    assert tmp_registry.match_site(20.0, 80.0, 35.0, 180.0) is None             # tilt differs
    assert tmp_registry.match_site(25.0, 80.0, 20.0, 180.0) is None             # > SITE_MATCH_KM away


def test_legacy_flat_layout_still_loads(tmp_registry, monkeypatch):
    import src.models as M
    flat = tmp_registry.CFG.MODELS_DIR
    flat.mkdir(parents=True)
    joblib.dump({"legacy": True}, flat / "old_model.joblib")
    (flat / "old_model.json").write_text('{"model_name": "old"}', encoding="utf-8")
    monkeypatch.setattr(M, "CFG", tmp_registry.CFG)
    model, meta = M.load_model("old_model")
    assert model == {"legacy": True} and meta["model_name"] == "old"
    moved = tmp_registry.migrate_legacy()
    assert moved == ["old_model"] and not (flat / "old_model.joblib").exists()
    model, meta = M.load_model("old_model")
    assert model == {"legacy": True} and meta["site_id"] == CFG.DEFAULT_SITE_ID


def test_register_requires_site_specs(tmp_registry):
    with pytest.raises(ValueError, match="rated_capacity_w"):
        tmp_registry.register_site("p", {"latitude": 1, "longitude": 2, "tilt": 3, "azimuth": 180})


def test_minimum_volume_guard_refuses_and_says_why(raw_df, tmp_registry):
    from src.site_training import InsufficientHistory, train_site_models
    meta = {"latitude": 20.0, "longitude": 80.0, "tilt": 20.0, "azimuth": 180.0, "rated_capacity_w": 205.0}
    with pytest.raises(InsufficientHistory, match=str(CFG.MIN_TRAIN_DAYS)):
        train_site_models(raw_df[raw_df[bundled_time_col()] < "2010-01-08"], "tiny_plant", meta)
    assert not tmp_registry.site_dir("tiny_plant").exists()              # nothing registered on refusal
    with pytest.raises(ValueError):
        train_site_models(raw_df, CFG.DEFAULT_SITE_ID, meta)             # never overwrite the 2010 site


def test_sub_three_month_warning_cites_learning_curve():
    from src.site_training import volume_assessment
    v = volume_assessment(30)
    assert v["allowed"] and v["warning"] and str(CFG.WARN_TRAIN_DAYS) in v["warning"]
    if v["learning_curve"]:
        assert "learning curve" in v["warning"] and "physics" in v["warning"]
    assert volume_assessment(120)["warning"] is None
    assert not volume_assessment(CFG.MIN_TRAIN_DAYS - 1)["allowed"]
