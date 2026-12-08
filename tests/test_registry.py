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
    return R


def bundled_time_col() -> str:
    from src.ingest import bundled_mapping
    return bundled_mapping().source("timestamp")


def test_the_frozen_evaluation_site_is_one_registered_site_among_others():
    from src.models import load_model
    from src.registry import NoSite, list_sites, site_metadata
    assert "hit_2010" in list_sites() and list_sites() == sorted(list_sites())      # no site is first by rule
    with pytest.raises(NoSite):
        site_metadata(None)
    m = site_metadata("hit_2010")
    assert m["rated_capacity_w"] == 205.0 and m["rated_capacity_assumed"]
    for name in ("conditional_env", "conditional_env_time"):
        _, meta = load_model(name, "hit_2010")
        assert meta["feature_ranges"] and meta["validation_mae_by_regime"]


def test_save_load_roundtrip_is_site_keyed(tmp_registry):
    from src.models import load_model, save_model
    tmp_registry.register_site("plant_a", {"name": "Plant A", "latitude": 20.0, "longitude": 80.0, "tilt": 20.0,
                                           "azimuth": 180.0, "rated_capacity_w": 5000.0})
    save_model({"w": 1}, {"model_name": "x", "feature_ranges": {}}, "conditional_env_time", site_id="plant_a")
    assert (tmp_registry.site_dir("plant_a") / "conditional_env_time.joblib").exists()
    model, meta = load_model("conditional_env_time", site_id="plant_a")
    assert model == {"w": 1} and meta["model_name"] == "x"
    assert tmp_registry.list_sites() == ["plant_a"]                          # nothing is listed that was not registered
    assert tmp_registry.match_site(20.05, 80.05, 21.0, 178.0) == "plant_a"
    assert tmp_registry.match_site(20.0, 80.0, 35.0, 180.0) is None             # tilt differs
    assert tmp_registry.match_site(25.0, 80.0, 20.0, 180.0) is None             # > SITE_MATCH_KM away


def test_models_are_never_searched_outside_their_own_site(tmp_registry, monkeypatch):
    """The pre-registry flat layout is gone: a model is loaded from artifacts/sites/<site_id>/ or not at all."""
    import src.models as M
    flat = tmp_registry.CFG.MODELS_DIR
    flat.mkdir(parents=True)
    joblib.dump({"legacy": True}, flat / "old_model.joblib")
    (flat / "old_model.json").write_text('{"model_name": "old"}', encoding="utf-8")
    tmp_registry.register_site("plant_b", {"name": "Plant B"})
    with pytest.raises(FileNotFoundError):
        M.load_model("old_model", "plant_b")


def test_register_requires_a_name_but_never_borrows_a_location(tmp_registry):
    with pytest.raises(ValueError, match="name"):
        tmp_registry.register_site("p", {"latitude": 1, "longitude": 2, "tilt": 3, "azimuth": 180})
    tmp_registry.register_site("q", {"name": "q"})                      # a site whose location is not established
    assert tmp_registry.site_metadata("q").get("latitude") is None


def test_no_fixed_minimum_refuses_a_short_record(raw_df, tmp_registry):
    """One week used to be refused at Clean (14 days, CONFIG). The minimum is now derived from alpha at training: a
    week of 10-minute data holds far more than (1 - alpha) / alpha clean rows per irradiance regime."""
    from src.ingestion.graph import run
    from src.site_training import train_site_models, volume_assessment
    st = run(raw_df[raw_df[bundled_time_col()] < "2010-01-08"], "one week")
    assert st["result"]["status"] == "ok" and st["result"]["refusal"] is None
    row = next(d for d in st["result"]["defects"] if d["defect"] == "Too few rows to train")
    assert row["action"] == "none found" and "(1 - alpha) / alpha" in row["detail"]
    v = volume_assessment(st["clean"])
    assert v["allowed"] and v["needs"] == 9 and v["best_n"] >= 9
    with pytest.raises(ValueError):
        train_site_models(raw_df, CFG.FROZEN_EVALUATION_SITE_ID, {})     # the frozen evaluation's site is never retrained


def _record(days: int):
    import pandas as pd
    t = pd.date_range("2020-06-01", periods=days, freq="D").repeat(4) + pd.to_timedelta([9, 11, 13, 15] * days, "h")
    return pd.DataFrame({CFG.TIME_COL: t, "irradiance": 450.0, "power": 100.0, "is_trainable": True})


def test_sub_three_month_warning_quotes_no_other_sites_curve():
    from src.site_training import volume_assessment
    v = volume_assessment(_record(30))
    assert v["allowed"] and v["warning"] and str(CFG.WARN_TRAIN_DAYS) in v["warning"]
    assert v["learning_curve"] is None and "physics chain" in v["warning"]
    assert volume_assessment(_record(120))["warning"] is None
    short = volume_assessment(_record(1))                                # one day: no held-out day and no fold
    assert not short["allowed"] and "physics chain" in short["refusal"]
