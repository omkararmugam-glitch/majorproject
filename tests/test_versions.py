"""Version allocation (src.ingestion.train.allocate_version / version_slot) and the refusal / error split.

A path collision is never a refusal: the next free version is taken by scanning versions/, existing versions are never
touched, and a failure of any kind other than "the data cannot be used" is an ERROR that leaves the previous version
live."""
import dataclasses
import hashlib
import json

import pandas as pd
import pytest

from src.config import CFG
from tests.fixtures.synthetic import SITE_B, generate

C = SITE_B.columns


@pytest.fixture
def registry(tmp_path, monkeypatch):
    import src.registry as R
    from src.predict import _model
    monkeypatch.setattr(R, "CFG", dataclasses.replace(CFG, MODELS_DIR=tmp_path / "models"))
    _model.cache_clear()
    yield R
    _model.cache_clear()


def _hashes(d):
    return {p.relative_to(d).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.rglob("*"))
            if p.is_file()}


@pytest.fixture(scope="module")
def ingested():
    from src.ingestion.graph import run
    raw = generate(SITE_B)
    t = pd.to_datetime(raw[C["time"]])
    raw = raw.loc[t < t.min().normalize() + pd.Timedelta(days=25)].reset_index(drop=True)
    st = run(raw, "ver.csv")
    assert st["result"]["status"] == "ok"
    return st


# --------------------------------------------------------------------------- allocation
def test_allocation_scans_versions_and_takes_the_next_after_the_highest(registry):
    from src.ingestion.train import allocate_version, version_key, versions_present
    d = registry.site_dir("a")
    assert allocate_version("a") == CFG.MODEL_VERSION == "1.0.0"          # nothing yet: the first version
    (d / "versions" / "1.0.0" / "x.json").write_text("{}", encoding="utf-8")
    assert allocate_version("a") == "1.0.1"                                # 1.0.0 exists -> 1.0.1, never a collision
    (d / "versions" / "1.0.7").mkdir()
    assert allocate_version("a") == "1.0.8"                                # after the HIGHEST present, not the count
    assert versions_present("a") == ["1.0.0", "1.0.1", "1.0.7", "1.0.8"]
    assert (d / "versions" / "1.0.0" / "x.json").read_text(encoding="utf-8") == "{}"   # never touched
    assert version_key("1.0.0") < version_key("1.0.0+r1") < version_key("1.0.1") < version_key("1.0.10")


def test_the_record_and_live_version_count_so_a_number_is_never_reused(registry):
    from src.ingestion.train import allocate_version
    registry.register_site("b", {"name": "b", "model_version": "1.0.0+r1",
                                 "version_history": [{"version": "1.0.0"}]})
    (registry.site_dir("b") / "versions" / "1.0.0").mkdir(parents=True)
    # the stuck state found on disk: 1.0.0 archived, the record names 1.0.0+r1, the live models still say 1.0.0
    (registry.site_dir("b") / "conditional_env_time.json").write_text(json.dumps({"model_version": "1.0.0"}))
    assert allocate_version("b") == "1.0.1"


# --------------------------------------------------------------------------- the update that used to be blocked
def test_a_second_training_allocates_1_0_1_and_leaves_1_0_0_untouched(registry, ingested):
    from src.ingestion.train import train_and_register
    out = train_and_register(ingested, "v", name="v")
    d = registry.site_dir("v")
    assert out["model_version"] == "1.0.0" and (d / "versions" / "1.0.0" / "conditional_env.joblib").exists()
    before = _hashes(d / "versions" / "1.0.0")
    p0 = registry.site_metadata("v")
    assert p0["current_version"] == "1.0.0"
    out = train_and_register(ingested, "v", name="v", update=True, why="test")
    assert out["model_version"] == "1.0.1" and out["updated"]
    assert _hashes(d / "versions" / "1.0.0") == before                    # existing versions are never touched
    assert json.loads((d / "versions" / "1.0.1" / "conditional_env.json").read_text())["model_version"] == "1.0.1"
    assert _hashes(d / "versions" / "1.0.1")["conditional_env.joblib"] == _hashes(d)["conditional_env.joblib"]
    meta = registry.site_metadata("v")
    assert meta["current_version"] == meta["model_version"] == "1.0.1"   # points at the newest
    h = meta["version_history"][-1]
    assert h["version"] == "1.0.1" and h["before"]["model_version"] == "1.0.0"
    assert h["before"]["rated_capacity_w"] is not None and h["after"]["rated_capacity_w"] is not None
    assert h["after"]["stored_in"] == "versions/1.0.1/"
    assert train_and_register(ingested, "v", name="v", update=True, why="again")["model_version"] == "1.0.2"


def test_a_failed_training_is_an_error_and_leaves_the_previous_version_live(registry, ingested, monkeypatch):
    import src.site_training as ST
    from src.ingestion.train import Refused, allocate_version, train_and_register
    train_and_register(ingested, "f", name="f")
    d = registry.site_dir("f")
    live = _hashes(d)
    meta = (d / "site.json").read_text(encoding="utf-8")

    def boom(*a, **k):
        (d / "conditional_env.json").write_text("half-written")            # a partial write, then the failure
        raise PermissionError("[WinError 5] Access is denied")
    monkeypatch.setattr(ST, "train_site_models", boom)
    with pytest.raises(PermissionError) as e:
        train_and_register(ingested, "f", name="f", update=True)
    assert not isinstance(e.value, Refused)
    assert {k: v for k, v in _hashes(d).items() if not k.startswith("versions/")} == \
        {k: v for k, v in live.items() if not k.startswith("versions/")}  # nothing half-written is live
    assert (d / "site.json").read_text(encoding="utf-8") == meta
    marker = json.loads((d / "versions" / "1.0.1" / "ALLOCATION_FAILED.json").read_text())
    assert marker["error"].startswith("PermissionError") and "not a refusal" in marker["note"]
    assert allocate_version("f") == "1.0.2"                                # the failed number is not reused


def test_a_failed_first_training_leaves_no_site_behind(registry, ingested, monkeypatch):
    import src.site_training as ST
    from src.ingestion.train import train_and_register
    monkeypatch.setattr(ST, "train_site_models", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        train_and_register(ingested, "g", name="g")
    assert not registry.site_dir("g").exists()                             # a re-upload is a clean first ingestion


def test_a_code_error_in_training_is_not_recorded_as_cannot_train(registry, ingested, monkeypatch):
    """Only InsufficientHistory (the training signal is gone) falls to the physics chain with a refusal reason."""
    import src.site_training as ST
    from src.ingestion.train import train_and_register
    monkeypatch.setattr(ST, "train_site_models", lambda *a, **k: (_ for _ in ()).throw(ValueError("bug")))
    with pytest.raises(ValueError, match="bug"):
        train_and_register(ingested, "h", name="h")
    assert not registry.site_dir("h").exists()


# --------------------------------------------------------------------------- the surface
def test_an_already_exists_condition_surfaces_as_an_error_not_a_refusal(monkeypatch):
    from app.components import upload_chain as U
    import src.ingestion.train as T

    def exists(*a, **k):
        raise FileExistsError("artifacts/sites/x/versions/1.0.0 exists")
    monkeypatch.setattr(T, "train_and_register", exists)
    monkeypatch.setattr("src.ingestion.identity.derive_identity",
                        lambda *a, **k: {"site_id": "x", "name": "x", "existing": True})
    monkeypatch.setattr("src.ingestion.identity.dataset_identity", lambda *a, **k: "id")
    ok = {"status": "ok"}
    ds = {"name": "x.csv", "raw": pd.DataFrame({"a": [1]}), "raw_original": pd.DataFrame({"a": [1]}),
          "clean": pd.DataFrame({"a": [1]}), "ingest": {}, "mapping_confirmed": None, "file_sha256": "s",
          "steps": {s: ok for s in ("detect", "confirm", "clean", "check", "explore")}}
    U._train(ds, U.Live(None))
    assert ds["steps"]["train"]["status"] == "error"
    tone, title, lines = U.outcome(ds)
    assert tone == "error" and "Refused" not in title and "not a refusal" in title
    # explained (src.errors.explain, fix e): the stage first, then the exception, never a traceback
    assert lines[0].startswith("Internal error while running the Train step: FileExistsError")
    assert "Traceback" not in lines[0]
    assert U.current_state(ds)[0] == "6. Train: error (not a refusal)"


def test_a_refusal_stays_a_refusal(monkeypatch):
    from app.components import upload_chain as U
    import src.ingestion.train as T
    monkeypatch.setattr(T, "train_and_register",
                        lambda *a, **k: (_ for _ in ()).throw(T.Refused("No power or energy column (0): no column is recognisable as IRRADIANCE")))
    monkeypatch.setattr("src.ingestion.identity.derive_identity",
                        lambda *a, **k: {"site_id": "x", "name": "x"})
    monkeypatch.setattr("src.ingestion.identity.dataset_identity", lambda *a, **k: "id")
    ok = {"status": "ok"}
    ds = {"name": "x.csv", "raw": pd.DataFrame({"a": [1]}), "raw_original": pd.DataFrame({"a": [1]}),
          "clean": pd.DataFrame({"a": [1]}), "ingest": {}, "mapping_confirmed": None, "file_sha256": "s",
          "steps": {s: ok for s in ("detect", "confirm", "clean", "check", "explore")}}
    U._train(ds, U.Live(None))
    assert ds["steps"]["train"]["status"] == "failed" and U.outcome(ds)[0] == "refused"


def test_a_step_that_raises_is_an_error(monkeypatch):
    from app.components import upload_chain as U
    monkeypatch.setitem(U.RUNNERS, "clean", lambda ds: (_ for _ in ()).throw(KeyError("reasons")))
    ds = {"name": "x.csv", "raw": pd.DataFrame({"a": [1]}), "steps": {"detect": {"status": "ok"},
                                                                      "confirm": {"status": "ok"}}}
    U._advance(ds, 2, "clean", U.Live(None))
    assert ds["steps"]["clean"]["status"] == "error" and U.outcome(ds)[0] == "error"
