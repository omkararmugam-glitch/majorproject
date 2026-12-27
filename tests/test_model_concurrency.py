from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import time

import pytest

from src import predict


@pytest.fixture(autouse=True)
def isolate():
    predict._model.cache_clear()
    yield
    predict._model.cache_clear()


def test_simultaneous_requests_deserialize_once_per_site(monkeypatch):
    barrier = Barrier(10)
    calls = []

    def load(name, site):
        calls.append((name, site))
        time.sleep(0.02)
        return object(), {"site": site}

    monkeypatch.setattr(predict, "load_model", load)

    def get(i):
        barrier.wait(timeout=10)
        return predict._model("a", str(i % 2))

    with ThreadPoolExecutor(10) as executor:
        rows = list(executor.map(get, range(10)))
    assert sorted(calls) == [("a", "0"), ("a", "1")]
    for i, (model, meta) in enumerate(rows):
        assert model is rows[i % 2][0] and meta["site"] == str(i % 2)
    assert rows[0][0] is not rows[1][0]
    predict._model.cache_clear()
    assert predict._model("a", "0")[0] is not rows[0][0]


def test_bad_load_never_becomes_a_cached_result(monkeypatch):
    def fail(*args):
        raise ValueError("invalid")

    monkeypatch.setattr(predict, "load_model", fail)
    with pytest.raises(ValueError):
        predict._model("b", "site")
    monkeypatch.setattr(predict, "load_model", lambda *args: (1, {}))
    assert predict._model("b", "site") == (1, {})


def test_external_publish_and_missing_files_invalidate_cached_predictions(tmp_path, monkeypatch):
    import joblib
    from src import registry

    monkeypatch.setattr(registry, "site_dir", lambda sid: tmp_path)
    model = tmp_path / "demo.joblib"
    sidecar = tmp_path / "demo.json"
    joblib.dump("initial", model)
    sidecar.write_text('{"version":"1"}')
    assert predict._model("demo", "x") == ("initial", {"version": "1"})
    replacement = tmp_path / "new.joblib"
    joblib.dump("replacement", replacement)
    replacement.replace(model)
    assert predict._model("demo", "x")[0] == "replacement"
    sidecar.write_text('{"version":"1.0.1"}')
    assert predict._model("demo", "x")[1]["version"] == "1.0.1"
    sidecar.unlink()
    with pytest.raises(FileNotFoundError):
        predict._model("demo", "x")


def test_changing_during_load_is_uncached_and_retryable(tmp_path, monkeypatch):
    from src import registry
    from api.routes.predict import call
    from fastapi import HTTPException

    monkeypatch.setattr(registry, "site_dir", lambda sid: tmp_path)
    sidecar = tmp_path / "demo.json"
    sidecar.write_text("{}")

    def race(*args):
        sidecar.write_text('{"version":"2"}')
        return "mixed", {}

    monkeypatch.setattr(predict, "load_model", race)
    with pytest.raises(HTTPException) as caught:
        call(predict._model, "demo", "x")
    assert caught.value.status_code == 503
    assert caught.value.headers["Retry-After"] == "2"
    assert predict._model.cache_info().currsize == 0
    monkeypatch.setattr(predict, "load_model", lambda *a: ("new", {"version": "2"}))
    assert predict._model("demo", "x")[0] == "new"


def test_startup_warms_physical_limits_and_never_reuses_site_inputs():
    from api.deps import warm_input_checks
    from src.physics import irradiance_bounds, sa_max

    sa_max.cache_clear()
    warm_input_checks()
    poa = irradiance_bounds("poa")
    ghi = irradiance_bounds("ghi")
    assert poa[1] < ghi[1]
    assert sa_max.cache_info().misses == 1
    assert sa_max.cache_info().hits >= 2


def test_startup_failure_is_visible_and_recovery_clears_it(monkeypatch):
    from api import deps
    from api.routes.system import health
    from src import registry
    from src.rag import retrieve

    monkeypatch.setattr(registry, "list_sites", lambda: [])
    monkeypatch.setattr(retrieve, "default_retriever", lambda: object())
    monkeypatch.setattr(deps, "STATE", {"models": {}, "errors": {}, "verifier": None})
    monkeypatch.setattr(deps, "src_version", lambda: "test")

    def fail():
        raise ValueError("test input check failure")

    monkeypatch.setattr(deps, "warm_input_checks", fail)
    deps.load_all(verifier=False)
    assert health()["status"] == "degraded"
    assert "input_checks" in health()["errors"]
    monkeypatch.setattr(deps, "warm_input_checks", lambda: None)
    deps.load_all(verifier=False)
    assert health()["status"] == "ok"
    assert "input_checks" not in health()["errors"]
