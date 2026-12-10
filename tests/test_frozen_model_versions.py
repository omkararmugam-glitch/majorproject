"""Frozen-model safety: the installed libraries must be the ones the frozen models were saved with.

A scikit-learn pickle is not portable across scikit-learn versions: on Python 3.14 (scikit-learn 1.7.2) the frozen
hit_2010 models fail to load (docs/PYTHON_3_14_MIGRATION.md). These tests turn that into a clear failure that names
the versions, before any frozen result is computed. The record is artifacts/sites/FROZEN_MODEL_VERSIONS.json
(scripts/build/frozen_model_versions.py), read from the models' own pickles and sidecars; no model is changed.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import platform
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "artifacts" / "sites" / "FROZEN_MODEL_VERSIONS.json"
LIBS = ("numpy", "pandas", "xgboost", "lightgbm", "joblib")


def _record() -> dict:
    return json.loads(RECORD.read_text(encoding="utf-8"))


def _recorded(lib: str) -> dict[str, set[str]]:
    """{version: {model files}} for ``lib`` across the frozen models' sidecars (and, for sklearn, their pickles)."""
    out: dict[str, set[str]] = {}
    for name, m in _record()["models"].items():
        side = (m.get("sidecar_library_versions") or {}).get(lib)
        found = set(m.get("sklearn_in_pickle") or []) if lib == "sklearn" else set()
        for v in found | ({side} if side else set()):
            out.setdefault(v, set()).add(name)
    return out


def _installed(lib: str) -> str:
    return importlib.import_module(lib).__version__


def test_the_frozen_models_name_one_scikit_learn_version():
    rec = _recorded("sklearn")
    assert len(rec) == 1, f"the frozen models disagree on the scikit-learn they were saved with: {rec}"


def test_installed_scikit_learn_is_the_version_the_frozen_models_were_saved_with():
    want = next(iter(_recorded("sklearn")))
    got = _installed("sklearn")
    assert got == want, (
        f"installed scikit-learn {got}, but the frozen models in artifacts/sites/{_record()['site_id']}/ were saved "
        f"with scikit-learn {want} (artifacts/sites/FROZEN_MODEL_VERSIONS.json). A scikit-learn pickle may fail to "
        f"load or predict differently under another version, so the frozen results (hit_2010 model MAE 4.68 W) "
        f"cannot be trusted here. Install scikit-learn=={want} (requirements.lock); do not re-fit or re-save them.")


@pytest.mark.parametrize("lib", LIBS)
def test_installed_model_libraries_are_the_versions_in_the_frozen_sidecars(lib):
    rec = _recorded(lib)
    assert len(rec) == 1, f"the frozen sidecars disagree on {lib}: {rec}"
    want = next(iter(rec))
    got = _installed(lib)
    assert got == want, (f"installed {lib} {got}, but the frozen models' sidecars record {lib} {want}: install "
                         f"{lib}=={want} (requirements.lock) to reproduce the frozen results")


def test_python_minor_version_is_the_one_the_frozen_models_were_saved_with():
    rec = _recorded("python")
    assert len(rec) == 1, rec
    want = next(iter(rec))
    assert platform.python_version().rsplit(".", 1)[0] == want.rsplit(".", 1)[0], (
        f"Python {platform.python_version()}, but the frozen models were saved under Python {want}: 3.12 is the "
        "reference (.python-version); see docs/PYTHON_3_14_MIGRATION.md")


def test_the_record_describes_the_frozen_model_files_byte_for_byte():
    site = ROOT / "artifacts" / "sites" / _record()["site_id"]
    present = [n for n in _record()["models"] if (site / n).exists()]
    if not present:
        pytest.skip("the frozen .joblib files are not in this checkout (they are not tracked by git)")
    on_disk = sorted(p.name for p in site.glob("*.joblib"))
    assert on_disk == sorted(_record()["models"]), "a frozen model was added or removed since the record was written"
    for n in present:
        got = hashlib.sha256((site / n).read_bytes()).hexdigest()
        assert got == _record()["models"][n]["sha256"], f"{n} changed since FROZEN_MODEL_VERSIONS.json was written"


def test_the_version_failure_names_both_versions(monkeypatch):
    """The failure message is the point of these tests: simulate a different scikit-learn and read it."""
    import sklearn
    monkeypatch.setattr(sklearn, "__version__", "1.7.2")
    with pytest.raises(AssertionError) as e:
        test_installed_scikit_learn_is_the_version_the_frozen_models_were_saved_with()
    msg = str(e.value)
    assert "installed scikit-learn 1.7.2" in msg and "saved with scikit-learn 1.5.2" in msg
