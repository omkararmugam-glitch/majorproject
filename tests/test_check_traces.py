"""The grading gate: an infrastructure failure never passes as an abstention."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
JOB = ("test", "proposed", "X")


@pytest.fixture()
def ct():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("check_traces", ROOT / "scripts" / "check_traces.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _write(ct, root, outcome, errors):
    p = ct.run_phase7.trace_path(root, *JOB)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"result": {"outcome": outcome, "graph": {"tool_errors": errors}}}), encoding="utf-8")


@pytest.mark.parametrize("outcome", ["abstained", "answered", "partial"])
@pytest.mark.parametrize("error", [
    "prediction: ImportError: DLL load failed while importing _regex: An Application Control policy has blocked this file.",
    "prediction: OSError: [WinError 4551] An Application Control policy has blocked this file",
    "data_query: KeyError: 'is_trainable'",
    "prediction: RuntimeError: never seen before",
])
def test_infrastructure_and_unknown_errors_block_grading_whatever_the_outcome(ct, tmp_path, outcome, error):
    _write(ct, tmp_path, outcome, [error])
    assert not ct.inspect(tmp_path, [JOB])["safe_to_grade"]


@pytest.mark.parametrize("error", [
    "prediction: ungrounded arguments: ['prediction: conditional prediction without a grounded irradiance']",
    "prediction: ValueError: the model needs input(s) for ['ambient_temp'], which were not supplied",
    "data_query: QueryError: operation 'ratio' not allowed",
    "data_query: KeyError: 'lo'",
])
def test_known_capability_errors_are_system_behaviour(ct, tmp_path, error):
    _write(ct, tmp_path, "abstained", [error])
    r = ct.inspect(tmp_path, [JOB])
    assert r["safe_to_grade"] and len(r["capability"]) == 1


def test_missing_traces_and_error_results_block_grading(ct, tmp_path):
    assert not ct.inspect(tmp_path, [JOB])["safe_to_grade"]
    _write(ct, tmp_path, "error", [])
    assert not ct.inspect(tmp_path, [JOB])["safe_to_grade"]
