"""The 2010 HIT regression guard (scripts/cleaning/regression_guard.py): re-cleaning the raw record must reproduce the
recorded hashes, shape, quarantine counts and hit_2010's held-out MAEs exactly, and any difference must fail."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _guard():
    spec = importlib.util.spec_from_file_location("regression_guard", ROOT / "scripts/cleaning/regression_guard.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def guard():
    return _guard()


def test_recleaning_the_2010_record_matches_the_record(guard, capsys):
    assert guard.main() == 0, capsys.readouterr().out
    out = capsys.readouterr().out
    for name in ("file SHA-256", "content SHA-256", "quarantined: total", "hit_2010 model MAE (W)",
                 "hit_2010 PVWatts MAE (W)"):
        assert f"PASS  {name}" in out


def test_any_difference_fails_loudly(guard, monkeypatch, capsys):
    real = guard._json

    def tampered(rel):
        d = real(rel)
        if rel.endswith("audit.json"):
            d = json.loads(json.dumps(d))
            d["sources"]["measured_2010_record"]["quarantined_by_reason"]["ratio_high"] += 1
        return d

    monkeypatch.setattr(guard, "_json", tampered)
    assert guard.main() == 1
    cap = capsys.readouterr()
    assert "FAIL  quarantined: ratio_high" in cap.out and "REGRESSION" in cap.err
