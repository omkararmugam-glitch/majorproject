from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.research_ml import candidate, conditional, interval, split_days


def test_invalid_inputs():
    index = pd.date_range("2022-01-01", periods=90)
    for idx in [index[::-1], index[:30], index.insert(0, index[0])]:
        with pytest.raises(ValueError):
            split_days(idx)
    with pytest.raises(ValueError):
        candidate("unknown")
    assert interval(pd.Series(-3.0, index=index)) == [-3.0, -3.0]


def test_candidate_isolation_and_no_test_tuning(tmp_path: Path):
    t = pd.date_range("2024-01-01", periods=24 * 75, freq="h")
    irr = np.clip(850 * np.sin((t.hour - 6) * np.pi / 12), 0, None)
    d = pd.DataFrame(
        dict(
            irradiance=irr,
            module_temp=25 + irr / 40,
            ambient_temp=22.0,
            wind_speed=1.0,
            power=irr * 5,
        ),
        index=t,
    )

    def run(path):
        return conditional(
            d, 5000, -0.004, "hist_gradient_boosting", path, "synthetic", True
        )

    a = run(tmp_path / "first")
    d.loc[split_days(t)[1] :, "power"] *= 0.8
    b = run(tmp_path / "second")
    assert a["validation_ml_weight"] == b["validation_ml_weight"]
    assert a["metrics"] != b["metrics"]
    first = joblib.load(tmp_path / "first" / "candidate.joblib")
    second = joblib.load(tmp_path / "second" / "candidate.joblib")
    assert first["settings"] == second["settings"]
    assert type(first["settings"]["capacity_w"]) is float
    assert "timing" not in first["settings"] and "metrics" not in first["settings"]
    pred = pd.read_csv(tmp_path / "first" / "paired.csv", index_col=0)
    assert pred[pred.actual == 0].eq(0).all().all()
    assert pred.drop(columns="actual").max().max() <= 5000
    assert set(joblib.load(tmp_path / "first" / "candidate.joblib")["models"]) == {
        "ml",
        "residual",
    }
    with pytest.raises(FileExistsError):
        run(tmp_path / "first")
