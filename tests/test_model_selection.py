"""Selection must stay cheap for metadata readers and agree with inference."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from src import model_selection as selection


def test_site_metadata_does_not_import_training_stack():
    code = """
import sys
from api.routes.sites import _site
site = _site("hit_2010")
assert site["forecast_horizons_minutes"] == [10, 30, 60]
assert "src.models" not in sys.modules and "src.predict" not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        timeout=60,
    )


def test_decisions_use_only_complete_paired_folds(tmp_path, monkeypatch):
    from src import predict

    assert predict.forecast_model is selection.forecast_model
    monkeypatch.setattr(selection, "site_dir", lambda sid: tmp_path / sid)
    for site in ("a", "b"):
        (tmp_path / site).mkdir()

    def write(site, name, values):
        (tmp_path / site / (name + ".json")).write_text(
            json.dumps(
                {
                    "cv_mae_mean": sum(values) / len(values),
                    "cv_fold_mae": values,
                    "test_metrics": {"mae": 999 if name.endswith("_solar") else 0},
                }
            )
        )

    selection.forecast_model.cache_clear()
    try:
        with pytest.raises(FileNotFoundError):
            selection.forecast_model(30, "a")
        for site in ("a", "b"):
            write(site, "forecast_h30", [4, 4, 4])
        write("a", "forecast_h30_solar", [1, 2, 5])
        write("b", "forecast_h30_solar", [1, 2])
        assert predict.forecast_model(30, "a") == "forecast_h30_solar"
        assert selection.forecast_model(30, "b") == "forecast_h30"
        write("b", "forecast_h30_solar", [0, 5, 5])
        selection.forecast_model.cache_clear()
        assert selection.forecast_model(30, "b") == "forecast_h30"
    finally:
        selection.forecast_model.cache_clear()
