import sqlite3

import pandas as pd
import pytest

from app.components import activity
from gridmind_rag import data_agent
from gridmind_rag.tools import data as D


def test_saved_day_ahead_is_read_after_restart_without_mixing_versions(monkeypatch, tmp_path):
    monkeypatch.setattr(D, "_base_caveats", lambda ctx: [])
    path = tmp_path / "activity.db"
    monkeypatch.setenv(activity.DB_ENV, str(path))
    with sqlite3.connect(path) as con:
        con.execute("CREATE TABLE issued_values(site,product,unit,issued,target,value,status,version,source)")
        for issued, version, value in [("2026-12-18T10:00:00Z", "1.0.9", 100),
                                       ("2026-12-18T11:00:00Z", "1.0.9", 200),
                                       ("2026-12-18T11:00:00Z", "1.0.10", 300)]:
            con.executemany("INSERT INTO issued_values VALUES(?,?,?,?,?,?,?,?,?)", [
                ("co", "Day ahead", "W", issued, t.isoformat(), value, "predicted", version, "forecast weather")
                for t in pd.date_range("2026-12-19T07:00Z", periods=96, freq="15min")])
    for resolution in ("native", "hour", "day"):
        result = D._issued_day_forecast("co", {}, -7, None, None, resolution, 90)
        assert result["totals"]["n_steps"] == 96
        assert result["totals"]["predicted_energy_kwh"] == 7.2
        assert result["model_version"] == ["1.0.10"]
        assert result["rows_total"] == {"native": 96, "hour": 24, "day": 1}[resolution]
        assert result["interval_available"] is False
        assert "7.2 kWh" in data_agent.template_answer([result])
    assert D._issued_day_forecast("another_site", {}, -7, None, None, "native", 90) is None
    assert D._issued_day_forecast("co", {}, -7, "2040-01-01", None, "day", 90)["error"] == "no_data_in_period"
