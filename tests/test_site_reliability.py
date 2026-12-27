"""Site analysis regression checks using generated readings and a disposable archive."""
import sqlite3

import numpy as np
import pandas as pd
import pytest

from app.components import activity
from src import expectation as E, notable


def readings(n):
    return pd.DataFrame(dict(local=pd.date_range("2025-01-01", periods=n, freq="D"),
                             expected_w=100., actual_w=100. + np.arange(n) % 13, step_h=.5,
                             low_w=90., high_w=110., model_version="1.0.0", holdout=True))


def test_only_matched_observations_and_valid_intervals_count():
    data = readings(5)
    data.loc[1, "expected_w"] = np.nan
    data.loc[2, "actual_w"] = np.inf
    data.loc[3, "high_w"] = np.nan
    data.loc[4, "low_w"] = 120.
    row = E.aggregate("test", "week", rep=data)["rows"].iloc[0]
    assert row.rows == 3 and row.predicted_wh == 150 and row.actual_wh == 153.5
    assert row.scored == row.ho_scored == row.holdout_inside == 1
    assert row.below == 0
    assert "1 of 1" in notable._criteria(row, .1)[2]["detail"]


@pytest.mark.parametrize("size", [9, 10, 11, 53, 400])
def test_intervals_match_explicit_leave_one_out(size):
    result = E.aggregate("test", "day", rep=readings(size))["rows"]
    residual = result.residual_wh.abs().to_numpy()
    k = E.quantile_index(size - 1, .1)
    if k >= size:
        assert result.interval_low_wh.isna().all()
        return
    expected = [np.sort(np.delete(residual, i))[k - 1] for i in range(size)]
    np.testing.assert_allclose(result.interval_high_wh - result.predicted_wh, expected)
    np.testing.assert_allclose(result.predicted_wh - result.interval_low_wh, expected)


def archive_row(site, hour, lead):
    issue = pd.Timestamp("2025-01-01", tz="UTC") + pd.Timedelta(hours=hour)
    return activity.forecast_row(mode="live", site_id=site, issue_time=issue,
                                 target_time=issue + pd.Timedelta(hours=lead), model_name="test",
                                 site_state="VALIDATED", weather_tier="3", predicted_w=10.)


def test_archive_latest_is_per_site_and_horizon(tmp_path, monkeypatch):
    monkeypatch.setenv(activity.DB_ENV, str(tmp_path / "test.db"))
    rows = [archive_row("a", 0, 3), archive_row("a", 1, 1), archive_row("a", 1, 2), archive_row("b", 2, 1)]
    assert activity.append_forecasts(rows) == 4
    assert activity.append_forecasts(rows) == 0
    assert activity.forecasts("a", "live", latest=True).horizon_min.tolist() == [60, 120]
    assert len(activity.forecasts("a", "live", 180, latest=True)) == 1


def test_locked_database_is_never_replaced(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    monkeypatch.setenv(activity.DB_ENV, str(path))
    activity.append_forecasts([archive_row("a", 1, 1)])
    def locked(path):
        raise sqlite3.OperationalError("database is locked")
    with monkeypatch.context() as m:
        m.setattr(activity, "_open", locked)
        with pytest.raises(sqlite3.OperationalError), activity.connection():
            pytest.fail("opened locked archive")
    assert len(activity.forecasts("a", "live")) == 1
    assert not list(tmp_path.glob("*.corrupt-*"))


def test_hourly_chart_avoids_invented_intervals():
    from app.components.analysis import _series
    frame = readings(4)
    frame["local"] = pd.to_datetime(["2025-01-01 09:00", "2025-01-01 09:30",
                                     "2025-01-01 10:00", "2025-01-01 11:00"])
    frame.loc[2:, "step_h"] = 1.
    frame.loc[2, "high_w"] = np.nan
    frame["irradiance"], frame["module_temp"], frame["ceiling_wh"] = 500., 30., np.nan
    for key in ("expected", "actual", "low", "high"):
        frame[key + "_wh"] = frame[key + "_w"] * frame.step_h
    out = _series({}, frame, None, None, "hour")
    assert out.low.isna().tolist() == [True, True, False]
    assert out.high.isna().tolist() == [True, True, False]
    assert out.expected_wh.tolist() == [100., 100., 100.]


def test_custom_target_does_not_fetch_on_edit_or_show_old_result(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from src import registry, site_state, targets
    from app.components import live_sites

    calls = []
    monkeypatch.setattr(registry, "site_metadata", lambda sid: {"timezone": "Asia/Kolkata"})
    monkeypatch.setattr(registry, "replays_measured_record", lambda sid: False)
    monkeypatch.setattr(site_state, "site_state", lambda sid: "ACTIVE")
    monkeypatch.setattr(targets, "permitted_granularities", lambda *a: dict.fromkeys(
        ["sub_hourly", "hour", "day", "week", "month"]))
    monkeypatch.setattr(targets, "source_horizon", lambda *args: calls.append("weather"))
    monkeypatch.setattr(live_sites, "target_result", lambda result: calls.append("stale"))
    at = AppTest.from_string("from app.components.live_sites import target_control\ntarget_control('generated')",
                             default_timeout=60).run()
    assert not at.exception
    at.session_state["target_res_generated"] = {"old": True}
    at.session_state["target_mode_generated"] = "a date"
    at.run()
    assert not at.exception and at.date_input and not calls
    assert "target_res_generated" not in at.session_state
