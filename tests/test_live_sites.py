"""Live sites: registration, the state machine, the HIT-model guard, the gates, the archive and its aggregates.
No network: geocoding results and forecast weather are stubs; the registry and the archive are temporary."""
import dataclasses
import shutil

import numpy as np
import pandas as pd
import pytest

from src.config import CFG

PUNE = {"name": "Pune", "latitude": 18.51957, "longitude": 73.85535, "elevation": 560.0, "timezone": "Asia/Kolkata",
        "country": "India", "country_code": "IN", "admin1": "Maharashtra", "id": 1259229}


@pytest.fixture
def registry(monkeypatch, tmp_path):
    import src.registry as R
    models = tmp_path / "models"
    shutil.copytree(CFG.MODELS_DIR / "hit_2010", models / "hit_2010",
                    ignore=shutil.ignore_patterns("*.joblib"))
    monkeypatch.setattr(R, "CFG", dataclasses.replace(CFG, MODELS_DIR=models))
    return R


@pytest.fixture(autouse=True)
def archive(monkeypatch, tmp_path):
    monkeypatch.setenv("SOLAR_ACTIVITY_DB", str(tmp_path / "activity.db"))


# --------------------------------------------------------------------------- registration and state
def test_capacity_is_required_and_every_default_is_flagged_assumed(registry):
    from src.site_state import UNVALIDATED, ArrayFields, register_live_site, site_state
    with pytest.raises(ValueError, match="required"):
        register_live_site(PUNE, ArrayFields(None))
    sid = register_live_site(PUNE, ArrayFields(5.0))
    m = registry.site_metadata(sid)
    assert m["latitude"] == PUNE["latitude"] and m["elevation_m"] == 560.0 and m["timezone"] == "Asia/Kolkata"
    assert m["utc_offset_hours"] == 5.5 and m["rated_capacity_w"] == 5000.0
    assert set(m["assumed"]) == {"tilt", "azimuth", "mounting", "losses", "technology"}
    assert m["tilt"] == pytest.approx(18.5) and m["azimuth"] == 180.0 and m["azimuth_openmeteo"] == 0.0
    assert m["temp_coefficient"] == -0.0037 and m["temp_coefficient"] != -0.0043      # never the HIT coefficient
    assert "Maharashtra" in m["label"] and "admin1" not in m                           # a state name is a label only
    assert site_state(sid) == UNVALIDATED
    entered = register_live_site(PUNE, ArrayFields(5.0, 20.0, 170.0, "roof_mounted", 0.10, "premium"), site_id="p2")
    assert registry.site_metadata(entered)["assumed"] == []


def test_transition_is_driven_by_the_sites_own_crossover_not_a_day_count(registry):
    from src.site_state import ACCUMULATING, UNVALIDATED, VALIDATED, ArrayFields, register_live_site, transition
    sid = register_live_site(PUNE, ArrayFields(5.0))
    assert transition(sid, measured_power_attached=False) == UNVALIDATED
    assert transition(sid, measured_power_attached=True) == ACCUMULATING
    assert transition(sid, measured_power_attached=True,
                      own_crossover={"trained_mae": 9.0, "physics_mae": 8.0, "n_days": 400}) == ACCUMULATING
    assert transition(sid, measured_power_attached=True,
                      own_crossover={"trained_mae": 7.0, "physics_mae": 8.0, "n_days": 40}) == VALIDATED
    assert registry.site_metadata(sid)["state_evidence"]["own_crossover"]["n_days"] == 40


def test_the_hit_model_cannot_run_on_another_site(registry):
    from src.site_state import ArrayFields, ModelSiteMismatch, assert_own_model, model_for_site, register_live_site
    sid = register_live_site({**PUNE, "latitude": 28.5, "longitude": 77.25}, ArrayFields(0.205, 33.0, 180.0))
    assert model_for_site(sid) == "pvwatts"                   # even at the hit_2010 coordinates and geometry
    with pytest.raises(ModelSiteMismatch):
        assert_own_model(sid, None)
    with pytest.raises(ModelSiteMismatch):
        assert_own_model(sid, "hit_2010")
    with pytest.raises(ModelSiteMismatch):
        assert_own_model("hit_2010", None)                    # an unnamed owner is refused: no default site
    assert_own_model("hit_2010", "hit_2010")                  # its own model


# --------------------------------------------------------------------------- gates
def test_tier_gate_unvalidated_site_asserts_no_calibrated_output():
    from src.site_state import UNVALIDATED, VALIDATED, permitted
    p = permitted(UNVALIDATED, "3", 60, remote=True)
    assert not (p.expected_error or p.interval or p.sizing_or_financial or p.fault_detection)
    assert p.point_value_label == "physics estimate, uncalibrated"
    assert any("fault or soiling" in r for r in p.refusals) and any("NOT quantified" in n for n in p.notes)
    v = permitted(VALIDATED, "1", 10, remote=False)
    assert v.expected_error and v.interval and v.horizon_allowed and v.fault_detection


def test_horizon_gate_refuses_subhourly_remote_with_decorrelation_but_not_tier_1():
    from src.site_state import UNVALIDATED, VALIDATED, decorrelation, permitted
    r = permitted(UNVALIDATED, "3", 30, remote=True)
    assert not r.horizon_allowed and "decorrelate" in r.refusals[-1] and "rho" in r.refusals[-1]
    assert permitted(VALIDATED, "1", 10, remote=False).horizon_allowed
    assert permitted(UNVALIDATED, "3", 60, remote=True).horizon_allowed
    assert decorrelation(2500, 3600) > 0.9 and decorrelation(2500, 60) < 0.2


def test_elevation_difference_is_a_flag():
    from src.site_state import elevation_flag
    assert elevation_flag(560, 1000) and "higher" in elevation_flag(560, 1000)
    assert elevation_flag(560, 600) is None


# --------------------------------------------------------------------------- archive and scheduler
def test_replay_is_idempotent_and_attaches_actuals():
    from app.components import activity, scheduler
    off = pd.Timedelta(hours=CFG.SITE_UTC_OFFSET_HOURS)
    start = (pd.Timestamp("2010-03-10 08:30") - off).tz_localize("UTC")
    end = (pd.Timestamp("2010-03-10 13:00") - off).tz_localize("UTC")
    a = scheduler.run(scheduler.ReplayClock(start, end), "hit_2010", "replay")
    b = scheduler.run(scheduler.ReplayClock(start, end), "hit_2010", "replay")
    assert a["inserted"] > 0 and b["inserted"] == 0 and b["issued"] == 0
    df = activity.forecasts("hit_2010", "replay")
    assert len(df) == a["inserted"] and df["actual_w"].notna().any()
    assert set(df["horizon_min"]) == set(CFG.FORECAST_HORIZONS)
    assert ((df["target_time_utc"] - df["issue_time_utc"]).dt.total_seconds() / 60 == df["horizon_min"]).all()
    assert activity.forecasts("hit_2010", "live").empty               # modes never mix


def test_forecast_rows_are_append_only():
    import sqlite3

    from app.components import activity
    r = activity.forecast_row(mode="replay", site_id="s", issue_time="2010-06-15 06:30", target_time="2010-06-15 07:30",
                              model_name="m", site_state="VALIDATED", weather_tier="1", predicted_w=150.0)
    with pytest.raises(ValueError, match="derived"):
        activity.forecast_row(mode="replay", site_id="s", issue_time="2010-06-15 06:30", target_time="2010-06-15 07:30",
                              model_name="m", site_state="VALIDATED", weather_tier="1", horizon_min=60)
    assert activity.append_forecasts([r]) == 1 and activity.append_forecasts([r]) == 0
    con = sqlite3.connect(activity.db_path(), isolation_level=None)      # autocommit: no lock held after an abort
    for sql in ("UPDATE forecasts SET predicted_w = 1", "DELETE FROM forecasts"):
        with pytest.raises(sqlite3.DatabaseError):
            con.execute(sql)
    assert activity.attach_forecast_actuals("replay", "s", {r["target_time_utc"]: 140.0}, "x") == 1
    with pytest.raises(sqlite3.DatabaseError):
        con.execute("UPDATE forecasts SET actual_w = 1")


def test_remote_live_refuses_subhourly_and_writes_no_interval(registry, monkeypatch):
    from app.components import activity, scheduler
    from src.site_state import ArrayFields, register_live_site
    from src.weather import client as W
    sid = register_live_site(PUNE, ArrayFields(5.0))
    now = pd.Timestamp("2026-11-26T03:10:00Z")
    t = pd.date_range("2026-11-26T00:00Z", periods=48, freq="h")
    stub = pd.DataFrame({"time_utc": t, "gti": np.where((t.hour >= 1) & (t.hour <= 11), 600.0, 0.0),
                         "temp_air": 28.0, "wind_speed": 2.0, "resolution_kind": "native hourly", "grid_lat": 18.5,
                         "grid_lon": 73.875, "grid_elevation_m": 1000.0, "grid_distance_km": 2.4})
    monkeypatch.setattr(W, "fetch", lambda *a, **k: stub)
    out = scheduler.run(type("C", (), {"now": lambda self: now})(), sid, "live", horizons=(30, 60))
    assert any(s.get("horizon_min") == 30 and "decorrelate" in s["reason"] for s in out["skip_examples"])
    df = activity.forecasts(sid, "live")
    assert len(df) and (df["horizon_min"] >= 60).all() and df["interval_low"].isna().all()
    assert (df["model_name"] == "pvwatts_live").all() and (df["weather_tier"] == "3").all()
    assert df["predicted_w"].max() < 5000 and df["site_state"].eq("UNVALIDATED").all()


# --------------------------------------------------------------------------- aggregates
def test_a7_arithmetic_for_aggregate_intervals():
    from app.components.aggregates import calibration_ok
    assert calibration_ok(11, 0.10) and not calibration_ok(11, 0.05)       # monthly: 90 % yes, 95 % A7
    assert calibration_ok(9, 0.10) and not calibration_ok(8, 0.10)
    assert calibration_ok(19, 0.05) and not calibration_ok(18, 0.05)


def test_aggregate_intervals_are_calibrated_per_granularity_not_summed(monkeypatch):
    from app.components import activity, aggregates
    rng = np.random.default_rng(0)
    rows = []
    for d in pd.date_range("2010-01-01 06:30", "2010-12-31 06:30", freq="D"):
        for h in range(12):
            t = d + pd.Timedelta(hours=h) - pd.Timedelta(hours=5.5)
            p = 100.0 + 10 * rng.normal()
            rows.append(activity.forecast_row(mode="replay", site_id="hit_2010", issue_time=t - pd.Timedelta(hours=1),
                                              target_time=t, model_name="m", site_state="VALIDATED", weather_tier="1",
                                              predicted_w=p, interval_low=p - 20, interval_high=p + 20))
    activity.append_forecasts(rows)
    activity.attach_forecast_actuals("replay", "hit_2010",
                                     {r["target_time_utc"]: r["predicted_w"] + 8 * rng.normal() for r in rows}, "stub")
    day = aggregates.aggregate("hit_2010", "replay", "day", 0.10)
    width = (day["rows"]["interval_high_wh"] - day["rows"]["interval_low_wh"]).median()
    assert width < 12 * 40 * 0.5                              # far narrower than summing twelve hourly bounds
    assert day["caveat"] and "not a true daily" in day["caveat"]
    month95 = aggregates.aggregate("hit_2010", "replay", "month", 0.05)
    assert month95["n_periods"] == 12 and month95["a7"]["code"] == "A7_NO_VALID_INTERVAL"
    assert month95["rows"]["interval_low_wh"].isna().all()
    assert aggregates.aggregate("hit_2010", "replay", "month", 0.10)["a7"] is None


def test_no_llm_or_agent_in_the_scheduler_and_no_evaluation_writes():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for f in ("app/components/scheduler.py", "app/components/aggregates.py", "src/site_state.py", "src/weather/client.py",
              "scripts/live_sites/replay.py"):
        text = (root / f).read_text(encoding="utf-8")
        assert "src.llm" not in text and "agents.graph" not in text and "src.agents" not in text, f
    assert "install()" in (root / "scripts/live_sites/replay.py").read_text(encoding="utf-8")   # evaluation write guard
    from app.components.demo_guard import is_protected
    from app.components.activity import db_path
    assert not is_protected(db_path())
