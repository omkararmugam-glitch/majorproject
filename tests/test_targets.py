"""Section 8A: one resolver, the site's timezone, the granularity matrix, the source horizon, and the three refusals.
No network: the horizon and forecast weather are stubbed; the archive is temporary."""
import dataclasses
import shutil

import numpy as np
import pandas as pd
import pytest

from src.config import CFG

PUNE = {"name": "Pune", "latitude": 18.51957, "longitude": 73.85535, "elevation": 554.0, "timezone": "Asia/Kolkata",
        "country": "India", "country_code": "IN", "admin1": "Maharashtra", "id": 1259229}
HZ = {"first_date": "2026-09-27", "last_date": "2026-12-11", "last_hour_utc": "2026-12-11T23:00",
      "model": "best_match (default)"}


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    import src.registry as R
    import src.targets as T
    models = tmp_path / "models"
    shutil.copytree(CFG.MODELS_DIR / "hit_2010", models / "hit_2010",
                    ignore=shutil.ignore_patterns("*.joblib"))
    monkeypatch.setattr(R, "CFG", dataclasses.replace(CFG, MODELS_DIR=models))
    monkeypatch.setenv("SOLAR_ACTIVITY_DB", str(tmp_path / "activity.db"))
    monkeypatch.setattr(T, "source_horizon", lambda meta, refresh=False, today=None: HZ)


@pytest.fixture
def pune():
    from tests.site_calls import register_ingested
    return register_ingested("pune_t", PUNE["latitude"], PUNE["longitude"], PUNE["timezone"], 5.5, capacity_w=5000.0,
                             gamma=-0.0037)


def test_tomorrow_resolves_in_the_sites_timezone_not_the_servers(pune):
    from src.targets import resolve_target
    late_utc = pd.Timestamp("2026-11-27 20:30", tz="UTC")             # already 02:00 on the 28th in IST
    t = resolve_target("tomorrow", pune, now=late_utc)
    assert t.start_utc.startswith("2026-11-28 18:30") and "2026-11-29, 00:00–23:59 IST" in t.echo   # the IST day 29th
    early_utc = pd.Timestamp("2026-11-27 10:00", tz="UTC")
    assert "2026-11-28, 00:00–23:59 IST" in resolve_target("tomorrow", pune, now=early_utc).echo
    assert t.granularity == "day" and t.tier == "3"


def test_hit_2010_uses_its_fixed_ist_clock_and_the_record_is_tier_1():
    from src.targets import resolve_target
    t = resolve_target("2010-06-15 12:00", "hit_2010", now=pd.Timestamp("2026-11-27", tz="UTC"))
    assert t.tier == "1" and t.granularity == "hour" and t.start_utc.startswith("2010-06-15 06:30")
    assert "IST" in t.echo


def test_granularity_matrix_is_enforced(pune):
    from src.targets import TargetRefused, permitted_granularities, resolve_target
    m = permitted_granularities("UNVALIDATED", "3")
    assert m["hour"] is None and m["day"] is None and m["sub_hourly"] and m["week"] and m["month"]
    assert all(v is None for v in permitted_granularities("VALIDATED", "1").values())
    v3 = permitted_granularities("VALIDATED", "3")
    assert v3["sub_hourly"] and v3["week"] is None and v3["month"] is None          # the section 8A matrix
    now = pd.Timestamp("2026-11-27 06:00", tz="UTC")
    with pytest.raises(TargetRefused) as e:
        resolve_target("next hour", pune, now=now, granularity="sub_hourly")
    assert e.value.kind == "granularity" and "decorrelates" in e.value.reason
    with pytest.raises(TargetRefused, match="own residual history"):
        resolve_target("2026-11-28", pune, now=now, granularity="week")


def test_beyond_the_source_horizon_is_refused_with_the_furthest_date(pune):
    from src.targets import TargetRefused, resolve_target
    with pytest.raises(TargetRefused) as e:
        resolve_target("2026-12-25", pune, now=pd.Timestamp("2026-11-27 06:00", tz="UTC"))
    assert e.value.kind == "beyond_horizon" and e.value.detail["furthest_date"] == "2026-12-11"
    assert "refused, not extrapolated" in e.value.reason


def _stub_weather(monkeypatch, temp=28.0):
    from src.weather import client as W
    t = pd.date_range("2026-11-27T00:00Z", periods=72, freq="h")
    gti = np.where((t.hour >= 1) & (t.hour <= 12), 600.0, 0.0)
    stub = pd.DataFrame({"time_utc": t, "gti": gti, "temp_air": temp, "wind_speed": 2.0, "resolution_kind": "native hourly",
                         "grid_lat": 18.52, "grid_lon": 73.87, "grid_elevation_m": 617.0, "grid_distance_km": 1.5})
    for c in ("ghi", "dhi", "dni", "direct_horizontal", "terrestrial", "cloud_cover"):
        stub[c] = np.nan
    monkeypatch.setattr(W, "fetch", lambda *a, **k: stub.copy())


def test_a_day_ahead_answer_carries_no_error_figure_and_rides_the_caveat(pune, monkeypatch):
    from app.components.target_forecast import forecast_target
    _stub_weather(monkeypatch)
    r = forecast_target(pune, "tomorrow", now=pd.Timestamp("2026-11-27 06:00", tz="UTC"))
    assert r["unit"] == "Wh" and r["value"] > 0 and r["tier"] == "3"
    assert r["interval"] is None and r["expected_error"] is None and "never been measured" in r["interval_absent_reason"]
    assert "not a true daily" in r["caveat"] and r["echo"].startswith("tomorrow → 2026-11-28")
    assert r["provenance"]["grid_distance_km"] == 1.5


def test_a8_when_the_target_window_fails_cleaning(pune, monkeypatch):
    from app.components.target_forecast import forecast_target
    _stub_weather(monkeypatch, temp=95.0)                                  # out of range -> quarantined
    r = forecast_target(pune, "tomorrow", now=pd.Timestamp("2026-11-27 06:00", tz="UTC"))
    assert r["a8"]["code"] == "A8_INPUT_DATA_REJECTED" and r.get("value") is None


def test_a_daily_tier_1_target_gets_a_daily_calibrated_interval():
    from app.components import activity
    from app.components.target_forecast import forecast_target
    rng = np.random.default_rng(1)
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
    r = forecast_target("hit_2010", "2010-06-15", now=pd.Timestamp("2026-11-27", tz="UTC"))
    lo, hi = r["interval"]
    assert r["unit"] == "Wh" and lo < r["value"] < hi and (hi - lo) < 12 * 40 * 0.5      # not summed hourly bounds
    assert "leave-one-out" in r["interval_basis"] and "not a true daily" in r["caveat"]
    m95 = forecast_target("hit_2010", "2010-06-15", "month", alpha=0.05, now=pd.Timestamp("2026-11-27", tz="UTC"))
    assert m95["a7"]["code"] == "A7_NO_VALID_INTERVAL" and m95["interval"] is None


def test_the_agents_prediction_tool_uses_the_same_resolver(monkeypatch):
    import src.registry as R
    import src.targets as T
    monkeypatch.setattr(R, "CFG", CFG)                    # the real registry: this test runs the trained model
    from tests.site_calls import run_tool
    calls = []
    real = T.resolve_target
    monkeypatch.setattr(T, "resolve_target", lambda *a, **k: calls.append(a[0]) or real(*a, **k))
    r = run_tool({"tool": "predict_conditional",
                  "args": {"gt": 850, "temp_mid_avg": 55, "tamb": 40, "ws": 2.5, "timestamp": "2010-06-15 12:00"}})
    assert calls == ["2010-06-15 12:00"] and r.target["echo"].startswith("2010-06-15 12:00 → 2010-06-15 12:00 IST")
    from src.evidence import from_prediction
    assert from_prediction(r, 1, {"tool": "predict_conditional", "args": {}}).raw["_target"]["granularity"] == "instant"


def test_relative_timestamps_are_grounded_only_when_written_in_the_question():
    from src.agents.router import timestamp_in_question as g
    assert g("tomorrow 12:00", "What will it produce tomorrow at 12:00 with 800 W/m2?")
    assert not g("2026-11-28 12:00", "What will it produce tomorrow at 12:00?")     # no LLM date arithmetic
    assert not g("tomorrow 12:00", "What will it produce at 12:00?")
