"""Forward-only verification. Generated measurements, isolated database, no network."""
import sqlite3

import numpy as np
import pandas as pd
import pytest

from app.components import activity, verification as v

META = {"timezone": "Asia/Kolkata", "rated_capacity_w": 1000}
NOW = pd.Timestamp("2026-12-15T12:00Z")


@pytest.fixture(autouse=True)
def archive(tmp_path, monkeypatch):
    monkeypatch.setenv(activity.DB_ENV, str(tmp_path / "db.sqlite"))


def day(site="a", age=1):
    start = NOW.tz_convert("Asia/Kolkata").normalize() - pd.Timedelta(days=age)
    f = pd.DataFrame({"timestamp": pd.date_range(start, periods=24, freq="h"), "predicted_power_w": 100.,
                      "status": "predicted", "weather_source": "fixture"})
    f.loc[0, ["predicted_power_w", "status"]] = [0, "night"]
    f.attrs.update(issued_utc=str(start - pd.Timedelta(hours=1)), day=str(start.date()), mode="Forecast",
                   site_id=site, step_minutes=60)
    return f


def test_no_leakage_dedup_metrics_and_immutable_measurements():
    f = day()
    assert v.save_day("a", f, "1") == 25
    assert v.save_day("a", f, "1") == 0
    assert v.save_day("b", f, "1") == 0
    f.attrs["issued_utc"] = str(f.timestamp.iloc[0] - pd.Timedelta(minutes=10))
    f["predicted_power_w"] = 800.
    v.save_day("a", f, "1")
    df = pd.DataFrame({"timestamp": ["2026-12-14 00:00","2026-12-14 01:00","2026-12-14 02:00","2026-12-14 03:00"],
                       "power_kw": [0.,.08,.11,.4],"site_id": ["a","a","a","b"]})
    assert v.attach("a", df, META, "test", NOW) == 3
    assert v.attach("a", df, META, "test", NOW) == 0
    scores, alerts = v.evaluate(v.history("a", NOW), META, NOW)
    w = [s for s in scores if s["Unit"] == "W"]
    assert [s["Days"] for s in w] == [7,30,90] and not alerts
    assert w[0]["Matched"] == 2 and w[0]["Due"] == 23
    assert w[0]["MAE"] == 15 and w[0]["Bias"] == 5 and w[0]["nMAE (%)"] == 1.5
    assert w[0]["RMSE"] == pytest.approx(np.sqrt(250))
    with pytest.raises(ValueError, match="different measurement"):
        v.attach("a", df.assign(power_kw=.2), META, "test", NOW)
    with pytest.raises(sqlite3.IntegrityError), activity.connection() as con:
        con.execute("DELETE FROM issued_values")


def test_future_replay_and_complete_day_energy():
    f = day(age=-1)
    v.save_day("a", f, "1")
    assert v.attach("a", pd.DataFrame({"timestamp":f.timestamp, "power_w":10}), META,"m",NOW) == 0
    f.attrs["mode"] = "Replay"
    assert v.save_day("a",f,"1") == 0
    f = day()
    v.save_day("a",f,"1")
    d = pd.DataFrame({"timestamp":["2026-12-13T18:30:00Z"],"energy_kwh":[2.]})
    assert v.attach("a", d, META,"m",NOW) == 1
    s = v.evaluate(v.history("a", NOW), META, NOW)[0]
    assert next(r for r in s if r["Unit"]=="kWh")["Bias"] == pytest.approx(.3)
    f = day(age=2)
    f.loc[9,"predicted_power_w"] = np.nan
    assert v.save_day("a",f,"1") == 24


def test_live_meter_matching_and_auto_sync(monkeypatch):
    from src import site_data
    t = NOW - pd.Timedelta(days=1)
    rows = [activity.forecast_row(mode=m, site_id="a", issue_time=t-pd.Timedelta(hours=1),
            target_time=t, model_name="model", site_state="VALIDATED", weather_tier="3", predicted_w=88,
            in_metrics=1) for m in ("live","replay")]
    activity.append_forecasts(rows)
    monkeypatch.setattr(site_data,"has_record",lambda s: True)
    monkeypatch.setattr(site_data,"load_site_clean",lambda s:pd.DataFrame({
        "timestamp":[t.tz_convert("Asia/Kolkata").tz_localize(None)],"power":[77.],"provenance":["MEASURED"]}))
    assert v.sync_record("a",META,v.history("a",NOW)) == 1
    assert activity.forecasts("a","live").actual_w.iloc[0] == 77.
    assert activity.forecasts("a","replay").actual_w.isna().all()


def test_review_signal_requires_sustained_history_same_version():
    for age in range(1,43):
        f = day(age=age)
        v.save_day("a", f, "1")
    a = v.history("a",NOW)
    a["actual"] = np.where(a.target >= NOW.normalize()-pd.Timedelta(days=14), 50.,99.)
    assert v.evaluate(a,META,NOW)[1]
    a.loc[a.target >= NOW.normalize()-pd.Timedelta(days=14),"version"]="2"
    assert not v.evaluate(a,META,NOW)[1]


def test_no_scoring_on_unreadable_or_conflicting_values():
    v.save_day("a",day(),"1")
    df = pd.DataFrame({"timestamp":["2026-12-14 01:00"]*2,"power_w":[40,50]})
    with pytest.raises(ValueError,match="Conflicting"):
        v.attach("a",df,META,"m",NOW)
    with pytest.raises(ValueError):
        v.attach("a",df.assign(power_w=-1),META,"m",NOW)
    assert v.history("a",NOW).actual.isna().all()


def test_energy_requires_complete_power_grid_and_direct_meter_wins():
    f = day()
    v.save_day("a", f, "1")
    data = pd.DataFrame({"timestamp": f.timestamp, "power_w": 150.})
    def energy():
        frame = v.history("a", NOW)
        return frame[frame.unit == "kWh"].iloc[0]
    v.attach("a", data.iloc[::2], META, "csv", NOW)
    assert pd.isna(energy().actual)
    v.attach("a", data.iloc[1::2], META, "csv", NOW)
    assert energy().actual == pytest.approx(3.6)
    meter = pd.DataFrame({"timestamp": [f.timestamp.iloc[0]], "energy_kwh": [3.55]})
    v.attach("a", meter, META, "meter", NOW)
    assert energy().actual == pytest.approx(3.55) and energy().actual_basis == "meter"


def test_month_and_target_skip_expired_and_fault_injection():
    f = day()
    issued = f.attrs["issued_utc"]
    result = {"days": pd.DataFrame({"day": [f.attrs["day"]], "p50_wh": [2200], "rung": ["forecast"]}),
              "issued_utc": issued}
    assert v.save_month("a", result, "1", "Asia/Kolkata") == 1
    target = {"target": {"start_utc":f.timestamp.iloc[1], "end_utc":f.timestamp.iloc[2]}, "unit":"W",
              "tier":"3", "value": 100., "granularity":"hour"}
    assert v.save_target("a",target,"1",NOW) == 0
    assert v.save_target("a",dict(target,fault_injected=True),"1",issued) == 0
    assert v.save_target("a",target,"1",issued) == 1
    assert set(v.history("a",NOW)["product"]) == {"Month P50","Target hour"}


def test_page_reruns_only_store_each_day_once_and_retry_failed_write(monkeypatch):
    import streamlit as st
    monkeypatch.setattr(st, "session_state", {})
    monkeypatch.setattr(st, "warning", lambda message: None)
    original, calls = v.save_day, []

    def tracked(*args):
        calls.append(args[1].attrs["day"])
        if len(calls) == 1:
            raise sqlite3.OperationalError("busy")
        return original(*args)

    monkeypatch.setattr(v, "save_day", tracked)
    for age in (1, 1, 1, 2):
        frame = day(age=age)
        frame.attrs["issued_version"] = "test"
        v.persist(v.save_day, "a", frame)
    assert len(calls) == 3
    assert len(v.history("a", NOW)) == 50


def test_template_accepts_both_offsets_of_repeated_hour():
    zone = "America/New_York"
    f = day().iloc[:2].copy()
    f["timestamp"] = pd.date_range("2026-11-01T05:00Z", periods=2, freq="h").tz_convert(zone)
    f.attrs.update(day="2026-11-01", issued_utc="2026-10-31T12:00Z")
    assert v.save_day("a", f, "1") == 2
    data = pd.DataFrame({"timestamp": f.timestamp.dt.strftime("%Y-%m-%dT%H:%M:%S%z"), "power_w": [0., 90.]})
    assert v.attach("a", data, {"timezone": zone}, "test", NOW) == 2


def test_site_report_refreshes_after_verification(monkeypatch, tmp_path):
    import reports
    from reports import _util, figures, render

    monkeypatch.setattr(_util, "site_dir", lambda site: tmp_path)
    monkeypatch.setattr(figures, "attach", lambda ctx: ctx)
    monkeypatch.setattr(render, "to_json", lambda ctx: str(ctx).encode())

    def matched(*args):
        with activity.connection() as con:
            return con.execute("SELECT count(*) FROM verified_readings").fetchone()[0]

    monkeypatch.setattr(reports, "build_context", matched)
    f = day()
    v.save_day("a", f, "1")
    args = ("sites", "a", None, {}, "json")
    assert reports.report_bytes(*args) == b"0"
    data = pd.DataFrame({"timestamp": f.timestamp, "power_w": 90.})
    assert v.attach("a", data, META, "test", NOW) == 24
    assert reports.report_bytes(*args) == b"24"
    key = reports.opts_key({"forecast": f})
    f.attrs["issued_version"] = "2"
    assert key != reports.opts_key({"forecast": f})
