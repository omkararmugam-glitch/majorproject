"""My Sites must display an issued prediction, even when a site also supports replay."""
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from streamlit.testing.v1 import AppTest

from app.components import activity, failure, forecast_view, pipeline
from src import registry, tomorrow
from tests.test_tomorrow import NOW, site  # noqa: F401
from tests.test_future_live import remote  # noqa: F401


def test_sites_has_independent_rolling_windows(site, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("SOLAR_COORDINATE_SHARING", "never")
    monkeypatch.setenv(activity.DB_ENV, str(tmp_path / "activity.db"))
    monkeypatch.setattr(pipeline, "visible_sites", lambda: ["generated"])
    monkeypatch.setattr(registry, "site_dir", lambda sid: tmp_path)
    monkeypatch.setattr(registry, "replays_measured_record", lambda sid: True)
    monkeypatch.setattr(forecast_view, "forecast_inputs", lambda sid: (
        registry.site_metadata(sid), NOW.date(), "test", forecast_view.model_revision(sid)))
    run = tomorrow.forecast_day
    monkeypatch.setattr(tomorrow, "forecast_day", lambda sid, day: run(sid, day=day, now=NOW))
    forecast_view._forecast.clear()
    main = Path(__file__).resolve().parents[1] / "app" / "main.py"
    at = AppTest.from_file(str(main), default_timeout=90).run()
    at.selectbox(key="gm_choose").select("generated").run()
    calls = len(site["calls"])
    at.session_state["fc_mode@generated"] = "Replay"
    at.switch_page("app_pages/sites.py").run()
    assert not at.exception and not at.session_state[failure.FAILURES]
    assert at.tabs[0].label == "Predictions"
    at.checkbox(key="outlook_blend_generated").check().run()
    assert not at.exception and not at.session_state[failure.FAILURES]
    assert len(at.dataframe[-1].value) == 24
    at.checkbox(key="outlook_blend_generated").uncheck().run()
    for window, count in [("Hours", 24), ("Days", 7), ("Weeks", 4), ("Month", 30)]:
        at.session_state["outlook_window_generated"] = window
        at.run()
        assert not at.exception and not at.session_state[failure.FAILURES]
        assert len(at.metric) == 3
        assert len(at.dataframe[0].value) == count
        assert len(at.dataframe[-1].value) == {"Hours": 24, "Days": 168, "Weeks": 672, "Month": 720}[window]
        if window == "Weeks":
            assert len(at.dataframe[1].value) == 28
        assert at.session_state["fc_mode@generated"] == "Replay"
        assert len(site["calls"]) == calls
    forecast_view._forecast.clear()


def test_rolling_profile(site):
    from src.site_outlook import profile, first_hour, buckets, HOUR
    start = first_hour(NOW, "Asia/Kolkata")
    assert start.hour == 12 and start.minute == 0
    frame, last = profile(site["record"], registry.site_metadata("generated"), start)
    assert last < start and len(frame) == 720
    assert frame.index.min() > NOW and frame.index.max() == start + 719 * HOUR
    assert frame.kWh.max() > 0 and frame.loc[frame.index.hour == 0, "kWh"].eq(0).all()
    assert abs(buckets(frame, "Hours").kWh.sum() - buckets(frame, "Days").kWh.iloc[0]) < 1e-8
    assert abs(buckets(frame, "Days").kWh.sum() - buckets(frame, "Weeks").kWh.iloc[0]) < 1e-8
    assert abs(buckets(frame, "Month").kWh.sum() - frame.kWh.sum()) < 1e-8


def test_live_mode_never_replays_measured_history(remote, tmp_path, monkeypatch):  # noqa: F811
    scheduler, now, _, calls = remote
    monkeypatch.setenv("SOLAR_COORDINATE_SHARING", "never")
    monkeypatch.setenv(activity.DB_ENV, str(tmp_path / "activity.db"))
    monkeypatch.setattr(registry, "replays_measured_record", lambda sid: True)
    monkeypatch.setattr(scheduler, "_record", lambda *_: (_ for _ in ()).throw(AssertionError("replay")))
    result = scheduler.run(SimpleNamespace(now=lambda: now), "generated", "live", horizons=(60,))
    rows = activity.forecasts("generated", "live")
    assert result["issued"] == len(rows) == 22 and calls
    assert (rows.target_time_utc > now).all()
    assert rows.actual_w.isna().all()
    assert activity.forecasts("generated", "replay").empty



def test_custom_live_target_never_returns_a_replay(monkeypatch):
    from app.components import target_forecast
    from src import site_state, targets

    monkeypatch.setattr(registry, "site_metadata", lambda sid: {"site_id": sid})
    monkeypatch.setattr(site_state, "site_state", lambda sid: "VALIDATED")
    for tier, start in (("1", "2026-12-15T00:00Z"), ("3", "2026-12-01T00:00Z")):
        target = SimpleNamespace(tier=tier, start_utc=start, granularity="day", echo="test", to_dict=dict)
        monkeypatch.setattr(targets, "resolve_target", lambda *args, **kwargs: target)
        result = target_forecast.forecast_target("generated", "tomorrow", now=NOW, future_only=True)
        assert result["refused"]["kind"] == "not_future" and "value" not in result

def test_site_weather_overlay_and_rollover(site, monkeypatch):
    from app.components.site_outlook import _local, _weather
    from src import month_ahead
    from src.site_outlook import first_hour, HOUR, apply_weather

    start = first_hour(NOW, "Asia/Kolkata")
    assert first_hour(pd.Timestamp(NOW) + HOUR, "Asia/Kolkata") == start + HOUR
    model = SimpleNamespace(irradiance="ghi", power=lambda wx: wx.temp_air.to_numpy() * 100)
    monkeypatch.setattr(month_ahead, "energy_model", lambda *args: model)
    _weather.clear()
    _local.clear()
    local, _ = _local("generated", start, ())
    weather = _weather("generated", start, ())
    assert weather.weather.sum() == 168
    assert weather.kWh.iloc[:49].eq(1.8).all()
    assert weather.source.iloc[167] == "Weather blend"
    pd.testing.assert_frame_equal(local.iloc[168:], weather[local.columns].iloc[168:])
    assert weather.air_C.iloc[168:].isna().all()
    assert "cloud_cover" in site["calls"][-1]["variables"]
    assert not local.weather.any()
    utc = start.tz_convert("UTC").floor("h")
    partial = pd.DataFrame({"time_utc": [utc, utc + HOUR, utc + 3 * HOUR], "temp_air": [10, 20, 30]})
    apply_weather(local, model, partial)
    assert local.weather.sum() == 1 and local.kWh.iloc[0] == 1.5
    _weather.clear()
    _local.clear()


def test_outlook_archive_comparison_and_feedback(site, monkeypatch, tmp_path):
    from app.components import verification
    from app.components.site_outlook import _local
    from src.site_outlook import first_hour, HOUR

    monkeypatch.setenv(activity.DB_ENV, str(tmp_path / "outlook.db"))
    start = first_hour(NOW, "Asia/Kolkata")
    frame, _ = _local("generated", start, ("before",))
    assert verification.save_outlook("generated", frame, "v1", NOW) == 720
    assert verification.save_outlook("generated", frame, "v1", NOW) == 0
    now = start + 25*HOUR
    values = pd.DataFrame({"timestamp": frame.index[:24], "ac_power_w": frame.kWh.iloc[:24].to_numpy()*800})
    meta = registry.site_metadata("generated")
    assert verification.attach("generated", values, meta, "meter.csv", now=now) == 24
    history = verification.history("generated", now)
    assert history.actual.notna().sum() == 24
    metrics, _ = verification.evaluate(history, meta, now)
    assert any(row["Matched"] and row["MAE"] > 0 for row in metrics)
    updated, last = _local("generated", start+26*HOUR, ("after",))
    assert last == values.timestamp.iloc[-1]
    assert updated.kWh.sum() < frame.kWh.sum()
    assert history.iloc[0].value == frame.kWh.iloc[0] * 1000


def test_outlook_climate_and_pdf(site):
    from src.site_outlook import seasonal, profile, first_hour
    from reports.outlook import prediction_pdf

    start = first_hour(NOW, "Asia/Kolkata")
    frame, _ = profile(site["record"], registry.site_metadata("generated"), start)
    tail = frame.iloc[168:].copy()
    climate = pd.Series(30000., index=pd.date_range("2020-01-01", "2024-12-31"))
    seasonal(tail, climate)
    assert tail.source.eq("Seasonal blend").all()
    assert (tail.low <= tail.kWh).all() and (tail.high >= tail.kWh).all()
    assert abs(tail.iloc[-24:].kWh.sum() - 30) < 1e-6
    assert prediction_pdf("generated", frame).startswith(b"%PDF")


def test_weather_screen_with_seasons_and_outage(site, monkeypatch, tmp_path):
    from app.components import site_outlook
    from src.month_ahead import EnergyModel
    from src import month_ahead
    from src.weather import WeatherUnavailable, client

    monkeypatch.setenv(activity.DB_ENV, str(tmp_path / "screen.db"))
    monkeypatch.setattr(site_outlook, "_allowed", lambda *args: True)
    monkeypatch.setattr(registry, "site_dir", lambda sid: tmp_path)
    def predict(x):
        assert (x.temp_delta == x.module_temp - x.ambient_temp).all()
        assert (x.gt_x_temp == x.irradiance * x.module_temp).all()
        return 8 * x.irradiance.to_numpy()
    predictor = SimpleNamespace(predict=predict)
    model = EnergyModel("generated", "gti", ["irradiance", "ambient_temp", "wind_speed",
                                               "module_temp", "temp_delta", "gt_x_temp"],
                        predictor, (0, 10000), "1", 5.5, 26, 180)
    monkeypatch.setattr(month_ahead, "energy_model", lambda *args: model)
    monkeypatch.setattr(site_outlook, "_climate", lambda *args: pd.Series(
        30000., index=pd.date_range("2020-01-01", "2024-12-31")))
    fetch = client.fetch
    monkeypatch.setattr(client, "fetch", lambda *a, **kw: fetch(*a, **kw).assign(cloud_cover=45.))
    at = AppTest.from_string("from app.components.site_outlook import render\nrender('generated')",
                             default_timeout=40).run()
    assert not at.exception and at.metric[2].value == "24 / 24"
    assert at.dataframe[-1].value["Cloud %"].eq(45).all()
    at.checkbox(key="outlook_history_generated").check()
    at.session_state["outlook_window_generated"] = "Month"
    at.run()
    assert not at.exception and at.metric[2].value == "168 / 720"
    assert at.dataframe[-1].value.Source.iloc[-1] == "Seasonal blend"
    def offline(*args):
        raise WeatherUnavailable("offline")
    monkeypatch.setattr(site_outlook, "_weather", offline)
    monkeypatch.setattr(site_outlook, "_climate", offline)
    at.run()
    assert not at.exception and at.metric[2].value == "0 / 720"
    assert len(at.dataframe[-1].value) == 720
