"""Offline checks for the solar dashboard and its report handoff."""
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from app.components import failure, forecast_view, pipeline
from src import registry, tomorrow
from tests.test_tomorrow import NOW, site  # noqa: F401


def test_partial_energy_and_missing_daylight():
    frame = pd.DataFrame({"timestamp": pd.date_range("2026-12-15", periods=3, freq="15min"),
                          "predicted_power_w": [0, 2000, None], "status": ["night", "ok", "missing"]})
    frame.attrs["step_minutes"] = 15
    summary = forecast_view.totals(frame)
    assert summary["energy"] == 0.5 and summary["peak"] == 2 and summary["missing"] == 1
    frame.loc[1, "predicted_power_w"] = None
    assert forecast_view.totals(frame) is None


def test_overview_dates_and_report_revision(site, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("SOLAR_ACTIVITY_DB", str(tmp_path / "activity.db"))
    monkeypatch.setattr(pipeline, "visible_sites", lambda: ["generated"])
    monkeypatch.setattr(registry, "site_dir", lambda sid: tmp_path)
    monkeypatch.setattr(forecast_view, "forecast_inputs", lambda sid: (
        registry.site_metadata(sid), NOW.date(), "test", forecast_view.model_revision(sid)))
    run = tomorrow.forecast_day
    monkeypatch.setattr(tomorrow, "forecast_day", lambda sid, day: run(sid, day=day, now=NOW))
    forecast_view._forecast.clear()
    main = Path(__file__).resolve().parents[1] / "app" / "main.py"
    at = AppTest.from_file(str(main), default_timeout=45).run()
    assert at.title[0].value == "Solar overview" and not site["calls"]
    at.selectbox(key="gm_choose").select("generated").run()
    assert not at.exception and not at.session_state[failure.FAILURES]
    key = "gm_export@generated"
    assert at.session_state[key][1].attrs["day"] == "2026-12-15"
    next(b for b in at.selectbox if b.label == "Forecast date").select_index(1).run()
    assert at.session_state[key][1].attrs["day"] == "2026-12-16"
    from app.components import verification
    log = verification.history("generated", NOW)
    assert set(log["product"]) == {"Day ahead", "2 days ahead"}
    assert len(log[log.unit == "W"]) == 48
    at.switch_page("app_pages/reports.py").run()
    assert any("2026-12-16" in c.value for c in at.caption)
    at.switch_page("app_pages/forecast.py").run()
    assert not at.exception and not at.session_state[failure.FAILURES]
    assert [t.label for t in at.tabs] == ["Forecast", "Replay", "Month"]
    assert len(at.metric) == 3
    assert not any(b.label.startswith("Estimate weather") for b in at.button)
    for detail in ("Table", "Weather", "Chart"):
        at.session_state["fc_detail_generated"] = detail
        at.run()
        assert not at.exception and not at.session_state[failure.FAILURES]
        assert any(b.label.startswith("Estimate weather") for b in at.button) == (detail == "Weather")
    at.switch_page("app_pages/reports.py").run()
    assert any("2026-12-15" in c.value for c in at.caption)
    inputs = forecast_view.forecast_inputs
    monkeypatch.setattr(forecast_view, "forecast_inputs", lambda sid: (
        registry.site_metadata(sid), pd.Timestamp("2026-12-15").date(), "test", forecast_view.model_revision(sid)))
    at.run()
    assert not at.exception and not any("2026-12-15" in c.value for c in at.caption)
    monkeypatch.setattr(forecast_view, "forecast_inputs", inputs)
    (tmp_path / "site.json").write_text("{}")
    at.run()
    assert not at.exception and not at.session_state[failure.FAILURES]
    assert not any("2026-12-15" in c.value for c in at.caption)
    forecast_view._forecast.clear()
