import json
import zlib

import pandas as pd
import pytest

from app.components import activity
from app.components.verification import save_outlook
from src.weather import WeatherUnavailable, client


def test_provider_payload_preserved_and_units_checked(tmp_path, monkeypatch):
    monkeypatch.setenv(activity.DB_ENV, str(tmp_path / "isolated.sqlite"))
    data = dict(
        hourly={"time": ["2026-12-16T01:00"], "wind_speed_10m": [2.0]},
        hourly_units={"wind_speed_10m": "m/s"},
        latitude=25.0,
        longitude=74.0,
    )
    monkeypatch.setattr(client, "get_json", lambda *a: data)
    now = pd.Timestamp("2026-12-16T00:05Z")

    def sample():
        return client.fetch(
            "forecast",
            25,
            74,
            now.date(),
            now.date(),
            variables=("wind_speed_10m",),
            averaging="instant",
            issue_hour=now,
            capture=True,
        )

    wx = sample()
    frame = pd.DataFrame(
        dict(kWh=[0.3], weather=[True], source=["Weather"]), index=wx.time_utc
    )
    frame.attrs.update(wx.attrs)
    save_outlook("example", frame, "1", now)
    with activity.connection() as con:
        settings = json.loads(
            con.execute("SELECT settings FROM rolling_issues").fetchone()[0]
        )
        blob = con.execute(
            "SELECT compressed_json FROM rolling_weather WHERE sha256=?",
            (settings["weather"]["sha256"],),
        ).fetchone()[0]
        assert json.loads(zlib.decompress(blob)) == data
        assert settings["weather"]["provider_issued_utc"] is None
    data["hourly_units"]["wind_speed_10m"] = "km/h"
    with pytest.raises(WeatherUnavailable):
        sample()
