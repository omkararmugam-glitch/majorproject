"""Only contemporaneous, matched, completed production is evidence."""

import pandas as pd
import pytest

from app.components.verification import compare_rolling

TARGET = pd.Timestamp("2026-12-15T11:30Z")
NOW = TARGET + pd.Timedelta(hours=1)


def row(mode, value, minutes=10, actual=500, version="1"):
    return dict(
        product="Rolling 24h " + mode,
        target=TARGET,
        unit="W",
        status="predicted",
        actual=actual,
        value=value,
        version=version,
        issued=TARGET - pd.Timedelta(minutes=minutes),
    )


def test_same_cycle_first_issue_and_lead_relative_to_half_hour_target():
    frame = pd.DataFrame(
        [
            row("local", 400, 50),
            row("weather", 525, 25),
            row("weather", 500, 5),
            row("local", 500, 4),
        ]
    )
    result = compare_rolling(frame, NOW)
    assert result.iloc[0]["Paired hours"] == 1
    assert result.iloc[0]["Weather skill (%)"] == 75
    assert compare_rolling(frame, NOW - pd.Timedelta(seconds=1)).empty


@pytest.mark.parametrize(
    "extra",
    [
        dict(issued=TARGET - pd.Timedelta(minutes=61)),
        dict(issued=TARGET - pd.Timedelta(minutes=0)),
        dict(issued=TARGET - pd.Timedelta(minutes=-2)),
        dict(version="2"),
        dict(actual=400),
        dict(actual=None),
        dict(value=float("inf")),
        dict(product="Rolling week weather"),
        dict(unit="kWh"),
        dict(status="refused"),
    ],
)
def test_never_pool_unmatched_or_invalid_forecasts(extra):
    frame = pd.DataFrame([row("local", 420), {**row("weather", 499), **extra}])
    assert compare_rolling(frame, NOW).empty


def test_perfect_reference_is_not_a_skill_percentage():
    data = pd.DataFrame([row("local", 500), row("weather", 480)])
    result = compare_rolling(data, NOW)
    assert pd.isna(result.iloc[0]["Weather skill (%)"])
    assert result.iloc[0]["Weather MAE (W)"] == 20


def test_saved_hour_is_only_measured_once_complete(monkeypatch, tmp_path):
    from app.components import activity, verification as v

    monkeypatch.setenv(activity.DB_ENV, str(tmp_path / "outlook.db"))
    for weather, energy in [(False, 0.4), (True, 0.525)]:
        table = pd.DataFrame(
            dict(kWh=[energy], weather=[weather], source=["test"]), index=[TARGET]
        )
        assert v.save_outlook("a", table, "1", TARGET - pd.Timedelta(minutes=15)) == 1
    meter = pd.DataFrame(dict(timestamp=[TARGET], power_w=[500.0]))
    early = NOW - pd.Timedelta(seconds=1)
    meta = {"timezone": "Asia/Kolkata"}
    assert v.attach("a", meter, meta, "test", early) == 0
    assert v.attach("a", meter, meta, "test", NOW) == 1
    assert v.history("a", early).actual.isna().all()
    assert compare_rolling(v.history("a", NOW), NOW).iloc[0]["Weather skill (%)"] == 75
    assert v.history("b", NOW).empty
