import pandas as pd
import pytest

from src.solar_advisory import Plant, performance, screen, simulate


def test_physics_and_measurements():
    t = pd.date_range("2026-05-01", periods=24, freq="h", tz="Asia/Kolkata")
    wx = pd.DataFrame(
        dict(ghi=500, dni=500, dhi=100, temp_air=25, wind_speed=2), index=t
    )
    a = simulate(Plant(10, 25, 180, 0.1), wx, 25, 74)
    b = simulate(Plant(10, 25, 180, 0.2), wx, 25, 74)
    assert a.expected_kw.iloc[0] == 0 and a.expected_kw.sum() > b.expected_kw.sum() > 0
    a["actual_kw"] = a.expected_kw
    stats = performance(a, 10)
    assert stats["actual_kwh"] == stats["expected_kwh"] > 0
    with pytest.raises(ValueError):
        performance(a.drop(t[4]), 10)


def test_review_needs_prior_measurements():
    frame = pd.DataFrame({"actual_kw": [4.0] * 20 + [1.0], "expected_kw": [4.0] * 21})
    flags = screen(frame, 10, 10)
    assert (
        flags.iloc[:10].isna().all() and not flags.iloc[10:-1].any() and flags.iloc[-1]
    )
