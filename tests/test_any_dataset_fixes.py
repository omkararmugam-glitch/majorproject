"""Fixes for the failures the conformance suite found (one section per failure)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import CFG
from src.schema import IRRADIANCE, POWER


def _sunny(start: str, days: int, lon: float, clock_offset_h: float, step_min: int = 5, night: bool = True,
           afternoon_cloud: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """A plant at ``lon`` logged on a clock at UTC``clock_offset_h`` (naive). Irradiance is a half-sine between
    sunrise and sunset around true solar noon; ``afternoon_cloud`` dims the afternoon by that fraction."""
    rng = np.random.default_rng(seed)
    t = pd.date_range(start, periods=days * 24 * 60 // step_min, freq=f"{step_min}min")
    import pvlib
    utc_h = ((t - t.normalize()).total_seconds() / 3600.0 - clock_offset_h) % 24
    eot_h = np.asarray(pvlib.solarposition.equation_of_time_spencer71(t.dayofyear.to_numpy()), float) / 60.0
    solar_h = (utc_h + lon / 15.0 + eot_h) % 24               # local (apparent) solar time
    g = np.clip(1000 * np.sin(np.pi * (solar_h - 6) / 12), 0, None)
    g = np.where(solar_h > 12, g * (1 - afternoon_cloud * rng.uniform(0.5, 1.0, len(t))), g)
    df = pd.DataFrame({CFG.TIME_COL: t, IRRADIANCE: g, POWER: 3.0 * g, "is_trainable": True})
    return df if night else df.loc[df[IRRADIANCE] >= CFG.NIGHT_IRRADIANCE_W].reset_index(drop=True)


# ---------------------------------------------------------------- (a) UTC-logging plants
def test_a_utc_clock_days_split_at_local_solar_midnight_and_the_guard_passes():
    from src.splits import assert_no_lag_overlap, day_of, holdout_days, solar_day_shift
    df = _sunny("2012-05-01", 40, lon=-105.1, clock_offset_h=0.0, night=False)   # Colorado, logged in UTC
    shift = solar_day_shift(df)
    assert shift == 7                                          # solar midnight ~07:00 UTC
    # every sunlit stretch lies inside one split day (no day boundary while the sun is up)
    d = day_of(df[CFG.TIME_COL], shift)
    assert (df[CFG.TIME_COL].diff().dt.total_seconds().fillna(0)[d.diff().dt.days.fillna(0) != 0] > 3600).all()
    dev, test = holdout_days(df)
    assert_no_lag_overlap(df, dev, test, 30)


def test_a_the_calendar_day_split_of_a_utc_clock_is_a_genuine_leak_and_still_caught():
    from src.splits import SplitLeakageError, assert_no_lag_overlap
    df = _sunny("2012-05-01", 40, lon=-105.1, clock_offset_h=0.0, night=False)
    day = df[CFG.TIME_COL].dt.normalize()                       # the old split: calendar (UTC) days
    test_days = day.drop_duplicates().iloc[::6]
    is_test = day.isin(test_days)
    with pytest.raises(SplitLeakageError):
        assert_no_lag_overlap(df, df.index[~is_test], df.index[is_test], 30)


def test_a_the_guard_stays_strict_for_a_row_level_split():
    from src.splits import SplitLeakageError, assert_no_lag_overlap
    df = _sunny("2012-05-01", 10, lon=-105.1, clock_offset_h=-7.0, night=False)
    with pytest.raises(SplitLeakageError):
        assert_no_lag_overlap(df, df.index[::2], df.index[1::2], 30)


def test_a_a_local_clock_keeps_the_calendar_day():
    from src.splits import solar_day_shift
    assert solar_day_shift(_sunny("2012-05-01", 10, lon=-105.1, clock_offset_h=-7.0)) == 0
    assert solar_day_shift(_sunny("2010-05-01", 10, lon=77.2, clock_offset_h=5.5)) == 0
    assert solar_day_shift(pd.DataFrame({CFG.TIME_COL: pd.date_range("2010", periods=3, freq="h")})) == 0


def test_a_clock_offset_is_read_from_the_sunrise_sunset_midpoint_not_the_cloud_biased_centroid():
    import pvlib
    from src.cleaning.repair import daily_centroid, daily_midpoint
    df = _sunny("2012-05-01", 30, lon=-105.1, clock_offset_h=0.0, step_min=1, afternoon_cloud=0.6)
    t, g = df[CFG.TIME_COL], df[IRRADIANCE]

    def off(c):
        eot = pvlib.solarposition.equation_of_time_spencer71(c.index.dayofyear.to_numpy())
        return float(np.median((c.to_numpy() - (12 + 105.1 / 15 - np.asarray(eot) / 60) + 12) % 24 - 12))
    # the synthetic sun ignores the equation of time, so compare the two estimators, not either with zero
    assert abs(off(daily_midpoint(t, g)) - off(daily_midpoint(*_clear()))) < 0.05
    assert abs(off(daily_centroid(t, g)) - off(daily_centroid(*_clear()))) > 0.2


def _clear():
    df = _sunny("2012-05-01", 30, lon=-105.1, clock_offset_h=0.0, step_min=1)
    return df[CFG.TIME_COL], df[IRRADIANCE]


# ---------------------------------------------------------------- (b) capacity on averaged (hourly) records
def _plant_minutes(cap_w=3000.0, gamma=-0.004, days=20, temp_gamma=None, seed=1):
    from src.schema import MODULE_TEMP, TIMESTAMP
    rng = np.random.default_rng(seed)
    t = pd.date_range("2012-05-01", periods=days * 1440, freq="1min")
    h = (t - t.normalize()).total_seconds() / 3600.0
    g = np.clip(1000 * np.sin(np.pi * (h - 6) / 12), 0, None) * rng.uniform(0.6, 1.0, len(t)) ** 2
    tm = 20 + 0.03 * g + rng.normal(0, 1.0, len(t))        # module temperature rises with irradiance (collinear)
    p = cap_w * g / 1000.0 * (1 + (temp_gamma if temp_gamma is not None else gamma) * (tm - 25))
    return pd.DataFrame({TIMESTAMP: t, IRRADIANCE: g, MODULE_TEMP: tm, POWER: p})


def test_b_the_ratio_of_sums_is_unchanged_by_averaging_where_a_peak_is_flattened():
    from src.ingestion.ladders import _stc_ratio
    from src.schema import MODULE_TEMP, TIMESTAMP
    m = _plant_minutes()
    hr = m.set_index(TIMESTAMP).resample("60min").mean().reset_index()
    top_m, top_h = m.loc[m[IRRADIANCE] >= 600], hr.loc[hr[IRRADIANCE] >= 600]
    r_m, r_h = _stc_ratio(top_m, MODULE_TEMP, -0.004), _stc_ratio(top_h, MODULE_TEMP, -0.004)
    assert abs(r_m - 3000) / 3000 < 0.01 and abs(r_h - 3000) / 3000 < 0.02
    assert hr[POWER].quantile(0.99) < 0.97 * m[POWER].quantile(0.99)       # the peak IS flattened


def test_b_a_non_physical_gamma_is_rejected_and_the_capacity_carries_its_range():
    from src.ingestion.ladders import capacity_and_gamma
    from src.schema import TIMESTAMP
    hr = _plant_minutes(temp_gamma=+0.01).set_index(TIMESTAMP).resample("60min").mean().reset_index()
    cap, gam = capacity_and_gamma(pd.DataFrame({"x": [1]}), hr)
    assert cap.rung == "STC ratio of sums, gamma assumed" and gam.value is None
    assert any("not physical" in x for x in cap.tried) and any("outside the physical range" in x for x in gam.tried)
    assert cap.ci and cap.ci[0] <= cap.value <= cap.ci[1]
    assert cap.extra["rejected_fit"]["gamma"] > 0


def test_b_a_physical_fit_keeps_the_stc_extrapolation():
    from src.ingestion.ladders import capacity_and_gamma
    from src.schema import TIMESTAMP
    hr = _plant_minutes().set_index(TIMESTAMP).resample("60min").mean().reset_index()
    cap, gam = capacity_and_gamma(pd.DataFrame({"x": [1]}), hr)
    assert cap.rung == "STC extrapolation" and abs(cap.value - 3000) / 3000 < 0.05
    assert -0.0065 <= gam.value <= -0.001


def test_b_the_capacity_item_shows_its_range_and_still_asks():
    from src.ingestion.metadata import infer
    from src.ingestion.ladders import Rung
    md = infer({"ladders": {"capacity": Rung("capacity", "STC ratio of sums, gamma assumed", 2, 2625.0,
                                             [2411.0, 2939.0], "m")}})
    it = next(i for i in md.items if i.item == "capacity")
    assert it.ask and "range 2,411 to 2,939 W" in it.evidence


def test_b_power_only_capacity_on_hourly_means_is_a_lower_bound_with_a_range():
    from src.ingestion.power_only import capacity_proposal
    from src.schema import TIMESTAMP
    hr = _plant_minutes().set_index(TIMESTAMP).resample("60min").mean().reset_index()
    prop = capacity_proposal(hr, hr[POWER] > 0)
    assert "LOWER bound" in prop["method"] and prop["ci"] and not prop["confirmed"]


# ---------------------------------------------------------------- (c) decimal comma + °F
def _f_strings(n=400, seed=3):
    rng = np.random.default_rng(seed)
    return pd.Series([f"{v:.1f}".replace(".", ",") for v in 60 + 15 * np.sin(np.arange(n) / 30) + rng.normal(0, 1, n)])


def test_c_a_decimal_comma_temperature_is_not_mistaken_for_a_time_column():
    from src.cleaning.intake import _looks_like_time
    assert pd.to_datetime(pd.Series(["49,9"]), errors="coerce", format="mixed").notna().all()   # the trap: year 2049
    assert not _looks_like_time(_f_strings())


def test_c_the_mapping_check_reads_decimal_commas_and_the_fahrenheit_unit():
    from src.schema import AMBIENT_TEMP, numeric_view, plausibility
    r = plausibility(AMBIENT_TEMP, _f_strings(), "ambient_temp_1_f__890")
    assert r["ok"] and r["unit"] == "°F"
    thousands = pd.Series(["1,234", "2,345", "3,456"] * 50)            # every group three digits: never read
    assert numeric_view(thousands) is thousands


def test_c_intake_converts_the_decimal_comma_temperature_to_numbers():
    from src.cleaning.intake import intake_raw
    f = _f_strings()
    raw = pd.DataFrame({"measured_on": pd.date_range("2004-04-01", periods=len(f), freq="15min").astype(str),
                        "ambient_temp_1_f__890": f})
    out, _ = intake_raw(raw)
    v = pd.to_numeric(out["ambient_temp_1_f__890"], errors="coerce")
    assert v.notna().all() and 30 < v.mean() < 90


# ---------------------------------------------------------------- (d) daylight saving: explicit test requirement
def _dst(days: int, ahead: tuple | None):
    """Local-clock plant (Colorado, UTC-7); the clock runs one hour ahead on days ``ahead[0]`` to ``ahead[1] - 1``."""
    df = _sunny("2012-05-01", days, lon=-105.1, clock_offset_h=-7.0, step_min=5, afternoon_cloud=0.3)
    t = df[CFG.TIME_COL].copy()
    if ahead:
        d0 = t.dt.normalize().min()
        span = (t >= d0 + pd.Timedelta(days=ahead[0])) & (t < d0 + pd.Timedelta(days=ahead[1]))
        t = t.where(~span, t + pd.Timedelta(hours=1))
    return df, t


def _dst_record(df, t):
    from src.cleaning import repair as R
    led = R.Ledger(())
    out, _ = R.daylight_saving(df, t, df[IRRADIANCE], led, "time")
    rec = next(r for r in led.records if r.defect == R.DST)
    return rec, out


def test_d_a_short_record_says_it_cannot_be_tested_and_how_many_days_it_needs():
    rec, _ = _dst_record(*_dst(25, (8, 20)))
    w = CFG.REPAIR_STEP_WINDOW_DAYS
    assert rec.outcome == "not testable"
    assert f"needs {w} complete days with sun on EACH side" in rec.detail and "the file has 25" in rec.detail


def test_d_a_long_record_has_its_step_repaired():
    df, t = _dst(61, (20, 41))
    rec, out = _dst_record(df, t)
    assert rec.outcome == "repaired"
    sun = df[IRRADIANCE] > 0              # (a real change happens at night at ~2 am; the generator shifts whole days)
    assert (out[sun] == df.loc[sun, CFG.TIME_COL]).all()             # every sunlit shifted row put back by exactly 1 h


def test_d_no_step_names_the_untested_edges():
    rec, _ = _dst_record(*_dst(61, None))
    assert rec.outcome == "none found" and "cannot be tested" in rec.detail and "first or last" in rec.detail


# ---------------------------------------------------------------- (e) mixed W/kW days
def _site_b():
    from tests.fixtures.synthetic import SITE_B, generate
    return generate(SITE_B)


def _days_mask(x, i, j):
    d = x["datetime"].dt.normalize()
    return d.between(d.min() + pd.Timedelta(days=i), d.min() + pd.Timedelta(days=j))


def _mixed_record(x):
    from src.cleaning import repair as R
    from src.ingestion import graph as G
    st = G.run(x, "SYNTHETIC_case")
    r = st["result"]
    return st, next(rr for rr in r["repairs"] if rr["defect"] == R.MIXED_SCALE)


def test_e_kw_days_on_cloudier_days_are_repaired_on_comparative_evidence():
    """kW days that are ALSO much cloudier than their neighbours: power x 1000 cannot come fully inside the same-hour
    band, but it moves power toward its neighbours while irradiance / 1000 moves irradiance away: repaired."""
    x = _site_b()
    s = _days_mask(x, 40, 44)
    x.loc[s, ["poa_global", "p_ac"]] *= 0.35                    # a run of dull days ...
    truth = x["p_ac"].copy()
    x.loc[s, "p_ac"] /= 1000                                    # ... logged in kW
    st, rec = _mixed_record(x)
    assert rec["outcome"] == "repaired" and rec["column"] == "p_ac"
    assert "moved TOWARD it" in rec["detail"] and "moved its column away" in rec["detail"]
    fixed = st["fixed"].set_index("datetime")["p_ac"]
    t = x.loc[s, "datetime"]
    good = np.isclose(fixed.reindex(t).to_numpy(), truth[s].to_numpy(), rtol=1e-9)      # NaN: left the frame
    assert good.mean() >= 0.8                  # 4 of the 5 days rescaled exactly
    # the rest: a whole day too dim to screen, between the kW run and a W day: quarantined, never guessed
    assert "scale cannot be told" in rec["detail"]
    clean = st["clean"].set_index("timestamp")
    kept = clean.index.intersection(pd.DatetimeIndex(t.to_numpy()[~good]))   # (quarantined rows may leave the frame)
    assert not clean.loc[kept, "is_trainable"].any()


def test_e_when_nothing_explains_the_rows_they_are_quarantined_with_the_reason():
    x = _site_b()
    s = _days_mask(x, 40, 44)
    x.loc[s, "p_ac"] /= 300
    _, rec = _mixed_record(x)
    assert rec["outcome"] == "quarantined" and "brings the ratio back" in rec["detail"]


# ---------------------------------------------------------------- (f) 'meter' in a power column's name
def test_f_a_metered_power_column_is_power_not_energy():
    from src.ingestion.graph import states_power
    from src.schema import alias_match
    assert alias_match("ac_power_metered_kw__3015") == POWER and states_power("ac_power_metered_kw__3015")
    for energy in ("total_energy_kwh__3022", "meter_reading_kwh", "energy_meter"):
        assert not states_power(energy)


def test_f_the_energy_fallback_skips_a_power_named_meter_column_and_uses_a_stated_kwh_one():
    from src.ingestion.graph import power_from_energy
    t = pd.date_range("2013-05-01", periods=96, freq="15min")
    e = np.cumsum(np.r_[0, np.full(95, 0.25)])                         # 1 kW for every 15 min: +0.25 kWh a step
    df = pd.DataFrame({"measured_on": t, "meter_status_kw": 1.0, "total_energy_kwh": 100 + e})
    out, note = power_from_energy(df, "measured_on")
    assert out is not None and "total_energy_kwh" in note
    assert np.allclose(out["power_from_energy_W"].dropna(), 1000.0)


def test_f_an_energy_column_with_no_unit_is_still_refused_with_its_reason():
    from src.ingestion.graph import power_from_energy
    df = pd.DataFrame({"t": pd.date_range("2013-05-01", periods=10, freq="h"), "energy_meter": np.arange(10.0)})
    out, note = power_from_energy(df, "t")
    assert out is None and "unit (Wh or kWh) is not stated" in note
