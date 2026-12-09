"""Fixes for the failures the first contact with the 2026-12 held-out PVDAQ systems found (now development files).
Each test is synthetic: it pins the mechanism, never a number from a real file."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.config import CFG


# --------------------------------------------------------------------------- a. sub-minute timestamps
@pytest.mark.parametrize("seconds", [1, 5, 10, 30])
def test_sub_minute_step_is_read_in_seconds_never_nan(seconds):
    from src.ingestion.metadata import resolution
    t = pd.Series(pd.date_range("2016-03-01", periods=2000, freq=f"{seconds}s"))
    r = resolution(t)
    assert r["minutes"] is not None and math.isfinite(r["minutes"])
    assert abs(r["minutes"] * 60 - seconds) < 1e-6
    assert r["kind"] == f"{seconds} s" and r["share"] == 1.0


def test_sub_minute_step_with_jitter_and_gaps_is_finite():
    from src.ingestion.metadata import resolution
    rng = np.random.default_rng(0)
    steps = np.where(rng.random(5000) < 0.1, 7.0, 5.0) + rng.normal(0, 0.2, 5000)     # 5 s, some 7 s, jitter
    t = pd.Series(pd.Timestamp("2016-03-01") + pd.to_timedelta(np.cumsum(steps), unit="s"))
    r = resolution(t)
    assert math.isfinite(r["minutes"]) and abs(r["minutes"] * 60 - 5) < 1e-6


@pytest.mark.parametrize("steps_s", [[300, 300.6, 301.2, 299.4] * 50, [60, 61, 59, 3600] * 30, [0.5, 0.5, 2.0] * 40])
def test_resolution_is_never_nan(steps_s):
    from src.ingestion.metadata import resolution
    t = pd.Series(pd.Timestamp("2016-03-01") + pd.to_timedelta(np.cumsum(steps_s), unit="s"))
    r = resolution(t)
    assert r["minutes"] is not None and math.isfinite(r["minutes"])


def test_minute_scale_steps_keep_their_reading():
    from src.ingestion.metadata import resolution
    jitter = pd.to_timedelta(np.tile([0, 1, 2], 400), unit="s")                       # 5.00 / 5.02 / 5.03 min
    t = pd.Series(pd.date_range("2016-03-01", periods=1200, freq="5min") + jitter)
    r = resolution(t)
    assert r["minutes"] == 5.0 and r["kind"] == "5 min"


def _record(seconds: int, rows: int) -> pd.DataFrame:
    t = pd.date_range("2016-03-01 06:00", periods=rows, freq=f"{seconds}s")
    return pd.DataFrame({"timestamp": t, "power": np.linspace(0, 1000, rows), "irradiance": np.linspace(0, 900, rows)})


def test_short_sub_minute_record_is_averaged_to_one_minute_and_says_so():
    from src.ingestion.graph import block_average
    can = _record(5, 1200)                                    # 100 min of 5-s rows: below LARGE_RECORD_ROWS
    assert len(can) < CFG.LARGE_RECORD_ROWS
    out, rec = block_average(can, 5 / 60)
    assert rec is not None and rec["to_minutes"] == CFG.SUBMINUTE_BLOCK_MINUTES == 1
    assert len(out) == 100 and "sub-minute sampling (5 s)" in rec["why"]
    assert out["power"].iloc[0] == pytest.approx(can["power"].iloc[:12].mean())


def test_large_sub_minute_record_is_averaged_to_the_training_block():
    from src.ingestion.graph import block_average
    can = _record(5, CFG.LARGE_RECORD_ROWS + 1200)
    out, rec = block_average(can, 5 / 60)
    assert rec["to_minutes"] == CFG.TRAIN_BLOCK_MINUTES


def test_minute_records_below_the_row_limit_are_untouched():
    from src.ingestion.graph import block_average
    can = _record(60, 1000)
    out, rec = block_average(can, 1.0)
    assert rec is None and out is can


# --------------------------------------------------------------------------- b. one column, one slot
def _day_frame(cols: dict, days: int = 6, step_min: int = 5) -> pd.DataFrame:
    t = pd.date_range("2016-05-01", periods=days * 24 * 60 // step_min, freq=f"{step_min}min")
    h = t.hour + t.minute / 60
    sun = np.clip(np.sin((h - 6) / 12 * np.pi), 0, None)
    rng = np.random.default_rng(1)
    g = 1000 * sun * rng.uniform(0.6, 1.0, len(t))
    out = {"measured_on": t.strftime("%Y-%m-%d %H:%M:%S")}
    for name, f in cols.items():
        out[name] = f(g, len(t), rng)
    return pd.DataFrame(out)


def test_one_column_never_fills_two_slots():
    from src.ingestion.graph import _auto_mapping
    df = _day_frame({"sig": lambda g, n, r: 5.0 * g})                    # one unlabelled signal: power OR irradiance
    m = _auto_mapping(df, "x")
    srcs = [c for k, c in m.columns.items()]
    assert len(srcs) == len(set(srcs)), m.columns


def test_a_power_scored_against_itself_does_not_win_irradiance():
    """1256 shape: a current (A), a voltage (V), the power (W), the energy (Wh): before the fix 'a_avg' took power AND
    irradiance, the rename dropped 'power', and the leakage annotation raised KeyError 'power'."""
    from src.ingestion.graph import _auto_mapping
    from src.profiler import tentative_canonical
    from src.schema import POWER
    df = _day_frame({"a_avg__1": lambda g, n, r: g / 1000 * 30, "ppv_avg__2": lambda g, n, r: 245 + r.normal(0, 1, n),
                     "w_avg__3": lambda g, n, r: 8.0 * g, "wh_sum__4": lambda g, n, r: 8.0 * g / 12})
    m = _auto_mapping(df, "x")
    srcs = list(m.columns.values())
    assert len(srcs) == len(set(srcs)), m.columns
    assert POWER in m.columns and POWER in tentative_canonical(df, m).columns


def test_a_column_named_as_power_is_never_an_unlabelled_irradiance():
    from src.ingestion.mapping_check import candidates
    from src.schema import IRRADIANCE, detect_schema
    df = _day_frame({"dc_power__1": lambda g, n, r: 500.0 * g, "real_power_pha_kw__2": lambda g, n, r: 0.16 * g})
    m = detect_schema(df, "x")
    c = candidates(df, m).get(IRRADIANCE, ([], ""))[0]
    assert "real_power_pha_kw__2" not in c


def test_inspect_with_the_1256_shape_runs_to_a_power_column():
    from src.ingestion.graph import run
    df = _day_frame({"a_avg__1": lambda g, n, r: g / 1000 * 30, "ppv_avg__2": lambda g, n, r: 245 + r.normal(0, 1, n),
                     "w_avg__3": lambda g, n, r: 8.0 * g, "wh_sum__4": lambda g, n, r: 8.0 * g / 12})
    st = run(df, "shape_1256")
    m = st.get("mapping")
    assert m is not None and "power" in m.columns
    assert len(set(m.columns.values())) == len(m.columns)


def test_an_amp_or_volt_unit_token_is_never_an_unlabelled_power_or_irradiance():
    from src.ingestion.mapping_check import _states_other_quantity
    assert _states_other_quantity("a_avg__3395") and _states_other_quantity("battery_v_min__82672")
    assert not _states_other_quantity("w_avg__3393") and not _states_other_quantity("dc_power_a1")



def test_the_1256_shape_is_power_only():
    from src.ingestion.graph import _auto_mapping
    from src.schema import IRRADIANCE, POWER
    df = _day_frame({"a_avg__1": lambda g, n, r: g / 1000 * 30, "ppv_avg__2": lambda g, n, r: 245 + r.normal(0, 1, n),
                     "w_avg__3": lambda g, n, r: 8.0 * g, "wh_sum__4": lambda g, n, r: 8.0 * g / 12})
    m = _auto_mapping(df, "x")
    assert m.columns.get(POWER) == "w_avg__3" and IRRADIANCE not in m.columns


# --------------------------------------------------------------------------- c. unit and instrument tokens in names
@pytest.mark.parametrize("name, canon, unit", [
    ("module_temp_f_temp2__4793", "module_temp", "°F"),
    ("ambient_temp_f_tempf__4792", "ambient_temp", "°F"),
    ("module_temp_south_f__881", "module_temp", "°F"),
    ("wind_speed_mph_windspeed__4794", "wind_speed", "mph"),
    ("irradiance_poa_o_2203", "irradiance", None),
    ("temperature_module_o_2206", "module_temp", None),
    ("temperature_ambient_o_2205", "ambient_temp", None),
    ("ac_power_1_kwac__4786", "power", "kW"),
    ("w_avg__3393", "power", "W"),
    ("kw_mean", "power", "kW"),
    ("irradiance_w_m2", "irradiance", "W/m²"),
    ("tamb_c", "ambient_temp", "°C"),
    ("ws_ms", "wind_speed", "m/s"),
])
def test_quantity_and_unit_are_read_from_tokens(name, canon, unit):
    from src.schema import alias_match, token_match
    assert alias_match(name) == canon
    assert token_match(name)[1] == unit or token_match(name)[0] is None


@pytest.mark.parametrize("name", ["power_factor", "time_zone", "a_avg__3395", "wh_sum__3392", "inv1_ac_power",
                                  "das_temp__4734", "real_power_pha_kw__4750", "dc_current__5088", "col_a",
                                  "temperature_inverter_inv_14538", "wind_direction_winddirection__4795"])
def test_names_that_are_not_these_quantities_stay_unmatched(name):
    from src.schema import alias_match
    assert alias_match(name) is None


def test_unit_tokens_drive_the_conversion():
    from src.schema import AMBIENT_TEMP, MODULE_TEMP, WIND_SPEED, detect_schema
    from src.units import apply_conversions
    df = _day_frame({"poa_irradiance__1": lambda g, n, r: g, "dc_power__2": lambda g, n, r: 5.0 * g,
                     "module_temp_f_temp2__3": lambda g, n, r: 77 + g / 20,          # 25 °C + up to 27.8 K, in °F
                     "ambient_temp_f_tempf__4": lambda g, n, r: np.full(n, 68.0),   # 20 °C
                     "wind_speed_mph_windspeed__5": lambda g, n, r: np.full(n, 10.0)})
    m = detect_schema(df, "x")
    assert m.columns[MODULE_TEMP] == "module_temp_f_temp2__3" and m.units[MODULE_TEMP] == "°F"
    assert m.units[AMBIENT_TEMP] == "°F" and m.units[WIND_SPEED] == "mph"
    out, _ = apply_conversions(m.rename_to_canonical(df), m)
    assert out[AMBIENT_TEMP].iloc[0] == pytest.approx(20.0)
    assert out[WIND_SPEED].iloc[0] == pytest.approx(4.4704)


def test_token_matched_channels_do_not_compete_with_the_plant_total():
    """pvdaq_1418 shape: the plant's 'ac_power' beside three inverter channels named 'ac_power_<n>_kwac'."""
    from src.schema import POWER, detect_schema
    df = _day_frame({"ac_power__1": lambda g, n, r: 9.0 * g, "ac_power_1_kwac__2": lambda g, n, r: 0.003 * g,
                     "ac_power_2_kwac__3": lambda g, n, r: 0.003 * g, "ac_power_3_kwac__4": lambda g, n, r: 0.003 * g,
                     "poa_irradiance__5": lambda g, n, r: g})
    m = detect_schema(df, "x")
    assert m.columns.get(POWER) == "ac_power__1" and POWER not in m.ambiguities
    assert len(m.choices["_token_matches_not_used"]["candidates"]) == 3

