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


# --------------------------------------------------------------------------- d. capacity: a range, a confidence, checks
def _cap_state(power_w, irr=None, extra=None, ci=(950.0, 1050.0), cols=None):
    """A minimal ingestion state for metadata.capacity_assessment (canonical + fixed frames, mapping, the rung)."""
    from types import SimpleNamespace
    n = len(power_w)
    t = pd.date_range("2016-05-01 10:00", periods=n, freq="5min")
    can = pd.DataFrame({"timestamp": t, "power": power_w})
    if irr is not None:
        can["irradiance"] = irr
    fixed = pd.DataFrame({"measured_on": t, "p_src": power_w, **(extra or {})})
    m = SimpleNamespace(columns={"timestamp": "measured_on", "power": cols or "p_src"}, units={"power": "W"},
                        source=lambda c: {"timestamp": "measured_on", "power": cols or "p_src"}.get(c))
    rung = SimpleNamespace(value=1000.0, ci=list(ci) if ci else None, method="test", rung="test", level=2)
    return {"canonical": can, "fixed": fixed, "mapping": m, "ladders": {"capacity": rung}}


def test_capacity_with_agreeing_checks_is_a_range_with_a_confidence():
    from src.ingestion.metadata import capacity_assessment
    g = np.linspace(100, 1000, 300)
    a = capacity_assessment(_cap_state(g * 0.95, irr=g), 1000.0, [950.0, 1050.0])
    assert a["reliable"] and a["range"] == [950.0, 1050.0] and a["confidence"] in ("high", "medium")
    assert all(c["result"] != "disagree" for c in a["checks"])


def test_a_wide_range_is_not_reliable():
    from src.ingestion.metadata import capacity_assessment
    g = np.linspace(100, 1000, 300)
    a = capacity_assessment(_cap_state(g, irr=g), 1000.0, [600.0, 1500.0])
    assert not a["reliable"] and any(c["check"] == "range" and c["result"] == "disagree" for c in a["checks"])


def test_an_implausible_irradiance_scale_is_not_reliable():
    from src.ingestion.metadata import capacity_assessment
    g = np.linspace(1, 120, 300)                                   # a peak of 120 W/m²: not a sunny-day scale
    a = capacity_assessment(_cap_state(g * 8, irr=g), 1000.0, [950.0, 1050.0])
    assert not a["reliable"] and any(c["check"] == "irradiance scale" and c["result"] == "disagree"
                                     for c in a["checks"])


def test_a_power_column_a_thousand_times_another_is_not_reliable():
    """pvdaq_1431 shape: 'ac_power' logged in kW beside 'dc_power' in W: the chosen unit is in doubt."""
    from src.ingestion.metadata import capacity_assessment
    g = np.linspace(100, 1000, 300)
    st = _cap_state(g * 0.9, irr=g, extra={"dc_power__9": g * 0.9 * 1000})
    a = capacity_assessment(st, 1000.0, [950.0, 1050.0])
    assert not a["reliable"] and any(c["check"] == "power unit" and c["result"] == "disagree" for c in a["checks"])


def test_one_inverter_channel_of_several_is_not_reliable():
    from src.ingestion.metadata import capacity_assessment
    g = np.linspace(100, 1000, 300)
    st = _cap_state(g, irr=g, extra={"inv2_ac_power__8": g, "inv3_ac_power__9": g}, cols="inv1_ac_power__7")
    st["fixed"]["inv1_ac_power__7"] = g
    a = capacity_assessment(st, 1000.0, [950.0, 1050.0])
    assert not a["reliable"] and any(c["check"] == "inverters" and c["result"] == "disagree" for c in a["checks"])


def test_the_metadata_item_says_cannot_estimate_and_asks():
    from src.ingestion.metadata import capacity_item
    g = np.linspace(100, 1000, 300)
    it = capacity_item(_cap_state(g, irr=g), 1000.0, "test", [600.0, 1500.0])
    assert it.value is None and it.ask and "cannot estimate reliably, please enter capacity" in it.evidence
    assert "600" in it.evidence and "1,500" in it.evidence
    ok = capacity_item(_cap_state(g * 0.95, irr=g), 1000.0, "test", [950.0, 1050.0])
    assert ok.value == 1000.0 and ok.ask and "950 to 1,050 W" in ok.evidence



def test_an_energy_register_a_thousand_times_the_power_is_not_reliable():
    """pvdaq_1431 shape: 'ac_power' logged in kW (read as W) beside a cumulative 'kwh_net' register."""
    from src.ingestion.metadata import capacity_assessment
    g = np.linspace(100, 1000, 300)
    p_kw = g * 0.9 / 1000.0                                   # the plant's power in kW, read as W
    kwh = np.cumsum(p_kw * 5 / 60)                            # the same energy, cumulative, in kWh
    st = _cap_state(p_kw, irr=g, extra={"kwh_net__9": kwh})
    a = capacity_assessment(st, 0.9, [0.85, 0.95])
    assert not a["reliable"]
    assert any(c["check"] == "power unit" and c["result"] == "disagree" and "kwh_net__9" in c["why"]
               for c in a["checks"])



# --------------------------------------------------------------------------- e. no raw traceback; errors are not refusals
def test_explain_names_the_stage_and_the_missing_field():
    from src.errors import explain
    e = explain(KeyError("power"), "checking the columns for leakage")
    assert e["error"] is True and e["rule"] == "Internal error while checking the columns for leakage"
    assert "'power'" in e["detail"] and "not a problem found in your file" in e["detail"]
    assert "Traceback" not in e["detail"] + e["rule"] + e["action"]


def test_a_plain_value_error_from_a_library_is_internal_a_domain_refusal_is_not():
    from src.errors import explain
    assert explain(ValueError("cannot convert float NaN to integer"), "x")["error"] is True

    class Refused(ValueError):
        pass
    Refused.__module__ = "src.cleaning.intake"
    r = explain(Refused("too few rows"), "cleaning")
    assert r["error"] is False and "too few rows" in r["detail"]


def test_a_failing_node_returns_an_error_result_not_an_exception(monkeypatch):
    import src.leakage as LK
    from src.ingestion import graph as G

    def boom(*a, **k):
        raise KeyError("power")
    monkeypatch.setattr(LK, "annotate_mapping", boom)
    monkeypatch.setattr(G, "_GRAPH", None)
    df = _day_frame({"poa_irradiance__1": lambda g, n, r: g, "dc_power__2": lambda g, n, r: 5.0 * g})
    st = G.run(df, "boom")
    r = st["result"]
    assert r["status"] == "error" and r["refusal"]["error"] is True
    assert "INSPECT" in r["refusal"]["rule"] or "inspect" in r["refusal"]["rule"].lower()
    assert "'power'" in r["refusal"]["detail"] and "Traceback" not in r["refusal"]["detail"]
    assert "Traceback" in r["refusal"]["traceback"]                  # kept for the log, never shown
    monkeypatch.setattr(G, "_GRAPH", None)


def test_an_internal_error_is_counted_as_an_error_never_a_refusal(monkeypatch):
    import src.leakage as LK
    from src.ingestion import graph as G
    from src.ingestion.pipeline import ingest_upload

    def boom(*a, **k):
        raise KeyError("power")
    monkeypatch.setattr(LK, "annotate_mapping", boom)
    monkeypatch.setattr(G, "_GRAPH", None)
    df = _day_frame({"poa_irradiance__1": lambda g, n, r: g, "dc_power__2": lambda g, n, r: 5.0 * g})
    rec = ingest_upload(df.to_csv(index=False).encode(), "boom.csv", site_hint="boom", register_site_=False)
    assert rec["outcome"] == "error" and rec["refusal"]["error"] is True and "Traceback" in rec["traceback"]
    monkeypatch.setattr(G, "_GRAPH", None)


def test_the_reader_turns_an_unexpected_exception_into_an_error(monkeypatch):
    import src.ingestion.sheets as SH
    from src.ingestion.pipeline import read

    def boom(*a, **k):
        raise RuntimeError("disk vanished")
    monkeypatch.setattr(SH, "choose_table", boom)
    up = read(b"a,b\n1,2\n", "x.csv")
    assert up.refusal["error"] is True and "reading the file" in up.refusal["rule"]


def test_the_data_page_shows_the_explained_error_not_the_exception_repr():
    from app.components.upload_chain import STEPS, _error
    ds = {}
    _error(ds, STEPS[1], KeyError("power"), "earlier steps are intact.")
    s = ds["steps"][STEPS[1]]
    assert s["status"] == "error" and "'power'" in s["error"] and "Internal error while" in s["error"]
    assert "Traceback" not in s["error"]


def test_the_error_record_names_what_failed_for_the_report(monkeypatch):
    import src.leakage as LK
    from src.ingestion import graph as G
    from src.ingestion.pipeline import ingest_upload

    def boom(*a, **k):
        raise KeyError("power")
    monkeypatch.setattr(LK, "annotate_mapping", boom)
    monkeypatch.setattr(G, "_GRAPH", None)
    df = _day_frame({"poa_irradiance__1": lambda g, n, r: g, "dc_power__2": lambda g, n, r: 5.0 * g})
    rec = ingest_upload(df.to_csv(index=False).encode(), "boom.csv", site_hint="boom", register_site_=False)
    assert rec["error"].startswith("Internal error while inspecting the columns") and "KeyError" in rec["error"]
    assert "traceback" not in rec["refusal"]
    monkeypatch.setattr(G, "_GRAPH", None)
