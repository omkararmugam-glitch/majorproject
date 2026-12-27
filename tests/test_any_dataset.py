"""Diverse datasets: readers, channel aggregation, capability tiers, metadata inference, T0 cleaning, validation baselines.

Small in-memory files only; the conformance suite (scripts/conformance) is the end-to-end proof on real files."""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from src.ingestion import channels as CH
from src.ingestion import sheets as S
from src.ingestion import tiers as T
from src.schema import (AMBIENT_TEMP, IRRADIANCE, MODULE_TEMP, POWER, TIMESTAMP, WIND_SPEED, alias_match,
                        base_name)


def _day(n=96, start="2024-06-01", freq="15min"):
    t = pd.date_range(start, periods=n, freq=freq)
    h = t.hour + t.minute / 60
    g = np.clip(np.sin((h - 6) / 12 * np.pi), 0, None) * 900
    return pd.DataFrame({"timestamp": t, "power_w": g * 4.5, "poa_irradiance": g, "module_temp": 20 + g / 40})


def _csv(df, **kw) -> bytes:
    return df.to_csv(index=False, **kw).encode()


# --------------------------------------------------------------------------- format and integrity
@pytest.mark.parametrize("data,name,needle", [
    (b"", "x.csv", "empty"),
    (b"   \n\n", "x.csv", "whitespace"),
    (b"a,b\x00\x00\x00\x00\x00\x00\x00", "x.csv", "binary"),
    (b"only one line", "x.csv", "1 non-empty line"),
    (b"abc\ndef\nghi", "x.csv", "delimiter"),
    (b"time,power\n1,2", "x.xlsx", "not a valid .xlsx"),
    (b"PK\x03\x04garbage", "x.xlsx", "truncated or corrupt"),
    (b"PAR1xxxx", "x.parquet", "PAR1"),
    (b"anything", "x.pdf", "not a supported format"),
])
def test_unreadable_files_are_refused_with_a_specific_reason(data, name, needle):
    with pytest.raises(S.UnreadableFile, match=needle):
        S.check_readable(data, name)


def test_zip_without_workbook_is_refused():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("hello.txt", "hi")
    with pytest.raises(S.UnreadableFile, match="no workbook"):
        S.check_readable(buf.getvalue(), "x.xlsx")


def test_semicolon_and_decimal_comma():
    df = _day()
    df[["power_w", "poa_irradiance", "module_temp"]] = df[["power_w", "poa_irradiance", "module_temp"]].round(2)
    data = df.to_csv(index=False, sep=";", decimal=",").encode()
    ch = S.choose_table(data, "x.csv")
    assert list(ch.frame.columns) == list(df.columns)          # the semicolon split the columns
    from src.cleaning.intake import intake_raw                  # the decimal comma is the repair ladder's job
    fixed, rep = intake_raw(ch.frame)
    assert pd.api.types.is_numeric_dtype(fixed["power_w"])
    assert np.allclose(fixed["power_w"].to_numpy(float), df["power_w"].to_numpy(), atol=1e-6)
    assert any(r["defect"] == "Decimal comma instead of point" and r["outcome"] == "repaired" for r in rep.repairs)


def test_units_row_is_folded_into_names():
    df = _day()
    body = df.to_csv(index=False).splitlines()
    data = "\n".join([body[0], "-,W,W/m2,degC"] + body[1:]).encode()
    ch = S.choose_table(data, "x.csv")
    assert {"poa_irradiance [W/m2]", "module_temp [degC]"} <= set(ch.frame.columns)
    assert "power_w" in ch.frame.columns                     # its name already states W: nothing to fold
    assert len(ch.frame) == len(df)


def test_long_layout_is_pivoted_wide():
    df = _day()
    long = df.melt(id_vars="timestamp", var_name="variable", value_name="value")
    ch = S.choose_table(_csv(long), "x.csv")
    assert {"power_w", "poa_irradiance", "module_temp"} <= set(ch.frame.columns)
    assert len(ch.frame) == len(df)


def test_split_date_and_time_columns_are_combined():
    df = _day()
    out = df.assign(date=df["timestamp"].dt.strftime("%Y-%m-%d"), time=df["timestamp"].dt.strftime("%H:%M"))
    ch = S.choose_table(_csv(out.drop(columns="timestamp")[["date", "time", "power_w", "poa_irradiance"]]), "x.csv")
    assert "timestamp" in ch.frame
    assert pd.Timestamp(ch.frame["timestamp"].iloc[1]) == df["timestamp"].iloc[1]


def test_day_first_dates():
    df = _day(n=96 * 14, freq="15min")
    out = df.assign(timestamp=df["timestamp"].dt.strftime("%d/%m/%Y %H:%M"))
    ch = S.choose_table(_csv(out), "x.csv")
    t = pd.to_datetime(ch.frame["timestamp"])
    assert t.iloc[0] == pd.Timestamp("2024-06-01 00:00") and t.max() == df["timestamp"].max()


def test_epoch_seconds_are_read_as_utc():
    df = _day()
    out = df.assign(unix_time=(df["timestamp"] - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")).drop(
        columns="timestamp")
    ch = S.choose_table(_csv(out), "x.csv")
    assert str(ch.frame["unix_time"].dt.tz) == "UTC"


def test_parquet_and_multisheet_workbook():
    df = _day()
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    assert S.choose_table(buf.getvalue(), "x.parquet").frame.shape[0] == len(df)
    xb = io.BytesIO()
    with pd.ExcelWriter(xb) as w:
        pd.DataFrame({"About": ["This workbook holds the plant data", "Sheet data"]}).to_excel(w, "README", index=False)
        df.to_excel(w, "data", index=False)
    ch = S.choose_table(xb.getvalue(), "x.xlsx")
    assert ch.chosen.sheet == "data"


# --------------------------------------------------------------------------- names and channels
def test_base_name_strips_measurement_ids_and_channel_numbers():
    assert base_name("poa_irradiance__345") == "poa_irradiance"
    assert base_name("ambient_temp_1_f__890") == "ambient_temp_f"
    assert alias_match("poa_irradiance__345") == IRRADIANCE
    assert alias_match("inv1_ac_power") is None             # a channel is never the plant's power by name


def test_inverter_channels_are_summed_only_where_all_report():
    df = _day()
    df = df.drop(columns="power_w").assign(inv1_ac_power=df["power_w"] / 2, inv2_ac_power=df["power_w"] / 2)
    df.loc[5, "inv2_ac_power"] = np.nan
    out, rec = CH.aggregate(df)
    assert rec.aggregated
    assert "ac_power_total" in out
    assert np.isnan(out.loc[5, "ac_power_total"])
    assert out.loc[48, "ac_power_total"] == pytest.approx(df.loc[48, "inv1_ac_power"] * 2)


def test_a_stated_total_is_kept_and_checked():
    df = _day()
    df = df.assign(dc_power_a1=df["power_w"] / 2, dc_power_a2=df["power_w"] / 2).rename(columns={"power_w": "dc_power"})
    out, rec = CH.aggregate(df)
    g = rec.groups[0]
    assert g.action.startswith("total kept")
    assert "dc_power_total" not in out


# --------------------------------------------------------------------------- tiers
def test_tiers_and_refused_outputs():
    base = {TIMESTAMP: "t", POWER: "p"}
    t0 = T.classify(base)
    assert t0.tier == T.T0
    assert t0.decision("own_model") == T.REFUSED and "irradiance" in next(
        c.reason for c in t0.capabilities if c.output == "own_model")
    assert t0.allows("baselines")
    t1 = T.classify({**base, IRRADIANCE: "g"})
    assert t1.tier == T.T1 and t1.allows("own_model") and t1.decision("thermal_term") == T.REFUSED
    t2 = T.classify({**base, IRRADIANCE: "g", MODULE_TEMP: "tm"})
    assert t2.tier == T.T2 and t2.decision("day_ahead") == T.REFUSED
    # a dropped temperature column is not measured
    assert T.classify({**base, IRRADIANCE: "g", AMBIENT_TEMP: "ta"}, dropped=(AMBIENT_TEMP,)).tier == T.T1
    # T3 needs real coordinates AND a forecast answer; no query = not decided, stays T2
    meta = {"latitude": 40.0, "longitude": -105.0,
            "field_provenance": {"latitude": {"source": "edited"}, "longitude": {"source": "edited"}}}
    assert T.classify({**base, IRRADIANCE: "g", WIND_SPEED: "w"}, meta=meta).tier == T.T2
    t3 = T.classify({**base, IRRADIANCE: "g", WIND_SPEED: "w"}, meta=meta, forecast={"ok": True, "detail": "x"})
    assert t3.tier == T.T3 and t3.allows("day_ahead")
    clock = {**meta, "longitude_is_clock_longitude": True}
    assert T.classify({**base, IRRADIANCE: "g", WIND_SPEED: "w"}, meta=clock, forecast={"ok": True}).tier == T.T2


def test_a_failed_training_signal_makes_the_model_not_available_not_refused():
    t = T.classify({TIMESTAMP: "t", POWER: "p", IRRADIANCE: "g"}, signal={"allowed": False, "refusal": "0 rows"})
    assert t.decision("own_model") == T.NOT_AVAILABLE


def test_no_tier_without_power():
    with pytest.raises(ValueError):
        T.file_tier({TIMESTAMP: "t", IRRADIANCE: "g"})


# --------------------------------------------------------------------------- metadata
def test_resolution_regular_jittered_and_irregular():
    from src.ingestion.metadata import resolution
    t = pd.date_range("2024-01-01", periods=500, freq="5min")
    assert resolution(t)["kind"] == "5 min" and resolution(t)["standard"]
    jitter = t + pd.to_timedelta(np.r_[0, np.tile([0, 1, 2], 200)[:499]], unit="s")
    assert resolution(jitter)["minutes"] == pytest.approx(5, abs=0.05)
    assert resolution(jitter)["kind"] == "5 min"
    rng = np.random.default_rng(0)
    irr = pd.to_datetime("2024-01-01") + pd.to_timedelta(np.cumsum(rng.integers(1, 30, 500)), unit="min")
    assert resolution(irr)["kind"].startswith("irregular")


# --------------------------------------------------------------------------- T0 cleaning and baselines
def test_power_only_cleaning_flags_and_refuses_physics_checks():
    from src.ingestion import power_only as PO
    df = _day(n=96 * 3)[["timestamp", "power_w"]].rename(columns={"power_w": POWER})
    df.loc[40, POWER] = -50.0
    day, mask = PO.daylight(df, df, 15)
    assert day["level"] == 3                              # no coordinates in the file: the record's own noise floor
    clean, rep, checks = PO.clean(df, mask, 15)
    assert "bound_violation:power" in clean.loc[40, "quality_flag"]
    assert not clean.loc[40, "is_trainable"]
    assert {c["rule"]: c["state"] for c in checks}["performance ratio"] == "refused"
    prop = PO.capacity_proposal(df, mask)
    assert prop["value"] and prop["confirmed"] is False


def test_climatology_baseline_never_sees_held_out_days():
    from src.config import CFG
    from src.ingestion.validation import baseline_predictions
    df = _day(n=96 * 4)[["timestamp", "power_w"]].rename(columns={"timestamp": CFG.TIME_COL, "power_w": POWER})
    df["is_trainable"] = True
    held = {pd.Timestamp("2024-06-04")}
    df.loc[pd.to_datetime(df[CFG.TIME_COL]).dt.normalize() == pd.Timestamp("2024-06-04"), POWER] *= 10
    base = baseline_predictions(df, held)
    noon = base.loc[pd.to_datetime(base["local"]) == pd.Timestamp("2024-06-04 12:00"), "climatology_hour"].iloc[0]
    ref = df.loc[pd.to_datetime(df[CFG.TIME_COL]) == pd.Timestamp("2024-06-01 12:00"), POWER].iloc[0]
    assert noon == pytest.approx(ref, rel=0.05)           # fitted on the three earlier days only


# --------------------------------------------------------------------------- defects the conformance suite found
def test_a_column_naming_another_quantity_is_never_an_unlabelled_candidate():
    """PVDAQ 1199: inverter DC currents rise with sunlight exactly as irradiance does; the name says amps."""
    from src.ingestion.mapping_check import _states_other_quantity
    assert _states_other_quantity("inv5_dc_current__2739") and _states_other_quantity("dc_voltage")
    assert _states_other_quantity("InvTemp")
    assert not any(_states_other_quantity(n) for n in ("Gt", "Pmax", "col_a", "lamp_power", "irr_sensor"))


def test_a_folded_units_row_unit_is_read_and_the_name_still_maps():
    from src.schema import AMBIENT_TEMP, alias_match, bracket_unit
    from src.units import name_hint
    n = "ambient_temp_1_f__890 [°F]"
    assert alias_match(n) == AMBIENT_TEMP and bracket_unit(n) == "°F" and name_hint(AMBIENT_TEMP, n) == "°F"
    assert alias_match("poa_irradiance__888 [W/m2]") == IRRADIANCE


def test_plant_totals_written_by_channel_aggregation_map_as_power():
    assert alias_match("ac_power_total") == POWER and alias_match("dc_power_total") == POWER


def test_epoch_columns_are_timestamps_and_random_bytes_are_refused_as_binary():
    assert alias_match("unix_time") == TIMESTAMP
    rng = np.random.default_rng(1)
    data = bytes(rng.integers(0, 256, 20000, dtype=np.uint8))
    data = data.replace(b"\x00", b"\x01")                     # no NUL at all: the control-byte share decides
    with pytest.raises(S.UnreadableFile, match="binary"):
        S.check_readable(data, "x.csv")


def test_night_sensor_noise_does_not_count_as_sun_for_the_clock_test():
    from src.cleaning.repair import daily_centroid
    t = pd.Series(pd.date_range("2024-05-01", periods=96 * 30, freq="15min"))
    h = t.dt.hour + t.dt.minute / 60
    g = pd.Series(np.clip(np.sin((h - 6) / 12 * np.pi), 0, None) * 900)
    g[(g == 0).to_numpy()] = np.random.default_rng(0).uniform(0, 0.3, int((g == 0).sum()))   # tenths of a W/m² at night
    g.iloc[:5] = 0.3                                     # one night a little noisier than the rest
    c = daily_centroid(t, g)
    assert len(c) >= 28 and abs(float(c.median()) - 12.0) < 0.2


@pytest.mark.parametrize("power_only", [True, False])
def test_negative_meter_evidence_reaches_upload_summary(monkeypatch, power_only):
    from src.ingestion.graph import run
    from app.components import any_dataset as panel

    df = _day(288)
    if power_only:
        df = df[["timestamp", "power_w"]]
    df.loc[42:44, "power_w"] = -1100
    df.loc[45, "power_w"] = np.nan
    state = run(df, "sign-test.csv")
    assert state["result"]["power_signs"] == {"observed": 287, "negative": 3}
    assert df.loc[42, "power_w"] == -1100
    messages = []
    monkeypatch.setattr(panel.st, "warning", messages.append)
    monkeypatch.setattr(panel, "_records", lambda *a, **kw: (None, None))
    monkeypatch.setattr(panel, "quality_score", lambda ds: None)
    panel.upload_panel({"ingest": state}, summary_only=True)
    assert len(messages) == 1 and "3 of 287" in messages[0]
    assert "net export" in messages[0]
    for result in ({}, {"power_signs": {"observed": 287, "negative": 0}}):
        panel.upload_panel({"ingest": {"result": result}}, summary_only=True)
    assert len(messages) == 1
