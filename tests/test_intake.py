"""Intake checks on deliberately broken uploads: every defect detected, counted and reported (zero counts included);
each fixed, quarantined, or the stated reason for a refusal. Never a crash, never silent."""
import numpy as np
import pandas as pd
import pytest

from src.cleaning.intake import intake_mapped, intake_raw

DEFECTS = {
    "Sentinel standing in for null (text: NA, N/A, null, missing, empty ...)",
    "Sentinel standing in for null (numeric: -999, -9999, 9999 ...)",
    "Sentinel standing in for null (0 where zero is impossible)",
    "Text in a numeric column", "Null: whole column", "Null: whole row", "Null: leading or trailing (target)",
    "Null: scattered", "Duplicate timestamps", "Unsorted or out-of-order timestamps", "Irregular sampling interval",
    "Mixed units in one column", "Constant or zero-variance column",
    "Impossible values (physics bounds)", "Timestamp unparseable (individual rows)",
    "Timezone absent or ambiguous", "No daylight rows", "Too few rows to train",
}


@pytest.fixture(scope="module")
def base():
    from src.ingest import load_raw
    raw = load_raw()
    return raw[raw["time"] < "2010-02-15"].reset_index(drop=True)          # ~6 weeks, 2010 vocabulary


@pytest.fixture(scope="module")
def mapping(base):
    from src.ingest import check_bundled_mapping
    return check_bundled_mapping(base)


def run(df, mapping):
    raw, r1 = intake_raw(df)
    fixed, r2 = intake_mapped(raw, mapping)
    rows = {d["defect"]: d for d in r1.table() + r2.table()}
    return fixed, rows, r2


def test_a_clean_file_reports_every_defect_with_a_zero_count(base, mapping):
    _, rows, r2 = run(base, mapping)
    assert DEFECTS <= set(rows), DEFECTS - set(rows)
    assert r2.refusal is None
    for name in ("Sentinel standing in for null (numeric: -999, -9999, 9999 ...)", "Duplicate timestamps",
                 "Unsorted or out-of-order timestamps", "Mixed units in one column"):
        assert rows[name]["count"] == 0 and rows[name]["action"] == "none found", rows[name]


def test_sentinels_become_null_before_any_statistic(base, mapping):
    df = base.copy().astype({"Tamb": object, "WS": object})
    df.loc[5:24, "Gt"] = -999
    df.loc[30:39, "Tamb"] = "N/A"
    df.loc[40:44, "WS"] = ""
    df.loc[50:52, "Tamb"] = "null"
    df.loc[60:61, "WS"] = "2,5"                               # text that IS a number: coerced, counted
    raw, r1 = intake_raw(df)
    rows = {d["defect"]: d for d in r1.table()}
    assert rows["Sentinel standing in for null (numeric: -999, -9999, 9999 ...)"]["count"] == 20
    assert rows["Sentinel standing in for null (text: NA, N/A, null, missing, empty ...)"]["count"] == 18
    assert "2 coerced" in rows["Text in a numeric column"]["detail"]
    assert raw["Gt"].min() >= 0 and pd.api.types.is_numeric_dtype(raw["Tamb"])     # no -999 reaches a mean
    assert raw["Gt"].mean() == pytest.approx(df["Gt"].where(df["Gt"] != -999).mean())


def test_duplicate_and_unsorted_timestamps_are_fixed_and_counted(base, mapping):
    df = pd.concat([base, base.iloc[100:110], base.iloc[200:203].assign(Pmax=lambda d: d["Pmax"] + 7)])
    df = df.sample(frac=1.0, random_state=0).reset_index(drop=True)                 # shuffled: unsorted
    fixed, rows, r2 = run(df, mapping)
    dup = rows["Duplicate timestamps"]
    assert dup["count"] == 13 and "10 agreed exactly, 3 disagreed" in dup["detail"]
    assert rows["Unsorted or out-of-order timestamps"]["count"] > 0
    assert fixed["time"].is_monotonic_increasing and not fixed["time"].duplicated().any()
    assert "dominant 10 min" in rows["Irregular sampling interval"]["detail"]
    assert r2.refusal is None


def test_no_daylight_rows_is_refused_with_the_rule_and_count(base, mapping):
    night = base.assign(Gt=5.0, Pmax=0.0)
    _, rows, r2 = run(night, mapping)
    assert r2.refusal and r2.refusal["rule"] == "No daylight rows" and r2.refusal["count"] == 0
    assert rows["No daylight rows"]["action"] == "refused"


def test_mixed_units_in_one_column_is_refused_not_guessed(base, mapping):
    df = base.copy()
    half = df.index >= len(df) // 2
    df.loc[half, "Pmax"] = df.loc[half, "Pmax"] / 1000                          # W then kW in one column
    _, rows, r2 = run(df, mapping)
    assert r2.refusal and r2.refusal["rule"] == "Mixed units in one column" and "Pmax" in r2.refusal["detail"]


def test_absent_timestamp_column_is_refused_naming_the_column(base, mapping):
    _, r2 = intake_mapped(base.drop(columns=["time"]), mapping)
    assert r2.refusal["rule"] == "No parseable timestamp column" and "'time'" in r2.refusal["detail"]


def test_a_short_record_is_not_refused_at_intake_training_decides_from_alpha(base, mapping):
    short = base[base["time"] < "2010-01-06"]
    _, rows, r2 = run(short, mapping)
    assert r2.refusal is None
    row = next(d for d in r2.defects if d.defect == "Too few rows to train")
    assert row.action == "none found" and "days with daylight data" in row.detail and "alpha" in row.detail


def test_leading_trailing_nulls_truncated_and_scattered_gaps_filled(base, mapping):
    df = base.copy()
    measured = [c for c in df.columns if c not in ("time", "ModuleYear", "ModuleMonth", "module")]
    df.loc[:2, measured] = np.nan
    df.loc[len(df) - 4:, measured] = np.nan
    df.loc[500, "Tamb"] = np.nan                                                   # one missing step: gap-filled
    _, rows, r2 = run(df, mapping)
    assert "3 rows from the start and 4 from the end" in rows["Null: leading or trailing (target)"]["detail"]
    assert r2.imputed.get("ambient_temp", 0) >= 1 and "marked imputed" in rows["Null: scattered"]["detail"]


def test_zero_temperature_under_sun_is_a_sentinel(base, mapping):
    df = base.copy()
    sunny = df.index[df["Gt"] > 600][:12]
    df.loc[sunny, "Temp_Mid_avg"] = 0.0
    fixed, rows, _ = run(df, mapping)
    assert rows["Sentinel standing in for null (0 where zero is impossible)"]["count"] == 12
