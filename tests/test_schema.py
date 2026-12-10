"""Schema generalization: detection, units, leakage, ambiguity, reduced feature sets, regression."""
import hashlib

import numpy as np
import pandas as pd
import pytest

from src.config import CFG, PROJECT_ROOT
from src.schema import ColumnMapping, detect_schema, to_canonical

CLEAN_MD5_2010 = "efb0ff7d55f23b4dc0f4fcf956421916"


def _days(raw, n=20):
    """First ``n`` days of the bundled file (own column names), for fast synthetic variants."""
    t = raw["time"]
    return raw.loc[t < t.min().normalize() + pd.Timedelta(days=n)].reset_index(drop=True)


# --------------------------------------------------------------------------- 2010 regression
def test_2010_mapping_is_detected_and_matches_the_confirmed_file(raw_df):
    from src.ingest import bundled_mapping
    m = detect_schema(raw_df)
    assert m.same_assignment(bundled_mapping())
    assert not m.ambiguities and not m.conversions and not m.missing_required
    assert m.columns == {"timestamp": "time", "power": "Pmax", "irradiance": "Gt", "module_temp": "Temp_Mid_avg",
                         "ambient_temp": "Tamb", "wind_speed": "WS"}


def test_2010_leakage_is_exactly_the_four_electrical_columns_with_rules(bundled):
    leak = bundled[1].leakage
    assert set(leak) == {"Isc", "Voc", "Ipmax", "Vpmax"}
    assert leak["Voc"]["rules"] == ["nulls"]                 # r = 0.097: only rule 4 can catch it
    assert "corr" in leak["Isc"]["rules"] and "corr" in leak["Ipmax"]["rules"]
    assert "product" in leak["Ipmax"]["rules"] and "product" in leak["Vpmax"]["rules"]
    assert "corr" not in leak["Vpmax"]["rules"]
    assert all("nulls" in v["rules"] for v in leak.values())


def test_clean_parquet_content_is_identical_to_the_pre_refactor_file(cleaned, bundled, tmp_path):
    """The CONTENT hash is the check. The file hash is informational: pyarrow stamps its version into the parquet
    (created_by), so the bytes change with pyarrow while the data does not (docs/PYTHON_3_14_MIGRATION.md)."""
    import json
    import warnings

    from src.cleaning.equivalence import content_sha256
    df, report = cleaned
    df = df.drop(columns=["provenance"])          # the read-time origin tag is not part of the cleaner's output
    p = tmp_path / "clean.parquet"
    bundled[1].rename_to_source(df).to_parquet(p, index=False)
    eq_file = PROJECT_ROOT / "artifacts" / "cleaning" / "equivalence_after_move.json"
    eq = json.loads(eq_file.read_text(encoding="utf-8"))
    assert content_sha256(pd.read_parquet(p)) == eq["layer_content_sha256"]
    if hashlib.md5(p.read_bytes()).hexdigest() != CLEAN_MD5_2010:
        warnings.warn("informational: the clean parquet's FILE md5 differs from the pre-refactor file (expected when "
                      "pyarrow is not 17.0.0); its content hash matches", stacklevel=1)
    fc = report.flagged_counts
    assert (fc["null_target"], fc["ratio_high"], fc["ratio_low"], fc["temp_inversion_midday"],
            fc["any_flag_total"]) == (171, 277, 162, 16, 626)


def test_derived_domain_reproduces_the_old_floor(cleaned):
    from src.clean import derived_domain_from_report
    assert derived_domain_from_report(cleaned[1])["irradiance"]["min"] == pytest.approx(100.0113)


# --------------------------------------------------------------------------- detection
def test_renamed_columns_are_detected(raw_df):
    df = _days(raw_df).rename(columns={"time": "DateTime", "Pmax": "Power_W", "Gt": "POA_Global",
                                       "Temp_Mid_avg": "Tmod", "Tamb": "Air_Temp", "WS": "Wind_Speed"})
    m = detect_schema(df)
    assert m.columns == {"timestamp": "DateTime", "power": "Power_W", "irradiance": "POA_Global",
                         "module_temp": "Tmod", "ambient_temp": "Air_Temp", "wind_speed": "Wind_Speed"}
    assert not m.conversions and not m.ambiguities
    assert not m.ready                                        # proposed, never auto-confirmed
    m.confirm()
    can, log = to_canonical(df, m)
    assert log == [] and {"power", "irradiance", "wind_speed"} <= set(can.columns)


def test_ambiguous_irradiance_requires_a_choice(raw_df):
    df = _days(raw_df).assign(GHI=lambda d: d["Gt"] * 0.85)
    m = detect_schema(df)
    assert set(m.ambiguities["irradiance"]) == {"Gt", "GHI"} and "irradiance" not in m.columns
    with pytest.raises(ValueError):
        m.confirm()
    with pytest.raises(ValueError):
        to_canonical(df, m)
    m.resolve("irradiance", "Gt")
    m.confirm()
    assert m.ready and m.choices["irradiance"] == {"chosen": "Gt", "candidates": ["Gt", "GHI"]}
    assert "GHI" in m.auxiliary                               # the unchosen one is kept for audit only


def test_implausible_irradiance_is_rejected_not_guessed(raw_df):
    df = _days(raw_df).assign(Gt=lambda d: d["Gt"] * 10)      # max ~11 000: wrong units
    m = detect_schema(df)
    assert "irradiance" in m.missing_required
    assert any(r["column"] == "Gt" and "2000" in r["reason"] for r in m.rejected)


# --------------------------------------------------------------------------- units
def test_kw_power_from_name_and_from_values(raw_df):
    base = _days(raw_df)
    named = base.rename(columns={"Pmax": "Power_kW"}).assign(Power_kW=lambda d: d["Power_kW"] / 1000)
    m = detect_schema(named)
    assert m.units["power"] == "kW" and m.conversions[0]["from_unit"] == "kW"
    assert not m.conversions[0]["inferred_from_values_only"]
    m.confirm()
    with pytest.raises(ValueError, match="needs confirmation"):
        to_canonical(named, m)                                # a 1000x conversion is never silent
    m.confirm_conversions()
    can, log = to_canonical(named, m)
    np.testing.assert_allclose(can["power"].to_numpy(), base["Pmax"].to_numpy(), rtol=1e-12)
    assert log[0]["before"]["max"] < 10 and log[0]["after"]["max"] > 100

    unnamed = base.assign(Pmax=lambda d: d["Pmax"] / 1000)    # same values, no unit in the name
    m2 = detect_schema(unnamed)
    assert m2.units["power"] == "kW" and m2.conversions[0]["inferred_from_values_only"]


def test_fahrenheit_and_kelvin_are_converted(raw_df):
    base = _days(raw_df, 60)
    df = base.assign(Tamb=lambda d: d["Tamb"] * 9 / 5 + 32,             # °F, detected from values
                     Temp_Mid_avg=lambda d: d["Temp_Mid_avg"] + 273.15)  # K
    m = detect_schema(df)
    assert m.units["ambient_temp"] == "°F" and m.units["module_temp"] == "K"
    m.confirm(); m.confirm_conversions()
    can, _ = to_canonical(df, m)
    np.testing.assert_allclose(can["ambient_temp"], base["Tamb"], atol=1e-9)
    np.testing.assert_allclose(can["module_temp"], base["Temp_Mid_avg"], atol=1e-9)


def test_wind_kmh_from_name_hint_and_from_range(raw_df):
    base = _days(raw_df)
    m = detect_schema(base.rename(columns={"WS": "wind_kmh"}).assign(wind_kmh=lambda d: d["wind_kmh"] * 3.6))
    assert m.columns["wind_speed"] == "wind_kmh" and m.units["wind_speed"] == "km/h"
    fast = base.assign(WS=lambda d: d["WS"] * 20)             # max 168: implausible in m/s
    assert detect_schema(fast).units["wind_speed"] == "km/h"


# --------------------------------------------------------------------------- leakage
def test_constructed_leakage_each_rule():
    from src.leakage import detect_leakage
    rng = np.random.default_rng(0)
    n = 2000
    irr = rng.uniform(100, 1000, n)
    power = np.round(0.2 * irr * rng.normal(1, 0.08, n), 1)
    share = rng.uniform(0.3, 0.7, n)
    current = rng.uniform(2, 8, n)
    df = pd.DataFrame({"irradiance": irr, "power": power,
                       "string_a": power * share, "string_b": power * (1 - share),       # rule 3
                       "I": current, "V": power / current,                                # rule 2
                       "dup": power * 1.05 + rng.normal(0, 0.5, n),                       # rule 1
                       "status": rng.normal(0, 1, n), "unrelated": rng.normal(0, 1, n)})
    gaps = rng.choice(n, 50, replace=False)
    df.loc[gaps, ["power", "status"]] = np.nan                                            # rule 4
    found = detect_leakage(df, "power")
    assert "sum" in found["string_a"]["rules"] and "sum" in found["string_b"]["rules"]
    assert "product" in found["I"]["rules"] and "product" in found["V"]["rules"]
    assert "corr" in found["dup"]["rules"]
    assert found["status"]["rules"] == ["nulls"]
    assert "unrelated" not in found and "irradiance" not in found


def test_leakage_override_is_explicit_and_recorded():
    m = ColumnMapping(columns={"timestamp": "t", "power": "p", "irradiance": "g"},
                      leakage={"Isc": {"rules": ["corr"], "reason": "r"}})
    assert m.excluded_columns == ["Isc"]
    with pytest.raises(KeyError):
        m.acknowledge_not_leakage("Voc")
    m.acknowledge_not_leakage("Isc")
    assert m.excluded_columns == [] and m.leakage_overrides == ["Isc"]


# --------------------------------------------------------------------------- reduced feature sets
def test_missing_wind_gives_a_reduced_feature_set_without_imputation(cleaned):
    from src.features import build_conditional_matrix, build_forecast_matrix, conditional_features
    df = cleaned[0].drop(columns=["wind_speed"])
    X, _, names = build_conditional_matrix(df, "env_time")
    assert "wind_speed" not in names and X.notna().all().all()
    assert names == [n for n in build_conditional_matrix(cleaned[0], "env_time")[2] if n != "wind_speed"]
    Xf, _, fnames = build_forecast_matrix(df, 30)
    assert "wind_speed" not in fnames and "temp_delta" in fnames
    with pytest.raises(ValueError, match="wind_speed"):
        conditional_features(df.head(3), "env", features=["irradiance", "wind_speed"])
    no_temp = cleaned[0].drop(columns=["module_temp"])
    names_nt = build_conditional_matrix(no_temp, "env")[2]
    assert not {"module_temp", "temp_delta", "gt_x_temp"} & set(names_nt)


def test_cleaning_works_without_optional_columns(bundled):
    from src.clean import clean, frozen_limits
    df, mapping = bundled
    # Full year: conditioning the ratio rule on AIR temperature (weaker proxy) flags more rows
    # (722 vs 439 ratio flags) but stays under the 5 % abort guard; on a 2-month subset it trips the
    # guard (5.9 %), which is the guard working as designed rather than silently over-flagging.
    reduced = df.drop(columns=["wind_speed", "module_temp"])
    out, report = clean(reduced, mapping, frozen_limits("hit_2010"))
    assert len(out) == len(reduced)
    notes = {n["rule"]: n for n in report.notes}
    assert notes["temp_inversion_midday"]["skipped"] and notes["ratio_anomaly"]["conditioned_on"] == "ambient_temp"
    assert report.flagged_counts["null_target"] == 171


# --------------------------------------------------------------------------- profiler
def test_profile_reports_mapping_units_leakage_and_verdict(raw_df):
    from src.profiler import profile_dataset
    df = _days(raw_df, 30).assign(Pmax=lambda d: d["Pmax"] / 1000)
    p = profile_dataset(df, name="synthetic")
    assert p.mapping["columns"]["power"] == "Pmax" and p.units["power"] == "kW"
    assert any("kW" in d for d in p.verdict["pending_decisions"])
    assert set(p.leakage) == {"Isc", "Voc", "Ipmax", "Vpmax"}
    assert p.verdict["usable_for"]["cleaning"] and p.verdict["usable_for"]["training"]
    assert p.derived_domain["irradiance"]["min"] >= 100 and p.night_rows["n_rows"] == 0
    assert p.sampling["dominant_minutes"] == CFG.SAMPLING_MINUTES


# --------------------------------------------------------------------------- flag-rate guard
def test_short_history_cleans_with_a_warning_and_broken_limits_still_abort(bundled):
    from src.clean import CleaningAbort, clean, cleaning_limits, frozen_limits
    df, mapping = bundled
    frozen = frozen_limits("hit_2010")                                          # that site's frozen rule version
    short = df.loc[df["timestamp"] < "2010-02-10"].reset_index(drop=True)       # 40 winter days: ~5.6 % flagged
    out, report = clean(short, mapping, frozen)
    assert len(out) == len(short)
    assert any(n["rule"] == "flag_rate_warning" for n in report.notes)
    big = df.assign(power=df["power"] * 25)                                     # a 5 kW plant ...
    with pytest.raises(CleaningAbort):
        clean(big, mapping, frozen)                                            # ... under another plant's frozen limits
    own = cleaning_limits(205.0 * 25, sampling_minutes=10, inversion_hours=frozen["inversion_hours"])
    out, report = clean(big, mapping, own)                                      # its own capacity: cleans, no abort
    assert report.flagged_counts.get("bound_violation:power", 0) == 0
