"""The repair ladder (src.cleaning.repair): detect -> propose -> TEST against the data -> apply only on a pass.

Every defect is built into a SYNTHETIC site (tests/fixtures/synthetic.py), which shares nothing with any registered
site, so the repaired values can be checked against the values before the defect was injected."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.cleaning import repair as R
from src.ingestion import graph as G
from tests.fixtures.synthetic import SITE_A, SITE_B, generate

ROOT = Path(__file__).resolve().parents[1]
AMBIGUOUS = ROOT / "tests" / "fixtures" / "SYNTHETIC_ambiguous_test.xlsx"


@pytest.fixture(scope="module")
def site_b() -> pd.DataFrame:
    return generate(SITE_B)


def _days(df, i, j, col="datetime"):
    d = df[col].dt.normalize()
    d0 = d.min()
    return d.between(d0 + pd.Timedelta(days=i), d0 + pd.Timedelta(days=j))


def _run(df, **kw):
    st = G.run(df, "SYNTHETIC_case", **kw)
    return st, st["result"]


def _rec(r, defect, outcome=None):
    hits = [x for x in r["repairs"] if x["defect"] == defect and (outcome is None or x["outcome"] == outcome)]
    assert hits, (defect, outcome, [(x["defect"], x["outcome"], x["detail"]) for x in r["repairs"]])
    return hits[0]


def _assert_passed(x):
    assert x["outcome"] == "repaired"
    assert x["after"] <= x["threshold"] < x["before"], x
    assert x["margin"] == pytest.approx(x["threshold"] - x["after"], abs=1e-3)
    assert x["evidence_type"] == "DATA" and x["test"] and x["threshold_from"]


# --------------------------------------------------------------------------- mixed temperature units
@pytest.fixture(scope="module")
def fahrenheit_day(site_b):
    x = site_b.copy()
    s = _days(x, 30, 30)
    x.loc[s, "air_temp"] = x.loc[s, "air_temp"] * 9 / 5 + 32
    return x, s


def test_fahrenheit_day_is_converted_and_lands_on_the_neighbouring_days(site_b, fahrenheit_day):
    x, s = fahrenheit_day
    st, r = _run(x)
    assert r["status"] == "ok"
    rec = _rec(r, R.TEMP_UNITS, "repaired")
    _assert_passed(rec)
    assert rec["rows"] == int(s.sum()) and rec["column"] == "air_temp" and rec["repair"].startswith("°F → °C")
    assert "same hours on" in rec["detail"] and "σ" in rec["detail"]
    fixed = st["fixed"].set_index("datetime")["air_temp"]
    truth = site_b.set_index("datetime")["air_temp"]
    np.testing.assert_allclose(fixed.loc[truth.index[s.to_numpy()]], truth[s.to_numpy()], atol=1e-9)


def test_a_conversion_that_fails_its_test_is_quarantined_not_applied(site_b):
    x = site_b.copy()
    s = _days(x, 30, 30)
    x.loc[s, "air_temp"] = x.loc[s, "air_temp"] * 9 / 5 + 47       # no candidate conversion explains it
    st, r = _run(x)
    assert r["status"] == "ok"                                      # the dataset still processes
    rec = _rec(r, R.TEMP_UNITS, "quarantined")
    assert rec["after"] > rec["threshold"] and rec["rows"] == int(s.sum())
    q = st["intake"].quarantine_frame()
    assert (q["quarantine_reason"].str.contains("Mixed temperature units")).sum() == int(s.sum())


def test_thresholds_are_derived_from_the_column_itself(site_b):
    """The same defect in a noisier column gets a different (looser) spread: nothing is a fixed cut-off."""
    outs = []
    for noise in (0.0, 1.5):
        x = site_b.copy()
        x["air_temp"] = x["air_temp"] + np.random.default_rng(0).normal(0, noise, len(x))
        s = _days(x, 30, 30)
        x.loc[s, "air_temp"] = x.loc[s, "air_temp"] * 9 / 5 + 32
        outs.append(_rec(_run(x)[1], R.TEMP_UNITS, "repaired"))
    assert outs[0]["threshold"] != outs[1]["threshold"]
    assert outs[0]["before"] > outs[1]["before"]                    # the same °F day, measured in each column's spread


# --------------------------------------------------------------------------- mixed power or irradiance scale
@pytest.mark.parametrize("column,factor", [("p_ac", 1e-3), ("poa_global", 1e-3)])
def test_a_subset_on_a_second_scale_is_rescaled_in_the_column_that_moved(site_b, column, factor):
    x = site_b.copy()
    s = _days(x, 40, 44)
    x.loc[s, column] *= factor
    st, r = _run(x)
    rec = _rec(r, R.MIXED_SCALE, "repaired")
    _assert_passed(rec)
    assert rec["column"] == column                                  # the ratio alone cannot say which: continuity does
    fixed = st["fixed"].set_index("datetime")[column]
    truth = site_b.set_index("datetime")[column]
    np.testing.assert_allclose(fixed.loc[truth.index[s.to_numpy()]], truth[s.to_numpy()], rtol=1e-9)


def test_a_scale_no_candidate_explains_is_quarantined(site_b):
    x = site_b.copy()
    s = _days(x, 40, 44)
    x.loc[s, "p_ac"] /= 300
    _, r = _run(x)
    assert r["status"] == "ok"
    rec = _rec(r, R.MIXED_SCALE, "quarantined")
    assert rec["after"] > rec["threshold"]


def test_an_unrepairable_required_column_still_refuses(site_b):
    """Power in W and kW on alternate days: each half is consistent with itself, so neither is a reference for the
    other and no conversion separates them. This cannot be fixed: refused."""
    x = site_b.copy()
    alt = (x["datetime"].dt.normalize() - x["datetime"].dt.normalize().min()).dt.days % 2 == 1
    x.loc[alt, "p_ac"] /= 1000
    _, r = _run(x)
    assert r["status"] == "refused"
    assert r["refusal"]["rule"] == "Mixed units in one column"
    assert "no conversion can be tested" in r["refusal"]["detail"] and "p_ac" in r["refusal"]["detail"]
    assert _rec(r, R.MIXED_SCALE)["outcome"] == "refused"


@pytest.mark.skipif(not AMBIGUOUS.exists(), reason="fixture not present")
def test_the_constructed_unrepairable_fixture_refuses():
    raw = pd.read_excel(AMBIGUOUS, sheet_name="data")
    p = pd.to_numeric(raw["P_max_W"], errors="coerce")
    alt = raw["Date_Time"].dt.day % 2 == 1
    raw["P_max_W"] = p.where(~alt, p / 1000)
    _, r = _run(raw)
    assert r["status"] == "refused" and r["refusal"]["rule"] == "Mixed units in one column"


# --------------------------------------------------------------------------- whole column on the wrong scale
def test_whole_power_column_rescaled_against_a_stated_capacity(site_b):
    x = site_b.assign(capacity_w=SITE_B.capacity_w, p_ac=site_b["p_ac"] * 1000)
    _, r = _run(x)
    rec = _rec(r, R.WHOLE_SCALE, "repaired")
    lo, hi = __import__("src.physics", fromlist=["x"]).PR_MEDIAN_PLAUSIBLE
    assert lo <= rec["after"] <= hi and rec["repair"].endswith("10^-3")


def test_whole_column_without_a_stated_capacity_is_not_testable_and_nothing_is_applied(site_b):
    _, r = _run(site_b.assign(p_ac=site_b["p_ac"] / 1000))     # read as kW from values: no capacity to test it
    rec = _rec(r, R.WHOLE_SCALE)
    assert rec["outcome"] == "not testable" and "unconfirmed" in rec["detail"]


# --------------------------------------------------------------------------- swapped temperatures
def test_module_and_ambient_swapped_on_some_days_are_swapped_back(site_b):
    x = site_b.copy()
    s = _days(x, 20, 24)
    x.loc[s, ["module_temp", "air_temp"]] = x.loc[s, ["air_temp", "module_temp"]].to_numpy()
    st, r = _run(x)
    _assert_passed(_rec(r, R.SWAP, "repaired"))
    np.testing.assert_allclose(st["fixed"]["module_temp"].to_numpy(), site_b["module_temp"].to_numpy())


# --------------------------------------------------------------------------- sign flips
def test_a_sign_flipped_subset_is_negated(site_b):
    x = site_b.copy()
    s = _days(x, 50, 51)
    x.loc[s, "p_ac"] *= -1
    st, r = _run(x)
    rec = _rec(r, R.SIGN, "repaired")
    assert rec["after"] <= rec["threshold"] and rec["column"] == "p_ac"
    assert (st["fixed"]["p_ac"] >= 0).all()


def test_one_negative_reading_is_not_called_a_flip(site_b):
    x = site_b.copy()
    i = x.index[x["poa_global"] > 600][:2]
    x.loc[i, "p_ac"] *= -1
    _, r = _run(x)
    rec = _rec(r, R.SIGN, "quarantined")
    assert f"fewer than {R.MIN_ROWS} rows" in rec["detail"]


# --------------------------------------------------------------------------- cumulative energy
def test_a_cumulative_meter_is_differenced(site_b):
    x = site_b.assign(p_ac=site_b["p_ac"].cumsum())                # hourly Wh meter
    st, r = _run(x)
    rec = _rec(r, R.CUMULATIVE, "repaired")
    assert rec["after"] > rec["threshold"] and rec["after"] > rec["before"]
    np.testing.assert_allclose(st["fixed"]["p_ac"].iloc[1:].to_numpy(), site_b["p_ac"].iloc[1:].to_numpy(), atol=1e-6)


# --------------------------------------------------------------------------- clock
def test_daylight_saving_span_is_shifted_back():
    a = generate(SITE_A)
    x = a.copy()
    d = x["Timestamp"].dt.normalize()
    s = d.between(pd.Timestamp("2021-02-10"), pd.Timestamp("2021-04-10"))
    x.loc[s, "Timestamp"] += pd.Timedelta(hours=1)
    _, r = _run(x)
    rec = _rec(r, R.DST, "repaired")
    _assert_passed(rec)
    assert "(+1 h)" in rec["detail"] and "(−1 h)" in rec["detail"]


def test_a_naive_clock_offset_is_recorded_against_stated_coordinates(site_b):
    st, r = _run(site_b.assign(latitude=SITE_B.lat, longitude=SITE_B.lon))
    rec = _rec(r, R.CLOCK, "repaired")
    assert rec["after"] <= rec["threshold"] and "UTC-6" in rec["repair"]
    assert st["intake"].clock_offset_hours == SITE_B.utc_offset
    loc = next(x for x in r["ladders"] if x["ladder"] == "location")
    assert loc["value"]["utc_offset_hours"] == SITE_B.utc_offset


def test_a_clock_error_against_a_stated_zone_is_shifted(site_b):
    x = site_b.assign(latitude=SITE_B.lat, longitude=SITE_B.lon)
    x["datetime"] = (x["datetime"] + pd.Timedelta(hours=1)).dt.tz_localize("Etc/GMT+6")
    _, r = _run(x)
    rec = _rec(r, R.CLOCK, "repaired")
    assert "-1 h" in rec["repair"] and rec["rows"] == len(x)


def test_without_coordinates_the_clock_is_not_testable(site_b):
    _, r = _run(site_b)
    assert _rec(r, R.CLOCK)["outcome"] == "not testable"


# --------------------------------------------------------------------------- raw-file repairs
def test_decimal_commas_are_reparsed_and_header_rows_dropped(site_b):
    from src.cleaning.intake import intake_raw
    x = site_b.copy().astype(object)
    s = _days(site_b, 10, 12)
    x.loc[s, "wind_speed"] = site_b.loc[s, "wind_speed"].map(lambda v: f"{v:.2f}".replace(".", ","))
    hdr = pd.DataFrame([{c: c for c in site_b.columns}] * 2)
    x = pd.concat([x.iloc[:500], hdr, x.iloc[500:]], ignore_index=True)
    out, res = intake_raw(x)
    recs = {r["defect"]: r for r in res.repairs}
    assert recs[R.DECIMAL]["outcome"] == "repaired" and recs[R.DECIMAL]["rows"] == int(s.sum())
    assert recs[R.HEADER]["outcome"] == "repaired" and recs[R.HEADER]["rows"] == 2
    assert len(out) == len(site_b)
    np.testing.assert_allclose(pd.to_numeric(out["wind_speed"]).to_numpy(), site_b["wind_speed"].round(2).to_numpy())


def test_an_ambiguous_comma_with_nothing_to_test_against_is_not_guessed():
    from src.cleaning.intake import intake_raw
    df = pd.DataFrame({"x": ["1,234", "2,500", "3,750"] * 2})
    _, res = intake_raw(df)
    rec = next(r for r in res.repairs if r["defect"] == R.DECIMAL)
    assert rec["outcome"] == "quarantined" and "ambiguous" in rec["detail"]


# --------------------------------------------------------------------------- revert, clean files, evidence, no LLM
def test_reverting_a_repair_reruns_with_it_disabled_and_quarantines_its_rows(fahrenheit_day):
    x, s = fahrenheit_day
    rid = "temperature_units:air_temp"
    st, r = _run(x, disabled_repairs=[rid])
    rec = next(y for y in r["repairs"] if y["id"] == rid)
    assert rec["outcome"] == "reverted" and r["disabled_repairs"] == [rid]
    assert r["repair_summary"]["applied"] == 0 and r["repair_summary"]["reverted"] == 1
    assert r["quarantined_rows"] >= int(s.sum())


def test_a_file_with_no_defect_gets_no_repair(site_b):
    _, r = _run(site_b)
    assert r["repair_summary"]["applied"] == 0 and r["repair_summary"]["quarantined"] == 0
    assert {x["defect"] for x in r["repairs"]} == set(R.DEFECTS)         # every defect looked for, zero included


def test_repairs_are_data_evidence_and_the_recorded_arithmetic_verifies(fahrenheit_day):
    from src.evidence import EvidenceType, from_repair, verify_repair
    _, r = _run(fahrenheit_day[0])
    rec = _rec(r, R.TEMP_UNITS, "repaired")
    e = from_repair(rec, 1, "s")
    assert e.type is EvidenceType.DATA and "temperature_units:air_temp" in e.source_ref
    assert verify_repair(e)
    tampered = from_repair({**rec, "after": rec["threshold"] + 1}, 1, "s")
    assert not verify_repair(tampered)


def test_no_llm_proposes_tests_or_approves_a_repair(fahrenheit_day, monkeypatch):
    """By search: the repair path imports nothing that reaches a model. By running it: every LLM entry point raises."""
    for f in ("src/cleaning/repair.py", "src/cleaning/intake.py", "src/ingestion/graph.py"):
        text = (ROOT / f).read_text(encoding="utf-8")
        assert not re.search(r"\b(import|from)\s+(src\.llm|src\.llm_budget|src\.agents|anthropic|openai)\b", text), f
        assert "llm.complete" not in text and "chat(" not in text, f
    import src.llm as llm

    def refuse(*a, **k):
        raise AssertionError("an LLM was called on the repair path")
    monkeypatch.setattr(llm, "generate", refuse)                     # the one entry point to a model (src/llm.py)
    monkeypatch.setattr(llm, "available", refuse)
    _, r = _run(fahrenheit_day[0])
    assert r["llm_calls"] == 0 and _rec(r, R.TEMP_UNITS, "repaired")["column"] == "air_temp"


def test_the_result_line_carries_the_repair_count():
    from app.components.upload_chain import repair_line
    ds = {"ingest": {"result": {"repair_summary": {"applied": 3, "reverted": 0}, "quarantined_rows": 12}}}
    assert repair_line(ds) == ["3 repairs applied · 12 rows quarantined"]
    ds["ingest"]["result"]["repair_summary"] = {"applied": 1, "reverted": 1}
    ds["ingest"]["result"]["quarantined_rows"] = 1
    assert repair_line(ds) == ["1 repair applied · 1 row quarantined · 1 reverted"]
