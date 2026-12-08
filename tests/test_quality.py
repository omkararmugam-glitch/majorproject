"""Train on what survives: imperfect data produces a model, and what was lost reaches its uncertainty
(src.quality, src.models.conformal_by_regime, src.predict, src.interval_runtime, src.evidence.quality_evidence)."""
import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import CFG
from tests.fixtures.synthetic import SITE_B, generate

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "SYNTHETIC_ambiguous_test.xlsx"
C = SITE_B.columns


@pytest.fixture
def registry(tmp_path, monkeypatch):
    import src.registry as R
    from src.predict import _model
    monkeypatch.setattr(R, "CFG", dataclasses.replace(CFG, MODELS_DIR=tmp_path / "models"))
    _model.cache_clear()
    yield R
    _model.cache_clear()


def _ingest(raw, sid, registry):
    from src.ingestion.graph import run
    from src.ingestion.train import train_and_register
    st = run(raw, f"{sid}.csv")
    assert st["result"]["status"] == "ok", st["result"].get("refusal")
    return st, train_and_register(st, sid, name=sid)


def _days(df, n):
    t = pd.to_datetime(df[C["time"]])
    return df.loc[t < t.min().normalize() + pd.Timedelta(days=n)].reset_index(drop=True)


# --------------------------------------------------------------------------- the derived threshold
def test_the_minimum_is_derived_from_alpha_not_chosen():
    from src.quality import calibration_requirement
    assert calibration_requirement(0.10) == 9            # (1 - 0.10) / 0.10
    assert calibration_requirement(0.20) == 4
    assert calibration_requirement(0.05) == 19
    assert not hasattr(CFG, "MIN_TRAIN_DAYS")             # no fixed row or day count is left


def test_split_conformal_has_no_interval_below_the_requirement_instead_of_a_capped_one():
    from src.models import conformal_by_regime, conformal_quantiles
    rng = np.random.default_rng(0)
    y = rng.normal(500, 20, 60)
    pred = y + rng.normal(0, 5, 60)
    gt = np.r_[np.full(52, 450.0), np.full(8, 950.0)]   # 52 rows at 300-600, 8 at 900+
    halves, n = conformal_by_regime(y, pred, gt)
    assert n["900+"] == 8 and halves["900+"] is None     # 8 < 9: no finite quantile exists
    assert halves["300-600"] == pytest.approx(conformal_quantiles(y, pred, gt)["300-600"])   # same level otherwise
    assert conformal_quantiles(y, pred, gt)["900+"] is not None            # the frozen helper is unchanged


# --------------------------------------------------------------------------- 1 + 3: the record trains and says what it lost
def test_the_ambiguous_fixture_trains_and_reports_what_was_excluded(registry):
    raw = pd.read_excel(FIXTURE, sheet_name="data")
    st, out = _ingest(raw, "synth_q", registry)
    assert out["summary"] and out["model_rung"].startswith("full")           # a model, not a refusal
    rec = registry.site_metadata("synth_q")["quality"]["conditional_env"]
    # every ingested row is accounted for: night (not modelled), trained, or excluded with its reason
    assert rec["rows_ingested"] == 342
    assert rec["rows_ingested"] == rec["rows_night"] + rec["rows_trained"] + rec["rows_quarantined"]["total"]
    why = rec["rows_quarantined"]["by_reason"]
    assert why["intake: duplicate timestamp (the first row at that time is kept)"] == 3
    assert any(k.startswith("cleaning: null_target") for k in why)
    assert rec["rows_imputed"] > 0 and rec["values_imputed"]                 # gap-filled inputs did not stop it
    assert rec["repairs_applied"]["by_type"] == {"Mixed temperature units": 1}
    assert {"column": "Array_ID", "reason": "constant: carries no information"} in rec["columns_dropped"]
    for k in ("rows_ingested", "rows_trained", "rows_imputed", "rows_quarantined", "repairs_applied",
              "columns_dropped", "features_absent", "domain_coverage", "rule_version"):
        assert k in rec
    from src.models import load_model
    meta = load_model("conditional_env", "synth_q")[1]
    assert meta["quality"]["rows_trained"] == rec["rows_trained"]           # stored with the model itself
    # the expected error is measured on the surviving rows' own hold-out, and nowhere else
    assert meta["test_metrics"]["mae"] == rec["expected_error"]["mae_w"]
    assert meta["test_metrics"]["n"] == rec["rows_held_out"]


# --------------------------------------------------------------------------- 2: quality reaches the uncertainty
@pytest.fixture(scope="module")
def thinned(tmp_path_factory):
    """Site B, 30 days. In 600-900 W/m², 80 % of the targets are missing (mostly excluded: a hole in the domain).
    At 900+ the record simply holds 4 measurements, all clean: inside the domain, too few to calibrate there."""
    raw = _days(generate(SITE_B), 30)
    g, p = raw[C["poa"]], raw[C["power"]].astype(float)
    rng = np.random.default_rng(5)
    mid = np.flatnonzero(g.between(600, 900).to_numpy())
    p.iloc[rng.choice(mid, int(0.8 * len(mid)), replace=False)] = np.nan
    raw[C["power"]] = p
    hi = np.flatnonzero((g >= 900).to_numpy())
    return raw.drop(index=raw.index[hi[4:]]).reset_index(drop=True)


def test_a_mostly_excluded_regime_is_outside_the_domain_and_a_thin_one_has_no_interval(registry, thinned):
    from src.contracts import OODReason
    from src.interval_runtime import annotate
    from src.predict import predict_conditional
    from src.verify.interval import info_from, verify_world
    _ingest(thinned, "thin_q", registry)
    rec = registry.site_metadata("thin_q")["quality"]["conditional_env"]
    assert [x["regime"] for x in rec["domain_exclusions"]] == ["600-900"]
    assert rec["domain_coverage"]["share"] < 1
    assert "900+" in rec["calibration"]["regimes_without_interval"]
    # a prediction in the excluded regime is declined like any other out-of-domain input
    r = predict_conditional(750.0, 45.0, 25.0, 2.0, site_id="thin_q")
    assert r.predicted_pmax is None and OODReason.REGIME_EXCLUDED in r.ood_reasons
    # in the thin regime: a number and its measured error, but no interval; A7 fires through the existing rule
    r = predict_conditional(920.0, 50.0, 25.0, 2.0, site_id="thin_q")
    assert r.predicted_pmax is not None and r.prediction_interval is None and r.expected_mae is not None
    iv = annotate(r)
    assert iv["finite"] is False and iv["ess"] < iv["ess_threshold"] == 9
    from src.evidence import Evidence, EvidenceType
    from src.verify.extract_claims import Claim
    ev = Evidence("M1", EvidenceType.MODEL, "x", "m", raw={"_interval": iv})
    claim = Claim(claim_id="c1", text=f"The model predicts {r.predicted_pmax:.1f} W.", cited=["M1"],
                  type="NUMERICAL", numbers=[f"{r.predicted_pmax:.1f}"])
    assert verify_world(claim, info_from(ev)).verdict == "A7_NO_VALID_INTERVAL"
    # where calibration is adequate the interval exists, and its ESS is the regime's own clean count
    r = predict_conditional(450.0, 35.0, 25.0, 2.0, site_id="thin_q")
    assert r.prediction_interval is not None and annotate(r)["ess"] >= 9


def test_the_quality_record_is_data_evidence_for_every_prediction_of_that_model(registry, thinned):
    from src.evidence import EvidenceType, quality_evidence
    from src.predict import predict_conditional
    _ingest(thinned, "thin_q2", registry)
    r = predict_conditional(450.0, 35.0, 25.0, 2.0, site_id="thin_q2")
    q = quality_evidence(r.model_name)
    assert q is not None and q.type is EvidenceType.DATA
    assert "trained on" in q.content and "excluded" in q.content and "600-900 W/m²" in q.content
    assert q.raw["rows_trained"] > 0
    assert quality_evidence("conditional_env@hit_2010") is None             # trained before records: nothing invented


# --------------------------------------------------------------------------- 1: an unrepairable optional column
def test_an_unrepairable_optional_column_is_dropped_and_the_model_trains_without_it(registry):
    raw = _days(generate(SITE_B), 30)
    # a miscalibrated air-temperature sensor: its values read as °F, but neither °F nor °C meets the module
    # temperature at night (they converge there), so no repair fits. (Half the days in °F would be REPAIRED.)
    raw[C["tamb"]] = (raw[C["tamb"]] * 2 + 50).round(2)
    st, out = _ingest(raw, "drop_q", registry)
    units = next(d for d in st["result"]["defects"] if d["defect"] == "Mixed units in one column")
    assert "column dropped from the features" in units["detail"]
    assert out["summary"]                                 # trained
    rec = registry.site_metadata("drop_q")["quality"]["conditional_env"]
    assert any(d["column"] == "ambient_temp" and d["reason"].startswith("unrepairable") for d in rec["columns_dropped"])
    assert {"feature": "ambient_temp", "reason": next(d["reason"] for d in rec["columns_dropped"]
                                                      if d["column"] == "ambient_temp")} in rec["features_absent"]
    assert "ambient_temp" not in rec["inputs"] and "module_temp" in rec["inputs"]
    assert not [k for k in rec["rows_quarantined"]["by_reason"] if "air_temp" in k]    # no row lost to the column
    from src.quality import headline
    assert "no ambient-temp feature" in headline(rec)


# --------------------------------------------------------------------------- 4: when it still cannot train
def test_no_regime_with_enough_clean_rows_falls_to_the_physics_chain_and_says_so(registry):
    raw = _days(generate(SITE_B), 20)
    g, p = raw[C["poa"]], raw[C["power"]].astype(float)
    keep = np.zeros(len(raw), bool)
    for lo, hi in ((1, 100), (100, 300), (300, 600), (600, 900), (900, 2000)):   # 6 rows with a target per regime
        keep[np.flatnonzero(g.between(lo, hi, inclusive="left").to_numpy())[:6]] = True
    p[~keep & (g > 0).to_numpy()] = np.nan
    raw[C["power"]] = p
    from src.ingestion.graph import run
    from src.ingestion.train import train_and_register
    st = run(raw, "starved.csv")
    assert st["result"]["status"] == "ok"                 # no fixed minimum refuses it at Clean
    out = train_and_register(st, "starved_q", name="starved")
    assert out["summary"] is None and out["model_rung"].startswith("PVWatts physics chain")
    meta = registry.site_metadata("starved_q")
    assert "no regime retains enough clean rows to calibrate an interval" in meta["cannot_train"]
    assert "needs 9" in meta["cannot_train"] and "physics chain is available" in meta["cannot_train"]
    assert (registry.site_dir("starved_q") / "pvwatts_physics.json").exists()


def test_the_threshold_moves_with_alpha(thinned):
    from src.quality import training_signal
    clean = pd.DataFrame({CFG.TIME_COL: pd.date_range("2020-06-01 10:00", periods=40, freq="6h"),
                          "irradiance": 450.0, "power": 100.0, "is_trainable": True})
    assert training_signal(clean, alpha=0.5)["needs"] == 1
    assert training_signal(clean, alpha=0.01)["needs"] == 99
    assert not training_signal(clean, alpha=0.01)["allowed"]


# --------------------------------------------------------------------------- 5: what the user sees
def _outcomes_page():
    import streamlit as st

    from app.components import quality
    base = {"rows_ingested": 18581, "rows_night": 0, "rows_daylight": 18581, "rows_trained": 17240,
            "rows_held_out": 2700, "rows_imputed": 0, "values_imputed": {},
            "rows_quarantined": {"total": 1341, "by_reason": {"cleaning: ratio_low": 1341}},
            "repairs_applied": {"total": 3, "rows": 40, "by_type": {"Mixed temperature units": 3}},
            "columns_dropped": [], "domain_exclusions": [], "rule_version": "auto-1/survivors-1",
            "domain_coverage": {"share": 0.86, "rows_inside": 1, "rows_observed": 1, "inputs": []},
            "calibration": {"needs": 9, "rows_by_regime": {"100-300": 400}, "regimes_without_interval": []},
            "expected_error": {"mae_w": 7.1, "measured_on": "2700 held-out surviving rows"}}
    full = {**base, "features_absent": [{"feature": "wind_speed", "reason": "not in this record"}]}
    reduced = {**base, "features_absent": [{"feature": "module_temp", "reason": "not in this record"}]}
    quality.render(full, "s20_rev205")
    quality.render(reduced, "s20_rev205")
    quality.cannot_train("x", "Cannot train: after repair, no regime retains enough clean rows to calibrate an "
                              "interval (best regime: 300-600 W/m², 6 rows, needs 9). The physics chain is available "
                              "and needs no training.")
    st.session_state["_rendered"] = True


def test_the_three_outcomes_read_as_facts_not_warnings():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_function(_outcomes_page).run()
    assert not at.exception, [e.value for e in at.exception]
    html = "\n".join(n.proto.body for n in at.get("html"))
    assert ("s20_rev205 — trained on 17,240 of 18,581 rows · 1,341 excluded · 3 repairs · no wind-speed feature"
            " · domain covers 86%") in html                               # the spec's line, verbatim
    assert "Reduced model: no module temperature (not in this record), so no thermal term." in html
    assert "MAE 7.10 W, measured on 2700 held-out surviving rows." in html
    assert "card-ok" in html and "card-caution" not in html                 # a fact about the model, not a warning
    assert "Cannot train" in html and "best regime: 300-600 W/m², 6 rows, needs 9" in html and "card-refused" in html
    assert [b.label for b in at.button] == ["Use the physics chain"]
    assert [e.label for e in at.expander] == ["what was excluded and why"] * 2
