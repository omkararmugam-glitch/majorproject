"""The cleaning layer: one implementation, provenance, frozen rules, the inference stage, quarantine and A8."""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import CFG

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def archive(monkeypatch, tmp_path):
    monkeypatch.setenv("SOLAR_ACTIVITY_DB", str(tmp_path / "activity.db"))


# --------------------------------------------------------------------------- one implementation
def test_the_2010_cleaner_output_content_is_identical_to_the_committed_artifact():
    """Content hash is the check; the parquet FILE hash is informational (it changes with the pyarrow version)."""
    import warnings

    from src.cleaning.equivalence import rerun_frozen
    r = rerun_frozen("hit_2010")                                       # the raw workbook through the moved cleaner
    assert r["identical_content"] and r["rows"] == 18581
    if not r["identical_bytes"]:
        warnings.warn("informational: the re-cleaned parquet's FILE sha256 differs from the committed artifact "
                      "(expected when pyarrow is not 17.0.0); its content hash matches", stacklevel=1)


def test_src_clean_is_an_alias_with_no_rules():
    import src.clean
    import src.cleaning.record
    assert src.clean is src.cleaning.record
    text = (ROOT / "src" / "clean.py").read_text(encoding="utf-8")
    assert "def " not in text and "_add_flag" not in text


def test_no_cleaning_rule_references_a_model_output():
    for f in (ROOT / "src" / "cleaning").glob("*.py"):
        code = "\n".join(ln for ln in f.read_text(encoding="utf-8").splitlines()
                         if not ln.strip().startswith(("#", '"', "'")))
        for bad in ("load_model", ".predict(", "src.predict", "src.models", "oof", "residual"):
            assert bad not in code, (f.name, bad)


# --------------------------------------------------------------------------- provenance
def test_training_accepts_measured_only_and_never_predicted():
    from src.cleaning.provenance import Provenance, ProvenanceError
    from src.features import build_conditional_matrix, build_forecast_matrix
    from src.clean import load_clean
    df = load_clean()
    assert (df["provenance"] == "MEASURED").all()
    build_conditional_matrix(df.head(400), "env")                           # measured: accepted
    for origin in (Provenance.PREDICTED, Provenance.FORECAST, Provenance.REANALYSIS, Provenance.IMPUTED):
        bad = df.head(400).assign(provenance=origin.value)
        with pytest.raises(ProvenanceError):
            build_conditional_matrix(bad, "env")
        with pytest.raises(ProvenanceError):
            build_forecast_matrix(bad, 30)
    one = df.head(400).copy()
    one.loc[one.index[5], "provenance"] = "PREDICTED"                       # a single predicted row is enough
    with pytest.raises(ProvenanceError, match="PREDICTED"):
        build_conditional_matrix(one, "env")
    with pytest.raises(ProvenanceError, match="no provenance"):
        build_conditional_matrix(df.head(400).drop(columns=["provenance"]), "env")


def test_model_reconstructed_targets_cannot_reach_training_or_cleaning_statistics():
    """The only earlier gap-fill (reconstruct_null_targets) is model output: tagged PREDICTED, it is refused."""
    from src.cleaning.provenance import Provenance, ProvenanceError, tag
    from src.clean import clean, load_clean
    from src.features import build_conditional_matrix
    df = load_clean().head(300)
    filled = tag(df.drop(columns=["provenance"]), Provenance.PREDICTED)
    with pytest.raises(ProvenanceError):
        build_conditional_matrix(filled, "env")
    with pytest.raises(ProvenanceError):
        clean(filled)


# --------------------------------------------------------------------------- frozen rules
def test_rules_are_frozen_and_never_re_derived():
    from src.cleaning import rules
    r = rules.load()
    assert r["version"] == "v1" and 1.0 < r["clear_sky_tolerance"]["value"] < 1.7
    assert r["domain"]["irradiance_min_w_m2"] == pytest.approx(100.0113)
    with pytest.raises(FileExistsError):
        rules.derive_v1()


# --------------------------------------------------------------------------- the stage
def _frame():
    t = pd.date_range("2026-06-15T00:00Z", periods=14, freq="h")
    ghi = np.array([20, 150, 350, 550, 700, 820, 900, 1900, 850, 700, 500, 300, 120, 0], float)
    df = pd.DataFrame({"time_utc": t, "ghi": ghi, "dhi": ghi * 0.3, "dni": ghi * 0.8, "temp_air": 30.0,
                       "wind_speed": 2.0, "cloud_cover": 20.0})
    df.loc[0, "ghi"] = -5
    df.loc[4, "temp_air"] = 75
    return t, pd.concat([df.drop(index=[9, 10, 2]), df.iloc[[3]]])


def test_stage_applies_every_rule_with_its_action():
    from src.cleaning.stage import clean_weather
    t, df = _frame()
    r = clean_weather(df, source="forecast", averaging="instant", lat=28.5, lon=77.25)
    q = r.record["hours_quarantined"]
    assert q["ghi_above_extraterrestrial"] == 1 and q["temp_air_out_of_range"] == 1
    assert q["duplicate (source, target_time, issue_time)"] == 1
    assert r.record["flags"]["negative_ghi_clamped"] == 1 and r.frame["ghi"].min() >= 0       # clamped, not dropped
    assert r.record["hours_imputed"] == 1 and r.record["hours_missing"] == 2                  # 1 filled; a 2-gap left
    imputed = r.frame[r.frame["provenance"] == "IMPUTED"]
    assert list(imputed["time_utc"]) == [t[2]] and imputed["impute_method"].iloc[0].startswith("linear")
    assert t[4] not in set(r.frame["time_utc"]) and t[7] not in set(r.frame["time_utc"])       # quarantined: not imputed
    assert r.record["rule_version"] == "v1" and all(x["rule_version"] == "v1" for x in r.quarantine)


def test_averaging_must_be_stated_and_cloud_edge_enhancement_is_flagged_not_capped():
    from src.cleaning.stage import clean_weather
    t = pd.date_range("2026-06-15T05:00Z", periods=3, freq="h")
    # 05:00 UTC: clear-sky 873, extraterrestrial horizontal ~1193 -> 1180 is enhancement (index 1.35), not impossible
    df = pd.DataFrame({"time_utc": t, "ghi": [1180.0, 900.0, 800.0]})
    with pytest.raises(ValueError, match="stated"):
        clean_weather(df, source="forecast", averaging=None, lat=28.5, lon=77.25)
    r = clean_weather(df, source="forecast", averaging="instant", lat=28.5, lon=77.25, site_id="hit_2010")
    assert r.frame["ghi"].max() == 1180.0 and not r.quarantine            # never capped at clear-sky
    assert r.frame["above_clear_sky_tolerance"].iloc[0]                   # v1's tolerance: fitted on THIS site
    # any other site: v1's fitted tolerance and its -10..60 degC / 0..40 m/s ranges are never borrowed
    other = clean_weather(df.assign(temp_air=-25.0), source="forecast", averaging="instant", lat=28.5, lon=77.25,
                          site_id="some_other_site")
    assert not other.frame["above_clear_sky_tolerance"].any() and not other.quarantine      # -25 degC is real
    assert "above_clear_sky_tolerance: could not run" in other.record["flags"]


def test_hour_mean_bound_uses_hour_mean_extraterrestrial():
    """A January sunrise hour: the midpoint sun is below the horizon, but the hour holds some sun. A small positive
    hour-mean GHI is possible and must not be quarantined (the midpoint rule would have quarantined it)."""
    from src.cleaning.stage import _sun, clean_weather
    end = pd.Timestamp("2026-01-15T02:00Z")                                # 06:30-07:30 IST
    mid_z, _ = _sun(pd.Series([end - pd.Timedelta(minutes=30)]), 28.5, 77.25)
    subs = pd.Series([end - pd.Timedelta(hours=1) + pd.Timedelta(minutes=5 * (i + 0.5)) for i in range(12)])
    z, e = _sun(subs, 28.5, 77.25)
    bound = float(np.mean(np.where(z < 90, e * np.cos(np.radians(np.minimum(z, 90))), 0)))
    assert mid_z[0] >= 90 and bound > 3                                    # the scenario is real
    ghi = round(bound * 0.8, 1)
    r = clean_weather(pd.DataFrame({"time_utc": [end], "ghi": [ghi]}), source="reanalysis",
                      averaging="preceding_hour", lat=28.5, lon=77.25)
    assert not r.quarantine
    r2 = clean_weather(pd.DataFrame({"time_utc": [end], "ghi": [bound * 3 + 5]}), source="reanalysis",
                       averaging="preceding_hour", lat=28.5, lon=77.25)
    assert r2.quarantine and r2.quarantine[0]["reason"] == "ghi_above_extraterrestrial"


def test_satellite_nulls_at_high_zenith_are_dropped_not_imputed_and_grid_change_is_a_new_series():
    from src.cleaning.stage import clean_weather
    t = pd.date_range("2026-06-14T22:00Z", periods=4, freq="h")          # 03:30-06:30 IST: night to dawn
    df = pd.DataFrame({"time_utc": t, "ghi": [np.nan, np.nan, 40.0, 200.0], "grid_lat": 28.5, "grid_lon": 77.25})
    r = clean_weather(df, source="satellite", averaging="instant", lat=28.5, lon=77.25)
    assert r.record["satellite_dropped_high_zenith"] >= 1 and r.record["hours_imputed"] == 0
    r2 = clean_weather(df.assign(grid_lat=28.55), source="satellite", averaging="instant", lat=28.5, lon=77.25)
    assert r.record["series_id"] != r2.record["series_id"]


def test_night_rows_are_kept_and_excluded_from_metrics():
    from src.cleaning.stage import clean_weather, metric_mask
    t = pd.date_range("2026-06-15T15:00Z", periods=6, freq="h")          # 20:30-01:30 IST
    r = clean_weather(pd.DataFrame({"time_utc": t, "ghi": 0.0}), source="forecast", averaging="instant",
                      lat=28.5, lon=77.25)
    assert len(r.frame) == 6 and r.frame["night"].all() and not r.frame["in_metrics"].any()
    assert not metric_mask([50, 500], [False, True]).any() and metric_mask([500], [False]).all()


# --------------------------------------------------------------------------- A8
def test_a8_fires_on_a_rejected_target_and_on_too_much_quarantine():
    from src.cleaning.stage import clean_weather
    t, df = _frame()
    r = clean_weather(df, source="forecast", averaging="instant", lat=28.5, lon=77.25)
    assert r.reject([t[2]]) is None
    assert r.reject([t[7]])["code"] == "A8_INPUT_DATA_REJECTED" and "extraterrestrial" in r.reject([t[7]])["reason"]
    assert r.reject([t[9]])["code"] == "A8_INPUT_DATA_REJECTED"
    bad = pd.DataFrame({"time_utc": t[:4], "ghi": [100.0, 5000.0, 5000.0, 200.0]})
    assert clean_weather(bad, source="forecast", averaging="instant", lat=28.5, lon=77.25).reject(None)["code"] \
        == "A8_INPUT_DATA_REJECTED"


def test_a8_abstention_is_distinct_from_a1():
    from src import abstain as AB
    from src.evidence import Evidence, EvidenceType
    a8 = {"code": "A8_INPUT_DATA_REJECTED", "reason": "target hour quarantined", "rule_version": "v1"}
    ev = Evidence("M1", EvidenceType.MODEL, "no prediction", "x", raw={"predicted_pmax": None, "ood_reasons": [],
                                                                      "fallback_reason": "input_data_rejected",
                                                                      "_cleaning": {"a8": a8}})
    a = AB.prediction_gate([ev])
    assert a.code == AB.A8 and a.route == "cleaning_layer" and a.detail["rule_version"] == "v1"
    ev1 = Evidence("M1", EvidenceType.MODEL, "no prediction", "x", raw={"predicted_pmax": None,
                                                                       "ood_reasons": ["gt_below_100"]})
    assert AB.prediction_gate([ev1]).code == AB.A1
    assert AB.A8 in AB.CODES and AB.A8 in AB.NEEDED


def test_day_ahead_returns_a8_when_the_target_hour_is_quarantined():
    from src.predict import FALLBACK_INPUT_REJECTED
    from tests.site_calls import predict_dayahead
    from src.weather import ForecastProvider

    class Bad(ForecastProvider):
        def raw(self, start, end):
            e = pd.date_range(pd.Timestamp(start) - pd.Timedelta(hours=5.5), periods=4, freq="h").floor("h")
            return pd.DataFrame({CFG.TIME_COL: e - pd.Timedelta(minutes=30) + pd.Timedelta(hours=5.5),
                                 "interval_end_utc": e, "shortwave_radiation": 9999.0, "diffuse_radiation": 100.0,
                                 "direct_normal_irradiance": 500.0, "temperature_2m": 30.0, "wind_speed_10m": 2.0})
    now = pd.Timestamp("2026-06-14 12:00", tz="UTC")
    r = predict_dayahead(pd.Timestamp("2026-06-15 12:00"), provider=Bad.for_site("hit_2010", issued=now.date()), now=now)
    assert r.predicted_pmax is None and r.fallback_reason == FALLBACK_INPUT_REJECTED
    assert r.cleaning["a8"]["code"] == "A8_INPUT_DATA_REJECTED"


# --------------------------------------------------------------------------- the record as evidence
def test_every_prediction_carries_its_cleaning_record_and_it_feeds_confidence():
    from src.confidence import compute
    from src.evidence import from_prediction
    from tests.site_calls import predict_conditional
    r = predict_conditional(800, 50, 32, 2, pd.Timestamp("2010-06-15 12:00"))
    assert r.cleaning["hours_requested"] == 1 and r.cleaning["rule_version"] == "v1"
    ev = from_prediction(r, 1, {"tool": "predict_conditional", "args": {}})
    assert ev.raw["_cleaning"]["provenance"] == "MEASURED"
    assert all("v1" not in n for n in ev.numbers())                     # the record is not a citable number
    c = compute([ev], [])["components"]["input_data"]
    assert c["applies"] and c["value"] == 1.0


# --------------------------------------------------------------------------- quarantine
def test_quarantine_is_never_deleted_or_edited_and_backfill_is_idempotent():
    from app.components import activity
    assert activity.backfill_record_quarantine("hit_2010") == 626 and activity.backfill_record_quarantine("hit_2010") == 0
    con = sqlite3.connect(activity.db_path(), isolation_level=None)
    for sql in ("DELETE FROM quarantine", "UPDATE quarantine SET reason = 'x'"):
        with pytest.raises(sqlite3.DatabaseError):
            con.execute(sql)


def test_an_older_store_is_migrated_not_recreated(tmp_path, monkeypatch):
    from app.components import activity
    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE predictions (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, site_id TEXT, "
                "mode TEXT, inputs TEXT, predicted_pmax REAL, interval_low REAL, interval_high REAL, expected_mae REAL, "
                "extrapolated INTEGER, in_domain INTEGER, ood_reasons TEXT, weather_source TEXT, model_name TEXT, "
                "model_version TEXT, actual_pmax REAL, actual_source TEXT)")
    con.execute("INSERT INTO predictions (ts, site_id) VALUES ('2026-01-01', 'hit_2010')")
    con.commit()
    con.close()
    monkeypatch.setenv("SOLAR_ACTIVITY_DB", str(db))
    assert activity.count_predictions("hit_2010") == 1                   # history survives
    assert activity.provenance_counts()["predictions"] == {"PREDICTED": 1}
    assert not list(tmp_path.glob("old.db.corrupt-*"))
