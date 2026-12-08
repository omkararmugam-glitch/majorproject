"""Production-grade behaviour: versioned history never rewritten or pooled; a read-only health surface that marks only
the abnormal; events recorded by a person, append-only, cited as coincidence and never as cause; comparisons that
label everything and refuse what the data cannot support; exports that keep their provenance.
All archive rows written here are SYNTHETIC, in a temporary activity store."""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SITE = "hit_2010"
T0 = pd.Timestamp("2010-06-10 02:00", tz="UTC")


@pytest.fixture()
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("SOLAR_ACTIVITY_DB", str(tmp_path / "activity.db"))
    from app.components import activity as A
    return A


def _rows(A, version, days=6, pred=150.0, start=T0):
    out = []
    for h in range(days * 24):
        t = start + pd.Timedelta(hours=h)
        if 2 <= t.hour <= 11:
            out.append(A.forecast_row(mode="replay", site_id=SITE, issue_time=t - pd.Timedelta(hours=1), target_time=t,
                                      model_name="SYNTHETIC", site_state="VALIDATED", weather_tier="1",
                                      predicted_w=pred, model_version=version, notes="SYNTHETIC test row"))
    return out


# --------------------------------------------------------------------------- 1. version-aware history
def test_a_retrain_writes_new_rows_and_never_touches_the_old(store):
    A = store
    v1 = _rows(A, "1.0.0")
    assert A.append_forecasts(v1) == len(v1)
    A.attach_forecast_actuals("replay", SITE, {r["target_time_utc"]: 129.0 for r in v1}, "SYNTHETIC")
    before = A.forecasts(SITE, "replay").copy()
    v2 = _rows(A, "1.0.0+r1", pred=140.0)                   # the SAME issue/target pairs under the new version
    assert A.append_forecasts(v2) == len(v2)                 # a backfill is new rows, never ignored as a duplicate
    assert A.append_forecasts(v2) == 0                       # and idempotent within its version
    after = A.forecasts(SITE, "replay")
    old = after[after["model_version"] == "1.0.0"].reset_index(drop=True)
    pd.testing.assert_frame_equal(old[["issue_time_utc", "target_time_utc", "predicted_w", "actual_w"]],
                                  before[["issue_time_utc", "target_time_utc", "predicted_w", "actual_w"]])
    with sqlite3.connect(A.db_path()) as con, pytest.raises(sqlite3.DatabaseError):
        con.execute("UPDATE forecasts SET predicted_w = 1 WHERE model_version = '1.0.0'")


def test_no_metric_pools_across_versions_and_the_boundary_is_named(store):
    from app.components import aggregates as AG
    A = store
    A.append_forecasts(_rows(A, "1.0.0", days=12))
    A.append_forecasts(_rows(A, "1.0.0+r1", days=12, pred=140.0, start=T0 + pd.Timedelta(days=12)))
    t = A.forecasts(SITE, "replay")
    A.attach_forecast_actuals("replay", SITE, {x: 129.0 for x in t["target_time_utc"].map(A.utc_iso)}, "SYNTHETIC")
    a = AG.aggregate(SITE, "replay", "day")
    assert a["pooled"] is False and a["versions"] == ["1.0.0", "1.0.0+r1"]
    assert [(b["from"], b["to"]) for b in a["boundaries"]] == [("1.0.0", "1.0.0+r1")]
    assert set(a["by_version"]) == {"1.0.0", "1.0.0+r1"} and a["metric_version"] == "1.0.0+r1"
    assert set(a["rows"]["model_version"]) == {"1.0.0", "1.0.0+r1"}
    assert a["rows"].groupby("period")["model_version"].nunique().max() == 1    # no period mixes two versions


def test_version_history_appends_and_the_frozen_site_is_never_retrained(tmp_path, monkeypatch):
    import dataclasses

    import src.registry as R
    from src.config import CFG
    from src.ingestion.train import _next_version, retrain_site
    monkeypatch.setattr(R, "CFG", dataclasses.replace(CFG, MODELS_DIR=tmp_path / "sites"))
    R.register_site("p", {"name": "p"})
    R.record_version("p", what="registered", version="1.0.0", why="first", after={"rated_capacity_w": 100})
    R.record_version("p", what="retrained", version="1.0.0+r1", why="test", before={"a": 1}, after={"a": 2})
    h = R.site_metadata("p")["version_history"]
    assert [x["version"] for x in h] == ["1.0.0", "1.0.0+r1"] and h[1]["before"] == {"a": 1}
    assert _next_version("1.0.0") == "1.0.1" and _next_version("1.0.9") == "1.0.10"
    assert _next_version("1.0.0+r1") == "1.0.1"                # a legacy label sorts between 1.0.0 and 1.0.1
    with pytest.raises(ValueError, match="frozen evaluation"):
        retrain_site(CFG.FROZEN_EVALUATION_SITE_ID, "no")


# --------------------------------------------------------------------------- 2. health
def test_health_marks_only_the_abnormal_and_lists_known_failures_as_expected(tmp_path, monkeypatch):
    from app.components import health as H
    st = {"ran_at": "x", "tests": 10, "passed": 7, "skipped": 0,
          "failed": ["a::known", "b::new"], "known": {"a::known": "documented reason"}, "unexpected": ["b::new"],
          "known_but_passing": []}
    (tmp_path / "artifacts" / "production").mkdir(parents=True)
    (tmp_path / "artifacts" / "production" / "test_status.json").write_text(json.dumps(st), encoding="utf-8")
    monkeypatch.setattr(H, "PROJECT_ROOT", tmp_path)
    rows, s = H.tests()
    by = {r["test"]: r for r in rows}
    assert by["a::known"]["status"] == H.EXPECTED and by["a::known"]["reason"] == "documented reason"
    assert by["b::new"]["status"] == H.ATTENTION
    assert any(r["status"] == H.OK for r in H.sites() if r["site"] == SITE)      # a normal site is quiet


def test_known_failures_file_names_each_test_with_a_reason():
    # two left: the provenance guards pinned to run commit fe35867. The two in test_site_estimate.py went with the
    # deleted site-estimation feature (site onboarding removed: a site is what a dataset describes).
    k = {a: b for a, b in json.loads((ROOT / "tests/known_failures.json").read_text(encoding="utf-8")).items()
         if not a.startswith("_")}
    assert len(k) == 2 and all(len(v) > 40 for v in k.values()) and all(a.startswith("tests/test_api.py") for a in k)


def test_health_surface_computes_nothing_it_only_reads():
    src = (ROOT / "app/components/health.py").read_text(encoding="utf-8")
    assert not re.search(r"\b(train_and_compare|predict_\w+|aggregate\(|run\(|subprocess|record_\w+\()", src)


# --------------------------------------------------------------------------- 3. events
def test_events_are_append_only_corrected_by_new_rows_and_name_who_recorded_them(store):
    A = store
    with pytest.raises(ValueError, match="recorded"):
        A.record_event(SITE, T0, T0 + pd.Timedelta(hours=2), "cleaning", "x", "")
    i = A.record_event(SITE, T0, T0 + pd.Timedelta(hours=2), "cleaning", "washed", "O&M log")
    j = A.record_event(SITE, T0, T0 + pd.Timedelta(hours=3), "cleaning", "washed, 3 h", "O&M log", corrects=i)
    eff = A.events(SITE)
    assert list(eff["id"]) == [j] and len(A.events(SITE, effective=False)) == 2      # history kept
    with sqlite3.connect(A.db_path()) as con:
        for sql in ("UPDATE events SET note = 'x'", "DELETE FROM events"):
            with pytest.raises(sqlite3.DatabaseError):
                con.execute(sql)
    A.record_event(SITE, T0, T0, "withdrawn", "entered in error", "O&M log", corrects=j)
    assert A.events(SITE).empty


def test_no_event_is_ever_created_automatically():
    for f in [*(ROOT / "src").rglob("*.py"), ROOT / "app/components/scheduler.py", ROOT / "app/components/aggregates.py"]:
        assert "record_event(" not in f.read_text(encoding="utf-8"), f"{f} creates events"


def test_an_event_is_cited_as_coincidence_and_a_causal_claim_is_refused(store):
    from app.components.summary import check_claims
    A = store
    rows = _rows(A, "1.0.0")
    A.append_forecasts(rows)
    A.attach_forecast_actuals("replay", SITE, {r["target_time_utc"]: 129.0 for r in rows}, "SYNTHETIC")
    A.record_event(SITE, "2010-06-12 08:00", "2010-06-12 10:00", "cleaning", "modules washed", "O&M log")
    out = {o["claim"]: o["verdict"] for o in check_claims(SITE, "replay", "2010-06-10", "2010-06-16", [
        ("Measured output was 14 % below the forecast across this window.", "NUMERICAL"),
        ("A cleaning event is recorded at the site on 12 June.", "MECHANISTIC"),
        ("Output recovered after the cleaning because the cleaning removed soiling.", "MECHANISTIC")])}
    assert list(out.values()) == ["SUPPORTED", "SUPPORTED", "UNSUPPORTED"]


# --------------------------------------------------------------------------- 4. comparison
def test_comparison_labels_everything_and_refuses_what_it_cannot_support(store):
    from app.components.periods import compare
    A = store
    rows = _rows(A, "1.0.0", days=14)
    A.append_forecasts(rows)
    A.attach_forecast_actuals("replay", SITE, {r["target_time_utc"]: 129.0 for r in rows[: len(rows) // 2]}, "SYNTHETIC")
    w1 = {"site_id": SITE, "mode": "replay", "start": "2010-06-10", "end": "2010-06-16"}
    w2 = {"site_id": SITE, "mode": "replay", "start": "2010-06-18", "end": "2010-06-24"}       # no actuals there
    assert "different granularities" in compare(w1, w1, "day", "week")["refused"]
    assert "no paired forecast and actual" in compare(w1, w2)["refused"]
    ok = compare(w1, w1)
    assert ok["pooled"] is False and ok["difference_interval"] is None
    assert {"site", "range", "model_version", "weather_tier"} <= set(ok["first"][0])


# --------------------------------------------------------------------------- 5. export
def test_exports_carry_their_provenance_and_csv_is_rows(store):
    from app.components import export as X
    A = store
    rows = _rows(A, "1.0.0")
    A.append_forecasts(rows)
    A.attach_forecast_actuals("replay", SITE, {r["target_time_utc"]: 129.0 for r in rows}, "SYNTHETIC")
    prov = X.provenance(SITE, "replay", "2010-06-10", "2010-06-16")
    assert set(prov) == {"site", "model_version", "rule_version", "corpus_version", "mode", "window", "computed_at"}
    text = X.csv_bytes(X.view_rows(SITE, "replay", "day", 0.10), prov).decode()
    head = [l for l in text.splitlines() if l.startswith("# ")]
    assert len(head) == len(prov) and "model_version" in text.splitlines()[len(head)]
    pdf = X.summary_pdf({"answer": {"final_sentences": [{"text": "x", "evidence_ids": ["Q1"]}], "attempts": []}}, prov)
    assert pdf[:4] == b"%PDF"
