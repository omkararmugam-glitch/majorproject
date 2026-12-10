"""Reports (reports/, app/components/report_download.py): the Data, Sites and Forecast reports are read-only views of
the app's stored results. Built from registered fixture sites: syn_test_01_df5e442d (a trained, UNVALIDATED site
ingested by the automatic graph), hit_2010 (VALIDATED, location inferred) and a site with no measured power.

Checks: each kind builds; HTML and JSON hold no "None" / "nan"; the PDF opens and has pages; the JSON round-trips;
no error metric without actuals; a non-VALIDATED site says so on the cover; an inferred location is labelled inferred;
the hold-out figures printed are the stored ones; nothing is written and no path or secret leaks.
"""
from __future__ import annotations

import io
import json
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SITES = ROOT / "artifacts" / "sites"
UNVAL = "syn_test_01_df5e442d"
VALID = "hit_2010"
BAD = re.compile(r"\b(None|nan|NaN)\b|Traceback")
PATH = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]|\\\\[A-Za-z]")
METRIC = re.compile(r"\b(MAE|RMSE|nMAE)\b")

pytestmark = pytest.mark.skipif(not (SITES / UNVAL / "site.json").exists() or not (SITES / VALID / "site.json").exists(),
                                reason="fixture sites not on disk")


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("SOLAR_ACTIVITY_DB", str(tmp_path / "activity.db"))     # never the real history
    import reports as R
    R._CACHE.clear()


def _all(kind, sid, opts=None):
    import reports as R
    return {fmt: R.report_bytes(kind, sid, None, opts or {}, fmt) for fmt in ("html", "json", "pdf")}


def _pdf_text(b: bytes) -> tuple[int, str]:
    from pypdf import PdfReader
    r = PdfReader(io.BytesIO(b))
    return len(r.pages), "\n".join(p.extract_text() or "" for p in r.pages)


def _mtimes(sid: str) -> dict:
    return {p: p.stat().st_mtime_ns for p in (SITES / sid).rglob("*") if p.is_file()}


@pytest.mark.parametrize("kind", ["data", "sites", "forecast"])
@pytest.mark.parametrize("sid", [UNVAL, VALID])
def test_each_report_builds_renders_and_round_trips(kind, sid):
    import reports as R
    before = _mtimes(sid)
    ctx = R.build(kind, sid)
    assert ctx["kind"] == kind and ctx["site_id"] == sid and ctx["sections"]
    for k in ("title", "site", "generated_at", "commit", "dataset_sha256", "dataset_identity"):
        assert ctx["header"][k]
    from src.registry import site_metadata
    off = site_metadata(sid).get("utc_offset_hours")
    assert ctx["header"]["generated_at"].endswith("(site offset not established)" if off is None else "(UTC+05:30)")
    assert [s["setting"] for s in ctx["settings"]] == ["Latitude", "Longitude", "Altitude", "Timezone", "Tilt",
                                                         "Azimuth", "Capacity"]
    out = _all(kind, sid)
    for fmt in ("html", "json"):
        text = out[fmt].decode("utf-8")
        assert not BAD.search(text), (fmt, BAD.search(text).group(0), text[max(0, BAD.search(text).start() - 200):
                                                                              BAD.search(text).end() + 50])
        assert not PATH.search(text), (fmt, text[PATH.search(text).start() - 80: PATH.search(text).end() + 80])
    pages, text = _pdf_text(out["pdf"])
    assert pages >= 1 and R.TITLES[kind] in text
    j = json.loads(out["json"])
    assert json.loads(json.dumps(j)) == j and {"header", "cover", "sections", "settings", "state"} <= set(j)
    assert _mtimes(sid) == before                                                 # read-only: nothing written


def test_html_is_self_contained_with_embedded_figures():
    import reports as R
    html = R.report_bytes("data", UNVAL, None, {}, "html").decode()
    assert "<style>" in html and 'src="data:image/png;base64,' in html
    assert not re.search(r"""(src|href)=["'](https?:|/)""", html)                 # no external resource


def test_a_non_validated_site_says_so_on_the_cover():
    from src.site_state import site_state
    assert site_state(UNVAL) != "VALIDATED"
    for kind in ("data", "sites", "forecast"):
        out = _all(kind, UNVAL)
        html = out["html"].decode()
        cover = html[html.index("<header"): html.index("<section>")]
        assert "class='banner'" in cover and f"NOT VALIDATED: this site is {site_state(UNVAL)}" in cover
        _, text = _pdf_text(out["pdf"])
        first = text[: text.index("Verdict")]
        assert "NOT VALIDATED" in first


def test_a_validated_site_has_no_not_validated_banner():
    import reports as R
    html = R.report_bytes("sites", VALID, None, {}, "html").decode()
    assert "class='banner'" not in html and "Site state: VALIDATED" in html


def test_an_inferred_location_is_labelled_inferred():
    import reports as R
    ctx = R.build("sites", VALID)
    assert any(c.startswith("Location: INFERRED") for c in ctx["cover"]["caveats"])
    lat = next(r for r in ctx["settings"] if r["setting"] == "Latitude")
    assert lat["provenance"] == "inferred from the data"


def test_the_printed_holdout_figures_are_the_stored_ones():
    """hit_2010: the sidecars' hold-out MAE (the regression guard's 4.68 W vs 8.08 W), not recomputed."""
    import reports as R
    model = json.loads((SITES / VALID / "conditional_env_time.json").read_text(encoding="utf-8"))["test_metrics"]
    phys = json.loads((SITES / VALID / "pvwatts_physics.json").read_text(encoding="utf-8"))["test_metrics"]
    assert round(model["mae"], 2) == 4.68 and round(phys["mae"], 2) == 8.08
    j = json.loads(R.report_bytes("sites", VALID, None, {}, "json"))
    rows = next(b for s in j["sections"] if s["title"] == "Validation evidence" for b in s["blocks"]
                if b["type"] == "table" and b["columns"][0] == "comparator")["rows"]
    assert rows[0][1] == f"{model['mae']:.6g}" and rows[1][1] == f"{phys['mae']:.6g}"


@pytest.fixture()
def no_actuals_site(tmp_path, monkeypatch):
    """A registered site with no measured power: its own site.json and nothing else (no model, no replay)."""
    from src.config import CFG
    sid = "no_actuals_site"
    d = tmp_path / "sites" / sid
    d.mkdir(parents=True)
    meta = json.loads((SITES / UNVAL / "site.json").read_text(encoding="utf-8"))
    for k in ("validation", "state_evidence", "quality", "tier_record", "tier", "t3_probe"):
        meta.pop(k, None)
    meta.update(site_id=sid, state="UNVALIDATED", measured_record=False)
    (d / "site.json").write_text(json.dumps(meta), encoding="utf-8")
    old = CFG.MODELS_DIR
    object.__setattr__(CFG, "MODELS_DIR", tmp_path / "sites")    # CFG is frozen by design (as tests/smoke_world.py)
    yield sid
    object.__setattr__(CFG, "MODELS_DIR", old)


def test_a_site_with_no_actuals_shows_no_error_metric(no_actuals_site):
    import reports as R
    html = R.report_bytes("sites", no_actuals_site, None, {}, "html").decode()
    assert "Validation metrics: not measured" in html
    assert not METRIC.search(html.split("Validation evidence")[1]), "an error metric without actuals"
    assert "NOT VALIDATED: this site is UNVALIDATED" in html


def test_live_forecast_prints_tier3_not_measured_and_no_metric():
    import reports as R
    prof = pd.DataFrame({"timestamp": pd.date_range("2026-12-12 06:00", periods=4, freq="h"),
                         "irradiance": [10.0, 200.0, 500.0, 600.0], "ambient_temp": [20.0, 22.0, 25.0, 27.0],
                         "module_temp": [20.0, 28.0, 40.0, 45.0], "predicted_pmax": [1.0, 30.0, 90.0, None],
                         "ood_reasons": ["", "", "", "outside"]})
    opts = {"mode": "Live", "live": {"day": "2026-12-12", "profile": prof, "weather_source": "forecast source",
                                     "model_name": "conditional_env"}}
    html = R.report_bytes("forecast", VALID, None, opts, "html").decode()
    assert "no outcome yet; tier-3 error not measured" in html
    assert not METRIC.search(html)                       # not even for a VALIDATED site: no outcome exists yet
    csv = R.csv_bytes("predictions", VALID, None, opts).decode()
    body = pd.read_csv(io.StringIO(csv), comment="#")
    assert list(body.columns) == ["timestamp", "predicted_kw", "lower_90_kw", "upper_90_kw", "mode", "model_version",
                                  "tier"]
    assert body["timestamp"].iloc[0] == "2026-12-12T06:00:00+05:30" and body["lower_90_kw"].isna().all()
    assert not BAD.search(csv)


def test_live_without_a_page_profile_is_nothing_to_report():
    import reports as R
    from app.components.report_download import unavailable
    assert unavailable("forecast", UNVAL, {"mode": "Live"}) == "no live forecast is on the page yet"
    with pytest.raises(R.NothingToReport):
        R.build_context("forecast", UNVAL, None, {"mode": "Live"})


def test_replay_predictions_csv_has_the_stated_columns_and_offsets():
    import reports as R
    csv = R.csv_bytes("predictions", VALID).decode()
    assert csv.startswith("# report: forecast predictions (Replay)")
    body = pd.read_csv(io.StringIO(csv), comment="#")
    assert list(body.columns) == ["timestamp", "predicted_kw", "lower_90_kw", "upper_90_kw", "mode", "model_version",
                                  "tier"]
    assert len(body) and body["timestamp"].str.endswith("+05:30").all() and set(body["mode"]) == {"replay"}
    assert not BAD.search(csv)


def test_cleaned_and_quarantine_csvs_keep_flags_and_name_the_timezone():
    import reports as R
    cl = R.csv_bytes("cleaned", UNVAL).decode()
    assert "# timezone: site clock (UTC offset not established)" in cl          # this site records no offset
    body = pd.read_csv(io.StringIO(cl), comment="#", low_memory=False)
    assert {"timestamp", "quality_flag", "provenance"} <= set(body.columns) and body["quality_flag"].notna().all()
    q = R.csv_bytes("quarantine", UNVAL).decode()
    assert "quarantine_reason" in q and not BAD.search(q) and not BAD.search(cl)


def test_no_secret_or_local_path_in_any_output(monkeypatch):
    import reports as R
    monkeypatch.setenv("GEMINI_API_KEY", "AQ.test-secret-value-1234567890")
    blobs = [R.report_bytes(k, UNVAL, None, {}, f) for k in ("data", "sites", "forecast") for f in ("html", "json")]
    blobs += [R.csv_bytes(w, UNVAL) for w in ("cleaned", "quarantine")]
    for b in blobs:
        s = b.decode("utf-8")
        assert "test-secret-value" not in s and "GEMINI_API_KEY" not in s
        assert str(ROOT) not in s and str(Path.home()) not in s and not PATH.search(s)


def test_filename_pattern():
    import reports as R
    from datetime import datetime, timezone
    when = datetime(2026, 12, 11, 4, 30, tzinfo=timezone.utc)
    assert R.filename("site_a", "sites", "pdf", when, 5.5) == "site_a_sites_20261211-1000.pdf"
    assert R.filename("site_a", "data", "csv", when, None) == "site_a_data_20261211-0430.csv"


def test_pages_show_the_buttons_and_disable_them_with_a_reason(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    import src.llm as L
    monkeypatch.setattr(L, "_client", lambda: (_ for _ in ()).throw(AssertionError("no API client in this test")))
    main = str(ROOT / "app" / "main.py")
    at = AppTest.from_file(main, default_timeout=300)
    at.session_state["site_id"] = VALID
    at.run()
    for page in ("sites", "forecast", "data"):
        at.switch_page(f"app_pages/{page}.py").run()
        assert not at.exception, (page, [e.value for e in at.exception])
        labels = {b.proto.label: b.proto.disabled for b in at.get("download_button")}
        for lab in ("Download PDF", "Download HTML", "Download JSON"):
            assert labels.get(lab) is False, (page, labels)
    at2 = AppTest.from_file(main, default_timeout=300).run()
    at2.switch_page("app_pages/sites.py").run()
    labels = {b.proto.label: b.proto.disabled for b in at2.get("download_button")}
    assert labels.get("Download PDF") is True
    assert any("nothing to report yet" in c.value for c in at2.caption)
