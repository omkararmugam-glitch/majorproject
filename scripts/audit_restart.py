"""Fresh-process audit of registered Colorado workflows and local evidence answers."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sqlite3
import sys
import tempfile
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SID = "03_colorado_forecast_pvdaq_4_ec4601d1"
OUT = ROOT.parent / "Final-Restart-Audit"


def stamp():
    folder = ROOT / "artifacts/sites" / SID
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.glob("*") if p.is_file() and p.suffix in (".json", ".joblib", ".parquet")}


def timed(fn):
    started = time.perf_counter()
    value = fn()
    return value, round((time.perf_counter() - started) * 1000, 2)


def workflow():
    import numpy as np
    import pandas as pd
    from streamlit.testing.v1 import AppTest
    from app.components import activity, forecast_view, site_outlook
    from src.ingestion.pipeline import read, analyse
    from src.tomorrow import forecast_day
    from src.weather import client, WeatherUnavailable

    data = ROOT.parent / "Mentor-Demo/03_Colorado_Forecast_PVDAQ_4.xlsx"
    upload, intake = timed(lambda: analyse(read(data.read_bytes(), data.name), data.stem))
    assert not upload.refusal
    result = {"intake_ms": intake, "input_rows": len(upload.choice.frame),
              "retained_rows": len(upload.state["clean"]), "scope": "No new registration or training"}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        database = Path(tmp) / "activity.db"
        with sqlite3.connect(activity.db_path().resolve().as_uri() + "?mode=ro", uri=True) as source:
            with sqlite3.connect(database) as target:
                source.backup(target)
        with patch.dict(os.environ, {activity.DB_ENV: str(database), "SOLAR_COORDINATE_SHARING": "never"}), \
             patch("urllib.request.urlopen", side_effect=AssertionError("Audit forbids remote weather calls")):
            app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=90)
            app.query_params["site"] = SID
            _, initial = timed(app.run)
            assert not app.exception and not app.session_state["_ui_failures"]
            assert app.session_state["site_id"] == SID
            pages = {}
            for lap in range(2):
                for page in ("data", "sites", "forecast", "copilot"):
                    _, elapsed = timed(lambda: app.switch_page(f"app_pages/{page}.py").run())
                    assert not app.exception and not app.session_state["_ui_failures"], page
                    assert app.session_state["site_id"] == SID
                    pages.setdefault(page, []).append(elapsed)
            result.update(initial_app_ms=initial, navigation_ms=pages, url_site_restored=True,
                          navigation_scope="AppTest; excludes browser paint; external weather blocked")
            start = pd.Timestamp("2026-12-19T00:00:00-07:00")
            revision = forecast_view.model_revision(SID)
            (frame, _), cold = timed(lambda: site_outlook._local(SID, start, revision))
            (_, _), warm = timed(lambda: site_outlook._local(SID, start, revision))
            assert len(frame) == 720 and np.isfinite(frame.kWh).all()
            result["site_generation"] = {"cold_ms": cold, "warm_ms": warm, "hours": len(frame),
                                         "sha256": hashlib.sha256(frame.kWh.to_numpy().tobytes()).hexdigest()}
    def cached(url, params, path):
        if path is None or not path.exists():
            raise WeatherUnavailable("Audit needs a previously saved weather response")
        return client._validate_weather(json.loads(path.read_text(encoding="utf8")), params)
    with patch.object(client, "get_json", cached):
        fn = lambda: forecast_day(SID, day=pd.Timestamp("2026-12-19").date(), now=pd.Timestamp("2026-12-18T10:52Z"))
        forecast, cold = timed(fn)
        second, warm = timed(fn)
        np.testing.assert_array_equal(forecast.predicted_power_w, second.predicted_power_w)
        assert len(forecast) == 96
        result["forecast_generation"] = dict(cold_ms=cold, warm_ms=warm, rows=len(forecast),
            sha256=hashlib.sha256(forecast.predicted_power_w.to_numpy().tobytes()).hexdigest(),
            energy_kwh=float(forecast.predicted_power_w.sum()/4000), scope="saved weather; current model; no external calls")
    return result


def rag():
    from gridmind_rag.local_assistant import local_settings
    from gridmind_rag.service import RagService
    from gridmind_rag.tools.data import get_forecast
    s = local_settings("qwen2.5:3b").with_(include_reference_corpus=True, reference_source="solar_library",
        trace_dir=OUT / "traces", audit_db_url="sqlite:///" + (OUT / "audit.db").as_posix())
    service = RagService(s)
    expected = get_forecast(SID, mode="auto")
    cases = [
        ("latest_forecast", "What generation does the latest Colorado forecast predict, and what period does it cover?"),
        ("metrics", "How does the Colorado model compare with PVWatts and previous-day prediction?"),
        ("replay", "Explain the Colorado historical replay generation and its limitations."),
        ("documents", "What does published research say about soiling losses in photovoltaic systems?")]
    records = []
    for name, question in cases:
        result, elapsed = timed(lambda: service.ask(question, include_trace=True, save_trace=False, audit=False))
        assert result["status"] == "answered", (name, result["answer"])
        if name != "documents":
            assert result["data"]["verification"]["ok"]
            explanation = result["data"].get("explanation") or {}
            assert explanation.get("verification", {}).get("n_supported", 0) > 0
            assert "Explanation" in result["answer"]
        if name == "latest_forecast":
            assert str(expected["totals"]["predicted_energy_kwh"]) in result["answer"]
            assert expected["period"]["start"] in result["answer"]
        if name == "metrics":
            assert all(value in result["answer"] for value in ("7.456", "11.089", "123.323"))
        if name == "replay":
            assert "3.963" in result["answer"] and "replay" in result["answer"].lower()
        if name == "documents":
            assert result["citations"] and all(c["exists"] and c.get("supported") is not False for c in result["citations"])
        records.append(dict(case=name, ms=elapsed, passed=True, answer=result["answer"],
                            generation=result.get("generation_method"), usage=result.get("usage"),
                            evidence=(result.get("data") or {}).get("explanation"), citations=result["citations"]))
        print(name, elapsed, "ms PASS", flush=True)
    return dict(cases=records, scope="real loopback Ollama, saved site evidence and local published-source index")


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("case", choices=("workflow", "rag"))
    args.add_argument("iteration", choices=("1", "2"))
    opts = args.parse_args()
    OUT.mkdir(exist_ok=True)
    before = stamp()
    result = workflow() if opts.case == "workflow" else rag()
    assert stamp() == before, "Registered model/data changed during the audit"
    result.update(model_and_data_unchanged=True, source_hashes=before)
    (OUT / f"{opts.case}-{opts.iteration}.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf8")
    print(opts.case, opts.iteration, "PASS", flush=True)
