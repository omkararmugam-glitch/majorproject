"""Real local completion checks and an unchanged-model cached-weather speed check."""
from pathlib import Path
import hashlib
import json
import os
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT.parent / "Copilot-Completion-Check"
OUT.mkdir(exist_ok=True)
SID = "03_colorado_forecast_pvdaq_4_ec4601d1"

import numpy as np
import pandas as pd
from gridmind_rag.local_assistant import local_settings, answer
from gridmind_rag.service import RagService
from src.registry import site_dir
from src.tomorrow import forecast_day
from src.weather import client, WeatherUnavailable


def hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in site_dir(SID).iterdir()
            if p.is_file() and p.suffix in (".json", ".parquet", ".joblib")}


def prediction():
    def cached(url, params, path):
        if path is None or not path.exists(): raise WeatherUnavailable("Audit needs saved weather")
        return client._validate_weather(json.loads(path.read_text(encoding="utf8")), params)
    times = []
    with patch.object(client, "get_json", cached):
        for _ in range(5):
            start = time.perf_counter()
            frame = forecast_day(SID, day=pd.Timestamp("2026-12-19").date(), now=pd.Timestamp("2026-12-18T10:52Z"))
            times.append(1000*(time.perf_counter()-start))
    return frame[["predicted_power_w", "interval_low", "interval_high"]].to_numpy(), dict(times_ms=times, warm_median_ms=float(np.median(times[1:])))


before = hashes()
values, initial = prediction()
settings = local_settings("qwen2.5:3b").with_(include_reference_corpus=True, reference_source="solar_library",
    trace_dir=OUT / "traces", audit_db_url="sqlite:///" + (OUT / "audit.db").as_posix())
service = RagService(settings)
records = []
q = "Explain in detail how solar panels generate electricity, why output changes during the day, and why generation stops at night. Give three short paragraphs."
for repeat in (False, True):
    started = time.perf_counter()
    updates = []
    result = answer(service, q, on_text=updates.append, audit=False)
    elapsed = 1000*(time.perf_counter()-started)
    assert result["status"] == "answered" and result["route"] == "general"
    details = result["trace"]["nodes"][0]
    assert details["finish_reason"] == "stop"
    assert result["answer"].rstrip().endswith((".", "!", "?", "**"))
    assert updates and len(result["answer"]) > 200
    if repeat: assert details["cached"]
    records.append(dict(case="general_repeat" if repeat else "general_complete", ms=elapsed,
                        streamed_updates=len(updates), completion=details, answer=result["answer"], passed=True))
    print(records[-1]["case"], round(elapsed,2), "ms PASS", flush=True)

for name, question in [
    ("zero_values", "Why are some Colorado predicted generation values zero? Are they nighttime hours or missing predictions?"),
    ("forecast_basis", "Are these results a historical replay or a live future forecast, and has future prediction accuracy been measured?")]:
    started = time.perf_counter()
    result = answer(service, question, active_site_id=SID, audit=False)
    assert result["status"] == "answered" and result["data"]["verification"]["ok"]
    assert "get_forecast" in result["data"]["tools"]
    if name == "zero_values":
        assert "Zero predictions marked nighttime:" in result["answer"]
        assert "missing predictions:" in result["answer"].lower()
    else:
        assert "Future forecast accuracy:" in result["answer"]
    records.append(dict(case=name, ms=1000*(time.perf_counter()-started), passed=True,
                        answer=result["answer"], explanation=result["data"].get("explanation")))
    print(name, round(records[-1]["ms"],2), "ms PASS", flush=True)

after_values, final = prediction()
np.testing.assert_array_equal(values, after_values)
assert hashes() == before
report = dict(cases=records, prediction_before=initial, prediction_after=final,
              prediction_values_identical=True, registered_models_and_data_unchanged=True,
              scope="Real local Ollama; saved weather only; no new training or external requests")
(OUT / "results.json").write_text(json.dumps(report, indent=2), encoding="utf8")
print("Completion and model-speed checks PASS", flush=True)
