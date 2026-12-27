from types import SimpleNamespace

from gridmind_rag.config import load_settings
from gridmind_rag.data_explanation import evidence, explain
from gridmind_rag.llm import CallBudget, LLMResponse


def result():
    return {"ok": True, "tool": "get_forecast", "mode": "replay", "resolution": "native",
            "model_version": ["1.0.8"], "period": {"start": "2012-07-30", "end": "2012-07-31"},
            "interval_level_pct": 90, "rows_total": 54,
            "totals": {"predicted_energy_kwh": 3.963, "n_steps": 54}, "source": "stored replay"}


def run_with(replies, cache_dir):
    class Client:
        def chat(self, messages, **kwargs):
            return LLMResponse(text=replies.pop(0))
    return SimpleNamespace(client=Client(), budget=CallBudget(2), settings=load_settings(nli=False, cache_dir=cache_dir))


def test_explanation_cites_verified_site_evidence(tmp_path):
    run = run_with(["Historical replay uses measured weather as model input [S1]. "
                    "A prediction interval expresses uncertainty around a prediction, not a model accuracy percentage [S1]."], tmp_path)
    text, info = explain(run, "Explain the Colorado prediction", [result()])
    assert "(get_forecast)" in text and "[S1]" not in text
    assert "not a model accuracy percentage" in text
    assert info["method"] == "local_llm"
    assert info["verification"]["n_supported"] == 2
    assert info["number_check"]["ok"]
    assert info["sources"][0]["source_path"] == "stored replay"


def test_invented_accuracy_and_energy_are_not_shown(tmp_path):
    run = run_with(["This forecast proves 99.9 percent future accuracy [S1].",
                    "The site will generate 999 kWh tomorrow [S1]."], tmp_path)
    text, info = explain(run, "Explain the Colorado prediction", [result()])
    assert "99.9" not in text and "999" not in text
    assert info["method"] == "verified_evidence"
    assert info["verification"]["generation_attempts"] == 2
    assert not any(c["supported"] for report in info["verification"]["model_draft_checks"] for c in report["claims"])


def test_evidence_keeps_forecast_source_and_scope():
    chunks = evidence([result()])
    assert "3.963 kWh" in chunks[0]["text"]
    assert "does not establish tomorrow's forecast accuracy" in chunks[0]["text"]


def test_checked_explanation_survives_new_run_and_evidence_changes_invalidate(tmp_path):
    draft = "Historical replay uses measured weather as model input [S1]."
    first = run_with([draft], tmp_path)
    text, info = explain(first, "Explain Colorado", [result()])
    assert info["method"] == "local_llm" and first.budget.used == 1
    fresh = run_with([], tmp_path)
    repeated, info = explain(fresh, "Explain Colorado", [result()])
    assert repeated == text and info["cached"] and fresh.budget.used == 0
    changed = result()
    changed["totals"]["predicted_energy_kwh"] = 4.5
    new_evidence = run_with([draft], tmp_path)
    _, info = explain(new_evidence, "Explain Colorado", [changed])
    assert not info.get("cached") and new_evidence.budget.used == 1


def test_corrupt_cached_explanation_is_not_reused(tmp_path):
    import json
    draft = "Historical replay uses measured weather as model input [S1]."
    explain(run_with([draft], tmp_path), "Explain Colorado", [result()])
    path = next(tmp_path.rglob("*.json"))
    cached = json.loads(path.read_text())
    cached["content"]["text"] = "The forecast is 999 kWh."
    path.write_text(json.dumps(cached))
    fresh = run_with([draft], tmp_path)
    text, info = explain(fresh, "Explain Colorado", [result()])
    assert "999" not in text and not info.get("cached") and fresh.budget.used == 1
