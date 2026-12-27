"""Unspecified prediction questions can use replay; explicit future requests cannot."""
import pandas as pd
import pytest

from gridmind_rag import data_agent
from gridmind_rag.tools import data as D


@pytest.mark.parametrize("question,mode", [
    ("What generation does the latest Colorado forecast predict, and what period does it cover?", "auto"),
    ("What is tomorrow's Colorado forecast?", "live"),
    ("Show the future Colorado prediction", "live"),
    ("Show Colorado historical replay", "replay"),
])
def test_source_selection(question, mode):
    plan = data_agent.plan_rules(question, ["colorado"])
    assert next(c for c in plan if c["name"] == "get_forecast")["arguments"]["mode"] == mode


def test_missing_live_returns_labelled_replay_only_for_auto(monkeypatch):
    monkeypatch.setattr(D, "_site", lambda sid: (sid, None))
    monkeypatch.setattr(D, "context", lambda sid: {})
    monkeypatch.setattr(D, "_meta", lambda sid: {"utc_offset_hours": -7})
    monkeypatch.setattr(D, "_base_caveats", lambda ctx: [])
    missing = {"ok": True, "tool": "get_forecast", "mode": "live",
               "forecast": {"measured": False, "reason": "no live forecast has been archived for this site"}}
    monkeypatch.setattr(D, "_live_forecast", lambda *args: missing)
    replay = pd.DataFrame({"local": pd.date_range("2012-07-30", periods=2, freq="h"),
                           "expected_w": [100., 200.], "step_h": [1., 1.],
                           "low_w": [90., 190.], "high_w": [110., 210.], "model_version": ["1.0.4"]*2})
    monkeypatch.setattr(D, "_replay", lambda sid: (replay, None))
    result = D.get_forecast("colorado", mode="auto")
    assert result["mode"] == "replay"
    assert result["totals"]["predicted_energy_kwh"] == .3
    answer = data_agent.template_answer([result])
    assert "historical replay" in answer and "not a future-weather forecast" in answer
    assert "2012-07-30" in answer and "0.3 kWh" in answer
    assert D.get_forecast("colorado", mode="live") is missing


def test_auto_prefers_existing_live_and_does_not_load_replay(monkeypatch):
    monkeypatch.setattr(D, "_site", lambda sid: (sid, None))
    monkeypatch.setattr(D, "context", lambda sid: {})
    monkeypatch.setattr(D, "_meta", lambda sid: {})
    live = {"ok": True, "mode": "live", "rows": [{"predicted_kw": 1.}]}
    monkeypatch.setattr(D, "_live_forecast", lambda *args: live)
    def no_replay(sid):
        raise AssertionError("must not fall back when live exists")
    monkeypatch.setattr(D, "_replay", no_replay)
    assert D.get_forecast("colorado", mode="auto") is live
