"""Diverse datasets on the existing pages: a power-only upload is accepted at T0 (never refused, never given a number its tier
does not support), a corrupt file is refused with its reason, Sites shows the tier and state, and Evaluation carries the
conformance results collapsed. No page or navigation entry is added."""
import shutil
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
MAIN = str(ROOT / "app" / "main.py")


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def no_client():
        raise AssertionError("the test tried to create an API client")

    import src.llm as L
    from app.components import agent as A
    monkeypatch.setattr(L, "_client", no_client)
    monkeypatch.setattr(A, "quota", lambda: {"left": 300, "limit": 450, "day": "2026-12-19", "key": False,
                                             "enough": True})
    monkeypatch.setenv("SOLAR_ACTIVITY_DB", str(tmp_path / "activity.db"))
    from src.ingestion import pipeline
    monkeypatch.setattr(pipeline, "forecast_probe", lambda meta: None)       # no network in tests


def _shown(at) -> str:
    parts = [str(getattr(e, "value", "")) for kind in ("markdown", "caption", "text") for e in getattr(at, kind)]
    parts += [e.label for e in at.expander]
    parts += [n.proto.body for n in at.get("html")]
    return "\n".join(parts)


def _data_page() -> AppTest:
    at = AppTest.from_file(MAIN, default_timeout=600).run()
    at.switch_page("app_pages/data.py").run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _power_only():
    from src.ingest import load_raw
    raw = load_raw()
    raw = raw[raw["time"] < "2010-02-15"].reset_index(drop=True)
    keep = [c for c in raw.columns if c in ("time", "Pmax")]
    return raw[keep]


def test_power_only_upload_is_accepted_at_t0_and_its_site_shows_tier_and_state(monkeypatch):
    from app.components import upload_chain as U
    from src.registry import site_dir, site_metadata
    monkeypatch.setattr(U, "AUTO_STOP_BEFORE", None)
    at = _data_page()
    df = _power_only()
    at.file_uploader[0].set_value(("power_only_probe.csv", df.to_csv(index=False).encode(), "text/csv")).run()
    assert not at.exception, [e.value for e in at.exception]
    sid = at.session_state["site_id"]
    try:
        meta = site_metadata(sid)
        assert meta["tier"] == "T0" and meta["tier_record"]["tier"] == "T0"
        caps = {c["output"]: c["decision"] for c in meta["tier_record"]["capabilities"]}
        assert caps["own_model"] == "refused" and caps["pvwatts_comparison"] == "refused"
        assert caps["baselines"] == "available"
        assert meta["rated_capacity_w"] is None and meta["capacity_proposal_w"]      # proposed, never assumed
        assert meta["latitude"] is None                                            # no coordinates invented
        assert site_metadata(sid)["state"] == "ACCUMULATING"
        assert set(meta["validation"]["comparators"]) == {"persistence_step", "persistence_day", "climatology_hour"}
        shown = _shown(at)
        assert "power only" in shown
        at.session_state[f"data_tabs_{sid}"] = "Data quality"
        at.run()
        assert "Why this tier / why refused" in _shown(at)
        at.switch_page("app_pages/sites.py").run()
        assert not at.exception, [e.value for e in at.exception]
        assert "T0" in _shown(at)
    finally:
        if sid and sid != "__no_site__":
            shutil.rmtree(site_dir(sid), ignore_errors=True)


def test_a_corrupt_file_is_refused_with_its_reason():
    at = _data_page()
    at.file_uploader[0].set_value(("broken.xlsx", b"PK\x03\x04 not really a workbook", "application/octet-stream"))
    at.run()
    assert not at.exception
    assert "truncated or corrupt" in _shown(at)


def test_evaluation_has_the_conformance_results_collapsed_and_workspace_navigation():
    at = AppTest.from_file(MAIN, default_timeout=240).run()
    at.switch_page("app_pages/evaluation.py").run()
    assert not at.exception, [e.value for e in at.exception]
    exp = [e for e in at.expander if e.label.startswith("Conformance")]
    assert exp
    main = (ROOT / "app" / "main.py").read_text(encoding="utf-8")
    assert main.count("st.Page(") == 13


def test_bad_replacement_hides_previous_summary_and_disables_downloads(monkeypatch):
    from app.components import pipeline, upload_chain

    at = _data_page()
    saved = {"steps": {"register": {"status": "ok", "site_id": "previous"}}}
    monkeypatch.setattr(pipeline, "current", lambda: saved)
    monkeypatch.setattr(upload_chain, "status", lambda *args: "ok")
    rendered = []
    monkeypatch.setattr(upload_chain, "render", lambda *args, **kwargs: rendered.append(True))
    at.run()
    assert rendered and not at.exception
    rendered.clear()
    at.file_uploader[0].set_value(("broken.xlsx", b"PK\x03\x04 broken", "application/octet-stream")).run()
    assert not at.exception and not rendered
    assert "truncated or corrupt" in _shown(at)
    downloads = at.get("download_button")
    assert downloads and all(button.proto.disabled for button in downloads)
    assert saved["steps"]["register"]["site_id"] == "previous"
