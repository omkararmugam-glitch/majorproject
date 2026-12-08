"""One button, then it runs: the site explains itself, ``Start analysis`` is the only control before a first run, and
the dashboard fills in as the replay advances (app.components.site_story, app.components.analysis)."""
import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
MAIN = str(ROOT / "app" / "main.py")
SITE = "hit_2010"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    import src.llm as L
    from app.components import agent as A

    def no_client():
        raise AssertionError("the test tried to create an API client")
    monkeypatch.setattr(L, "_client", no_client)
    monkeypatch.setattr(A, "quota", lambda: {"left": 300, "limit": 450, "day": "x", "key": False, "enough": True})


def _page(monkeypatch=None, fresh=False) -> AppTest:
    if fresh:                                                  # as if this site had never been analysed
        from app.components import findings as F
        monkeypatch.setattr(F, "cached", lambda sid: None)
    at = AppTest.from_file(MAIN, default_timeout=300)
    at.session_state["site_id"] = SITE
    at.run()
    at.switch_page("app_pages/sites.py").run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _tiles(at) -> dict:
    h = "\n".join(n.proto.body for n in at.get("html") if 'class="tile' in n.proto.body)
    return {k: v for k, v in re.findall(r'class="label">([^<]*)</div><div class="value">([^<]*)</div>', h)}


def _main_buttons(at) -> list[str]:
    return [b.label for b in at.main.button]


# --------------------------------------------------------------------------- 1. the site explains itself
def test_the_site_explains_itself_in_sentences_from_its_own_record():
    from app.components.site_story import story
    s = story(SITE)
    text = " ".join(s.paragraphs)
    assert s.title == "hit_2010 — 2010 HIT module"
    assert "18,581 measurements across 341 days" in text
    assert "within 5.62 W" in text and "8.08 W for the physics chain" in text      # conditional_env, its own hold-out
    # what the record says, not what a template says: the capacity was ASSUMED, the coefficient is a DEFAULT
    assert "Capacity (205 W) was assumed from the module designation S20_REV205" in text
    assert "PVWatts class default, not fitted" in text and "fitted from this record" not in text
    assert "Analysis replays the measured record forward" in text
    assert {x["file"] for x in s.sources} >= {"conditional_env.json", "pvwatts_physics.json"}


def test_a_site_without_a_trained_model_says_what_it_cannot_do(monkeypatch):
    import src.registry as R
    from app.components.site_story import story
    monkeypatch.setattr(R, "has_model", lambda name, sid=None: False)
    s = story(SITE)
    text = " ".join(s.paragraphs)
    assert not s.validated and not s.has_interval
    assert "no measured model error" in text and "cannot say whether a shortfall" in text
    assert "within" not in text                                               # no error figure is shown


def test_an_unvalidated_site_shows_no_error_figure():
    import pandas as pd
    from app.components import analysis as AN
    from app.components import ui
    captured = []
    orig = ui.tiles
    ui.tiles = lambda items: captured.extend(items)
    try:
        rep = pd.DataFrame({"holdout": [True], "actual_w": [1.0], "expected_w": [2.0], "inside": [False]})
        days = pd.DataFrame({"interval_low_wh": [float("nan")], "below": [False]})
        import streamlit as st
        with st.container():
            AN.kpis(rep, days, has_interval=False, validated=False)
    finally:
        ui.tiles = orig
    html = "".join(captured)
    assert "not measured" in html and "no interval" in html and " W<" not in html


# --------------------------------------------------------------------------- 2. one control
def test_start_analysis_is_the_only_control_before_a_first_run(monkeypatch):
    at = _page(monkeypatch, fresh=True)
    assert _main_buttons(at) == ["Start analysis"]
    assert not at.main.segmented_control and not at.main.selectbox and not at.main.date_input
    assert not at.main.slider and not at.main.radio
    assert [e.label for e in at.main.expander] == ["how this was derived"]        # the story's own disclosure only


def test_pressing_start_runs_the_whole_replay_and_the_dashboard_fills_in_progressively(monkeypatch):
    at = _page(monkeypatch, fresh=True)
    next(b for b in at.main.button if b.label == "Start analysis").click().run()
    seen_counts, first_finding_at, steps = [], None, 0
    while True:
        s = at.session_state[f"analysis@{SITE}"]
        tiles = _tiles(at)
        seen_counts.append(int(tiles["Expectations computed"].replace(",", "")))
        findings = sum("expectation" in m.value and "**" in m.value for m in at.markdown)
        if findings and first_finding_at is None:
            first_finding_at = s["cursor"]
        if s["status"] == "done":
            break
        assert any("Analysing —" in m.value for m in at.markdown)               # the one live line while running
        steps += 1
        assert steps < 100
        at.run()                                                              # the next tick, no further input
    assert not at.exception
    assert seen_counts == sorted(seen_counts) and len(set(seen_counts)) > 10    # it filled in, step by step
    assert seen_counts[-1] == 17955
    assert first_finding_at is not None and first_finding_at < 341             # a finding appeared before the end
    t = _tiles(at)
    assert t["Mean absolute error"] == "5.62 W"                               # the model's own recorded test MAE
    assert t["Interval coverage"] == "89.8 %"
    assert "Re-analyse" in _main_buttons(at)


def test_an_analysed_site_opens_on_its_results():
    at = _page()
    assert at.session_state[f"analysis@{SITE}"]["status"] == "done"
    assert "Start analysis" not in _main_buttons(at) and "Re-analyse" in _main_buttons(at)
    assert _tiles(at)["Expectations computed"] == "17,955"


# --------------------------------------------------------------------------- 3. the chart, its granularity, the findings
def test_granularity_lives_on_the_chart_defaults_to_day_and_gates_nothing():
    at = _page()
    g = next(c for c in at.main.segmented_control if c.key == f"gran@{SITE}")
    assert g.value == "day" and list(g.options) == ["hour", "day", "week"]
    before = dict(at.session_state[f"analysis@{SITE}"])
    g.set_value("week").run()
    assert not at.exception
    after = at.session_state[f"analysis@{SITE}"]
    assert after["status"] == before["status"] == "done"                        # looking changed nothing that runs


def test_findings_carry_their_verified_summary_and_claim_ledger():
    at = _page()
    heads = [m.value for m in at.markdown if "expectation" in m.value and m.value.startswith("**")]
    assert len(heads) == 3
    assert any("The evidence does not identify why." in m.value for m in at.markdown)
    assert sum(e.label == "evidence · claims" for e in at.expander) == 3


def test_a_day_card_scrolls_the_chart_to_its_day():
    at = _page()
    next(b for b in at.main.button if b.label == "Show on chart").click().run()
    assert not at.exception and at.session_state[f"focus@{SITE}"] is not None
    assert "Whole record" in _main_buttons(at)


# --------------------------------------------------------------------------- 4. the scheme
def test_light_is_the_default_and_no_page_file_carries_a_colour():
    from app import theme as T
    assert T.active_theme() == "daylight" and T.THEMES["daylight"]["kind"] == "light"
    assert {"emerald", "graphite"} <= set(T.THEMES)                            # dark stays one value away
    hexes = re.compile(r"#[0-9A-Fa-f]{6}\b")
    for f in list((ROOT / "app" / "app_pages").glob("*.py")) + list((ROOT / "app" / "components").glob("*.py")):
        assert not hexes.search(f.read_text(encoding="utf-8")), f
    for t in T.THEMES.values():
        assert {"series_model", "series_data"} <= set(t)


def test_every_figure_is_monospace_and_tabular():
    from app import theme as T
    css = T.STYLES
    assert ".tile .value { font-family: var(--font-mono); font-variant-numeric: tabular-nums;" in css
    assert ".num { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }" in css
    import inspect

    from app.components import analysis as AN
    src = inspect.getsource(AN)
    assert "labelFont=theme.FONT_MONO" in src                                  # chart axis figures
