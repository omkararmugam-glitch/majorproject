"""The dashboard: six flat pages, theme tokens, component contracts, the designed states.
Driven headless on cached questions; an API client is forbidden throughout, and Ask runs cached-only."""
import json
import re
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
MAIN = str(APP / "main.py")
PAGES = ("ask", "sites", "forecast", "data", "models", "knowledge", "evaluation", "rag_evaluation", "states")


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def no_client():
        raise AssertionError("the test tried to create an API client")

    import src.llm as L
    from app.components import agent as A
    monkeypatch.setattr(L, "_client", no_client)
    # no key: every question runs cache-only, so nothing is sent and nothing is appended to the call log
    monkeypatch.setattr(A, "quota", lambda: {"left": 300, "limit": 450, "day": "2026-12-19", "key": False,
                                             "enough": True})
    (tmp_path / "evaluation").mkdir()
    monkeypatch.setattr(A, "EVALUATION", tmp_path / "evaluation")
    monkeypatch.setenv("SOLAR_ACTIVITY_DB", str(tmp_path / "activity.db"))     # never the real history
    from app.components import upload_chain as U
    monkeypatch.setattr(U, "AUTO_STOP_BEFORE", "train")     # the chain runs itself; page tests stop it before Train


def _question(qid):
    b = json.loads((ROOT / "data" / "benchmark" / "benchmark.json").read_text(encoding="utf-8"))
    return next(q["question"] for q in b["questions"] if q["id"] == qid and q["split"] == "dev")


def _bodies(nodes) -> str:
    """The rendered HTML of st.html elements, without the global <style> block."""
    return "\n".join(n.proto.body for n in nodes if not n.proto.body.lstrip().startswith("<style>"))


def _html(at) -> str:
    return _bodies(at.get("html"))


def _shown(at) -> str:
    parts = [str(getattr(e, "value", "")) for kind in ("markdown", "caption", "text", "info", "warning", "error", "success")
             for e in getattr(at, kind)]
    parts += [e.label for e in at.expander] + [_html(at)]
    return "\n".join(parts)


SITE = "hit_2010"           # the registered site these page tests choose (its trained models are on disk)
NEW = "__no_site__"         # an upload before it is registered as a site lives in the no-site namespace


def _app(site=SITE, timeout=240) -> AppTest:
    """A session that has chosen ``site`` in the sidebar (None: nothing chosen yet)."""
    at = AppTest.from_file(MAIN, default_timeout=timeout)
    if site:
        at.session_state["site_id"] = site
    return at


def _open(page: str, site=SITE) -> AppTest:
    at = _app(site).run()
    if page != "overview":
        at.switch_page(f"app_pages/{page}.py").run()
    assert not at.exception, (page, [e.value for e in at.exception])
    return at


def _ask(question):
    at = _open("ask")
    at.chat_input[0].set_value(question).run()
    assert not at.exception, [e.value for e in at.exception]
    return at, at.session_state["agent_turns"][-1]


# --------------------------------------------------------------------------- structure
def test_flat_pages_overview_lands_and_there_is_no_trace_page():
    src = (APP / "main.py").read_text(encoding="utf-8")
    assert "PAGES = [" in src and '"Workspace"' not in src and '"Assurance"' not in src
    visible = [p.stem for p in (APP / "app_pages").glob("*.py") if p.stem != "states"]
    assert sorted(visible) == sorted(["ask", "sites", "forecast", "data", "models", "knowledge", "evaluation", "copilot", "rag_evaluation", "overview", "reports", "settings"])
    assert not (APP / "pages").exists()                      # the pages/ convention is gone
    assert not any("trace" in p.stem for p in (APP / "app_pages").glob("*.py"))
    assert _app(None).run().title[0].value == "Solar overview"
    at = _open("ask")
    assert at.title[0].value == "Ask" and at.chat_input


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_with_lazy_status_and_no_limitations_footer(page):
    at = _open(page)
    assert any(p.proto.popover.label == "System status" for p in at.sidebar.get("popover"))
    assert 'class="strip"' not in _bodies(at.sidebar.get("html"))
    assert 'class="strip"' not in _bodies(at.main.get("html"))
    assert "Limits:" not in _html(at)
    assert not any("limitations" in str(n.proto) for n in at.get("page_link"))


def test_no_hex_colour_in_any_page_or_component_and_no_emoji_and_valid_icon_syntax():
    hexes, emoji = re.compile(r"#[0-9A-Fa-f]{6}\b"), re.compile("[\U0001F300-\U0001FAFF☀-➿]")
    files = [APP / "main.py", *(APP / "app_pages").glob("*.py"), *(APP / "components").glob("*.py")]
    for f in files:
        text = f.read_text(encoding="utf-8")
        assert not hexes.search(text), f.name
        assert not emoji.search(text), f.name
        assert ":material/" not in re.sub(r":material/[a-z0-9_]+:", "", text), f.name


def test_one_token_dictionary_three_themes_one_switch(tmp_path, monkeypatch):
    from app import theme as T
    keys = {"surface", "border", "text", "text_muted", "accent", "prov_doc", "prov_data", "prov_model", "prov_tool",
            "state_ok", "state_caution", "state_refused"}
    assert set(T.THEMES) == {"emerald", "daylight", "graphite"} and T.active_theme() == "daylight"   # light default
    d = T.THEMES["daylight"]
    assert (d["ground"], d["surface"], d["border"], d["text"], d["text_muted"], d["accent"]) ==         ("#F7F9FA", "#FFFFFF", "#E3E9EC", "#0E1A1F", "#5E7079", "#047857")
    assert (d["prov_doc"], d["prov_data"], d["prov_model"], d["prov_tool"]) == ("#1D6FB8", "#117A68", "#B45309", "#6D4AAE")
    assert (d["state_ok"], d["state_caution"], d["state_refused"]) == ("#047857", "#B45309", "#5B6B73")
    for name, t in T.THEMES.items():
        assert keys <= set(t), name
        assert (T.THEME_DIR / f"{name}.toml").read_text(encoding="utf-8") == T.theme_toml(name), "regenerate themes"
    e = T.THEMES["emerald"]
    assert (e["ground"], e["surface"], e["border"], e["accent"], e["text"], e["text_muted"]) == \
        ("#080C11", "#0F1821", "#1B2C33", "#34D399", "#EAF2F0", "#7E93A1")
    assert (e["prov_doc"], e["prov_data"], e["prov_model"], e["prov_tool"]) == ("#5EA9E8", "#45C4AA", "#F0A03C", "#A98FE0")
    assert e["state_refused"] == "#7D8794"
    cfg = tmp_path / "config.toml"
    cfg.write_text('[theme]\nbase = "app/themes/daylight.toml"\n', encoding="utf-8")
    monkeypatch.setattr(T, "CONFIG", cfg)
    assert T.active_theme() == "daylight" and "--surface: #FFFFFF" in T.css_variables("daylight")


# --------------------------------------------------------------------------- Ask
def test_answer_has_badged_sentences_evidence_beneath_and_a_trace_drawer():
    at, turn = _ask(_question("T5-10"))
    assert turn["kind"] == "ok" and not any(c["api_attempts"] for c in turn["calls"])
    assert any(":green-badge[DATA]" in e.label for e in at.expander)          # level 1: badge on the sentence
    assert "0 API calls" in _html(at)
    assert "Claims verified" in _html(at) and 'class="bar"' in _html(at)       # confidence breakdown, always
    next(b for b in at.button if b.label == "Open trace").click().run()       # level 3: the drawer on this answer
    assert not at.exception and "Path through the graph" in _shown(at)


def test_abstention_is_a_slate_card_never_an_error():
    at, turn = _ask(_question("T6-04"))
    assert turn["out"]["answer"]["abstain_code"] == "A2_INSUFFICIENT_EVIDENCE"
    html = _html(at)
    assert not at.error and "card-error" not in html                         # never the error style
    assert 'class="card-head card-refused-head"' in html and "The evidence does not cover this" in html
    assert "below the threshold" in _shown(at)


def test_refused_cards_are_slate_and_errors_are_not():
    from app import theme as T
    css = T.STYLES
    assert '[class*="st-key-card_refused"] { border-left: 4px solid var(--state-refused)' in css
    assert "var(--state-error)" not in css.split('[class*="st-key-card_refused"]')[1].split("}")[0]
    assert T.THEMES["emerald"]["state_refused"] != T.THEMES["emerald"]["state_error"]


def test_hard_out_of_domain_shows_no_number_none_or_nan():
    at, turn = _ask(_question("T3-10"))
    assert turn["out"]["answer"]["abstain_code"] == "A1_OUT_OF_DISTRIBUTION"
    text = _shown(at)
    assert "rejected, no value" in text and "model Pmax" not in text
    assert not re.search(r"\bNone\b|\bnan\b", text)


@pytest.mark.parametrize("state,marker,has_number", [("in_domain", "Performance model: in domain", True),
                                                     ("soft", "extrapolated", True),
                                                     ("hard", "Performance model: rejected, no value", False)])
def test_prediction_card_three_states(state, marker, has_number):
    def script(state):
        from app.components.prediction_card import prediction_card
        raw = {"predicted_pmax": None if state == "hard" else 150.0, "prediction_interval": None if state == "hard"
               else [140.0, 160.0], "expected_mae": None if state == "hard" else 7.0, "in_domain": state == "in_domain",
               "expected_mae_extrapolated": state == "soft",
               "ood_reasons": {"in_domain": ["none"], "soft": ["gt_above_training"], "hard": ["gt_below_100"]}[state],
               # the model's own note on a rejection (src.predict) names the Python value; the card must drop it
               "notes": ["Hard out-of-domain: predicted_pmax, expected_mae and prediction_interval are None"]
               if state == "hard" else ["Model gradient_boosting (conditional, env)."]}
        prediction_card(raw)

    at = AppTest.from_function(script, args=(state,), default_timeout=60).run()
    text = _shown(at)
    assert not at.exception and marker in text and ("Performance model Pmax" in text) is has_number
    assert not re.search(r"\bNone\b|\bnan\b", text)


def test_cached_only_is_off_by_default_and_its_banner_comes_before_the_question(monkeypatch):
    from app.components import agent as A
    monkeypatch.setattr(A, "quota", lambda: {"left": 300, "limit": 450, "day": "2026-12-19", "key": True,
                                             "enough": True})
    at = _open("ask")
    assert not at.toggle[0].value and "Cached answers only: new questions" not in _shown(at)
    at.toggle[0].set_value(True).run()
    assert "Cached answers only: new questions will not be sent" in _shown(at)
    assert any(t.key == "cached_only_banner" for t in at.toggle)               # the switch is in the banner
    at.chat_input[0].set_value("How does snow affect vertical bifacial PV fences 8d1f?").run()
    assert "Cached-answers-only is on" in _shown(at) and any("Turn it off" in b.label for b in at.button)


@pytest.mark.parametrize("left,key,expect", [(0, True, "Daily LLM budget reached"),
                                             (300, False, "No API key is configured")])
def test_blocked_states_name_their_one_cause_before_asking(monkeypatch, left, key, expect):
    from app.components import agent as A
    monkeypatch.setattr(A, "quota", lambda: {"left": left, "limit": 450, "day": "2026-12-19", "key": key,
                                             "enough": left >= 6})
    text = _shown(_open("ask"))
    assert expect in text and sum(m in text for m in ("Daily LLM budget reached", "No API key is configured",
                                                      "Cached answers only: new questions")) == 1


@pytest.mark.parametrize("error,expect", [("ConnectError: getaddrinfo failed", "could not be reached"),
                                          ("429 RESOURCE_EXHAUSTED per minute", "refused the call (quota)"),
                                          ("daily_budget_exhausted: 450 calls", "Daily LLM budget reached")])
def test_a_technical_failure_names_its_actual_cause(monkeypatch, error, expect):
    from app.components import agent as A
    monkeypatch.setattr(A, "ask", lambda q, live, site_id=None: {"question": q, "kind": "llm_error", "out": None, "calls": [],
                                                   "error": error, "at": 1.0})
    at = _open("ask")
    at.chat_input[0].set_value("anything").run()
    assert expect in _shown(at)


def test_held_out_question_is_refused_until_scored():
    from app.components import agent as A
    b = json.loads((ROOT / "data" / "benchmark" / "benchmark.json").read_text(encoding="utf-8"))["questions"]
    for q in b:
        assert A.held_out_while_grading(q["question"]) is (q["split"] == "test"), q["id"]


@pytest.mark.parametrize("label", ["Look up a fact", "Run the performance model:", "Performance model, explained",
                                   "Query the data", "Not covered", "False premise",
                                   "Performance model outside its domain"])
def test_every_example_is_served_from_the_cache(label):
    at = _open("ask")
    next(b for b in at.button if b.label.startswith(label)).click().run()
    turn = at.session_state["agent_turns"][-1]
    assert not at.exception and turn["kind"] == "ok" and not any(c["api_attempts"] for c in turn["calls"])


def test_model_and_document_text_cannot_inject_markup():
    from app.components.answer import esc
    from app.components.ui import e
    out = esc("![x](https://evil.example/p.png) :red[hi] $5 <b>")
    assert "![" not in out and " :red[" not in out and "\\$5" in out
    assert e("<script>x</script>") == "&lt;script&gt;x&lt;/script&gt;"


# --------------------------------------------------------------------------- workspace and assurance
def _upload(df, name="plant.csv"):
    """Upload a file on Data: the chain runs by itself (to Train in these tests: see the offline fixture)."""
    at = _open("data", site=None)                   # a new dataset: no site chosen yet
    at.file_uploader[0].set_value((name, df.to_csv(index=False).encode(), "text/csv")).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _steps(at, key=NEW) -> dict:
    return {k: v["status"] for k, v in at.session_state["datasets"][key]["steps"].items()}


UP_TO_TRAIN = {s: "ok" for s in ("detect", "confirm", "clean", "check", "explore")}


def test_the_chain_runs_itself_with_no_clicks_and_each_step_keeps_one_rerun():
    from src.ingest import load_raw
    assert not [b for b in _open("data").button if "bundled" in b.label]     # no dataset is offered as the default
    at = _upload(load_raw(), "HIT.csv")
    assert _steps(at) == UP_TO_TRAIN                                 # one upload, zero clicks
    assert "Rows in" in _html(at) and "Pass" in _html(at) and "Excluded before training" in _shown(at)
    # the cards are a progress display: no step offers a run button, only a Re-run for debugging
    assert not [b for b in at.button if b.label in ("Detect the schema", "Clean", "Run the leakage check", "Explore")]
    assert not {t.label for t in at.text_input} & {"Site id", "Name"}                # nothing is typed
    next(b for b in at.button if b.label == "Re-run: Clean").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["datasets"][NEW]["stop_before"] == "train"   # a debugging re-run never trains by itself
    assert _steps(at) == UP_TO_TRAIN


def test_rejected_and_different_site_datasets_get_their_designed_states():
    from src.ingest import load_raw
    bad = load_raw().assign(time=lambda d: d["time"].astype(str).where(d.index > 20, "not a date"))
    at = _upload(bad)
    # 21 unparseable timestamps are quarantined row by row; only a column with NO parseable date refuses
    assert "Cleaning rejected the dataset" not in _html(at) and "Timestamp unparseable (individual rows)" in _html(at)
    at = _upload(load_raw().assign(module="X300"))
    assert _steps(at)["check"] == "ok"
    assert "different from" not in _shown(at)                       # an upload is never judged against one site


def test_a_physics_tie_is_the_one_stop_and_offers_every_candidate_within_the_margin():
    """No column is NAMED power: the unlabelled numeric columns are scored by how well irradiance explains them. The
    two currents and the real power column all score within the margin, so a person is asked, once, with all three;
    after the choice the chain carries on by itself."""
    df = _short().rename(columns={"Pmax": "X1"})
    at = _upload(df)
    assert _steps(at) == {"detect": "ok"}                            # stopped before Confirm, nothing below ran
    assert "Waiting for one decision: which column is power" in _html(at)
    radio = next(r for r in at.radio if r.label == "Column for power")
    assert "X1" in radio.options and len(radio.options) >= 2
    radio.set_value("X1").run()
    next(b for b in at.button if b.label == "Use 'X1' for power").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert _steps(at) == UP_TO_TRAIN
    m = at.session_state["datasets"][NEW]["mapping"]
    assert m.columns["power"] == "X1" and m.choices["power"]["decided_by"].startswith("a person")


def test_data_shows_one_outcome_line_and_the_steps_only_inside_the_disclosure():
    """Results, not procedure: no step card and no Re-run outside 'How this was derived'."""
    data = (ROOT / "tests" / "fixtures" / "SYNTHETIC_ambiguous_test.xlsx").read_bytes()
    at = _open("data", site=None)
    at.file_uploader[0].set_value(("SYNTHETIC_ambiguous_test.xlsx", data,
                                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")).run()
    assert not at.exception, [e.value for e in at.exception]
    html = _html(at)
    first = html[html.find('<div class="card'):]
    assert not first.startswith('<div class="card card-refused">'), first[:300]   # the °F day is repaired, not refused
    disclosure = next(e for e in at.expander if e.label == "How this was derived")
    inside = {b.label for b in disclosure.button}
    assert {b.label for b in at.button if b.label.startswith("Re-run")} <= inside      # re-runs only in there
    assert not [b for b in at.main.button if b.label.startswith("Re-run") and b.label not in inside]
    assert "Revert this repair" in inside                                            # every repair revertible, inside
    assert "Ambient_Temp_C — 24 values on 2012-03-12 were on a °F scale. Converted to °C." in html


def test_reverting_a_repair_reruns_the_chain_and_shows_what_changed():
    data = (ROOT / "tests" / "fixtures" / "SYNTHETIC_ambiguous_test.xlsx").read_bytes()
    at = _open("data", site=None)
    at.file_uploader[0].set_value(("SYNTHETIC_ambiguous_test.xlsx", data,
                                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")).run()
    next(b for b in at.button if b.label == "Revert this repair").click().run()
    assert not at.exception, [e.value for e in at.exception]
    ds = at.session_state["datasets"][NEW]
    assert ds["disabled_repairs"] == ["temperature_units:Ambient_Temp_C"]
    html = _shown(at)
    assert "What changed" in html and "reverted" in html
    # without the repair, 12 March is quarantined: 13 days remain, and no fixed minimum refuses them any more
    assert "Refused at Clean" not in html
    assert any(b.label == "Restore this repair" for b in at.button)


def _short():
    from src.ingest import load_raw
    raw = load_raw()
    return raw[raw["time"] < "2010-02-15"].reset_index(drop=True)


def test_broken_upload_with_sentinels_is_cleaned_and_every_count_shown():
    df = _short().astype({"Tamb": object})
    df.loc[5:24, "Gt"] = -999
    df.loc[30:39, "Tamb"] = "N/A"
    at = _upload(df)
    html = _html(at)
    assert "Cleaning rejected" not in html and "Rows in" in html
    assert "Sentinel standing in for null (numeric: -999, -9999, 9999 ...)" in html and ">20<" in html
    assert "Mixed units in one column" in html and "none found" in html          # zero counts are listed too


def test_broken_upload_with_duplicate_and_unsorted_timestamps_is_fixed_and_reported():
    base = _short()
    df = pd.concat([base, base.iloc[100:110]]).sample(frac=1.0, random_state=0)
    at = _upload(df)
    html = _html(at)
    assert "Cleaning rejected" not in html
    assert "10 agreed exactly, 0 disagreed" in html and "sorted by timestamp" in html


def test_broken_upload_with_no_daylight_rows_is_refused_with_the_rule():
    at = _upload(_short().assign(Gt=5.0, Pmax=0.0))
    steps = _steps(at)
    if "confirm" not in steps:                                       # no plausible irradiance column: waits on Confirm
        assert "Waiting for a mapping" in _shown(at)
        return
    html = _html(at)
    assert steps["clean"] == "failed" and "check" not in steps      # halts at the failed step, names it
    assert "Refused at Clean" in html and "No daylight rows" in html       # the one outcome line names rule


@pytest.mark.parametrize("column", ["Pmax (kW)", "Pmax"])
def test_kilowatt_file_is_converted_and_flagged(column):
    from src.ingest import load_raw
    df = load_raw().assign(Pmax=lambda d: d["Pmax"] / 1000).rename(columns={"Pmax": column})
    at = _upload(df, "kw.csv")
    ds = at.session_state["datasets"][NEW]
    assert ds["mapping"].units["power"] == "kW"
    cap = {r.ladder: r for r in ds["ingest"]["ladders"].values()}["capacity"]
    assert 150 < cap.value < 300 and cap.rung == "STC extrapolation"     # derived in watts after the kW conversion


def test_the_right_sheet_is_picked_by_content_and_the_readme_is_never_detected():
    data = (ROOT / "tests" / "fixtures" / "SYNTHETIC_ambiguous_test.xlsx").read_bytes()
    at = _open("data", site=None)
    at.file_uploader[0].set_value(("SYNTHETIC_ambiguous_test.xlsx", data,
                                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")).run()
    assert not at.exception, [e.value for e in at.exception]
    text = _shown(at)
    assert "Sheet 'data'" in text and "skipped as documentation: 'READ_ME'" in text
    assert at.selectbox[0].value == "data"                          # the dropdown stays, as an override
    ds = at.session_state["datasets"][NEW]
    assert ds["name"].endswith("[data]") and ds["table_choice"]["sheet"] == "data"


def test_upload_registers_the_site_it_describes_with_no_form(monkeypatch):
    """The whole chain, no clicks, through Register: the site is created from what ingestion derived."""
    import shutil

    from app.components import findings as F
    from app.components import upload_chain as U
    from src.registry import site_dir, site_metadata
    monkeypatch.setattr(U, "AUTO_STOP_BEFORE", None)
    # the candidate-cause ledger runs the local NLI verifier (minutes on CPU); stubbed here, tested on its own
    monkeypatch.setattr(F, "_hypotheses", lambda sid, w, ev: {
        "ledger": [], "explained": False, "supported_causes": [], "refused_causes": ["soiling"],
        "no_explanation": {"verdict": "SUPPORTED"}, "llm_calls": 0})
    at = _upload(_short(), "e2e_probe_plant.csv")
    sid = at.session_state["site_id"]
    try:
        assert sid and sid != NEW and _steps(at, sid)["register"] == "ok"
        prov = site_metadata(sid)["field_provenance"]
        assert prov["site_id"]["source"] == "read" and "column 'module'" in prov["site_id"]["method"]
        assert prov["rated_capacity_w"]["source"] == "fitted" and prov["rated_capacity_w"]["confidence"]
        assert prov["site_state"]["value"] == "ACCUMULATING"
        assert all(v["source"] in ("read", "fitted", "inferred", "absent") for k, v in prov.items()
                   if k != "site_state")
        assert "Site registered" in _html(at)
        assert F.cached(sid) is None  # Upload should not trigger a costly replay.
        at.session_state[f"data_tabs_{sid}"] = "Analysis"
        at.run()
        at.button(key=f"findings_{sid}").click()
        at.session_state[f"data_tabs_{sid}"] = "Analysis"
        at.run()
        assert not at.exception
        f = F.cached(sid)
        assert f is not None and f["replay"]["rows"] > 0 and f["llm_calls"] == 0
        assert "days replayed" in _shown(at)
    finally:
        if sid and sid not in (NEW, SITE):
            shutil.rmtree(site_dir(sid), ignore_errors=True)


def test_knowledge_probe_reports_nothing_above_threshold():
    at = _open("knowledge")
    at.text_input[0].set_value("quantum entanglement of photons in qubits")    # submitted with the form
    next(b for b in at.button if b.label == "Retrieve").click().run()
    assert not at.exception and "Nothing relevant enough was retrieved" in _shown(at)


def test_evaluation_is_sealed_until_scored_then_only_reads():
    from app.components import agent as A
    from app.components import artifacts
    sealed = A.EVALUATION / "sealed"
    sealed.mkdir()
    (sealed / "mechanical_metrics.md").write_text("# Synthetic\n\nSENTINEL-RESULT\n", encoding="utf-8")
    real = artifacts.EVALUATION
    try:
        artifacts.EVALUATION = A.EVALUATION
        at = _open("evaluation")
        assert "sealed until the grading sheet" in _shown(at) and "SENTINEL-RESULT" not in _shown(at)
        (A.EVALUATION / "hand_grading_scores.json").write_text("{}", encoding="utf-8")
        at.run()
        assert not at.exception and "SENTINEL-RESULT" in _shown(at)
    finally:
        artifacts.EVALUATION = real


def test_evaluation_ends_with_the_api_limitations_list_and_the_run_provenance():
    from api.routes.system import limitations
    at = _open("evaluation")
    text = _shown(at)
    assert all(item["statement"][:40] in text for item in limitations()["limitations"])
    assert all(k in text for k in ("Commit", "Run date", "Model version", "Corpus version"))


def test_each_constraint_appears_once_where_it_applies():
    at = _open("sites")
    assert "Day-ahead is unvalidated" not in _shown(at)                     # no banner before a result
    for page in ("ask", "sites", "data", "models", "knowledge"):
        text = _shown(_open(page))
        assert "What these results can and cannot show" not in text and "Limits:" not in text


def test_all_nine_states_are_reachable_on_the_previews_page():
    at = _open("states")
    text = _shown(at) + " ".join(s.label for s in at.status)
    for marker in ("No site is registered", "No dataset loaded", "rejected at schema validation", "Different site",
                   "Daily LLM budget reached", "could not be reached", "Cached answers only: new questions",
                   "Nothing relevant enough was retrieved", "Training models for this site"):
        assert marker in text, marker


def test_demo_cannot_write_to_the_evaluation_results():
    from app.components import demo_guard as G
    target = str(Path(G.PROTECTED) / "x.json")
    for event, args in (("open", (target, "w", 0)), ("open", (target, None, 0x100 | 1)), ("os.remove", (target, -1)),
                        ("os.rename", (str(ROOT / "a"), target, -1, -1))):
        with pytest.raises(G.EvaluationWriteBlocked):
            G.check(event, args)
    G.check("open", (target, "r", 0))


def test_numbers_have_one_format_per_quantity():
    from app.components import fmt
    assert (fmt.power(113.2049), fmt.mae(4.6700001), fmt.irradiance(800.4)) == ("113.2 W", "4.67 W", "800 W/m²")
    assert all(fmt.power(x) == fmt.MISSING for x in (None, float("nan"), float("inf"), "x"))


def test_the_ask_trace_names_which_task_served_the_answer():
    from app.components.answer import task_served
    assert task_served({"tool_call": {"tool": "predict_conditional"}}) == "PV performance model"
    assert task_served({"tool_call": {"tool": "predict_historical"}}) == "PV performance model"
    assert task_served({"tool_call": {"tool": "predict_forecast"}}) == "PV power forecast"
    assert task_served({"route": "RAG"}) == "neither: no model ran"
    at, turn = _ask(_question("T3-03"))
    assert task_served(turn["out"]["routing"]) == "PV performance model"
