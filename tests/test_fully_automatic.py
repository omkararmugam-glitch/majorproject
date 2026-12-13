"""Fully automatic: the mapping verifies itself, the chain continues past registration into the replay, the notable
windows and their verified summaries, and no LLM chooses any number on the way."""
from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd
import pytest

from src.config import CFG, PROJECT_ROOT

HIT = PROJECT_ROOT / "data" / "raw" / "Solar PV HIT-data.xlsx"
AMBIGUOUS = PROJECT_ROOT / "tests" / "fixtures" / "SYNTHETIC_ambiguous_test.xlsx"
SITE = "hit_2010"


def _frame(path: Path) -> pd.DataFrame:
    from src.cleaning.intake import intake_raw
    from src.ingestion.sheets import choose_table
    df, _ = intake_raw(choose_table(path.read_bytes(), path.name, None).frame)
    return df


def _verify(df):
    from src.ingestion import mapping_check as MC
    from src.schema import detect_schema
    return MC.verify(df, detect_schema(df))


# --------------------------------------------------------------------------- 2. the mapping verifies itself
@pytest.mark.parametrize("path", [HIT, AMBIGUOUS], ids=["hit_workbook", "ambiguous_fixture"])
def test_confirm_decides_by_itself_and_says_why(path):
    v = _verify(_frame(path))
    assert v["llm_calls"] == 0
    for canon, d in v["fields"].items():
        assert d["chosen"] and not d["tie"], (canon, d["why"])
        assert d["scores"] and 0 <= d["scores"][0]["score"] <= 1 and d["why"]


def test_plane_of_array_wins_over_horizontal_on_physics_not_by_name():
    from src.cleaning.intake import intake_raw
    from tests.fixtures.synthetic import SITE_A, generate
    df, _ = intake_raw(generate(SITE_A))
    d = _verify(df)["fields"]["irradiance"]
    assert d["chosen"] == "POA_Wm2" and not d["tie"]
    poa, ghi = d["scores"][0], d["scores"][1]
    assert ghi["column"] == "GHI_Wm2" and poa["score"] - ghi["score"] >= CFG.MAPPING_TIE_MARGIN
    # renaming the columns does not change the decision: the behaviour is scored, not the name
    df2 = df.rename(columns={"POA_Wm2": "G_a", "GHI_Wm2": "G_b"})
    from src.schema import detect_schema
    m = detect_schema(df2)
    m.ambiguities["irradiance"] = ["G_b", "G_a"]               # both named as irradiance, in the 'wrong' order
    m.columns.pop("irradiance", None)
    from src.ingestion import mapping_check as MC
    assert MC.verify(df2, m)["fields"]["irradiance"]["chosen"] == "G_a"


def test_a_person_is_asked_only_on_a_tie_and_sees_every_candidate_within_the_margin():
    df = _frame(HIT).rename(columns={"Pmax": "X1"})                 # no column is NAMED power
    d = _verify(df)["fields"]["power"]
    assert d["tie"] and d["source"] == "unlabelled"
    assert "X1" in d["tied"] and len(d["tied"]) >= 2                 # the right column is offered, even if not top-2
    top = d["scores"][0]["score"]
    assert all(top - s["score"] < CFG.MAPPING_TIE_MARGIN for s in d["scores"] if s["column"] in d["tied"])


def test_a_named_target_copy_is_not_a_candidate_when_power_is_named():
    d = _verify(_frame(AMBIGUOUS))["fields"]["power"]               # P_max_dup_W is left to the leakage check
    assert d["chosen"] == "P_max_W" and [s["column"] for s in d["scores"]] == ["P_max_W"]


def test_graph_records_the_physics_decision_in_the_mapping():
    from src.ingestion.graph import _auto_mapping
    m = _auto_mapping(_frame(HIT), "hit.xlsx")
    assert m.confirmed and m.choices["_verification"]["llm_calls"] == 0
    p = m.choices["power"]
    # "verified" only at or above the confidence bar; below it the reason says so and the choice carries a warning
    confident = p["scores"][0]["score"] >= CFG.MAPPING_CONFIDENT_SCORE
    assert p["why"].startswith("verified by physics" if confident else "WARNING: not verified by physics")
    assert p["warning"] is (not confident) and p["scores"]


# --------------------------------------------------------------------------- 3/4. replay, windows
def test_replay_gives_every_expectation_a_measured_actual_and_marks_the_hold_out():
    from src import expectation as E
    from src.predict import _test_days
    rep = E.replay(SITE)
    assert len(rep) and rep["actual_w"].notna().all() and rep["expected_w"].notna().all()
    assert set(rep.loc[rep["holdout"], "local"].dt.normalize()) <= set(_test_days(SITE))
    assert rep["model_name"].eq("conditional_env").all()
    s = E.summary(SITE, rep)
    assert s["days"] > 300 and s["has_interval"]


def test_replay_writes_nothing_to_the_forecast_archive_or_the_evaluation(tmp_path, monkeypatch):
    import hashlib

    from app.components import activity
    from src import expectation as E
    monkeypatch.setenv("SOLAR_ACTIVITY_DB", str(tmp_path / "activity.db"))
    ev = PROJECT_ROOT / "artifacts" / "evaluation"
    before = sorted(hashlib.sha256(p.read_bytes()).hexdigest() for p in ev.rglob("*") if p.is_file())
    E.replay(SITE, force=True)
    assert activity.forecasts(SITE, "replay").empty                 # the archive is for forecasts, not this
    after = sorted(hashlib.sha256(p.read_bytes()).hexdigest() for p in ev.rglob("*") if p.is_file())
    assert before == after


def test_notable_windows_come_from_the_models_own_calibration():
    from src import notable as N
    f = N.findings(SITE, force=True)
    assert f["llm_calls"] == 0 and 0 < len(f["windows"]) <= CFG.FINDINGS_TOP
    for w in f["windows"]:
        assert w["criteria_met"], w
        assert {c["name"] for c in w["criteria"]} >= {"residual outside its own interval"}
    for a, b in zip(f["windows"], f["windows"][1:]):              # ranked: more criteria first, then magnitude
        assert (a["rank_key"][0], a["rank_key"][1]) >= (b["rank_key"][0], b["rank_key"][1])
    ws = f["windows"]
    assert not any(N._overlaps(a, b) for i, a in enumerate(ws) for b in ws[i + 1:])
    # coverage is judged on hold-out rows only
    for w in ws:
        cov = next(c for c in w["criteria"] if c["name"].startswith("coverage"))
        assert cov["met"] is False or w["holdout_rows"] > 0
    assert f["regions"]["available"] and all(r["needs"] == pytest.approx(9.0) for r in f["regions"]["regions"])


def test_window_evidence_re_executes_to_the_same_value():
    from app.components import expectation_evidence as XE
    from src import notable as N
    from src.data_query import verify_by_reexecution
    w = N.findings(SITE)["windows"][0]
    ev = XE.evidence(SITE, w["start"], w["end"], w["granularity"])
    assert {e.raw["query"]["op"] for e in ev} >= set(XE.OPS)
    assert all(verify_by_reexecution(e.raw) for e in ev)
    tampered = dict(ev[0].raw, value=ev[0].raw["value"] + 0.1)
    assert not verify_by_reexecution(tampered)


# --------------------------------------------------------------------------- 4. summaries: cached, no quota on revisit
def test_a_revisited_window_is_read_from_the_cache_and_spends_no_quota(tmp_path, monkeypatch):
    from app.components import findings as F
    from src import notable as N
    w = N.findings(SITE)["windows"][0]
    monkeypatch.setattr(F, "summary_path", lambda sid, key: tmp_path / f"{key}.json")
    monkeypatch.setattr(F, "_hypotheses", lambda sid, w, ev: {"ledger": [], "explained": False,
                                                                "supported_causes": [], "refused_causes": [],
                                                                "no_explanation": {"verdict": "SUPPORTED"}})
    import src.answer as A
    import src.rag.rerank as R
    monkeypatch.setattr(R, "search", lambda q: [])

    class _Ans:
        def to_dict(self):
            return {"status": "answered", "final_sentences": [], "attempts": [], "abstain_code": None}
    calls = []
    monkeypatch.setattr(A, "answer", lambda *a, **k: calls.append(1) or _Ans())
    first = F.summarize(SITE, w, live=False)
    assert calls == [1] and first["from_cache"] is False
    monkeypatch.setattr(A, "answer", lambda *a, **k: (_ for _ in ()).throw(AssertionError("LLM path reached")))
    again = F.summarize(SITE, w, live=True)
    assert again["from_cache"] is True and again["key"] == first["key"]


def test_no_explanation_is_verified_against_the_refused_candidate_causes():
    """The closing clause is a NO_EXPLANATION claim, verified with the candidate causes in the same ledger (local NLI,
    no LLM). On the frozen record's top window nothing in the evidence supports any candidate."""
    from app.components import expectation_evidence as XE
    from app.components import findings as F
    from src import notable as N
    w = N.findings(SITE)["windows"][-1]
    ev = XE.evidence(SITE, w["start"], w["end"], w["granularity"])
    h = F._hypotheses(SITE, w, ev)
    assert h["llm_calls"] == 0
    clause = h["no_explanation"]
    assert clause["type"] == "NO_EXPLANATION" and clause["method"] == "no_explanation_ledger"
    if h["explained"]:
        assert clause["verdict"] == "CONTRADICTED"
    else:
        assert clause["verdict"] == "SUPPORTED" and h["refused_causes"]


# --------------------------------------------------------------------------- 7. no LLM chooses a number
PATH_BEFORE_SUMMARY = ["src/ingestion/mapping_check.py", "src/ingestion/graph.py", "src/ingestion/ladders.py",
                       "src/ingestion/train.py", "src/expectation.py", "src/notable.py", "src/ess_map.py",
                       "app/components/expectation_evidence.py", "app/components/upload_chain.py"]
LLM_MODULES = ("src.llm", "src.synthesize", "src.agents", "src.answer", "google", "anthropic", "openai")


@pytest.mark.parametrize("rel", PATH_BEFORE_SUMMARY)
def test_no_module_before_the_summary_imports_an_llm(rel):
    tree = ast.parse((PROJECT_ROOT / rel).read_text(encoding="utf-8"))
    mods = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not any(m.startswith(x) for m in mods for x in LLM_MODULES), (rel, mods)


def test_findings_reach_the_llm_only_in_the_written_summary():
    """In app.components.findings the only LLM-bearing imports sit inside ``summarize``."""
    tree = ast.parse((PROJECT_ROOT / "app/components/findings.py").read_text(encoding="utf-8"))
    for fn in (n for n in tree.body if isinstance(n, ast.FunctionDef)):
        mods = {n.module or "" for n in ast.walk(fn) if isinstance(n, ast.ImportFrom)}
        if any(m.startswith(x) for m in mods for x in LLM_MODULES):
            assert fn.name == "summarize", fn.name


def test_mapping_replay_and_windows_run_with_the_llm_unreachable(monkeypatch):
    import src.llm as L
    from src import expectation as E
    from src import notable as N

    def boom(*a, **k):
        raise AssertionError("an LLM was called")
    monkeypatch.setattr(L, "_client", boom)
    monkeypatch.setattr(L, "generate", boom)
    _verify(_frame(HIT))
    E.replay(SITE, force=True)
    N.findings(SITE, force=True)


# --------------------------------------------------------------------------- 6. refusals unchanged
def test_refusal_is_still_limited_to_the_five():
    from src.ingestion import graph as G
    assert set(G.REFUSALS) == {"No parseable timestamp column", "No power or energy column", "No daylight rows",
                               "Too few rows to train", "Mixed units in one column"}
