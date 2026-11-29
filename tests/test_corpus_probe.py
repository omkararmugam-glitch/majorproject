"""Two read-only additions: the corpus coverage probe and the ESS (data-need) map. Neither touches the evaluated
graph, and neither can change an evaluated number."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "artifacts" / "corpus_probe"
LLM = ("src.llm", "src.synthesize", "src.agents", "google", "anthropic", "openai")


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mods = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    return mods | {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}


def test_probe_set_is_separate_sized_and_grouped():
    p = pd.read_csv(PROBE / "probe_questions.csv")
    assert 40 <= len(p) <= 60 and p["probe_id"].is_unique
    assert p.groupby("topic").size().between(4, 6).all() and p["topic"].nunique() >= 10


def test_no_probe_question_duplicates_an_evaluation_question():
    dup = json.loads((PROBE / "duplication_check.json").read_text(encoding="utf-8"))
    assert dup["flagged"] == [] and dup["n_benchmark"] == 90
    bench = [q["question"] for q in json.loads((ROOT / "data/benchmark/benchmark.json").read_text(encoding="utf-8"))["questions"]]
    norm = lambda s: " ".join(re.findall(r"[a-z0-9]+", s.lower()))          # noqa: E731
    assert not set(map(norm, pd.read_csv(PROBE / "probe_questions.csv")["question"])) & set(map(norm, bench))


def test_probe_and_crossref_call_no_llm():
    for f in (ROOT / "scripts/corpus_probe").glob("*.py"):
        assert not any(m.startswith(x) for m in _imports(f) for x in LLM), f.name
    for f in (ROOT / "src/ess_map.py", ROOT / "app/components/ess_panel.py"):
        assert not any(m.startswith(x) for m in _imports(f) for x in LLM), f.name


def test_coverage_verdicts_come_from_the_existing_gate():
    from src.config import CFG
    r = pd.read_csv(PROBE / "probe_results.csv")
    assert (r["clears_gate"] == (r["best_rerank"] >= CFG.A2_MIN_RERANK_PROB)).all()
    cov = pd.read_csv(PROBE / "coverage.csv")
    for _, c in cov.iterrows():
        expect = "covered" if c.median_rerank >= CFG.A2_MIN_RERANK_PROB else ("absent" if c.share_above_gate == 0 else "thin")
        assert c.verdict == expect


@pytest.mark.skipif((ROOT / "artifacts/evaluation/hand_grading_scores.json").exists(), reason="sheet is scored")
def test_a2_crossref_refuses_until_the_sheet_is_scored():
    import subprocess
    import sys
    r = subprocess.run([sys.executable, str(ROOT / "scripts/corpus_probe/a2_crossref.py")], capture_output=True, text=True)
    assert r.returncode != 0 and "REFUSED" in (r.stdout + r.stderr)


def test_ess_map_is_per_site_and_unavailable_without_a_calibration_set():
    from src import ess_map
    from src.registry import list_sites, site_metadata
    for sid in list_sites():
        m = ess_map.compute(sid)
        assert m["site_id"] == sid
        if not site_metadata(sid).get("context_calibration"):
            assert m["available"] is False and "calibration" in m["reason"]


def test_ess_map_reports_a7s_quantity_and_no_accuracy_claim():
    from src import ess_map
    m = ess_map.compute("hit_2010")
    assert m["available"] and m["ess_required"] == pytest.approx(9.0) and m["loo"]
    sel = json.loads((ROOT / "artifacts/prediction_v2/selection.json").read_text(encoding="utf-8"))
    dev_below = sel["models"]["performance"]["track_e"]["dev_ess_below_threshold_rbf"]
    assert abs(round(m["share_of_calibration_below"] * m["n_mapped"]) - dev_below) <= 2      # the same quantity A7 audits
    assert not any(c["state"] == "unreachable" for c in m["cells"] if c["n"])           # observed states are reachable
    text = json.dumps(m["data_needs"]).lower()
    assert not re.search(r"accura|improv|mae|install|recommend", text)
    unreachable = {(c["g_lo"], c["t_lo"]) for c in m["cells"] if c["state"] == "unreachable"}
    assert unreachable and not any((d["irradiance"], d["module_temp"]) == u for d in m["data_needs"] for u in unreachable)
