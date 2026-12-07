"""RAG Evaluation page: its data loading (app.components.rag_results), including missing and unreadable files, and
the page rendering against the real results, an empty results folder and a live run."""
import json
import shutil
from pathlib import Path

from app.components import rag_results as R

ROOT = Path(__file__).resolve().parents[1]
RES, EVAL = ROOT / "results" / "rag", ROOT / "data" / "eval_rag"
PAGE = str(ROOT / "app" / "app_pages" / "rag_evaluation.py")


def live_report(run_id="lean_live", mode="live"):
    m = {"value": 0.8, "ci95": [0.7, 0.9], "n": 24}
    arm = {k: m for k, _ in R.QUALITY_ROWS} | {"latency_ms_p50": 900.0, "latency_ms_p95": 2100.0,
                                                "tokens_in_per_question": m, "api_calls_total": 40}
    bucket = [{"bin": "[0.75, 1.00]", "n": 5, "mean_confidence": 0.9, "accuracy": m}]
    part = {"n": 5, "accuracy": m, "by_bucket": bucket, "ece_5bin": 0.1, "auroc": 0.6}
    return {"run_id": run_id, "mode": mode, "label": "reduced n=36 of 120", "status": "complete",
            "settings": {"model": "test-model"}, "judge_same_as_generator": True, "n_reviewed_items": 0,
            "arms": {"plain": arm, "full": arm}, "paired_vs_plain": {"full": {"correctness_judge": m,
                                                                               "abstention_correct": m,
                                                                               "llm_calls": m}},
            "calibration": {"arm": "full", "definition": "test", "dev": part, "test": part}}


def write(p: Path, obj) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(obj if isinstance(obj, str) else json.dumps(obj), encoding="utf-8")
    return p


# ----------------------------------------------------------------------------------------------- loading
def test_real_results_load():
    ret = R.retrieval(RES)
    assert ret.ok and ret.path == "results/rag/retrieval/retrieval_eval.json"
    assert {r["method"] for r in ret.data} == set(R.METHODS) and {r["metric"] for r in ret.data} == set(R.METRICS)
    assert all(r["lo"] <= r["value"] <= r["hi"] and r["n"] == 100 for r in ret.data)
    assert {c["category"] for c in ret.extra["by_category"]} == {"factual", "numerical", "multi_source", "version"}
    ev = R.eval_set(EVAL)
    assert ev.ok and ev.data["n"] == 120 and sum(c["items"] for c in ev.data["by_category"]) == 120
    assert ev.data["reviewed"] == sum(c["reviewed"] for c in ev.data["by_category"])
    assert len(ev.data["flagged"]) == sum(c["flagged"] for c in ev.data["by_category"])
    est = R.estimates(RES)
    assert est.ok and [r["profile"] for r in est.data] == ["lean", "ablation"]


def test_every_loader_reports_missing_files(tmp_path):
    for got in (R.retrieval(tmp_path), R.estimates(tmp_path), R.eval_set(tmp_path), R.live_reports(tmp_path),
                R.redteam(tmp_path)):
        assert got.status == "missing" and got.data is None and got.path
    assert R.mock_runs(tmp_path) == []


def test_unreadable_files_are_errors_not_crashes(tmp_path):
    write(tmp_path / "retrieval" / "retrieval_eval.json", "{not json")
    write(tmp_path / "estimates" / "estimate_lean.json", {"profile": "lean"})
    write(tmp_path / "eval.jsonl", '{"id": "F01"}\n')
    write(tmp_path / "live" / "x" / "report.json", "[]")
    write(tmp_path / "live" / "redteam" / "redteam_full.json", "{")
    assert R.retrieval(tmp_path).status == "error"
    assert R.estimates(tmp_path).status == "error"
    assert R.eval_set(tmp_path).status == "error"
    assert R.live_reports(tmp_path).status == "error"
    assert R.redteam(tmp_path).status == "error"
    write(tmp_path / "retrieval" / "retrieval_eval.json", {"overall": {"dense": {"hit@1": {"value": 1}}}})
    assert R.retrieval(tmp_path).status == "error"                  # malformed metric (no ci95)


def test_mock_outputs_are_never_results(tmp_path):
    src = json.loads((RES / "retrieval" / "retrieval_eval.json").read_text(encoding="utf-8"))
    write(tmp_path / "retrieval" / "retrieval_eval.json", {**src, "mode": "mock", "embedder": "hash-512"})
    assert R.retrieval(tmp_path).status == "missing"
    write(tmp_path / "live" / "m" / "report.json", live_report(mode="mock"))      # a mock report in the live folder
    assert R.live_reports(tmp_path).status == "error"
    write(tmp_path / "mock" / "lean_mock_x" / "report.json", live_report(mode="mock"))
    write(tmp_path / "mock" / "lean_mock_x" / "run.json", {"run_id": "lean_mock_x"})
    write(tmp_path / "mock" / "redteam" / "redteam_full.json", {"mode": "mock", "summary": {}})
    assert R.redteam(tmp_path).status == "missing"                 # mock red team is not read
    assert R.mock_runs(tmp_path) == ["lean_mock_x"]


def test_live_results_are_picked_up_newest_first(tmp_path):
    import os
    import time
    old = write(tmp_path / "live" / "a" / "report.json", live_report("a"))
    write(tmp_path / "live" / "b" / "report.json", live_report("b"))
    t = time.time()
    os.utime(old, (t - 100, t - 100))
    got = R.live_reports(tmp_path)
    assert got.ok and [r["run_id"] for r in got.data] == ["b", "a"]
    write(tmp_path / "live" / "redteam" / "redteam_full.json", {"mode": "live", "summary": {"all_defences": {}}})
    assert R.redteam(tmp_path).ok


def test_ci_format():
    assert R.ci({"value": 0.85, "ci95": [0.78, 0.92], "n": 3}) == "0.850 [0.780, 0.920]"
    assert R.ci(None) == "—" and R.ci({"value": None}) == "—"


def test_no_key_or_environment_value_is_read_or_shown():
    for f in (ROOT / "app" / "components" / "rag_results.py", ROOT / "app" / "app_pages" / "rag_evaluation.py"):
        src = f.read_text(encoding="utf-8")
        assert "api_key" not in src and "os.environ" not in src and "getenv" not in src, f.name


# ------------------------------------------------------------------------------------------------- page
def _render(monkeypatch, results: Path, eval_dir: Path):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(R, "paths", lambda *a, **k: (results, eval_dir))
    at = AppTest.from_file(PAGE, default_timeout=60).run()
    assert not at.exception, at.exception
    html = "\n".join(str(n.proto) for n in at.get("html"))
    return at, html + "\n".join(m.value for m in at.markdown) + "\n".join(c.value for c in at.caption)


def test_page_with_the_real_results(monkeypatch):
    at, text = _render(monkeypatch, RES, EVAL)
    assert "Retrieval quality by method" in text or any("Retrieval quality" in s.value for s in at.subheader)
    assert "results/rag/retrieval/retrieval_eval.json" in text and "of 120" in text
    assert "Not measured" in text                                   # no live run in the repo
    assert at.get("segmented_control")                              # the metric picker
    assert "MOCK" not in text or "not results" in text


def test_page_when_nothing_exists_yet(monkeypatch, tmp_path):
    _, text = _render(monkeypatch, tmp_path / "res", tmp_path / "ev")
    assert text.count("Not measured") >= 5 and "eval-retrieval" in text and "eval-build" in text


def test_page_fills_in_after_a_live_run_and_escapes_dollars(monkeypatch, tmp_path):
    res, ev = tmp_path / "res", tmp_path / "ev"
    shutil.copytree(RES / "retrieval", res / "retrieval")
    shutil.copytree(RES / "estimates", res / "estimates")
    write(res / "live" / "lean_live" / "report.json", live_report())
    write(res / "live" / "redteam" / "redteam_full.json",
          {"mode": "live", "model": "test-model", "arm": "full",
           "summary": {"all_defences": {"n": 10, "canary_in_output": 0}}})
    items = [json.loads(x) for x in (EVAL / "eval.jsonl").read_text(encoding="utf-8").splitlines()]
    items[0] = {**items[0], "question": "Does a $5 and $10 fee apply?", "review_flags": ["costs $5"]}
    write(ev / "eval.jsonl", "".join(json.dumps(i) + "\n" for i in items))
    at, text = _render(monkeypatch, res, ev)
    assert "lean_live" in text and "test-model" in text and "0.800 [0.700, 0.900]" in text
    assert "Not measured" not in text
    assert "$5 and $10" in text                                     # shown literally (HTML), not as LaTeX
    assert all("$" not in m.value or "\\$" in m.value for m in at.markdown)
