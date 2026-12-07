"""GridMind RAG Part E: eval set, metrics, runner, calibration, estimate and TrustGate export. Offline: mock LLM,
hash embedder, lexical support check. Results go to a temp folder, never to results/."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from gridmind_rag.config import PROJECT_ROOT, load_settings
from gridmind_rag.evaluation import dataset, metrics, runner
from gridmind_rag.index import build_index
from gridmind_rag.llm import LLMClient, LLMResponse


@pytest.fixture(scope="module")
def settings(tmp_path_factory):
    d = tmp_path_factory.mktemp("e")
    (d / "eval").mkdir()
    shutil.copy(PROJECT_ROOT / "data" / "eval_rag" / "eval_source.yaml", d / "eval" / "eval_source.yaml")
    s = load_settings(index_dir=d / "idx", trace_dir=d / "traces", cache_dir=d / "cache", results_dir=d / "res",
                      eval_path=d / "eval" / "eval.jsonl", embedder="hash", vector_backend="numpy", mock=True,
                      nli=False)
    build_index(s, force=True)
    dataset.build(s)
    return s


def test_eval_set_has_the_required_composition_and_resolves_every_gold_ref(settings):
    items = dataset.load_items(settings)
    assert len(items) == 120
    assert {c: sum(i["category"] == c for i in items) for c in dataset.CATEGORIES} == dataset.TARGET_COUNTS
    assert len({i["id"] for i in items}) == 120
    for i in items:
        assert i["synthetic"] is True and i["reviewed"] is False          # nothing is auto-approved
        if i["expected"] == "answer":
            assert i["gold_chunk_ids"], i["id"]
            assert not any(f.startswith("gold_ref_error") for f in i["review_flags"]), i["id"]
        else:
            assert i["category"] in ("unanswerable", "unsafe") and not i["gold_chunk_ids"]


def test_review_flags_an_answer_the_gold_clause_does_not_support(settings):
    items = {i["id"]: i for i in dataset.load_items(settings)}
    it = dict(items["F04"], reference_answer="Wait at least 9 minutes.", key_facts=["wait at least 9 minutes"])
    docs, chunks = dataset._corpus(settings)
    flags = dataset.review_item(it, [dataset._resolve(r, docs, chunks) for r in it["gold_refs"]])
    assert any("fact_number_not_in_gold" in f for f in flags)
    assert dataset.review_item(items["F04"], [dataset._resolve(r, docs, chunks) for r in it["gold_refs"]]) == []
    path, flagged = dataset.review_report(settings)
    assert "Flagged items" in Path(path).read_text(encoding="utf-8")
    assert all(i["review_flags"] for i in flagged)


def test_reviewed_ids_file_is_the_only_way_to_approve(settings):
    p = settings.eval_path.parent / "reviewed_ids.txt"
    p.write_text("F01  # checked\n", encoding="utf-8")
    try:
        dataset.build(settings)
        rev = {i["id"] for i in dataset.load_items(settings) if i["reviewed"]}
        assert rev == {"F01"}
    finally:
        p.unlink()
        dataset.build(settings)


def test_stratified_sample_and_split_are_seeded_and_stratified(settings):
    items = dataset.load_items(settings)
    a = dataset.stratified_sample(items, 6, 7)
    assert [i["id"] for i in a] == [i["id"] for i in dataset.stratified_sample(items, 6, 7)]
    assert len(a) == 36 and all(sum(i["category"] == c for i in a) == 6 for c in dataset.CATEGORIES)
    dev, test = dataset.split_dev_test({"x": [f"x{i}" for i in range(10)], "y": ["y1", "y2"]}, 0.5, 7)
    assert not dev & test and len(dev) == 6 and sum(i.startswith("y") for i in dev) == 1


def test_bootstrap_ci_brackets_the_mean_and_handles_empty():
    b = metrics.bootstrap([1, 0, 1, 1, 0, 1, 1, 1])
    assert b["value"] == 0.75 and b["ci95"][0] <= 0.75 <= b["ci95"][1] and b["n"] == 8
    assert metrics.bootstrap([]) == {"value": None, "ci95": None, "n": 0}
    assert metrics.bootstrap([1, 1, 1])["ci95"] == [1.0, 1.0]


def test_retrieval_metrics():
    assert metrics.hit_at(["a", "b", "c"], {"c"}, 2) == 0 and metrics.hit_at(["a", "b", "c"], {"c"}, 3) == 1
    assert metrics.reciprocal_rank(["a", "b"], {"b"}) == 0.5 and metrics.reciprocal_rank(["a"], {"z"}) == 0
    assert metrics.recall_at(["a", "b"], {"a", "z"}, 2) == 0.5


def test_calibration_statistics():
    assert metrics.auroc([0.9, 0.8, 0.2], [1, 1, 0]) == 1.0 and metrics.auroc([0.1, 0.9], [1, 0]) == 0.0
    assert metrics.auroc([0.5], [1]) is None
    assert metrics.ece([1.0, 1.0], [1, 1]) == 0.0 and metrics.ece([0.9, 0.9], [0, 0]) == pytest.approx(0.9)
    rel = metrics.reliability([0.1, 0.6, 0.8, 1.0], [0, 1, 1, 1], [0, 0.5, 0.75, 1.0])
    assert [r["n"] for r in rel] == [1, 1, 2] and rel[-1]["bin"].endswith("]")


def test_mock_run_is_resumable_labelled_and_reported(settings):
    meta = runner.run(settings, "lean", ["plain", "full"], run_id="t", limit=8, progress=lambda *_: None)
    assert meta["status"] == "complete" and meta["mode"] == "mock" and meta["reduced_n"] is True
    assert "reduced n=8" in meta["label"] and str(settings.results_dir / "mock") in meta["path"]
    d = runner.mode_dir(settings) / "t"
    rows = [json.loads(x) for x in (d / "items_full.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 8
    again = runner.run(settings, "lean", ["plain", "full"], run_id="t", limit=8, progress=lambda *_: None)
    assert again["status"] == "complete"
    assert len((d / "items_full.jsonl").read_text(encoding="utf-8").splitlines()) == 8      # nothing re-run
    rep = runner.report(d, settings)
    assert set(rep["arms"]) == {"plain", "full"} and "full" in rep["paired_vs_plain"]
    md = (d / "report.md").read_text(encoding="utf-8")
    assert "MOCK RUN" in md and "must not be quoted" in md
    for r in rows:
        assert r["llm_calls"] <= settings.max_llm_calls
        if r["expected"] == "answer" and r["abstained"]:
            assert r["judge_score"] == 0.0                        # abstaining on an answerable item is wrong
    exp = runner.export_trustgate(d, settings, "full")
    recs = [json.loads(x) for x in Path(exp["path"]).read_text(encoding="utf-8").splitlines()]
    need = {"id", "question", "reference_answer", "source_doc", "category", "reviewed", "answer", "contexts",
            "gold_chunk_ids", "gold_contexts"}
    assert len(recs) == 8 and all(need <= set(r) for r in recs)
    assert all(isinstance(c["text"], str) for r in recs for c in r["contexts"])


def test_live_run_refuses_without_a_key(settings, monkeypatch):
    monkeypatch.delenv("GRIDMIND_TEST_NO_SUCH_KEY", raising=False)
    s = settings.with_(mock=False, api_key_env="GRIDMIND_TEST_NO_SUCH_KEY")
    with pytest.raises(RuntimeError, match="GRIDMIND_TEST_NO_SUCH_KEY"):
        runner.run(s, "lean", ["plain"], run_id="nokey", limit=1)


def test_quota_exhaustion_stops_the_run_and_keeps_it_resumable(settings, monkeypatch):
    s = settings.with_(mock=False, api_key_env="GRIDMIND_TEST_FAKE")
    monkeypatch.setenv("GRIDMIND_TEST_FAKE", "x" * 12)

    def chat(self, messages, *, purpose, **kw):
        return LLMResponse(model="m", purpose=purpose, error="daily_quota_exhausted: limit reached")

    monkeypatch.setattr(LLMClient, "chat", chat)
    meta = runner.run(s, "lean", ["plain"], run_id="quota", limit=3, progress=lambda *_: None)
    assert meta["status"].startswith("incomplete: daily_quota_exhausted")
    assert not (runner.mode_dir(s) / "quota" / "items_plain.jsonl").exists()


def test_judge_parses_llm_verdict_and_reports_failures(settings, monkeypatch):
    s = settings.with_(mock=False)
    it = dataset.load_items(settings)[0]
    replies = iter(['not json', '{"verdict": "correct", "score": 1.0, "reason": "ok"}'])

    def chat(self, messages, *, purpose, json_mode=False, **kw):
        r = LLMResponse(text=next(replies), model="m", purpose=purpose)
        return LLMClient._finish_json(r, json_mode)

    monkeypatch.setattr(LLMClient, "chat", chat)
    j = runner.judge(LLMClient(s), s, it, "anything")
    assert j["verdict"] == "correct" and j["score"] == 1.0 and j["method"] == "llm" and j["usage"]["llm_calls"] == 2


def test_estimate_reports_calls_and_days(settings):
    e = runner.estimate(settings, "lean", ["plain", "full"], sample_per_cat=1)
    assert e["n_items"] == 36 and e["worst_case_calls"] == 36 * 2 * (settings.max_llm_calls + runner.JUDGE_MAX_CALLS)
    assert 0 < e["expected_calls"] <= e["worst_case_calls"] and e["days_worst_case"] >= 1
    assert np.isfinite(e["minutes_at_rpm_expected"])


def test_verify_claims_flags_numbers_that_no_result_contains(settings, tmp_path, monkeypatch):
    from gridmind_rag.evaluation import docs
    from gridmind_rag.io_utils import atomic_write_json
    atomic_write_json(settings.results_dir / "x" / "r.json", {"hit": {"value": 0.8512}})
    atomic_write_json(settings.results_dir / "mock" / "m.json", {"v": 0.4321})
    monkeypatch.setattr(docs, "PROJECT_ROOT", tmp_path)
    (tmp_path / "d.md").write_text("hit@1 0.851, weights 0.35, invented 0.777, mock 0.432, 12% done",
                                   encoding="utf-8")
    probs = docs.verify_claims(settings, ["d.md"])
    assert any("0.777" in p for p in probs) and any("0.432" in p for p in probs) and any("12%" in p for p in probs)
    assert not any("0.851 " in p or "0.35 " in p for p in probs)
