"""Phase 7 runner and the five fixes, with fake LLM / fake systems: no API call, no test question executed."""
import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from src.evidence import Evidence, EvidenceType
from src.verify import verify as V
from src.verify.extract_claims import Claim

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def rp():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("run_phase7", ROOT / "scripts" / "run_phase7.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_cache_only_cannot_create_a_client_spend_budget_or_write_the_call_log(monkeypatch):
    import src.llm as L

    def forbidden(*a, **k):
        raise AssertionError("side effect in cache-only mode")
    monkeypatch.setattr(L, "_client", forbidden)
    monkeypatch.setattr("src.llm_budget.record_attempt", forbidden)
    log = L.CFG.LLM_CALL_LOG
    size = log.stat().st_size if log.exists() else 0
    with L.cache_only(), L.capture() as calls:
        res = L.generate("a prompt that is certainly not cached 7f3a91", purpose="unit")
    assert res.error == L.CACHE_MISS and calls[0]["api_attempts"] == 0
    assert (log.stat().st_size if log.exists() else 0) == size


def test_multi_document_claim_uses_one_joint_premise_and_ignores_single_passage_contradiction(monkeypatch):
    seen = []

    def fake(pairs):
        seen.extend(pairs)
        return [{"entailment": 0.9, "contradiction": 0.0} if "Alpha" in p and "Beta" in p
                else {"entailment": 0.0, "contradiction": 0.99} for p, _ in pairs]
    monkeypatch.setattr(V, "nli_scores", fake)
    ev = [Evidence("D1", EvidenceType.DOC, "Alpha holds.", "a", tier=1),
          Evidence("D2", EvidenceType.DOC, "Beta holds.", "b", tier=1)]
    v = V.verify_claim(Claim("C1", "Alpha and beta hold.", ["D1", "D2"], "MECHANISTIC"), ev)
    assert v.verdict == "SUPPORTED" and v.support_ids == ["D1", "D2"]
    assert [p for p, _ in seen].count("Alpha holds. Beta holds.") == 1
    single = V.verify_claim(Claim("C2", "Alpha and beta hold.", ["D1"], "MECHANISTIC"), ev)
    assert single.verdict == "CONTRADICTED"


def test_swap_probe_skips_degenerate_ranges():
    out = V._swap_variants("Rates are -0.3 to -0.5% per degree.", ["-0.3", "-0.5"], "Rates are -0.3 to -0.5% per degree.")
    assert out == []
    assert V._swap_variants("The rate is 0.3%.", ["0.3"], "0.3% or 0.5%") == ["The rate is 0.5%."]


def test_single_thermal_input_cannot_be_named_as_the_model_effect():
    e = Evidence("M1", EvidenceType.MODEL, "Model predicts 164.4 W.", "m", raw={
        "predicted_pmax": 164.4, "attribution": {"attributions": {"temperature (module and air combined)": -8.7}}})
    bad = Claim("C", "Air temperature lowered the prediction by 8.7 W.", ["M1"], "NUMERICAL", ["8.7"])
    assert V.verify_claim(bad, [e]).verdict == "UNSUPPORTED"


def test_thermal_inputs_are_one_player():
    from src.attribution import GROUPS, THERMAL
    from src.schema import AMBIENT_TEMP, MODULE_TEMP
    assert ((MODULE_TEMP, AMBIENT_TEMP), THERMAL) in GROUPS and len(GROUPS) == 3


def test_the_five_ablations_each_remove_one_thing():
    from src.agents.systems import ABLATIONS, FULL
    by = {c.name: c for c in ABLATIONS}
    assert len(by) == 5
    assert by["no_verification"].verifier == "off" and by["no_claim_type_routing"].verifier == "uniform"
    assert by["no_reranking"].retrieval == "hybrid" and by["dense_only"].retrieval == "dense_rerank"
    off = by["no_confidence_abstention"].policy
    assert not (off.prediction_gate or off.retrieval_gate or off.conflict_check) and off.premise_check
    assert FULL.verifier == "typed" and FULL.retrieval == "hybrid_rerank" and all(FULL.policy.to_dict().values())


def test_retrieval_gate_is_not_applicable_without_reranker_scores():
    from src import abstain
    unscored = Evidence("D1", EvidenceType.DOC, "x", "s", retrieval_score=None)
    assert abstain.retrieval_gate("q", [unscored]) is None
    assert abstain.retrieval_gate("q", []).code == abstain.A2


def test_worst_case_counts_shared_prompts_once(rp):
    miss = [{"purpose": "synthesis", "key": "k", "error": rp.CACHE_MISS}]
    obs = [{"config": c, "retrieval": "hybrid_rerank", "verifier": v, "calls": miss}
           for c, v in (("full", "typed"), ("no_verification", "off"), ("no_claim_type_routing", "uniform"))]
    per = rp.dev_worst(obs)
    assert sum(p["first_misses"] for p in per.values()) == 1
    assert sum(p["possible_followups"] for p in per.values()) == 2


def test_numerical_fidelity_is_not_fooled_by_the_interval_percentage():
    from src.agents.metrics import numerical_fidelity
    q = {"question": "Predict output.", "answer_key": {"value": 90.0121, "tolerance": 0.05, "unit": "W"}}
    assert numerical_fidelity(q, "It predicts 90.0 W (90% interval 77.0-103.0 W).")
    assert not numerical_fidelity(q, "It predicts 85.0 W with a 90% interval.")
    month = {"question": "Which month?", "answer_key": {"value": 3, "tolerance": 0, "data_query": {
        "op": "argmax_group_mean", "by": "month"}}}
    assert numerical_fidelity(month, "It was highest in March.") and not numerical_fidelity(month, "It was 3.1 W in May.")


def test_runner_end_to_end_resumes_and_exports_a_blinded_sheet(rp, tmp_path, monkeypatch):
    import grading_harness
    real_test, real_dev = rp.load_split()
    mk = lambda q: {**q, "question": f"synthetic question {q['id']}", "answer_key": {}, "type": q["type"]}
    test, dev = [mk(q) for q in real_test], [mk(q) for q in real_dev]
    ran = []

    def fake_execute(name, question):
        assert question.startswith("synthetic question")
        ran.append(name)
        partial = name == "rag_llm"
        return {"status": "answered", "outcome": "partial" if partial else "answered", "abstain_code": None,
                "answer": "An answer.", "missing": "a gap" if partial else "", "citations": [], "sentences": [],
                "evidence": [], "premise_rejected": False, "route": None, "confidence": {}, "retries": 0,
                "error": None, "graph": None}
    monkeypatch.setattr(rp.systems, "execute", fake_execute)
    assert rp.run_all(tmp_path, test, dev, "abc")
    assert len(ran) == 18 * 3 + 30 * 6
    ran.clear()
    assert rp.run_all(tmp_path, test, dev, "abc") and ran == []          # resume repeats nothing
    trace = json.loads(rp.trace_path(tmp_path, "test", "proposed", test[0]["id"]).read_text(encoding="utf-8"))
    assert set(trace["totals"]) >= {"logical_calls", "cache_hits", "api_attempts", "tokens_in", "tokens_out"}
    out = rp.export_grading(tmp_path, test)
    rows = list(csv.DictReader(out.open(encoding="utf-8-sig")))
    assert len(rows) == 54 and sum(r["outcome"] == "partial" for r in rows) == 18
    assert all(r["grading_rule"].startswith(grading_harness.RULE_VERSION) for r in rows)
    monkeypatch.setattr(rp, "METHODOLOGY", tmp_path / "method.md")
    (tmp_path / "method.md").write_text("method", encoding="utf-8")
    text = rp.write_report(tmp_path).read_text(encoding="utf-8")
    assert text.count("**partial**") == 2 and "n = 30" in text


def test_runner_stops_on_exhausted_quota(rp, tmp_path, monkeypatch):
    n = []
    monkeypatch.setattr(rp.systems, "execute", lambda *a: n.append(1) or {
        "outcome": "error", "error": "daily_budget_exhausted: limit"})
    q = {"id": "X", "type": 1, "question": "synthetic", "expected_behaviour": "answer", "requires_tools": []}
    assert not rp.run_all(tmp_path, [q], [], "abc") and len(n) == 1


def test_two_value_items_need_both_values_and_accept_either_form_of_a_share():
    from src.agents.metrics import numerical_fidelity
    q = {"question": "Share below 300 W/m², and mean?", "answer_key": {"values": [
        [{"value": 28.63, "tolerance": 0.005}, {"value": 0.2863, "tolerance": 0.00005}],
        [{"value": 38.44, "tolerance": 0.005}]]}}
    assert numerical_fidelity(q, "28.63% of records; the mean is 38.44 W.")
    assert numerical_fidelity(q, "A share of 0.2863; the mean is 38.44 W.")
    assert not numerical_fidelity(q, "28.63% of records.")
    assert not numerical_fidelity(q, "The mean is 38.44 W.")
    assert not numerical_fidelity(q, "About 0.29; the mean is 38.44 W.")
