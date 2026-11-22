"""Phase 5: presupposition extraction, abstention gates, confidence, and the policy switches."""
import json

import pytest

from src import abstain as AB
from src.config import CFG, PROJECT_ROOT
from src.confidence import bucket, compute
from src.evidence import Evidence, EvidenceType
from src.premise import presuppositions


def doc(i, text, p=0.9, tier=1, doc_id=None):
    return Evidence(f"D{i}", EvidenceType.DOC, text, f"Doc {i} (Pub, 2024), p. 1", tier=tier, retrieval_score=p,
                    raw={"doc_id": doc_id or f"doc{i}", "chunk_id": f"doc{i}::0001"})


def model(pred=162.0, mae=6.8, in_domain=True, extrap=False, reasons=("none",)):
    return Evidence("M1", EvidenceType.MODEL, f"Model predicts {pred} W.", "conditional_env",
                    raw={"predicted_pmax": pred, "expected_mae": mae, "in_domain": in_domain,
                         "expected_mae_extrapolated": extrap, "ood_reasons": list(reasons)})


# --------------------------------------------------------------------------- presuppositions
def test_presupposition_extraction_rules():
    assert presuppositions("Since modules like heat, why is output lower in winter?") == [
        "Modules like heat.", "Output is lower in winter."]                       # stated reason first
    assert presuppositions("Why does dust raise output by about 20 %?") == [
        "Dust raise output by about 20 %.", "Dust raise output."]                 # magnitude-free variant
    assert presuppositions("Why is PV output proportional to air temperature?") == [
        "PV output is proportional to air temperature."]
    assert presuppositions("Why should inverters be replaced yearly?") == ["Inverters should be replaced yearly."]
    assert presuppositions("Inverters never fail, so why are they monitored?") == ["Inverters never fail."]
    assert presuppositions("What is the temperature coefficient of a TOPCon module?") == []


def test_pronoun_led_presuppositions_are_skipped_not_checked():
    from src.premise import check
    r = check("Predict output at 300 W/m² and explain why it is far below the output at 900 W/m².", [])
    assert r.skipped == ["It is far below the output at 900 W/m²."] and r.checks == [] and r.contradicted is None


# --------------------------------------------------------------------------- gates
def test_every_dev_question_is_in_scope_and_offtopic_is_not():
    b = json.loads((PROJECT_ROOT / "data" / "benchmark" / "benchmark.json").read_text(encoding="utf-8"))
    # DEV only: run on all 90 questions, this test is what exposed two held-out questions in Phase 5
    out = [q["id"] for q in b["questions"] if q["split"] == "dev" and not AB.in_scope(q["question"])[0]]
    assert out == []
    for q in ("What is the capital of France?", "Who wrote Hamlet?", "Recommend a good pasta recipe."):
        assert not AB.in_scope(q)[0], q


def test_prediction_gate_hard_ood_and_uninformative_ratio_abstain_soft_ood_does_not():
    hard = Evidence("M1", EvidenceType.MODEL, "no prediction", "m", raw={"predicted_pmax": None, "ood_reasons": ["gt_below_100"]})
    assert AB.prediction_gate([hard]).code == AB.A1
    assert AB.prediction_gate([model(pred=10.0, mae=6.0)]).code == AB.A1        # ratio 0.6 >= 0.5
    assert AB.prediction_gate([model(in_domain=False, extrap=True, reasons=("gt_above_training",))]) is None
    assert AB.prediction_gate([model()]) is None


def test_retrieval_gate_applies_to_doc_only_questions():
    low = [doc(1, "x", p=0.05), doc(2, "y", p=0.10)]
    assert AB.retrieval_gate("q", low).code == AB.A2
    assert AB.retrieval_gate("q", [doc(1, "x", p=0.40)]) is None
    assert AB.retrieval_gate("q", low + [model()]) is None                     # model evidence answers it


# --------------------------------------------------------------------------- confidence
def test_confidence_renormalises_over_applicable_components():
    v = [{"verdict": "SUPPORTED", "evidence_id": "M1", "cited_supports": True}]
    c = compute([model()], v, tool_ok=True)
    assert c["components"]["retrieval_relevance"]["applies"] is False
    assert set(c["weights_used"]) == {"verification_pass_rate", "citation_correctness", "prediction_reliability",
                                      "tool_success"}
    assert abs(sum(c["weights_used"].values()) - 1) < 1e-3
    pr = c["components"]["prediction_reliability"]["value"]
    assert pr == pytest.approx(1 - (6.8 / 162.0) / CFG.A1_MAE_RATIO_MAX, abs=1e-4)
    soft = compute([model(in_domain=False, extrap=True)], v, tool_ok=True)
    assert soft["components"]["prediction_reliability"]["value"] == pytest.approx(pr / 2, abs=1e-4)
    assert soft["score"] < c["score"]


def test_confidence_doc_components_and_buckets():
    ev = [doc(1, "a", p=0.9, doc_id="A"), doc(2, "b", p=0.5, tier=2, doc_id="B")]
    v = [{"verdict": "SUPPORTED", "evidence_id": "D1", "cited_supports": True},
         {"verdict": "SUPPORTED", "evidence_id": "D2", "cited_supports": False},
         {"verdict": "UNSUPPORTED", "evidence_id": "D2", "cited_supports": False},
         {"verdict": "EXEMPT"}]
    c = compute(ev, v)["components"]
    assert c["verification_pass_rate"]["value"] == pytest.approx(2 / 3, abs=1e-4)
    assert c["citation_correctness"]["value"] == pytest.approx(1 / 3, abs=1e-4)
    assert c["retrieval_relevance"]["value"] == pytest.approx(0.5 * 0.7 + 0.5 * 0.5)
    assert c["supporting_breadth"]["value"] == 1.0 and c["source_quality"]["value"] == pytest.approx(0.8)
    assert c["tool_success"]["applies"] is False
    assert (bucket(0.8), bucket(0.6), bucket(0.2)) == ("High", "Medium", "Low")


# --------------------------------------------------------------------------- policy
def test_phase4_policy_turns_every_gate_off():
    import src.answer as A
    assert not any(A.Policy.phase4().to_dict().values()) and all(A.Policy().to_dict().values())


def test_detector_a6_quotes_the_evidence_and_skips_synthesis(monkeypatch):
    import src.answer as A
    import src.premise as P
    called = {"n": 0}
    monkeypatch.setattr(A, "synthesize", lambda *a, **k: called.__setitem__("n", called["n"] + 1))
    win = {"evidence_id": "D1", "doc_id": "doc1", "source_ref": "Doc 1 (Pub, 2024), p. 1", "sim": 0.9,
           "contradiction": 0.99, "entailment": 0.0, "text": "Cooling increases the efficiency of PV."}
    res = P.PremiseResult(["Wind reduce PV output."], [], [P.PremiseCheck("Wind reduce PV output.", 0.99, 0.0, "D1",
                                                                         win["text"], win["source_ref"], True, [win])])
    monkeypatch.setattr(P, "check", lambda *a, **k: res)
    monkeypatch.setattr(P.WindowPool, "build", classmethod(lambda cls, ev: cls([], [], None)))
    ans = A.answer("Why does wind reduce PV output?", [doc(1, win["text"])])
    assert called["n"] == 0 and ans.abstain_code == AB.A6 and ans.abstention["route"] == "nli_detector"
    assert ans.final_sentences[1]["evidence_ids"] == ["D1"] and win["text"] in ans.final_sentences[1]["text"]
    assert ans.confidence["components"]["verification_pass_rate"]["value"] == 0.99


def test_llm_premise_rejection_with_verified_evidence_is_a6(monkeypatch):
    import src.answer as A
    from src.synthesize import Draft
    monkeypatch.setattr(A, "synthesize", lambda q, ev, fb="": Draft(
        sentences=[{"text": "The premise is not supported by the evidence.", "evidence_ids": []},
                   {"text": "The model predicts 162.0 W.", "evidence_ids": ["M1"]}], premise_contradicted=True))
    ans = A.answer("Why does the model predict 300 W for 800 W/m²?", [model()])
    assert ans.abstain_code == AB.A6 and ans.abstention["route"] == "llm_prompt"
    off = A.answer("Why does the model predict 300 W for 800 W/m²?", [model()], policy=A.Policy(premise_from_llm=False))
    assert off.status == "answered"


def test_real_nli_detects_a_direct_contradiction_but_not_a_sound_premise():
    from src.premise import check
    ev = [doc(1, "Whereas thermoelectric pyranometers tend to be spectrally flat, photoelectric sensors are "
                 "spectrally selective because of their photodiode detector. The long-term stability of "
                 "photodiode sensors is generally good.")]
    bad = check("Photodiode pyranometers are spectrally flat like thermopiles, so why are they cheaper?", ev)
    good = check("Thermoelectric pyranometers tend to be spectrally flat, so why are they expensive?", ev)
    assert bad.contradicted is not None and bad.contradicted.evidence_id == "D1"
    assert good.contradicted is None
