"""NO_EXPLANATION: "the evidence does not identify why" is checked against the answer's own ledger, never exempted."""
from types import SimpleNamespace

import pytest

from src.evidence import Evidence, EvidenceType

SHORTFALL = Evidence("Q1", EvidenceType.DATA, "Across the window, measured output was 6.3 % below the forecast.",
                     "window residual", raw={"query": {"op": "nx_test_window"}, "value": -6.3}, site_id="s")
OUTAGE = Evidence("Q2", EvidenceType.DATA, "The inverter was offline for 14 daylight hours in the window, during which "
                  "output was 0 W. This outage accounts for the shortfall of output against the forecast.", "constructed")
CLAUSE = "Output was 6.3 % below expectation and the available evidence does not identify why."


@pytest.fixture(autouse=True)
def reexecutable(monkeypatch):
    """The window residual re-executes to its own value, as a real window query does (app.components.window_evidence)."""
    from src import data_query
    monkeypatch.setitem(data_query.REEXECUTORS, "nx_test_window", lambda result: result["value"] == -6.3)


def _verify(sentences, evidence):
    from src.verify.extract_claims import extract
    from src.verify.verify import verify_all
    draft = SimpleNamespace(sentences=[{"text": t, "evidence_ids": ids} for t, ids in sentences])
    claims = extract(draft, "")
    return claims, verify_all(claims, evidence)


def test_the_clause_is_its_own_claim_and_never_meta():
    from src.verify.extract_claims import classify, is_causal_attribution, split_no_explanation
    assert split_no_explanation(CLAUSE) == ("Output was 6.3 % below expectation.",
                                            "The available evidence does not identify why.")
    assert classify("The available evidence does not identify why output fell this week.")[0] == "NO_EXPLANATION"
    assert classify("The retrieved evidence does not address inverter warranties.")[0] == "META"     # coverage only
    # the sentence the LLM actually wrote in the first generated summary: it was typed META and exempted until the
    # rule classified on what is denied (the why) rather than on the verb ("cover")
    assert classify("The retrieved evidence does not cover why this happened at site hit_2010 during this period."
                    )[0] == "NO_EXPLANATION"
    assert classify("Higher temperature is not the reason modules degrade.")[0] == "MECHANISTIC"     # a world claim
    assert is_causal_attribution("Output fell because the inverter was clipping at its rated power.")
    assert is_causal_attribution("The shortfall is explained by the inverter outage.")
    assert not is_causal_attribution("Soiling reduces the light reaching the cells and so reduces output.")
    assert not is_causal_attribution("The shortfall was not caused by soiling.")


def test_supported_when_nothing_explains_the_shortfall():
    claims, verdicts = _verify([(CLAUSE, ["Q1"])], [SHORTFALL])
    v = {c.type: x for c, x in zip(claims, verdicts)}
    assert v["NUMERICAL"].verdict == "SUPPORTED"
    assert v["NO_EXPLANATION"].verdict == "SUPPORTED" and v["NO_EXPLANATION"].method == "no_explanation_ledger"
    assert v["NO_EXPLANATION"].nli["considered_causal_claims"] == []


def test_refuted_when_the_ledger_verifies_a_cause_and_the_considered_claims_are_recorded():
    claims, verdicts = _verify([("The shortfall in this window was caused by the inverter outage.", ["Q2"]),
                                (CLAUSE, ["Q1"])], [SHORTFALL, OUTAGE])
    ne = next(v for c, v in zip(claims, verdicts) if c.type == "NO_EXPLANATION")
    assert ne.verdict == "CONTRADICTED" and ne.strength == "REFUTED"
    considered = ne.nli["considered_causal_claims"]
    assert [x["claim_id"] for x in considered] == ["C1"] and considered[0]["supported"]


def test_an_unsupported_cause_leaves_the_clause_supported():
    claims, verdicts = _verify([("Output fell because dust accumulated on the modules during this week.", ["Q1"]),
                                (CLAUSE, ["Q1"])], [SHORTFALL])
    ne = next(v for c, v in zip(claims, verdicts) if c.type == "NO_EXPLANATION")
    assert ne.verdict == "SUPPORTED"
    assert ne.nli["considered_causal_claims"][0]["verdict"] == "UNSUPPORTED"
