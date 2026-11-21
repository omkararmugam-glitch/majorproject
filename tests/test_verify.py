"""Verification logic that does not need the NLI model or an LLM."""
from types import SimpleNamespace

from src.evidence import Evidence, EvidenceType
from src.verify.extract_claims import Claim, claim_numbers, extract
from src.verify.verify import CONTRADICTED, EXEMPT, SUPPORTED, UNSUPPORTED, _swap_variants, number_matches, verify_claim


def test_number_matching_is_exact_up_to_formatting():
    assert number_matches("162.0", ["162.0308"]) and number_matches("162", ["162.0308"])
    assert not number_matches("162.1", ["162.0308"]) and not number_matches("165.0", ["162.0"])
    assert number_matches("0.47", ["−0.47"]) and number_matches("1,128", ["1128"])
    assert number_matches("0,5", ["0.5"])                      # decimal comma


def test_question_numbers_are_not_claim_numbers_and_digits_force_numerical():
    assert claim_numbers("At 800 W/m² the model predicts 162.0 W.", "What power at 800 W/m²?") == ["162.0"]
    draft = SimpleNamespace(sentences=[{"text": "The model predicts 162.0 W.", "evidence_ids": ["M1"]},
                                       {"text": "The retrieved evidence does not cover offshore wind.", "evidence_ids": []},
                                       {"text": "Panels should be inspected regularly.", "evidence_ids": ["D1"]}])
    cl = extract(draft, "What power?")
    assert [c.type for c in cl] == ["NUMERICAL", "META", "PROCEDURAL"]


def test_counterfactual_variants_swap_comparable_numbers_only():
    win = "onshore wind LCOE of USD 0.034/kWh, followed by solar PV (USD 0.043/kWh) and hydropower (USD 0.057/kWh) in 2024"
    v = _swap_variants("Solar PV LCOE was USD 0.034/kWh.", ["0.034"], win)
    assert v == ["Solar PV LCOE was USD 0.043/kWh.", "Solar PV LCOE was USD 0.057/kWh."]   # not "2024"


def test_model_numbers_need_an_exact_payload_match_and_meta_is_exempt():
    m = Evidence("M1", EvidenceType.MODEL, "Model predicts 162.0 W.", "conditional_env",
                 raw={"predicted_pmax": 162.0, "expected_mae": 6.8})
    ok = verify_claim(Claim("C1", "The model predicts 162.0 W.", ["M1"], "NUMERICAL", ["162.0"]), [m])
    bad = verify_claim(Claim("C2", "The model predicts 170 W.", ["M1"], "NUMERICAL", ["170"]), [m])
    meta = verify_claim(Claim("C3", "The evidence does not cover it.", [], "META"), [m])
    weird = verify_claim(Claim("C4", "Something.", [], "OPINION"), [m])
    assert (ok.verdict, ok.evidence_id, ok.cited_supports) == (SUPPORTED, "M1", True)
    assert bad.verdict == UNSUPPORTED and meta.verdict == EXEMPT
    assert weird.verdict == UNSUPPORTED and weird.method == "unroutable"


def test_llm_wrapper_fails_gracefully_without_a_key(monkeypatch, tmp_path):
    import dataclasses

    import src.llm as L
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(L, "CFG", dataclasses.replace(L.CFG, LLM_CACHE_DIR=tmp_path / "c", LLM_CALL_LOG=tmp_path / "log.jsonl"))
    L._client.cache_clear()
    r = L.generate("hello", purpose="test")
    assert not r.ok and r.error.startswith("no_api_key") and (tmp_path / "log.jsonl").exists()
    assert L._cache_key("m", "s", "p", None, {"t": 0}) != L._cache_key("m", "s", "p2", None, {"t": 0})
    L._client.cache_clear()


# --------------------------------------------------------------------------- quoted-versus-computed regression
IRENA_SENTENCE = ("In 2024, new utility-scale onshore wind projects remained the cheapest source of renewable "
                  "electricity, with a global weighted average LCOE of USD 0.034/per kilowatt hour (kWh), followed by "
                  "new solar photovoltaic (PV) (USD 0.043/kWh) and new hydropower (USD 0.057/kWh).")


def test_misattributed_doc_number_is_rejected_and_correct_quote_passes():
    """The dangerous class: a real figure attached to the wrong subject (wind's LCOE stated as solar's)."""
    doc = Evidence("D1", EvidenceType.DOC, IRENA_SENTENCE, "IRENA Renewable Power Generation Costs in 2024", tier=1)
    wrong = verify_claim(Claim("C1", "New solar PV had a global weighted average LCOE of USD 0.034/kWh in 2024.",
                               ["D1"], "NUMERICAL", ["0.034"]), [doc])
    right = verify_claim(Claim("C2", "New solar PV had a global weighted average LCOE of USD 0.043/kWh in 2024.",
                               ["D1"], "NUMERICAL", ["0.043"]), [doc])
    computed = verify_claim(Claim("C3", "Solar PV cost USD 0.009/kWh more than onshore wind in 2024.",
                                  ["D1"], "NUMERICAL", ["0.009"]), [doc])
    # rejected either by NLI outright (contradiction) or by the counterfactual-number probe (misattribution)
    assert wrong.verdict in (CONTRADICTED, UNSUPPORTED)
    assert wrong.verdict == CONTRADICTED or "misattributed" in wrong.detail
    assert right.verdict == SUPPORTED and right.evidence_id == "D1"
    assert computed.verdict == UNSUPPORTED                    # a derived difference is never accepted


# --------------------------------------------------------------------------- META boundary
def test_meta_covers_only_statements_about_evidence_coverage():
    from src.verify.extract_claims import is_meta
    included = ["The retrieved evidence does not address offshore wind wake losses.",
                "The knowledge base does not cover EV charging infrastructure in Delhi.",
                "The provided sources do not contain current module prices."]
    excluded = ["The evidence suggests output is low because of soiling.",
                "The evidence shows that wind cools the module.",
                "The retrieved evidence does not cover 2026, but output was 162 W.",
                "The evidence does not address soiling; however, heat reduces efficiency.",
                "Output is low because the module is hot."]
    assert all(is_meta(t) for t in included)
    assert not any(is_meta(t) for t in excluded)


def test_claim_typing_is_local_and_world_claims_are_never_meta(monkeypatch):
    """Typing makes no API call; an evidential world claim is verified, a negated coverage statement is META."""
    import src.llm as L

    def boom(*a, **k):
        raise AssertionError("claim typing must not call the LLM")
    monkeypatch.setattr(L, "generate", boom)
    draft = SimpleNamespace(sentences=[
        {"text": "The evidence suggests output is low because of soiling.", "evidence_ids": ["D1"]},
        {"text": "The retrieved evidence does not state a typical operating temperature range.", "evidence_ids": []},
        {"text": "The documents note that ambient temperatures can reach -40°C.", "evidence_ids": ["D2"]}])
    c = extract(draft, "Why is output low?")
    assert [x.type for x in c] == ["MECHANISTIC", "META", "NUMERICAL"]
    assert all(x.classified_by.startswith("rules:") for x in c)


def test_local_typing_routes_every_hand_labelled_claim_correctly():
    import json
    from pathlib import Path
    from src.verify.extract_claims import classify
    route = {"NUMERICAL": "numeric", "META": "exempt", "PROCEDURAL": "nli_tier12", "MECHANISTIC": "nli", "DEFINITIONAL": "nli"}
    ts = json.loads((Path(__file__).resolve().parents[1] / "data" / "benchmark" / "claim_typing_testset.json")
                    .read_text(encoding="utf-8"))
    wrong = [it["text"] for it in ts["items"] if route[classify(it["text"], ts["question_context"])[0]] != route[it["label"]]]
    assert not wrong, wrong


def test_llm_failure_on_retry_is_an_error_not_an_abstention(monkeypatch):
    """An API outage during re-synthesis must surface as LLM_UNAVAILABLE, never as A4 (unverifiable claims)."""
    import src.answer as A
    from src.synthesize import Draft
    calls = {"n": 0}

    def fake_synth(question, evidence, feedback=""):
        calls["n"] += 1
        if calls["n"] == 1:
            return Draft(sentences=[{"text": "The model predicts 999.0 W.", "evidence_ids": ["M1"]}])
        return Draft(error="ServerError: 503 UNAVAILABLE")
    monkeypatch.setattr(A, "synthesize", fake_synth)
    monkeypatch.setattr(A, "extract", lambda d, q: extract(d, q))
    m = Evidence("M1", EvidenceType.MODEL, "Model predicts 162.0 W.", "conditional_env", raw={"predicted_pmax": 162.0})
    ans = A.answer("What power?", [m])
    assert ans.retried and ans.status == "error" and ans.abstain_code == "LLM_UNAVAILABLE"
    assert ans.final_sentences == []


def test_premise_rejection_wording_and_echoed_numbers_are_meta():
    from src.verify.extract_claims import classify
    q = "Why does high wind speed reduce PV output by around 30 %?"
    assert classify("The provided evidence does not state that high wind speed reduces PV output by around 30 %.", q)[0] == "META"
    assert classify("The premise that high wind speed reduces PV output by around 30 % is not supported by the evidence.", q)[0] == "META"
    assert classify("Wind reduces output by 12 %.", q)[0] == "NUMERICAL"             # a NEW number is still a claim
    assert classify("Cooling effects are strongly related to wind, and cooling increases PV efficiency.", q)[0] == "MECHANISTIC"


def test_empty_insufficient_draft_is_an_a2_abstention_without_retry(monkeypatch):
    import src.answer as A
    from src.synthesize import Draft
    calls = {"n": 0}

    def fake_synth(question, evidence, feedback=""):
        calls["n"] += 1
        return Draft(sentences=[], insufficient_evidence=True, missing="EV charger counts in Delhi")
    monkeypatch.setattr(A, "synthesize", fake_synth)
    # the synthesis-side A2 path (retrieval gate off)
    ans = A.answer("How many DC fast chargers operate in Delhi?", [], policy=A.Policy(retrieval_gate=False))
    assert calls["n"] == 1 and not ans.retried
    assert ans.status == "abstained" and ans.abstain_code == "A2_INSUFFICIENT_EVIDENCE"
    assert ans.abstention["route"] == "synthesis"
    # with the Phase 5 retrieval gate on, no relevant passage -> A2 BEFORE synthesis: zero LLM calls
    calls["n"] = 0
    ans = A.answer("How many DC fast chargers operate in Delhi?", [])
    assert calls["n"] == 0 and ans.abstain_code == "A2_INSUFFICIENT_EVIDENCE"
    assert ans.abstention["route"] == "retrieval_gate"


def test_premise_rejection_is_split_into_meta_and_a_verifiable_world_claim():
    # verified whole, the sentence CONTAINS the false premise, so NLI "contradicts" a correct rejection
    from src.verify.extract_claims import split_rejection
    draft = SimpleNamespace(sentences=[{
        "text": "The premise that thin-film technology dominates module production is contradicted by the evidence, "
                "which states that the market share of thin-film technology is between 2 and 3 percent.",
        "evidence_ids": ["D2"]}])
    cl = extract(draft, "Since thin-film technology now dominates module production, why are crystalline modules sold?")
    assert [c.type for c in cl] == ["META", "NUMERICAL"]
    assert cl[0].cited == [] and cl[1].cited == ["D2"]
    assert cl[1].text == "The market share of thin-film technology is between 2 and 3 percent."
    assert split_rejection("The premise that X holds is not supported, as cooling raises PV efficiency.")[1] == \
        "Cooling raises PV efficiency."
    # a bare rejection is a statement about the evidence (META); a world claim with "but" is not split
    assert extract(SimpleNamespace(sentences=[{"text": "The premise that PV output tracks air temperature is contradicted "
                                                       "by the evidence.", "evidence_ids": []}]))[0].type == "META"
    assert split_rejection("The premise is not supported by a universal requirement, but some plants clean daily.") is None
