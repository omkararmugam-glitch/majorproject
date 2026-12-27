from types import SimpleNamespace

from gridmind_rag.grounded import evidence_chunks, synthesize
from gridmind_rag.config import load_settings
from gridmind_rag.llm import CallBudget, LLMResponse


def test_evidence_prefers_complete_relevant_statements():
    chunks = [
        dict(chunk_id="A#1",text="Temperature\nFigure 1 shows temperature and power."),
        dict(chunk_id="B#1",text="Temperature\nHigher module temperature reduces electrical power output."),
        dict(chunk_id="C#1",text="Temperature\nThe temperature power coefficient is given as"),
    ]
    result=evidence_chunks("How does module temperature affect power output?",chunks)
    assert result[0]["chunk_id"]=="B#1"
    assert all("given as" not in chunk["text"] for chunk in result)


def test_unsupported_draft_is_corrected_before_using_excerpts():
    chunk=dict(chunk_id="B#1",text="Temperature\nHigher module temperature reduces electrical power output.")
    responses=[
        "The temperature penalty is 99% [B#1].",
        "Higher module temperature reduces electrical power output [B#1].",
    ]
    calls=[]
    class Client:
        def chat(self,messages,**kwargs):
            calls.append(messages)
            return LLMResponse(text=responses[len(calls)-1],purpose=kwargs["purpose"])
    run=SimpleNamespace(client=Client(),budget=CallBudget(3),settings=load_settings(nli=False))
    text,report=synthesize(run,"How does module temperature affect electrical power output?",[chunk],"test")
    assert report["generation_attempts"]==2
    assert "fallback" not in report
    assert "99%" not in text and "reduces electrical power" in text
    assert report["n_supported"]==report["n_claims"]==1
    assert "not supported" in calls[1][-1]["content"]


def test_short_prompt_citations_map_back_to_original_source():
    chunk=dict(chunk_id="LONG-REAL-REPORT p.51#112",
               text="Temperature\nHigher module temperature reduces electrical power output.")
    class Client:
        def chat(self,messages,**kwargs):
            assert '<document id="S1"' in messages[1]["content"]
            return LLMResponse(text="Higher module temperature reduces electrical power output [S1].")
    run=SimpleNamespace(client=Client(),budget=CallBudget(2),settings=load_settings(nli=False))
    text,report=synthesize(run,"How does module temperature affect electrical power output?",[chunk],"test")
    assert "[LONG-REAL-REPORT p.51#112]" in text and "[S1]" not in text
    assert report["n_supported"]==1 and report["generation_attempts"]==1
    assert "fallback" not in report

def test_cause_and_effect_cannot_be_reversed_even_if_nli_accepts():
    from gridmind_rag.grounded import check_causal_direction
    report={"claims":[{"claim":"Soiling losses in dry climates lead to increased dust and sand.",
                      "valid_citations":["A#1"],"supported":True,"status":"supported"}],
            "n_claims":1,"n_supported":1,"support_rate":1}
    provided={"A#1":{"text":"Source\nSoiling losses in dry climates are significant because of increased dust and sand."}}
    result=check_causal_direction(report,provided)
    assert result["n_supported"]==0
    assert result["claims"][0]["status"]=="causal_direction_reversed"

def test_independent_clauses_are_checked_separately():
    from gridmind_rag.grounded import atomic_citations
    from gridmind_rag.text_utils import sentences,citations_in
    result=atomic_citations("Module temperature affects power; cooling increases output [DOC#1].")
    parts=sentences(result)
    assert len(parts)==2 and all(citations_in(part)==["DOC#1"] for part in parts)

def test_stronger_installed_model_is_used_for_source_explanations(monkeypatch):
    from gridmind_rag import local_assistant
    monkeypatch.setattr(local_assistant,"installed_models",lambda:("qwen2.5:3b","qwen2.5:7b-instruct"))
    settings=local_assistant.local_settings("qwen2.5:3b")
    assert settings.model=="qwen2.5:3b" and settings.synthesis_model=="qwen2.5:7b-instruct"
    monkeypatch.setattr(local_assistant,"installed_models",lambda:("qwen2.5:3b",))
    assert local_assistant.local_settings("qwen2.5:3b").synthesis_model=="qwen2.5:3b"
