from types import SimpleNamespace

from gridmind_rag.config import load_settings
from gridmind_rag import local_assistant


def test_only_explicit_loopback_provider_uses_no_key(monkeypatch):
    monkeypatch.delenv("TEST_GRIDMIND_KEY", raising=False)
    for url,provider,allowed in [
        ("http://127.0.0.1:11434/v1","ollama",True),
        ("http://localhost:11434/v1","local",True),
        ("https://remote.example/v1","ollama",False),
        ("http://localhost.evil.example/v1","ollama",False),
        ("http://127.0.0.1:11434/v1","openai",False)]:
        settings=load_settings(base_url=url,provider=provider,api_key_env="TEST_GRIDMIND_KEY")
        assert bool(settings.api_key()) is allowed


def test_general_answer_uses_local_model_without_document_retrieval(monkeypatch, tmp_path):
    monkeypatch.setattr(local_assistant.data_agent,"sites_brief",lambda:[])
    calls=[]
    def chat(messages,**kw):
        calls.append(messages)
        return SimpleNamespace(ok=True,text="Shorter days reduce daily solar energy.")
    svc=SimpleNamespace(validate=lambda q,c,a:(q,c),client=SimpleNamespace(chat=chat),
                        settings=load_settings(model="qwen2.5:3b", trace_dir=tmp_path))
    result=local_assistant.answer(svc,"Why is winter solar generation lower?", audit=False)
    assert result["route"]=="general" and "Shorter days" in result["answer"]
    assert calls[-1][-1]["role"]=="user"


def test_site_question_stays_with_measured_tools(monkeypatch):
    monkeypatch.setattr(local_assistant.data_agent,"sites_brief",lambda:[
        {"site_id":"co","site_name":"Colorado"}])
    svc=SimpleNamespace(validate=lambda q,c,a:(q,c),
                        ask=lambda q,**kw:dict(route="data",answer="Saved site results"))
    result=local_assistant.answer(svc,"Compare the Colorado model with PVWatts")
    assert result["route"]=="data"


def test_nighttime_explanation_is_not_a_historical_data_request():
    from gridmind_rag.data_agent import classify, plan_rules
    from gridmind_rag.safety import touches_safety
    sites = [{"site_id": "co", "site_name": "Colorado"}]
    q = "Why are Colorado nighttime predictions zero and different from missing predictions?"
    assert classify(q, sites)["route"] == "data"
    assert classify("Why do solar panels produce zero power at night?", sites)["route"] is None
    q = "How many nighttime intervals are in the Colorado forecast?"
    assert classify(q, sites)["route"] == "data"
    plan = plan_rules(q, ["co"])
    forecast = next(c for c in plan if c["name"] == "get_forecast")
    assert forecast["arguments"]["mode"] == "auto"
    assert not touches_safety("Live forecast is unavailable.")
    assert touches_safety("Work on live electrical equipment")

def test_assistant_source_request_uses_retrieval(monkeypatch):
    monkeypatch.setattr(local_assistant.data_agent,"sites_brief",lambda:[])
    svc=SimpleNamespace(validate=lambda q,c,a:(q,c),
                        ask=lambda q,**kw:dict(route="single_lookup",citations=["verified source"]))
    result=local_assistant.answer(svc,"According to published research, how do clouds affect solar output?")
    assert result["route"]=="single_lookup" and result["citations"]


def test_budget_forwards_grounded_generation_token_limit():
    from gridmind_rag.llm import CallBudget, LLMResponse
    calls=[]
    def chat(*args, **kwargs):
        calls.append(kwargs)
        return LLMResponse(text="Supported answer.")
    budget=CallBudget(1)
    budget.call(SimpleNamespace(chat=chat),[{"role":"user","content":"Question"}],
                purpose="local_grounded_generate",max_tokens=400)
    assert calls[0]["max_tokens"]==400 and budget.used==1

def test_selected_dataset_and_followup_context(monkeypatch):
    from gridmind_rag.data_agent import contextual_question, plan_rules
    sites=[{"site_id":"co","site_name":"Colorado"},
           {"site_id":"nv","site_name":"Nevada first half"},
           {"site_id":"nv2","site_name":"Nevada second half"}]
    monkeypatch.setattr(local_assistant.data_agent,"sites_brief",lambda:sites)
    history=[{"result":{"data":{"context":{"site_id":"co"}}}}]
    q=contextual_question("What is its MAE?",active_site_id="co")
    assert q.endswith("For registered site co.")
    assert plan_rules(q,["co"])[0]["name"]=="get_validation_metrics"
    assert contextual_question("Why is it still accumulating?",history=history).endswith("site co.")
    assert contextual_question("What is its MAE?",active_site_id="nv",history=history).endswith("site nv.")
    explicit="What are the metrics for site co?"
    assert contextual_question(explicit,active_site_id="nv")==explicit
    ambiguous="Compare the Nevada model with PVWatts"
    assert contextual_question(ambiguous,active_site_id="co")==ambiguous
    assert contextual_question(ambiguous,active_site_id="nv").endswith("site nv.")
    assert contextual_question("What is MAE?",active_site_id="co")=="What is MAE?"
    assert contextual_question("Why is its MAE high?")=="Why is its MAE high?"


def test_forecast_basis_question_answers_both_mode_and_accuracy():
    from gridmind_rag.data_agent import plan_rules, forecast_mode
    q = "Are these results a historical replay or a live future forecast, and has future prediction accuracy been measured?"
    calls = plan_rules(q, ["co"])
    assert [c["name"] for c in calls] == ["get_forecast"]
    assert forecast_mode(q) == "auto"


def test_named_zero_question_uses_forecast_records(monkeypatch):
    from gridmind_rag.data_agent import contextual_question, classify
    sites = [{"site_id": "co", "site_name": "Colorado"}]
    monkeypatch.setattr(local_assistant.data_agent, "sites_brief", lambda: sites)
    q = "Why are some predicted generation values zero? Are they nighttime hours or missing predictions?"
    linked = contextual_question(q, active_site_id="co")
    assert linked.endswith("site co.") and classify(linked, sites)["route"] == "data"
