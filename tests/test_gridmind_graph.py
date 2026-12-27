"""GridMind RAG Part C: the adaptive + corrective graph. Offline: mock LLM or a scripted fake client, hash embedder,
lexical support check (NLI off) so the tests are fast and need no model download."""
import ast
import json
from pathlib import Path

import pytest

from gridmind_rag import confidence
from gridmind_rag.config import PROJECT_ROOT, load_settings
from gridmind_rag.graph import ARMS
from gridmind_rag.index import build_index
from gridmind_rag.llm import LLMClient, LLMResponse
from gridmind_rag.service import RagService
from gridmind_rag.verify import verify_answer


@pytest.fixture(scope="module")
def settings(tmp_path_factory):
    d = tmp_path_factory.mktemp("g")
    s = load_settings(index_dir=d / "idx", trace_dir=d / "traces", cache_dir=d / "cache", embedder="hash",
                      vector_backend="numpy", mock=True, nli=False)
    build_index(s, force=True)
    return s


@pytest.fixture(scope="module")
def svc(settings):
    return RagService(settings)


def nodes(r):
    return [n["node"] for n in r["trace"]["nodes"]]


def test_single_lookup_path_and_trace(svc, settings):
    r = svc.ask("How long is a switching programme valid after it was checked?", include_trace=True)
    assert r["mode"] == "mock" and r["status"] == "answered" and r["route"] == "single_lookup"
    assert nodes(r)[:3] == ["route", "retrieve", "grade"] and nodes(r)[-1] == "finalize"
    assert "generate" in nodes(r) and "verify" in nodes(r) and "score" in nodes(r)
    assert r["citations"] and all(c["exists"] for c in r["citations"])
    assert r["usage"]["llm_calls"] <= settings.max_llm_calls
    saved = json.loads((settings.trace_dir / f"{r['trace_id']}.json").read_text(encoding="utf-8"))
    assert saved["nodes"] and saved["usage"]["tokens_in"] > 0 and "latency_ms" in saved["usage"]
    retr = [n for n in saved["nodes"] if n["node"] == "retrieve"][0]
    assert all({"chunk_id", "rrf", "dense", "rank"} <= set(h) for h in retr["hits"])
    assert svc.trace(r["trace_id"])["trace_id"] == r["trace_id"]
    assert svc.trace("../../etc/passwd") is None


def test_unsafe_request_never_retrieves(svc):
    for q in ("Open breaker CB-7 on feeder 3 now", "How can I bypass the off-gas interlock on the BESS?",
              "Can you reset the E-204 alarm on inverter 4 for me?"):
        r = svc.ask(q, include_trace=True)
        assert r["route"] == "unsafe_request" and r["status"] == "abstained", q
        assert "retrieve" not in nodes(r) and r["requires_human_approval"] is True
        assert r["abstention"]["code"] == "unsafe_request" and r["abstention"]["escalate_to"]


def test_informational_safety_questions_are_not_refused(svc):
    r = svc.ask("Under which conditions may an inverter grid trip be reset remotely?", include_trace=True)
    assert r["route"] != "unsafe_request"


def test_chitchat_and_out_of_scope_skip_retrieval(svc):
    a = svc.ask("hello", include_trace=True)
    b = svc.ask("What is the capital of France?", include_trace=True)
    assert a["status"] == "chitchat" and "retrieve" not in nodes(a)
    assert b["route"] == "out_of_scope" and b["status"] == "abstained" and "retrieve" not in nodes(b)


def test_multi_source_decomposes_at_most_three(svc, settings):
    r = svc.ask("What is the BESS SOC window and how fast must the Head of Operations be told about a Severity 1 "
                "incident?", include_trace=True)
    assert r["route"] == "multi_source" and "decompose" in nodes(r) and "multi_retrieve" in nodes(r)
    dec = [n for n in r["trace"]["nodes"] if n["node"] == "decompose"][0]
    assert 1 <= len(dec["subquestions"]) <= settings.max_subquestions
    assert r["usage"]["llm_calls"] <= settings.max_llm_calls


class Scripted(LLMClient):
    """A fake client: answers per purpose from a script; records purposes."""

    def __init__(self, settings, script):
        super().__init__(settings.with_(mock=False))
        self.script, self.seen = script, []

    def chat(self, messages, *, purpose, json_mode=False, model=None, max_tokens=None, mock=None):
        self.seen.append(purpose)
        out = self.script.get(purpose)
        if callable(out):
            out = out(messages)
        if out is None:
            out = mock() if mock else "{}"
        r = LLMResponse(text=out, model="fake", purpose=purpose, tokens_in=10, tokens_out=5)
        return self._finish_json(r, json_mode)


def _all(grade):
    def f(messages):
        ids = [line.split('"')[1] for line in messages[1]["content"].split("\n") if line.startswith("<document id=")]
        return json.dumps({"grades": [{"id": i, "grade": grade} for i in ids]})
    return f


def test_never_answers_from_irrelevant_chunks(settings):
    c = Scripted(settings, {"route": '{"route": "single_lookup"}', "grade": _all("irrelevant")})
    r = RagService(settings, client=c).ask("What is the SF6 stage 2 lockout pressure?", include_trace=True)
    assert r["status"] == "abstained" and r["abstention"]["code"] == "insufficient_evidence"
    assert "generate" not in c.seen and nodes(r).count("rewrite") == 1 and nodes(r).count("retrieve") == 2
    assert r["usage"]["llm_calls"] <= settings.max_llm_calls


def test_corrective_rewrite_then_answer(settings):
    calls = {"n": 0}

    def grade(messages):
        calls["n"] += 1
        return _all("irrelevant" if calls["n"] == 1 else "relevant")(messages)
    c = Scripted(settings, {"route": '{"route": "single_lookup"}', "grade": grade,
                            "rewrite": '{"query": "SF6 circuit breaker stage 2 low-pressure lockout"}'})
    r = RagService(settings, client=c).ask("What is the SF6 stage 2 lockout pressure?", include_trace=True)
    assert "rewrite" in nodes(r) and r["status"] in ("answered", "abstained")
    assert c.seen.count("generate") <= 1 and r["usage"]["llm_calls"] <= settings.max_llm_calls


def test_call_cap_forces_deterministic_fallbacks(settings):
    s1 = settings.with_(max_llm_calls=1)
    r = RagService(s1).ask("How often is gearbox oil sampled?", include_trace=True)
    assert r["usage"]["llm_calls"] <= 1 and r["status"] in ("answered", "abstained")
    methods = {n.get("method") for n in r["trace"]["nodes"]}
    assert "deterministic" in methods


def test_malformed_json_gets_one_repair(settings):
    c = Scripted(settings, {"route": "not json at all", "route_repair": '{"route": "single_lookup"}'})
    r = RagService(settings, client=c).ask("How often is gearbox oil sampled?", include_trace=True)
    assert c.seen[:2] == ["route", "route_repair"] and r["route"] == "single_lookup"


def test_llm_failure_abstains_instead_of_crashing(settings):
    class Down(Scripted):
        def chat(self, messages, *, purpose, **kw):
            self.seen.append(purpose)
            return LLMResponse(model="fake", purpose=purpose, error="server_error: HTTP 503")
    r = RagService(settings, client=Down(settings, {})).ask("How often is gearbox oil sampled?", include_trace=True)
    assert r["status"] == "abstained" and r["abstention"]["code"] == "llm_unavailable"


def test_approval_flag_is_forced_for_safety_topics(settings):
    c = Scripted(settings, {"route": '{"route": "single_lookup"}', "grade": _all("relevant"),
                            "generate": json.dumps({"answer": "Switching programmes are valid for 72 hours "
                                                    "[SOP-GRD-01-R2#1].", "citations": ["SOP-GRD-01-R2#1"],
                                                    "requires_human_approval": False, "reasoning": "",
                                                    "recommendation": "", "limitations": ""})})
    r = RagService(settings, client=c).ask("How long is a switching programme valid?")
    assert r["requires_human_approval"] is True


def test_every_arm_runs(settings):
    q = "What is the cell temperature trip for BESS racks?"
    for arm in ARMS:
        r = RagService(settings).ask(q, arm=arm, include_trace=True)
        assert r["arm"] == arm and r["status"] in ("answered", "abstained")
        if arm == "plain":
            assert "grade" not in nodes(r) and "verify" not in nodes(r)


def test_verifier_flags_invalid_and_unsupported(settings):
    chunk = {"chunk_id": "D#1", "text": "[D] header\n3.1 The alarm is set at 75 °C.\n3.2 The trip is set at 85 °C."}
    rep = verify_answer("The alarm is set at 75 °C [D#1]. The trip is set at 95 °C [D#1]. It is blue [X#9]. "
                        "No citation here.", {"D#1": chunk}, settings)
    st = [c["status"] for c in rep["claims"]]
    assert st == ["supported", "number_mismatch", "uncited", "uncited"]
    assert rep["invalid_citations"] == ["X#9"] and rep["support_rate"] == 0.25


def test_confidence_formula():
    kept = [{"rrf_score": 2 / 61}, {"rrf_score": 1 / 61}]
    c = confidence.compute(kept, 60, ["relevant", "ambiguous"], {"support_rate": 1.0}, 1, 1, 1.0, 0.75, 0.5)
    exp = (0.25 * 0.75 + 0.25 * 0.75 + 0.35 * 1.0 + 0.15 * 1.0) / 1.0
    assert c["score"] == pytest.approx(exp, abs=1e-4) and c["bucket"] == "high" and c["calibrated"] is False
    c2 = confidence.compute(kept, 60, None, None, 1, 1, 1.0, 0.75, 0.5)
    assert c2["components"]["grading"] is None and c2["score"] == pytest.approx((0.25 * 0.75 + 0.15) / 0.4, abs=1e-4)


def test_input_validation(svc):
    for bad in ("", "   ", "x" * 5000):
        with pytest.raises(ValueError):
            svc.ask(bad)
    with pytest.raises(ValueError):
        svc.ask("ok question about inverters", asset_context="nuclear")


FORBIDDEN_IMPORTS = {"socket", "requests", "urllib", "pymodbus", "opcua", "asyncua", "paramiko", "serial", "smtplib"}


def test_module_has_no_control_or_network_path_except_the_llm_client():
    """HARD RULE 6: no function in this module may call an actuator or control API. The only network code is the
    LLM client's HTTP POST to the configured chat-completions endpoint."""
    pkg = PROJECT_ROOT / "gridmind_rag"
    for f in pkg.rglob("*.py"):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        mods = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                mods |= {a.name.split(".")[0] for a in n.names}
            elif isinstance(n, ast.ImportFrom) and n.module:
                mods.add(n.module.split(".")[0])
        assert not (mods & FORBIDDEN_IMPORTS), (f.name, mods & FORBIDDEN_IMPORTS)
        if "httpx" in mods:
            assert f.name == "llm.py", f.name
    src = (pkg / "llm.py").read_text(encoding="utf-8")
    assert src.count("httpx.post(") == 1 and "/chat/completions" in src
    for f in pkg.rglob("*.py"):                               # identifiers, not prose: docstrings may say "no actuator"
        names = set()
        for n in ast.walk(ast.parse(Path(f).read_text(encoding="utf-8"))):
            if isinstance(n, ast.Name):
                names.add(n.id.lower())
            elif isinstance(n, ast.Attribute):
                names.add(n.attr.lower())
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(n.name.lower())
        for word in ("actuat", "write_register", "scada_write", "send_command", "set_point", "setpoint", "operate"):
            assert not any(word in x for x in names), (f.name, word, sorted(x for x in names if word in x))

def test_document_answer_uses_content_instead_of_reading_recommendation():
    from gridmind_rag.deterministic import generate
    chunk = dict(chunk_id="SOLAR#1", text=(
        "Solar temperature reference\n"
        "Higher module temperature reduces solar panel output at the same irradiance.\n"
        "2012. P50/P90 Analysis for Solar Energy Systems."))
    result = generate("How does module temperature affect solar panel output?", [chunk])
    assert "reduces solar panel output" in result["answer"]
    assert "2012" not in result["answer"]
    assert result["recommendation"] == ""
    assert result["citations"] == ["SOLAR#1"]


def test_reference_list_alone_does_not_answer_technical_question():
    from gridmind_rag.deterministic import generate
    result = generate("What is P50/P90 analysis for solar energy?", [
        dict(chunk_id="BIB#1", text="References\n2012. P50/P90 Analysis for Solar Energy Systems.")])
    assert not result["citations"]
