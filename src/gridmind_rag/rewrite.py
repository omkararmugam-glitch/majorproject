"""Query rewriting for the corrective loop: an LLM rewrite (cached, counted against the question's call budget)
with a deterministic fallback that is also the mock-mode behaviour.

Deterministic rewrite: expand known abbreviations (both forms kept); drop conversational words; append
the vocabulary of the asset family the question mentions. Same input, same output.
"""
from __future__ import annotations

import json
import re

from src.gridmind_rag import prompts
from src.gridmind_rag.llm import CallBudget, LLMClient
from src.gridmind_rag.retrieval import infer_assets

ABBREVIATIONS = {
    "soc": "state of charge", "bess": "battery energy storage system", "pv": "photovoltaic solar",
    "ptw": "permit-to-work", "loto": "lockout-tagout isolation", "dga": "dissolved gas analysis",
    "rmu": "ring main unit", "oltc": "on-load tap changer", "ir": "infrared thermography insulation resistance",
    "poc": "point of connection", "lel": "lower explosive limit", "esd": "emergency shutdown",
    "tev": "transient earth voltage partial discharge", "tdcg": "total dissolved combustible gas",
    "ap": "authorised person", "cmms": "maintenance management system records", "rca": "root cause analysis",
    "hse": "health safety environment", "gerc": "regulator compliance reporting", "sf6": "SF6 gas pressure",
    "ufls": "under-frequency load shedding", "mppt": "maximum power point tracking", "c-rate": "charge rate",
}
ASSET_VOCAB = {
    "solar": "PV array inverter module string procedure",
    "wind": "wind turbine procedure manual",
    "bess": "BESS battery container procedure",
    "transformer": "transformer inspection procedure",
    "switchgear": "switchgear circuit breaker SF6",
    "grid": "grid switching programme frequency voltage",
    "thermal": "thermal unit steam turbine trip",
}
FILLER = re.compile(r"\b(please|could you|can you|tell me|i want to know|what is|what are|what's|how often|"
                    r"do we|should we|according to|the procedure says|hey|kindly)\b", re.IGNORECASE)
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-/°%]*")


def deterministic_rewrite(question: str) -> str:
    q = FILLER.sub(" ", question)
    words = _WORD.findall(q)
    out = []
    for w in words:
        out.append(w)
        exp = ABBREVIATIONS.get(w.lower().strip(".,?"))
        if exp:
            out.append(exp)
    for a in infer_assets(question):
        out.append(ASSET_VOCAB[a])
    seen, uniq = set(), []
    for w in " ".join(out).split():
        k = w.lower()
        if k not in seen:
            seen.add(k)
            uniq.append(w)
    return " ".join(uniq)


def rewrite_query(client: LLMClient, budget: CallBudget, question: str) -> tuple[str, dict]:
    """Return (query, info). info: method (llm | deterministic) and why the fallback was used, if it was."""
    fallback = deterministic_rewrite(question)
    res = budget.call(client, prompts.rewrite(question), purpose="rewrite", json_mode=True,
                      mock=lambda: json.dumps({"query": fallback}))
    if res is None:
        return fallback, {"method": "deterministic", "why": "llm_call_cap_reached"}
    if res.ok and isinstance(res.data, dict) and str(res.data.get("query", "")).strip():
        q = str(res.data["query"]).strip()[:500]
        return q, {"method": "mock" if res.mock else "llm", "cached": res.cached}
    return fallback, {"method": "deterministic", "why": res.error or "empty_rewrite"}
