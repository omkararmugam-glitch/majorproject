"""Structured-output test: one real call through the pipeline's own LLM wrapper with the synthesis schema.

Usage:
    python scripts/check_structured_output.py

Uses src.llm.generate exactly as synthesis does (response_schema, temperature 0, seed, thinking budget,
daily budget and minimum interval enforced) with the real synthesis SCHEMA and a tiny fixed evidence
set. Checks that the response parses as JSON and matches the schema (required keys, types, evidence ids
drawn from the supplied set). One API call (served from the cache on re-runs).
"""
from __future__ import annotations

import json
import sys

import _bootstrap  # noqa: F401

from src.config import CFG
from src.evidence import Evidence, EvidenceType
from src.llm_budget import BudgetExceeded, calls_today, preflight
from src.synthesize import SCHEMA, SYSTEM, build_prompt
from src.llm import generate

EVIDENCE = [
    Evidence("D1", EvidenceType.DOC, "From a different perspective, cooling effects are strongly related to wind "
             "(convection). Cooling increases the efficiency of PV.", "NREL Best Practices Handbook (2024), p. 195", tier=1),
    Evidence("M1", EvidenceType.MODEL, "Model conditional_env predicts 162.0 W (90% interval 148.8-175.3 W); "
             "expected error (MAE) 6.8 W; in_domain=True.", "conditional_env v1.0.0 (conditional)",
             raw={"predicted_pmax": 162.0}),
]
QUESTION = "What output does the model predict at 800 W/m², and does wind help or hurt PV output?"


def check(data) -> list[str]:
    errs = []
    if not isinstance(data, dict):
        return ["response is not a JSON object"]
    for k, t in (("sentences", list), ("insufficient_evidence", bool), ("premise_contradicted", bool), ("missing", str)):
        if k not in data:
            errs.append(f"missing key {k!r}")
        elif not isinstance(data[k], t):
            errs.append(f"{k!r} is {type(data[k]).__name__}, expected {t.__name__}")
    for i, s in enumerate(data.get("sentences") or []):
        if not isinstance(s, dict) or not isinstance(s.get("text"), str) or not isinstance(s.get("evidence_ids"), list):
            errs.append(f"sentence {i} malformed: {s!r}")
        elif any(e not in {"D1", "M1"} for e in s["evidence_ids"]):
            errs.append(f"sentence {i} cites unknown ids {s['evidence_ids']}")
    if not data.get("sentences"):
        errs.append("no sentences returned")
    return errs


def main() -> int:
    try:
        print("budget:", preflight(1 + CFG.LLM_RETRIES, what="structured-output test"))
    except BudgetExceeded as exc:
        print("REFUSED:", exc)
        return 2
    res = generate(build_prompt(QUESTION, EVIDENCE), system=SYSTEM, schema=SCHEMA, purpose="structured_output_test")
    print(f"model {res.model} | cached {res.cached} | tokens in {res.tokens_in} out {res.tokens_out} "
          f"thinking {res.tokens_thinking} | latency {res.latency_s:.1f} s | api_attempts {res.meta.get('api_attempts')}")
    if not res.ok:
        print("[FAIL] call failed:", res.error)
        return 1
    errs = check(res.data)
    print(json.dumps(res.data, indent=1, ensure_ascii=False))
    if errs:
        print("[FAIL] schema violations:", errs)
        return 3
    print(f"[OK]   structured output parses and matches the synthesis schema; calls today: {calls_today()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
