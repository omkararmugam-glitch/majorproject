"""Validate local claim typing on the hand-labelled set (data/benchmark/claim_typing_testset.json).

Usage:
    python scripts/eval_claim_typing.py

Reports exact-type accuracy, per-class recall, and ROUTE accuracy — whether the claim goes to the right
verifier (NUMERICAL exact match | META exempt | PROCEDURAL tier-restricted NLI | MECHANISTIC/DEFINITIONAL
NLI), which is what changes a verdict. Compares with the earlier LLM typing only where it was actually
run (one cached call). No API calls.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401

from src.verify.extract_claims import classify

TESTSET = Path(__file__).resolve().parents[1] / "data" / "benchmark" / "claim_typing_testset.json"
ROUTE = {"NUMERICAL": "numeric", "META": "exempt", "PROCEDURAL": "nli_tier12", "MECHANISTIC": "nli", "DEFINITIONAL": "nli"}


def main() -> None:
    ts = json.loads(TESTSET.read_text(encoding="utf-8"))
    q = ts["question_context"]
    rows = []
    for it in ts["items"]:
        pred, rule = classify(it["text"], q)
        rows.append({**it, "pred": pred, "rule": rule})
    n = len(rows)
    exact = sum(r["pred"] == r["label"] for r in rows)
    route = sum(ROUTE[r["pred"]] == ROUTE[r["label"]] for r in rows)
    print(f"local rules: exact type {exact}/{n} ({exact / n:.0%}); verification route {route}/{n} ({route / n:.0%})")
    for c in ("NUMERICAL", "META", "PROCEDURAL", "MECHANISTIC", "DEFINITIONAL"):
        tot = sum(r["label"] == c for r in rows)
        hit = sum(r["label"] == c and r["pred"] == c for r in rows)
        print(f"  {c:12s} recall {hit}/{tot}")
    conf = Counter((r["label"], r["pred"]) for r in rows if r["label"] != r["pred"])
    for (lab, pred), k in conf.most_common():
        print(f"  confusion: {lab} -> {pred} x{k}")
    for r in rows:
        if r["label"] != r["pred"]:
            print(f"  MISS [{r['label']} -> {r['pred']} via {r['rule']}] {r['text']}")
    llm = [r for r in rows if "llm_label" in r]
    print(f"\nLLM typing was run on {len(llm)} of these sentences (one cached call):")
    for r in llm:
        print(f"  gold {r['label']:10s} | LLM {r['llm_label']:10s} {'ok' if r['llm_label'] == r['label'] else 'WRONG'} "
              f"| local {r['pred']:10s} {'ok' if r['pred'] == r['label'] else 'WRONG'} | {r['text'][:70]}")


if __name__ == "__main__":
    main()
