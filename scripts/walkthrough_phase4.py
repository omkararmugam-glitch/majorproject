"""Checkpoint D — end-to-end walkthrough: one DEV-split question per type (never the test split).

Usage:
    python scripts/walkthrough_phase4.py [--ids T1-01 T7-01 ...]

For each question: evidence set (oracle routing: the benchmark's recorded tool call / data query +
hybrid retrieval with reranking), the LLM draft, extracted claims with types, per-claim verdicts with
the supporting evidence id, and the final answer. Writes artifacts/phase4_walkthrough.{json,md}.
Requires GEMINI_API_KEY; without it every answer is a structured "LLM unavailable" error.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from src.answer import Policy, answer, gather_evidence
from src.config import CFG
from src.llm import available
from src.llm_budget import BudgetExceeded, preflight, run_context
from src.utils.io import save_json

BENCH = Path(__file__).resolve().parents[1] / "data" / "benchmark" / "benchmark.json"
OUT_JSON = CFG.MODELS_DIR.parent / "results" / "phase4_walkthrough.json"
OUT_MD = CFG.MODELS_DIR.parent / "phase4_walkthrough.md"


def pick(questions: list[dict], ids: list[str] | None) -> list[dict]:
    if ids:
        sel = [q for q in questions if q["id"] in ids]
        if any(q["split"] == "test" for q in sel):
            raise SystemExit("refusing to run held-out TEST questions during development")
        return sel
    out, seen = [], set()
    for q in questions:
        if q["split"] == "dev" and q["type"] not in seen:
            out.append(q)
            seen.add(q["type"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*")
    a = ap.parse_args()
    bench = json.loads(BENCH.read_text(encoding="utf-8"))
    qs = pick(bench["questions"], a.ids)
    # worst case per question: 2 synthesis calls (draft + one re-synthesis) x (1 + retries) attempts each;
    # claim typing is local (0 calls). Refuse BEFORE starting if today's remaining budget cannot cover it.
    worst = len(qs) * 2 * (1 + CFG.LLM_RETRIES)
    try:
        status = preflight(worst, what=f"walkthrough of {len(qs)} questions")
    except BudgetExceeded as exc:
        raise SystemExit(f"REFUSED: {exc}")
    print(f"budget: {status}")
    run_id = "phase4_walkthrough"
    rows = []
    for q in qs:
        k = q["answer_key"]
        ev = gather_evidence(q["question"], k.get("tool_call"), k.get("data_query"))
        with run_context(run_id, q["id"]):
            ans = answer(q["question"], ev, Policy.phase4())   # Checkpoint D behaviour (Phase 5 gates off)
        rows.append({"id": q["id"], "type": q["type"], "expected_behaviour": q["expected_behaviour"],
                     "gold_answer_points": q["gold_answer_points"], "answer": ans.to_dict()})
        print(f"{q['id']} -> {ans.status} {ans.abstain_code or ''} | {ans.text[:160]}")
    save_json({"llm_available": available(), "llm_model": CFG.LLM_MODEL, "rows": rows}, OUT_JSON)
    L = ["# Phase 4 walkthrough (Checkpoint D)", "",
         f"LLM: `{CFG.LLM_MODEL}` ({'available' if available() else 'NOT available — no GEMINI_API_KEY'}); NLI: "
         f"`{CFG.NLI_MODEL}`; routing: oracle (benchmark tool call + hybrid retrieval, MiniLM rerank).", ""]
    for r in rows:
        an = r["answer"]
        L += [f"## {r['id']} (type {r['type']}, expected: {r['expected_behaviour']})", "", f"**Q:** {an['question']}", "",
              "**Evidence:**", ""]
        L += [f"- `{e['evidence_id']}` {e['type']}: {e['source_ref']}" + (f" (rerank p={e['retrieval_score']:.2f})"
              if e.get("retrieval_score") is not None else "") for e in an["evidence"]]
        for i, att in enumerate(an["attempts"], 1):
            L += ["", f"**Attempt {i}** — unsupported share {att['unsupported_share']:.2f}, "
                      f"contradicted: {att['any_contradicted']}, passes: {att['passes']}", ""]
            if att["draft"].get("error"):
                L.append(f"- draft error: {att['draft']['error']}")
            for c, v in zip(att["claims"], att["verdicts"]):
                L.append(f"- `{c['claim_id']}` [{c['type']}, by {c['classified_by']}] {c['text']} — cites {c['cited']} → "
                         f"**{v['verdict']}** via {v['method']} (evidence {v['evidence_id']}, score {v['score']:.2f})")
        L += ["", f"**Final ({an['status']}{', ' + an['abstain_code'] if an['abstain_code'] else ''}):** "
                  f"{an['text'] or an['abstain_reason']}", ""]
    OUT_MD.write_text("\n".join(L), encoding="utf-8")
    print("wrote", OUT_MD)


if __name__ == "__main__":
    main()
