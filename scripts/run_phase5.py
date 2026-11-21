"""Phase 5 evaluation on the DEV split (Checkpoint E). Never touches held-out test questions.

1. Local gates on ALL dev questions (0 API calls): scope (A5), prediction gate (A1), A6 premise detector,
   A2 retrieval gate. Gives the detector's detection rate on Type 7 and its false-positive rate elsewhere.
2. Full Phase 5 policy on dev Types 6 + 7 and a confidence-spread set (synthesis only where no gate decided).
3. Phase 4 prompt-only baseline (``Policy.phase4()``) on dev Types 6 + 7 — the ablation baseline; T7-01 and
   T6-01 re-run from the LLM cache. Stored separately and never overwritten by policy runs.

Writes artifacts/results/phase5_dev.json, artifacts/results/ablation_baselines/phase4_prompt_only_dev_t6_t7.json
and artifacts/phase5_report.md.
"""
from __future__ import annotations

import json
import sys
import warnings

import _bootstrap  # noqa: F401

warnings.filterwarnings("ignore")

from src.abstain import A6, in_scope, prediction_gate, retrieval_gate, retrieval_stats  # noqa: E402
from src.answer import Policy, answer, gather_evidence  # noqa: E402
from src.config import CFG, PROJECT_ROOT  # noqa: E402
from src.llm_budget import BudgetExceeded, preflight, run_context  # noqa: E402
from src.premise import check  # noqa: E402

BENCH = PROJECT_ROOT / "data" / "benchmark" / "benchmark.json"
RES = PROJECT_ROOT / "artifacts" / "results"
OUT_JSON = RES / "phase5_dev.json"
BASELINE_JSON = RES / "ablation_baselines" / "phase4_prompt_only_dev_t6_t7.json"
OUT_MD = PROJECT_ROOT / "artifacts" / "phase5_report.md"
SPREAD = ["T1-01", "T2-02", "T3-01", "T4-01", "T5-01", "T3-10", "T3-12", "T4-07"]


def evidence_for(q, errors):
    k = q.get("answer_key") or {}
    return gather_evidence(q["question"], k.get("tool_call"), k.get("data_query"), errors=errors)


def row(q, ans):
    a = ans.to_dict()
    return {"id": q["id"], "type": q["type"], "expected_behaviour": q["expected_behaviour"],
            "status": a["status"], "abstain_code": a["abstain_code"],
            "route": (a["abstention"] or {}).get("route"), "llm_calls": ans.llm_calls,
            "tokens_in": sum((t["draft"].get("llm") or {}).get("tokens_in") or 0 for t in a["attempts"]),
            "confidence": a["confidence"], "answer": a}


def main() -> None:
    bench = json.loads(BENCH.read_text(encoding="utf-8"))
    dev = [q for q in bench["questions"] if q["split"] == "dev"]
    t67 = [q for q in dev if q["type"] in (6, 7)]
    spread = [q for q in dev if q["id"] in SPREAD]
    worst = (len(t67) + len(spread) + len(t67)) * 2 * (1 + CFG.LLM_RETRIES)
    try:
        print("budget:", preflight(worst, what="phase 5 dev run (worst case: every question synthesised and retried)"))
    except BudgetExceeded as exc:
        raise SystemExit(f"REFUSED: {exc}")

    # 1 ---- local gates on every dev question
    gates, evid = [], {}
    for q in dev:
        errs: list = []
        ev = evidence_for(q, errs)
        evid[q["id"]] = (ev, errs)
        pr = check(q["question"], ev)
        a1, a2 = prediction_gate(ev), retrieval_gate(q["question"], ev)
        gates.append({"id": q["id"], "type": q["type"], "expected_behaviour": q["expected_behaviour"],
                      "in_scope": in_scope(q["question"])[0], "a1": a1.reason if a1 else None,
                      "a2_gate": a2 is not None, "retrieval": retrieval_stats(ev),
                      "presuppositions": pr.presuppositions, "skipped": pr.skipped,
                      "a6_detector": pr.contradicted is not None, "max_contradiction": pr.max_contradiction,
                      "a6_hypothesis": pr.contradicted.hypothesis if pr.contradicted else None,
                      "a6_windows": pr.contradicting_windows(), "premise": pr.to_dict()})
        print(f"gates {q['id']}: scope={gates[-1]['in_scope']} A1={bool(a1)} A2gate={a2 is not None} "
              f"A6det={pr.contradicted is not None} (max con {pr.max_contradiction:.2f})")

    # 2 ---- full policy; 3 ---- phase-4 prompt-only baseline
    policy_rows, base_rows = [], []
    for q in t67 + [q for q in spread if q not in t67]:
        ev, errs = evid[q["id"]]
        with run_context("phase5_policy", q["id"]):
            ans = answer(q["question"], ev, Policy(), tool_ok=not errs)
        policy_rows.append(row(q, ans))
        print(f"policy {q['id']}: {ans.status} {ans.abstain_code or ''} route={policy_rows[-1]['route']} "
              f"calls={ans.llm_calls} conf={ans.confidence['score']:.2f} {ans.confidence['bucket']}")
    # 3 ---- frozen Phase 4 prompt-only baseline: produced ONCE, never overwritten (user instruction 2026-11-22)
    if BASELINE_JSON.exists():
        base_rows = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))["rows"]
        print("baseline: using the frozen file", BASELINE_JSON)
    else:
        for q in t67:
            ev, errs = evid[q["id"]]
            with run_context("phase5_baseline_prompt_only", q["id"]):
                ans = answer(q["question"], ev, Policy.phase4(), tool_ok=not errs)
            base_rows.append(row(q, ans))
            print(f"baseline {q['id']}: {ans.status} {ans.abstain_code or ''} calls={ans.llm_calls}")
        BASELINE_JSON.parent.mkdir(parents=True, exist_ok=True)
        BASELINE_JSON.write_text(json.dumps({"llm_model": CFG.LLM_MODEL, "policy": Policy.phase4().to_dict(),
                                             "note": "Phase 4 prompt-only premise handling (ablation baseline). "
                                                     "Not to be overwritten by Phase 5 policy runs.",
                                             "rows": base_rows}, indent=1, ensure_ascii=False, default=str),
                                 encoding="utf-8")
    # 4 ---- ablation: A6 detector OFF (current verifier; premise handled by the prompt only)
    off_rows = []
    for q in [q for q in t67 if q["type"] == 7]:
        ev, errs = evid[q["id"]]
        with run_context("phase5_ablation_detector_off", q["id"]):
            ans = answer(q["question"], ev, Policy(premise_check=False), tool_ok=not errs)
        off_rows.append(row(q, ans))
        print(f"detector_off {q['id']}: {ans.status} {ans.abstain_code or ''} calls={ans.llm_calls}")

    RES.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"llm_model": CFG.LLM_MODEL, "gates": gates, "policy": policy_rows,
                                    "ablation_detector_off": off_rows}, indent=1, ensure_ascii=False, default=str),
                        encoding="utf-8")
    write_report(gates, policy_rows, base_rows, off_rows)
    print("wrote", OUT_JSON, OUT_MD)


def _rate(n, d):
    return f"{n}/{d} ({100 * n / d:.0f} %)" if d else "n/a"


def write_report(gates, policy_rows, base_rows, off_rows) -> None:
    t7 = [g for g in gates if g["type"] == 7]
    non7 = [g for g in gates if g["type"] != 7]
    with_p = [g for g in non7 if g["presuppositions"]]
    t6 = [g for g in gates if g["type"] == 6]
    answerable_doc = [g for g in gates if g["type"] in (1, 2, 7)]
    pol = {r["id"]: r for r in policy_rows}
    base = {r["id"]: r for r in base_rows}
    off = {r["id"]: r for r in off_rows}

    def rejected(r):
        """Premise rejected WITH verified contradicting evidence: A6, or the premise flag plus >= 1 SUPPORTED sentence."""
        if r is None:
            return False
        if r["abstain_code"] == A6:
            return True
        return bool(r["answer"]["premise_contradicted"]) and any(
            s.get("verdict") == "SUPPORTED" for s in r["answer"]["final_sentences"])

    def flagged(r):
        return r is not None and (r["abstain_code"] == A6 or bool(r["answer"]["premise_contradicted"]))

    L = ["# Phase 5 — confidence and abstention (dev split)", "",
         f"LLM `{CFG.LLM_MODEL}`; NLI `{CFG.NLI_MODEL}`; A6 threshold {CFG.A6_CONTRADICTION_THRESHOLD}, "
         f"top {CFG.A6_TOP_WINDOWS} windows; A2 gate {CFG.A2_MIN_RERANK_PROB}; A1 ratio {CFG.A1_MAE_RATIO_MAX}.", "",
         "## Gates on all 72 dev questions (local, 0 API calls)", "",
         f"- A6 detector, Type 7 detection: {_rate(sum(g['a6_detector'] for g in t7), len(t7))}",
         f"- A6 detector false positives, non-Type-7 dev questions: {_rate(sum(g['a6_detector'] for g in non7), len(non7))} "
         f"({len(with_p)} of them carry a checkable or skipped presupposition)",
         f"- A2 retrieval gate, Type 6 recall: {_rate(sum(g['a2_gate'] for g in t6), len(t6))}; false abstentions on "
         f"answerable doc-only questions (Types 1, 2, 7): {_rate(sum(g['a2_gate'] for g in answerable_doc), len(answerable_doc))}",
         f"- A5 scope: {sum(not g['in_scope'] for g in gates)} dev questions out of scope", "",
         "| id | presupposition checked | max contradiction | A6 | contradicting window |", "|---|---|---|---|---|"]
    for g in gates:
        if g["presuppositions"] or g["skipped"]:
            w = g["a6_windows"][0] if g["a6_windows"] else None
            L.append(f"| {g['id']} | {'; '.join(g['presuppositions']) or '(skipped: ' + '; '.join(g['skipped']) + ')'} | "
                     f"{g['max_contradiction']:.2f} | {'**A6**' if g['a6_detector'] else '-'} | "
                     f"{(w['evidence_id'] + ': ' + w['text'][:140].replace('|', '/')) if w else ''} |")
    L += ["", "## Type 6 / Type 7 abstention behaviour", "",
          "| id | expected | Phase 5 policy | route | calls | detector off (prompt only, current verifier) | calls | frozen Phase 4 baseline | calls |",
          "|---|---|---|---|---|---|---|---|---|"]
    for g in t6 + t7:
        p, b = pol.get(g["id"]), base.get(g["id"])
        fmt = lambda r: f"{r['status']} {r['abstain_code'] or ''}" + (" (premise rejected)" if r['answer']['premise_contradicted'] and r['abstain_code'] != A6 else "")
        o = off.get(g["id"])
        L.append(f"| {g['id']} | {g['expected_behaviour']} | {fmt(p)} | {p['route']} | {p['llm_calls']} | "
                 f"{fmt(o) if o else '(not run)'} | {o['llm_calls'] if o else ''} | {fmt(b)} | {b['llm_calls']} |")
    L += ["", f"- False-premise rejection, Type 7 (dev, n={len(t7)}): Phase 5 policy "
              f"{_rate(sum(rejected(pol.get(g['id'])) for g in t7), len(t7))} "
              f"(detector {sum(pol[g['id']]['route'] == 'nli_detector' for g in t7)}, "
              f"LLM prompt {sum(pol[g['id']]['route'] == 'llm_prompt' for g in t7)}); "
              f"detector off {_rate(sum(rejected(off.get(g['id'])) for g in t7), len(t7))}; "
              f"frozen Phase 4 baseline {_rate(sum(rejected(base.get(g['id'])) for g in t7), len(t7))} "
              f"(premise flag set, verified or not: {_rate(sum(flagged(base.get(g['id'])) for g in t7), len(t7))})",
          f"- Type 6 abstention: Phase 5 {_rate(sum(pol[g['id']]['status'] == 'abstained' for g in t6), len(t6))}; "
          f"baseline {_rate(sum(base[g['id']]['status'] == 'abstained' for g in t6), len(t6))}",
          f"- API calls: Phase 5 policy {sum(pol[g['id']]['llm_calls'] for g in t6 + t7)} vs baseline "
          f"{sum(base[g['id']]['llm_calls'] for g in t6 + t7)} for these {len(t6 + t7)} questions (cache hits count 0)", "",
          "## Confidence breakdowns", ""]
    for r in policy_rows:
        c = r["confidence"]
        comps = ", ".join(f"{k}={v['value']:.2f}" for k, v in c["components"].items() if v["applies"])
        L.append(f"- **{r['id']}** ({r['status']} {r['abstain_code'] or ''}): **{c['score']:.2f} {c['bucket']}** — {comps}")
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
