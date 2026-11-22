"""Phase 7, Track A: every mechanical metric, computed from the saved traces. No API call, no pipeline call.

    python scripts/analyse_phase7.py                      # writes artifacts/evaluation/sealed/
    python scripts/analyse_phase7.py --with-hand-labels   # Track C: calibration on the hand grades (after scoring)

BLINDING: prints file names only, never a value. The outputs live in ``sealed/`` because they show results per
system; the dashboard shows them only once ``hand_grading_scores.json`` exists.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path
from typing import Optional

import _bootstrap  # noqa: F401
import numpy as np

import phase7_calibration as C
from src.agents.metrics import numerical_fidelity
from src.config import CFG, PROJECT_ROOT

EVAL = PROJECT_ROOT / "artifacts" / "evaluation"
SEALED = EVAL / "sealed"
BENCH = PROJECT_ROOT / "data" / "benchmark" / "benchmark.json"
RESULTS = PROJECT_ROOT / "artifacts" / "results"
METHODOLOGY = PROJECT_ROOT / "docs" / "methodology.md"
SYSTEMS = ("llm_only", "rag_llm", "proposed")
ABLATIONS = {"no_verification": "minus verification", "no_reranking": "minus reranking",
             "dense_only": "minus hybrid retrieval", "no_claim_type_routing": "minus claim-type routing",
             "no_confidence_abstention": "minus confidence-based abstention (A1/A2/A3 off; A4 and A6 retained)"}
GRAPH_CONFIGS = ("proposed", "full", *ABLATIONS)
A6 = "A6_FALSE_PREMISE"


# --------------------------------------------------------------------------- per question
def question_row(q: dict, t: dict) -> dict:
    """The mechanically gradeable facts of one trace. None = not applicable to this system or question."""
    r, cfg = t["result"], t["config"]
    expected = q["expected_behaviour"]
    key = q.get("answer_key") or {}
    signals = cfg != "llm_only"                      # LLM-only emits no abstention / premise / partial signal
    is_graph = cfg in GRAPH_CONFIGS
    should_decline = expected.startswith("abstain")
    should_reject = expected.startswith("reject")
    abstained = (r["outcome"] == "abstained") if signals else None
    rejected = bool(r["premise_rejected"]) if signals else None
    answerable = not (should_decline or should_reject)
    route = r.get("route")
    return {
        "qid": q["id"], "type": q["type"], "expected_behaviour": expected, "outcome": r["outcome"],
        "answerable": answerable, "should_decline": should_decline, "should_reject": should_reject,
        "abstained": abstained, "rejected": rejected,
        # abstention in the Types 6/7 sense: declining, or rejecting a premise
        "withheld": (abstained or rejected) if signals else None,
        "code": r.get("abstain_code") if is_graph else None,
        "expected_code": key.get("abstain_code"),
        "code_correct": (r.get("abstain_code") == key.get("abstain_code")) if is_graph and abstained else None,
        "fidelity": numerical_fidelity(q, r["answer"]),
        "tools_correct": (sorted(route["capabilities"]) == sorted(q["requires_tools"])) if route else None,
        "completed_full": (r["outcome"] == "answered") if signals and answerable else None,
        "completed_any": (r["outcome"] in ("answered", "partial")) if signals and answerable else None,
        "calls": t["totals"]["logical_calls"], "api_attempts": t["totals"]["api_attempts"],
        "tokens_in": t["totals"]["tokens_in"], "tokens_out": t["totals"]["tokens_out"],
        "seconds": t["elapsed_s"], "cache_hits": t["totals"]["cache_hits"],
        "retried_calls": sum(c["api_attempts"] > 1 for c in t["calls"]),
        "confidence": (r.get("confidence") or {}).get("score"),
        "components": (r.get("confidence") or {}).get("components", {}),
        "weights_used": (r.get("confidence") or {}).get("weights_used", {}),
    }


def ratio(values) -> Optional[list[int]]:
    v = [x for x in values if x is not None]
    return [int(sum(v)), len(v)] if v else None


def metrics(rows: list[dict]) -> dict:
    """Aggregate. Ratios stay [numerator, denominator] so that n is always visible."""
    signalled = [r for r in rows if r["withheld"] is not None]
    in67 = [r for r in signalled if r["type"] in (6, 7)]
    # precision needs the negatives: every question; out-of-domain items are excluded from the Types-6/7 scope
    scope67 = [r for r in signalled if r["type"] in (6, 7) or r["answerable"]]
    coded = [r for r in rows if r["code_correct"] is not None]
    secs = sorted(r["seconds"] for r in rows)
    out = {
        "n": len(rows),
        **{o: sum(r["outcome"] == o for r in rows) for o in ("answered", "partial", "abstained")},
        "numerical_fidelity": ratio(r["fidelity"] for r in rows),
        "abstention_precision_types67": ratio((r["type"] in (6, 7)) for r in scope67 if r["withheld"]),
        "abstention_recall_types67": ratio(r["withheld"] for r in in67),
        "abstention_precision_all": ratio((not r["answerable"]) for r in signalled if r["withheld"]),
        "abstention_recall_all": ratio(r["withheld"] for r in signalled if not r["answerable"]),
        "wrongly_withheld": ratio(r["withheld"] for r in signalled if r["answerable"]),
        "reason_code_accuracy": ratio(r["code_correct"] for r in rows),
        "right_decision_right_code": ratio(r["code_correct"] for r in coded if not r["answerable"]),
        "false_premise_rejection": ratio(r["rejected"] for r in rows if r["type"] == 7),
        "tool_selection": ratio(r["tools_correct"] for r in rows),
        "completed_full": ratio(r["completed_full"] for r in rows),
        "completed_with_partials": ratio(r["completed_any"] for r in rows),
    }
    if rows:
        out.update(calls_per_q=float(np.mean([r["calls"] for r in rows])),
                   tokens_in_per_q=float(np.mean([r["tokens_in"] for r in rows])),
                   tokens_out_per_q=float(np.mean([r["tokens_out"] for r in rows])),
                   latency_p50=float(np.quantile(secs, 0.5)), latency_p95=float(np.quantile(secs, 0.95)),
                   retried_calls=sum(r["retried_calls"] for r in rows), cache_hits=sum(r["cache_hits"] for r in rows))
    return out


LABELS = (
    ("n", "n"), ("answered", "answered"), ("partial", "partial"), ("abstained", "abstained"),
    ("numerical_fidelity", "numerical fidelity (Types 3/4/5)"),
    ("abstention_precision_types67", "abstention precision, Types 6/7"),
    ("abstention_recall_types67", "abstention recall, Types 6/7"),
    ("abstention_precision_all", "abstention precision, including out-of-domain"),
    ("abstention_recall_all", "abstention recall, including out-of-domain"),
    ("wrongly_withheld", "withheld although answerable"),
    ("reason_code_accuracy", "reason code correct, over every abstention"),
    ("right_decision_right_code", "reason code correct, where withholding was right"),
    ("false_premise_rejection", "false-premise rejection (Type 7)"),
    ("tool_selection", "tool selection vs requires_tools"),
    ("completed_full", "task completion, answered"),
    ("completed_with_partials", "task completion, including partials"),
    ("calls_per_q", "calls per question"), ("tokens_in_per_q", "input tokens per question"),
    ("tokens_out_per_q", "output tokens per question"),
    ("latency_p50", "latency p50 s (secondary, free tier)"), ("latency_p95", "latency p95 s (secondary, free tier)"),
    ("retried_calls", "calls that needed a retry"), ("cache_hits", "cache hits"))


def fmt(v) -> str:
    if v is None:
        return "N/A"
    if isinstance(v, list):
        return f"{v[0]}/{v[1]}"
    return f"{v:.2f}" if isinstance(v, float) else str(v)


def table(groups: dict[str, dict]) -> list[str]:
    names = list(groups)
    return ["| metric | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)] + [
        f"| {label} | " + " | ".join(fmt(groups[n].get(key)) for n in names) + " |" for key, label in LABELS]


# --------------------------------------------------------------------------- claim-type routing
def routing_ablation(full: dict[str, dict], uniform: dict[str, dict]) -> dict:
    """Both configurations verify the SAME first draft, so their verdicts pair claim by claim."""
    pairs, skipped = [], []
    for qid, ft in full.items():
        a = ((ft["result"].get("graph") or {}).get("answer") or {}).get("attempts") or []
        b = ((uniform[qid]["result"].get("graph") or {}).get("answer") or {}).get("attempts") or []
        if not a or not b:
            continue
        ca, cb = a[0]["claims"], b[0]["claims"]
        if [c["text"] for c in ca] != [c["text"] for c in cb]:
            skipped.append(qid)
            continue
        for c, va, vb in zip(ca, a[0]["verdicts"], b[0]["verdicts"]):
            if c["type"] != "META":
                pairs.append({"qid": qid, "claim_type": c["type"], "typed": va["verdict"], "uniform": vb["verdict"],
                              "text": c["text"]})
    by: dict = {}
    for p in pairs:
        d = by.setdefault(p["claim_type"], {"n": 0, "typed_supported": 0, "uniform_supported": 0,
                                            "only_typed_accepts": 0, "only_uniform_accepts": 0})
        ta, ua = p["typed"] == "SUPPORTED", p["uniform"] == "SUPPORTED"
        d["n"] += 1
        d["typed_supported"] += ta
        d["uniform_supported"] += ua
        d["only_typed_accepts"] += ta and not ua
        d["only_uniform_accepts"] += ua and not ta
    return {"pairs": pairs, "by_claim_type": by, "drafts_not_paired": skipped}


# --------------------------------------------------------------------------- A6
def sweep(items: list[dict]) -> list[dict]:
    """``items``: {"positive": bool, "checks": [{contradiction, entailment}]}. Same rule as src.premise."""
    out = []
    for t in np.linspace(0, 1, 101):
        tp = fp = fn = tn = 0
        for it in items:
            hit = any(c["contradiction"] >= t - 1e-12 and c["contradiction"] > c["entailment"] for c in it["checks"])
            tp += hit and it["positive"]
            fp += hit and not it["positive"]
            fn += (not hit) and it["positive"]
            tn += (not hit) and not it["positive"]
        out.append({"threshold": round(float(t), 2), "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
                    "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None})
    return out


def decomposition(phase5: dict, frozen: list[dict]) -> list[dict]:
    """Delivered false-premise rejections on dev Type 7 at three stages, one criterion: rejection delivered with
    at least one verified sentence (the baseline answers with the premise flag; later stages return A6)."""
    def baseline_ok(r: dict) -> bool:
        a = r["answer"]
        return (r["status"] == "answered" and bool(a["premise_contradicted"])
                and any(s.get("verdict") == "SUPPORTED" for s in a["final_sentences"]))

    stages = [("frozen Phase 4 baseline (prompt only)", {r["id"] for r in frozen if r["type"] == 7 and baseline_ok(r)}),
              ("+ verifier sentence-splitting fix",
               {r["id"] for r in phase5["ablation_detector_off"] if r["abstain_code"] == A6}),
              ("+ A6 detector", {r["id"] for r in phase5["policy"] if r["type"] == 7 and r["abstain_code"] == A6})]
    n = sum(g["type"] == 7 for g in phase5["gates"])
    out, prev = [], None
    for name, got in stages:
        out.append({"stage": name, "rejected": len(got), "n": n, "ids": sorted(got),
                    "gained": sorted(got - prev) if prev is not None else [],
                    "lost": sorted(prev - got) if prev is not None else []})
        prev = got
    return out


# --------------------------------------------------------------------------- calibration
def mechanical_label(r: dict) -> Optional[int]:
    """1 / 0 where a machine can decide, else None."""
    if not r["answerable"]:
        return int(bool(r["rejected"])) if r["should_reject"] else int(bool(r["abstained"]))
    if r["abstained"]:
        return 0
    return None if r["fidelity"] is None else int(r["fidelity"])


def hand_labels() -> dict[str, int]:
    if not (EVAL / "hand_grading_scores.json").exists():
        raise SystemExit("REFUSED: the grading sheet is not scored yet")
    key = json.loads((EVAL / "hand_grading_KEY_do_not_open_until_graded.json").read_text(encoding="utf-8"))
    with (EVAL / "hand_grading.csv").open(encoding="utf-8-sig", newline="") as fh:
        return {r["qid"]: int(r["correct_behaviour"].strip().upper() == "Y") for r in csv.DictReader(fh)
                if key[r["row_id"]] == "proposed"}


def calibrate(rows: list[dict], name: str, title: str, out: Path, labels: dict[str, Optional[int]]) -> dict:
    scored = [r for r in rows if r["confidence"] is not None]
    answers = [r for r in scored if r["outcome"] in ("answered", "partial")]
    res: dict = {"title": title, "spread_all": C.spread([r["confidence"] for r in scored]),
                 "spread_answers_only": C.spread([r["confidence"] for r in answers]),
                 "low_variance_weight": [float(sum(v for k, v in r["weights_used"].items()
                                                   if k in ("source_quality", "tool_success"))) for r in scored],
                 "figures": [], "series": {}}
    res["figures"].append(C.plot_distribution([r["confidence"] for r in scored], f"Confidence, {title}",
                                              out / f"confidence_distribution_{name}.png").name)
    for scope, sel in (("all", scored), ("answers", answers)):
        lab = [{**r, "correct": labels[r["qid"]]} for r in sel if labels.get(r["qid"]) is not None]
        pairs = [(r["confidence"], r["correct"]) for r in lab]
        res["series"][scope] = {"n": len(pairs), "n_correct": sum(y for _, y in pairs), "ece": C.ece(pairs),
                                "reliability": C.reliability(pairs), "risk_coverage": C.risk_coverage(pairs),
                                "components": C.component_association(lab)}
        if pairs:
            what = f"{title}, {'answers and abstentions' if scope == 'all' else 'answers only'}"
            res["figures"] += [C.plot_reliability(pairs, what, out / f"reliability_{name}_{scope}.png").name,
                               C.plot_risk_coverage(pairs, what, out / f"risk_coverage_{name}_{scope}.png").name]
    return res


def calibration_md(cal: dict, label_source: str) -> list[str]:
    L = ["# Calibration", "", f"Correctness labels: {label_source}.", "", "## Spread of the score (read this first)", "",
         "| population | n | min | q1 | median | q3 | max | sd | High | Medium | Low | compressed |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for c in cal.values():
        for key, scope in (("spread_all", "all"), ("spread_answers_only", "answers only")):
            s = c[key]
            if s["n"]:
                L.append(f"| {c['title']}, {scope} | {s['n']} | " + " | ".join(
                    f"{s[k]:.2f}" for k in ("min", "q1", "median", "q3", "max", "sd", "share_high", "share_medium",
                                            "share_low")) + f" | {'**YES**: ' + '; '.join(s['why']) if s['compressed'] else 'no'} |")
    L.append("")
    if any(c[k]["compressed"] for c in cal.values() for k in ("spread_all", "spread_answers_only")):
        L += ["**The distribution is compressed where marked YES. A score with no variance predicts nothing, and "
              "the calibration figures for those populations are degenerate.**", ""]
    L += ["## Structural cause (a limitation; the weights were not changed)", "",
          "`source_quality` (0.10) hardly varies, because 1,621 of 1,654 chunks are tier 1, and `tool_success` (0.05) "
          "is almost always 1. Weights are renormalised over the components that apply, so their combined share is "
          "0.15 only when all seven apply: 0.125 for a document-only answer, 0.083 for a prediction-only answer, "
          "0.111 for a data-only answer. Observed share per question:", ""]
    for c in cal.values():
        w = c["low_variance_weight"]
        if w:
            L.append(f"- {c['title']}: mean {np.mean(w):.3f}, range {min(w):.3f}-{max(w):.3f}")
    L += ["", "Re-weighting on held-out data is future work. For an abstention the score mostly measures retrieval, "
          "not whether abstaining was right, so 'answers only' is the meaningful series.", ""]
    for c in cal.values():
        for scope, s in c["series"].items():
            L += [f"## {c['title']}, {scope}", "", f"n = {s['n']}, correct = {s['n_correct']}, "
                  f"ECE = {'N/A' if s['ece'] is None else format(s['ece'], '.3f')}", "",
                  "| component | n | mean | varies | r with correctness |", "|---|---:|---:|---|---:|"]
            L += [f"| {x['component']} | {x['n']} | {fmt(x['mean'])} | {'yes' if x['varies'] else 'no'} | "
                  f"{fmt(x['r_with_correct'])} |" for x in s["components"]]
            L.append("")
        L += [f"![{f}]({f})" for f in c["figures"]] + [""]
    return L


# --------------------------------------------------------------------------- main
def load() -> tuple[dict, dict]:
    bench = {q["id"]: q for q in json.loads(BENCH.read_text(encoding="utf-8"))["questions"]}
    T: dict = collections.defaultdict(dict)
    for p in sorted((EVAL / "traces").glob("*/*/*.json")):
        t = json.loads(p.read_text(encoding="utf-8"))
        T[t["config"]][t["qid"]] = t
    if sum(len(v) for v in T.values()) != 234:
        raise SystemExit("expected 234 traces")
    for d in T.values():
        for qid, t in d.items():
            if numerical_fidelity(bench[qid], t["result"]["answer"]) != t["numerical_fidelity"]:
                raise SystemExit("a trace's stored fidelity differs from the scorer: the run and code diverge")
    return bench, T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-hand-labels", action="store_true")
    a = ap.parse_args()
    SEALED.mkdir(parents=True, exist_ok=True)
    bench, T = load()
    rows = {c: [question_row(bench[qid], t) for qid, t in d.items()] for c, d in T.items()}
    files: dict[str, list[str]] = {}

    if a.with_hand_labels:
        cal = {"test": calibrate(rows["proposed"], "test_hand", "proposed, test (n = 18)", SEALED, hand_labels())}
        files["calibration_hand.md"] = calibration_md(cal, "hand grades (correct behaviour), test split")
        (SEALED / "calibration_hand.json").write_text(json.dumps(cal, indent=1), encoding="utf-8")
    else:
        out: dict = {"systems": {s: metrics(rows[s]) for s in SYSTEMS}}
        out["systems_by_type"] = {s: {t: metrics([r for r in rows[s] if r["type"] == t]) for t in range(1, 8)}
                                  for s in SYSTEMS}
        names = ("full", *ABLATIONS)
        out["ablations_n30"] = {c: metrics(rows[c]) for c in names}
        out["ablations_n30_by_type"] = {c: {t: metrics([r for r in rows[c] if r["type"] == t]) for t in range(1, 8)}
                                        for c in names}
        ref = {r["qid"]: r for r in rows["full"]}
        changed = {c: [{"qid": r["qid"], "full": ref[r["qid"]]["outcome"], "ablated": r["outcome"],
                        "full_code": ref[r["qid"]]["code"], "ablated_code": r["code"],
                        "full_fidelity": ref[r["qid"]]["fidelity"], "ablated_fidelity": r["fidelity"]}
                       for r in rows[c]
                       if (r["outcome"], r["code"], r["fidelity"]) != tuple(ref[r["qid"]][k]
                                                                            for k in ("outcome", "code", "fidelity"))]
                   for c in ABLATIONS}
        out["ablation_changes"] = changed

        # ---- A1
        L = ["# Mechanical metrics: three systems, test split (n = 18)", "", *table(out["systems"]), "",
             "Tool selection: **this test-split figure is the headline.** The 72/72 figure from Phase 6 was tuned on "
             "dev and is not a generalisation estimate.", "",
             "LLM-only emits no abstention, code, rejection or partial signal, so those rows are N/A, and its "
             "'answered' count holds by construction. RAG + LLM emits flags but no reason codes.", "",
             "Latency is secondary and free-tier: it includes pacing between calls, cache hits and the back-off of "
             "calls that succeeded on a retry. The five questions that failed on a 503 were re-run; their failed "
             "attempts are saved as errors and are not in these timings.", "", "## By question type"]
        for t in range(1, 8):
            L += ["", f"### Type {t}", "", *table({s: out["systems_by_type"][s][t] for s in SYSTEMS})]
        L += ["", "## Per question", "",
              "| system | qid | outcome | fidelity | code | expected code | code right | rejected | tools right |",
              "|---|---|---|---|---|---|---|---|---|"]
        for s in SYSTEMS:
            L += [f"| {s} | {r['qid']} | {r['outcome']} | " + " | ".join(
                fmt(r[k]) for k in ("fidelity", "code", "expected_code", "code_correct", "rejected", "tools_correct"))
                + " |" for r in rows[s]]
        files["mechanical_metrics.md"] = L

        # ---- A2
        L = ["# Ablations (fixed dev subset, n = 30)", "",
             "Every figure here has n = 30 questions, from the dev split the router and verifier were tuned on "
             "(tool selection included). Read the differences, not the levels.", "",
             *table({("full system" if c == "full" else ABLATIONS[c]): out["ablations_n30"][c] for c in names})]
        for c, label in ABLATIONS.items():
            L += ["", f"## {label} (n = 30): questions that changed", ""]
            if changed[c]:
                L += ["| qid | full | ablated | full code | ablated code | full fidelity | ablated fidelity |",
                      "|---|---|---|---|---|---|---|"]
                L += ["| " + " | ".join(fmt(x[k]) for k in ("qid", "full", "ablated", "full_code", "ablated_code",
                                                            "full_fidelity", "ablated_fidelity")) + " |"
                      for x in changed[c]]
            else:
                L.append("No outcome, reason code or fidelity changed.")
        L += ["", "## By question type (n = 30 in total)"]
        for t in range(1, 8):
            L += ["", f"### Type {t}", "",
                  *table({("full system" if c == "full" else ABLATIONS[c]): out["ablations_n30_by_type"][c][t]
                          for c in names})]
        files["ablations_n30.md"] = L

        ra = routing_ablation(T["full"], T["no_claim_type_routing"])
        out["claim_type_routing"] = ra
        f, u = out["ablations_n30"]["full"], out["ablations_n30"]["no_claim_type_routing"]
        L = ["# Claim-type routing: the central contribution (n = 30)", "",
             "## What this ablation isolates", "",
             "Retrieval, tools, prompts and policy are identical; only verification differs. The full system sends "
             "numbers from model and data evidence to exact match or re-execution, document numbers to exact match "
             "plus NLI plus a number-swap probe, and other claims to NLI (Tier 1-2 only for procedural claims). "
             "The ablation sends every claim to one NLI verifier over every evidence item.", "",
             "Both check the same first draft, so their verdicts pair claim by claim. Later drafts differ, because "
             "a rejection changes the retry.", "", "## Question level (n = 30)", "",
             "| metric | claim-type routing | one verifier |", "|---|---:|---:|"]
        L += [f"| {label} | {fmt(f.get(k))} | {fmt(u.get(k))} |" for k, label in LABELS[:16]]
        L += ["", f"{len(changed['no_claim_type_routing'])} of 30 questions change outcome, code or fidelity.", "",
              "## Claim level, identical first drafts (n = 30 questions)", "",
              "| claim type | claims | typed accepts | one verifier accepts | only typed accepts | only one verifier accepts |",
              "|---|---:|---:|---:|---:|---:|"]
        L += [f"| {t} | {d['n']} | {d['typed_supported']} | {d['uniform_supported']} | {d['only_typed_accepts']} | "
              f"{d['only_uniform_accepts']} |" for t, d in sorted(ra["by_claim_type"].items())]
        L += ["", "## Claims on which the two disagree", "", "| qid | type | typed | one verifier | claim |",
              "|---|---|---|---|---|"]
        L += [f"| {p['qid']} | {p['claim_type']} | {p['typed']} | {p['uniform']} | "
              f"{p['text'].replace('|', '/').replace(chr(10), ' ')} |"
              for p in ra["pairs"] if (p["typed"] == "SUPPORTED") != (p["uniform"] == "SUPPORTED")]
        L += ["", "## How far this evidence reaches", "",
              "* A disagreement shows that routing changes decisions, not which verifier is right: these claims "
              "carry no truth labels.",
              "* Numerical fidelity is the part with ground truth. A claim that only the single verifier accepts "
              "has passed without the exact-match or re-execution check.",
              "* The drafts are mostly verbatim, so they seldom test specificity. The 35 negative controls in the "
              "methodology do, and they show subject binding is the weakest point of the typed verifier too.",
              "* n = 30 dev questions, and the typed verifier was developed on dev."]
        files["claim_type_routing_n30.md"] = L

        # ---- A3
        p5 = json.loads((RESULTS / "phase5_dev.json").read_text(encoding="utf-8"))
        stored = {g["id"]: g["premise"] for g in p5["gates"]}
        for qid, t in T["full"].items():                 # the stored dev record must equal what the run computed
            pr = ((t["result"].get("graph") or {}).get("answer") or {}).get("premise")
            if pr and [round(c["contradiction"], 3) for c in pr["checks"]] != [
                    round(c["contradiction"], 3) for c in stored[qid]["checks"]]:
                raise SystemExit("stored dev premise record differs from the Phase 7 traces")
        dev_items = [{"id": g["id"], "positive": g["type"] == 7, "checks": g["premise"]["checks"]} for g in p5["gates"]]
        checkable = [i for i in dev_items if i["positive"] or i["checks"]]
        test_items = []
        for qid, t in T["proposed"].items():
            pr = ((t["result"].get("graph") or {}).get("answer") or {}).get("premise") or {}
            test_items.append({"id": qid, "positive": bench[qid]["type"] == 7, "checks": pr.get("checks", [])})
        op = CFG.A6_CONTRADICTION_THRESHOLD
        sw = {"dev, all 72": sweep(dev_items), "dev, checkable only": sweep(checkable), "test, n = 18": sweep(test_items)}
        out["a6_sweep"] = sw
        n_neg = sum(not i["positive"] for i in checkable)
        figs = [C.plot_sweep(sw["dev, checkable only"], op,
                             f"A6 sweep, dev: 10 false premises, {n_neg} checkable sound ones", SEALED / "a6_sweep_dev.png").name,
                C.plot_sweep(sw["test, n = 18"], op, "A6 sweep, test: 2 false premises", SEALED / "a6_sweep_test.png").name]
        L = ["# A6 false-premise threshold sweep", "",
             f"The operating point is {op:g}, deliberately below the verifier's {CFG.VERIFY_CONTRADICTION_THRESHOLD:g}: "
             "missing a false premise means explaining a phenomenon that does not exist, while flagging a sound "
             "premise costs a clarifying rejection.", "",
             f"**Specificity rests on {n_neg} checkable questions, not 62**: the other dev questions state no "
             "presupposition the detector can test, so they cannot be false positives.", ""]
        for name, pts in sw.items():
            L += [f"## {name}", "", "| threshold | TP | FP | FN | TN | precision | recall |",
                  "|---:|---:|---:|---:|---:|---:|---:|"]
            for p in pts:
                if round(p["threshold"] * 100) % 5 == 0:
                    mark = " **(operating)**" if abs(p["threshold"] - op) < 1e-9 else ""
                    L.append(f"| {p['threshold']:.2f}{mark} | {p['tp']} | {p['fp']} | {p['fn']} | {p['tn']} | "
                             f"{fmt(p['precision'])} | {fmt(p['recall'])} |")
            L.append("")
        frozen = json.loads((RESULTS / "ablation_baselines" / "phase4_prompt_only_dev_t6_t7.json").read_text(encoding="utf-8"))
        out["a6_decomposition"] = decomposition(p5, frozen["rows"])
        L += ["## Prompt-only versus detector, decomposed (dev Type 7, n = 10, Phase 5 code)", "",
              "| stage | rejected with verified evidence | net | gained | lost |", "|---|---:|---:|---|---|"]
        prev = None
        for s in out["a6_decomposition"]:
            net = "" if prev is None else f"{s['rejected'] - prev:+d}"
            L.append(f"| {s['stage']} | {s['rejected']}/{s['n']} | {net} | {', '.join(s['gained'])} | {', '.join(s['lost'])} |")
            prev = s["rejected"]
        L += ["", "Two separate steps, each +1 net, not one jump from 5 to 7. The first is net: see its gained and "
              "lost questions. These are Phase 5 figures; the verifier changed again afterwards.", "",
              *[f"![{f}]({f})" for f in figs]]
        files["a6_threshold_sweep.md"] = L

        # ---- A5
        lab = lambda rs: {r["qid"]: mechanical_label(r) for r in rs}
        cal = {"test": calibrate(rows["proposed"], "test", "proposed, test (n = 18)", SEALED, lab(rows["proposed"])),
               "dev": calibrate(rows["full"], "dev", "full system, dev (n = 30)", SEALED, lab(rows["full"]))}
        out["calibration_mechanical"] = cal
        files["calibration_mechanical.md"] = calibration_md(
            cal, "PARTIAL: numerical fidelity and abstention / rejection correctness only; answers that need hand "
                 "grading are unlabelled")
        out["per_question"] = rows
        (SEALED / "analysis.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
        files["disclosures.md"] = [METHODOLOGY.read_text(encoding="utf-8")]

    for name, lines in files.items():
        (SEALED / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote (sealed, values not shown):", ", ".join(sorted(p.name for p in SEALED.iterdir())))


if __name__ == "__main__":
    main()
