"""Phase 6 evaluation on the DEV split (Checkpoint F). Never touches held-out test questions.

Every dev question runs through the LangGraph (LLM router -> capabilities -> precheck -> synthesis ->
verification -> decision). Reports: routing vs ``requires_tools`` (tool-selection accuracy), argument
extraction vs the answer key, retry and abstention frequencies, API calls / tokens per question, and one
end-to-end trace per question type.

Budget: checked PER QUESTION (worst case: 1 router + 2 synthesis calls, each with retries) — a run that
would exceed today's quota stops cleanly and writes what it has. Re-runs resume from the LLM cache.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import warnings

import _bootstrap  # noqa: F401

warnings.filterwarnings("ignore")

from src.agents.graph import run  # noqa: E402
from src.answer import Policy  # noqa: E402
from src.config import CFG, PROJECT_ROOT  # noqa: E402
from src.llm_budget import BudgetExceeded, preflight, run_context  # noqa: E402

BENCH = PROJECT_ROOT / "data" / "benchmark" / "benchmark.json"
OUT_JSON = PROJECT_ROOT / "artifacts" / "results" / "phase6_dev.json"
OUT_MD = PROJECT_ROOT / "artifacts" / "phase6_report.md"
RUN_ID = "phase6_dev"


def calls_by_question(since: str = "") -> dict:
    """New API calls of THIS run (log entries tagged RUN_ID with a timestamp >= ``since``)."""
    out: dict = collections.defaultdict(lambda: {"router": 0, "synthesis": 0, "tokens_in": 0, "tokens_out": 0})
    if not CFG.LLM_CALL_LOG.exists():
        return out
    for line in CFG.LLM_CALL_LOG.read_text(encoding="utf-8").splitlines():
        x = json.loads(line)
        if x.get("run_id") != RUN_ID or x.get("cached") or x.get("ts", "") < since:
            continue
        o = out[x.get("question_id")]
        o[x.get("purpose", "other")] = o.get(x.get("purpose", "other"), 0) + int(x.get("api_attempts") or 1)
        o["tokens_in"] += x.get("tokens_in") or 0
        o["tokens_out"] += x.get("tokens_out") or 0
    return out


def args_match(key: dict | None, got: dict | None) -> bool | None:
    if key is None:
        return None if got is None else False
    if got is None or key.get("tool", key.get("op")) != got.get("tool", got.get("op")):
        return False
    ka, ga = key.get("args", key), got.get("args", got)
    for k, v in ka.items():
        if k in ("tool", "rows", "where"):
            continue
        g = ga.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if g is None or abs(float(g) - float(v)) > 1e-9:
                return False
        elif str(v).strip()[:16] != str(g or "").strip()[:16]:
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--report-only", action="store_true", help="rebuild the report from the saved JSON")
    ap.add_argument("--since", default="", help="with --report-only: count API calls logged at/after this UTC ISO time")
    a = ap.parse_args()
    if a.report_only:
        saved = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        since = a.since or saved.get("started", "")
        calls = calls_by_question(since)
        for row in saved["rows"]:
            row["api"] = dict(calls.get(row["id"], {"router": 0, "synthesis": 0, "tokens_in": 0, "tokens_out": 0}))
        saved["started"] = since
        OUT_JSON.write_text(json.dumps(saved, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
        write_report(saved["rows"], saved.get("stopped"))
        print("rebuilt", OUT_MD)
        return
    from datetime import datetime, timezone
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    bench = json.loads(BENCH.read_text(encoding="utf-8"))
    dev = [q for q in bench["questions"] if q["split"] == "dev" and (not a.ids or q["id"] in a.ids)]
    rows, stopped = [], None
    per_q_worst = (1 + 2) * (1 + CFG.LLM_RETRIES)
    for q in dev:
        try:
            preflight(per_q_worst, what=f"graph run of {q['id']}")
        except BudgetExceeded as exc:
            stopped = str(exc)
            print("STOPPED:", exc)
            break
        with run_context(RUN_ID, q["id"]):
            out = run(q["question"], Policy())
        r, ans = out["routing"], out["answer"]
        k = q.get("answer_key") or {}
        rows.append({"id": q["id"], "type": q["type"], "expected_behaviour": q["expected_behaviour"],
                     "requires_tools": sorted(q["requires_tools"]), "route": r["route"],
                     "capabilities": sorted(r["capabilities"]), "rationale": r["rationale"],
                     "route_correct": sorted(r["capabilities"]) == sorted(q["requires_tools"]),
                     "tool_args_correct": args_match(k.get("tool_call"), r["tool_call"]) if "PREDICTION" in q["requires_tools"] else None,
                     "query_args_correct": args_match(k.get("data_query"), r["data_query"]) if "DATA_QUERY" in q["requires_tools"] else None,
                     "grounding_errors": r["grounding_errors"], "router_error": r["error"],
                     "status": ans["status"], "abstain_code": ans["abstain_code"],
                     "abstain_route": (ans["abstention"] or {}).get("route"), "retries": out["retries"],
                     "tool_errors": out["tool_errors"], "confidence": ans["confidence"], "text": ans["text"],
                     "trace": out["trace"], "total_s": out["total_s"], "answer": ans, "routing": r})
        print(f"{q['id']}: route={r['route']} ({'ok' if rows[-1]['route_correct'] else 'WRONG vs ' + '+'.join(q['requires_tools'])}) "
              f"-> {ans['status']} {ans['abstain_code'] or ''} retries={out['retries']} conf={ans['confidence']['score']:.2f} "
              f"{out['total_s']:.1f}s")
    calls = calls_by_question(started)
    for row in rows:
        row["api"] = dict(calls.get(row["id"], {"router": 0, "synthesis": 0, "tokens_in": 0, "tokens_out": 0}))
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"llm_model": CFG.LLM_MODEL, "started": started, "stopped": stopped, "rows": rows}, indent=1,
                                   ensure_ascii=False, default=str), encoding="utf-8")
    write_report(rows, stopped)
    print("wrote", OUT_JSON, OUT_MD)


def _rate(n, d):
    return f"{n}/{d} ({100 * n / d:.0f} %)" if d else "n/a"


def write_report(rows, stopped) -> None:
    by_t = collections.defaultdict(list)
    for r in rows:
        by_t[r["type"]].append(r)
    L = ["# Phase 6 — LangGraph orchestration (dev split)", "",
         f"LLM `{CFG.LLM_MODEL}` (router + synthesis); n = {len(rows)} dev questions" + (f" — STOPPED EARLY: {stopped}" if stopped else ""), "",
         "## Tool selection (router vs `requires_tools`, exact set match)", "",
         f"**Overall: {_rate(sum(r['route_correct'] for r in rows), len(rows))}**", "",
         "| type | n | correct | routes chosen |", "|---|---|---|---|"]
    for t in sorted(by_t):
        rs = by_t[t]
        L.append(f"| {t} | {len(rs)} | {_rate(sum(r['route_correct'] for r in rs), len(rs))} | "
                 f"{dict(collections.Counter(r['route'] for r in rs))} |")
    L += ["", "Per capability (precision / recall over questions):", ""]
    for cap in ("PREDICTION", "RAG", "DATA_QUERY"):
        tp = sum(cap in r["capabilities"] and cap in r["requires_tools"] for r in rows)
        fp = sum(cap in r["capabilities"] and cap not in r["requires_tools"] for r in rows)
        fn = sum(cap not in r["capabilities"] and cap in r["requires_tools"] for r in rows)
        L.append(f"- {cap}: precision {_rate(tp, tp + fp)}, recall {_rate(tp, tp + fn)}")
    ta = [r for r in rows if r["tool_args_correct"] is not None]
    qa = [r for r in rows if r["query_args_correct"] is not None]
    L += ["", f"Argument extraction vs the answer key: prediction calls {_rate(sum(bool(r['tool_args_correct']) for r in ta), len(ta))}; "
              f"data queries {_rate(sum(bool(r['query_args_correct']) for r in qa), len(qa))}; "
              f"grounding rejections {sum(bool(r['grounding_errors']) for r in rows)}", "",
          "Misroutes and argument errors:", ""]
    for r in rows:
        if not r["route_correct"] or r["tool_args_correct"] is False or r["query_args_correct"] is False:
            L.append(f"- {r['id']}: route {r['route']} (expected {'+'.join(r['requires_tools'])}); "
                     f"args ok: {r['tool_args_correct'] if r['tool_args_correct'] is not None else r['query_args_correct']}; "
                     f"grounding {r['grounding_errors']}; rationale: {r['rationale'][:160]}")
    L += ["", "## Retry and abstention frequencies", "",
          f"- retried: {_rate(sum(r['retries'] > 0 for r in rows), len(rows))}",
          f"- abstained: {_rate(sum(r['status'] == 'abstained' for r in rows), len(rows))}; errors: "
          f"{sum(r['status'] == 'error' for r in rows)}", "",
          "| type | expected | answered | abstention codes (route) |", "|---|---|---|---|"]
    for t in sorted(by_t):
        rs = by_t[t]
        codes = collections.Counter(f"{r['abstain_code']} ({r['abstain_route']})" for r in rs if r["status"] == "abstained")
        L.append(f"| {t} | {rs[0]['expected_behaviour']} | {sum(r['status'] == 'answered' for r in rs)}/{len(rs)} | {dict(codes)} |")
    api = [r["api"] for r in rows]
    n = max(1, len(rows))
    L += ["", "## Cost per question (new API calls; cache hits are free)", "",
          f"- router calls {sum(a['router'] for a in api) / n:.2f}, synthesis calls {sum(a['synthesis'] for a in api) / n:.2f}, "
          f"input tokens {sum(a['tokens_in'] for a in api) / n:.0f}, output tokens {sum(a['tokens_out'] for a in api) / n:.0f} "
          f"(totals: {sum(a['router'] + a['synthesis'] for a in api)} calls)", "",
          "## One end-to-end trace per type", ""]
    for t in sorted(by_t):
        r = by_t[t][0]
        L += [f"### {r['id']} (type {t})", "", f"- route **{r['route']}** — {r['rationale']}",
              f"- outcome: {r['status']} {r['abstain_code'] or ''}; confidence {r['confidence']['score']:.2f} {r['confidence']['bucket']}",
              "- trace: " + " → ".join(f"{s['node']} ({s['latency_s']:.2f}s)" for s in r["trace"]),
              f"- answer: {r['text'][:400] or (r['answer']['abstain_reason'] or '')[:400]}", ""]
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
