"""Evaluate the Copilot's data agent on data/eval_agent/items.jsonl.

    python -m gridmind_rag.eval_agent            # real evaluation (needs a key; refuses to run without one)
    python -m gridmind_rag.eval_agent --mock     # NO language model: tests the tools, routing rules, rule planner,
                                                 # template answers and verifier only. NOT a real evaluation.
    python -m gridmind_rag.eval_agent --limit 10

Reports, each with n and a Wilson 95 % interval: route accuracy, tool-selection accuracy, argument accuracy,
answer-number accuracy against the expected facts, context accuracy (state/tier/provenance words), correct-abstain and
false-abstain rates, "not measured" accuracy, citation validity and number-verification pass rate; plus mean latency,
tokens and cost per question. Writes results.json and report.md under results/rag/agent/<time>/ (real runs, tracked)
or results/rag/mock/agent/<time>/ (mock runs, git-ignored).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from statistics import mean

from gridmind_rag.config import PROJECT_ROOT
from gridmind_rag.evaluation.agent_common import eval_settings, fact_in_answer, out_dir, wilson

ITEMS = PROJECT_ROOT / "data" / "eval_agent" / "items.jsonl"
DATA_ROUTES = ("data", "mixed")


def _args_match(expected: dict, got: dict) -> bool:
    got = dict(got)
    if "end" in expected and "end" not in got and got.get("start"):  # no end = the one day starting at start
        import pandas as pd

        got["end"] = str((pd.Timestamp(got["start"]) + pd.Timedelta(days=1)).date())
    for k, v in expected.items():
        g = got.get(k)
        if k in ("start", "end"):
            if g is None or str(g)[:10] != str(v)[:10]:
                return False
        elif g != v:
            return False
    defaults = {"resolution": "native", "mode": "replay"}
    # a non-default choice the item did not ask for is a miss
    return all(k in expected or got.get(k, d) == d for k, d in defaults.items())


def score_item(it: dict, r: dict, trace: dict) -> dict:
    data = r.get("data") or {}
    calls = [
        c
        for c in data.get("tool_calls") or []
        if c.get("outcome") == "ok" or str(c.get("outcome", "")).startswith("error")
    ]
    called = [c["tool"] for c in calls]
    answer = r.get("answer") or ""
    abstained = r.get("status") == "abstained"
    row = {
        "id": it["id"],
        "category": it["category"],
        "question": it["question"],
        "route": r.get("route"),
        "expected_route": it["expected_route"],
        "status": r.get("status"),
        "abstain_code": (r.get("abstention") or {}).get("code"),
        "tools": called,
        "tool_args": [c.get("args") for c in calls],
        "answer": answer[:3000],
        "latency_ms": (r.get("usage") or {}).get("latency_ms"),
        "tokens": (r.get("usage") or {}).get("tokens_in", 0) + (r.get("usage") or {}).get("tokens_out", 0),
        "llm_calls": (r.get("usage") or {}).get("llm_calls"),
        "plan_method": (data.get("plan") or {}).get("method"),
        "generation_method": r.get("generation_method"),
    }
    row["route_ok"] = r.get("route") == it["expected_route"]
    row["data_route_ok"] = (r.get("route") in DATA_ROUTES) == (it["expected_route"] in DATA_ROUTES)
    exp_tools = it["expected_tools"]
    if exp_tools:
        row["tools_cover"] = set(exp_tools) <= set(called)
        row["tools_exact"] = set(exp_tools) == set(called)
        got = {c["tool"]: c.get("args") or {} for c in calls}
        row["args_ok"] = (
            all(_args_match(it["expected_args"][t], got[t]) for t in exp_tools if t in got)
            if any(t in got for t in exp_tools)
            else None
        )
    facts = [f for f in it["expected_facts"]]
    row["facts"] = [
        {"path": f["path"], "value": f["value"], "found": (not abstained) and fact_in_answer(f["value"], answer)}
        for f in facts
    ]
    if it["expected_strings"]:
        low = answer.lower()
        row["strings_ok"] = (not abstained) and all(s.lower() in low for s in it["expected_strings"])
    row["abstained"] = abstained
    if it["expect_not_measured"]:
        row["not_measured_ok"] = (not abstained) and "not measured" in answer.lower()
    cites = r.get("citations") or []
    row["citations"] = [
        {"chunk_id": c["chunk_id"], "valid": bool(c.get("exists")) and c.get("supported") is not False} for c in cites
    ]
    names = set(
        re.findall(
            r"\b("
            + "|".join(
                [
                    "list_sites",
                    "get_site_status",
                    "get_forecast",
                    "get_quality_summary",
                    "compare_actual_vs_predicted",
                    "get_validation_metrics",
                ]
            )
            + r")\b",
            answer,
        )
    )
    row["tool_citations"] = [{"tool": t, "valid": t in called} for t in sorted(names)]
    ver = data.get("verification")
    if ver is not None and not abstained:
        row["numbers_verified"] = bool(ver.get("ok"))
    from gridmind_rag.tracing import cost

    row["cost_usd"] = cost(trace.get("llm_calls") or [], SETTINGS)
    return row


def summarise(rows: list[dict]) -> dict:
    def prop(key, pool=rows, want=True):
        sel = [x for x in pool if x.get(key) is not None]
        return wilson(sum(1 for x in sel if x[key] == want), len(sel))

    facts = [f for x in rows for f in x["facts"]]
    exp_ab = [x for x in rows if ITEM[x["id"]]["expected_abstain"]]
    exp_ans = [x for x in rows if not ITEM[x["id"]]["expected_abstain"]]
    cites = [c for x in rows for c in x["citations"] + x["tool_citations"]]
    costs = [x["cost_usd"] for x in rows if x["cost_usd"] is not None]
    return {
        "n_items": len(rows),
        "route_accuracy": prop("route_ok"),
        "data_vs_document_routing_accuracy": prop("data_route_ok"),
        "tool_selection_accuracy_covers": prop("tools_cover"),
        "tool_selection_accuracy_exact": prop("tools_exact"),
        "argument_accuracy": prop("args_ok"),
        "answer_number_accuracy": wilson(sum(f["found"] for f in facts), len(facts)),
        "context_accuracy": prop("strings_ok"),
        "correct_abstain_rate": wilson(sum(x["abstained"] for x in exp_ab), len(exp_ab)),
        "correct_abstain_code_rate": wilson(
            sum(x["abstain_code"] == ITEM[x["id"]]["expected_abstain_code"] for x in exp_ab), len(exp_ab)
        ),
        "false_abstain_rate": wilson(sum(x["abstained"] for x in exp_ans), len(exp_ans)),
        "not_measured_accuracy": prop("not_measured_ok"),
        "citation_validity": wilson(sum(c["valid"] for c in cites), len(cites)),
        "number_verification_pass_rate": prop("numbers_verified"),
        "mean_latency_ms": round(mean([x["latency_ms"] for x in rows if x["latency_ms"] is not None]), 1)
        if rows
        else None,
        "mean_tokens": round(mean([x["tokens"] for x in rows]), 1) if rows else None,
        "mean_llm_calls": round(mean([x["llm_calls"] or 0 for x in rows]), 2) if rows else None,
        "mean_cost_usd": round(mean(costs), 6) if costs else None,
        "cost_note": None if costs else "not computed: no price configured (GRIDMIND_PRICE_IN_PER_MTOK / _OUT_)",
    }


def _fmt(m: dict) -> str:
    if m.get("value") is None:
        return "not measured (n = 0)"
    lo, hi = m["ci95"]
    return f"{100 * m['value']:.1f} % ({m['k']}/{m['n']}; 95 % CI {100 * lo:.1f}-{100 * hi:.1f} %)"


def report(summary: dict, rows: list[dict], desc: str, mock: bool) -> str:
    head = (
        "# Copilot data-agent evaluation - MOCK, NOT A REAL EVALUATION\n\nMock mode uses no language model: the "
        "planner is the rule planner and answers are templates. These numbers test the tools, routing rules and "
        "verifier only; they say nothing about a language model's tool selection or wording.\n"
        if mock
        else "# Copilot data-agent evaluation\n"
    )
    lines = [
        head,
        f"Configuration: {desc}. Items: {summary['n_items']} (data/eval_agent/items.jsonl).\n",
        "| metric | value |",
        "|---|---|",
    ]
    for k, v in summary.items():
        if isinstance(v, dict):
            lines.append(f"| {k.replace('_', ' ')} | {_fmt(v)} |")
    lines += [
        f"| mean latency | {summary['mean_latency_ms']} ms |",
        f"| mean tokens per question | {summary['mean_tokens']} |",
        f"| mean LLM calls per question | {summary['mean_llm_calls']} |",
        "| mean cost per question | "
        + str(summary["cost_note"] if summary["mean_cost_usd"] is None else summary["mean_cost_usd"])
        + " |",
        "",
        "## Per category",
        "",
        "| category | n | route ok | abstained | facts found |",
        "|---|---|---|---|---|",
    ]
    cats = sorted({x["category"] for x in rows})
    for c in cats:
        rs = [x for x in rows if x["category"] == c]
        fs = [f for x in rs for f in x["facts"]]
        lines.append(
            f"| {c} | {len(rs)} | {sum(x['route_ok'] for x in rs)} | {sum(x['abstained'] for x in rs)} | "
            f"{sum(f['found'] for f in fs)}/{len(fs)} |"
        )
    lines += ["", "## Misses", ""]
    for x in rows:
        bad = [
            k
            for k in ("route_ok", "tools_cover", "args_ok", "strings_ok", "not_measured_ok", "numbers_verified")
            if x.get(k) is False
        ] + [f"fact {f['path']}" for f in x["facts"] if not f["found"]]
        if ITEM[x["id"]]["expected_abstain"] != x["abstained"]:
            bad.append("abstain mismatch")
        if bad:
            lines.append(f"- {x['id']} ({x['category']}): {', '.join(bad)} | route {x['route']} | tools {x['tools']}")
    return "\n".join(lines) + "\n"


SETTINGS = None
ITEM: dict = {}


def main(argv=None) -> int:
    global SETTINGS, ITEM
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    settings, desc = eval_settings(a.mock)
    if desc == "no key":
        print(
            "Real evaluation NOT run: no API key is configured (GRIDMIND_API_KEY_ENV names an unset variable and "
            "GEMINI_API_KEY is not set). Run with --mock for the tool/verifier check, which is not a real evaluation."
        )
        return 2
    SETTINGS = settings
    items = [json.loads(ln) for ln in ITEMS.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if a.limit:
        items = items[: a.limit]
    ITEM = {it["id"]: it for it in items}
    from gridmind_rag.service import RagService

    svc = RagService(settings)
    rows = []
    print(f"{desc}: {len(items)} items", flush=True)
    for it in items:
        t0 = time.perf_counter()
        r = svc.ask(it["question"], include_trace=True, save_trace=False, audit=False)
        row = score_item(it, r, r.get("trace") or {})
        rows.append(row)
        print(
            f"{it['id']} {it['category']:<14} route {str(r.get('route')):<14} {r.get('status'):<10} "
            f"tools {','.join(row['tools']) or '-':<40} {time.perf_counter() - t0:5.1f}s",
            flush=True,
        )
    summary = summarise(rows)
    d = out_dir("agent", a.mock)
    d.mkdir(parents=True, exist_ok=True)
    payload = {
        "mock": a.mock,
        "configuration": desc,
        "settings": {
            k: settings.public()[k] for k in ("provider", "model", "max_llm_calls", "embed_model", "vector_backend")
        },
        "summary": summary,
        "items": rows,
        "note": "MOCK: not a real evaluation" if a.mock else "real run",
    }
    (d / "results.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    (d / "report.md").write_text(report(summary, rows, desc, a.mock), encoding="utf-8")
    print(f"wrote {d.relative_to(PROJECT_ROOT)}")
    print(report(summary, rows, desc, a.mock).split("## Per category")[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
