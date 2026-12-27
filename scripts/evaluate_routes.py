"""Exercise local routing and deterministic plans without executing tools or emitting prompts."""

from __future__ import annotations

import argparse
import json
import hashlib
from pathlib import Path

from gridmind_rag import collection, data_agent, deterministic


def decide(question, sites):
    rule = deterministic.route(question)
    route = rule["route"]
    calls = []
    if route not in ("unsafe_request", "chitchat"):
        dr = data_agent.classify(question, sites)
        if dr["route"]:
            route = dr["route"]
            if not dr["action"] and (
                dr["sites"] or not data_agent.needs_site(question)
            ):
                plan = data_agent.plan_rules(question, dr["sites"])
                calls, _ = data_agent.pin_sites(plan, dr["sites"])
        elif route == "out_of_scope":
            context = collection.route(question, ["procedures", "reference"])
            if "reference" in context["collections"] and context["reference_cue"]:
                route = "single_lookup"
    return route, calls


def evaluate(items, sites):
    rows = []
    seen = set()
    for item in items:
        if item["id"] in seen or not item["question"].strip():
            raise ValueError("Duplicate id or empty question")
        seen.add(item["id"])
        route, calls = decide(item["question"], sites)
        actual = {c["name"]: c["arguments"] for c in calls}
        tool_ok = sorted(actual) == sorted(item["expected_tools"]) and len(
            actual
        ) == len(calls)
        args_ok = tool_ok and all(
            k in actual
            and all(a in actual[k] and actual[k][a] == v for a, v in expected.items())
            for k, expected in item["expected_args"].items()
        )
        rows.append(
            dict(
                item=item["id"],
                route_ok=route == item["expected_route"],
                tool_ok=tool_ok,
                args_ok=args_ok,
            )
        )
    if not rows:
        raise ValueError("No test items")
    return dict(
        scope="Offline decisions only. No tool execution, LLM calls or claim verification.",
        total=len(rows),
        correct={
            k: sum(r[k] for r in rows) for k in ["route_ok", "tool_ok", "args_ok"]
        },
        failed=[
            r for r in rows if not all(r[k] for k in ["route_ok", "tool_ok", "args_ok"])
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.input.read_bytes()
    result = evaluate(
        [json.loads(line) for line in raw.splitlines() if line.strip()],
        data_agent.sites_brief(),
    )
    result["input_sha256"] = hashlib.sha256(raw).hexdigest()
    with args.output.open("x", encoding="utf8") as out:
        json.dump(result, out, indent=2)
