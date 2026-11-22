"""Gate between the Phase 7 run and hand grading: no infrastructure failure may pass as system behaviour.

    python scripts/check_traces.py        # exit 0 = safe to grade; 1 = do not grade

The prediction and data-query nodes catch every exception and record it in ``tool_errors``; the question then
abstains, or answers without the tool. A DLL blocked by Windows Smart App Control would therefore look like
the system's own behaviour. Elsewhere on the pipeline path such a failure raises and stops the runner.

Fails closed: a tool error counts as system behaviour only if it matches a KNOWN capability error below.
Anything else blocks grading, whatever the question's outcome. Also blocks on missing traces and on error
results. Read-only: it never edits or deletes a trace.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

import run_phase7

CAPABILITY = (
    re.compile(r"^(prediction|data_query): ungrounded arguments: "),            # argument not written in the question
    re.compile(r"^prediction: ValueError: the model needs input"),              # a required input was not given
    re.compile(r"^data_query: QueryError: "),                                   # outside the whitelist
    re.compile(r"^data_query: KeyError: '(x|y|value|by|band_col|lo|hi|month|a|b|flag)'$"),    # missing query argument
)


def is_capability_error(message: str) -> bool:
    return any(p.search(message) for p in CAPABILITY)


def inspect(root: Path, jobs: list[tuple[str, str, str]]) -> dict:
    out: dict = {"expected": len(jobs), "missing": [], "blocking": [], "capability": []}
    for stage, config, qid in jobs:
        where = f"{stage}/{config}/{qid}"
        path = run_phase7.trace_path(root, stage, config, qid)
        if not path.exists():
            out["missing"].append(where)
            continue
        r = json.loads(path.read_text(encoding="utf-8"))["result"]
        if r["outcome"] == "error":
            out["blocking"].append((where, f"error result: {r.get('error')}"))
        for message in (r.get("graph") or {}).get("tool_errors", []):
            out["capability" if is_capability_error(message) else "blocking"].append((where, message))
    out["safe_to_grade"] = not (out["missing"] or out["blocking"])
    return out


def main() -> int:
    test, dev = run_phase7.load_split()
    jobs = [("test", s, q["id"]) for s in run_phase7.systems.SYSTEMS for q in test]
    jobs += [("dev", c.name, q["id"]) for c in run_phase7.DEV_CONFIGS for q in dev]
    r = inspect(run_phase7.EVAL, jobs)
    print(f"traces expected {r['expected']}, missing {len(r['missing'])}")
    for where, msg in r["blocking"]:
        print(f"  BLOCKING   {where}: {msg[:220]}")
    for where, msg in r["capability"]:
        print(f"  capability {where}: {msg[:220]}")
    print("SAFE TO GRADE" if r["safe_to_grade"] else "DO NOT GRADE")
    return 0 if r["safe_to_grade"] else 1


if __name__ == "__main__":
    sys.exit(main())
