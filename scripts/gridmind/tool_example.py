"""Example: call the knowledge copilot as a LangChain tool, the way a future agent would.

    python -m scripts.gridmind.tool_example            # mock mode (no network)
    python -m scripts.gridmind.tool_example --live     # uses the configured provider and API key

A real agent would pick the tool from its tool list; here it is invoked directly to show the contract: the agent must
stop on ``status == "abstained"`` and must route anything with ``requires_human_approval`` to an engineer.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("question", nargs="?", default="What is the cell temperature trip for BESS racks?")
    a = ap.parse_args(argv)
    with contextlib.suppress(AttributeError, ValueError):
        sys.stdout.reconfigure(encoding="utf-8")
    from gridmind_rag.config import load_settings
    from gridmind_rag.service import RagService
    from gridmind_rag.tool import make_tool

    tool = make_tool(RagService(load_settings(mock=not a.live)), audit=False)
    print(f"tool: {tool.name}\nargs schema: {json.dumps(tool.args)}\n")
    out = tool.invoke({"question": a.question, "asset_context": "bess"})
    label = "MOCK " if out["mode"] == "mock" else ""
    print(f"[{label}{out['status']}] confidence {out['confidence'].get('score')} ({out['confidence'].get('bucket')})")
    if out["status"] == "abstained":
        print("Agent must stop and escalate to:", out["abstention"]["escalate_to"])
    elif out["requires_human_approval"]:
        print("Agent must route this to an engineer for approval before any action.")
    print(out["answer"])
    print("trace nodes:", [n["node"] for n in out["trace"]["nodes"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
