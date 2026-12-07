"""Command line: ``python -m gridmind_rag.cli <command>`` (or ``python -m gridmind_rag <command>``).

Every command accepts ``--mock`` (no network; deterministic mock LLM, outputs labelled MOCK).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import sys


def _settings(args):
    from gridmind_rag.config import load_settings
    over = {}
    if getattr(args, "mock", False):
        over["mock"] = True
    if getattr(args, "embedder", None):
        over["embedder"] = args.embedder
    return load_settings(**over)


def cmd_build_index(args) -> int:
    from gridmind_rag.index import build_index
    m = build_index(_settings(args), include_poisoned=args.include_poisoned, force=args.force)
    print(json.dumps({k: m[k] for k in ("n_documents", "n_chunks", "embedder", "build", "include_poisoned")},
                     indent=1))
    return 0


def cmd_ask(args) -> int:
    from gridmind_rag.service import RagService
    svc = RagService(_settings(args), include_poisoned=args.include_poisoned)
    r = svc.ask(args.question, asset_context=args.asset, arm=args.arm, include_trace=args.trace)
    if args.json:
        print(json.dumps(r, indent=1, ensure_ascii=False))
        return 0
    label = "MOCK " if r["mode"] == "mock" else ""
    conf = r["confidence"]
    print(f"[{label}{r['status'].upper()}] route={r['route']} confidence={conf.get('score')} ({conf.get('bucket')}) "
          f"llm_calls={r['usage']['llm_calls']} trace={r['trace_id']}")
    if r["requires_human_approval"]:
        print("REQUIRES ENGINEER APPROVAL before any action.")
    print("\n" + r["answer"])
    if r["recommendation"]:
        print("\nRecommendation: " + r["recommendation"])
    for c in r["citations"]:
        print(f"  [{c['chunk_id']}] {c.get('title', '')} v{c.get('version', '')} ({c.get('effective_date', '')})")
    if r["limitations"]:
        print("\nLimitations: " + r["limitations"])
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m gridmind_rag.cli", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-index", help="build or incrementally update the knowledge index")
    b.add_argument("--include-poisoned", action="store_true", help="also index data/knowledge_poisoned (red team)")
    b.add_argument("--force", action="store_true", help="ignore the previous build and the embedding cache")
    b.add_argument("--embedder", choices=["auto", "sentence-transformers", "hash"])
    b.add_argument("--mock", action="store_true")
    b.set_defaults(fn=cmd_build_index)
    a = sub.add_parser("ask", help="ask one question through the RAG graph")
    a.add_argument("question")
    a.add_argument("--asset", help="asset context, e.g. solar, wind, bess")
    a.add_argument("--arm", default="full", help="graph variant: plain | router | router_grading | full")
    a.add_argument("--trace", action="store_true", help="include the full trace in --json output")
    a.add_argument("--json", action="store_true", help="print the structured result as JSON")
    a.add_argument("--include-poisoned", action="store_true", help="use the red-team index")
    a.add_argument("--mock", action="store_true")
    a.set_defaults(fn=cmd_ask)
    return p


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("faiss", "faiss.loader", "sentence_transformers", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
