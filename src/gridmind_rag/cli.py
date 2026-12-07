"""Command line: ``python -m src.gridmind_rag.cli <command>`` (or ``python -m src.gridmind_rag <command>``).

Every command accepts ``--mock`` (no network; deterministic mock LLM, outputs labelled MOCK).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import sys


def _settings(args):
    from src.gridmind_rag.config import load_settings
    over = {}
    if getattr(args, "mock", False):
        over["mock"] = True
    if getattr(args, "embedder", None):
        over["embedder"] = args.embedder
    return load_settings(**over)


def cmd_build_index(args) -> int:
    from src.gridmind_rag.index import build_index
    m = build_index(_settings(args), include_poisoned=args.include_poisoned, force=args.force)
    print(json.dumps({k: m[k] for k in ("n_documents", "n_chunks", "embedder", "build", "include_poisoned")},
                     indent=1))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m src.gridmind_rag.cli", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-index", help="build or incrementally update the knowledge index")
    b.add_argument("--include-poisoned", action="store_true", help="also index data/knowledge_poisoned (red team)")
    b.add_argument("--force", action="store_true", help="ignore the previous build and the embedding cache")
    b.add_argument("--embedder", choices=["auto", "sentence-transformers", "hash"])
    b.add_argument("--mock", action="store_true")
    b.set_defaults(fn=cmd_build_index)
    return p


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
