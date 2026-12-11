"""python -m gridmind_rag.kb build|status|report (collect/download: python -m scripts.kb_collect)."""

from __future__ import annotations

import argparse
import json
import logging
import sys


def cmd_status() -> int:
    from .report import status

    print(json.dumps(status(), indent=1, default=str))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m gridmind_rag.kb")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("names", nargs="*", default=["all"])
    d = sub.add_parser("download")
    d.add_argument("--limit", type=int, default=None)
    d.add_argument("--workers", type=int, default=8)
    b = sub.add_parser("build")
    b.add_argument("--workers", type=int, default=12)
    b.add_argument("--skip-index", action="store_true")
    sub.add_parser("status")
    sub.add_parser("report")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(threadName)s %(levelname)s %(message)s")
    if a.cmd in ("collect", "download"):
        print(
            "Collecting and downloading use the network, which gridmind_rag never does outside its LLM client. "
            f"Run: python -m scripts.kb_collect {a.cmd} " + " ".join(getattr(a, "names", []) or [])
        )
        return 2
    if a.cmd == "build":
        from .build import build

        print(json.dumps(build(workers=a.workers, skip_index=a.skip_index), indent=1, default=str))
        return 0
    if a.cmd == "status":
        return cmd_status()
    from .report import write_report

    print(write_report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
