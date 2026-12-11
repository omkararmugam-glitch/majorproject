"""python -m scripts.kb_collect collect|download (see the package docstring)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading


def cmd_collect(names: list[str]) -> int:
    from scripts.kb_collect.collectors import flush_skips, registry

    reg = registry()
    if names == ["all"]:
        names = list(reg)
    unknown = [n for n in names if n not in reg]
    if unknown:
        print(f"unknown collector(s): {unknown}; choose from {list(reg)} or all")
        return 2
    results, threads = {}, []

    def run(n):
        try:
            results[n] = reg[n]().run()
        except Exception as exc:  # noqa: BLE001  (one collector failing must not stop the others; rerun resumes)
            results[n] = {"collector": n, "error": f"{type(exc).__name__}: {exc}"[:300]}
            logging.exception("collector %s failed", n)

    for n in names:  # one thread per collector: different hosts, own pacing
        t = threading.Thread(target=run, args=(n,), name=n)
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    flush_skips()
    print(json.dumps(results, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scripts.kb_collect")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("names", nargs="*", default=["all"])
    d = sub.add_parser("download")
    d.add_argument("--limit", type=int, default=None)
    d.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(threadName)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if a.cmd == "collect":
        return cmd_collect(a.names)
    from scripts.kb_collect.download import download

    print(json.dumps(download(limit=a.limit, workers=a.workers), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
