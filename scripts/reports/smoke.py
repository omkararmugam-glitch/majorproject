"""Smoke test of the report downloads on the site an uploaded file registered.

    python scripts/reports/smoke.py PATH/TO/solar_site_upload_with_location.csv [--out DIR]

Finds the registered site whose source file is that file's name, then builds what the Data, Sites and Forecast
buttons download (three reports as PDF, HTML and JSON, and the cleaned-data, quarantine and predictions CSVs), timing
each, and checks every file: no 'nan', 'None', 'Traceback', API key or absolute local path. The file's SHA-256 is
passed as the Data page's session would pass it. Nothing is written except into --out. Exit 0 only if all pass.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BAD = re.compile(r"\b(None|nan|NaN)\b|Traceback")
PATH = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]|\\\\[A-Za-z]")
DATA_BUDGET_S = 10.0


def _secrets() -> list[str]:
    return [v for k, v in os.environ.items() if v and len(v) >= 12 and re.search(r"KEY|TOKEN|SECRET", k)]


def check(name: str, b: bytes, secrets: list[str]) -> list[str]:
    problems = []
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        r = PdfReader(io.BytesIO(b))
        if not len(r.pages):
            problems.append("PDF has no pages")
        s = "\n".join(p.extract_text() or "" for p in r.pages)
    else:
        s = b.decode("utf-8")
    m = BAD.search(s)
    if m:
        problems.append(f"contains {m.group(0)!r}: ...{s[max(0, m.start() - 80): m.end() + 40]!r}")
    m = PATH.search(s)
    if m:
        problems.append(f"contains an absolute path: ...{s[max(0, m.start() - 40): m.end() + 60]!r}")
    if any(x in s for x in secrets) or "API_KEY" in s:
        problems.append("contains a secret or an API key name")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="write the downloads here (default: not written)")
    a = ap.parse_args()
    import reports as R
    from src.registry import list_sites, site_metadata
    raw = a.csv.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    rows = raw.count(b"\n") - 1
    sids = [s for s in list_sites() if site_metadata(s).get("source_file") == a.csv.name]
    if not sids:
        print(f"[FAIL] no registered site was ingested from {a.csv.name}: upload it on Data first")
        return 1
    sid = sids[-1]
    off = site_metadata(sid).get("utc_offset_hours")           # file names in site-local time, as the buttons do
    print(f"file {a.csv.name}: {rows:,} data rows, SHA-256 {sha}\nsite {sid}")
    secrets = _secrets()
    opts = {"data": {"file_name": a.csv.name, "file_sha256": sha}, "sites": {}, "forecast": {"mode": "Replay"}}
    failed = 0
    files: dict[str, bytes] = {}
    for kind in R.KINDS:
        R._CACHE.clear()
        t = time.perf_counter()
        for fmt in ("pdf", "html", "json"):
            files[R.filename(sid, kind, fmt, None, off)] = R.report_bytes(kind, sid, None, opts[kind], fmt)
        dt = time.perf_counter() - t
        slow = kind == "data" and dt > DATA_BUDGET_S
        failed += slow
        print(f"[{'FAIL' if slow else 'OK'}]   {kind} report: pdf + html + json built in {dt:.1f} s"
              + (f" (budget {DATA_BUDGET_S:g} s)" if kind == "data" else ""))
    for which, o in (("cleaned", {}), ("quarantine", {}), ("predictions", opts["forecast"])):
        t = time.perf_counter()
        files[R.filename(sid, R.CSVS[which], "csv", None, off)] = R.csv_bytes(which, sid, None, o)
        print(f"[OK]   {which} CSV built in {time.perf_counter() - t:.1f} s")
    for name, b in files.items():
        problems = check(name, b, secrets)
        failed += bool(problems)
        print(f"[{'FAIL' if problems else 'OK'}]   {name} ({len(b):,} bytes)" + "".join(f"\n       {p}" for p in problems))
        if a.out:
            a.out.mkdir(parents=True, exist_ok=True)
            (a.out / name).write_bytes(b)
    data_json = next(b for n, b in files.items() if "_data_" in n and n.endswith(".json")).decode()
    if sha not in data_json:
        failed += 1
        print("[FAIL] the data report does not carry the file's SHA-256")
    print("PASS" if not failed else f"FAILED: {failed}")
    return 0 if not failed else 2


if __name__ == "__main__":
    sys.exit(main())
