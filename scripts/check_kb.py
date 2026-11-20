"""Knowledge-base acquisition checker.

Run after each download session:

    python scripts/check_kb.py            # report
    python scripts/check_kb.py --strict   # exit 1 on any problem (use at freeze)

Checks:
  * every PDF in a family folder has a sources.csv row, and vice versa
  * sources.csv rows are complete (tier in 1/2/3, family matches folder, year numeric)
  * each PDF is text-extractable (pdftotext; flags scanned/image-only PDFs)
  * per-family counts against the acquisition targets, total against 30-40
Stdlib only; uses the `pdftotext` binary (poppler) if on PATH.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

import _bootstrap  # noqa: F401  (sys.path + utf-8 console)
from _bootstrap import ROOT

KB = ROOT / "data" / "knowledge_base"
SOURCES = KB / "sources.csv"
COLUMNS = ["filename", "title", "publisher", "year", "url", "tier", "family", "notes"]
DOC_EXTS = {".pdf", ".html", ".htm", ".md", ".txt"}

# family code -> (folder, min target, max target)
FAMILIES = {   # master-prompt taxonomy; targets from the acquisition list mapped onto it
    "A": ("A_generation_physics", 7, 8),    # PV fundamentals, irradiance, temperature, wind cooling
    "B": ("B_problems_failures", 4, 5),     # soiling, degradation, failure modes
    "C": ("C_diagnosis_remedies", 2, 3),    # O&M, performance diagnosis
    "D": ("D_forecasting_metrics", 4, 5),   # forecasting methods, nMAE / skill
    "E": ("E_technology", 3, 6),            # module technology (HIT/HJT) + costs (IRENA)
    "F": ("F_grid", 4, 4),                  # grid integration, storage
    "G": ("G_india", 4, 5),                 # MNRE, NISE, schemes, state policy
}
TOTAL_MIN, TOTAL_MAX = 30, 40

# Text-extractability heuristic: a real report yields hundreds of chars per page.
MIN_CHARS_PER_PAGE = 200


def pdf_text_stats(path: Path, pdftotext: str | None) -> tuple[int, int] | None:
    """Return (pages, extracted_chars) or None if no extractor is available."""
    if pdftotext is None:
        return None
    res = subprocess.run([pdftotext, "-q", str(path), "-"], capture_output=True,
                         text=True, errors="replace")
    # pdftotext ends every page with a form feed, so this is the page count
    # (empty pages included) without needing pdfinfo.
    pages = max(res.stdout.count("\f"), 1)
    chars = len("".join(res.stdout.split()))
    return pages, chars


def norm_family(value: str) -> str:
    v = value.strip().upper()
    return v[:1] if v else ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--strict", action="store_true", help="exit 1 if any problem")
    ap.add_argument("--no-extract", action="store_true", help="skip pdftotext test")
    args = ap.parse_args()

    problems: list[str] = []
    warnings: list[str] = []

    # --- sources.csv -------------------------------------------------------
    rows: dict[str, dict] = {}
    if not SOURCES.exists():
        problems.append(f"missing {SOURCES.relative_to(ROOT)}")
    else:
        with SOURCES.open(newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh, skipinitialspace=True)
            header = [h.strip() for h in (reader.fieldnames or [])]
            if header != COLUMNS:
                problems.append(f"sources.csv header {header} != {COLUMNS}")
            for i, raw in enumerate(reader, start=2):
                r = {k.strip(): (v or "").strip() for k, v in raw.items() if k}
                fn = r.get("filename", "")
                if not fn:
                    problems.append(f"sources.csv line {i}: empty filename")
                    continue
                key = Path(fn).name
                if key in rows:
                    problems.append(f"sources.csv: duplicate filename {key}")
                rows[key] = r
                for col in ("title", "publisher", "year", "url", "tier", "family"):
                    if not r.get(col):
                        problems.append(f"{key}: sources.csv '{col}' is empty")
                if r.get("tier") and r["tier"] not in {"1", "2", "3"}:
                    problems.append(f"{key}: tier '{r['tier']}' not in 1/2/3")
                if r.get("year") and not r["year"].isdigit():
                    problems.append(f"{key}: year '{r['year']}' not numeric")
                if r.get("family") and norm_family(r["family"]) not in FAMILIES:
                    problems.append(f"{key}: family '{r['family']}' not in A-G")

    # --- files on disk -------------------------------------------------------
    pdftotext = None if args.no_extract else shutil.which("pdftotext")
    if not args.no_extract and pdftotext is None:
        warnings.append("pdftotext not on PATH — extractability not checked")

    on_disk: dict[str, str] = {}
    counts = {code: 0 for code in FAMILIES}
    years: list[int] = []
    print(f"Knowledge base: {KB.relative_to(ROOT)}\n")

    for code, (folder, lo, hi) in FAMILIES.items():
        fdir = KB / folder
        if not fdir.is_dir():
            problems.append(f"missing folder {folder}/")
            continue
        files = sorted(p for p in fdir.iterdir()
                       if p.is_file() and p.suffix.lower() in DOC_EXTS)
        counts[code] = len(files)
        for p in files:
            on_disk[p.name] = code
            row = rows.get(p.name)
            status = []
            if row is None:
                problems.append(f"{folder}/{p.name}: no sources.csv row")
                status.append("NO-CSV-ROW")
            else:
                if row.get("family") and norm_family(row["family"]) != code:
                    problems.append(f"{p.name}: csv family {row['family']} "
                                    f"but file is in {folder}/")
                if row.get("year", "").isdigit():
                    years.append(int(row["year"]))
                status.append(f"T{row.get('tier') or '?'}")
            if p.suffix.lower() == ".pdf" and pdftotext:
                pages, chars = pdf_text_stats(p, pdftotext)
                per_page = chars / pages if pages else chars
                if chars == 0 or (pages and per_page < MIN_CHARS_PER_PAGE):
                    problems.append(f"{folder}/{p.name}: little/no extractable text "
                                    f"({chars} chars, {pages} pages) — scanned? OCR or drop")
                    status.append("NOT-EXTRACTABLE")
                else:
                    status.append(f"{pages}p/{chars // 1000}k chars")
            if p.name != p.name.lower() or " " in p.name:
                warnings.append(f"{folder}/{p.name}: rename to lowercase_snake_case "
                                "(filenames become citation strings)")
            print(f"  [{code}] {p.name:<70} {' '.join(status)}")

    for fn in rows:
        if fn not in on_disk:
            problems.append(f"sources.csv row '{fn}' has no file in any family folder")

    # --- coverage ------------------------------------------------------------
    total = sum(counts.values())
    print("\nCoverage")
    for code, (folder, lo, hi) in FAMILIES.items():
        n = counts[code]
        tgt = f"{lo}" if lo == hi else f"{lo}-{hi}"
        mark = "ok " if lo <= n <= hi else ("LOW" if n < lo else "HIGH")
        print(f"  {mark} {code} {folder:<16} {n:>2} / target {tgt}")
    mark = "ok " if TOTAL_MIN <= total <= TOTAL_MAX else ("LOW" if total < TOTAL_MIN else "HIGH")
    print(f"  {mark} total               {total:>2} / target {TOTAL_MIN}-{TOTAL_MAX}")
    tiers = [rows[f].get("tier") for f in on_disk if f in rows]
    print(f"  tiers: T1={tiers.count('1')} T2={tiers.count('2')} T3={tiers.count('3')}")
    if years:
        print(f"  latest publication year: {max(years)} (gap G5 starts after this)")
    if counts["A"] < 7:
        warnings.append("Family A under target — false-premise tests (wind cooling, "
                        "temperature coefficient) depend on it")

    for w in warnings:
        print(f"\nWARN  {w}", end="")
    for p in problems:
        print(f"\nFAIL  {p}", end="")
    print(f"\n\n{len(problems)} problem(s), {len(warnings)} warning(s)")
    return 1 if (args.strict and problems) else 0


if __name__ == "__main__":
    sys.exit(main())
