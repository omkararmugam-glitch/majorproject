"""Did a spreadsheet alter the grading sheet? Compares every non-grader cell of an export with the blank backup.

    python scripts/verify_grading_sheet.py path/to/export.csv

Run it on a blank export before grading and on the graded export before scoring. Grader columns are ignored;
rows are matched by row_id, so sorting does not matter; line-ending style is ignored. Prints PASS / FAIL and
column names only: never content, the key, a row id or a count. Exit 0 = intact.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

import grading_harness


def altered_columns(export: Path, blank: Path) -> list[str]:
    def read(p: Path) -> dict[str, dict]:
        with p.open(encoding="utf-8-sig", newline="") as fh:
            return {r.get("row_id", ""): r for r in csv.DictReader(fh)}

    got, ref = read(export), read(blank)
    if got.keys() != ref.keys():
        return ["row_id"]
    norm = lambda v: (v or "").replace("\r\n", "\n")
    bad = set()
    for rid, want in ref.items():
        bad |= {c for c in want if c not in got[rid]}
        bad |= {c for c in want if c not in grading_harness.GRADER_COLS and norm(got[rid].get(c)) != norm(want[c])}
    return sorted(bad)


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    bad = altered_columns(Path(sys.argv[1]), grading_harness.EVAL / "hand_grading_BLANK_backup.csv")
    print(f"FAIL altered columns: {', '.join(bad)}" if bad else "PASS sheet intact")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
