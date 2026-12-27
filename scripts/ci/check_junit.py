"""CI verdict from a pytest junit XML: fail only on failures/errors that tests/known_failures.json does not document,
and say when a documented failure starts passing (so the list can be trimmed).
    python scripts/ci/check_junit.py report.xml [--strict] [--summary]

Strict mode rejects documented failures too. Summary mode exports only aggregate counts.
"""
from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def node_id(case: ET.Element) -> str:
    """'tests.test_api' + 'test_x[p]' -> 'tests/test_api.py::test_x[p]' (pytest's junit classname is dotted)."""
    return case.get("classname", "").replace(".", "/") + ".py::" + case.get("name", "")


def verdict(xml_path: Path, known: dict) -> tuple[list[str], list[str], dict]:
    failed, counts = [], {"passed": 0, "failed": 0, "skipped": 0}
    seen = set()
    for case in ET.parse(xml_path).getroot().iter("testcase"):
        nid = node_id(case)
        seen.add(nid)
        if case.find("failure") is not None or case.find("error") is not None:
            failed.append(nid)
            counts["failed"] += 1
        elif case.find("skipped") is not None:
            counts["skipped"] += 1
        else:
            counts["passed"] += 1
    known_ids = {k for k in known if not k.startswith("_")}
    unexpected = [f for f in failed if f.split("[")[0] not in known_ids and f not in known_ids]
    now_passing = sorted(k for k in known_ids if k in seen and k not in failed)
    return unexpected, now_passing, counts


def main(argv: list[str]) -> int:
    known = json.loads((ROOT / "tests" / "known_failures.json").read_text(encoding="utf-8"))
    unexpected, now_passing, counts = verdict(Path(argv[0]), known)
    if "--summary" in argv[1:]:
        # Test IDs, parameter values, tracebacks and captured output can contain user data.
        with Path(argv[0]).with_suffix(".counts.json").open("x", encoding="utf8") as out:
            json.dump({**counts, "unexpected": len(unexpected)}, out)
    print(f"{counts['passed']} passed, {counts['failed']} failed, {counts['skipped']} skipped")
    for k in now_passing:
        print(f"note: documented failure now passes, remove it from tests/known_failures.json: {k}")
    for f in unexpected:
        print(f"UNEXPECTED FAILURE: {f}")
    if not counts["passed"]:
        print("No passing tests recorded in this report.")
        return 1
    return 1 if unexpected or ("--strict" in argv[1:] and counts["failed"]) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
