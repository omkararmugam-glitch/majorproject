"""Run the test suite once and record the result for the health surface (artifacts/production/test_status.json).

Usage:  python scripts/production/record_tests.py

The health surface reads this file; it never runs tests itself. Failures are split into the documented known set
(tests/known_failures.json, each with its reason) and anything else, which the surface marks as abnormal.
"""
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts" / "production" / "test_status.json"

if __name__ == "__main__":
    xml = ROOT / "artifacts" / "production" / "pytest.xml"
    xml.parent.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={xml}"], cwd=ROOT)
    root = ET.parse(xml).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    failed = []
    for tc in suite.iter("testcase"):
        if tc.find("failure") is not None or tc.find("error") is not None:
            mod = tc.get("classname", "").replace(".", "/") + ".py"
            failed.append(f"{mod}::{tc.get('name')}")
    known = {k: v for k, v in json.loads((ROOT / "tests" / "known_failures.json").read_text(encoding="utf-8")).items()
             if not k.startswith("_")}
    total, errors, failures, skipped = (int(suite.get(k, 0)) for k in ("tests", "errors", "failures", "skipped"))
    out = {"ran_at": started, "tests": total, "passed": total - errors - failures - skipped, "skipped": skipped,
           "failed": sorted(failed), "known": {f: known[f] for f in failed if f in known},
           "unexpected": sorted(f for f in failed if f not in known),
           "known_but_passing": sorted(k for k in known if k not in failed)}
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "known"}, indent=1))
