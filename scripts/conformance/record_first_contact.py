"""Freeze the held-out files' FIRST scored run as a tracked artifact (artifacts/conformance/held_out_first_contact.json).

The held-out systems were never opened during development; the first suite run that scored them is the honest measure
of generalisation. Code changed after it (driven by development files only, listed in ``changes_after``), so the final
run's held-out numbers are reported beside this one, never instead of it.

    python scripts/conformance/record_first_contact.py data/external/conformance_run2 "<what changed after, ...>"
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(run_dir: str, *changes: str) -> int:
    rows = []
    for p in sorted(Path(run_dir).glob("partial_*.json")):
        for f in json.loads(p.read_text(encoding="utf-8")):
            if f["key"]["split"] != "held_out":
                continue
            rec = f["record"]
            rows.append({"file": f["key"]["name"], "outcome": rec.get("outcome"), "tier": rec.get("tier"),
                         "refusal": rec.get("refusal"), "error": rec.get("error"),
                         "checks_passed": sum(1 for r in f["score"]["rows"] if r[4]),
                         "checks": len(f["score"]["rows"]),
                         "failing": [{"kind": r[0], "item": r[1], "expected": r[2], "got": r[3]}
                                     for r in f["score"]["rows"] if not r[4]],
                         "validation": {k: v for k, v in (rec.get("validation") or {}).items()
                                        if k in ("n_days", "n_rows", "comparators", "interval_coverage", "failed")}})
    out = ROOT / "artifacts" / "conformance" / "held_out_first_contact.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"source_run": Path(run_dir).name, "files": rows, "changes_after": list(changes)},
                              indent=1, default=str), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}: {len(rows)} held-out files")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
