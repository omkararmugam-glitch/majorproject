"""After the held-out run: check each GENERATED key against the header of the file that was actually downloaded.

    python scripts/conformance/audit_keys.py      # writes artifacts/conformance/held_out_key_audit.json

The keys were generated from PVDAQ's published metrics table, which lists every channel a system EVER logged. A
downloaded span can lack some of them (a channel added or removed at another time). A keyed slot whose every column
is absent from the file's header is a fault of the KEY, not of the code: the audit records it so the report can say so
beside the score. The score itself is never changed (the run is reported as it ran).
Run only after the held-out results have been produced: it reads the files' headers.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEL = ROOT / "artifacts" / "conformance" / "keys" / "held_out_selection.json"
OUT = ROOT / "artifacts" / "conformance" / "held_out_key_audit.json"
WRITTEN_BY_CODE = ("ac_power_total", "dc_power_total")      # plant totals the channel step writes; never in a header


def audit() -> dict:
    sel = json.loads(SEL.read_text(encoding="utf-8"))
    rows = []
    for c in sel["selected"]:
        sid = c["system"]
        path = ROOT / "data" / "external" / "pvdaq" / f"system_{sid}.csv"
        if not path.exists():
            rows.append({"file": f"pvdaq_{sid}", "status": "not downloaded"})
            continue
        with path.open(encoding="utf-8", errors="replace") as fh:
            header = fh.readline().strip().split(",")
        slots = {}
        for slot, cols in c["key"]["mapping"].items():
            present = [x for x in cols if x in header or x in WRITTEN_BY_CODE]
            if len(present) < len(cols):
                slots[slot] = {"keyed": len(cols), "absent": len(cols) - len(present),
                               "all_absent": not present}
        wrong = sorted(s for s, v in slots.items() if v["all_absent"])
        rows.append({"file": f"pvdaq_{sid}", "header_columns": len(header), "keyed_tier": c["key"]["tier"],
                     "slots_with_absent_columns": slots, "slots_keyed_but_not_in_file": wrong,
                     "key_valid": not wrong})
    return {"source": "keys/held_out_selection.json vs the first line of each downloaded data/external/pvdaq/"
                      "system_<id>.csv", "files": rows}


def main() -> int:
    res = audit()
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    bad = [r["file"] for r in res["files"] if not r.get("key_valid", True)]
    print(f"wrote {OUT.relative_to(ROOT)}: {len(res['files'])} keys checked, {len(bad)} with a slot absent from the "
          f"file: {bad}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
