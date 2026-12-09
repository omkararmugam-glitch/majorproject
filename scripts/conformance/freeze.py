"""Record the code freeze for the fresh held-out set (artifacts/conformance/freeze.json).

Run on a clean tree at the commit that freezes the code. It records that commit and the held-out systems. From then
on no file under src/, app/ or api/ may change before the held-out results are reported; ``--verify`` checks this
against git and fails if anything changed.

    python scripts/conformance/freeze.py            # record HEAD as the freeze (refuses on a dirty src/ app/ api/)
    python scripts/conformance/freeze.py --verify   # exit 1 if src/, app/ or api/ differ from the freeze commit
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts" / "conformance" / "freeze.json"
CODE = ("src", "app", "api")


def _git(*a) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--verify" in argv:
        fz = json.loads(OUT.read_text(encoding="utf-8"))
        changed = _git("diff", "--name-only", fz["commit"], "--", *CODE)
        if changed:
            print(f"CODE CHANGED since the freeze {fz['commit'][:7]}:\n{changed}")
            return 1
        print(f"no change under {', '.join(CODE)} since the freeze {fz['commit'][:7]}")
        return 0
    dirty = _git("status", "--porcelain", "--", *CODE)
    if dirty:
        print(f"refused: uncommitted changes under {', '.join(CODE)}:\n{dirty}")
        return 1
    sys.path.insert(0, str(ROOT))
    from scripts.conformance.fetch_public import SYSTEMS
    held = {sid: v[3] for sid, v in SYSTEMS.items() if v[2] == "held_out"}
    if OUT.exists():                                  # an earlier freeze is kept beside the new one, never overwritten
        old = json.loads(OUT.read_text(encoding="utf-8"))
        keep = OUT.with_name(f"freeze_{old['commit'][:7]}.json")
        if not keep.exists():
            keep.write_text(json.dumps(old, indent=2), encoding="utf-8")
    sel = ROOT / "artifacts" / "conformance" / "keys" / "held_out_selection.json"
    rec = {"commit": _git("rev-parse", "HEAD"), "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "held_out_systems": held,
           "keys": sel.relative_to(ROOT).as_posix() if sel.exists() else None,
           "rule": "the held-out systems were chosen, and their answer keys GENERATED, from published metadata only "
                   "(systems.csv, the system records, the metrics tables and the S3 listing of published months: "
                   "scripts/conformance/heldout_keys.py), committed at or before this commit; their data files are "
                   "downloaded and run AFTER it, once; no file under src/, app/ or api/ changes before their results "
                   "are reported (scripts/conformance/freeze.py --verify)"}
    OUT.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"freeze recorded: {rec['commit'][:7]}, {len(held)} held-out systems")
    return 0


if __name__ == "__main__":
    sys.exit(main())
