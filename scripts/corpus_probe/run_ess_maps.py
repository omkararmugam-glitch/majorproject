"""Compute the ESS map (src/ess_map.py) for every registered site. Read-only over each site's calibration set.

Usage:  python scripts/corpus_probe/run_ess_maps.py
Writes artifacts/sites/<site_id>/ess_map.json and a copy of each into artifacts/corpus_probe/.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import ess_map  # noqa: E402
from src.registry import list_sites  # noqa: E402

if __name__ == "__main__":
    out = ROOT / "artifacts" / "corpus_probe"
    for sid in list_sites():
        r = ess_map.write(sid)
        (out / f"ess_map_{sid}.json").write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")
        print(sid, r["counts"] if r["available"] else f"unavailable: {r['reason']}")
