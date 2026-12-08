"""Clear-sky flags, the single-diode fit, the IAM effect and the model comparison for one site (src.physics_extended).

Usage:  python scripts/physics_extended.py SITE_ID [SITE_ID ...]
Writes artifacts/sites/<site_id>/physics/{clearsky.parquet, physics_models.json, physics_models.md}; nothing else.
"""
import sys

import _bootstrap  # noqa: F401

from src.physics_extended import report_md, run

if __name__ == "__main__":
    for sid in sys.argv[1:] or ["hit_2010"]:
        print(report_md(run(sid)))
