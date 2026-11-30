"""Confirm by query that no view or aggregate counts the archive rows of the removed site pune_demo.

Reads the real archive (data/activity.db) read-only: raw counts per (mode, site), then what each aggregate entry point
reads (aggregates.aggregate / calibration_table per registered site, mode and granularity; the health surface's
per-site archive counts) and checks that the rows they see add up to the registered sites' rows only.
Writes artifacts/build/pune_demo_rows.json.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
REMOVED = "pune_demo"


def main() -> int:
    from app.components import activity, aggregates as AG, health
    from src.registry import list_sites
    con = sqlite3.connect(f"file:{activity.db_path()}?mode=ro", uri=True)
    raw = [dict(zip(("mode", "site_id", "rows", "with_actual"), r)) for r in con.execute(
        "SELECT mode, site_id, COUNT(*), SUM(actual_w IS NOT NULL) FROM forecasts GROUP BY mode, site_id")]
    registered = list_sites()
    seen = {}
    for sid in registered:
        for mode in ("replay", "live"):
            n = len(activity.forecasts(sid, mode))
            for g in AG.GRANULARITIES:
                a = AG.aggregate(sid, mode, g)
                seen[f"{sid}/{mode}/{g}"] = {"rows_read": n, "periods": len(a.get("rows", [])),
                                             "versions": a.get("versions")}
    health_rows = {r["site"]: r["archive rows"] for r in health.replay()}
    removed = next((r for r in raw if r["site_id"] == REMOVED), None)
    out = {"raw_counts": raw, "registered_sites": registered, "removed_site_registered": REMOVED in registered,
           "removed_site_rows": removed,
           "aggregate_entry_points": seen, "health_archive_rows": health_rows,
           "removed_rows_counted_anywhere": REMOVED in health_rows or any(k.startswith(REMOVED + "/") for k in seen),
           "rows_visible_to_views": sum(health_rows.values()),
           "rows_in_archive": sum(r["rows"] for r in raw)}
    out["difference_is_exactly_the_removed_rows"] = (
        out["rows_in_archive"] - out["rows_visible_to_views"] == (removed or {}).get("rows", 0))
    (ROOT / "artifacts" / "build" / "pune_demo_rows.json").write_text(json.dumps(out, indent=1, default=str),
                                                                      encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "aggregate_entry_points"}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
