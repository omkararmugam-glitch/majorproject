"""Part D, in passing: upload each SYNTHETIC test workbook on the real Data page (headless), with NO clicks and no
stop, and record what the chain did: which sheet was chosen and why, how far it ran, and what it was refused for.

Any site the chain registers from a SYNTHETIC file is deleted afterwards: synthetic data is never left registered.
The activity store is a temporary one, never the real history. Writes artifacts/build/uploads.json.

Run from the project root:  python scripts/build/run_uploads.py [PATH ...]
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

CANDIDATES = {
    "SYNTHETIC_holdout_test.xlsx": [ROOT / "tests" / "fixtures" / "SYNTHETIC_holdout_test.xlsx",
                                    Path.home() / "Downloads" / "SYNTHETIC_holdout_test.xlsx"],
    "SYNTHETIC_ambiguous_test.xlsx": [ROOT / "tests" / "fixtures" / "SYNTHETIC_ambiguous_test.xlsx",
                                      Path.home() / "Downloads" / "SYNTHETIC_ambiguous_test.xlsx"],
}
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def run_one(path: Path) -> dict:
    from streamlit.testing.v1 import AppTest
    from src.registry import list_sites, site_dir
    before = set(list_sites())
    at = AppTest.from_file(str(ROOT / "app" / "main.py"), default_timeout=1800).run()
    at.switch_page("app_pages/data.py").run()
    t0 = time.monotonic()
    at.file_uploader[0].set_value((path.name, path.read_bytes(), XLSX)).run()
    secs = time.monotonic() - t0
    out = {"file": path.name, "clicks": 0, "seconds": round(secs, 1),
           "exception": [str(e.value) for e in at.exception]}
    sel = at.session_state["site_id"] if "site_id" in at.session_state else None
    bundles = at.session_state["datasets"] if "datasets" in at.session_state else {}
    ds = next(iter(bundles.values()), None) if bundles else None
    if ds is not None:
        out["table_choice"] = ds.get("table_choice")
        out["steps"] = {k: {kk: vv for kk, vv in v.items() if kk in ("status", "rule", "rows", "error", "unresolved",
                                                                    "site_id", "model_rung")}
                        for k, v in ds.get("steps", {}).items()}
        r = (ds.get("ingest") or {}).get("result") or {}
        out["graph_status"] = r.get("status")
        out["refusal"] = r.get("refusal")
        out["ladders"] = [{"ladder": x["ladder"], "rung": x["rung"]} for x in r.get("ladders", [])]
    from app.components.upload_chain import current_state
    out["final_state"] = list(current_state(ds)) if ds is not None else None
    created = sorted(set(list_sites()) - before)
    out["registered"] = created
    if created:
        from src.registry import site_metadata
        out["registered_record"] = {s: site_metadata(s).get("field_provenance") for s in created}
        for s in created:                                   # never leave synthetic data registered
            shutil.rmtree(site_dir(s), ignore_errors=True)
    out["selected_after"] = sel
    return out


def main(paths: list[str]) -> int:
    os.environ["SOLAR_ACTIVITY_DB"] = str(Path(tempfile.mkdtemp()) / "activity.db")
    results = []
    targets = [(Path(p).name, [Path(p)]) for p in paths] or list(CANDIDATES.items())
    for name, cands in targets:
        found = next((c for c in cands if c.exists()), None)
        if found is None:
            results.append({"file": name, "found": False, "searched": [str(c) for c in cands]})
            continue
        results.append({"found": True, **run_one(found)})
    p = ROOT / "artifacts" / "build" / "uploads.json"
    p.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print(json.dumps(results, indent=1, default=str)[:6000])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
