"""Run the ingestion graph on every test dataset (no human input) and write each decision trace.

Usage:  python scripts/automatic/run_test_datasets.py [--holdout PATH]

Datasets: the SYNTHETIC ambiguous fixture (expected: refused for the Fahrenheit column only), the frozen evaluation
site's raw workbook read as an arbitrary upload, two generated SYNTHETIC sites (tests/fixtures/synthetic.py), and the two
deliberately degraded copies (module temperature deleted; every irradiance column but one deleted).
SYNTHETIC_holdout_test.xlsx is used when given with --holdout; it was not present on this machine.
Writes artifacts/automatic/runs/<name>.trace.json and artifacts/automatic/runs/summary.json.
"""
import argparse
import json
import logging
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

import pandas as pd  # noqa: E402

from src.ingestion.graph import run  # noqa: E402
from tests.fixtures.synthetic import SITE_A, SITE_B, generate  # noqa: E402

OUT = ROOT / "artifacts" / "automatic" / "runs"


def datasets(holdout):
    yield "SYNTHETIC_ambiguous_test", pd.read_excel(ROOT / "tests/fixtures/SYNTHETIC_ambiguous_test.xlsx", sheet_name="data")
    yield "frozen_evaluation_site_raw_workbook", pd.read_excel(ROOT / "data/raw/Solar PV HIT-data.xlsx", sheet_name="HIT")
    a = generate(SITE_A)
    yield "SYNTHETIC_site_A", a
    yield "SYNTHETIC_site_B", generate(SITE_B)
    yield "SYNTHETIC_site_A__module_temperature_deleted", a.drop(columns=[SITE_A.columns["tmod"]])
    c = SITE_A.columns
    yield "SYNTHETIC_site_A__one_irradiance_column", a.drop(columns=[c["ghi"], c["dhi"], c["dni"]])
    if holdout:
        yield "SYNTHETIC_holdout_test", pd.read_excel(holdout, sheet_name=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--holdout")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, raw in datasets(a.holdout):
        st = run(raw, name)
        r = st["result"]
        (OUT / f"{name}.trace.json").write_text(json.dumps(r, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
        summary[name] = {
            "status": r["status"], "refusal": r["refusal"],
            "rungs": {x["ladder"]: f"L{x['level']} {x['rung']}" for x in r["ladders"]},
            "values": {x["ladder"]: x["value"] if not isinstance(x["value"], dict) else
                       {k: v for k, v in x["value"].items() if k in ("latitude", "longitude", "tilt")}
                       for x in r["ladders"]},
            "ci": {x["ladder"]: x["ci"] for x in r["ladders"] if x["ci"]},
            "checks": {s: sum(c["state"] == s for c in r["checks"]) for s in ("ran", "not applicable", "could not run",
                                                                              "suppressed")},
            "could_not_run": [f"{c['name']}: {c['reason']}" for c in r["checks"] if c["state"] == "could not run"],
            "findings": r["findings"], "adaptations": r["adaptations"], "nodes": r["nodes"],
            "performance_ratio": {k: r["performance_ratio"].get(k) for k in ("capacity_w", "median", "pr",
                                                                             "pr_temperature_corrected")},
            "monitoring": r["monitoring"], "degradations": r["degradations"], "rows": r["rows"],
            "defects_nonzero": {d["defect"]: d["count"] for d in r["defects"] if d["count"]},
        }
        print(name, r["status"], summary[name]["rungs"])
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
