"""A real retrain on a SYNTHETIC test dataset, recorded in the site's version history.

Usage:  python scripts/production/retrain_demo.py

Ingests SYNTHETIC site B (tests/fixtures/synthetic.py) as a probe site, retrains its performance models on the first
60 days of its own record under a new model version, writes the version history to
artifacts/production/retrain_demo.json, then deletes the probe site (synthetic data is never left registered).
"""
import json
import logging
import shutil
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

from src.ingestion.train import ingest_file, retrain_site  # noqa: E402
from src.registry import site_dir, site_metadata  # noqa: E402
from src.site_data import load_site_clean  # noqa: E402
from tests.fixtures.synthetic import SITE_B, generate  # noqa: E402

SID = "probe_retrain_b"

if __name__ == "__main__":
    shutil.rmtree(site_dir(SID), ignore_errors=True)
    try:
        ingest_file(generate(SITE_B), "SYNTHETIC_site_B", SID)
        rec = load_site_clean(SID)
        part = rec[rec["timestamp"] < rec["timestamp"].min() + __import__("pandas").Timedelta(days=60)]
        r = retrain_site(SID, why="demonstration: retrained on the first 60 days of the record", rows=part)
        out = {"retrain": r, "version_history": site_metadata(SID)["version_history"]}
        (ROOT / "artifacts" / "production").mkdir(parents=True, exist_ok=True)
        (ROOT / "artifacts" / "production" / "retrain_demo.json").write_text(json.dumps(out, indent=1, default=str),
                                                                             encoding="utf-8")
        print(json.dumps(out, indent=1, default=str))
    finally:
        shutil.rmtree(site_dir(SID), ignore_errors=True)
        shutil.rmtree(ROOT / "artifacts" / "results" / "sites" / SID, ignore_errors=True)
