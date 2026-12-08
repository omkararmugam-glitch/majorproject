"""Train and register models for a new site from its own history.

Usage:
    python scripts/train_site.py DATA.xlsx|DATA.csv --site-id plant_a --lat 26.9 --lon 75.8 \
        --tilt 26 --azimuth 180 --capacity 5000 [--sheet HIT] [--utc-offset 5.5] [--horizons 10 30 60]

Refuses only when no irradiance regime keeps (1 - alpha) / alpha clean calibration rows (src.quality); warns below CFG.WARN_TRAIN_DAYS
(citing artifacts/learning_curve.md). Models land in artifacts/sites/<site-id>/.
"""
import argparse
import json

import _bootstrap  # noqa: F401
import pandas as pd

from src.config import CFG
from src.site_training import InsufficientHistory, train_site_models

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--site-id", required=True)
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--tilt", type=float, required=True)
    p.add_argument("--azimuth", type=float, default=180.0)
    p.add_argument("--capacity", type=float, required=True, help="rated DC capacity in W")
    p.add_argument("--utc-offset", type=float, required=True, help="the site's own clock offset: no default site")
    p.add_argument("--sheet", default=CFG.SHEET_NAME)
    p.add_argument("--horizons", nargs="*", type=int, default=[])
    a = p.parse_args()
    df = pd.read_csv(a.data) if a.data.lower().endswith(".csv") else pd.read_excel(a.data, sheet_name=a.sheet)
    meta = {"latitude": a.lat, "longitude": a.lon, "tilt": a.tilt, "azimuth": a.azimuth,
            "rated_capacity_w": a.capacity, "utc_offset_hours": a.utc_offset, "source_file": a.data}
    try:
        s = train_site_models(df, a.site_id, meta, horizons=tuple(a.horizons))
    except InsufficientHistory as exc:
        raise SystemExit(f"REFUSED: {exc}")
    print(json.dumps({k: v for k, v in s.items() if k != "volume"}, indent=2, default=str, ensure_ascii=False))
