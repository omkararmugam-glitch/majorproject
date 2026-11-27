"""Task 1: infer site latitude/longitude, array tilt and GHI-vs-POA from the Gt record.

Usage:
    python scripts/run_site_inference.py
Writes artifacts/site_inference.{json,md} and artifacts/sites/hit_2010/figures/site_envelope.png.
"""
import json

import _bootstrap  # noqa: F401

from src.site_inference import run

if __name__ == "__main__":
    res = run()
    keep = {k: res[k] for k in ("latitude", "longitude", "tilt", "location_region", "best", "region", "chosen_utc_offset", "gt_is_poa",
                                "azimuth_best",
                                "azimuth_gain_pct", "climate_consistent")}
    print(json.dumps(keep, indent=2))
    for t in res["timezone_test"]:
        print(t)
