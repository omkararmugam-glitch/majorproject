"""Independently rebuild the archived synthetic experiment and compare exact bytes."""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "research/results"


def check_bundle(folder: Path, expected: dict[str, str]):
    if set(expected) != {"paired.csv", "candidate.joblib"}:
        raise ValueError("Incomplete reference manifest")
    hashes = {
        name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
        for name in expected
    }
    if hashes != expected:
        raise ValueError("Rebuilt model or predictions differ")
    return hashes


def replay():
    from src.site_data import load_site_clean
    from src.research_ml import conditional

    if sys.prefix == sys.base_prefix:
        raise RuntimeError("Use the separate replay virtual environment")
    pins = (ROOT / "research/replay-requirements.txt").read_text().splitlines()
    for pin in pins:
        name, version = pin.split("==")
        if md.version(name) != version:
            raise RuntimeError(f"Unexpected {name} version")
    record = json.loads((RESULTS / "conditional.json").read_text())
    manifest = json.loads((RESULTS / "manifest.json").read_text())
    data = load_site_clean("01_upload_synthetic_udaipur_4c22c9b0").set_index(
        "timestamp"
    )
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "rebuild"
        actual = conditional(
            data, 10000, -0.0035, "hist_gradient_boosting", output, "synthetic", True
        )
        if actual["input_sha256"] != record["input_sha256"]:
            raise RuntimeError("Input data changed")
        hashes = check_bundle(output, manifest["bundle_v2"])
        if actual["metrics"] != record["metrics"]:
            raise RuntimeError("Metrics differ")
        return {
            "scope": "Independent local environment, same host and synthetic inputs",
            "packages": len(pins),
            "python": sys.version.split()[0],
            "input_sha256": actual["input_sha256"],
            "matching_hashes": hashes,
            "metrics_exact": True,
            "rows": actual["rows"],
        }


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
