"""Run the scientific smoke suite with a strict duration, failure and skip budget."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
FILES = (
    "test_research_ml",
    "test_forward_study",
    "test_quantile_study",
    "test_pvdaq_transfer",
    "test_pvdaq_seasonal",
    "test_replay_manifest",
    "test_recovery_drill",
    "test_governance",
    "test_solar_advisory",
    "test_output_review",
)


def main():
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "summary.xml"
        command = [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--disable-warnings",
            "--tb=short",
            "--junitxml=" + str(path),
            *["tests/" + name + ".py" for name in FILES],
        ]
        run = subprocess.run(
            command,
            cwd=ROOT,
            env=dict(
                os.environ,
                OMP_NUM_THREADS="2",
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="2",
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
            ),
            timeout=300,
        )
        if run.returncode:
            raise SystemExit(run.returncode)
        suite = ET.parse(path).find("testsuite")
        summary = {
            k: int(suite.get(k)) for k in ("tests", "failures", "errors", "skipped")
        }
        summary["wall_s"] = round(time.perf_counter() - start, 3)
        print(json.dumps(summary))
        if (
            summary["tests"] < len(FILES)
            or any(summary[k] for k in ("failures", "errors", "skipped"))
            or summary["wall_s"] >= 300
        ):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
