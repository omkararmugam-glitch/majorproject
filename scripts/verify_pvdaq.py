"""Bind an offline PVDAQ reproduction to source, inputs and saved results."""

import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import time

ROOT = Path(__file__).resolve().parents[1]
REFS = ("pvdaq_aligned.json", "pvdaq_2023.json", "colorado_signed_check.json")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(root):
    # Restrict the source manifest to project code and reviewed experiment inputs.
    paths = sorted((root / "src").rglob("*.py"))
    if not paths:
        raise ValueError("Missing pipeline source")
    paths.extend(root / "scripts" / name for name in (
        "research_pvdaq.py", "pvdaq_seasonal.py", "verify_pvdaq.py", "pvdaq_hashes.json"
    ))
    paths.append(root / "research/replay-requirements.txt")
    paths.extend(root / "research/results" / name for name in REFS)
    if any(p.is_symlink() or not p.resolve().is_relative_to(root.resolve()) for p in paths):
        raise ValueError("Invalid path in source snapshot")
    files = {p.relative_to(root).as_posix(): digest(p) for p in paths}
    raw = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return {"snapshot_sha256": hashlib.sha256(raw).hexdigest(), "files": files}


def compare(actual, expected):
    # JSON converts integer quarter keys to strings. Compare the persisted forms exactly.
    actual = json.loads(json.dumps(actual, allow_nan=False))
    if len(actual) != 12 or actual != expected:
        raise ValueError("Forecast metrics differ from reference")
    pairs = {(row["site"], row["lead_h"]) for row in actual}
    if pairs != {(s, h) for s in ("2107", "9068", "9069") for h in (1, 24, 168, 720)}:
        raise ValueError("Incomplete site and lead coverage")


def verify(folder):
    start = time.monotonic()
    before = fingerprint(ROOT)
    pins = (ROOT / "research/replay-requirements.txt").read_text().splitlines()
    for spec in pins:
        name, version = spec.split("==")
        if metadata.version(name) != version:
            raise ValueError(f"Version mismatch for {name}")

    from scripts import pvdaq_seasonal, research_pvdaq

    saved = [json.loads((ROOT / "research/results" / key).read_bytes()) for key in REFS]
    original = research_pvdaq.run(folder)
    seasonal = pvdaq_seasonal.run(folder)
    compare(original, saved[0]["records"])
    compare(seasonal["records"], saved[1]["records"])
    if not saved[2] or seasonal["channel_check"] != saved[2]:
        raise ValueError("Signed channel diagnostics differ")
    if before != fingerprint(ROOT):
        raise ValueError("Source or reference changed during replay")
    return {
        **before, "python": platform.python_version(), "pinned_packages": len(pins),
        "matched_records": 24, "matched_diagnostic_months": len(saved[2]),
        "elapsed_s": round(time.monotonic() - start, 3),
        "scope": "Same-host offline PVDAQ replay only. No historical API provenance claim.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    report = verify(args.data)
    with args.report.open("x", encoding="utf8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(report["snapshot_sha256"], report["elapsed_s"])
