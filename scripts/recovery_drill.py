"""Offline recovery of research artifacts only. Never loads serialized models."""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path

from scripts.replay_manifest import ROOT, RESULTS, check_bundle


def restore(source: Path, destination: Path, expected: dict[str, str]):
    """Verify a trusted manifest, stage on the same volume, publish to a fresh path."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    check_bundle(source, expected)
    with tempfile.TemporaryDirectory(dir=destination.parent) as work:
        stage = Path(work) / "verified"
        stage.mkdir()
        for name in expected:
            shutil.copyfile(source / name, stage / name)
        check_bundle(stage, expected)
        stage.rename(destination)


def drill():
    manifest = json.loads((RESULTS / "manifest.json").read_bytes())
    versions = {
        "udaipur_17dec": {k: manifest["sha256"][k] for k in manifest["bundle_v2"]},
        "udaipur_bundle_v2": manifest["bundle_v2"],
    }
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for version, hashes in versions.items():
            restore(ROOT / "artifacts/research" / version, root / version, hashes)
        old, current = versions
        (root / current / "candidate.joblib").write_bytes(b"simulated damage")
        start = time.perf_counter()
        target = root / "recovered"
        try:
            restore(root / current, target, versions[current])
        except ValueError:
            if target.exists():
                raise RuntimeError("Published damaged files")
        else:
            raise RuntimeError("Missed model corruption")
        restore(root / old, target, versions[old])
        verified = check_bundle(target, versions[old])
        elapsed = time.perf_counter() - start
        return {
            "scope": "Temporary research bundles only, no live registry changes",
            "corruption_refused": True,
            "recovered_version": old,
            "matching_hashes": verified,
            "seconds": elapsed,
            "within_600s": elapsed < 600,
        }


if __name__ == "__main__":
    print(json.dumps(drill(), indent=2))
