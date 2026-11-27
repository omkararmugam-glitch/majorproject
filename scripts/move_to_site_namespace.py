"""One-off: move per-site artifacts into ``artifacts/sites/<site_id>/`` and prove every file is byte-identical.

    artifacts/models/<site_id>/*      -> artifacts/sites/<site_id>/*          (every registered site)
    artifacts/model_comparison.md     -> artifacts/sites/hit_2010/model_comparison.md
    artifacts/figures/*               -> artifacts/sites/hit_2010/figures/*

``artifacts/evaluation/`` is not touched. Each file is hashed (SHA-256) before the move and again at its new path;
any mismatch aborts. The record is written to ``artifacts/sites/MOVE_SHA256.json``. Idempotent: a second run finds
nothing to move and leaves the record as it is.

Run from the project root:  python scripts/move_to_site_namespace.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
SITES = ART / "sites"
RECORD = SITES / "MOVE_SHA256.json"
DEFAULT_SITE = "hit_2010"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tree_hashes(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)).replace("\\", "/"): sha256(p) for p in sorted(root.rglob("*")) if p.is_file()}


def plan() -> list[tuple[Path, Path]]:
    moves: list[tuple[Path, Path]] = []
    models = ART / "models"
    if models.exists():
        for site in sorted(p for p in models.iterdir() if p.is_dir()):
            moves += [(f, SITES / site.name / f.relative_to(site)) for f in sorted(site.rglob("*")) if f.is_file()]
    cmp_md = ART / "model_comparison.md"
    if cmp_md.exists():
        moves.append((cmp_md, SITES / DEFAULT_SITE / "model_comparison.md"))
    figures = ART / "figures"
    if figures.exists():
        moves += [(f, SITES / DEFAULT_SITE / "figures" / f.relative_to(figures))
                  for f in sorted(figures.rglob("*")) if f.is_file()]
    return moves


def tracked(p: Path) -> bool:
    r = subprocess.run(["git", "ls-files", "--error-unmatch", str(p.relative_to(ROOT))], cwd=ROOT,
                       capture_output=True)
    return r.returncode == 0


def main() -> int:
    moves = plan()
    if not moves:
        print("nothing to move")
        return 0
    evaluation_before = tree_hashes(ART / "evaluation")
    clashes = [str(dst) for _, dst in moves if dst.exists()]
    if clashes:
        print("refusing: destination exists:", *clashes, sep="\n  ")
        return 1
    rows = []
    for src, dst in moves:
        before = sha256(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if tracked(src):
            subprocess.run(["git", "mv", str(src.relative_to(ROOT)), str(dst.relative_to(ROOT))], cwd=ROOT,
                           check=True)
        else:
            shutil.move(str(src), str(dst))
        after = sha256(dst)
        if after != before:
            print(f"HASH MISMATCH {src} -> {dst}: {before} != {after}")
            return 1
        rows.append({"from": str(src.relative_to(ROOT)).replace("\\", "/"),
                     "to": str(dst.relative_to(ROOT)).replace("\\", "/"), "sha256_before": before,
                     "sha256_after": after, "bytes": dst.stat().st_size, "identical": True})
    for d in (ART / "models", ART / "figures"):          # remove the now-empty source directories
        if d.exists() and not any(p.is_file() for p in d.rglob("*")):
            shutil.rmtree(d)
    if tree_hashes(ART / "evaluation") != evaluation_before:
        print("artifacts/evaluation changed during the move")
        return 1
    RECORD.write_text(json.dumps({
        "moved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": len(rows), "all_identical": all(r["identical"] for r in rows),
        "evaluation_untouched": True, "evaluation_files_checked": len(evaluation_before),
        "moves": rows}, indent=2) + "\n", encoding="utf-8")
    print(f"moved {len(rows)} files, all byte-identical; record: {RECORD.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
