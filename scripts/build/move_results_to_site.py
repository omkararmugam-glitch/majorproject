"""B1 second stage: the frozen site's results JSON into its own namespace, every file proven byte-identical.

    artifacts/results/{conditional_*,forecast_h*,physics_validation,tier2,learning_curve}.json
    artifacts/results/cv_expanding/*                    -> artifacts/sites/hit_2010/results/...
    artifacts/site_inference.json                       -> artifacts/sites/hit_2010/site_inference.json
    artifacts/results/sites/<site_id>/*                 -> artifacts/sites/<site_id>/results/*

What stays in ``artifacts/results/`` is not site data: the question-answering system's own evaluation runs (retrieval,
phase 5-7 dev runs, verifier specificity, ablation baselines, the phase 4 walkthrough) and the schema detector's
generalisation checks over modified copies. ``artifacts/evaluation/`` is never touched; its tree hash is checked
before and after. Each file is hashed (SHA-256) before the move and at its new path; a mismatch aborts.
Record: ``artifacts/build/move_results_sha256.json``. Idempotent: a second run finds nothing to move.

Run from the project root:  python scripts/build/move_results_to_site.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"
RES = ART / "results"
SITES = ART / "sites"
FROZEN = "hit_2010"           # the frozen evaluation's site: these files are facts about its record
RECORD = ART / "build" / "move_results_sha256.json"
SITE_FILES = ("conditional_env.json", "conditional_env_solar.json", "conditional_env_time.json",
              "conditional_env_time_solar.json", "forecast_h10.json", "forecast_h10_solar.json", "forecast_h30.json",
              "forecast_h30_solar.json", "forecast_h60.json", "forecast_h60_solar.json", "physics_validation.json",
              "tier2.json", "learning_curve.json")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(f"{p.relative_to(root).as_posix()}:{sha256(p)}\n".encode())
    return h.hexdigest()


def plan() -> list[tuple[Path, Path]]:
    dst = SITES / FROZEN / "results"
    moves = [(RES / f, dst / f) for f in SITE_FILES if (RES / f).exists()]
    cv = RES / "cv_expanding"
    if cv.exists():
        moves += [(f, dst / "cv_expanding" / f.relative_to(cv)) for f in sorted(cv.rglob("*")) if f.is_file()]
    if (ART / "site_inference.json").exists():
        moves.append((ART / "site_inference.json", SITES / FROZEN / "site_inference.json"))
    other = RES / "sites"
    if other.exists():
        for site in sorted(p for p in other.iterdir() if p.is_dir()):
            moves += [(f, SITES / site.name / "results" / f.relative_to(site)) for f in sorted(site.rglob("*"))
                      if f.is_file()]
    return moves


def main() -> int:
    moves = plan()
    if not moves:
        print("nothing to move")
        return 0
    eval_before = tree_hash(ART / "evaluation")
    out = []
    for src, dst in moves:
        if dst.exists():
            raise SystemExit(f"{dst} exists: refusing to overwrite")
        before = sha256(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        after = sha256(dst)
        if before != after:
            raise SystemExit(f"hash changed moving {src} -> {dst}")
        out.append({"from": src.relative_to(ROOT).as_posix(), "to": dst.relative_to(ROOT).as_posix(),
                    "sha256_before": before, "sha256_after": after, "bytes": dst.stat().st_size,
                    "identical": True})
    for d in (RES / "cv_expanding", RES / "sites"):
        if d.exists() and not any(d.rglob("*.*")):
            shutil.rmtree(d)
    eval_after = tree_hash(ART / "evaluation")
    rec = {"moved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "files": len(out),
           "all_identical": all(m["identical"] for m in out), "evaluation_tree_sha256_before": eval_before,
           "evaluation_tree_sha256_after": eval_after, "evaluation_untouched": eval_before == eval_after,
           "moves": out}
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in rec.items() if k != "moves"}, indent=1))
    return 0 if rec["all_identical"] and rec["evaluation_untouched"] else 1


if __name__ == "__main__":
    sys.exit(main())
