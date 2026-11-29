"""Section 1 audit: grep the tree for single-dataset numbers and names, at a base revision and in the working tree.

Usage:  python scripts/automatic/audit.py [BASE_REV]       (default b95aaba, this branch's base)
Writes artifacts/automatic/audit_hits.json: every hit (file, line, text) before and after. The classification of each
hit (PHYSICS / FITTED / CONFIG / provenance text) and where it moved is in artifacts/automatic/REPORT.md section 1.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCOPE = ("src", "app", "api", "configs", "scripts")
EXCLUDE = ("scripts/prediction_v2/", "scripts/live_sites/write_report", "scripts/cleaning/write_report",
           "scripts/automatic/")
PATTERNS = {
    "literal": r"0\.430|0\.0043|4\.66|8\.08|18581|18,581|\b341\b|\b1087\b|\b0\.96\b|\b0\.88\b|\b0\.79\b|hit_2010|\bHIT\b",
    "irradiance vs 100": r"(irradiance|IRRADIANCE|\bGt\b|\bgt\b|ghi|poa)[^\n]{0,30}(>=|<=|>|<) ?100(\.0)?\b",
    "hour vs 6/18": r"hour[^\n]{0,25}(\b6\b|\b18\b)|\(6, ?18\)|range\(6, ?1[89]\)|\b06[-–]18\b",
    "flag-rate 15 / 0.15": r"(FLAG|flag)[^\n]{0,40}(\b0\.15\b|\b15 ?%)",
    "day / month count 90 / 3": r"\b90\b[^\n]{0,15}(day|DAY)|\b3\b ?(month|MONTH)",
    "single-site CFG field": r"CFG\.(RATED_CAPACITY_W|PMAX_BOUNDS|RATIO_HARD_MAX|SITE_LATITUDE_DEG|SITE_LONGITUDE_DEG|"
                             r"ARRAY_TILT_DEG|SITE_UTC_OFFSET_HOURS|GT_BOUNDS|INVERSION_\w+|DEFAULT_SITE_ID|"
                             r"bounds_by_column)",
}


def files_at(rev: str | None) -> dict[str, str]:
    if rev is None:
        return {str(p.relative_to(ROOT)).replace("\\", "/"): p.read_text(encoding="utf-8", errors="replace")
                for d in SCOPE for p in (ROOT / d).rglob("*") if p.suffix in (".py", ".json") and p.is_file()}
    names = subprocess.run(["git", "ls-tree", "-r", "--name-only", rev, *SCOPE], cwd=ROOT, capture_output=True,
                           text=True, check=True).stdout.split()
    return {n: subprocess.run(["git", "show", f"{rev}:{n}"], cwd=ROOT, capture_output=True, text=True,
                              encoding="utf-8", errors="replace").stdout
            for n in names if n.endswith((".py", ".json"))}


def hits(files: dict[str, str]) -> dict[str, list]:
    out = {k: [] for k in PATTERNS}
    for f, text in sorted(files.items()):
        if f.startswith(EXCLUDE):
            continue
        for i, line in enumerate(text.splitlines(), 1):
            for k, p in PATTERNS.items():
                if re.search(p, line):
                    out[k].append({"file": f, "line": i, "text": line.strip()[:160]})
    return out


if __name__ == "__main__":
    base = sys.argv[1] if len(sys.argv) > 1 else "b95aaba"
    before, after = hits(files_at(base)), hits(files_at(None))
    res = {"base_rev": base, "counts_before": {k: len(v) for k, v in before.items()},
           "counts_after": {k: len(v) for k, v in after.items()}, "before": before, "after": after}
    (ROOT / "artifacts" / "automatic" / "audit_hits.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({"before": res["counts_before"], "after": res["counts_after"]}, indent=1))
