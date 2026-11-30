"""B3: grep for single-dataset numbers, at a base revision and now, and classify every hit that remains.

Patterns are the prompt's list (scripts/automatic/audit.py, reused), plus the single-site CFG fields. Classification
is by rule, first match wins; the rule that matched is recorded with each hit. Writes artifacts/build/audit_numbers.json.

    python scripts/build/audit_numbers.py [BASE_REV]        (default 7a3de71, the production head this branch left)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "automatic"))
import audit as A  # noqa: E402

A.PATTERNS["single-site CFG field"] = (r"CFG\.(RATED_CAPACITY_W|PMAX_BOUNDS|GT_BOUNDS|TAMB_BOUNDS|WS_BOUNDS|"
                                       r"TEMP_MID_BOUNDS|SITE_LATITUDE_DEG|SITE_LONGITUDE_DEG|ARRAY_TILT_DEG|"
                                       r"ARRAY_AZIMUTH_DEG|SITE_UTC_OFFSET_HOURS|SITE_ALTITUDE_M|DEFAULT_SITE_ID|"
                                       r"bounds_by_column)")
A.EXCLUDE = A.EXCLUDE + ("scripts/build/",)

# (rule name, test(hit) -> bool, class, where it lives / why it stays)
RULES = [
    ("comment or docstring", lambda h: h["text"].lstrip().startswith(("#", '"""', "*", "``")) or
     re.match(r"^[A-Za-z(`'\"].*[^=]$", h["text"]) and "=" not in h["text"].split("#")[0] and
     not h["text"].rstrip().endswith((")", ":")),
     "PROVENANCE TEXT", "describes the frozen record where it is about that record; no value is read from it"),
    ("frozen-site identifier", lambda h: "FROZEN_EVALUATION_SITE_ID" in h["text"] or "BENCHMARK_SITE_ID" in h["text"],
     "CONFIG", "names the one site the frozen evaluation and benchmark were written about (src/config.py)"),
    ("frozen raw file / mapping path", lambda h: any(s in h["text"] for s in ("HIT-data.xlsx", "SHEET_NAME",
                                                                            "hit_2010_mapping", "hit_2010\" /")),
     "CONFIG", "path of the frozen evaluation's own raw file, reviewed mapping and report directory"),
    ("reviewed mapping file", lambda h: h["file"].startswith("configs/"),
     "PROVENANCE", "configs/hit_2010_mapping.json: the frozen file's reviewed column mapping (row counts are facts "
                   "about that file)"),
    ("frozen v1 rule set", lambda h: h["file"] == "src/config.py" and "ABORT_FLAGGED_FRACTION" in h["text"],
     "CONFIG (frozen v1 only)", "the 15 % abort runs only in the frozen v1 rule set (flag_rate_policy 'abort'); "
                                "uploads use ASSESS"),
    ("persisted enum", lambda h: "gt_below_100" in h["text"],
     "PROVENANCE", "enum value persisted in the frozen evaluation's traces; renaming it would break them"),
    ("frozen-evaluation script", lambda h: h["file"].startswith(("scripts/run_checkpoint", "scripts/run_tier2",
                                                                 "scripts/live_sites/", "scripts/cleaning/",
                                                                 "scripts/production/samples", "scripts/move_to",
                                                                 "scripts/run_site_inference", "scripts/run_schema",
                                                                 "scripts/train_site", "scripts/build_benchmark",
                                                                 "scripts/check_kb", "src/tier2.py",
                                                                 "src/learning_curve.py")),
     "PROVENANCE", "a script or report about the frozen evaluation's record; values it prints are facts about it"),
    ("API example body", lambda h: h["file"] == "api/schemas.py",
     "PROVENANCE", "OpenAPI example requests name their site, because a request must name one"),
    ("page layout literal", lambda h: h["file"] == "app/components/export.py",
     "NOT A DATASET VALUE", "0.96 is a figure-text position in the PDF export"),
    ("ingestion CONFIG", lambda h: "INVERSION_AFTER_SUNRISE_HOURS" in h["text"],
     "CONFIG", "a method choice in src/config.py, the same for every dataset"),
    ("main-graph text (frozen)", lambda h: h["file"] == "src/abstain.py",
     "PROVENANCE TEXT (main graph, unchanged)", "A1's user-facing description; the check itself reads each model's "
                                                "derived validity_domain. The main graph is not edited (C9 rule 2)"),
    ("frozen v1 rule record text", lambda h: h["file"] == "src/cleaning/rules.py",
     "PROVENANCE TEXT", "description stored in the frozen v1 rule record (derive_v1 refuses to run again)"),
    ("module docstring", lambda h: h["file"] in ("src/weather/client.py", "src/evaluate.py"),
     "PROVENANCE TEXT", "docstring describing the frozen record"),
    ("machine timing", lambda h: "479 s for 18,581 rows" in h["text"],
     "CONFIG", "CFG.TRAIN_SECONDS_PER_1000_ROWS: this machine's speed, for the training-time estimate only"),
]


def classify(h: dict) -> dict:
    for name, test, cls, where in RULES:
        try:
            if test(h):
                return {**h, "class": cls, "rule": name, "where": where}
        except Exception:  # noqa: BLE001
            continue
    return {**h, "class": "UNCLASSIFIED", "rule": None, "where": None}


if __name__ == "__main__":
    base = sys.argv[1] if len(sys.argv) > 1 else "7a3de71"
    before, after = A.hits(A.files_at(base)), A.hits(A.files_at(None))
    classified = {k: [classify(h) for h in v] for k, v in after.items()}
    res = {"base_rev": base, "counts_before": {k: len(v) for k, v in before.items()},
           "counts_after": {k: len(v) for k, v in after.items()},
           "classes_after": {}, "after": classified, "before": before}
    for v in classified.values():
        for h in v:
            res["classes_after"][h["class"]] = res["classes_after"].get(h["class"], 0) + 1
    (ROOT / "artifacts" / "build" / "audit_numbers.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("counts_before", "counts_after", "classes_after")}, indent=1))
    for k, v in classified.items():
        for h in v:
            if h["class"] == "UNCLASSIFIED":
                print("UNCLASSIFIED", k, h["file"], h["line"], h["text"][:110])
