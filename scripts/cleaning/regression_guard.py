"""Regression guard for the 2010 HIT record: re-clean it from the raw workbook and compare with what is recorded.

Checks, each against a committed file (never a number typed here):
  * content SHA-256 of the re-cleaned record == artifacts/cleaning/equivalence_after_move.json; the parquet FILE
    SHA-256 (against the same record and the committed data/processed/clean_dataset.parquet) is printed as INFO and
    never fails the guard: pyarrow stamps its version into the file, so it changes with pyarrow, not with the data;
  * rows x columns == the same file;
  * quarantine counts by reason == artifacts/cleaning/audit.json (measured_2010_record.quarantined_by_reason);
  * hit_2010's recorded held-out MAE: the committed conditional_env_time model and the PVWatts chain, re-scored on
    the re-cleaned record's whole-day hold-out, == artifacts/sites/hit_2010/conditional_env_time.json and
    pvwatts_physics.json (test_metrics.mae and n).

The figures the request states (18,581 x 16, 626 quarantined, 4.68 W vs 8.08 W) are checked as well, as a second
line: if a recorded file is ever rewritten, the guard fails instead of silently following it.

Exit status 1 on any difference, with every failing line printed.

    python scripts/cleaning/regression_guard.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

STATED = {"rows": 18581, "columns": 16, "quarantined": 626, "model_mae_w": 4.68, "physics_mae_w": 8.08}
MAE_ABS_TOL = 1e-9          # re-scoring the same model on the same rows is deterministic


def _json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def run() -> list[dict]:
    """Every check as ``{"check", "expected", "got", "ok", "source"}``."""
    import numpy as np
    import pandas as pd
    import joblib

    from src.cleaning.equivalence import content_sha256, file_sha256
    from src.cleaning.provenance import Provenance, tag
    from src.cleaning.record import clean_mapping, frozen_clean
    from src.config import CFG
    from src.features import build_conditional_matrix
    from src.ingest import check_bundled_mapping, load_raw, prepare
    from src.physics_model import pvwatts_power
    from src.schema import AMBIENT_TEMP, IRRADIANCE, WIND_SPEED
    from src.splits import holdout_days

    eq = _json("artifacts/cleaning/equivalence_after_move.json")
    audit = _json("artifacts/cleaning/audit.json")["sources"]["measured_2010_record"]
    model_rec = _json("artifacts/sites/hit_2010/conditional_env_time.json")
    phys_rec = _json("artifacts/sites/hit_2010/pvwatts_physics.json")

    raw = load_raw(use_cache=False)                         # the raw workbook, not the interim cache
    mapping = check_bundled_mapping(raw)
    df, _ = prepare(raw, mapping)
    out, _ = frozen_clean(df, mapping, "hit_2010")
    fresh = mapping.rename_to_source(out)
    tmp = Path(tempfile.mkdtemp()) / "clean_dataset.parquet"
    fresh.to_parquet(tmp, index=False)

    checks: list[dict] = []

    def add(name, expected, got, source, ok=None, info=False):
        checks.append({"check": name, "expected": expected, "got": got, "source": source,
                       "ok": bool(expected == got) if ok is None else bool(ok), "info": info})

    # INFORMATIONAL: the parquet writer stamps its own version into the file (created_by), so the file hash changes
    # with pyarrow while the data does not (docs/PYTHON_3_14_MIGRATION.md). The content SHA-256 below is the check.
    add("file SHA-256", eq["layer_file_sha256"], file_sha256(tmp), "equivalence_after_move.json", info=True)
    add("file SHA-256 == committed parquet", file_sha256(CFG.CLEAN_PARQUET), file_sha256(tmp),
        "data/processed/clean_dataset.parquet", info=True)
    add("content SHA-256", eq["layer_content_sha256"], content_sha256(fresh), "equivalence_after_move.json")
    add("rows", eq["rows"], len(fresh), "equivalence_after_move.json")
    add("columns", eq["columns"], len(fresh.columns), "equivalence_after_move.json")
    flags = fresh["quality_flag"].fillna("")
    got_q = {k: int(v) for k, v in flags[flags != ""].value_counts().items()}
    want_q = {k: int(v) for k, v in audit["quarantined_by_reason"].items()}
    for reason in sorted(set(got_q) | set(want_q)):
        add(f"quarantined: {reason}", want_q.get(reason, 0), got_q.get(reason, 0), "audit.json")
    add("quarantined: total", sum(want_q.values()), sum(got_q.values()), "audit.json")

    canon = tag(clean_mapping().rename_to_canonical(pd.read_parquet(tmp)), Provenance.MEASURED)
    _, test_idx = holdout_days(canon)
    tr = canon.loc[canon["is_trainable"]]
    test = tr.loc[tr.index.intersection(test_idx)]
    X, y, _ = build_conditional_matrix(test, "env_time")
    model = joblib.load(ROOT / "artifacts/sites/hit_2010/conditional_env_time.joblib")
    m_mae = float(np.mean(np.abs(model.predict(X[model_rec["features"]]) - y.to_numpy(float))))
    pred, _ = pvwatts_power(test[IRRADIANCE], test[AMBIENT_TEMP], test[WIND_SPEED], phys_rec["rated_capacity_w"])
    p_mae = float(np.mean(np.abs(pred - test[CFG.TARGET].to_numpy(float))))
    want_m, want_p = model_rec["test_metrics"], phys_rec["test_metrics"]
    add("held-out rows (n)", want_m["n"], len(test), "conditional_env_time.json")
    add("hit_2010 model MAE (W)", want_m["mae"], m_mae, "conditional_env_time.json",
        ok=abs(want_m["mae"] - m_mae) <= MAE_ABS_TOL)
    add("hit_2010 PVWatts MAE (W)", want_p["mae"], p_mae, "pvwatts_physics.json",
        ok=abs(want_p["mae"] - p_mae) <= MAE_ABS_TOL)
    add("model beats PVWatts", True, m_mae < p_mae, "both")

    # the stated figures, as a second line
    add("stated rows", STATED["rows"], len(fresh), "request")
    add("stated columns", STATED["columns"], len(fresh.columns), "request")
    add("stated quarantined", STATED["quarantined"], sum(got_q.values()), "request")
    add("stated model MAE (2 dp)", STATED["model_mae_w"], round(m_mae, 2), "request")
    add("stated PVWatts MAE (2 dp)", STATED["physics_mae_w"], round(p_mae, 2), "request")
    return checks


def main() -> int:
    checks = run()
    w = max(len(c["check"]) for c in checks)
    for c in checks:
        e, g = c["expected"], c["got"]
        if isinstance(e, float) or isinstance(g, float):
            e, g = f"{e:.12g}", f"{g:.12g}"
        if c.get("info"):
            print(f"INFO  {c['check']:<{w}}  expected {e}  got {g}  [{c['source']}] "
                  f"({'matches' if c['ok'] else 'differs'}; informational: changes with the pyarrow version)")
            continue
        print(f"{'PASS' if c['ok'] else 'FAIL'}  {c['check']:<{w}}  expected {e}  got {g}  [{c['source']}]")
    bad = [c for c in checks if not c["ok"] and not c.get("info")]
    if bad:
        print(f"\nREGRESSION: {len(bad)} of {len(checks)} checks differ from the record. Do not commit.",
              file=sys.stderr)
        return 1
    n_info = sum(1 for c in checks if c.get("info"))
    print(f"\nall {len(checks) - n_info} checks match the record ({n_info} informational)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
