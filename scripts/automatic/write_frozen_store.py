"""Write artifacts/sites/<site_id>/fitted_parameters.json for a site whose parameters were fitted BEFORE the store existed.

Usage:  python scripts/automatic/write_frozen_store.py hit_2010

Every value is read from that site's own artifacts (site.json, its cleaning report, its frozen rule set, its model
sidecars) or, for the cleaning limits its frozen rule version v1 ran with, transcribed from src/config.py as it stood
at commit b95aaba, where those values were single-site constants. After this script, the cleaner reads them from the
store (src.cleaning.record.frozen_limits) and no code path reads them as a default for any other dataset.

The irradiance, temperature and wind bounds of v1 are NOT carried over: they are replaced by PHYSICS (src.physics) and
the per-timestamp standards limits (src.qc). On this site's record both the old fixed bounds and the standards bounds
flag 0 of 18,581 rows (artifacts/automatic/frozen_equivalence.json), so its cleaned output is unchanged byte for byte.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src import physics as PH  # noqa: E402
from src.config import CFG  # noqa: E402
from src.fitted import FittedStore  # noqa: E402
from src.registry import site_dir  # noqa: E402

SOURCE_COMMIT = "b95aaba"


def main(site_id: str) -> None:
    d = site_dir(site_id)
    site = json.loads((d / "site.json").read_text(encoding="utf-8"))
    rules = json.loads((CFG.MODELS_DIR.parent / "cleaning" / "rules_v1.json").read_text(encoding="utf-8"))
    report = json.loads(CFG.CLEANING_REPORT_JSON.read_text(encoding="utf-8"))
    dom = next(n["derived_domain"] for n in report["notes"] if n.get("rule") == "validity_domain")
    phys = json.loads((d / "pvwatts_physics.json").read_text(encoding="utf-8"))
    perf = json.loads((d / "conditional_env_time.json").read_text(encoding="utf-8"))
    version = f"{site_id}: {CFG.RAW_PATH.name} [sheet {CFG.SHEET_NAME}], {report['rows_in']} rows"
    s = FittedStore(site_id, version)
    cfg_src = f"src/config.py at {SOURCE_COMMIT} (single-site constant before the store existed)"

    s.put("rated_capacity_w", site["rated_capacity_w"], method="ASSUMED from the module designation "
          f"{site.get('module')} (capacity ladder rung 1, stated)", n_rows=0, derived_from=f"{site_id}/site.json",
          rung="stated")
    s.put("location", {k: site[k] for k in ("latitude", "longitude", "tilt", "azimuth", "utc_offset_hours")},
          method="inferred from the clear-day envelope and ERA5 weather correlation (artifacts/site_inference.md)",
          n_rows=0, derived_from="artifacts/site_inference.json", rung="inferred from the irradiance envelope")
    s.put("irradiance_kind", "poa", method="inferred: tilt 33 deg fits the envelope better than horizontal",
          n_rows=0, derived_from="artifacts/site_inference.json", rung="inferred")
    s.put("clear_sky_tolerance", rules["clear_sky_tolerance"]["value"], method=rules["clear_sky_tolerance"]["derivation"],
          n_rows=rules["clear_sky_tolerance"]["n_rows"], derived_from="artifacts/cleaning/rules_v1.json")
    s.put("validity_domain", dom, method="min / max of each input over trainable rows",
          n_rows=report["rows_trainable"], derived_from="data/processed/cleaning_report.json")
    s.put("temp_coefficient_physics_chain", phys.get("temp_coefficient"), method="PVWatts class default used by "
          "this site's physics chain", n_rows=0, derived_from=f"{site_id}/pvwatts_physics.json")
    s.put("performance_model_test_mae_w", perf["test_metrics"]["mae"] if "test_metrics" in perf else None,
          method="whole-day hold-out of this site's record", n_rows=0, derived_from=f"{site_id}/conditional_env_time.json")
    s.put("physics_chain_test_mae_w", (phys.get("test_metrics") or {}).get("mae"),
          method="whole-day hold-out of this site's record", n_rows=0, derived_from=f"{site_id}/pvwatts_physics.json")
    s.put("daylight_window", {"daylight_hours": list(range(8, 18)), "file_prefiltered_at_w_m2": dom["irradiance"]["min"]},
          method="the record holds only rows above its pre-filter (min irradiance in the file), so its window is the "
                 "file's own", n_rows=report["rows_in"], derived_from="data/processed/cleaning_report.json")
    s.put("cleaning_limits", {
        "rule_version": "v1 (frozen: the Phase 7 evaluation ran on it)",
        "rated_capacity_w": 205.0, "power_bounds": [0.0, 300.0],     # the frozen v1 values, as written to its store
        "ratio_hard_max": CFG.RATIO_HARD_MAX,
        "bounds": {k: list(v) for k, v in PH.bounds().items()},
        "sampling_minutes": float(CFG.SAMPLING_MINUTES),
        "inversion_hours": {"legit": list(CFG.INVERSION_LEGIT_HOURS), "midday": list(CFG.INVERSION_MIDDAY_HOURS)},
        "power_quantum_w": CFG.PMAX_QUANTUM_W, "flag_rate_policy": "abort"},
        method="the limits this site's frozen rule version v1 ran with; non-power bounds replaced by src.physics "
               "(0 rows differ)", n_rows=report["rows_in"], derived_from=cfg_src)
    p = s.save(d)
    # where this site's cleaned record lives (src.site_data.load_site_clean): the frozen record predates per-site dirs
    site.update(clean_record=str(CFG.CLEAN_PARQUET.relative_to(CFG.MODELS_DIR.parents[1])).replace("\\", "/"),
                clean_mapping=str(CFG.CLEAN_MAPPING_JSON.relative_to(CFG.MODELS_DIR.parents[1])).replace("\\", "/"),
                measured_record=True, physics_chain_validated_on_own_holdout=True,
                # how evidence names this site: the exact wording the frozen evaluation's cached prompts used
                evidence_labels={"record": "the 2010 data", "dataset": "the cleaned 2010 dataset", "model_suffix": ""},
                # this site's context-aware calibration set (prediction v2): what A7 and the ESS map read
                context_calibration={"calibration": "artifacts/prediction_v2/calibration_performance.parquet",
                                     "selection": "artifacts/prediction_v2/selection.json"},
                validity_domain=dom,
                state="VALIDATED",
                state_evidence={"reason": "own crossover reached on its own held-out days: trained performance model "
                                          "beats its PVWatts chain (Part A learning curve, artifacts/learning_curve.md)"})
    (d / "site.json").write_text(json.dumps(site, indent=2, ensure_ascii=False), encoding="utf-8")
    print(p)


if __name__ == "__main__":
    main(sys.argv[1])
