"""The frozen, versioned parameter set of the inference-path stage (``artifacts/cleaning/rules_v1.json``).

The stage is a pure function of the incoming rows plus this file. Nothing is fitted at inference time: the one fitted
value (the clear-sky tolerance) was derived once from the 341 measured days by ``derive_v1`` and is loaded thereafter.
``derive_v1`` refuses to overwrite an existing version: a new rule set is a new version.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.config import CFG, PROJECT_ROOT

RULES_DIR = PROJECT_ROOT / "artifacts" / "cleaning"
VERSION = "v1"
TOLERANCE_QUANTILE = 0.999
TOLERANCE_MIN_CLEARSKY_W = 200.0


def path(version: str = VERSION) -> Path:
    return RULES_DIR / f"rules_{version}.json"


@lru_cache(maxsize=4)
def load(version: str = VERSION) -> dict:
    p = path(version)
    if not p.exists():
        raise FileNotFoundError(f"cleaning rule set {p} is missing: derive it once with src.cleaning.rules.derive_v1")
    return json.loads(p.read_text(encoding="utf-8"))


def derive_v1() -> dict:
    """Derive the clear-sky tolerance once from the measured record and write rules_v1.json (never overwrites)."""
    p = path(VERSION)
    if p.exists():
        raise FileExistsError(f"{p} exists: a frozen rule set is never re-derived; create a new version instead")
    from src.cleaning.record import load_clean
    from src.cleaning.provenance import assert_training
    from src.solar import solar_features
    df = load_clean()
    assert_training(df, where="clear-sky tolerance derivation")            # measured rows only
    from src.registry import site_geometry
    sf = solar_features(df[CFG.TIME_COL].to_numpy(), gt=df["irradiance"].to_numpy(float),
                        **site_geometry(CFG.FROZEN_EVALUATION_SITE_ID))
    cs = sf["clearsky_poa"].to_numpy()
    ok = cs >= TOLERANCE_MIN_CLEARSKY_W
    k = df["irradiance"].to_numpy(float)[ok] / cs[ok]
    tol = float(np.quantile(k, TOLERANCE_QUANTILE))
    derived_domain = json.loads(CFG.CLEANING_REPORT_JSON.read_text(encoding="utf-8"))
    dd = next(n["derived_domain"] for n in derived_domain["notes"] if n.get("rule") == "validity_domain")
    rules = {
        "version": VERSION, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "clear_sky_tolerance": {
            "value": round(tol, 4), "applies_to": "clear-sky index (irradiance / clear-sky irradiance); above it a row "
                                                  "is FLAGGED (cloud-edge enhancement is real), never capped",
            "derivation": f"the {TOLERANCE_QUANTILE:.1%} quantile of measured Gt / clear-sky POA (Ineichen, Linke "
                          f"{CFG.LINKE_TURBIDITY}, inferred hit_2010 geometry) over every row of the 341-day record "
                          f"with clear-sky POA >= {TOLERANCE_MIN_CLEARSKY_W:g} W/m2",
            "n_rows": int(ok.sum()), "max_observed": round(float(k.max()), 4), "median": round(float(np.median(k)), 4)},
        "physical": {
            "irradiance_negative": "clamp to 0 and flag (twilight artefact of reanalysis and satellite)",
            "ghi_above_extraterrestrial": "quarantine (physically impossible); reference = extraterrestrial normal "
                                          "irradiance x cos(zenith), zenith < 90 deg",
            # v1's own values, as frozen in artifacts/cleaning/rules_v1.json (applied to the frozen site only:
            # src.cleaning.stage gives every other site the PHYSICS records)
            "temp_air_c": [-10.0, 60.0], "wind_speed_m_s": [0.0, 40.0], "cloud_cover_pct": [0.0, 100.0],
            "out_of_range": "quarantine, never clamp"},
        "domain": {
            "night": "solar elevation <= 0 deg: kept in the archive, excluded from every metric and baseline",
            "irradiance_min_w_m2": dd["irradiance"]["min"],
            "irradiance_min_source": "data-derived validity domain of the 2010 record (min Gt over trainable rows; "
                                     "cleaning_report.json), replacing the inherited Gt >= 100 shape",
            "below_domain": "kept, excluded from every metric and baseline"},
        "gaps": {"max_impute_steps": 1, "method": "linear in time between the two neighbouring valid hourly values",
                 "provenance": "IMPUTED", "longer": "left missing (rows quarantined as gap); a missing target -> A8",
                 "note": "no weather gap-fill existed before this layer; the only earlier gap-fill "
                         "(predict.reconstruct_null_targets) is model output, i.e. PREDICTED, and barred from training"},
        "satellite": {"null_at_high_zenith": "drop, never impute", "high_zenith_deg": 80.0},
        "structural": {"timestamps": "UTC", "averaging": "explicit per source (instant | preceding_hour), recorded",
                       "dedupe_key": ["source", "target_time_utc", "issue_time_utc"],
                       "grid_cell_change": "a new series (series_id changes), never a continuation"},
        "a8": {"code": "A8_INPUT_DATA_REJECTED", "reject_if_target_missing": True,
               "max_quarantined_fraction_of_window": 0.25,
               "meaning": "the data this prediction would rest on did not survive cleaning; may resolve on a refetch "
                          "(unlike A1, a requested input outside the physical domain)"},
        "carried_from_2010_record": ["null_target (all electrical columns null together)", "ratio_low and ratio_high "
                                     "(temperature-conditioned power/irradiance; binned-median lookup, not a model)",
                                     "bound_violation", "temp_inversion_midday", "stuck_sensor"],
        "never_references_model_output": True,
    }
    RULES_DIR.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rules, indent=2), encoding="utf-8")
    load.cache_clear()
    return rules
