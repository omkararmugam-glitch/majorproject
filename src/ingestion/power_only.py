"""Tier T0, power only: what a file with no irradiance column can honestly support.

Without irradiance there is no physical check of power (every one compares power with the light that produced it),
no performance model and no PVWatts chain. What remains, and is run:

* the structural intake (timestamps, duplicates, sentinels, units, scattered nulls): ``src.cleaning.intake``, unchanged;
* PHYSICS bounds that need no irradiance: power below 0 (quarantined, ``bound_violation:power``);
* a stale-value check on power (pvanalytics ``gaps.stale_values_diff``, its own default window): runs of identical
  NON-ZERO readings are a stuck logger, not a plant (quarantined, ``stuck_sensor``);
* daylight: solar elevation above 0 when the FILE states coordinates; otherwise the rows where power is above the
  record's own noise floor (the low quantile ladder below), named as such;
* a capacity PROPOSAL (the record's own high power quantile), never used for a number until a person confirms it.

Every output that needs irradiance is refused by the tier record (``src.ingestion.tiers``), never computed.
No value here comes from another dataset.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from src.config import CFG
from src.contracts import CleaningReport
from src.schema import POWER, TIMESTAMP

FLAG, TRAINABLE = "quality_flag", "is_trainable"


def daylight(can: pd.DataFrame, raw: pd.DataFrame, minutes: Optional[float]) -> tuple[dict, pd.Series]:
    """(rung record, daylight mask). Rung 1: solar elevation > 0 at coordinates stated in the file (with its clock
    offset when stated; else the file's naive clock read as local solar-mean time, stated). Rung 2: power above the
    record's noise floor: the 5th percentile of strictly positive readings (a record-derived floor, not a constant)."""
    from src.ingestion.ladders import LAT_ALIASES, LON_ALIASES, _const
    lat, lon = _const(raw, LAT_ALIASES), _const(raw, LON_ALIASES)
    t = pd.to_datetime(can[TIMESTAMP])
    if lat is not None and lon is not None:
        import pvlib
        idx = pd.DatetimeIndex(t)
        # a naive clock: read as local mean time at that longitude (UTC = local - lon/15 h); stated, not hidden
        utc = idx - pd.to_timedelta(lon / 15.0, unit="h") if idx.tz is None else idx.tz_convert("UTC").tz_localize(None)
        el = pvlib.solarposition.get_solarposition(pd.DatetimeIndex(utc).tz_localize("UTC"), lat, lon)["elevation"]
        mask = pd.Series(el.to_numpy() > 0, index=can.index)
        return ({"ladder": "daylight window", "rung": "solar elevation > 0 at the coordinates stated in the file",
                 "level": 1, "value": {"latitude": lat, "longitude": lon},
                 "method": "pvlib solar position; a naive clock is read as local mean time (stated)"}, mask)
    p = pd.to_numeric(can[POWER], errors="coerce")
    pos = p[p > 0]
    floor = float(pos.quantile(0.05)) if len(pos) else 0.0
    mask = (p > floor).fillna(False)
    return ({"ladder": "daylight window", "rung": "power above the record's own noise floor (no irradiance, no "
             "coordinates in the file)", "level": 3, "value": {"noise_floor_w": floor},
             "method": "5th percentile of strictly positive power readings"}, mask)


def capacity_proposal(can: pd.DataFrame, day: pd.Series) -> dict:
    """A PROPOSAL only: the record's high quantile of daylight power (CONFIG CAPACITY_HIGH_QUANTILE). Without
    irradiance it cannot be checked against a performance ratio, so it needs a person's confirmation."""
    p = pd.to_numeric(can[POWER], errors="coerce")[day.to_numpy()]
    p = p[p > 0]
    if p.empty:
        return {"value": None, "method": "no positive daylight power", "confirmed": False}
    q = CFG.CAPACITY_HIGH_QUANTILE
    t = pd.to_datetime(can[TIMESTAMP]).loc[p.index] if TIMESTAMP in can else None
    ci = None
    if t is not None:                              # whole days resampled: rows within a day are not independent
        days = t.dt.normalize()
        uniq = days.unique()
        if len(uniq) >= 3:
            rng = np.random.default_rng(CFG.RANDOM_SEED)
            grp = p.groupby(days.to_numpy())
            vals = {d: v.to_numpy(float) for d, v in grp}
            bs = [float(np.quantile(np.concatenate([vals[d] for d in rng.choice(uniq, len(uniq))]), q))
                  for _ in range(CFG.FIT_BOOTSTRAP)]
            ci = [float(np.quantile(bs, CFG.FIT_CI[0])), float(np.quantile(bs, CFG.FIT_CI[1]))]
    step = float(t.diff().dt.total_seconds().median() / 60.0) if t is not None and len(t) > 1 else None
    averaged = (f"; the rows are {step:.0f}-min values, and averaging flattens peaks, so for a record of means this is "
                "a LOWER bound on the peak" if step and step >= 30 else "")
    return {"value": float(p.quantile(q)), "n_rows": int(len(p)), "confirmed": False, "ci": ci,
            "method": f"{q:.0%} quantile of positive daylight power (AC or DC as measured){averaged}; a proposal that "
                      "needs confirmation: with no irradiance it cannot be checked"}


def clean(can: pd.DataFrame, day: pd.Series, minutes: Optional[float]) -> tuple[pd.DataFrame, CleaningReport, list]:
    """The T0 cleaner: flags, ``is_trainable`` (daylight, measured, unflagged), and the checks that ran."""
    df = can.copy().reset_index(drop=True)
    day = day.reset_index(drop=True)
    p = pd.to_numeric(df[POWER], errors="coerce")
    df[FLAG] = ""
    counts: dict[str, int] = {}

    def flag(mask: pd.Series, rule: str) -> int:
        mask = mask.fillna(False).astype(bool)
        cur = df.loc[mask, FLAG]
        df.loc[mask, FLAG] = np.where(cur == "", rule, cur + "|" + rule)
        counts[rule] = int(mask.sum())
        return counts[rule]

    checks = []
    n_null = flag(p.isna(), "null_target")
    checks.append({"rule": "null_target", "state": "ran", "n_evaluated": len(p), "n_flagged": n_null,
                   "action": "quarantine", "basis": "the target is never imputed"})
    n_neg = flag(p < 0, "bound_violation:power")
    checks.append({"rule": "bound_violation:power", "state": "ran", "n_evaluated": int(p.notna().sum()),
                   "n_flagged": n_neg, "action": "quarantine", "basis": "max-power-point power is non-negative"})
    try:
        from pvanalytics.quality.gaps import stale_values_diff
        stale = stale_values_diff(p.astype(float)) & (p > 0)
        n_st = flag(pd.Series(np.asarray(stale), index=df.index), "stuck_sensor")
        checks.append({"rule": "stuck_sensor", "state": "ran", "n_evaluated": int(p.notna().sum()), "n_flagged": n_st,
                       "action": "quarantine", "basis": "pvanalytics stale_values_diff (its default window), "
                                                        "non-zero runs only"})
    except Exception as exc:  # noqa: BLE001  (reported as not run, never hidden)
        checks.append({"rule": "stuck_sensor", "state": "could not run", "n_evaluated": 0, "n_flagged": 0,
                       "action": "quarantine", "basis": f"{type(exc).__name__}: {exc}"})
    for rule, why in (("irradiance limits", "no irradiance column (T0)"),
                      ("performance ratio", "no irradiance column (T0)"),
                      ("clear-sky bound", "no irradiance column (T0)")):
        checks.append({"rule": rule, "state": "refused", "n_evaluated": 0, "n_flagged": 0, "action": "none",
                       "basis": why})
    night = ~day.astype(bool)
    counts["night"] = int(night.sum())
    df[TRAINABLE] = (df[FLAG] == "") & p.notna() & day.astype(bool)
    rep = CleaningReport(rows_in=len(can), rows_out=len(df), rows_trainable=int(df[TRAINABLE].sum()),
                         null_target_rows=n_null, flagged_counts=counts,
                         notes=["T0 (power only): physics-based cleaning refused, no irradiance column"])
    from src.validate import detect_gaps
    if len(df):
        cadence = float(minutes or 0)
        rep.gaps = detect_gaps(df, cadence_minutes=cadence)
        rep.notes.append({"rule": "gaps", "threshold_minutes": max(CFG.INTRADAY_GAP_MINUTES, cadence)})
    return df, rep, checks


def register(state: dict, site_id: str, name: Optional[str] = None, identity: Optional[dict] = None,
             update: bool = False) -> dict:
    """Register a T0 (power-only) site: its cleaned record, mapping, decision trace and fitted store (the daylight rung
    and the capacity PROPOSAL), under a model version like any other site. No model is trained and no PVWatts chain
    exists: both need irradiance. The site's baselines are measured afterwards (src.ingestion.pipeline
    .finish_registration -> src.ingestion.validation.power_only_baselines). Coordinates are recorded only when the file
    states them."""
    from src.fitted import FittedStore
    from src.ingestion.graph import save_trace
    from src.ingestion.train import version_slot
    from src.registry import record_version, register_site, site_dir
    from src.site_data import CLEAN_FILE, MAPPING_FILE
    r = state["result"]
    if r["status"] == "refused":
        from src.ingestion.train import Refused
        raise Refused(f"{r['refusal']['rule']}: {r['refusal']['detail']}")
    d = site_dir(site_id)
    if d.exists() and not update:
        raise FileExistsError(f"{d} exists: a site is never overwritten")
    day_rung = state.get("power_only_daylight") or {}
    prop = state.get("capacity_proposal") or {}
    coords = day_rung.get("value") if day_rung.get("level") == 1 else None
    ident = identity or {"site_id": site_id, "name": name or site_id,
                         "provenance": {"source": "read", "method": "given by the caller"}}
    with version_slot(site_id) as slot:
        prov = {"site_id": ident.get("provenance") or {}, "tier": {"value": "T0", "source": "inferred",
                "method": "src.ingestion.tiers: a timestamp and power, no usable irradiance column"}}
        if coords:
            for k in ("latitude", "longitude"):
                prov[k] = {"value": coords[k], "source": "read", "method": "stated in the file"}
        from src.ingestion.identity import stated_altitude_field
        alt = stated_altitude_field(state.get("raw"))
        if alt:
            prov["altitude_m"] = alt
        meta = {"name": name or site_id, "source_file": state.get("name"), "registration": "pending", "tier": "T0",
                "latitude": (coords or {}).get("latitude"), "longitude": (coords or {}).get("longitude"),
                "tilt": None, "azimuth": None, "utc_offset_hours": None, "longitude_is_clock_longitude": False,
                "rated_capacity_w": None, "capacity_proposal_w": prop.get("value"),
                "temp_coefficient": None, "measured_record": True, "model_version": slot["version"],
                "degradations": ["T0: no irradiance column: no performance model, no PVWatts, no physics cleaning"],
                "dataset_identity": ident.get("dataset_identity"), "dataset_sha256": ident.get("dataset_sha256"),
                "altitude_m": (alt or {}).get("value"), "field_provenance": prov,
                "physics_chain_validated_on_own_holdout": False,
                "cannot_train": "T0: no irradiance column; the performance model maps irradiance to power"}
        register_site(site_id, meta)
        clean_df, mapping = state["clean"], state["mapping"]
        mapping.rename_to_source(clean_df.drop(columns=[c for c in ("provenance",) if c in clean_df])).to_parquet(
            d / CLEAN_FILE, index=False)
        mapping.save(d / MAPPING_FILE)
        store = FittedStore(site_id, f"{state.get('name')}: {r['rows']['in']} rows")
        store.put("daylight_window", day_rung.get("value"), method=day_rung.get("method", ""),
                  n_rows=int(state["daylight"].sum()), rung=day_rung.get("rung"))
        store.put("capacity_proposal_w", prop.get("value"), method=prop.get("method", ""),
                  n_rows=int(prop.get("n_rows") or 0))
        store.save(d)
        save_trace({**state, "result": {**r, "site_id": site_id}}, d)
    record_version(site_id, what="site registered from its dataset (T0: power only)", version=slot["version"],
                   why="first ingestion" if not update else "re-ingested", before=None,
                   after={"capacity_proposal_w": prop.get("value"), "stored_in": f"versions/{slot['version']}/"})
    return {"site_id": site_id, "model_rung": "none (T0: baselines only)", "summary": None, "physics_test_mae_w": None,
            "findings": [], "trace": r, "model_version": slot["version"], "updated": update}
