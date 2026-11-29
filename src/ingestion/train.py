"""After the ingestion graph: train (or fall to the next rung), compare with the physics chain, register the site.

Model ladder, best first:
  1. full feature set (the performance model on every input this dataset has, and the thermal term)
  2. irradiance only (thermal inputs dropped: no temperature column, or ASSESS rejected the temperature coefficient)
  3. PVWatts physics chain from THIS dataset's fitted capacity and temperature coefficient: needs no training

"Trained model loses to the physics chain" is an ASSESS row: it is reported plainly, never hidden and never retried
into. Both are scored on the same whole-day hold-out of this dataset.

Everything lands in artifacts/sites/<site_id>/: models, fitted_parameters.json, decision_trace.json, the cleaned record,
its column mapping and quarantine. No value from any other site is read.
"""
from __future__ import annotations

import json
from typing import Optional

import numpy as np
import pandas as pd

from src import physics as PH
from src.config import CFG
from src.fitted import FittedStore
from src.ingestion.graph import IngestState, save_trace
from src.schema import AMBIENT_TEMP, IRRADIANCE, MODULE_TEMP, POWER
from src.utils.logging_setup import get_logger

log = get_logger(__name__)


class Refused(ValueError):
    """The ingestion graph refused the dataset (one of the five refusal rules); the message names the rule."""


def fitted_store(state: IngestState, site_id: str) -> FittedStore:
    r = state["result"]
    store = FittedStore(site_id, f"{state.get('name')}: {r['rows']['in']} rows")
    names = {"capacity": "rated_capacity_w", "temperature coefficient": "temp_coefficient",
             "location": "location", "irradiance type": "irradiance_kind", "daylight window": "daylight_window",
             "cloud-enhancement tolerance": "clear_sky_tolerance"}
    for rung in state["ladders"].values():
        value = rung.extra if rung.ladder == "daylight window" else rung.value
        if rung.ladder == "temperature coefficient" and r["thermal_term"] is None:
            value = None
        store.put(names[rung.ladder], value, method=rung.method, n_rows=rung.n_rows, ci=rung.ci, rung=rung.rung,
                  tried=rung.tried)
    lim = {k: v for k, v in state["limits"].items() if k not in ("extra_flags", "night")}
    lim["power_bounds"] = [None if v is None else float(v) for v in lim["power_bounds"]]
    lim["bounds"] = {k: list(v) for k, v in lim["bounds"].items()}
    store.put("cleaning_limits", lim, method="src.cleaning.record.cleaning_limits from this dataset's capacity, "
              "sampling interval and daylight window; standards checks from src.qc", n_rows=r["rows"]["in"])
    from src.clean import derived_domain_from_report
    store.put("validity_domain", derived_domain_from_report(state["report"]), method="min / max of each input over "
              "trainable rows", n_rows=r["rows"]["trainable"])
    pr = r.get("performance_ratio") or {}
    if pr.get("median") is not None:
        store.put("performance_ratio_median", pr["median"], method="median row PR over trainable daylight rows",
                  n_rows=pr.get("n_rows", 0))
    return store


def physics_chain(df: pd.DataFrame, capacity_w: float, gamma: Optional[float]) -> np.ndarray:
    """PVWatts DC from this dataset's own fitted capacity and temperature coefficient (cell temperature measured, or
    Faiman from ambient when only ambient exists; no thermal term when neither)."""
    from src.ingestion.ladders import cell_temperature_estimate
    g = df[IRRADIANCE].to_numpy(float)
    if gamma is None:
        return capacity_w * g / PH.G_STC_W_M2
    t = df[MODULE_TEMP] if MODULE_TEMP in df else cell_temperature_estimate(df)
    t = np.asarray(t, float) if t is not None else np.full(len(df), PH.T_STC_C)
    return capacity_w * g / PH.G_STC_W_M2 * (1 + gamma * (t - PH.T_STC_C))


def train_and_register(state: IngestState, site_id: str, name: Optional[str] = None,
                       horizons: tuple[int, ...] = ()) -> dict:
    """Train the best rung the data supports, compare with the physics chain, persist everything under ``site_id``."""
    from src.registry import register_site, site_dir
    from src.site_data import CLEAN_FILE, MAPPING_FILE
    from src.site_training import InsufficientHistory, train_site_models
    from src.splits import holdout_days
    r = state["result"]
    if r["status"] == "refused":
        raise Refused(f"{r['refusal']['rule']} ({r['refusal']['count']}): {r['refusal']['detail']}")
    if r["status"] != "ok":
        raise Refused(f"ingestion did not complete: {r['status']}")
    d = site_dir(site_id)
    if d.exists():
        raise FileExistsError(f"{d} exists: a site is never overwritten")
    lad = state["ladders"]
    cap, gam = lad["capacity"].value, lad["temperature coefficient"].value
    thermal = r["thermal_term"] is not None
    loc = lad["location"].value or {}
    meta = {"name": name or site_id, "source_file": state.get("name"), "registration": "pending",
            "latitude": loc.get("latitude"), "longitude": loc.get("longitude"), "tilt": loc.get("tilt"),
            "azimuth": loc.get("azimuth"), "utc_offset_hours": loc.get("utc_offset_hours"),
            "longitude_is_clock_longitude": loc.get("longitude_is_clock_longitude", False),
            "rated_capacity_w": cap, "rated_capacity_rung": lad["capacity"].rung,
            "degradations": r["degradations"], "measured_record": True,
            "physics_chain_validated_on_own_holdout": False}
    register_site(site_id, meta)
    store = fitted_store(state, site_id)
    clean_df, mapping = state["clean"], state["mapping"]
    mapping.rename_to_source(clean_df.drop(columns=[c for c in ("provenance",) if c in clean_df])).to_parquet(
        d / CLEAN_FILE, index=False)
    mapping.save(d / MAPPING_FILE)
    rungs = {"model": None}
    excluded_extra = () if thermal else tuple(c for c in (MODULE_TEMP, AMBIENT_TEMP) if c in clean_df)
    summary, model_error = None, None
    try:
        summary = train_site_models(None, site_id, meta, horizons=horizons or None,
                                    prepared={"mapping": mapping, "clean": clean_df, "report": state["report"],
                                              "limits": state["limits"]}, excluded_extra=excluded_extra)
        rungs["model"] = ("full feature set" if thermal and not excluded_extra else "irradiance only (thermal "
                          "term dropped)" if excluded_extra else "full feature set (no temperature inputs in file)")
    except (InsufficientHistory, ValueError) as exc:
        model_error = f"{type(exc).__name__}: {exc}"
        rungs["model"] = "PVWatts physics chain (no training)"
    # physics chain on the same whole-day hold-out
    findings = []
    tr = clean_df.loc[clean_df["is_trainable"]]
    phys = None
    if cap:
        _, test_idx = holdout_days(tr)
        test = tr.loc[tr.index.intersection(test_idx)]
        pred = physics_chain(test, cap, gam if thermal else None)
        phys = float(np.nanmean(np.abs(pred - test[POWER].to_numpy(float)))) if len(test) else None
        store.put("physics_chain_test_mae_w", phys, method="PVWatts from this dataset's fitted capacity and gamma, "
                  "whole-day hold-out", n_rows=len(test))
    if summary:
        m = summary["models"].get("conditional_env_time") or next(iter(summary["models"].values()))
        store.put("performance_model_test_mae_w", m["test_mae"], method="whole-day hold-out", n_rows=0)
        if phys is not None and m["test_mae"] > phys:
            findings.append({"symptom": f"trained model test MAE {m['test_mae']:.3g} W > physics chain {phys:.3g} W",
                             "diagnosis": "features or mapping wrong, or too little history",
                             "action": "reported plainly; not hidden, not retried"})
    else:
        pv = {"model_name": "pvwatts_physics", "rated_capacity_w": cap, "temp_coefficient": gam if thermal else None,
              "test_metrics": {"mae": phys}, "site_id": site_id, "reason": model_error}
        (d / "pvwatts_physics.json").write_text(json.dumps(pv, indent=2), encoding="utf-8")
    trace = dict(r)
    trace["ladders"] = trace["ladders"] + [{"ladder": "model", "rung": rungs["model"], "level":
                                            1 if rungs["model"].startswith("full") else 2 if "irradiance only"
                                            in rungs["model"] else 3, "tried": [model_error] if model_error else []}]
    trace["findings"] = trace["findings"] + findings
    trace["site_id"] = site_id
    state = {**state, "result": trace}
    save_trace(state, d)
    store.save(d)
    meta.update(degradations=r["degradations"] + ([f"model: {rungs['model']}"] if not rungs["model"].startswith("full")
                                                  else []))
    register_site(site_id, meta)
    return {"site_id": site_id, "model_rung": rungs["model"], "summary": summary, "physics_test_mae_w": phys,
            "findings": findings, "trace": trace}


def ingest_file(raw: pd.DataFrame, name: str, site_id: str, register: bool = True) -> dict:
    """The whole walkthrough with no human input: graph -> train (or next rung) -> register."""
    from src.ingestion.graph import run
    from src.registry import register_site, site_metadata
    st = run(raw, name, site_id)
    out = train_and_register(st, site_id, name=name)
    if register:
        meta = site_metadata(site_id)
        meta["registration"] = "registered"
        register_site(site_id, meta)
    return out
