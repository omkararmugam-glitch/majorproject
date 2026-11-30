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


# what one model version of an ingested site consists of: archived whole before a re-ingestion replaces it
VERSIONED = ("*.joblib", "conditional_*.json", "forecast_*.json", "pvwatts_physics.json", "fitted_parameters.json",
             "decision_trace.json", "model_comparison.md", "cleaning_report.json", "column_mapping.json",
             "clean_dataset.parquet", "results/*.json")
CARRIED = ("version_history", "registration", "registered_at", "state", "state_evidence", "dataset_identity")


def current_version(site_id: str) -> str:
    from src.registry import site_dir
    for f in ("conditional_env_time.json", "conditional_env.json", "pvwatts_physics.json"):
        p = site_dir(site_id) / f
        if p.exists():
            v = json.loads(p.read_text(encoding="utf-8")).get("model_version")
            if v:
                return str(v)
    return CFG.MODEL_VERSION


def archive_version(site_id: str, version: str) -> dict:
    """Copy every artifact of the current model version into ``versions/<version>/`` and prove each copy
    byte-identical (SHA-256). The archive is never written again: a version that is already archived is refused."""
    import hashlib
    import shutil

    from src.registry import site_dir
    d = site_dir(site_id)
    dest = d / "versions" / version
    if dest.exists():
        raise FileExistsError(f"{dest} exists: an archived version is never rewritten")
    files = sorted({p for pat in VERSIONED for p in d.glob(pat) if p.is_file()})
    out = {}
    for p in files:
        rel = p.relative_to(d)
        q = dest / rel
        q.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, q)
        a, b = (hashlib.sha256(x.read_bytes()).hexdigest() for x in (p, q))
        if a != b:
            raise RuntimeError(f"archive copy of {rel} differs")
        out[rel.as_posix()] = a
    return out


def train_and_register(state: IngestState, site_id: str, name: Optional[str] = None,
                       horizons: tuple[int, ...] = (), identity: Optional[dict] = None, update: bool = False,
                       why: str = "first ingestion") -> dict:
    """Train the best rung the data supports, compare with the physics chain, persist everything under ``site_id``.

    ``identity`` (``src.ingestion.identity.derive_identity``) says where the id and name came from; every registered
    field carries read / fitted / inferred / absent with its method and confidence (``field_provenance``).

    ``update``: the dataset identity matches this registered site (same file, table and confirmed mapping), so it is
    UPDATED, never duplicated: the current version's artifacts are archived byte-identical under ``versions/``, the
    models are trained under the next model version, the earlier fitted parameters are appended to the store's
    ``history``, and the version history records what changed with the parameters before and after. Archive rows are
    not touched: they keep the version that produced them."""
    from src.ingestion.identity import field_provenance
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
    old_meta, old_store, archived, version, old_version = {}, None, {}, CFG.MODEL_VERSION, None
    if d.exists() and not update:
        raise FileExistsError(f"{d} exists: a site is never overwritten")
    if update:
        from src.fitted import load as load_fitted
        from src.registry import carries_frozen_evaluation, site_metadata
        if carries_frozen_evaluation(site_id):
            raise ValueError(f"{site_id!r} carries the frozen evaluation; it is never retrained in place")
        old_meta = site_metadata(site_id)
        old_store = load_fitted(site_id) if (d / "fitted_parameters.json").exists() else None
        old_version = current_version(site_id)
        version = _next_version(old_version)
        archived = archive_version(site_id, old_version)
    lad = state["ladders"]
    cap, gam = lad["capacity"].value, lad["temperature coefficient"].value
    thermal = r["thermal_term"] is not None
    loc = lad["location"].value or {}
    meta = {"name": name or site_id, "source_file": state.get("name"), "registration": "pending",
            "latitude": loc.get("latitude"), "longitude": loc.get("longitude"), "tilt": loc.get("tilt"),
            "azimuth": loc.get("azimuth"), "utc_offset_hours": loc.get("utc_offset_hours"),
            "longitude_is_clock_longitude": loc.get("longitude_is_clock_longitude", False),
            "rated_capacity_w": cap, "rated_capacity_rung": lad["capacity"].rung,
            "temp_coefficient": gam if thermal else None,
            "degradations": r["degradations"], "measured_record": True,
            "physics_chain_validated_on_own_holdout": False}
    identity = identity or {"site_id": site_id, "name": name or site_id,
                            "provenance": {"source": "read", "method": "given by the caller"}}
    meta["field_provenance"] = field_provenance(state, identity)
    meta["dataset_identity"] = (identity or {}).get("dataset_identity") or old_meta.get("dataset_identity")
    meta["model_version"] = version
    for k in CARRIED:                                     # an update keeps the record's history and state
        if k in old_meta and k != "dataset_identity":
            meta[k] = old_meta[k]
    for k, p in (old_meta.get("field_provenance") or {}).items():
        if p.get("source") == "edited":                   # a person's correction outlives a retrain
            meta[k] = old_meta.get(k)
            meta["field_provenance"][k] = p
    register_site(site_id, meta)
    store = fitted_store(state, site_id)
    if old_store is not None:
        store.history = list(old_store.history) + [{"model_version": old_version,
                                                    "parameters": old_store.params,
                                                    "archived_to": f"versions/{old_version}/"
                                                                   "fitted_parameters.json"}]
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
                                              "limits": state["limits"]}, excluded_extra=excluded_extra,
                                    model_version=version)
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
              "test_metrics": {"mae": phys}, "site_id": site_id, "reason": model_error, "model_version": version}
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
    prov = field_provenance(state, identity, rungs["model"])
    for k, p in (old_meta.get("field_provenance") or {}).items():
        if p.get("source") == "edited" or k == "site_state":
            prov[k] = p
    meta["field_provenance"] = prov
    register_site(site_id, meta)
    from src.registry import record_version            # after the last site.json write, so it is not overwritten
    keys = ("rated_capacity_w", "temp_coefficient", "validity_domain", "performance_model_test_mae_w",
            "physics_chain_test_mae_w")
    if update:
        before = {"model_version": old_version,
                  **{k: (old_store.maybe(k) if old_store else None) for k in keys}}
        record_version(site_id, what="re-ingested and retrained: same dataset identity, new model version",
                       version=version, why=why, before=before,
                       after={"model_version": version, **{k: store.maybe(k) for k in keys},
                              "archived": f"versions/{before['model_version']}/ ({len(archived)} files, "
                                          "SHA-256 identical)",
                              "note": "each version's test error is on its own whole-day hold-out; the two are not "
                                      "a like-for-like measurement of a change in performance"})
    else:
        record_version(site_id, what="site registered from its dataset", version=version, why=why, before=None,
                       after={k: store.maybe(k) for k in ("rated_capacity_w", "temp_coefficient", "validity_domain")})
    return {"site_id": site_id, "model_rung": rungs["model"], "summary": summary, "physics_test_mae_w": phys,
            "findings": findings, "trace": trace, "model_version": version, "updated": update,
            "archived": archived}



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


def _next_version(v: str) -> str:
    """1.0.0 -> 1.0.0+r1 -> 1.0.0+r2: a retrain is a new version of the same model line."""
    base, _, r = str(v).partition("+r")
    return f"{base}+r{int(r) + 1 if r.isdigit() else 1}"


def retrain_site(site_id: str, why: str, feature_sets: tuple[str, ...] = ("env", "env_time"),
                 rows=None) -> dict:
    """Retrain a site's performance models on its own cleaned record (or ``rows`` of it) under a NEW model version.

    The models on disk are replaced by the new version; every row already archived keeps the version that produced
    it (the archive is append-only and versioned). The version history records the change with the fitted test
    errors before and after. The frozen evaluation's site is refused."""
    import json
    from src.fitted import load
    from src.models import train_and_compare
    from src.registry import carries_frozen_evaluation, record_version, site_dir
    from src.site_data import load_site_clean
    if carries_frozen_evaluation(site_id):
        raise ValueError(f"{site_id!r} carries the frozen evaluation; it is never retrained in place")
    d = site_dir(site_id)
    side = d / "conditional_env_time.json"
    old = json.loads(side.read_text(encoding="utf-8"))
    old_version = str(old.get("model_version"))
    new_version = _next_version(old_version)
    clean = load_site_clean(site_id) if rows is None else rows
    lim = dict(load(site_id).get("cleaning_limits"))
    lim["power_bounds"] = tuple(lim["power_bounds"])
    before = {"model_version": old_version, "test_mae_w": (old.get("test_metrics") or {}).get("mae"),
              "training_days": old.get("training_days")}
    out = {}
    for fs in feature_sets:
        s = train_and_compare(clean, "conditional", fs, site_id=site_id, limits=lim, model_version=new_version)
        sel = next(r for r in s["runs"] if r["name"] == s["selected_model"])
        out[f"conditional_{fs}"] = {"selected": s["selected_model"], "test_mae": sel["result"].mae}
    new = json.loads(side.read_text(encoding="utf-8"))
    after = {"model_version": new_version, "test_mae_w": (new.get("test_metrics") or {}).get("mae"),
             "training_days": new.get("training_days")}
    after["note"] = ("each version's test error is on its own whole-day hold-out: the two figures are not a "
                     "like-for-like comparison and do not measure a change in performance")
    record_version(site_id, what="performance models retrained", version=new_version, why=why, before=before,
                   after=after)
    from src.predict import _model
    _model.cache_clear()
    return {"site_id": site_id, "from": old_version, "to": new_version, "models": out, "before": before,
            "after": after}
