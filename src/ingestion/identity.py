"""A site is what a dataset describes: its identity and every registered field, from the file and the ingestion graph.

No form and no confirmation step. Each field records how it was obtained:

* **read**: taken from the file (a column or a stated value);
* **fitted**: estimated from the data by the ingestion graph's ladders, with method and confidence interval;
* **inferred**: derived from indirect evidence (the irradiance envelope, the file name) or by a stated rule;
* **absent**: nothing in the file supports a value, so none is filled in (never borrowed from another site).

Every field is editable afterwards (``edit_fields``); an edit is recorded as ``edited`` with who and when, and the
version history keeps the value it replaced.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd


# identifier-like column names, best first: the plant, then the array, then the module or device
ID_WORDS = (("site", "plant", "station", "location", "system"), ("array", "string", "inverter"),
            ("module", "panel", "device", "serial", "id", "name"))
EDITABLE = ("name", "latitude", "longitude", "tilt", "azimuth", "rated_capacity_w", "temp_coefficient", "timezone",
            "utc_offset_hours")


def slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")
    return s[:48] or "site"


def _id_rank(col: Any) -> Optional[int]:
    tokens = [t for t in re.split(r"[^a-z0-9]+", re.sub(r"([a-z])([A-Z])", r"\1_\2", str(col)).lower()) if t]
    for rank, words in enumerate(ID_WORDS):
        if any(t in words for t in tokens):
            return rank
    return None


def identifier_column(raw: pd.DataFrame) -> Optional[tuple[str, str]]:
    """(column, value) of the best identifier-like column holding ONE non-numeric value across the file."""
    best = None
    for c in raw.columns:
        rank = _id_rank(c)
        if rank is None:
            continue
        vals = raw[c].dropna()
        vals = vals[vals.astype(str).str.strip() != ""]
        if vals.empty or vals.astype(str).nunique() != 1:
            continue
        v = str(vals.iloc[0]).strip()
        if pd.to_numeric(pd.Series([v]), errors="coerce").notna().all():
            continue                                    # a bare number (a year, a count) is not a name
        if best is None or rank < best[0]:
            best = (rank, str(c), v)
    return None if best is None else (best[1], best[2])


def dataset_identity(file_sha256: str, table: Optional[str], mapping) -> str:
    """The identity of a dataset: SHA-256 over the raw file's SHA-256, the table read from it (sheet), and the
    CONFIRMED schema mapping (each canonical field's source column and unit). Same file, same table, same mapping:
    same dataset, so the same site."""
    import hashlib
    import json
    m = {"columns": dict(sorted(mapping.columns.items())), "units": dict(sorted(mapping.units.items())),
         "excluded": sorted(mapping.excluded_columns)}
    sig = json.dumps({"file_sha256": file_sha256, "table": table, "mapping": m}, sort_keys=True, default=str)
    return hashlib.sha256(sig.encode()).hexdigest()


def site_for_dataset(identity: str) -> Optional[str]:
    """The registered site this dataset already describes, if any."""
    from src.registry import list_sites, site_metadata
    for sid in list_sites():
        try:
            if site_metadata(sid).get("dataset_identity") == identity:
                return sid
        except KeyError:
            continue
    return None


def derive_identity(raw: pd.DataFrame, source_name: str, exists=None, dataset_id: Optional[str] = None) -> dict:
    """Site id and name. With ``dataset_id`` (``dataset_identity``) the id is STABLE: a dataset that is already
    registered returns that site (``existing``: re-ingesting updates it to a new model version); a new one gets
    ``<name>_<first 8 hex of the identity>``. The name comes from an identifier column in the file, else the file
    name. A taken id gets a numeric suffix: an existing site is never overwritten by a different dataset."""
    from src.registry import site_dir, site_metadata
    if dataset_id:
        known = site_for_dataset(dataset_id)
        if known:
            m = site_metadata(known)
            prov = (m.get("field_provenance") or {}).get("site_id") or {}
            return {"site_id": known, "name": m.get("name") or known, "existing": True,
                    "dataset_identity": dataset_id,
                    "provenance": {"source": prov.get("source", "read"),
                                   "method": "dataset identity matches this registered site (same file SHA-256, "
                                             "table and confirmed mapping)"}}
    exists = exists or (lambda sid: site_dir(sid).exists())
    found = identifier_column(raw)
    stem = Path(str(source_name).split(" [")[0]).stem
    if found:
        col, value = found
        name, prov = value, {"source": "read", "method": f"column '{col}' holds one value across the file"}
    else:
        name, prov = stem, {"source": "inferred", "method": "the uploaded file's name (no identifier column found)"}
    base = slug(name) + (f"_{dataset_id[:8]}" if dataset_id else "")
    sid, n = base, 1
    while exists(sid):
        n += 1
        sid = f"{base}_{n}"
    if n > 1:
        prov = {**prov, "method": prov["method"] + f"; '{base}' was taken, so '_{n}' was appended"}
    if dataset_id:
        prov = {**prov, "method": prov["method"] + "; suffix = first 8 hex of the dataset identity"}
    return {"site_id": sid, "name": name, "provenance": prov, "existing": False, "dataset_identity": dataset_id}


def _rung_source(ladder: str, level: int) -> str:
    if level == 1 and ladder in ("capacity", "location", "irradiance type"):
        return "read"                                   # stated in the file
    if ladder in ("capacity", "temperature coefficient", "cloud-enhancement tolerance"):
        return "fitted"
    return "inferred"


def stated_altitude_field(raw) -> Optional[dict]:
    """The site altitude a recognised column states, as a field_provenance entry (source "read"); None without one."""
    from src.ingestion.ladders import stated_altitude
    found = stated_altitude(raw) if raw is not None else None
    if not found:
        return None
    return {"value": found[0], "source": "read",
            "method": f"column '{found[1]}' holds one value across the file (read as metres)"}


def field_provenance(state: dict, identity: dict, model_rung: Optional[str] = None) -> dict:
    """Every registered field: its value, read / fitted / inferred / absent, the method and the confidence."""
    lad = state["ladders"]
    out: dict[str, dict] = {"site_id": {"value": identity["site_id"], **identity["provenance"]},
                            "name": {"value": identity["name"], **identity["provenance"]}}

    def from_rung(field: str, ladder: str, value, ci=None):
        r = lad.get(ladder)
        if r is None or value is None:
            why = (r.tried[-1] if r is not None and r.tried else "nothing in the file supports a value")
            out[field] = {"value": None, "source": "absent", "method": str(why), "rung": r.rung if r else None}
            return
        out[field] = {"value": value, "source": _rung_source(ladder, r.level), "method": r.method or r.rung,
                      "rung": r.rung, "level": r.level, "confidence": ci, "n_rows": r.n_rows}

    cap = lad["capacity"]
    from_rung("rated_capacity_w", "capacity", cap.value, cap.ci)
    if out["rated_capacity_w"]["value"] is not None:      # inferred: never accepted until a person confirms it
        from src.ingestion.metadata import capacity_assessment
        a = capacity_assessment(state, cap.value, cap.ci)
        out["rated_capacity_w"].update(confirmed=False, reliable=a["reliable"], assessment=a["checks"],
                                       shown="as a proposal with its range" if a["reliable"] else
                                       "not shown: cannot estimate reliably, the person is asked to enter it")
    gam = lad["temperature coefficient"]
    thermal = state["result"].get("thermal_term") is not None
    from_rung("temp_coefficient", "temperature coefficient", gam.value if thermal else None, gam.ci)
    if gam.extra.get("estimated") and "temp_coefficient" in out and out["temp_coefficient"]["value"] is not None:
        out["temp_coefficient"]["estimated"] = True
    loc = lad["location"].value or {}
    for f in ("latitude", "longitude", "tilt", "azimuth"):
        from_rung(f, "location", loc.get(f), lad["location"].ci if f == "latitude" else None)
    if loc.get("longitude_is_clock_longitude") and out["longitude"]["value"] is not None:
        out["longitude"]["note"] = "a clock longitude under the file's own time stamps, not a surveyed one"
    alt = stated_altitude_field(state.get("raw"))
    if alt:
        out["altitude_m"] = alt
    from_rung("irradiance_kind", "irradiance type", lad["irradiance type"].value)
    dl = lad["daylight window"]
    from_rung("daylight_window", "daylight window", dl.extra or dl.value)
    from src.clean import derived_domain_from_report
    out["validity_domain"] = {"value": derived_domain_from_report(state["report"]), "source": "fitted",
                              "method": "min / max of each input over this dataset's trainable rows",
                              "n_rows": state["result"]["rows"]["trainable"]}
    out["calibration_set"] = {"value": "this dataset's own whole-day hold-out residuals", "source": "fitted",
                              "method": "split-conformal calibration on the site's own data (src.models)"}
    if model_rung:
        out["model"] = {"value": model_rung, "source": "fitted", "method": "model ladder (src.ingestion.train)"}
    return out


def edit_fields(site_id: str, changes: dict, who: str = "user") -> dict:
    """Change registered fields after ingestion. Nothing blocks on this; each edit is recorded with the old value."""
    from src.registry import record_version, register_site, site_metadata
    bad = [k for k in changes if k not in EDITABLE]
    if bad:
        raise ValueError(f"not editable: {bad} (editable: {', '.join(EDITABLE)})")
    meta = site_metadata(site_id)
    prov = meta.setdefault("field_provenance", {})
    before, after = {}, {}
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for k, v in changes.items():
        old = meta.get(k)
        if old == v:
            continue
        before[k], after[k] = old, v
        meta[k] = v
        prov[k] = {"value": v, "source": "edited", "method": f"edited by {who}", "edited_at": now,
                   "replaced": prov.get(k)}
    if not after:
        return {}
    register_site(site_id, meta)
    record_version(site_id, what="registered fields edited", version=None, why=f"edited by {who}", before=before,
                   after=after)
    return after
