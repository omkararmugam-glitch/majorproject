"""Thin presentation-layer glue between the dashboard and the frozen Part A pipeline.

Everything here CALLS ``src`` functions; nothing re-implements cleaning, features,
prediction or evaluation. The only logic that lives here is dashboard-specific:
three-tier upload gating (schema / site / full) and per-session caching.
"""
from __future__ import annotations

import hashlib
import io
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json  # noqa: E402

from src import validate as V  # noqa: E402
from src.clean import CleaningAbort, clean, load_clean  # noqa: E402
from src.config import CFG  # noqa: E402
from src.contracts import CleaningReport  # noqa: E402
from src.ingest import load_raw  # noqa: E402
from src.schema import IRRADIANCE, TIMESTAMP, ColumnMapping  # noqa: E402
from src.utils.io import load_json  # noqa: E402

from app.components import sitekey as K  # noqa: E402

# ---- dashboard-only settings (gating is a presentation-layer rule, not part of Part A) -----
SITE_GT_PROFILE_MIN_CORR = 0.90   # monthly mean Gt profile correlation below this => different site
SITE_GT_PROFILE_MIN_MONTHS = 3    # fewer overlapping months => the site cannot be confirmed

# Gate tiers
MAPPING_PENDING = "mapping_pending"     # uploaded; column mapping proposed but not confirmed
SCHEMA_INVALID = "schema_invalid"
DIFFERENT_SITE = "different_site"
SAME_SITE = "same_site"

STATE_KEY = "datasets"         # {site_id: dataset bundle}: a dataset belongs to the site it was loaded under
SITE_KEY = K.SITE_KEY           # the selected registry site; every surface reads its artifacts
PHYSICS_KEY = "physics_site"    # per site (K.skey): site specs entered for the physics model, or absent


# --------------------------------------------------------------------------- session state
def init_state() -> None:
    """Initialise shared session state once (called from main.py before every page)."""
    st.session_state.setdefault(STATE_KEY, {})
    st.session_state.setdefault(SITE_KEY, CFG.DEFAULT_SITE_ID)


def current() -> Optional[dict]:
    """The selected site's dataset bundle, or None when none has been loaded for it."""
    return st.session_state.setdefault(STATE_KEY, {}).get(selected_site())


def _store(bundle: dict) -> dict:
    st.session_state.setdefault(STATE_KEY, {})[bundle.setdefault("site_id", selected_site())] = bundle
    return bundle


def selected_site() -> str:
    return K.selected_site()


def site_label(site_id: str) -> str:
    from src.registry import site_metadata
    try:
        m = site_metadata(site_id)
    except KeyError:
        return site_id
    name = m.get("name") or ""
    return site_id if name in ("", site_id) else f"{site_id} — {name}"


def site_option(site_id: str) -> str:
    """Selector text: only one site's error figures were measured, so every other site says so."""
    return site_label(site_id) + ("" if site_id == CFG.DEFAULT_SITE_ID else " · unvalidated")


def site_selector() -> None:
    """Sidebar selector over the registry; every prediction states the site model it used."""
    from src.registry import list_sites
    sites = list_sites()
    sel = st.session_state.get(SITE_KEY)
    if sel not in sites:
        sel = st.session_state[SITE_KEY] = CFG.DEFAULT_SITE_ID
    # SITE_KEY is plain state (not widget-bound) so train_site() can switch it programmatically;
    # the widget mirrors it through ``index``.
    choice = st.selectbox("Site", sites, index=sites.index(sel), format_func=site_option,
                          label_visibility="collapsed")
    if choice != sel:
        st.session_state[SITE_KEY] = choice
        st.rerun()


def site_flags(site_id: str) -> list[str]:
    """Sidebar line shown only when the selected site is not the validated one."""
    if site_id == CFG.DEFAULT_SITE_ID:
        return []
    from src.registry import site_metadata
    if site_metadata(site_id).get("live_site"):
        from src.site_state import site_state
        return [f"{site_state(site_id)}: physics estimate only, no error figure"]
    return [f"Unvalidated site: errors borrowed from {CFG.DEFAULT_SITE_ID}, never lower"]


def require_dataset(need_clean: bool = True, need_same_site: bool = False,
                    what: Optional[str] = None) -> Optional[dict]:
    """Return the dataset bundle, or render the state that explains why not (and return None)."""
    from app.components import states
    ds = current()
    if ds is None:
        states.no_dataset(what or "This section")
        return None
    if need_clean and ds["gate"]["tier"] == MAPPING_PENDING:
        states.mapping_pending(ds["name"], ["answer it on Data; cleaning, EDA and training stay off until then"])
        st.page_link(states.DATA_PAGE, label="Complete the detection on Data")
        return None
    if need_clean and ds["gate"]["tier"] == SCHEMA_INVALID:
        states.schema_rejected(ds["name"], ds.get("schema_failures") or [], ds.get("clean_error"))
        return None
    if need_same_site and ds["gate"]["tier"] != SAME_SITE:
        states.different_site(ds["gate"]["reasons"])
        return None
    return ds


# --------------------------------------------------------------------------- reading
@st.cache_data(show_spinner=False, max_entries=4)
def _excel_sheets(data: bytes, k: K.SiteKey) -> list[str]:
    return pd.ExcelFile(io.BytesIO(data)).sheet_names


def excel_sheets(data: bytes) -> list[str]:
    return _excel_sheets(data, K.key())


@st.cache_data(show_spinner="Reading file…", max_entries=4)
def _read_upload(data: bytes, name: str, sheet: Optional[str], k: K.SiteKey) -> pd.DataFrame:
    buf = io.BytesIO(data)
    if name.lower().endswith(".csv"):
        return pd.read_csv(buf)
    return pd.read_excel(buf, sheet_name=sheet)


def read_upload(data: bytes, name: str, sheet: Optional[str]) -> pd.DataFrame:
    return _read_upload(data, name, sheet, K.key())


@st.cache_data(show_spinner="Loading the bundled 2010 dataset…")
def _bundled_raw(k: K.SiteKey, raw_mtime: float) -> pd.DataFrame:
    return load_raw()  # src.ingest: cached parquet of the bundled workbook


def bundled_raw() -> pd.DataFrame:
    return _bundled_raw(K.key(CFG.DEFAULT_SITE_ID), K._mtime(CFG.INTERIM_RAW_PARQUET) or K._mtime(CFG.RAW_PATH))


def data_key(df: pd.DataFrame) -> str:
    """Stable content hash used to key per-dataset caches."""
    h = pd.util.hash_pandas_object(df, index=False).to_numpy()
    return hashlib.sha1(h.tobytes() + ",".join(map(str, df.columns)).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- step 0: mapping
def _mapping_key(m: ColumnMapping) -> str:
    return json.dumps({"c": m.columns, "u": m.units, "o": sorted(m.leakage_overrides)}, sort_keys=True)


def propose_dataset(raw: pd.DataFrame, name: str) -> dict:
    """Profile an uploaded frame and store the PROPOSED mapping (``detect_and_proceed`` acts on it)."""
    from src.profiler import profile_dataset
    prof = profile_dataset(raw, name=name)
    bundle: dict[str, Any] = {"name": name, "key": data_key(raw), "raw": raw, "profile": prof,
                              "mapping": prof.proposed_mapping(), "schema_failures": [], "clean": None,
                              "report": None, "clean_error": None, "bundled": False, "capacity": None,
                              "gate": {"tier": MAPPING_PENDING, "reasons": ["Column mapping not confirmed yet."]}}
    return _store(bundle)


@st.cache_data(show_spinner=False, max_entries=8)
def _detected_mapping(data_key_: str, k: K.SiteKey, _raw: pd.DataFrame) -> dict:
    from src.profiler import profile_dataset
    return profile_dataset(_raw).proposed_mapping().to_dict()


def detected_mapping(data_key_: str, raw: pd.DataFrame) -> dict:
    """What detection proposes for this file: the base of every correction, whatever is applied now."""
    return _detected_mapping(data_key_, K.key(), raw)


def assumed_capacity(raw: pd.DataFrame, mapping: ColumnMapping) -> tuple[float, str]:
    """Rated capacity cannot be detected. What is assumed is always shown, and is editable."""
    from src.profiler import tentative_canonical
    from src.schema import POWER
    try:
        top = float(pd.to_numeric(tentative_canonical(raw, mapping)[POWER], errors="coerce").quantile(0.999))
    except (KeyError, ValueError):
        top = float("nan")
    if np.isfinite(top) and top > 0 and not 0.5 * CFG.RATED_CAPACITY_W <= top <= CFG.PMAX_BOUNDS[1]:
        return round(top, 1), "assumed from the highest observed power (99.9th percentile); the nameplate may be higher"
    return float(CFG.RATED_CAPACITY_W), "assumed equal to the 2010 module's, whose power range this file matches"


def detect_and_proceed(raw: pd.DataFrame, name: str) -> dict:
    """Act on an unambiguous detection and show it for correction. What cannot be detected (an ambiguous
    or missing required column) is asked, never guessed. The automatic acceptance is recorded in the mapping."""
    bundle = propose_dataset(raw, name)
    m = ColumnMapping.from_dict(bundle["mapping"].to_dict())
    if m.missing_required or m.ambiguities:
        return bundle
    m.confirm_conversions()
    m.leakage = live_leakage(bundle["key"], _mapping_key(m), raw, m)
    m.choices["accepted"] = {"chosen": "automatic: detected, shown to the user for correction", "candidates": []}
    m.confirm()
    bundle["capacity"], bundle["capacity_source"] = assumed_capacity(raw, m)
    bundle["mapping"] = m
    return confirm_dataset(bundle)


def live_leakage(data_key_: str, mapping_key: str, raw: pd.DataFrame, mapping: ColumnMapping) -> dict:
    """Leakage on the tentative canonical frame for the CURRENT (edited) mapping, keyed by source name."""
    return _live_leakage(data_key_, mapping_key, K.key(), raw, mapping)


@st.cache_data(show_spinner=False, max_entries=16)
def _live_leakage(data_key_: str, mapping_key: str, k: K.SiteKey, _raw: pd.DataFrame,
                  _mapping: ColumnMapping) -> dict:
    from src.leakage import detect_leakage
    from src.profiler import tentative_canonical
    from src.schema import POWER
    if POWER not in _mapping.columns:
        return {}
    can = tentative_canonical(_raw, _mapping)
    inv = {c: s for c, s in _mapping.columns.items()}
    return {inv.get(c, c): v for c, v in detect_leakage(can, POWER).items()}


def load_bundled_dataset() -> dict:
    """The bundled file with its reviewed, confirmed mapping (detect_schema must reproduce it)."""
    from src.ingest import check_bundled_mapping
    raw = bundled_raw()
    bundle: dict[str, Any] = {"name": f"{CFG.RAW_PATH.name} [{CFG.SHEET_NAME}]", "key": data_key(raw), "raw": raw,
                              "profile": None, "mapping": check_bundled_mapping(raw), "bundled": True,
                              "capacity": CFG.RATED_CAPACITY_W,
                              "capacity_source": "from the reviewed configuration of the bundled dataset"}
    return confirm_dataset(bundle)


# --------------------------------------------------------------------------- tier 1: schema
def schema_check(df: pd.DataFrame, mapping: ColumnMapping) -> tuple[pd.DataFrame, pd.DataFrame | None, list[dict]]:
    """Parse the mapped timestamp column, convert to canonical names (src.ingest.prepare) and run
    src.validate.check_schema. Returns ``(parsed_raw, canonical_or_None, failures)``."""
    from src.ingest import parse_raw, prepare
    failures: list[dict] = []
    tcol = mapping.source(TIMESTAMP)
    parsed = df
    if tcol in df.columns:
        had_value = df[tcol].notna()
        parsed = parse_raw(df, tcol, errors="coerce")
        bad = int(had_value.sum() - parsed[tcol].notna().sum())
        n_null = int((~had_value).sum())
        if bad:
            sample = df.loc[had_value & pd.to_datetime(df[tcol], errors="coerce").isna(), tcol].astype(str).head(3).tolist()
            failures.append({"column": tcol, "problem": f"{bad} unparseable timestamps (e.g. {', '.join(sample)})"})
        if n_null:
            failures.append({"column": tcol, "problem": f"{n_null} empty timestamps"})
    if failures:
        return parsed, None, failures
    try:
        canon, conv_log = prepare(parsed, mapping)
    except ValueError as exc:
        return parsed, None, [{"column": "(mapping)", "problem": str(exc)}]
    for msg in V.check_schema(canon):
        kind, _, detail = msg.partition(":")
        failures.append({"column": detail.strip() or kind, "problem": kind.strip()})
    if not failures:
        ts = V.check_timestamps(canon)
        if ts["n_duplicates"]:
            failures.append({"column": tcol, "problem": f"{ts['n_duplicates']} duplicate timestamps"})
    return parsed, (None if failures else canon), failures


# --------------------------------------------------------------------------- tier 2: site
def _constant_identifiers(report: Any) -> dict[str, str]:
    notes = report["notes"] if isinstance(report, dict) else report.notes
    drop = next((n for n in notes if n.get("rule") == "drop_columns"), {"evidence": {}})
    return {c: str(e["value"]) for c, e in drop["evidence"].items() if e.get("why") == "constant" and "value" in e}


def training_reference() -> dict:
    """The 2010 file's constant identifiers (e.g. the module id) and monthly mean irradiance: the reference the
    same-site check compares an upload with."""
    return _training_reference(K.key(CFG.DEFAULT_SITE_ID), K._mtime(CFG.CLEAN_PARQUET),
                               K._mtime(CFG.CLEANING_REPORT_JSON))


@st.cache_data(show_spinner=False)
def _training_reference(k: K.SiteKey, clean_mtime: float, report_mtime: float) -> dict:
    report = load_json(CFG.CLEANING_REPORT_JSON)
    tr = load_clean()
    gt = tr.groupby(tr[CFG.TIME_COL].dt.month)[IRRADIANCE].mean()
    return {"identifiers": _constant_identifiers(report), "monthly_gt": {int(k): float(v) for k, v in gt.items()}}


def site_check(canon: pd.DataFrame, report: CleaningReport) -> dict:
    """Cheap different-site test: shared constant identifiers (e.g. module id) + monthly mean irradiance
    profile correlation. Without a shared identifier the trained module cannot be confirmed."""
    ref = training_reference()
    reasons: list[str] = []
    ups = _constant_identifiers(report)
    shared = sorted(set(ups) & set(ref["identifiers"]))
    mismatched = [c for c in shared if ups[c] != ref["identifiers"][c]]
    if not shared:
        reasons.append("No identifier column (e.g. a module id) shared with the training file, so it cannot be "
                       "confirmed that this is the trained module.")
    for c in mismatched:
        reasons.append(f"Identifier '{c}' = {ups[c]!r} differs from the trained file's {ref['identifiers'][c]!r}.")
    up = canon.groupby(canon[CFG.TIME_COL].dt.month)[IRRADIANCE].mean()
    common = sorted(set(up.index) & set(ref["monthly_gt"]))
    corr = None
    if len(common) < SITE_GT_PROFILE_MIN_MONTHS:
        reasons.append(f"Only {len(common)} calendar month(s) overlap the training data (need "
                       f"{SITE_GT_PROFILE_MIN_MONTHS}), so the site cannot be confirmed from the irradiance profile.")
    else:
        a = up.loc[common].to_numpy()
        b = np.array([ref["monthly_gt"][m] for m in common])
        corr = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
        if not np.isfinite(corr) or corr < SITE_GT_PROFILE_MIN_CORR:
            reasons.append(f"Monthly mean irradiance profile correlates at r = {corr:.2f} with the training site "
                           f"(threshold {SITE_GT_PROFILE_MIN_CORR:.2f}).")
    profile = pd.DataFrame({"month": common, "uploaded": [float(up.loc[m]) for m in common],
                            "training": [ref["monthly_gt"][m] for m in common]})
    return {"tier": SAME_SITE if not reasons else DIFFERENT_SITE, "reasons": reasons,
            "identifiers": {c: ups[c] for c in shared}, "trained_identifiers": ref["identifiers"],
            "corr": corr, "n_common_months": len(common), "profile": profile}


# --------------------------------------------------------------------------- cleaning
@st.cache_data(show_spinner="Cleaning (src.clean)…", max_entries=4)
def clean_cached(data_key_: str, mapping_key: str, capacity: Optional[float], k: K.SiteKey, _canon: pd.DataFrame,
                 _mapping: ColumnMapping) -> tuple[pd.DataFrame, CleaningReport]:
    from src.clean import cleaning_limits
    return clean(_canon, _mapping, cleaning_limits(capacity))


def confirm_dataset(bundle: dict) -> dict:
    """Run the schema / site / full gate on a bundle whose mapping is CONFIRMED."""
    mapping: ColumnMapping = bundle["mapping"]
    if not mapping.ready:
        raise ValueError("mapping not ready: " + "; ".join(mapping.blocking_reasons()))
    parsed, canon, failures = schema_check(bundle["raw"], mapping)
    bundle.update({"parsed": parsed, "canonical": canon, "schema_failures": failures, "clean": None,
                   "report": None, "clean_error": None})
    if failures:
        bundle["gate"] = {"tier": SCHEMA_INVALID, "reasons": ["Schema validation failed."]}
    else:
        try:
            bundle["clean"], bundle["report"] = clean_cached(bundle["key"], _mapping_key(mapping),
                                                             bundle.get("capacity"), K.key(), canon, mapping)
            bundle["gate"] = site_check(canon, bundle["report"])
        except (CleaningAbort, ValueError) as exc:
            bundle["clean_error"] = str(exc)
            bundle["gate"] = {"tier": SCHEMA_INVALID, "reasons": [f"Cleaning stopped: {exc}"]}
    return _store(bundle)


# --------------------------------------------------------------------------- models (read-only)
@st.cache_data(show_spinner=False)
def _model_metadata(name: str, k: K.SiteKey) -> dict:
    from src.models import model_paths
    _, sidecar = model_paths(name, k.site_id)
    return json.loads(sidecar.read_text(encoding="utf-8"))


def model_metadata(name: str, site_id: Optional[str] = None) -> dict:
    """Sidecar metadata of one site's persisted model. Raises when that site has no such model: there is no
    fallback to another site's."""
    return _model_metadata(name, K.key(site_id or CFG.DEFAULT_SITE_ID))


def train_site(raw: pd.DataFrame, site_id: str, site_meta: dict, mapping: Optional[ColumnMapping] = None) -> dict:
    """Run src.site_training.train_site_models with the CONFIRMED mapping (stored with the site's models)
    and refresh the caches that hold site models."""
    from src import predict
    from src.site_training import train_site_models
    summary = train_site_models(raw, site_id, site_meta, mapping=ColumnMapping.from_dict(mapping.to_dict())
                                if mapping is not None else None)
    predict._model.cache_clear()           # src's own model cache; the app's caches are keyed and need no clearing
    st.session_state[SITE_KEY] = site_id
    st.session_state[K.skey("last_training", site_id)] = summary
    return summary


# --------------------------------------------------------------------------- EDA (src.eda)
_EDA_LOCK = threading.Lock()   # src.eda writes to a module-level output dir; serialise access


def _eda_specs() -> dict[str, Callable]:
    from src import eda
    return {"pmax_vs_gt": eda.plot_pmax_vs_gt, "monthly_efficiency": eda.plot_monthly_efficiency,
            "diurnal": eda.plot_diurnal_profiles, "correlation": eda.plot_correlation,
            "availability": eda.plot_availability_calendar, "gt_distribution": eda.plot_gt_distribution}


def eda_figures(data_key_: str, variant: str, df: pd.DataFrame, report: CleaningReport) -> dict[str, Any]:
    return _eda_figures(data_key_, variant, K.key(), df, report)


@st.cache_data(show_spinner="Regenerating EDA figures for this dataset (src.eda)…", max_entries=8)
def _eda_figures(data_key_: str, variant: str, k: K.SiteKey, _df: pd.DataFrame,
                 _report: CleaningReport) -> dict[str, Any]:
    """Run the src.eda figure functions on THIS dataset into a temp dir; return PNG bytes.

    ``variant="unflagged"`` is the pipeline default (trainable rows). ``variant="all"``
    passes every row with a measured Pmax through the same functions.
    Each value is a list of PNG bytes, or an error string if a figure cannot be drawn
    for this dataset (e.g. a month the figure annotates is absent).
    """
    from src import eda
    df = _df if variant == "unflagged" else _df.assign(is_trainable=_df[CFG.TARGET].notna())
    out: dict[str, Any] = {}
    with _EDA_LOCK, tempfile.TemporaryDirectory() as tmp:
        saved, eda.OUT = eda.OUT, Path(tmp)
        try:
            specs = _eda_specs()
            specs["ratio_residuals"] = lambda d: eda.plot_ratio_residuals(d, _report)
            specs["findings"] = lambda d: eda.write_findings(_df, _report)
            for fid, fn in specs.items():
                try:
                    res = fn(df)
                    paths = res if isinstance(res, list) else [res]
                    out[fid] = [Path(p).read_bytes() if Path(p).suffix == ".png"
                                else Path(p).read_text(encoding="utf-8") for p in paths]
                except Exception as exc:  # a figure that cannot be drawn must not break the page
                    out[fid] = f"{type(exc).__name__}: {exc}"
        finally:
            eda.OUT = saved
    return out


# --------------------------------------------------------------------------- markdown artifacts
def read_md(path: Path) -> str:
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8")
    # collapse blank lines between consecutive table rows so tables render
    lines, out = text.splitlines(), []
    for i, ln in enumerate(lines):
        if ln.strip() == "" and out and out[-1].lstrip().startswith("|") \
                and i + 1 < len(lines) and lines[i + 1].lstrip().startswith("|"):
            continue
        out.append(ln)
    return "\n".join(out)


def md_sections(text: str, level: int = 2) -> dict[str, str]:
    """Split markdown into ``{heading: body}`` at the given heading level."""
    marker = "#" * level + " "
    sections: dict[str, str] = {}
    head, buf = "_preamble", []
    for ln in text.splitlines():
        if ln.startswith(marker):
            sections[head] = "\n".join(buf).strip()
            head, buf = ln[len(marker):].strip(), []
        else:
            buf.append(ln)
    sections[head] = "\n".join(buf).strip()
    return sections
