"""Thin presentation-layer glue between the dashboard and the frozen Part A pipeline.

Everything here CALLS ``src`` functions; nothing re-implements cleaning, features,
performance models, forecasts or evaluation. The only logic that lives here is dashboard-specific:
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
from src.config import CFG  # noqa: E402
from src.contracts import CleaningReport  # noqa: E402
from src.schema import TIMESTAMP, ColumnMapping  # noqa: E402

from app.components import sitekey as K  # noqa: E402

# ---- dashboard-only settings (gating is a presentation-layer rule, not part of Part A) -----

# Gate tiers
MAPPING_PENDING = "mapping_pending"     # uploaded; column mapping proposed but not confirmed
SCHEMA_INVALID = "schema_invalid"

STATE_KEY = "datasets"         # {site_id: dataset bundle}: a dataset belongs to the site it was loaded under
SITE_KEY = K.SITE_KEY           # the selected registry site; every surface reads its artifacts
PHYSICS_KEY = "physics_site"    # per site (K.skey): site specs entered for the physics model, or absent


# --------------------------------------------------------------------------- session state
def init_state() -> None:
    """Initialise shared session state once (called from main.py before every page)."""
    st.session_state.setdefault(STATE_KEY, {})
    st.session_state.setdefault(SITE_KEY, None)          # no site chosen: there is no default site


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
    """Selector text: a site whose physics chain was validated on its own hold-out says so; no site is marked by name."""
    from src.registry import site_metadata
    try:
        validated = bool(site_metadata(site_id).get("physics_chain_validated_on_own_holdout"))
    except KeyError:
        validated = False
    return site_label(site_id) + ("" if validated else " · unvalidated")


def visible_sites() -> list[str]:
    """Registered sites. A site trained from an upload stays out of every selector until its Register step ran."""
    from src.registry import list_sites, site_metadata
    out = []
    for sid in list_sites():
        try:
            if site_metadata(sid).get("registration") == "pending":
                continue
        except KeyError:
            continue
        out.append(sid)
    return out


def site_selector() -> None:
    """Sidebar selector over the registry. Every surface reads the selected site's artifacts."""
    sites = visible_sites()
    sel = st.session_state.get(SITE_KEY)
    if sel not in sites:
        sel = st.session_state[SITE_KEY] = None
    # SITE_KEY is plain state (not widget-bound) so Register can switch it programmatically;
    # the widget mirrors it through ``index``. No site is pre-selected.
    choice = st.selectbox("Site", sites, index=None if sel is None else sites.index(sel), format_func=site_option,
                          placeholder="Choose a site", label_visibility="collapsed")
    if choice != sel:
        st.session_state[SITE_KEY] = choice
        st.rerun()


def require_dataset() -> Optional[dict]:
    """The selected site's cleaned dataset, or the chain's current state (with a link to Data) and None."""
    from app.components import states, ui
    from app.components import upload_chain as U
    ds = current()
    if ds is None or U.status(ds, "clean") != "ok":
        title, cause, action = U.current_state(ds)
        ui.empty_state(title, cause, action)
        st.page_link(states.DATA_PAGE, label="Go to Data")
        return None
    return ds


def predict_cache_clear() -> None:
    """src.predict keeps its own model cache (not the app's): drop it after a site is trained."""
    from src import predict
    predict._model.cache_clear()


def site_flags(site_id: str) -> list[str]:
    """Sidebar line from the site's OWN record. An error measured at one site is never shown for another."""
    from src.registry import site_metadata
    try:
        meta = site_metadata(site_id)
    except KeyError:
        return []
    if meta.get("physics_chain_validated_on_own_holdout"):
        return []
    if meta.get("live_site"):
        from src.site_state import site_state
        return [f"{site_state(site_id)}: physics estimate only, no error figure"]
    return ["Errors measured on this site's own hold-out only; none borrowed from any other site"]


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


def data_key(df: pd.DataFrame) -> str:
    """Stable content hash used to key per-dataset caches."""
    h = pd.util.hash_pandas_object(df, index=False).to_numpy()
    return hashlib.sha1(h.tobytes() + ",".join(map(str, df.columns)).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- mapping
def _mapping_key(m: ColumnMapping) -> str:
    return json.dumps({"c": m.columns, "u": m.units, "o": sorted(m.leakage_overrides)}, sort_keys=True)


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


# --------------------------------------------------------------------------- models (read-only)
@st.cache_data(show_spinner=False)
def _model_metadata(name: str, k: K.SiteKey) -> dict:
    from src.models import model_paths
    _, sidecar = model_paths(name, k.site_id)
    return json.loads(sidecar.read_text(encoding="utf-8"))


def model_metadata(name: str, site_id: Optional[str] = None) -> dict:
    """Sidecar metadata of one site's persisted model. Raises when that site has no such model: there is no
    fallback to another site's."""
    return _model_metadata(name, K.key(site_id or K.selected_site()))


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


def filter_rows(md: str, keep) -> str:
    """Keep a markdown table's header and the body rows for which ``keep(cells)`` is true."""
    out, header = [], 0
    for ln in md.splitlines():
        if ln.startswith("|"):
            header += 1
            cells = [c.strip() for c in ln.strip("|").split("|")]
            if header <= 2 or keep(cells):
                out.append(ln)
        elif not out:
            out.append(ln)
    return "\n".join(out)
