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

from src import validate as V  # noqa: E402
from src.clean import CleaningAbort, clean, load_clean  # noqa: E402
from src.config import CFG  # noqa: E402
from src.contracts import CleaningReport  # noqa: E402
from src.ingest import load_raw, parse_raw  # noqa: E402
from src.models import load_model  # noqa: E402
from src.utils.io import load_json  # noqa: E402

# ---- dashboard-only settings (gating is a presentation-layer rule, not part of Part A) -----
SITE_GT_PROFILE_MIN_CORR = 0.90   # monthly mean Gt profile correlation below this => different site
SITE_GT_PROFILE_MIN_MONTHS = 3    # fewer overlapping months => the site cannot be confirmed

# Gate tiers
SCHEMA_INVALID = "schema_invalid"
DIFFERENT_SITE = "different_site"
SAME_SITE = "same_site"

STATE_KEY = "dataset"
SITE_KEY = "site_id"            # registry site whose models the Predict page uses
PHYSICS_KEY = "physics_site"    # site specs entered for the physics model (dict) or None


# --------------------------------------------------------------------------- session state
def init_state() -> None:
    """Initialise shared session state once (called from main.py before every page)."""
    st.session_state.setdefault(STATE_KEY, None)
    st.session_state.setdefault(SITE_KEY, CFG.DEFAULT_SITE_ID)
    st.session_state.setdefault(PHYSICS_KEY, None)


def current() -> Optional[dict]:
    """The loaded dataset bundle, or None when nothing has been loaded yet."""
    return st.session_state.get(STATE_KEY)


def selected_site() -> str:
    return st.session_state.get(SITE_KEY) or CFG.DEFAULT_SITE_ID


def site_label(site_id: str) -> str:
    from src.registry import site_metadata
    try:
        m = site_metadata(site_id)
    except KeyError:
        return site_id
    name = m.get("name") or ""
    return site_id if name in ("", site_id) else f"{site_id} — {name}"


def site_selector() -> None:
    """Sidebar selector over the registry; every prediction states the site model it used."""
    from src.registry import list_sites
    sites = list_sites()
    sel = st.session_state.get(SITE_KEY)
    if sel not in sites:
        sel = st.session_state[SITE_KEY] = CFG.DEFAULT_SITE_ID
    # SITE_KEY is plain state (not widget-bound) so train_site() can switch it programmatically;
    # the widget mirrors it through ``index``.
    choice = st.selectbox("Site model", sites, index=sites.index(sel), format_func=site_label,
                          help="Registered sites (artifacts/models/<site>/). Predictions use the selected site's own models.")
    if choice != sel:
        st.session_state[SITE_KEY] = choice
        st.rerun()


def require_dataset(need_clean: bool = True, need_same_site: bool = False) -> Optional[dict]:
    """Return the dataset bundle or render a prompt to go to page 1 (and return None)."""
    ds = current()
    if ds is None:
        st.info("No dataset loaded yet. Go to **Upload and validate** to upload a file or use the "
                "bundled 2010 dataset.", icon=":material/upload_file:")
        st.page_link("pages/1_Upload_and_Validate.py", label="Go to upload and validate",
                     icon=":material/arrow_forward:")
        return None
    if need_clean and ds["gate"]["tier"] == SCHEMA_INVALID:
        st.error(f"**{ds['name']}** failed validation, so this page is disabled. Fix the problems listed "
                 "on the upload page and upload the file again.", icon=":material/block:")
        st.page_link("pages/1_Upload_and_Validate.py", label="See what failed", icon=":material/arrow_forward:")
        return None
    if need_same_site and ds["gate"]["tier"] != SAME_SITE:
        st.error("**The 2010 site's models are disabled for this dataset.** " + " ".join(ds["gate"]["reasons"])
                 + " Train a model for this site or use the physics model from the upload page.",
                 icon=":material/location_off:")
        return None
    return ds


# --------------------------------------------------------------------------- reading
@st.cache_data(show_spinner=False, max_entries=4)
def excel_sheets(data: bytes) -> list[str]:
    return pd.ExcelFile(io.BytesIO(data)).sheet_names


@st.cache_data(show_spinner="Reading file…", max_entries=4)
def read_upload(data: bytes, name: str, sheet: Optional[str]) -> pd.DataFrame:
    buf = io.BytesIO(data)
    if name.lower().endswith(".csv"):
        return pd.read_csv(buf)
    return pd.read_excel(buf, sheet_name=sheet)


@st.cache_data(show_spinner="Loading the bundled 2010 dataset…")
def bundled_raw() -> pd.DataFrame:
    return load_raw()  # src.ingest: cached parquet of the bundled workbook


def data_key(df: pd.DataFrame) -> str:
    """Stable content hash used to key per-dataset caches."""
    h = pd.util.hash_pandas_object(df, index=False).to_numpy()
    return hashlib.sha1(h.tobytes() + ",".join(map(str, df.columns)).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- tier 1: schema
def schema_check(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Parse timestamps (src.ingest.parse_raw) and run src.validate.check_schema.

    Returns the parsed frame and a list of ``{"column", "problem"}`` failures.
    """
    failures: list[dict] = []
    parsed = df
    if CFG.TIME_COL in df.columns:
        had_value = df[CFG.TIME_COL].notna()
        parsed = parse_raw(df, errors="coerce")
        bad = int(had_value.sum() - parsed[CFG.TIME_COL].notna().sum())
        n_null = int((~had_value).sum())
        if bad:
            sample = df.loc[had_value & pd.to_datetime(df[CFG.TIME_COL], errors="coerce").isna(),
                            CFG.TIME_COL].astype(str).head(3).tolist()
            failures.append({"column": CFG.TIME_COL,
                             "problem": f"{bad} unparseable timestamps (e.g. {', '.join(sample)})"})
        if n_null:
            failures.append({"column": CFG.TIME_COL, "problem": f"{n_null} empty timestamps"})
    for msg in V.check_schema(parsed):
        kind, _, detail = msg.partition(":")
        if kind.startswith("dtype mismatch on"):
            failures.append({"column": kind.replace("dtype mismatch on", "").strip(), "problem": detail.strip()})
        else:
            failures.append({"column": detail.strip(), "problem": kind.strip()})
    if not failures:
        ts = V.check_timestamps(parsed)
        if ts["n_duplicates"]:
            failures.append({"column": CFG.TIME_COL, "problem": f"{ts['n_duplicates']} duplicate timestamps"})
    return parsed, failures


def expected_schema_table(df: pd.DataFrame) -> pd.DataFrame:
    exp = dict(CFG.EXPECTED_SCHEMA)
    return pd.DataFrame({"column": list(exp), "expected dtype": list(exp.values()),
                         "found dtype": [str(df[c].dtype) if c in df.columns else "(missing)" for c in exp]})


# --------------------------------------------------------------------------- tier 2: site
@st.cache_data(show_spinner=False)
def training_reference() -> dict:
    """Trained module id and the training set's monthly mean Gt (from Part A outputs)."""
    report = load_json(CFG.CLEANING_REPORT_JSON)
    drop = next(n for n in report["notes"] if n.get("rule") == "drop_columns")
    tr = load_clean()
    gt = tr.groupby(tr[CFG.TIME_COL].dt.month)["Gt"].mean()
    return {"module": drop["evidence"]["module"]["value"], "monthly_gt": {int(k): float(v) for k, v in gt.items()}}


def site_check(parsed: pd.DataFrame) -> dict:
    """Cheap different-site test: module identifier + monthly mean Gt profile correlation."""
    ref = training_reference()
    reasons: list[str] = []
    modules = sorted(map(str, parsed["module"].dropna().unique()))
    module_ok = modules == [str(ref["module"])]
    if not module_ok:
        reasons.append(f"Module identifier {modules} differs from the trained module '{ref['module']}'.")
    up = parsed.groupby(parsed[CFG.TIME_COL].dt.month)["Gt"].mean()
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
            reasons.append(f"Monthly mean Gt profile correlates at r = {corr:.2f} with the training site "
                           f"(threshold {SITE_GT_PROFILE_MIN_CORR:.2f}).")
    profile = pd.DataFrame({"month": common, "uploaded": [float(up.loc[m]) for m in common],
                            "training": [ref["monthly_gt"][m] for m in common]})
    return {"tier": SAME_SITE if not reasons else DIFFERENT_SITE, "reasons": reasons, "modules": modules,
            "trained_module": ref["module"], "corr": corr, "n_common_months": len(common), "profile": profile}


# --------------------------------------------------------------------------- cleaning
@st.cache_data(show_spinner="Cleaning (src.clean)…", max_entries=4)
def clean_cached(key: str, _parsed: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    return clean(_parsed)


def load_dataset(raw: pd.DataFrame, name: str) -> dict:
    """Run the three-tier gate on a raw frame and store the bundle in session state."""
    parsed, failures = schema_check(raw)
    bundle: dict[str, Any] = {"name": name, "key": data_key(raw), "raw": parsed, "schema_failures": failures,
                              "clean": None, "report": None, "clean_error": None}
    if failures:
        bundle["gate"] = {"tier": SCHEMA_INVALID, "reasons": ["Schema validation failed."]}
    else:
        try:
            bundle["clean"], bundle["report"] = clean_cached(bundle["key"], parsed)
            bundle["gate"] = site_check(parsed)
        except (CleaningAbort, ValueError) as exc:
            bundle["clean_error"] = str(exc)
            bundle["gate"] = {"tier": SCHEMA_INVALID, "reasons": [f"Cleaning stopped: {exc}"]}
    st.session_state[STATE_KEY] = bundle
    return bundle


# --------------------------------------------------------------------------- models (read-only)
@st.cache_resource(show_spinner=False)
def model_metadata(name: str, site_id: Optional[str] = None) -> dict:
    """Sidecar metadata of a persisted model (model object cached alongside)."""
    _, meta = load_model(name, site_id)
    return meta


def train_site(raw: pd.DataFrame, site_id: str, site_meta: dict) -> dict:
    """Run src.site_training.train_site_models and refresh the caches that hold site models."""
    from src import predict
    from src.site_training import train_site_models
    summary = train_site_models(raw, site_id, site_meta)
    predict._model.cache_clear()
    model_metadata.clear()
    st.session_state[SITE_KEY] = site_id
    st.session_state["last_training"] = summary
    return summary


# --------------------------------------------------------------------------- EDA (src.eda)
_EDA_LOCK = threading.Lock()   # src.eda writes to a module-level output dir; serialise access


def _eda_specs() -> dict[str, Callable]:
    from src import eda
    return {"pmax_vs_gt": eda.plot_pmax_vs_gt, "monthly_efficiency": eda.plot_monthly_efficiency,
            "diurnal": eda.plot_diurnal_profiles, "correlation": eda.plot_correlation,
            "availability": eda.plot_availability_calendar, "gt_distribution": eda.plot_gt_distribution}


@st.cache_data(show_spinner="Regenerating EDA figures for this dataset (src.eda)…", max_entries=8)
def eda_figures(key: str, variant: str, _df: pd.DataFrame, _report: CleaningReport) -> dict[str, Any]:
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
