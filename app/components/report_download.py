"""Download report: the Data, Sites and Forecast pages' report buttons (PDF, HTML, JSON) and their CSV downloads.

Read-only over what the page already computed (``reports``): the report is built only when a button is clicked
(``st.download_button`` with a callable, run off the script thread), cached per (site, run, page options), and the
buttons sit at the top right of the page. With nothing to report the buttons are disabled and the reason is shown.

Each page creates the slot first (``top_right``) and fills it after its own content ran (``page_buttons``), so the
report reads the same window, mode and upload the page has just shown.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import streamlit as st

FORMATS = (("pdf", "Download PDF"), ("html", "Download HTML"), ("json", "Download JSON"))
CSV_LABEL = {"cleaned": "Cleaned data (CSV)", "quarantine": "Quarantine table (CSV)",
             "predictions": "Predictions (CSV)"}
PAGE_CSVS = {"data": ("cleaned", "quarantine"), "sites": (), "forecast": ("predictions",)}


def top_right():
    """An empty container at the top right of the page, filled by ``page_buttons`` once the page has run."""
    _, right = st.columns([3, 2])
    return right.container()


def _stamp(key: str) -> str:
    """The report's generation time, fixed per (site, run, options) for this session so the file name and the
    report's own 'generated' line agree across reruns."""
    k = f"report_stamp@{key}"
    if k not in st.session_state:
        st.session_state[k] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return st.session_state[k]


def unavailable(kind: str, site_id: Optional[str], opts: Optional[dict] = None) -> Optional[str]:
    """Why there is nothing to report yet, or None."""
    if not site_id:
        return "choose a site (or upload a dataset on Data) first"
    from src.registry import site_dir, site_metadata
    try:
        meta = site_metadata(site_id)
    except KeyError:
        return f"site {site_id} is not registered yet"
    if meta.get("registration") == "pending":
        return "the upload chain has not registered this site yet"
    if kind == "forecast":
        from src.registry import has_model
        if not (has_model("conditional_env", site_id) or (site_dir(site_id) / "pvwatts_physics.json").exists()):
            return f"{site_id} has no model to replay, so there is no forecast to report"
        if (opts or {}).get("mode") == "Live" and ((opts or {}).get("live") or {}).get("profile") is None:
            return "no live forecast is on the page yet"
    return None


def _csv_unavailable(which: str, site_id: str, run_id: Optional[str]) -> Optional[str]:
    if which == "quarantine":
        from reports import _util as U
        if not any((b / "quarantine.csv").exists() for b in (U.run_dir(site_id, run_id), U.site_dir(site_id))):
            return "no quarantine record is stored for this site"
    return None


def _safe(fn, fmt: str):
    """The bytes; on a failure, a short explanation in the same format (never a traceback)."""
    def run():
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            msg = f"The report could not be built: {type(exc).__name__}. Nothing was changed."
            if fmt == "json":
                import json
                return json.dumps({"error": msg}).encode()
            if fmt == "pdf":
                from fpdf import FPDF
                pdf = FPDF()
                pdf.add_page()
                pdf.set_font("helvetica", size=12)
                pdf.multi_cell(0, 6, msg)
                return bytes(pdf.output())
            return msg.encode()
    return run


def report_download_buttons(kind: str, site_id: Optional[str], run_id: Optional[str] = None,
                            opts: Optional[dict] = None, slot=None) -> None:
    """Download PDF / HTML / JSON of the ``kind`` report for ``site_id`` (and the page's CSVs), in ``slot`` (default:
    a new top-right container). Disabled, with the reason, when there is nothing to report yet."""
    import reports as R
    slot = slot if slot is not None else top_right()
    opts = dict(opts or {})
    why = unavailable(kind, site_id, opts)
    with slot:
        if why:
            cols = st.columns(len(FORMATS))
            for c, (fmt, label) in zip(cols, FORMATS):
                c.download_button(label, b"", file_name=f"report.{fmt}", disabled=True,
                                  key=f"rep_{kind}_{fmt}_off", width="stretch")
            st.caption(f"Download report: nothing to report yet ({why}).")
            return
        from src.registry import site_metadata
        off = site_metadata(site_id).get("utc_offset_hours")
        okey = R.opts_key(opts)
        opts["now"] = _stamp(f"{kind}@{site_id}@{run_id}@{okey}")
        when = datetime.fromisoformat(opts["now"])
        tag = f"{site_id}_{okey}"
        cols = st.columns(len(FORMATS))
        for c, (fmt, label) in zip(cols, FORMATS):
            c.download_button(label, data=_safe(lambda f=fmt: R.report_bytes(kind, site_id, run_id, opts, f), fmt),
                              file_name=R.filename(site_id, kind, fmt, when, off), mime=R.FORMATS[fmt],
                              key=f"rep_{kind}_{fmt}@{tag}", on_click="ignore", width="stretch")
        csvs = PAGE_CSVS.get(kind, ())
        if csvs:
            cc = st.columns(len(csvs))
            for c, which in zip(cc, csvs):
                no = _csv_unavailable(which, site_id, run_id)
                c.download_button(CSV_LABEL[which],
                                  data=b"" if no else _safe(lambda w=which: R.csv_bytes(w, site_id, run_id, opts), "csv"),
                                  file_name=R.filename(site_id, R.CSVS[which], "csv", when, off), mime="text/csv",
                                  key=f"rep_csv_{which}@{tag}", on_click="ignore", disabled=bool(no),
                                  help=no, width="stretch")
        st.caption(f"{R.TITLES[kind]} · {site_id} · built from the app's stored results when clicked.")


# --------------------------------------------------------------------------- what each page passes
def page_context(kind: str) -> tuple[Optional[str], dict]:
    """(site, options) for the page that just ran, read from its own session state."""
    from app.components import pipeline as P
    from app.components import sitekey as K
    sid = P.selected_site() if K.has_selection() else None
    opts: dict = {}
    if kind == "data":
        ds = P.current()
        reg = ((ds or {}).get("steps") or {}).get("register") or {}
        if ds and reg.get("site_id"):
            sid = reg["site_id"]
            opts = {"file_name": str(ds.get("name") or ""), "file_sha256": ds.get("file_sha256")}
            opts = {k: v for k, v in opts.items() if v}
    elif kind == "forecast" and sid:
        opts = dict(st.session_state.get(f"fc_report@{sid}") or {})
        mode = st.session_state.get(f"fc_mode@{sid}") or "Replay"
        if mode == "Live":
            opts = {"mode": "Live"}
            live = st.session_state.get(f"fc_live_profile@{sid}")
            if live is not None:
                opts["live"] = live
    return sid, opts


def page_buttons(kind: str, slot) -> None:
    from app.components import failure
    with failure.guard(f"{kind.capitalize()}: report download", "The report buttons could not be drawn",
                       intact="Nothing was changed: reports only read the app's stored results."):
        sid, opts = page_context(kind)
        report_download_buttons(kind, sid, None, opts, slot)
