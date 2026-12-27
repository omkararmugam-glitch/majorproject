"""DATA: upload, and nothing else. The chain runs itself (app.components.upload_chain): Detect, Confirm (verified by
physics), Clean, Check, Explore, Train, Register. Full replay and verified summaries are available on request. The page shows one outcome line and the result; every step's detail,
including which sheet and header row were chosen and the sheet override, is under "How this was derived".

Which sheet, and which row is the header, are chosen by content (src.ingestion.sheets), never by position."""
import hashlib

import streamlit as st

from app.components import sitekey as K
from app.components import pipeline as P
from app.components import ui
from app.components import upload_chain as U


def _choose(data: bytes, name: str, sheet):
    from src.ingestion.sheets import choose_table
    return choose_table(data, name, sheet)


_FAILED = object()


def source(errors):
    """Read the upload; returns a callable that draws the sheet choice (and its override) inside the disclosure."""
    up = st.file_uploader("Upload a plant dataset (.csv, .xlsx or .parquet)",
                          type=["csv", "txt", "tsv", "xlsx", "xlsm", "parquet"], key="plant_file")
    if up is None:
        st.session_state.pop("_data_upload_choice", None)
        return None
    from src.ingestion.sheets import NoSheetMaps, UnreadableFile
    # Registration changes the selected site. Keep one parsed upload per session across that rerun.
    cache_key = "_data_upload_choice"
    sheet_key = f"upload_sheet_{up.file_id}"
    cached = st.session_state.get(cache_key)
    try:
        if not cached or cached["id"] != up.file_id:
            with st.spinner("Reading the file and identifying columns..."):
                cached = {"id": up.file_id, "auto": _choose(up.getvalue(), up.name, None)}
            st.session_state[cache_key] = cached
        auto = cached["auto"]
        sheets = [s.sheet for s in auto.tried]
        # Hidden Processing controls lose widget state. Keep the selected sheet with the parsed upload.
        pick = st.session_state.get(sheet_key, cached.get("selected_sheet", auto.chosen.sheet))
        cached["selected_sheet"] = pick
        choice = auto
        if pick != auto.chosen.sheet and pick in sheets:
            if cached.get("override_sheet") != pick:
                cached.update(override=_choose(up.getvalue(), up.name, pick), override_sheet=pick)
            choice = cached["override"]
    except UnreadableFile as exc:
        with errors.container():
            ui.outcome("Refused: the file could not be read",
                       [str(exc), "Remove or replace this file. Your saved sites and models are unchanged."],
                       tone="refused")
        return _FAILED
    except NoSheetMaps as exc:
        with errors.container():
            ui.outcome("Refused at Detect", [f"No sheet in this file maps to the schema. {exc}",
                                             "Upload a table with timestamps and measured power."], tone="refused")
        return _FAILED
    except Exception as exc:  # noqa: BLE001
        with errors.container():
            ui.error_state("The file could not be read", f"{type(exc).__name__}: {exc}",
                           "check the file format and upload it again. Your saved sites and models are unchanged.")
        return _FAILED
    seen = (up.file_id, choice.chosen.sheet)
    if cached.get("owner") not in (None, K.selected_site()) and st.session_state.get(K.skey("last_upload")) != seen:
        st.caption("This file belongs to the previous site. Choose another file for this site.")
        return None
    cached["owner"] = K.selected_site()
    if st.session_state.get(K.skey("last_upload")) != seen:
        label = up.name + (f" [{choice.chosen.sheet}]" if choice.chosen.sheet is not None else "")
        ds = U.new_bundle(choice.frame, label)
        ds["table_choice"] = choice.summary()
        ds["file_sha256"] = hashlib.sha256(up.getvalue()).hexdigest()       # with table + mapping: the dataset identity
        st.session_state[K.skey("last_upload")] = seen

    def sheet_detail() -> None:
        where = f"Sheet '{choice.chosen.sheet}'" if choice.chosen.sheet is not None else "Table"
        st.markdown(f"**{where}** chosen: {choice.why}. Tried: "
                    + ", ".join(f"'{s.sheet}' score {s.score}" for s in auto.tried if s.sheet is not None)
                    if choice.chosen.sheet is not None else f"**{where}**: {choice.why}.")
        if choice.notes:
            st.markdown("**Reading steps applied:** " + "; ".join(choice.notes).replace("$", "\\$"))
        if up.name.lower().endswith((".xlsx", ".xlsm")):
            st.selectbox("Sheet (override)", sheets, index=sheets.index(choice.chosen.sheet), key=sheet_key)
    return sheet_detail


def saved_dataset(sid):
    """Keep saved records accessible even after the upload session ends."""
    from src.registry import site_metadata
    summary, settings, checks, readings, trace = st.tabs(
        ["Summary", "Site details", "Data quality", "Measurements", "Processing"],
        key=f"saved_tabs_{sid}", on_change="rerun")
    if summary.open:
        with summary:
            meta = site_metadata(sid)
            with st.container(border=True):
                st.subheader("Registered dataset", anchor=False)
                st.text(meta.get("source_file") or meta.get("name") or sid)
                with st.container(horizontal=True):
                    st.page_link("app_pages/sites.py", label="View site", icon=":material/location_on:")
                    st.page_link("app_pages/forecast.py", label="Open forecast", icon=":material/trending_up:")
    elif settings.open:
        with settings:
            from app.components import any_dataset, privacy
            any_dataset.answers_form(sid)
            privacy.settings_box()
            st.page_link("app_pages/sites.py", label="Manage location in My Sites", icon=":material/location_on:")
    elif checks.open:
        with checks:
            from app.components import any_dataset, quality
            any_dataset.site_badge(sid)
            quality.render_site(sid)
    elif readings.open:
        with readings:
            from src.site_data import has_record, load_site_clean
            if has_record(sid):
                frame = load_site_clean(sid)
                st.caption(f"{len(frame):,} cleaned readings. Use Export for the full CSV.")
                st.dataframe(frame.tail(500).iloc[::-1], height=360, hide_index=True, width="stretch")
            else:
                st.info("No saved measurements for this site.")
    elif trace.open:
        with trace, st.container(height=390):
            from app.components import self_description
            self_description.render(self_description.load_trace(sid))


def render() -> bool:
    errors = st.empty()
    current = P.current()
    if (current and U.status(current, "register") == "ok") or (current is None and K.has_selection()):
        with st.popover("Upload another dataset", icon=":material/upload_file:"):
            prelude = source(errors)
    else:
        prelude = source(errors)
    if prelude is _FAILED:
        return False
    ds = P.current()
    if ds is None:
        if K.has_selection():
            saved_dataset(K.selected_site())
        else:
            st.caption("Include a timestamp and measured power. Add irradiance and temperature for model training.")
    else:
        U.render(ds, prelude=prelude)
    return True


from app.components import report_download  # noqa: E402

_reports = report_download.top_right("Data Hub")          # filled once the page ran: the report reads what it showed
if render():
    report_download.page_buttons("data", _reports)
else:
    report_download.report_download_buttons("data", None, slot=_reports)
