"""DATA: upload, and nothing else. The chain runs itself (app.components.upload_chain): Detect, Confirm (verified by
physics), Clean, Check, Explore, Train, Register, and then the replay of the full record, the notable windows and their
verified summaries (app.components.findings). The page shows one outcome line and the result; every step's detail,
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


def source():
    """Read the upload; returns a callable that draws the sheet choice (and its override) inside the disclosure."""
    from src.ingestion.sheets import NoSheetMaps, UnreadableFile
    up = st.file_uploader("Upload a plant dataset (.csv, .xlsx or .parquet)",
                          type=["csv", "txt", "tsv", "xlsx", "xlsm", "parquet"])
    if up is None:
        return None
    data = up.getvalue()
    auto_key = K.skey(f"auto_sheet_{up.file_id}")
    sheet_key = K.skey(f"sheet_{up.file_id}")
    try:
        auto = st.session_state.get(auto_key) or _choose(data, up.name, None)
    except UnreadableFile as exc:
        ui.outcome("Refused: the file could not be read", [str(exc), "Nothing was ingested: every registered site and "
                                                           "its models are unchanged."], tone="refused")
        return None
    except NoSheetMaps as exc:
        ui.outcome("Refused at Detect", [f"No sheet in this file maps to the schema. {exc}",
                                         "Upload a file whose table has columns such as a timestamp, power and "
                                         "irradiance."], tone="refused")
        return None
    except Exception as exc:  # noqa: BLE001
        ui.error_state("The file could not be read", f"{type(exc).__name__}: {exc}",
                       "check that it is a .csv or .xlsx table, and upload it again. Nothing was ingested: every "
                       "registered site and its models are unchanged.")
        return None
    st.session_state[auto_key] = auto
    sheets = [s.sheet for s in auto.tried]
    pick = st.session_state.get(sheet_key, auto.chosen.sheet)
    override = None if pick == auto.chosen.sheet or pick not in sheets else pick
    choice = auto if override is None else _choose(data, up.name, override)
    seen = (up.file_id, choice.chosen.sheet)
    if st.session_state.get(K.skey("last_upload")) != seen:
        label = up.name + (f" [{choice.chosen.sheet}]" if choice.chosen.sheet is not None else "")
        ds = U.new_bundle(choice.frame, label)
        ds["table_choice"] = choice.summary()
        ds["file_sha256"] = hashlib.sha256(data).hexdigest()       # with table + mapping: the dataset identity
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


def render() -> None:
    prelude = source()
    ds = P.current()
    if ds is None:
        title, cause, action = U.current_state(None)
        ui.empty_state(title, cause, action)
        return
    U.render(ds, prelude=prelude)


from app.components import report_download  # noqa: E402

_reports = report_download.top_right()          # filled once the page ran: the report reads what it showed
render()
report_download.page_buttons("data", _reports)
