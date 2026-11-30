"""DATA: upload, and the chain runs itself: Detect, Confirm, Clean, Check, Explore, Train, Register
(app.components.upload_chain). A site is what a dataset describes: the chain registers the site this file describes,
from what the ingestion graph derived. The only stop is a mapping the system cannot resolve.

Which sheet, and which row is the header, are chosen by content (src.ingestion.sheets), never by position; the
choice and its reason are stated, and the sheet dropdown overrides it."""
import hashlib

import streamlit as st

from app.components import sitekey as K
from app.components import pipeline as P
from app.components import ui
from app.components import upload_chain as U


def _choose(data: bytes, name: str, sheet):
    from src.ingestion.sheets import choose_table
    return choose_table(data, name, sheet)


def source() -> None:
    from src.ingestion.sheets import NoSheetMaps
    with st.container(border=True):
        up = st.file_uploader("Upload .xlsx or .csv", type=["xlsx", "csv"])
        if up is None:
            return
        data = up.getvalue()
        override = None
        auto_key = K.skey(f"auto_sheet_{up.file_id}")
        try:
            auto = st.session_state.get(auto_key) or _choose(data, up.name, None)
        except NoSheetMaps as exc:
            ui.error_state("No sheet in this file maps to the schema", str(exc),
                           "upload a file whose table has column names such as a timestamp, power and irradiance.")
            return
        except Exception as exc:  # noqa: BLE001
            ui.error_state("The file could not be read", f"{type(exc).__name__}: {exc}",
                           "check that it is a .csv or .xlsx table, and upload it again.")
            return
        st.session_state[auto_key] = auto
        sheets = [s.sheet for s in auto.tried]
        if up.name.lower().endswith(".xlsx"):
            pick = st.selectbox("Sheet (override)", sheets, index=sheets.index(auto.chosen.sheet),
                                key=K.skey(f"sheet_{up.file_id}"))
            override = None if pick == auto.chosen.sheet else pick
        choice = auto if override is None else _choose(data, up.name, override)
        where = f"Sheet '{choice.chosen.sheet}'" if choice.chosen.sheet is not None else "Table"
        st.markdown(f"**{where}** chosen: {choice.why}. Tried: "
                    + ", ".join(f"'{s.sheet}' score {s.score}" for s in auto.tried if s.sheet is not None)
                    if choice.chosen.sheet is not None else f"**{where}**: {choice.why}.")
        seen = (up.file_id, choice.chosen.sheet)
        if st.session_state.get(K.skey("last_upload")) != seen:
            label = up.name + (f" [{choice.chosen.sheet}]" if choice.chosen.sheet is not None else "")
            ds = U.new_bundle(choice.frame, label)
            ds["table_choice"] = choice.summary()
            ds["file_sha256"] = hashlib.sha256(data).hexdigest()       # with table + mapping: the dataset identity
            st.session_state[K.skey("last_upload")] = seen


def render() -> None:
    source()
    ds = P.current()
    if ds is None:
        title, cause, action = U.current_state(None)
        ui.empty_state(title, cause, action)
        return
    U.render(ds)


render()
