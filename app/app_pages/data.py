"""DATA: upload, then the chain Detect, Confirm, Clean, Check, Explore, Train, Register (app.components.upload_chain).
The dataset belongs to the selected site; registering it makes it a site of its own."""
import streamlit as st

from app.components import pipeline as P
from app.components import sitekey as K
from app.components import ui
from app.components import upload_chain as U
from src.config import CFG


def source() -> None:
    with st.container(border=True):
        c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
        with c1:
            up = st.file_uploader("Upload .xlsx or .csv", type=["xlsx", "csv"])
        use_bundled = False
        if K.selected_site() == CFG.DEFAULT_SITE_ID:
            with c2:
                use_bundled = st.button(f"Use the bundled {CFG.DEFAULT_SITE_ID} dataset", type="primary")
        if up is not None:
            data = up.getvalue()
            sheet = None
            if up.name.lower().endswith(".xlsx"):
                sheets = P.excel_sheets(data)
                sheet = st.selectbox("Sheet", sheets, index=sheets.index(CFG.SHEET_NAME) if CFG.SHEET_NAME in sheets else 0)
            seen = (up.file_id, sheet)
            if st.session_state.get(K.skey("last_upload")) != seen:
                try:
                    raw = P.read_upload(data, up.name, sheet)
                except Exception as exc:  # noqa: BLE001
                    ui.error_state("The file could not be read", f"{type(exc).__name__}: {exc}",
                                   "check that it is a .csv or .xlsx table with a header row, and upload it again.")
                else:
                    U.new_bundle(raw, up.name + (f" [{sheet}]" if sheet else ""))
                    st.session_state[K.skey("last_upload")] = seen
                    st.rerun()
        if use_bundled:
            U.new_bundle(P.bundled_raw(), f"{CFG.RAW_PATH.name} [{CFG.SHEET_NAME}]", bundled=True)
            st.rerun()


def render() -> None:
    source()
    ds = P.current()
    if ds is None:
        title, cause, action = U.current_state(None)
        ui.empty_state(title, cause, action)
        return
    U.render(ds)


render()
