"""Downloads backed by the existing report builders."""
import streamlit as st

from app.components import report_download as downloads
from app.components import sitekey as K
from app.components.forecast_view import forecast_inputs
from src.tomorrow import ForecastRefused
from src.registry import site_metadata

if not K.has_selection():
    st.info("Choose a site in the sidebar to see its reports.")
    st.page_link("app_pages/data.py", label="Upload a dataset", icon=":material/upload_file:")
else:
    sid = K.selected_site()
    st.caption(site_metadata(sid).get("name") or sid)
    for title, kind in (("Site validation", "sites"), ("Data quality", "data"), ("Power forecast", "forecast")):
        with st.container(border=True):
            st.subheader(title, anchor=False)
            opts = {}
            if kind == "forecast":
                revision, frame = st.session_state.get(f"gm_export@{sid}", (None, None))
                current = False
                if frame is not None:
                    try:
                        _, today, _, active_revision = forecast_inputs(sid)
                        current = (revision == active_revision and frame.attrs.get("site_id") == sid
                                   and frame.attrs.get("day", "") > today.isoformat())
                    except ForecastRefused as exc:
                        st.warning(exc.reason)
                if not current:
                    st.page_link("app_pages/overview.py", label="Open Overview to generate a forecast")
                    continue
                st.caption(f"Forecast for {frame.attrs['day']} · {frame.attrs['timezone']}")
                opts = {"mode": "Forecast", "forecast": frame}
            downloads.report_download_buttons(kind, sid, opts=opts, slot=st.container())

