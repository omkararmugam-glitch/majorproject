"""Upload regressions using only generated tables and a simulated registration."""
import pandas as pd
from streamlit.testing.v1 import AppTest


def test_metadata_reader_never_reloads_measurements(monkeypatch):
    from src.ingestion.site_sheet import read_site_sheet
    from tests.test_tomorrow import ROWS, _workbook

    calls = []
    parse = pd.ExcelFile.parse

    def tracked(book, *args, **kwargs):
        calls.append((kwargs["sheet_name"], kwargs["nrows"]))
        return parse(book, *args, **kwargs)

    monkeypatch.setattr(pd.ExcelFile, "parse", tracked)
    assert read_site_sheet(_workbook(ROWS), "demo.xlsx", "data")["sheet"] == "site_metadata"
    assert calls == [("README", 501), ("site_metadata", 501)]


def test_registration_rerun_does_not_parse_again_or_start_summaries(monkeypatch):
    from app.components import pipeline as P
    from app.components import report_download, upload_chain as U
    from src.ingestion import sheets

    calls = []
    choose = sheets.choose_table

    def tracked(*args):
        calls.append("parse")
        return choose(*args)

    def advance(ds, i, step, live):
        if step != "register" or U.status(ds, step):
            return False
        import streamlit as st
        from app.components import sitekey as K
        calls.append("register")
        ds["steps"] = {s: {"status": "ok"} for s in U.STEPS}
        ds["steps"]["register"]["site_id"] = "generated"
        st.session_state[K.skey("last_upload", "generated")] = st.session_state[K.skey("last_upload")]
        st.session_state[P.STATE_KEY]["generated"] = ds
        st.session_state[P.SITE_KEY] = "generated"
        return True

    def findings(ds, live):
        calls.append("analysis")
        ds.update(findings_ran=True, findings_error="simulated offline")

    monkeypatch.setattr(sheets, "choose_table", tracked)
    monkeypatch.setattr(U, "_advance", advance)
    monkeypatch.setattr(U, "_findings", findings)
    monkeypatch.setattr(U, "_has_domain", lambda sid: False)
    monkeypatch.setattr(report_download, "page_buttons", lambda *a: None)
    from app.components import failure
    from src import registry
    from pathlib import Path
    monkeypatch.setattr(P, "visible_sites", lambda: ["generated"])
    monkeypatch.setattr(registry, "site_metadata", lambda sid: {"name": "Test site"})
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app/main.py"), default_timeout=30).run()
    app.switch_page("app_pages/data.py").run()
    data = b"timestamp,power,irradiance\n2020-01-01 12:00,100,500\n2020-01-01 13:00,200,800\n"
    app.file_uploader[0].set_value(("generated.csv", data, "text/csv")).run()
    assert not app.exception
    assert calls == ["parse", "register"]
    assert not app.session_state[failure.FAILURES]
    assert not any(b.label.startswith("Run historical") for b in app.button)
    assert [t.label for t in app.tabs] == ["Summary", "Site details", "Data quality", "Analysis", "Processing"]
    app.session_state["data_tabs_generated"] = "Analysis"
    app.run()
    assert not app.session_state[failure.FAILURES]
    # AppTest does not submit tab state when it sends a button click.
    app.session_state["data_tabs_generated"] = "Analysis"
    next(b for b in app.button if b.label.startswith("Run historical")).click().run()
    assert not app.session_state[failure.FAILURES]
    assert not app.exception
    assert calls == ["parse", "register", "analysis"]


def test_site_picker_reuses_unchanged_metadata_and_refreshes_after_edit(tmp_path, monkeypatch):
    from app.components import pipeline
    from src import registry
    path = tmp_path / registry.SITE_FILE
    path.write_text('{"name":"First"}')
    calls = []
    original = registry.site_metadata

    def tracked(site):
        calls.append(site)
        return original(site)

    monkeypatch.setattr(registry, "site_dir", lambda site: tmp_path)
    monkeypatch.setattr(registry, "list_sites", lambda: ["sample"])
    monkeypatch.setattr(registry, "site_metadata", tracked)
    assert pipeline.visible_sites() == ["sample"]
    assert "First" in pipeline.site_option("sample")
    assert calls == ["sample"]
    path.write_text('{"name":"Second site", "registration":"pending"}')
    assert pipeline.visible_sites() == []
    assert "Second site" in pipeline.site_option("sample")
    assert calls == ["sample", "sample"]
