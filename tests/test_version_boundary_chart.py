"""A chart spanning model-version changes marks each boundary and names both versions (Sites, week view)."""
import shutil

import pandas as pd
from streamlit.testing.v1 import AppTest

from tests.test_app import MAIN, offline  # noqa: F401  (autouse: temp activity store, no API client)

PROBE = "version_chart_probe"


def _rows(A, version, start, days, pred):
    out = []
    for h in range(days * 24):
        t = start + pd.Timedelta(hours=h)
        if 3 <= t.hour <= 11:
            out.append(A.forecast_row(mode="replay", site_id=PROBE, issue_time=t - pd.Timedelta(hours=1), target_time=t,
                                      model_name="SYNTHETIC", site_state="ACCUMULATING", weather_tier="1",
                                      predicted_w=pred, model_version=version, notes="SYNTHETIC test row"))
    return out


def test_week_chart_draws_and_names_every_version_boundary():
    from app.components import activity as A
    from src.registry import register_site, site_dir
    register_site(PROBE, {"name": "version chart probe"})
    try:
        t0 = pd.Timestamp("2010-06-01 00:00", tz="UTC")
        for i, v in enumerate(("1.0.0", "1.0.0+r1", "1.0.0+r2")):
            A.append_forecasts(_rows(A, v, t0 + pd.Timedelta(days=14 * i), 14, 150.0 - 5 * i))
        t = A.forecasts(PROBE, "replay")
        A.attach_forecast_actuals("replay", PROBE, {x: 129.0 for x in t["target_time_utc"].map(A.utc_iso)}, "SYNTHETIC")
        at = AppTest.from_file(MAIN, default_timeout=240)
        at.session_state["site_id"] = PROBE
        at.run()
        at.switch_page("app_pages/sites.py").run()
        at.session_state[f"site_section_{PROBE}"] = "Archive"
        at.session_state[f"site_archive_{PROBE}"] = "Replay"
        at.session_state[f"agg_{PROBE}"] = "week"           # the archive view's granularity control
        at.run()
        assert not at.exception, [e.value for e in at.exception]
        from tests.test_site_isolation import page_text
        spec = page_text(at)                                 # every element's proto, charts included
        for a, b in (("1.0.0", "1.0.0+r1"), ("1.0.0+r1", "1.0.0+r2")):
            label = f"{a} → {b}"
            assert label in spec or label.encode("unicode_escape").decode() in spec or \
                f"{a} \\\\u2192 {b}" in spec, label
        assert "model_version" in spec                       # one line per version: never joined across a change
    finally:
        shutil.rmtree(site_dir(PROBE), ignore_errors=True)
