"""Cross-site contamination: a site with no artifacts must never show another site's numbers.

Every surface reads the SELECTED site's artifacts. A site that has none for a surface shows an empty state naming
what is missing; it never falls back to hit_2010's figures. The sentinels are hit_2010's own published values:
performance-model test MAE 4.66 W, physics chain 8.08 W, 18,581 rows, 341 days, 0.430, and forecast skill against
CP of 9.5 / 14.2 / 19.8 %.

The scrape is deliberately wide: every element's proto (markdown, html, labels, help, chart specs), every
dataframe cell, every chart dataset. If a number reaches the page by any route, it is caught here.
"""
from __future__ import annotations

import io
import re
import shutil

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from tests.test_app import MAIN, offline  # noqa: F401  (autouse fixture: no API client, temp activity store)

PROBE = "isolation_probe"
SENTINELS = {
    "4.66": r"4\.660*",
    "8.08": r"8\.080*",
    "18581": r"18,?581",
    "341": r"341",
    "0.430": r"0?\.430*",
    "9.5": r"9\.50*",
    "14.2": r"14\.20*",
    "19.8": r"19\.80*",
}
PATTERNS = {k: re.compile(r"(?<![\d.,])" + v + r"(?![\d])") for k, v in SENTINELS.items()}
SITE_PAGES = ("sites", "data", "models", "ask", "knowledge")


@pytest.fixture
def empty_site():
    """A registered site with metadata and nothing else: no models, no reports, no figures, no predictions."""
    from src.registry import register_site, site_dir
    d = site_dir(PROBE)
    assert not d.exists(), f"{d} already exists; refusing to overwrite it"
    register_site(PROBE, {"name": "Isolation probe", "latitude": 12.97, "longitude": 77.59, "tilt": 13.0,
                          "azimuth": 180.0, "rated_capacity_w": 3000.0})
    yield PROBE
    shutil.rmtree(d, ignore_errors=True)


def _arrow_frames(proto) -> list[pd.DataFrame]:
    """Dataframes carried as Arrow bytes inside a proto (st.dataframe, vega-lite datasets)."""
    import pyarrow as pa
    out = []

    def walk(msg):
        for field, value in msg.ListFields():
            if field.type == field.TYPE_MESSAGE:
                for v in ([value] if hasattr(value, "ListFields") else value):
                    if hasattr(v, "ListFields"):     # map fields yield keys, not messages
                        walk(v)
            elif field.type == field.TYPE_BYTES and value:
                try:
                    out.append(pa.ipc.open_stream(io.BytesIO(value)).read_all().to_pandas())
                except Exception:  # noqa: BLE001  (not an Arrow stream)
                    pass
    walk(proto)
    return out


def _cells(df: pd.DataFrame) -> list[str]:
    """Every cell as the page could display it: floats in each rounding the UI uses."""
    out = [str(c) for c in df.columns]
    for v in df.to_numpy().ravel():
        if isinstance(v, float) and v == v:
            out += [f"{v:.1f}", f"{v:.2f}", f"{v:.3f}", f"{v:,.0f}", f"{v:.0f}"]
        else:
            out.append(str(v))
    return out


def _rendered_proto(proto) -> str:
    # Streamlit's random download UUID can contain a site's day count by chance.
    # Remove only this metadata field. Keep labels, charts and table cells intact.
    return re.sub(r'(?m)^[ \t]*deferred_file_id: "[a-f0-9]{32}"[ \t]*$', "", str(proto))


def test_random_download_id_cannot_mask_real_day_count():
    token = 'deferred_file_id: "a9593a341f07430b940fddb0b328b3d3"'
    assert not sentinels_in(_rendered_proto(token))
    assert "341" in sentinels_in(_rendered_proto(token + '\nlabel: "341 days"'))
    assert "341" in sentinels_in(_rendered_proto('deferred_file_id: "341"'))


def page_text(at: AppTest) -> str:
    """Everything rendered on the page (main and sidebar), as text."""
    parts = []

    def walk(node):
        proto = getattr(node, "proto", None)
        if proto is not None:
            parts.append(_rendered_proto(proto))
            for df in _arrow_frames(proto):
                parts.extend(_cells(df))
        for child in getattr(node, "children", {}).values():
            walk(child)
    walk(at._tree)
    return "\n".join(parts)


def sentinels_in(text: str) -> dict[str, list[str]]:
    hits = {}
    for name, rx in PATTERNS.items():
        found = [text[max(0, m.start() - 60): m.end() + 40].replace("\n", " ") for m in rx.finditer(text)]
        if found:
            hits[name] = found[:3]
    return hits


def _open_as(site: str, page: str, at: AppTest | None = None) -> AppTest:
    if at is None:
        at = AppTest.from_file(MAIN, default_timeout=240)
        at.session_state["site_id"] = site
        at.run()
    else:
        at.session_state["site_id"] = site
    if page != "ask":
        at.switch_page(f"app_pages/{page}.py")
    at.run()
    assert not at.exception, (page, [e.value for e in at.exception])
    return at


@pytest.mark.parametrize("page", SITE_PAGES)
def test_a_site_without_artifacts_shows_no_number_of_another_site(empty_site, page):
    at = _open_as(empty_site, page)
    hits = sentinels_in(page_text(at))
    assert not hits, f"{page}: another site's numbers on a site with no artifacts: {hits}"


def test_switching_away_from_hit_2010_leaves_nothing_behind(empty_site):
    """Use hit_2010 first (its dataset on Data, a performance-model check on Models), then select the empty site:
    the earlier site's dataset and results must not survive the switch in session state or in a cache."""
    from src.config import CFG
    from src.ingest import load_raw
    at = _open_as(CFG.FROZEN_EVALUATION_SITE_ID, "data")
    at.file_uploader[0].set_value(("HIT.csv", load_raw().to_csv(index=False).encode(), "text/csv")).run()
    assert "18,581" in page_text(at), "precondition: an 18,581-row dataset is on the page before the switch"
    at = _open_as(CFG.FROZEN_EVALUATION_SITE_ID, "models", at)
    submit = [b for b in at.button if str(b.label).startswith("Predict")]
    if submit:
        submit[0].click().run()
    for page in ("data", "models", "sites"):
        at = _open_as(empty_site, page, at)
        hits = sentinels_in(page_text(at))
        assert not hits, f"{page} after switching from {CFG.FROZEN_EVALUATION_SITE_ID}: {hits}"


def test_performance_model_and_forecast_never_share_a_page():
    """Models is the PV performance model, Sites the PV power forecast. Neither page carries the other's metrics:
    the performance model's test MAE beside a forecast is read as the forecast's accuracy."""
    import json

    from src.registry import site_dir
    perf = json.loads((site_dir("hit_2010") / "conditional_env_time.json").read_text(encoding="utf-8"))
    perf_mae = f"{perf['test_metrics']['mae']:.2f}"
    fc = json.loads((site_dir("hit_2010") / "forecast_h30_solar.json").read_text(encoding="utf-8")) \
        if (site_dir("hit_2010") / "forecast_h30_solar.json").exists() else None
    models = page_text(_open_as("hit_2010", "models"))
    at = _open_as("hit_2010", "sites")
    sites = page_text(at)
    at.session_state["site_section_hit_2010"] = "Archive"
    at.session_state["site_archive_hit_2010"] = "Forecast skill"
    at.run()
    assert not at.exception
    sites += page_text(at)
    assert perf_mae in models, "precondition: the performance model's test MAE is on Models"
    assert perf_mae not in sites, f"performance-model MAE {perf_mae} on Sites"
    for marker in ("Task B", "skill vs reference", "min ahead", "Forecast skill"):
        assert marker not in models, f"forecast content on Models: {marker}"
    assert "Forecast skill against the best simple baseline" in sites
    assert "Performance model:" not in sites
    if fc:
        mae = f"{fc['test_metrics']['mae']:.2f}"
        # a whole number, not a substring of another (28.67 in a chart's data is not the forecast MAE 8.67)
        assert not re.search(rf"(?<![\d.]){re.escape(mae)}(?!\d)", models), f"forecast MAE {mae} on Models"
