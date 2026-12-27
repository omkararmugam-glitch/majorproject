"""Forecast page, more physics, and show-the-working figures.

A  the schedule: replay rows with four statuses; no number out of domain; an empty interval and the ESS for A7; the
   footer's realised coverage; a what-if that is hypothetical and never archived; the page split with Sites.
B  clear-sky detection, the single-diode fit from the record's own I-V columns, its fallbacks, the IAM effect.
C  every figure explains a derived number; a number the system did not derive gets none.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import CFG

ROOT = Path(__file__).resolve().parents[1]
SITE = "hit_2010"
DAY = pd.Timestamp("2010-06-01")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    import src.llm as L
    from app.components import agent as A
    monkeypatch.setattr(L, "_client", lambda: (_ for _ in ()).throw(AssertionError("no API client in tests")))
    monkeypatch.setattr(A, "quota", lambda: {"left": 300, "limit": 450, "day": "x", "key": False, "enough": True})


# =========================================================================== A. the schedule
def test_replay_rows_carry_actual_residual_and_a_status_judged_at_alpha():
    from app.components import schedule as S
    df = S.build(SITE, DAY, DAY + pd.Timedelta(days=1))
    assert len(df) and set(df["status"]) <= set(S.STATUS)
    judged = df[df["status"].isin(["inside", "outside"])]
    assert judged["actual"].notna().all() and np.allclose(judged["residual"], judged["actual"] - judged["predicted"])
    inside = (judged["actual"] >= judged["low"]) & (judged["actual"] <= judged["high"])
    assert ((judged["status"] == "inside") == inside).all()
    assert "coverage" in S.footer(df) and "against nominal 90 %" in S.footer(df)


def test_an_out_of_domain_row_has_no_number_at_all():
    from app.components import schedule as S
    df = S.build(SITE, DAY, DAY + pd.Timedelta(days=1), cloud=0.9)           # every input below the domain
    assert (df["status"] == "no prediction").all()
    assert df["predicted"].isna().all() and df["low"].isna().all()           # not greyed: absent
    rows = S.replay_rows(df)
    assert all(r["cells"]["pred"]["text"] == "" and "gt_below" in r["cells"]["pred"]["tip"] for r in rows)
    assert "hypothetical: never archived" in S.footer(df)


def test_a7_rows_show_the_point_value_an_empty_interval_and_the_ess_on_hover(monkeypatch):
    from app.components import schedule as S
    model, meta = S._model(SITE)
    meta = {**meta, "conformal": {**meta["conformal"], "calibration_rows_by_regime": {"100-300": 3, "300-600": 500,
                                                                                       "600-900": 500, "900+": 500}}}
    monkeypatch.setattr(S, "_model", lambda sid: (model, meta))
    df = S.build(SITE, DAY, DAY + pd.Timedelta(days=1))
    a7 = df[df["gt_regime"] == "100-300"]
    assert len(a7) and (a7["status"] == "no interval").all()
    assert a7["predicted"].notna().all() and a7["low"].isna().all()
    row = S.replay_rows(a7)[0]["cells"]
    assert row["int"]["text"] == "" and "effective calibration sample 3 (needs 9)" in row["int"]["tip"]
    assert row["pred"]["text"] != ""


def test_the_what_if_is_never_written_to_the_archive(tmp_path, monkeypatch):
    import sqlite3
    from app.components import schedule as S
    db = tmp_path / "a.db"
    monkeypatch.setenv("SOLAR_ACTIVITY_DB", str(db))
    S.build(SITE, DAY, DAY + pd.Timedelta(days=1), cloud=0.3, dtemp=5.0)
    if db.exists():
        con = sqlite3.connect(db)
        assert all(con.execute(f"select count(*) from {t}").fetchone()[0] == 0
                   for t in ("predictions", "forecasts"))


def test_peak_window_comes_from_the_sites_own_irradiance():
    from app.components import schedule as S
    from src import expectation as E
    hours = S.peak_hours(SITE, str(E.model_version(SITE)))
    assert hours and min(hours) >= 9 and max(hours) <= 15 and hours == sorted(hours)


def test_forecast_never_draws_a_chart_findings_or_summary_and_sites_has_no_schedule():
    fc = (ROOT / "app" / "app_pages" / "forecast.py").read_text(encoding="utf-8")
    sc = (ROOT / "app" / "components" / "schedule.py").read_text(encoding="utf-8")
    for banned in ("altair_chart", "line_chart", "findings_list", "summarize(", "working."):
        assert banned not in fc and banned not in sc, banned
    sites = (ROOT / "app" / "app_pages" / "sites.py").read_text(encoding="utf-8")
    assert "schedule.table" not in sites and "forecast_schedule" not in sites
    main = (ROOT / "app" / "main.py").read_text(encoding="utf-8")
    import re
    titles = re.findall(r'st.Page\(.*?title="([^"]+)"', main)
    assert titles[:6] == ["Overview", "My Sites", "Data Hub", "Forecast", "AI Copilot", "Reports"]
    assert titles[6:10] == ["Ask", "Models", "Knowledge base", "Evaluation"]


def test_forecast_without_a_site_points_to_sites_and_never_defaults():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "main.py"), default_timeout=240).run()
    at.switch_page("app_pages/forecast.py").run()
    assert not at.exception
    body = "\n".join(h.proto.body for h in at.get("html"))
    assert "No site chosen" in body and "there is no default site" in body


def test_forecast_page_renders_the_replay_header_with_alpha_once_and_the_zone():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "main.py"), default_timeout=240)
    at.session_state["site_id"] = SITE
    at.run()
    at.switch_page("app_pages/forecast.py").run()
    at.session_state[f"fc_mode@{SITE}"] = "Replay"
    at.run()
    assert not at.exception and not at.session_state["_ui_failures"]
    body = "\n".join(h.proto.body for h in at.get("html"))
    assert "REPLAY" in body and "UTC+05:30" in body and body.count("α = 0.1") == 1
    assert any("realised coverage" in c.value for c in at.caption)


def test_live_mode_has_no_outcome_columns_and_no_expected_error():
    src = (ROOT / "app" / "components" / "schedule.py").read_text(encoding="utf-8")
    live = src[src.index("def live("):]
    for banned in ('{"key": "act"', '{"key": "res"', '{"key": "status"', "expected_mae", '{"key": "int"'):
        assert banned not in live, banned                               # columns, not the row's CSS class


def test_the_interval_is_labelled_conformal_not_quantiles():
    from app.components import schedule as S
    labels = [c["label"] for c in S.replay_columns(0.1, False)]
    assert "90 % interval (conformal)" in labels and not any("P10" in x or "P90" in x for x in labels)


# =========================================================================== B. more physics
def test_iv_columns_are_found_by_name_and_all_four_are_required():
    from src.physics_extended import iv_columns
    df = pd.DataFrame(columns=["Isc", "Voc", "Ipmax", "Vpmax", "power"])
    assert iv_columns(df) == {"isc": "Isc", "voc": "Voc", "imp": "Ipmax", "vmp": "Vpmax"}
    assert iv_columns(pd.DataFrame(columns=["I_sc_A", "V_oc_V", "I_mp_A", "V_mp_V"]))["vmp"] == "V_mp_V"
    assert iv_columns(pd.DataFrame(columns=["Isc", "Voc", "power"])) == {}


def test_without_iv_columns_or_geometry_the_physics_model_falls_to_pvwatts_and_says_why():
    from src.physics_extended import fit_single_diode
    rec = pd.DataFrame({CFG.TIME_COL: pd.date_range("2021-01-01", periods=5, freq="h"), "irradiance": 800.0,
                        "module_temp": 40.0, "power": 100.0, "is_trainable": True})
    out = fit_single_diode("x", rec, pd.Series([True] * 5, dtype="boolean"), np.ones(5, bool))
    assert out["in_force"] == "pvwatts" and "no I-V" in out["reason"]
    rec2 = rec.assign(Isc=1.0, Voc=40.0, Ipmax=0.9, Vpmax=33.0)
    out = fit_single_diode("x", rec2, pd.Series([pd.NA] * 5, dtype="boolean"), np.ones(5, bool),
                           clear_reason="no geometry")
    assert out["in_force"] == "pvwatts" and "no geometry" in out["reason"]


@pytest.fixture(scope="module")
def physics_hit():
    from src.physics_extended import run
    return run(SITE, write=False)


def test_the_single_diode_fit_converges_from_the_records_own_iv_columns(physics_hit):
    s = physics_hit["single_diode"]
    assert s["in_force"] == "single_diode" and s["fit_rows"] >= 30
    p = s["params"]
    assert p["R_s"] > 0 and p["R_sh_ref"] > 0 and 0.8 <= p["ideality"] <= 2.5
    assert all(s["uncertainty"][k]["sd"] is not None for k in ("I_L_ref", "R_s", "R_sh_ref", "a_ref"))
    assert s["bootstrap_converged"] >= 0.8 * s["bootstrap_requested"]
    assert any("non-physical sign" in w for w in s["warnings"])          # alpha_sc is reported, not hidden


def test_every_model_is_scored_on_the_same_rows(physics_hit):
    rows = {r["n"] for r in physics_hit["comparison"]}
    assert rows == {physics_hit["comparison_rows"]}
    names = [r["model"] for r in physics_hit["comparison"]]
    assert any(n.startswith("trained") for n in names) and any(n.startswith("single-diode") for n in names) \
        and any(n.startswith("PVWatts") for n in names)
    pv = next(r for r in physics_hit["comparison"] if "the site's chain" in r["model"])
    assert pv["mae"] == pytest.approx(8.0839, abs=1e-3)                  # the site's own chain, reproduced exactly


def test_the_iam_is_named_and_its_effect_reported_with_and_without(physics_hit):
    i = physics_hit["iam"]
    assert i["model"] == "pvlib.iam.physical" and len(i["results"]) == 4
    assert all(r["mae"] is not None for r in i["results"].values())


def test_clear_sky_detection_is_the_published_method_and_stratifies_coverage(physics_hit):
    c = physics_hit["clear_sky"]
    assert c["available"] and "detect_clearsky" in c["method"] and 0.05 < c["clear_share"] < 0.95
    cov = physics_hit["regime"]["holdout_coverage"]
    assert cov["clear"]["n"] > 0 and cov["not clear"]["n"] > 0


def test_no_new_ml_family_is_added():
    import src.models as M
    names = set(M.model_registry("conditional"))
    assert not names & {"mlp_new", "transformer", "cnn", "lstm", "single_diode", "pvwatts"}
    assert "single_diode" not in (ROOT / "src" / "models.py").read_text(encoding="utf-8")


# =========================================================================== C. show the working
def test_a_stated_capacity_gets_no_figure(monkeypatch):
    from app.components import working as Wk
    from src.ingestion.ladders import Rung
    drawn = []
    monkeypatch.setattr(Wk, "_show", lambda c: drawn.append(c))
    stated = Rung("capacity", "stated in the file", 1, 205.0, None, "column 'cap' (constant)", 10)
    Wk.capacity({"ladders": {"capacity": stated}, "canonical": pd.DataFrame()})
    assert drawn == []


def test_figures_use_semantic_tokens_and_no_red_or_hex():
    import re
    src = (ROOT / "app" / "components" / "working.py").read_text(encoding="utf-8")
    assert not re.search(r"#[0-9A-Fa-f]{6}\b", src) and "state_error" not in src
    assert 'color=t("state_refused")' in src                           # excluded points: slate
    assert "st.caption" not in src and "st.markdown" not in src          # no explanatory sentence under a chart
