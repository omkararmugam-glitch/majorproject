"""Fixes from the blind test of the Data/Sites system. Every series here is GENERATED: no date, row count or value of
the blind-test file is used, so each test checks the general rule, not that one file."""
from __future__ import annotations

from datetime import UTC

import numpy as np
import pandas as pd
import pytest

from src.config import CFG
from src.schema import IRRADIANCE
from tests.test_any_dataset_fixes import _sunny


# ---------------------------------------------------------------- 1. clock-shift span: found to the row
def _shifted(n_days: int, start_day: int, *, messy: bool, step_min: int = 15, total: int = 130, seed: int = 0):
    """A local-clock plant whose logger ran exactly one hour ahead on days ``start_day`` .. +``n_days`` (none if
    ``n_days`` is 0). ``messy``: rows missing (scattered and a block the night before the run starts) and exact double
    writes (scattered, plus one on the first and last row of the run). Returns (frame, recorded times, true span)."""
    rng = np.random.default_rng(seed)
    df = _sunny("2012-03-01", total, lon=-105.1, clock_offset_h=-7.0, step_min=step_min, afternoon_cloud=0.3,
                seed=seed)
    t0 = df[CFG.TIME_COL]
    d0 = t0.dt.normalize().min()
    span = (t0 >= d0 + pd.Timedelta(days=start_day)) & (t0 < d0 + pd.Timedelta(days=start_day + n_days))
    df = df.assign(span=span, t_rec=t0.where(~span, t0 + pd.Timedelta(hours=1)))
    if messy:
        block = (t0 >= d0 + pd.Timedelta(days=start_day, hours=-3)) & (t0 < d0 + pd.Timedelta(days=start_day, hours=-1))
        drop = block | pd.Series(rng.random(len(df)) < 0.003, index=df.index)
        df = df.loc[~drop]
        twice = rng.random(len(df)) < 0.003
        if n_days:
            idx = np.flatnonzero(df["span"].to_numpy())
            twice[[idx[0], idx[-1]]] = True
        df = df.loc[np.repeat(df.index.to_numpy(), np.where(twice, 2, 1))]      # copies sit next to their row
    return df.reset_index(drop=True)


def _repair(df):
    from src.cleaning import repair as R
    led = R.Ledger(())
    out, quarantined = R.daylight_saving(df, df["t_rec"], df[IRRADIANCE], led, "time")
    rec = next(r for r in led.records if r.defect == R.DST)
    return out, quarantined, rec


CASES = [(n, s, messy) for n in (1, 3, 9, 30) for s in (35, 60, 90) for messy in (False, True)]


@pytest.mark.parametrize("n_days,start_day,messy", CASES)
def test_the_repaired_span_is_the_true_span(n_days, start_day, messy):
    df = _shifted(n_days, start_day, messy=messy, seed=n_days * 100 + start_day)
    out, quarantined, rec = _repair(df)
    moved = out != df["t_rec"]
    assert rec.outcome == "repaired", rec.detail
    assert not quarantined.any()
    wrong = int((moved != df["span"]).sum())
    assert wrong == 0, (wrong, int(df["span"].sum()), int(moved.sum()), rec.detail)
    assert (out[moved] == df.loc[moved, CFG.TIME_COL]).all()                    # back by exactly one hour
    # the days named are inside the true span
    true_days = set(df.loc[df["span"], CFG.TIME_COL].dt.normalize().dt.date.astype(str))
    assert set(rec.days) <= true_days


@pytest.mark.parametrize("step_min", (5, 60))
def test_the_span_is_exact_at_other_sampling_steps(step_min):
    df = _shifted(9, 50, messy=False, step_min=step_min, seed=step_min)
    out, _, rec = _repair(df)
    assert rec.outcome == "repaired"
    assert ((out != df["t_rec"]) == df["span"]).all(), rec.detail


@pytest.mark.parametrize("messy,seed", [(False, 1), (True, 2), (True, 3)])
def test_no_shift_means_no_repair(messy, seed):
    df = _shifted(0, 50, messy=messy, seed=seed)
    out, quarantined, rec = _repair(df)
    assert rec.outcome == "none found", rec.detail
    assert (out == df["t_rec"]).all() and not quarantined.any()


@pytest.mark.parametrize("n_days,start_day", [(1, 40), (9, 50), (30, 60)])
def test_rows_out_of_time_order_are_read_in_time_order(n_days, start_day):
    """Rows shuffled: the logger's order no longer shows where the clock jumped, so the boundaries are read off the
    time-sorted rows: the missing hour at the start (exact) and the hour the clock repeated at the end. Which copy of a
    repeated time was ahead cannot be told, so those rows (one hour's samples) stay unshifted; nothing else is missed
    and nothing outside the span moves."""
    df = _shifted(n_days, start_day, messy=False, seed=7).sample(frac=1.0, random_state=0).reset_index(drop=True)
    out, _, rec = _repair(df)
    moved = out != df["t_rec"]
    assert rec.outcome == "repaired", rec.detail
    assert not (moved & ~df["span"]).any()                                       # never wider than the truth
    missed = df["span"] & ~moved
    assert missed.sum() <= 60 // 15                                              # one repeated hour's samples
    assert (df.loc[missed, "t_rec"] >= df.loc[df["span"], "t_rec"].max() - pd.Timedelta(hours=1)).all()


@pytest.mark.parametrize("ordered", [True, False])
def test_a_shift_that_ends_inside_a_data_gap_ends_at_the_gap(ordered):
    """The logger stops part-way through the last shifted day and resumes on time a day later: the clock went back
    while it was off, so no row shows the step. The one gap of an hour or more between the last day ahead and the
    next day on time is the end; the shifted day's rows before it are ahead too (the clock cannot change between
    contiguous rows without a step), though that day is too short to be tested on its own."""
    df = _shifted(9, 50, messy=False, seed=21)
    t0 = df[CFG.TIME_COL]
    d0 = t0.dt.normalize().min()
    off = (t0 >= d0 + pd.Timedelta(days=58, hours=15)) & (t0 < d0 + pd.Timedelta(days=60, hours=11))
    df = df.loc[~off].reset_index(drop=True)
    if not ordered:
        df = df.sample(frac=1.0, random_state=1).reset_index(drop=True)
    out, _, rec = _repair(df)
    moved = out != df["t_rec"]
    assert rec.outcome == "repaired", rec.detail
    assert int((moved != df["span"]).sum()) == 0, rec.detail
    assert df.loc[df["span"], CFG.TIME_COL].dt.normalize().nunique() == 9


def test_more_than_one_gap_where_the_clock_could_have_gone_back_falls_back_to_whole_days():
    """Two gaps of over an hour after the last day ahead: either could hide the step, so neither is taken."""
    df = _shifted(9, 50, messy=False, seed=22)
    t0 = df[CFG.TIME_COL]
    d0 = t0.dt.normalize().min()
    off = (((t0 >= d0 + pd.Timedelta(days=58, hours=15)) & (t0 < d0 + pd.Timedelta(days=58, hours=18)))
           | ((t0 >= d0 + pd.Timedelta(days=58, hours=20)) & (t0 < d0 + pd.Timedelta(days=60, hours=11))))
    df = df.loc[~off].reset_index(drop=True)
    out, _, rec = _repair(df)
    moved = out != df["t_rec"]
    assert rec.outcome == "repaired", rec.detail
    assert not (moved & ~df["span"]).any()
    assert not moved[df[CFG.TIME_COL].dt.normalize() == d0 + pd.Timedelta(days=58)].any()


def test_a_row_level_edge_that_worsens_the_noon_fit_is_narrowed():
    """The solar-geometry check on each side of the boundary. An on-time day that was not classified (here: declared
    so) holds the only jump-shaped step in the window, a daytime data gap of over an hour. Taking it as the edge would
    shift that day's on-time afternoon back an hour and move its solar noon AWAY from the clock's level, so the edge
    falls back to the whole ahead days."""
    from src.cleaning import repair as R
    df = _shifted(0, 0, messy=False, seed=11)                    # every day on time
    t0 = df[CFG.TIME_COL]
    d0 = t0.dt.normalize().min()
    gap = (t0 >= d0 + pd.Timedelta(days=50, hours=9)) & (t0 < d0 + pd.Timedelta(days=50, hours=10, minutes=30))
    df = df.loc[~gap].reset_index(drop=True)
    t, g = df["t_rec"], df[IRRADIANCE]
    c = R.solar_noon_detrended(R.daily_midpoint(t, g))
    sig = R.robust_sigma(np.diff(c.to_numpy())) / np.sqrt(2)
    _, base = R._ahead_days(c, R._z_two_sided() * float(np.hypot(sig, CFG.CLOCK_SYSTEMATIC_H)))
    day50 = d0 + pd.Timedelta(days=50)
    c = c.drop(day50, errors="ignore")                            # day 50 not classified (the gap makes it incomplete)
    ahead = pd.Series(((c.index > day50) & (c.index <= day50 + pd.Timedelta(days=5))).astype(float), index=c.index)
    rows, _, narrowed = R._ahead_rows(t, g, c, ahead, base)
    assert narrowed == 1
    assert not (rows & (t.dt.normalize() == day50)).any(), "the on-time day must not be shifted"
    assert rows[(t.dt.normalize() > day50) & (t.dt.normalize() <= day50 + pd.Timedelta(days=5))].all()


# ---------------------------------------------------------------- 2. duplicates: the repair cannot create collisions
def test_shift_and_dedup_leave_exactly_the_injected_duplicates():
    from src.ingestion import graph as G
    from tests.fixtures.synthetic import SITE_A, generate
    a = generate(SITE_A)
    d = a["Timestamp"].dt.normalize()
    s = d.between(d.min() + pd.Timedelta(days=60), d.min() + pd.Timedelta(days=68))
    a.loc[s, "Timestamp"] += pd.Timedelta(hours=1)
    rng = np.random.default_rng(5)
    span_idx = np.flatnonzero(s.to_numpy())
    twice = np.zeros(len(a), bool)
    twice[rng.choice(len(a), 26, replace=False)] = True
    twice[[span_idx[0], span_idx[-1], span_idx[0] - 1, span_idx[-1] + 1]] = True      # at both boundaries
    n_injected = int(twice.sum())
    x = a.loc[np.repeat(a.index.to_numpy(), np.where(twice, 2, 1))].reset_index(drop=True)
    st = G.run(x, "SYNTHETIC_dup_shift")
    dup = {r["defect"]: r for r in st["result"]["defects"]}["Duplicate timestamps"]
    assert dup["count"] == n_injected, dup
    assert f"{n_injected} agreed exactly, 0 disagreed" in dup["detail"]
    rep = next(r for r in st["result"]["repairs"] if r["defect"] == "Daylight-saving discontinuity")
    assert rep["outcome"] == "repaired"
    fixed = st["fixed"]["Timestamp"]
    assert fixed.is_monotonic_increasing and not fixed.duplicated().any()


# ---------------------------------------------------------------- 3 + 5. night power and outages: their own rules
def test_night_power_rule_flags_generation_in_the_dark_but_not_small_night_readings():
    from src import physics as PH
    from src import qc as Q
    cap = 5000.0
    tol = PH.NIGHT_POWER_TOLERANCE_FRACTION * cap
    p = pd.Series([-8.0, 0.0, 0.2 * tol, 0.9 * tol, 3 * tol, 0.3 * cap, 0.3 * cap])
    elev = np.array([-30, -30, -30, -30, -30, -30, PH.NIGHT_SUN_ELEVATION_DEG + 1.0])  # last: twilight, not night
    g = pd.Series(0.0, index=p.index)
    checks = {c.rule: c for c in Q.night_and_outage_checks(p, g, cap, 90.0 - elev)}
    night = checks[Q.NIGHT_POWER]
    assert night.state == Q.RAN and night.action == Q.QUARANTINE
    assert night.mask.tolist() == [False, False, False, False, True, True, False]
    # without a location there is no solar elevation: the rule says it could not run, it never passes silently
    skipped = {c.rule: c for c in Q.night_and_outage_checks(p, g, cap, None)}[Q.NIGHT_POWER]
    assert skipped.state == Q.COULD_NOT_RUN and "location" in skipped.reason


def test_outage_rule_flags_near_zero_power_at_high_irradiance_only():
    from src import physics as PH
    from src import qc as Q
    from src.cleaning.record import R_OUTAGE
    assert Q.OUTAGE == R_OUTAGE                     # one vocabulary entry, read by the ratio rule
    cap = 5000.0
    g = pd.Series([800.0, 800.0, 800.0, PH.OUTAGE_MIN_IRRADIANCE_W - 1, 600.0])
    p = pd.Series([0.0, 0.02 * cap, 0.75 * cap, 0.0, np.nan])
    c = {c.rule: c for c in Q.night_and_outage_checks(p, g, cap, None)}[Q.OUTAGE]
    assert c.state == Q.RAN and c.mask.tolist() == [True, True, False, False, False]
    assert c.n_evaluated == 3                       # low irradiance and missing power are not judged


@pytest.fixture(scope="module")
def injected():
    """Synthetic site A with an outage, a stuck irradiance window, power at night and a weather-only tail."""
    from src.ingestion import graph as G
    from tests.fixtures.synthetic import SITE_A, generate
    a = generate(SITE_A)
    t = a["Timestamp"]
    d0 = t.dt.normalize().min()

    def window(day, h0, h1):
        return (t >= d0 + pd.Timedelta(days=day, hours=h0)) & (t < d0 + pd.Timedelta(days=day, hours=h1))
    outage, stuck, night = window(30, 10, 13), window(40, 9, 13), window(50, 1, 3)
    a.loc[outage, "P_dc_W"] = 0.0
    a.loc[stuck, "POA_Wm2"] = float(a.loc[stuck, "POA_Wm2"].iloc[0])
    a.loc[night, "P_dc_W"] = 0.3 * SITE_A.capacity_w
    tail = t >= t.max().normalize() - pd.Timedelta(days=1)
    a.loc[tail, "P_dc_W"] = np.nan
    st = G.run(a, "SYNTHETIC_injected")
    return st, {"outage": outage, "stuck": stuck, "night": night, "tail": tail}, a


def _flags_at(st, a, mask):
    clean = st["clean"].set_index(CFG.TIME_COL)
    return clean.loc[clean.index.isin(a.loc[mask, "Timestamp"])]


def test_outage_rows_carry_their_own_reason_and_not_ratio_low(injected):
    st, m, a = injected
    rows = _flags_at(st, a, m["outage"])
    assert len(rows) and rows["quality_flag"].str.contains("outage").all()
    assert not rows["quality_flag"].str.contains("ratio_low").any()
    assert not rows["is_trainable"].any()
    assert st["result"]["rows"]["flagged"]["outage"] >= len(rows)


def test_night_power_rows_are_flagged_and_excluded(injected):
    st, m, a = injected
    rows = _flags_at(st, a, m["night"])
    assert len(rows) and rows["quality_flag"].str.contains("night_power").all() and not rows["is_trainable"].any()


def test_every_stuck_irradiance_row_detected_is_excluded(injected):
    """Detection and exclusion are one mask: no row the stale-value check detects stays in training."""
    st, m, _ = injected
    chk = next(c for c in st["checks"] if c.name == "irradiance: stale values")
    assert chk.action == "quarantine" and chk.n_flagged >= m["stuck"].sum() - 6
    detected = chk.mask.reindex(st["clean"].index).fillna(False).astype(bool)
    assert not st["clean"].loc[detected, "is_trainable"].any()
    assert st["clean"].loc[detected, "quality_flag"].str.contains("stuck_sensor:irradiance").all()


def test_trailing_weather_only_rows_are_set_aside_and_the_user_is_told(injected):
    from src.cleaning.intake import trailing_weather_message
    st, m, a = injected
    n = int(m["tail"].sum())
    assert st["result"]["trailing_weather_rows"] == n
    msg = trailing_weather_message(n)
    assert msg.startswith(f"{n:,} rows with weather but no power at the end were set aside")
    assert "Replay or Live" in msg
    assert not st["clean"][CFG.TIME_COL].isin(a.loc[m["tail"], "Timestamp"]).any()   # never predicted, never trained


# ---------------------------------------------------------------- 6. report / UX
def test_monthly_efficiency_figure_draws_for_a_file_without_january_or_july(tmp_path, monkeypatch):
    from src import eda
    monkeypatch.setattr(eda, "OUT", tmp_path)
    t = pd.date_range("2025-08-03", "2025-11-20", freq="1h")
    g = pd.Series(np.clip(np.sin(np.pi * (t.hour - 6) / 12), 0, None) * 800, index=range(len(t)))
    df = pd.DataFrame({CFG.TIME_COL: t, "irradiance": g, CFG.TARGET: g * 4.0, "module_temp": 30.0,
                       "is_trainable": g > 50})
    assert eda.plot_monthly_efficiency(df).exists()


def test_a_low_physics_score_is_not_called_verified():
    from src.config import CFG as C
    from src.ingestion import mapping_check as MC
    from src.schema import ColumnMapping
    df = pd.DataFrame({"time": pd.date_range("2025-01-01", periods=3, freq="h"), "P": [1.0, 2.0, 3.0]})
    m = ColumnMapping(columns={"timestamp": "time"})
    v = {"fields": {"power": {"chosen": "P", "scores": [{"column": "P", "score": 0.03, "tests": {}}], "tie": False,
                              "tied": [], "source": "named", "why": "only candidate; physics score 0.03"}},
         "margin": C.MAPPING_TIE_MARGIN, "min_score": C.MAPPING_MIN_SCORE, "location_in_file": None}
    MC.apply(df, m, v)
    why = m.choices["power"]["why"]
    assert not why.startswith("verified by physics") and why.startswith("WARNING")
    assert "0.03" in why and m.choices["power"]["warning"] is True


def test_a_stated_altitude_column_is_read_with_its_provenance():
    from src.ingestion.identity import stated_altitude_field
    raw = pd.DataFrame({"Timestamp": ["2025-01-01 00:00", "2025-01-01 00:15"], "Altitude (m)": [431.0, 431.0],
                        "Solar Elevation": [-10.0, -9.0]})
    f = stated_altitude_field(raw)
    assert f == {"value": 431.0, "source": "read", "method": f.get("method")} and "Altitude (m)" in f["method"]
    from reports.context import PROV_LABEL
    assert PROV_LABEL[f["source"]] == "read from file"
    assert stated_altitude_field(raw.drop(columns=["Altitude (m)"])) is None      # a sun angle is not an altitude


def test_the_report_header_shows_the_stored_dataset_sha256():
    from datetime import datetime

    from reports.context import header
    h = header("sites", "s", "r", {"dataset_sha256": "ab" * 32}, {}, datetime.now(UTC))
    assert h["dataset_sha256"] == "ab" * 32
