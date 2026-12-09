"""Fixes for the failures the first contact with the 2026-12 held-out PVDAQ systems found (now development files).
Each test is synthetic: it pins the mechanism, never a number from a real file."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.config import CFG


# --------------------------------------------------------------------------- a. sub-minute timestamps
@pytest.mark.parametrize("seconds", [1, 5, 10, 30])
def test_sub_minute_step_is_read_in_seconds_never_nan(seconds):
    from src.ingestion.metadata import resolution
    t = pd.Series(pd.date_range("2016-03-01", periods=2000, freq=f"{seconds}s"))
    r = resolution(t)
    assert r["minutes"] is not None and math.isfinite(r["minutes"])
    assert abs(r["minutes"] * 60 - seconds) < 1e-6
    assert r["kind"] == f"{seconds} s" and r["share"] == 1.0


def test_sub_minute_step_with_jitter_and_gaps_is_finite():
    from src.ingestion.metadata import resolution
    rng = np.random.default_rng(0)
    steps = np.where(rng.random(5000) < 0.1, 7.0, 5.0) + rng.normal(0, 0.2, 5000)     # 5 s, some 7 s, jitter
    t = pd.Series(pd.Timestamp("2016-03-01") + pd.to_timedelta(np.cumsum(steps), unit="s"))
    r = resolution(t)
    assert math.isfinite(r["minutes"]) and abs(r["minutes"] * 60 - 5) < 1e-6


@pytest.mark.parametrize("steps_s", [[300, 300.6, 301.2, 299.4] * 50, [60, 61, 59, 3600] * 30, [0.5, 0.5, 2.0] * 40])
def test_resolution_is_never_nan(steps_s):
    from src.ingestion.metadata import resolution
    t = pd.Series(pd.Timestamp("2016-03-01") + pd.to_timedelta(np.cumsum(steps_s), unit="s"))
    r = resolution(t)
    assert r["minutes"] is not None and math.isfinite(r["minutes"])


def test_minute_scale_steps_keep_their_reading():
    from src.ingestion.metadata import resolution
    jitter = pd.to_timedelta(np.tile([0, 1, 2], 400), unit="s")                       # 5.00 / 5.02 / 5.03 min
    t = pd.Series(pd.date_range("2016-03-01", periods=1200, freq="5min") + jitter)
    r = resolution(t)
    assert r["minutes"] == 5.0 and r["kind"] == "5 min"


def _record(seconds: int, rows: int) -> pd.DataFrame:
    t = pd.date_range("2016-03-01 06:00", periods=rows, freq=f"{seconds}s")
    return pd.DataFrame({"timestamp": t, "power": np.linspace(0, 1000, rows), "irradiance": np.linspace(0, 900, rows)})


def test_short_sub_minute_record_is_averaged_to_one_minute_and_says_so():
    from src.ingestion.graph import block_average
    can = _record(5, 1200)                                    # 100 min of 5-s rows: below LARGE_RECORD_ROWS
    assert len(can) < CFG.LARGE_RECORD_ROWS
    out, rec = block_average(can, 5 / 60)
    assert rec is not None and rec["to_minutes"] == CFG.SUBMINUTE_BLOCK_MINUTES == 1
    assert len(out) == 100 and "sub-minute sampling (5 s)" in rec["why"]
    assert out["power"].iloc[0] == pytest.approx(can["power"].iloc[:12].mean())


def test_large_sub_minute_record_is_averaged_to_the_training_block():
    from src.ingestion.graph import block_average
    can = _record(5, CFG.LARGE_RECORD_ROWS + 1200)
    out, rec = block_average(can, 5 / 60)
    assert rec["to_minutes"] == CFG.TRAIN_BLOCK_MINUTES


def test_minute_records_below_the_row_limit_are_untouched():
    from src.ingestion.graph import block_average
    can = _record(60, 1000)
    out, rec = block_average(can, 1.0)
    assert rec is None and out is can

