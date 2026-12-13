"""Month ahead as a ladder (src.month_ahead): rungs per day, no forecast past what the source serves, climatology from
the archive with its interannual spread measured, sigma combined by root-sum-of-squares with every origin stated,
and the refusals. No network: the weather sources are replaced by known series."""
from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import month_ahead as MA

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 12, 14, 0, 0, tzinfo=UTC)
OFFSET = 5.5
TODAY = date(2026, 12, 14)                                    # 05:30 on the site's clock


class _Lin:
    """A stand-in model: power = 10 x irradiance."""

    def predict(self, x):
        return 10.0 * np.asarray(x["irradiance"], float)


def _em(offset=OFFSET):
    return MA.EnergyModel("s", "ghi", ["irradiance", "wind_speed"], _Lin(), (0.0, None), "1", offset)


def _archive(years, anomaly):
    """A daily archive: 40 kWh a day plus the year's anomaly plus a fixed day-of-year wiggle."""
    idx, vals = [], []
    for y in years:
        d = date(y, 1, 1)
        while d.year == y:
            idx.append(d)
            vals.append(40000.0 + anomaly[y] + 500.0 * math.sin(d.timetuple().tm_yday / 9.0))
            d += timedelta(days=1)
    return pd.Series(vals, index=idx)


ANOM = {y: 3000.0 * math.sin(1.7 * y) for y in range(2000, 2027)}
SKILL = {"window": ("2026-10-09", "2026-12-07"), "against": "the archive", **{k: {"sigma_wh": 1000.0 * k,
                                                                                  "n_days": 50} for k in range(1, 8)}}


@pytest.fixture
def fake(monkeypatch):
    """The ladder's sources replaced: a served horizon ending 16 days ahead, a forecast of 30 kWh a day, a 20-year
    archive, measured skill for leads 1-7 and a 5 % model error."""
    import src.registry as R
    import src.site_state as SS
    import src.targets as T
    calls = {}
    monkeypatch.setattr(R, "site_metadata", lambda sid: {"latitude": 26.9, "longitude": 75.8, "utc_offset_hours": OFFSET})
    monkeypatch.setattr(SS, "has_geographic_coordinates", lambda meta: True)
    last_hour = pd.Timestamp(TODAY + timedelta(days=16)) + pd.Timedelta(hours=23)          # UTC
    monkeypatch.setattr(T, "source_horizon", lambda meta: {"last_hour_utc": str(last_hour),
                                                           "last_date": str(last_hour.date())})
    monkeypatch.setattr(MA, "energy_model", lambda sid, meta: _em())
    years = range(2006, 2026)
    monkeypatch.setattr(MA, "archive_daily", lambda em, meta, yrs: _archive(range(yrs[0], yrs[1] + 1), ANOM))

    def fc(em, meta, first, last, issue):
        calls["forecast_last"] = last
        n = (last - first).days + 1
        return pd.Series([30000.0] * n, index=[first + timedelta(days=i) for i in range(n)])
    monkeypatch.setattr(MA, "forecast_daily", fc)
    monkeypatch.setattr(MA, "skill", lambda em, meta, today: SKILL)
    monkeypatch.setattr(MA, "model_sigma", lambda sid, v: {"rel": 0.05, "n_days": 13, "version": "1",
                                                           "first": "2025-10-01", "last": "2025-11-23"})
    return {"calls": calls, "years": years, "last_hour": last_hour}


def test_each_day_records_its_rung_and_the_crossover_is_the_first_day_past_the_served_horizon(fake):
    r = MA.month("s", 30, now=NOW)
    d = r["days"]
    assert list(d["lead"]) == list(range(1, 31)) and d["rung"].notna().all()
    # served to 16 days ahead 23:00 UTC = 17 days ahead 04:30 on the site: day 16 is the last FULL local day
    assert (d.loc[d["lead"] <= 7, "rung"] == "forecast").all()
    assert (d.loc[(d["lead"] >= 8) & (d["lead"] <= 16), "rung"] == "forecast_late").all()
    assert (d.loc[d["lead"] >= 17, "rung"] == "climatology").all()
    assert r["crossover"]["lead"] == 17 and r["crossover"]["day"] == str(TODAY + timedelta(days=17))
    assert "beyond what the weather source serves" in r["crossover"]["reason"]


def test_forecast_weather_is_never_asked_for_past_the_last_full_day_the_source_serves(fake):
    MA.month("s", 30, now=NOW)
    assert fake["calls"]["forecast_last"] == TODAY + timedelta(days=16)


def test_the_monthly_total_is_its_composition_by_rung(fake):
    r = MA.month("s", 30, now=NOW)
    comp = {c["rung"]: c for c in r["composition"]}
    assert set(comp) == {"forecast", "forecast_late", "climatology"}
    assert comp["forecast"]["days"] == (1, 7) and comp["forecast_late"]["days"] == (8, 16)
    assert comp["climatology"]["days"] == (17, 30)
    assert comp["forecast"]["wh"] == pytest.approx(7 * 30000.0)
    assert sum(c["wh"] for c in r["composition"]) == pytest.approx(r["p50_wh"])


def test_the_interannual_sigma_is_measured_from_the_archive_years(fake):
    r = MA.month("s", 30, now=NOW)
    days = [TODAY + timedelta(days=i) for i in range(17, 31)]
    a = _archive(range(2006, 2026), ANOM)
    totals = []
    for y in range(2006, 2026):
        shifted = [date(y + (d.year - days[0].year), d.month, d.day) for d in days]
        if all(k in a.index for k in shifted):
            totals.append(sum(a[k] for k in shifted))
    comp = next(c for c in r["sigma_components"] if c["name"] == "sigma_interannual")
    assert comp["wh"] == pytest.approx(float(np.std(totals, ddof=1)))
    assert r["n_years"] == len(totals) >= MA.CLIMATOLOGY_MIN_YEARS
    assert "2006" in comp["origin"] and "measured" in comp["origin"]


def test_sigma_is_root_sum_of_squares_of_stated_components_and_p90_p99_follow(fake):
    r = MA.month("s", 30, now=NOW)
    comps = r["sigma_components"]
    names = {c["name"] for c in comps}
    assert names == {"sigma_forecast (measured)", "sigma_forecast (not measured, bounded)", "sigma_interannual",
                     "sigma_model"}
    assert all(c["origin"] and c["days"] for c in comps)
    assert r["sigma_wh"] == pytest.approx(math.sqrt(sum(c["wh"] ** 2 for c in comps)))
    assert r["sigma_wh"] < sum(c["wh"] for c in comps)                 # never the sum of the bounds
    assert r["p90_wh"] == pytest.approx(r["p50_wh"] - 1.2816 * r["sigma_wh"])
    assert r["p99_wh"] == pytest.approx(r["p50_wh"] - 2.3263 * r["sigma_wh"])
    measured = next(c for c in comps if c["name"] == "sigma_forecast (measured)")
    assert measured["wh"] == pytest.approx(math.sqrt(sum((1000.0 * k) ** 2 for k in range(1, 8))))
    model = next(c for c in comps if c["name"] == "sigma_model")
    assert model["wh"] == pytest.approx(0.05 * r["p50_wh"])


def test_the_climatology_band_is_wider_than_a_measured_forecast_day(fake):
    d = MA.month("s", 30, now=NOW)["days"]
    width = d["p90_high_wh"] - d["p10_wh"]
    assert width[d["rung"] == "climatology"].min() > width[d["lead"] == 1].iloc[0]


def test_without_measured_skill_days_1_to_7_are_bounded_not_measured(fake, monkeypatch):
    monkeypatch.setattr(MA, "skill", lambda em, meta, today: {"error": "unreachable"})
    r = MA.month("s", 30, now=NOW)
    assert not (r["days"]["rung"] == "forecast").any()
    assert "sigma_forecast (measured)" not in {c["name"] for c in r["sigma_components"]}


def test_no_coordinates_is_refused_with_the_reason(fake, monkeypatch):
    import src.site_state as SS
    monkeypatch.setattr(SS, "has_geographic_coordinates", lambda meta: False)
    with pytest.raises(MA.MonthRefused) as e:
        MA.month("s", 30, now=NOW)
    assert e.value.kind == "no_coordinates" and "not read from its file" in e.value.reason


@pytest.mark.parametrize("n", [0, MA.HORIZON_MAX_DAYS + 1, 365])
def test_a_horizon_past_the_month_is_refused_not_extended(fake, n):
    with pytest.raises(MA.MonthRefused) as e:
        MA.month("s", n, now=NOW)
    assert e.value.kind == "beyond_record"


def test_too_few_archive_years_is_refused_not_extrapolated(fake, monkeypatch):
    monkeypatch.setattr(MA, "archive_daily", lambda em, meta, yrs: _archive(range(2015, 2026), ANOM))
    with pytest.raises(MA.MonthRefused) as e:
        MA.month("s", 30, now=NOW)
    assert e.value.kind == "beyond_record" and "Not extrapolated" in e.value.reason


def test_same_days_crosses_new_year_and_reads_28_february_for_29():
    a = _archive(range(2010, 2014), ANOM)
    days = [date(2027, 12, 31), date(2028, 1, 1), date(2028, 2, 29)]
    t = MA.same_days(a, days)
    assert list(t.index) == [2010, 2011, 2012]                          # 2013 has no next year in the archive
    assert t.loc[2010, days[1]] == a[date(2011, 1, 1)]
    assert t.loc[2010, days[2]] == a[date(2011, 2, 28)] and t.loc[2011, days[2]] == a[date(2012, 2, 29)]


def test_the_ladder_stops_forecasting_at_the_first_unserved_day():
    served = {TODAY + timedelta(days=i) for i in (1, 2, 3, 5, 6)}       # day 4 missing
    rungs = [r["rung"] for r in MA.ladder(TODAY, 7, served, {1, 2})]
    assert rungs == ["forecast", "forecast", "forecast_late", "climatology", "climatology", "climatology",
                     "climatology"]


def test_daily_energy_counts_only_full_site_days():
    t = pd.date_range("2026-01-01 00:00", periods=48, freq="h", tz="UTC")
    wx = pd.DataFrame({"time_utc": t, "ghi": 500.0, "temp_air": 25.0, "wind_speed": 2.0})
    d = _em(offset=0.0).daily_wh(wx)
    assert list(d.index) == [date(2026, 1, 1), date(2026, 1, 2)] and d.iloc[0] == pytest.approx(24 * 5000.0)
    d = _em(offset=5.5).daily_wh(wx)                     # site clock 1 Jan 05:30 .. 3 Jan 04:30: only 2 Jan is whole
    assert list(d.index) == [date(2026, 1, 2)]


def test_skill_is_the_rms_daily_energy_error_of_each_lead_against_the_archive(monkeypatch):
    from src.weather import client as W
    t = pd.date_range("2026-10-01", periods=24 * 70, freq="h", tz="UTC")
    era = pd.DataFrame({"time_utc": t, "ghi": 500.0, "temp_air": 25.0, "wind_speed": 2.0})
    monkeypatch.setattr(MA, "_fetch", lambda *a, **k: era)
    hourly = {"time": [x.strftime("%Y-%m-%dT%H:%M") for x in t]}
    for k in range(1, 8):
        hourly[f"shortwave_radiation_previous_day{k}"] = [500.0 + k] * len(t)
        hourly[f"temperature_2m_previous_day{k}"] = [25.0] * len(t)
        hourly[f"wind_speed_10m_previous_day{k}"] = [2.0] * len(t)
    monkeypatch.setattr(W, "get_json", lambda url, params, path=None: {"hourly": hourly})
    s = MA.skill(_em(offset=0.0), {"latitude": 1.0, "longitude": 2.0}, date(2026, 12, 14))
    for k in range(1, 8):
        assert s[k]["sigma_wh"] == pytest.approx(24 * 10.0 * k) and s[k]["n_days"] > 0


def test_model_sigma_is_measured_on_held_out_days_of_the_current_version(tmp_path, monkeypatch):
    import src.registry as R
    monkeypatch.setattr(R, "site_dir", lambda sid: tmp_path)
    (tmp_path / "replay").mkdir()
    loc = pd.date_range("2026-01-01", periods=4 * 96, freq="15min")
    act = np.full(len(loc), 1000.0)
    pred = act * np.where(loc.day % 2 == 0, 1.1, 0.9)                  # +10 % and -10 % days
    pd.DataFrame({"local": loc, "expected_w": pred, "actual_w": act, "step_h": 0.25,
                  "holdout": True, "model_name": MA.MODEL, "model_version": "1"}).to_parquet(
        tmp_path / "replay" / "expectation_1.parquet")
    m = MA.model_sigma("s", "1")
    assert m["rel"] == pytest.approx(0.10) and m["n_days"] == 4
    assert MA.model_sigma("s", "2") is None                             # another version: not this model's error


def test_forecast_words_never_say_projection():
    for p in ("src/month_ahead.py", "app/components/month_view.py", "app/app_pages/forecast.py"):
        assert "projection" not in (ROOT / p).read_text(encoding="utf-8").lower(), p


def test_the_month_view_draws_both_regimes_and_labels_the_crossover(fake):
    from app.components import month_view as V
    r = MA.month("s", 30, now=NOW)
    spec = V.chart(r).to_dict()
    assert len(spec["layer"]) == 6                                      # 2 regimes x (band, line) + rule + label
    label = V.crossover_label(r)
    assert r["crossover"]["day"] in label and "beyond what the weather source serves" in label
    line = V.summary_line(r)
    assert "from forecast weather" in line and "from climatology" in line and "P90" in line
    t = V.sigma_table(r)
    assert t["where it comes from"].str.len().gt(0).all()
