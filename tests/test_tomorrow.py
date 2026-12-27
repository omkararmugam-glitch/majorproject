"""Generate tomorrow (src.tomorrow): rows that exist nowhere in the upload. The site sheet of a workbook
(src.ingestion.site_sheet), a person confirming an existing site's location, the Forecast / Replay split and its
reports. No network: the weather source is replaced by a clear-sky day computed with pvlib."""
from __future__ import annotations

import io
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import tomorrow as T
from src.contracts import OODReason

ROOT = Path(__file__).resolve().parents[1]
LAT, LON, TILT, AZ = 26.9124, 75.7873, 26.0, 180.0
NOW = datetime(2026, 12, 14, 6, 0, tzinfo=UTC)                     # 11:30 on 14 December in Asia/Kolkata
TOMORROW = date(2026, 12, 15)
META = {"latitude": LAT, "longitude": LON, "tilt": TILT, "azimuth": AZ, "timezone": "Asia/Kolkata",
        "utc_offset_hours": 5.5, "altitude_m": 431.0}


def _clear(t_utc: pd.DatetimeIndex, az: float = AZ) -> pd.DataFrame:
    import pvlib
    loc = pvlib.location.Location(LAT, LON, tz="UTC", altitude=431.0)
    cs, sp = loc.get_clearsky(t_utc), loc.get_solarposition(t_utc)
    poa = pvlib.irradiance.get_total_irradiance(TILT, az, sp["apparent_zenith"], sp["azimuth"], cs["dni"], cs["ghi"],
                                                cs["dhi"])["poa_global"]
    return pd.DataFrame({"ghi": cs["ghi"].to_numpy(), "dni": cs["dni"].to_numpy(), "dhi": cs["dhi"].to_numpy(),
                         "gti": poa.fillna(0).to_numpy()})


def _record() -> pd.DataFrame:
    """The upload: hourly, site clock, 15 September to 13 December 2026, clear-sky plane-of-array irradiance."""
    t = pd.date_range("2026-09-15 00:00", "2026-12-13 23:00", freq="h")
    irr = _clear((t - pd.Timedelta(hours=5.5)).tz_localize("UTC"))["gti"].to_numpy()
    return pd.DataFrame({"timestamp": t, "irradiance": irr, "power": 9.0 * irr})


class _Res:
    def __init__(self, p, interval, in_domain=True, reasons=()):
        self.predicted_pmax, self.prediction_interval, self.in_domain = p, interval, in_domain
        self.ood_reasons = list(reasons) or [OODReason.NONE]


def _predict(gt, cell, tamb, ws, site_id=None):
    """A stand-in model: 9 W per W/m²; above 850 W/m² out of domain; 100-300 W/m² without a valid interval (A7)."""
    if gt > 850:
        return _Res(None, None, False, [OODReason.GT_ABOVE_RANGE])
    if 100 <= gt < 300:
        return _Res(9.0 * gt, None)
    return _Res(9.0 * gt, (9.0 * gt - 25.0, 9.0 * gt + 25.0))


@pytest.fixture
def site(monkeypatch):
    import src.predict as PR
    import src.registry as R
    import src.site_data as SD
    import src.site_state as SS
    from src.weather import client as W
    calls = []
    rec = _record()
    monkeypatch.setattr(R, "site_metadata", lambda sid: dict(META))
    monkeypatch.setattr(R, "has_model", lambda name, sid: True)
    monkeypatch.setattr(SS, "has_geographic_coordinates", lambda meta: True)
    monkeypatch.setattr(SD, "load_site_clean", lambda sid: rec)
    monkeypatch.setattr(PR, "_irradiance_kind", lambda meta: "poa")
    monkeypatch.setattr(PR, "predict_conditional", _predict)

    def fetch(source, lat, lon, start, end, **kw):
        calls.append({"source": source, "lat": lat, "lon": lon, "start": start, "end": end, **kw})
        t = pd.date_range(pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1),
                          freq="15min", inclusive="left")
        w = _clear(t)
        return w.assign(time_utc=t, temp_air=18.0, wind_speed=2.0, resolution_kind="15-min interpolated from hourly")
    monkeypatch.setattr(W, "fetch", fetch)
    return {"calls": calls, "record": rec}


def test_tomorrow_is_built_from_the_site_time_zone_and_none_of_its_dates_are_in_the_upload(site):
    df = T.forecast_day("s", now=NOW)
    t = pd.to_datetime(df["timestamp"])
    assert df.attrs["day"] == str(TOMORROW) and len(df) == 24
    assert str(t.iloc[0]) == "2026-12-15 00:00:00+05:30" and str(t.iloc[-1]) == "2026-12-15 23:00:00+05:30"
    # THE assertion: every forecast timestamp falls on a date absent from the uploaded file
    uploaded = set(pd.to_datetime(site["record"]["timestamp"]).dt.date)
    assert not ({x.date() for x in t} & uploaded)


def test_the_weather_client_is_called_for_future_times_at_the_real_coordinates(site):
    T.forecast_day("s", now=NOW)
    c = site["calls"][0]
    assert c["source"] == "forecast" and (c["lat"], c["lon"]) == (LAT, LON)
    assert c["start"] >= NOW.date() and c["end"] >= TOMORROW                       # future, not past
    assert c["tilt"] == TILT and c["azimuth_pvlib"] == AZ and c["resolution"] == "15min"


def test_rows_carry_their_status_and_out_of_domain_rows_carry_no_number(site):
    df = T.forecast_day("s", now=NOW)
    assert set(df["status"]) <= set(T.STATUSES)
    ood = df[df["status"] == "out_of_domain"]
    a7 = df[df["status"] == "no_valid_interval"]
    ok = df[df["status"] == "predicted"]
    assert len(ood) and ood["predicted_power_w"].isna().all() and ood["interval_low"].isna().all()
    assert len(a7) and a7["predicted_power_w"].notna().all() and a7["interval_low"].isna().all()
    assert len(ok) and (ok["interval_low"] < ok["predicted_power_w"]).all()
    night = df[df["status"] == "night"]
    assert len(night) and (night["predicted_power_w"] == 0).all()


def test_no_actual_column_and_no_expected_error_anywhere(site):
    df = T.forecast_day("s", now=NOW)
    assert list(df.columns[:7]) == list(T.COLUMNS)
    banned = ("actual", "residual", "expected_mae", "expected_error")
    assert not [c for c in df.columns if any(b in c for b in banned)]
    assert "forecast-weather error is not in it" in df.attrs["interval_note"]


def test_a_date_in_the_upload_is_refused_as_a_replay(site):
    with pytest.raises(T.ForecastRefused) as e:
        T.forecast_day("s", day=date(2026, 12, 13), now=NOW)
    assert e.value.kind == "in_record" and "replay" in e.value.reason


def test_the_azimuth_passes_south_facing_and_refuses_a_flipped_array(site, monkeypatch):
    df = T.forecast_day("s", now=NOW)
    chk = df.attrs["azimuth_check"]
    assert chk["pass"] and chk["source_vs_pvlib"]["pass"] and chk["clearsky_vs_record"]["pass"]
    c = chk["clearsky_vs_record"]
    assert c["clearsky_peak_w_m2"] > c["flipped_azimuth_peak_w_m2"]
    import src.registry as R
    monkeypatch.setattr(R, "site_metadata", lambda sid: {**META, "azimuth": 0.0})   # Open-Meteo's south, unconverted
    with pytest.raises(T.ForecastRefused) as e:
        T.forecast_day("s", now=NOW)
    assert e.value.kind == "azimuth_check"


def test_no_coordinates_or_no_time_zone_is_refused(site, monkeypatch):
    import src.registry as R
    import src.site_state as SS
    monkeypatch.setattr(R, "site_metadata", lambda sid: {**META, "timezone": None, "utc_offset_hours": None})
    with pytest.raises(T.ForecastRefused) as e:
        T.forecast_day("s", now=NOW)
    assert e.value.kind == "no_timezone"
    monkeypatch.setattr(SS, "has_geographic_coordinates", lambda meta: False)
    with pytest.raises(T.ForecastRefused) as e:
        T.forecast_day("s", now=NOW)
    assert e.value.kind == "no_coordinates"


def test_the_grid_matches_a_sub_hourly_dataset_and_says_which():
    from zoneinfo import ZoneInfo
    t, step, why = T.grid(TOMORROW, ZoneInfo("Asia/Kolkata"), 15.0)
    assert step == 15 and len(t) == 96 and "own 15-min" in why
    t, step, why = T.grid(TOMORROW, ZoneInfo("Asia/Kolkata"), 5.0)
    assert step == 60 and len(t) == 24 and "finer than" in why
    t, step, why = T.grid(TOMORROW, ZoneInfo("Asia/Kolkata"), 60.0)
    assert step == 60 and len(t) == 24


# --------------------------------------------------------------------------- the site sheet
def _workbook(meta_rows, order=("README", "data", "site_metadata")) -> bytes:
    t = pd.date_range("2026-09-15", periods=24 * 20, freq="h")
    sheets = {"README": pd.DataFrame({"instruction": ["about this file", "nothing here is a site fact"]}),
              "data": pd.DataFrame({"timestamp": t, "poa_irradiance_w_m2": 500.0, "ac_power_w": 4000.0}),
              "site_metadata": pd.DataFrame(meta_rows, columns=["field", "value"])}
    buf = io.BytesIO()
    with pd.ExcelWriter(buf) as xw:
        for name in order:
            sheets[name].to_excel(xw, sheet_name=name, index=False)
    return buf.getvalue()


ROWS = [("latitude_deg", 26.9124), ("Longitude (deg)", 75.7873), ("elevation_m", 431), ("timezone", "Asia/Kolkata"),
        ("TILT_DEG", 26), ("azimuth_deg", 180), ("azimuth_convention", "pvlib (180 = south)"),
        ("rated_capacity_kw", 10), ("temperature_coefficient_pct_per_c", -0.35), ("mounting", "open rack")]


@pytest.mark.parametrize("order", [("README", "data", "site_metadata"), ("site_metadata", "data", "README")])
def test_the_site_sheet_is_read_from_any_sheet_of_the_workbook(order):
    from src.ingestion.sheets import choose_table
    c = choose_table(_workbook(ROWS, order), "w.xlsx")
    assert c.chosen.sheet == "data"
    f = c.site_sheet["fields"]
    assert f["latitude"]["value"] == 26.9124 and f["longitude"]["value"] == 75.7873
    assert f["altitude_m"]["value"] == 431 and f["tilt"]["value"] == 26
    assert f["timezone"]["value"] == "Asia/Kolkata" and f["utc_offset_hours"]["value"] == 5.5
    assert f["azimuth"]["value"] == 180.0                          # pvlib's 180 = south is NOT the 0 of "180 = south"
    assert f["nameplate_capacity_w"]["value"] == 10000.0           # kW in the key
    assert f["stated_temp_coefficient"]["value"] == pytest.approx(-0.0035)
    assert "mounting" in c.site_sheet["unrecognised"]
    assert all("sheet 'site_metadata'" in v["how"] for k, v in f.items() if k != "utc_offset_hours")


@pytest.mark.parametrize("conv,az,want", [("pvlib (180 = south)", 180, 180.0), ("Open-Meteo (0 = south)", 0, 180.0),
                                          ("south = 0", -90, 90.0), (None, 180, 180.0),
                                          ("180 = south, 0 = north", 180, 180.0)])
def test_azimuth_is_stored_in_pvlib_convention(conv, az, want):
    from src.ingestion.site_sheet import azimuth_to_pvlib
    assert azimuth_to_pvlib(az, conv)[0] == want


def test_a_sheet_with_one_site_key_is_not_a_site_sheet():
    from src.ingestion.site_sheet import parse_pairs
    assert parse_pairs([("latitude", 10.0), ("colour", "blue")], "x") is None


def test_site_sheet_fields_are_marked_read_from_file_and_an_edit_is_kept(monkeypatch):
    import src.registry as R
    from src.ingestion.site_sheet import apply_site_sheet, parse_pairs
    store = {"field_provenance": {"tilt": {"value": 30.0, "source": "edited"}}, "tilt": 30.0}
    monkeypatch.setattr(R, "site_metadata", lambda sid: store)
    monkeypatch.setattr(R, "register_site", lambda sid, m: store.update(m))
    monkeypatch.setattr(R, "record_version", lambda *a, **k: [])
    sheet = parse_pairs(ROWS, "site_metadata")
    apply_site_sheet("s", sheet)
    p = store["field_provenance"]
    assert p["latitude"]["source"] == "read" and "latitude_deg" in p["latitude"]["method"]
    assert store["latitude"] == 26.9124 and store["timezone"] == "Asia/Kolkata"
    assert store["tilt"] == 30.0 and p["tilt"]["source"] == "edited"       # a person's edit wins over the file


def test_a_person_confirms_an_existing_sites_location_and_it_is_tiered_again(monkeypatch):
    import src.ingestion.pipeline as PL
    seen = {}
    monkeypatch.setattr(PL, "apply_answers", lambda sid, a, who: seen.update(answers=a, who=who) or a)

    class _Tier:
        tier = "T3"
    monkeypatch.setattr(PL, "reclassify", lambda sid: (_Tier(), {"ok": True}))
    out = PL.confirm_location("s", 26.9124, 75.7873, tilt=26, azimuth=0, azimuth_convention="Open-Meteo (0 = south)",
                              timezone="Asia/Kolkata")
    assert out["tier"] == "T3"
    a = seen["answers"]
    assert a["azimuth"] == 180.0 and a["utc_offset_hours"] == 5.5 and a["timezone"] == "Asia/Kolkata"
    assert "person" in seen["who"]
    with pytest.raises(ValueError):
        PL.confirm_location("s", 126.0, 75.0)
    with pytest.raises(ValueError):
        PL.confirm_location("s", 26.0, 75.0, timezone="Not/AZone")


# --------------------------------------------------------------------------- two modes, kept apart
def test_forecast_is_the_default_tab_and_replay_a_separate_one():
    src = (ROOT / "app" / "app_pages" / "forecast.py").read_text(encoding="utf-8")
    assert 'st.tabs(["Forecast", "Replay", "Month"]' in src


def test_a_replay_is_never_titled_or_named_a_forecast():
    from reports.context import mode_title
    assert "not a forecast" in mode_title("Replay")
    assert "REPLAY" in mode_title("Replay") and "FORECAST" not in mode_title("Replay")
    assert "FORECAST" in mode_title("Forecast")
    src = (ROOT / "app" / "components" / "report_download.py").read_text(encoding="utf-8")
    assert 'name = "replay" if kind == "forecast"' in src


def test_the_forecast_export_has_the_rows_and_no_actual(site, monkeypatch):
    import reports.exports as X
    df = T.forecast_day("s", now=NOW)
    monkeypatch.setattr(X, "_meta", lambda sid: {"tier": "T3", "utc_offset_hours": 5.5})
    monkeypatch.setattr(X.U, "current_run", lambda sid, meta: "run1")
    monkeypatch.setattr(X, "_head", lambda *a, **k: "# head\n")
    body = X.predictions_csv("s", "run1", {"mode": "Forecast", "forecast": df}).decode()
    out = pd.read_csv(io.StringIO(body), comment="#")
    assert list(out.columns) == [*T.COLUMNS, "mode"] and (out["mode"] == "forecast").all()
    assert not np.isin(pd.to_datetime(out["timestamp"]).dt.date, list(set(_record()["timestamp"].dt.date))).any()


def test_today_cannot_be_passed_as_a_future_date(site):
    with pytest.raises(T.ForecastRefused) as error:
        T.forecast_day("s", day=NOW.date(), now=NOW)
    assert error.value.kind == "not_future" and not site["calls"]


def test_missing_weather_cannot_be_reported_as_a_zero_energy_day(site, monkeypatch):
    from src.weather import WeatherUnavailable
    from src.weather import client as weather
    fetch = weather.fetch
    monkeypatch.setattr(weather, "fetch", lambda *a, **kw: fetch(*a, **kw).assign(temp_air=np.nan))
    with pytest.raises(WeatherUnavailable, match="daylight"):
        T.forecast_day("s", now=NOW)


def test_invalid_wind_does_not_reach_the_model(site, monkeypatch):
    from src.weather import client as weather
    fetch = weather.fetch

    def gaps(*args, **kwargs):
        frame = fetch(*args, **kwargs)
        frame.loc[frame.time_utc.dt.hour == 6, "wind_speed"] = -1
        return frame

    monkeypatch.setattr(weather, "fetch", gaps)
    df = T.forecast_day("s", now=NOW)
    missing = df.loc[df.status == "no_weather"]
    assert len(missing) == 1 and missing.predicted_power_w.isna().all()


def test_one_record_read_per_forecast(site, monkeypatch):
    from src import site_data
    calls = []

    def read(sid):
        calls.append(sid)
        return site["record"]

    monkeypatch.setattr(site_data, "load_site_clean", read)
    T.forecast_day("s", now=NOW)
    assert calls == ["s"]
