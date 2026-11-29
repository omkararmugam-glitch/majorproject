"""Site estimation (post-evaluation extension): offline. Geocoding answers are canned and weather is fake, except the
plausibility test, which reads the cached ERA5 year with the network blocked (skipped if that year is not cached)."""
import subprocess
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.site_estimate as SE
from src.site_estimate import EstimateError, LocationCandidates, SiteSpec, estimate_site

ROOT = Path(__file__).resolve().parents[1]
TODAY = date(2026, 11, 23)

JAIPUR = {"name": "Jaipur", "admin1": "Rajasthan", "country": "India", "country_code": "IN", "latitude": 26.91962,
          "longitude": 75.78781, "timezone": "Asia/Kolkata", "population": 3046163, "feature_code": "PPLA"}
PUNE_IN = {"name": "Pune", "admin1": "Maharashtra", "country": "India", "country_code": "IN", "latitude": 18.51957,
           "longitude": 73.85535, "timezone": "Asia/Kolkata", "population": 3124458, "feature_code": "PPLA2"}
PUNE_TL = {"name": "Pune", "admin1": "Oecusse", "country": "Timor-Leste", "country_code": "TL", "latitude": -9.2,
           "longitude": 124.3, "timezone": "Asia/Dili", "population": None, "feature_code": "PPL"}


@pytest.fixture
def places(monkeypatch):
    """Canned Open-Meteo geocoding: the same place listed twice is one place, not an ambiguity."""
    db = {"Jaipur": [JAIPUR, {**JAIPUR, "latitude": 26.92, "longitude": 75.79, "population": None}],
          "Pune": [PUNE_TL, PUNE_IN]}
    monkeypatch.setattr(SE, "_get_json", lambda url, params: {"results": db.get(params["name"], [])})


class FakeWeather:
    """Hourly plane-of-array weather, clear-sky-like: low sun in the first and last daylight hours."""

    def __init__(self, fail=None, gap=False):
        self.fail, self.gap = fail, gap

    def get(self, start, end):
        if self.fail:
            from src.weather import WeatherUnavailable
            raise WeatherUnavailable(self.fail)
        t = pd.date_range(pd.Timestamp(start).floor("h"), pd.Timestamp(end), freq="h")
        h = t.hour.to_numpy(float)
        poa = np.clip(900 * np.sin(np.pi * (h - 6) / 12), 0, None)      # 06:00-18:00; 07 and 17 h are ~233 W/m²
        poa = np.where(h == 7, 60.0, np.where(h == 17, 40.0, poa))      # make two hours clearly below 100 W/m²
        w = pd.DataFrame({"timestamp": t, "irradiance": poa, "ambient_temp": 30.0, "wind_speed": 2.0})
        if self.gap:
            w.loc[len(w) // 2, "irradiance"] = np.nan
        return w


def _spec(**kw):
    return SiteSpec(**{"location": (26.92, 75.79), "capacity_w": 5000, **kw})


def _names(e):
    return {a["name"] for a in e.assumptions}


# --------------------------------------------------------------------------- geocoding
def test_geocoding_resolves_a_known_city(places):
    g = SE.geocode("Jaipur")
    assert (g["name"], g["country"], round(g["latitude"], 2), round(g["longitude"], 2)) == ("Jaipur", "India", 26.92, 75.79)


def test_an_ambiguous_name_returns_candidates_not_a_guess(places):
    got = SE.geocode("Pune")
    assert isinstance(got, LocationCandidates) and len(got.candidates) == 2
    assert got.candidates[0]["country"] == "India"                     # largest first, still not chosen
    assert SE.geocode("Pune, India")["admin1"] == "Maharashtra"         # a qualifier narrows it to one
    assert isinstance(estimate_site(SiteSpec("Pune", capacity_w=1000), provider=FakeWeather(), today=TODAY),
                      LocationCandidates)
    with pytest.raises(EstimateError) as e:
        SE.geocode("Xqzzyville")
    assert e.value.code == "location_not_found"


# --------------------------------------------------------------------------- resolution
@pytest.mark.parametrize("tech,eff", [("c-Si", 0.20), ("thin film", 0.13), ("heterojunction", 0.22), ("HJT", 0.22)])
def test_area_to_capacity_for_each_technology(tech, eff):
    _, geom, A = SE.resolve(SiteSpec((26.9, 75.8), panel_area_m2=10, technology=tech))
    assert geom["capacity_w"] == pytest.approx(10 * 1000 * eff)
    used = next(a for a in A if a["name"] == "module_efficiency")
    assert used["value"] == eff and used["source"] == "assumed"


def test_capacity_or_area_is_required_and_the_refusal_says_which():
    with pytest.raises(EstimateError) as e:
        SE.resolve(SiteSpec((26.9, 75.8)))
    assert e.value.code == "capacity_or_area_required" and "capacity_w" in e.value.message \
        and "panel_area_m2" in e.value.message
    with pytest.raises(EstimateError):
        SE.resolve(SiteSpec((26.9, 75.8), panel_area_m2=10, technology="graphene"))


@pytest.mark.parametrize("lat,tilt,az", [(26.92, 26.92, 180.0), (52.5, 35.0, 180.0), (-33.9, 33.9, 0.0), (0.0, 0.0, 180.0)])
def test_tilt_and_azimuth_defaults_follow_latitude_and_hemisphere(lat, tilt, az):
    _, geom, A = SE.resolve(SiteSpec((lat, 10.0), capacity_w=1000))
    assert geom["tilt"] == pytest.approx(tilt) and geom["azimuth"] == az
    assert {a["name"]: a["source"] for a in A}["tilt"] == "default"
    _, geom, A = SE.resolve(SiteSpec((lat, 10.0), capacity_w=1000, tilt_deg=10, azimuth_deg=90))
    assert (geom["tilt"], geom["azimuth"]) == (10, 90) and {a["name"]: a["source"] for a in A}["azimuth"] == "user"


def test_every_default_used_is_listed_with_its_value(places):
    e = estimate_site(SiteSpec("Jaipur", panel_area_m2=20), "day", date(2026, 11, 24), provider=FakeWeather(),
                      today=TODAY)
    assert {"location", "clock", "module_efficiency", "capacity", "tilt", "azimuth", "system_losses",
            "cell_temperature_model", "temperature_coefficient", "ground_albedo", "inverter", "weather"} <= _names(e)
    assert all(a["value"] not in (None, "") for a in e.assumptions)
    assert e.method == "pvwatts_physics" and e.weather_source == "forecast"
    assert any("not for settlement" in c for c in e.caveats) and any("km from the only validated site" in c
                                                                       for c in e.caveats)
    assert "no other site's measured error is quoted" in e.expected_accuracy and "8.08" not in e.expected_accuracy


# --------------------------------------------------------------------------- energy
def test_daily_energy_integrates_the_full_daylight_range():
    w = FakeWeather().get(pd.Timestamp("2026-11-24"), pd.Timestamp("2026-11-24 23:59"))
    p = SE.hourly_power(w, 5000, 0.14)
    low = (w["irradiance"] > 1) & (w["irradiance"] < 100)
    assert low.sum() == 2 and (p[low.to_numpy()] > 0).all()              # sub-100 W/m² hours produce power
    e = estimate_site(_spec(), "day", date(2026, 11, 24), provider=FakeWeather(), today=TODAY)
    assert e.daily_energy_kwh == pytest.approx(p.sum() / 1000, abs=1e-4)          # reported to 4 decimals
    assert e.daily_energy_kwh > p[(w["irradiance"] >= 100).to_numpy()].sum() / 1000
    assert len(e.hourly_power_w) == 24 and e.hourly_power_w[0]["power_w"] == 0.0     # night is zero, not missing


def test_forecast_period_must_be_within_the_forecast_range():
    with pytest.raises(EstimateError) as e:
        estimate_site(_spec(), "day", date(2027, 1, 1), provider=FakeWeather(), today=TODAY)
    assert e.value.code == "outside_forecast_range"


def test_typical_year_gives_a_plausible_specific_yield_for_india(monkeypatch):
    import urllib.request

    def offline(*a, **k):
        raise OSError("network blocked in tests")
    monkeypatch.setattr(urllib.request, "urlopen", offline)
    try:
        e = estimate_site(SiteSpec((JAIPUR["latitude"], JAIPUR["longitude"]), capacity_w=5000), "year", today=TODAY)
    except EstimateError as exc:
        pytest.skip(f"ERA5 {SE.typical_year(TODAY)} for Jaipur is not cached ({exc.code})")
    assert 1300 <= e.specific_yield_kwh_per_kwp <= 1800
    assert len(e.monthly_energy_kwh) == 12 and e.annual_energy_kwh == pytest.approx(sum(e.monthly_energy_kwh.values()),
                                                                                    rel=1e-3)
    assert len(e.hourly_power_w) == 8760 and e.weather_source == "reanalysis_typical_year"


# --------------------------------------------------------------------------- failures
@pytest.mark.parametrize("provider,code", [(FakeWeather(fail="503 from archive"), "weather_unavailable"),
                                          (FakeWeather(gap=True), "weather_incomplete")])
def test_weather_failure_is_a_structured_error_never_a_partial_estimate(provider, code):
    with pytest.raises(EstimateError) as e:
        estimate_site(_spec(), "day", date(2026, 11, 24), provider=provider, today=TODAY)
    assert e.value.code == code


# --------------------------------------------------------------------------- surfaces
@pytest.fixture
def api(monkeypatch):
    import os
    os.environ["API_SKIP_VERIFIER_LOAD"] = "1"
    from fastapi.testclient import TestClient

    from api import deps
    from api.main import app
    monkeypatch.setattr(deps, "estimate_weather_provider", lambda: FakeWeather())
    with TestClient(app) as c:
        yield c


def test_api_estimate_ok_ambiguous_and_failure(api, places, monkeypatch):
    r = api.post("/estimate/site", json={"location": [26.92, 75.79], "capacity_w": 5000, "period": "day"})
    assert r.status_code == 200 and r.json()["status"] == "ok"
    est = r.json()["estimate"]
    assert est["daily_energy_kwh"] > 0 and est["assumptions"] and est["caveats"] and est["expected_accuracy"]
    r = api.post("/estimate/site", json={"location": "Pune", "capacity_w": 5000, "period": "day"})
    assert r.status_code == 200 and r.json()["status"] == "ambiguous" and len(r.json()["candidates"]) == 2
    r = api.post("/estimate/site", json={"location": [26.92, 75.79], "period": "day"})
    assert r.status_code == 422 and r.json()["error"] == "capacity_or_area_required"
    from api import deps
    monkeypatch.setattr(deps, "estimate_weather_provider", lambda: FakeWeather(fail="timeout"))
    r = api.post("/estimate/site", json={"location": [26.92, 75.79], "capacity_w": 5000, "period": "day"})
    assert r.status_code == 503 and r.json()["error"] == "weather_unavailable" and "estimate" not in r.json()


def test_dashboard_page_shows_assumptions_beside_the_numbers(monkeypatch):
    from streamlit.testing.v1 import AppTest
    real = SE.weather
    monkeypatch.setattr(SE, "weather", lambda site, geom, t0, t1, source, provider=None:
                        real(site, geom, t0, t1, source, FakeWeather()))
    at = AppTest.from_file(str(ROOT / "app" / "main.py"), default_timeout=120).run()
    at.switch_page("app_pages/sites.py").run()
    assert not at.exception
    at.segmented_control(key="add_site_how").set_value("Estimate a plant with no data").run()
    next(t for t in at.text_input if t.label == "Location").set_value("26.92, 75.79")
    next(s for s in at.selectbox if s.label == "Period").set_value("Tomorrow (forecast)")
    next(b for b in at.button if b.label == "Estimate").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert "Daily energy" in "\n".join(str(n.proto) for n in at.get("html"))
    assert any("Assumptions behind these numbers" in m.value for m in at.markdown)
    tables = [n.proto.body for n in at.get("html") if 'class="dt"' in n.proto.body]
    assert any(all(f"<th class=\"\">{h}</th>" in t for h in ("name", "value", "source")) for t in tables)
    assert any("not for settlement" in m.value for m in at.markdown)


def test_router_and_pipeline_are_untouched():
    from src.agents.router import ROUTES
    assert set(ROUTES) == {"RAG", "PREDICTION", "PREDICTION+RAG", "DATA_QUERY+RAG", "NONE"}
    changed = subprocess.run(["git", "diff", "--name-status", "fe35867", "--", "src"], cwd=ROOT, capture_output=True,
                             text=True).stdout.split("\n")
    assert [ln for ln in changed if ln.strip() and not ln.startswith("A\t")] == []
    assert "site_estimate" not in (ROOT / "src" / "agents" / "router.py").read_text(encoding="utf-8")


# --------------------------------------------------------------------------- ERA5 irradiance bias
BIAS = {"site_id": "hit_2010", "year": 2010, "hours": 2558, "overall_ratio": 1.2,
        "monthly_ratio": {str(m): (1.5 if m in (1, 12) else 0.9 if m == 7 else 1.1) for m in range(1, 13)}}


def _year(monkeypatch, bias, loc):
    monkeypatch.setattr(SE, "site_irradiance_bias", lambda site_id, refresh=False: bias)
    return estimate_site(SiteSpec(loc, capacity_w=205, tilt_deg=33, azimuth_deg=180), "year", provider=FakeWeather(),
                         today=TODAY)


def test_era5_bias_is_corrected_only_near_the_site_where_it_was_measured(monkeypatch):
    raw = _year(monkeypatch, None, (28.5, 77.25))
    near = _year(monkeypatch, BIAS, (28.5, 77.25))
    far = _year(monkeypatch, BIAS, (26.92, 75.79))
    jan, jul = "Jan", "Jul"
    assert near.monthly_energy_kwh[jan] < raw.monthly_energy_kwh[jan]          # ratio 1.5: less sun after correction
    assert near.monthly_energy_kwh[jul] > raw.monthly_energy_kwh[jul]          # ratio 0.9: more
    corr = {a["name"]: a for a in near.assumptions}["irradiance_correction"]
    assert corr["source"] == "derived" and "Jan 1.50" in corr["value"]
    assert any("is corrected for that monthly bias" in c for c in near.caveats)
    assert far.annual_energy_kwh == pytest.approx(
        _year(monkeypatch, None, (26.92, 75.79)).annual_energy_kwh)           # far away: never corrected
    assert {a["name"]: a for a in far.assumptions}["irradiance_correction"]["value"] == "none"
    assert any("NOT corrected" in c and "+20.0%" in c for c in far.caveats)   # the measured bias, as numbers


def test_without_a_measured_bias_nothing_is_corrected_and_it_says_so(monkeypatch):
    e = _year(monkeypatch, None, (28.5, 77.25))
    assert {a["name"]: a for a in e.assumptions}["irradiance_correction"]["why"] == "no measured ERA5 bias is available"


def test_forecast_estimates_are_not_given_the_era5_correction(monkeypatch):
    monkeypatch.setattr(SE, "site_irradiance_bias", lambda site_id, refresh=False: BIAS)
    e = estimate_site(SiteSpec((28.5, 77.25), capacity_w=205), "day", date(2026, 11, 24), provider=FakeWeather(),
                      today=TODAY)
    assert "irradiance_correction" not in {a["name"] for a in e.assumptions}
