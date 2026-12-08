# Site coordinates and the weather service

Some outputs need weather for a site: the day-ahead forecast, the live schedule, the forecast for a target, and the
check that decides whether a site reaches tier T3. That weather comes from **Open-Meteo** (open-meteo.com,
`api.open-meteo.com`, `archive-api.open-meteo.com`, `satellite-api.open-meteo.com`).

## What is sent, and what is not

A weather request sends:

* the site's **latitude and longitude**;
* the request's own parameters: the dates, the weather variables asked for, the averaging, and for a tilted plane the
  tilt and azimuth.

It never sends measured data, an uploaded file, the site's name, or any account or personal detail. An answer
already in the local cache (`data/interim/weather_cache/`) is reused, and nothing is sent for it.

## The setting (default: ask)

| setting | what happens |
|---|---|
| **Ask for each site** (default) | Nothing is sent for a site until a person has seen the notice and allowed it **for that site**. The notice states what would be sent, to whom, and why. Until then, every output that depends on weather says it is unavailable and why. |
| Always send, do not ask | Requests are sent without the notice. |
| Never send | Nothing is ever sent. Every output that depends on weather says it is unavailable because sending is switched off. |

**Where to change it.** On the **Data** page, open *Weather service and your site's coordinates*. The same box lists
the sites allowed so far and has a button to forget them all.

**Where you are asked.** The notice appears where the request was held back:

* the Data page upload flow, when the T3 check needs a forecast;
* the Sites page live view and target forecast;
* the live schedule.

Allowing a site there records the consent and runs the request.

**Where it is stored.** The setting and the consents are kept in `data/privacy.json`. This file is untracked and
belongs to this machine only. Each consent records who gave it and when. Nothing in it is sent anywhere.

**Scripts and tests.** A process with no person present can set the environment variable `SOLAR_COORDINATE_SHARING`
to `ask`, `always` or `never`. The environment overrides the file.

* The test suite sets `always` and uses a temporary settings file.
* The conformance suite (`scripts/conformance/run_suite.py`) sets `always` for its own process and writes the mode
  into its results. It sends only the published coordinates of the public PVDAQ systems.

**How it is enforced.** Both HTTP paths that can carry coordinates call `src.privacy.check` before sending:
`src/weather/__init__.py` (`fetch_open_meteo`) and `src/weather/client.py` (`get_json`). A request that is held
back raises `CoordinatesNeedConsent` or `CoordinatesSharingOff`. Both are `WeatherUnavailable`, so no path can treat
a held-back request as weather that arrived.
