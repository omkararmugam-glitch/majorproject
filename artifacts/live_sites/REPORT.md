# Live sites, continuous forecasting and the weather client: report

Branch `live-sites`, cut from `prediction-v2` after the closeout (`22579ab`). `master` is untouched. **Post-evaluation work, not part of the graded run.** No step calls the LLM or the agent, and nothing is written to `artifacts/evaluation/`.

## 1. Pre-registration of the GTI experiment

Commit **`b7f0087`**, committed **2026-11-26 22:16:44 +05:30**: addendum G1–G6 of `artifacts/prediction_v2/preregistration.md`, committed before the first Open-Meteo request on this branch. When `live-sites` was later rebased onto `cleaning-layer`, that commit was rewritten as `2cb2ea6`. Its author date is unchanged (22:16:44), but its committer date is the rebase time. The original commit, with both dates intact, is kept on branch `backup/live-sites-pre-rebase` as the timestamp evidence; the first request was logged after it (the request counter file and the first cached response).

## 2. GTI versus transposition, against measured Gt

| path | n | MAE (W/m²) | bias, modelled − measured (W/m²) | mean (W/m²) |
|---|---:|---:|---:|---:|
| measured Gt (reference) | 3108 | 0.0 | +0.0 | 499.8 |
| Open-Meteo GTI (direct) | 3108 | 136.2 | +79.0 | 578.8 |
| GHI transposed, pvlib isotropic | 3108 | 144.2 | +85.2 | 585.0 |
| GHI transposed, pvlib Hay–Davies | 3108 | 156.2 | +98.2 | 598.0 |
| GHI transposed, pvlib Perez | 3108 | 162.9 | +109.5 | 609.3 |

*hit_2010, tilt 33°, azimuth 180° pvlib (= 0° Open-Meteo), albedo 0.20 for every pvlib row. ERA5 through the Historical Weather API, `_instant` variables, downscaling disabled; ERA5 grid cell 28.50, 77.25 (0.0 km away, 220 m). 3108 rows on 341 days: each UTC whole-hour instant matched to the measured row at local :30. Every comparison is conditional on measured Gt ≥ 100 W/m², because the record holds no other rows.*

**By clear-sky index** (MAE, W/m²; cells under 100 rows not scored)

| path | overcast (n) | partly cloudy (n) | clear (n) |
|---|---:|---:|---:|
| Open-Meteo GTI (direct) | 279.8 (296) | 172.0 (939) | 95.5 (1873) |
| GHI transposed, pvlib isotropic | 281.9 (296) | 178.8 (939) | 105.1 (1873) |
| GHI transposed, pvlib Hay–Davies | 293.0 (296) | 194.2 (939) | 115.6 (1873) |
| GHI transposed, pvlib Perez | 305.0 (296) | 204.1 (939) | 119.7 (1873) |

**By local hour** (MAE, W/m²)

| path | 07:30 | 08:30 | 09:30 | 10:30 | 11:30 | 12:30 | 13:30 | 14:30 | 15:30 | 16:30 | 17:30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Open-Meteo GTI (direct) | 39.8 | 91.0 | 129.6 | 164.8 | 182.5 | 174.7 | 170.8 | 164.4 | 141.1 | 92.2 | 41.8 |
| GHI transposed, pvlib isotropic | 67.0 | 143.4 | 179.8 | 203.3 | 203.0 | 176.2 | 157.6 | 140.0 | 112.6 | 68.9 | 30.0 |
| GHI transposed, pvlib Hay–Davies | 66.4 | 155.0 | 194.1 | 219.7 | 219.9 | 193.4 | 172.3 | 152.8 | 121.7 | 74.6 | 32.6 |
| GHI transposed, pvlib Perez | 72.4 | 161.1 | 201.6 | 228.2 | 227.0 | 201.3 | 180.5 | 161.2 | 127.6 | 77.7 | 32.1 |

**Decision (rule G5, accepted as it stands): live mode uses `gti_openmeteo`**, because it had the lowest MAE (136.2 W/m²). Every path over-estimates the measured plane-of-array irradiance by 79–110 W/m². That matches the ERA5 irradiance bias Part A measured at this site (its monthly additive correction reaches 255 W/m² in January), so the gap is mostly the reanalysis, not the transposition. Among transpositions the simplest sky model scored best, and the more anisotropic the model, the larger the positive bias. A diagnostic (not part of the rule) shifted the measured series by ±30 and ±60 min; the pre-registered zero shift had the highest correlation (r = 0.794) and the lowest MAE, so the alignment is right.

## 3. Satellite coverage, as the API reports it

| model (Satellite Radiation API) | earliest date with data at hit_2010 | native step (min) | covers 2010–2011 |
|---|---:|---:|---:|
| jma_jaxa_himawari | 2025-10-29 | 10 | no |
| eumetsat_lsa_saf_iodc | 2025-01-01 | 15 | no |
| satellite_radiation_seamless | 2025-01-01 | 15 | no |

Queried, not read from the documentation (which gives 2015 and 2023 for Himawari): a binary search over single-day requests at 28.5 N, 77.25 E. Himawari returns its 10-minute native step and IODC its 15-minute step over Delhi, Pune and Kolkata. The search assumes no gap after the earliest date; one empty Himawari day (2026-11-20) was seen. A request **without** a model name returned values for 2010 at an hourly step, which cannot be satellite data, so the client now refuses a satellite request that does not name its model. **No satellite product in this API covers India in 2010 or 2011, so none of it can be validated against our measured Gt.** Over India the Forecast API's 15-minute data is interpolated from hourly; the client records `resolution_kind` on every row.

## 4. The site state machine

| site | state | label | coordinates | capacity | assumed |
|---|---|---|---|---|---|
| hit_2010 | VALIDATED | 2010 HIT module (inferred site) | 28.5000, 77.2500 | 0.205 kWp | capacity |
| pune_demo | UNVALIDATED | Pune, Maharashtra, India | 18.5196, 73.8554 | 5 kWp | azimuth, losses, mounting, technology, tilt |

UNVALIDATED (no measured power) → ACCUMULATING (measured power attached, the site's own crossover not reached) → VALIDATED (its own trained model beats the PVWatts chain on its own held-out days). The state and its evidence are stored on the registry row. The transition reads the site's own crossover, never a day count. `hit_2010` is VALIDATED by Part A's measured crossover (91 days; trained 4.68 W against PVWatts 8.08 W). Every site created by location starts UNVALIDATED. The trained hit_2010 model cannot run on another site: `model_for_site` returns PVWatts for any site that is not VALIDATED with its own model, and `assert_own_model` raises otherwise. A test registers a site at hit_2010's exact coordinates and geometry and checks it still gets PVWatts.

The demonstration site `pune_demo` was registered through the onboarding path: country IN, search "Pune", 9 results, the Maharashtra one picked. Stored: the returned 18.51957, 73.85535, 554 m, Asia/Kolkata. Capacity was entered (5 kWp); tilt 18.5° (≈ latitude), azimuth 180°, open rack, 14 % losses and the standard −0.37 %/°C coefficient are defaults, flagged assumed on the row and on every card.

## 5. What an UNVALIDATED site on Tier 3 may assert

**Permitted:** Directional guidance only: the shape of the day, the hour of peak output, thermal derating, clear versus cloudy, and tilt sensitivity. A watt figure is shown only as a *physics estimate, uncalibrated*, from the PVWatts chain with the entered capacity.

**Not permitted, at any tier:**

- expected error: needs this site's own validated history
- prediction interval: needs calibration residuals from this site
- reserve or storage sizing, and any financial commitment: no calibrated figure exists
- fault or soiling detection: needs a healthy baseline trained on this array; the residual-as-fault property belongs to the hit_2010 model, not to PVWatts


Tier 3 (forecast weather) error is NOT quantified: archived forecast runs do not reach 2010, so it cannot be measured against our record. The only measured tier penalty is Tier 1 -> Tier 2 (4.6x). The cards say this rather than extrapolating. Unvalidated sites show no error figure in the site list: the cell is empty, not greyed.

## 6. The horizon gate

ρ = (1 + d / (τ·v))⁻¹. An averaging interval τ corresponds to a spatial scale of about τ·v. At v = 10 m/s:

| averaging τ | scale τ·v | ρ at 2.5 km (half a 5 km pixel) | ρ at 15 km (half a 0.25° ERA5 cell) |
|---|---:|---:|---:|
| 1 min | 0.6 km | 0.19 | 0.04 |
| 10 min | 6.0 km | 0.71 | 0.29 |
| 30 min | 18.0 km | 0.88 | 0.55 |
| 1 h | 36.0 km | 0.94 | 0.71 |
| 1 day | 864.0 km | 1.00 | 0.98 |

Daily and hourly horizons are allowed at remote sites. Sub-hourly horizons are refused, with decorrelation given as the reason. The demonstration site's 30-minute request was refused that way. The 10 and 30-minute skill figures come from on-site persistence: they stay valid for hit_2010 at Tier 1, and the gate does not suppress them there. Every remote card shows the grid cell used, its distance, and the requested versus the grid-cell elevation. A difference of 400 m or more is a flag on the card. Pune's cell is 1.5 km away, at 617 m against 554 m: shown, not flagged.

## 7. The forecast archive

`forecasts` lives in the existing store (`data/activity.db`, beside `predictions`): `id, mode, site_id, issue_time_utc, target_time_utc, horizon_min, predicted_w, interval_low, interval_high, alpha, model_name, model_version, site_state, weather_tier, weather_source, weather_resolution, grid_lat, grid_lon, grid_distance_km, grid_elevation_m, requested_elevation_m, notes, provenance (PREDICTED), in_metrics (night rows kept, excluded from metrics), cleaning_record (the layer's record for that row), actual_w, actual_source, actual_attached_at`. The database enforces the rules itself. A unique key is one row per (mode, site, issue, target, model, tier). A CHECK derives `horizon_min` from the two timestamps. Triggers refuse every DELETE, every UPDATE of a forecast column, and any overwrite of an actual. Only an empty actual can be filled.

| mode | site | tier | horizon (min) | rows | with actual |
|---|---|---|---:|---:|---:|
| replay | hit_2010 | 1 | 10 | 3108 | 2965 |
| replay | hit_2010 | 1 | 30 | 3108 | 2795 |
| replay | hit_2010 | 1 | 60 | 3108 | 2657 |
| live | pune_demo | 3 | 539–1,139 | 11 | 0 |

**Idempotency:** a second replay of 2010-01-01 to 2010-12-31 23:59 issued 0 and inserted 0 rows (17.9 s). Replay skips issue times with no observation (night, and gaps in the record). An issue whose 50-minute history is incomplete is archived as the persistence fallback, with no interval and the reason in `notes`.

## 8. Calibration counts per granularity, and the monthly 95 % A7 abstention

| granularity | periods | n_calibration (leave-one-out) | 90 % needs n >= 9 | 95 % needs n >= 19 |
|---|---:|---:|---:|---:|
| day | 340 | 339 | yes | yes |
| week | 51 | 50 | yes | yes |
| month | 12 | 11 | yes | A7 |

Counts come from the archive (60-min horizon, replay, paired hours). Each aggregate is calibrated on its own residuals, leaving the period out. **Asked for a 95 % interval on a monthly total, the system abstains: 11 calibration months; a 95 % split-conformal interval needs ceil((n+1)(1-alpha)) <= n, i.e. n >= 19: no valid interval exists.** At 90 % the monthly interval exists (leave-one-out coverage over the 12 months 0.917). Daily and weekly leave-one-out coverage at 90 %: 0.900 over 340 days, 0.902 over 51 weeks. Hourly bounds are never summed. This is the A7 demonstration the closeout lacked: arithmetic anyone can check, against the closeout's learning-curve run, where A7 fired on 98 % of queries at one week but never fell below 5 % within six months. The daily-energy caveat rides on every aggregate at day level and above: *Excludes hours below 100 W/m² irradiance and outside about 06–18 h (the record holds no others) and any hour without both a forecast and a measured value: not a true daily, weekly or monthly total.*

## 9. Target resolution: tomorrow, a day, an hour

One resolver, `src.targets.resolve_target(request, site)`, turns "next hour", "today", "tomorrow", a date or a date and hour into a UTC window. Both surfaces use it:
- **the target control:** on Sites, and on the Models page beside the what-if prediction card;
- **the agent's prediction tool:** `src.answer.run_tool` sends every timestamp argument through it in instant mode, which keeps the exact time.

Relative dates resolve in the **site's** timezone (the geocoded IANA zone; hit_2010's fixed IST clock), never the server's. A test sets a UTC container clock to 20:30 on 27 November, already 02:00 on the 28th in IST, and checks that "tomorrow" resolves to the IST day of the 29th. Every result echoes its resolution, for example "tomorrow → 2026-11-28, 00:00–23:59 IST (day, tier 3)": beneath the control, and in the agent's evidence as `_target`, outside the prompt text, so cached answers stay valid.

**Source horizon, queried** (Forecast API, `forecast_days` 16, `past_days` 92, best_match (default), at the demonstration site): non-null data from **2026-09-27 to 2026-12-11** (last hour 2026-12-11T23:00 UTC). The request asked for 92 past days, but values start 2026-09-27; that window is recorded as served, not as documented. A target past it is refused with the furthest date named.

| site state, tier | sub-hourly | hourly | daily | weekly | monthly |
|---|---:|---:|---:|---:|---:|
| VALIDATED, Tier 1 measured | yes | yes | yes | yes | yes |
| VALIDATED, Tier 2 / 3 | no | yes | yes | yes | yes |
| ACCUMULATING | no | yes | yes | yes | yes |
| UNVALIDATED | no | yes | yes | no | no |

*As enforced in `src.targets.permitted_granularities`. ACCUMULATING weekly and monthly totals come from its own record only. A VALIDATED site on forecast weather may ask for a weekly or monthly total, which comes with no interval (no forecast-weather residuals exist to calibrate one), and the source horizon still bounds it. In the UI an option the site cannot support is absent, and one line names why.*

| site | request | resolved | value | interval | outcome |
|---|---|---|---|---|---|
| pune_demo | tomorrow | tomorrow → 2026-11-28, 00:00–23:59 IST (day, tier 3) | 22,299 Wh | — | answered |
| pune_demo | next hour | next hour → 2026-11-27 01:00–02:00 IST (hour, tier 3) | 0.0 W | — | answered |
| hit_2010 | tomorrow | tomorrow → 2026-11-28, 00:00–23:59 IST (day, tier 3) | 1,038 Wh | — | answered |
| hit_2010 | 2010-06-15 | 2010-06-15 → 2010-06-15, 00:00–23:59 IST (day, tier 1) | 693 Wh | 607–778 | answered |
| hit_2010 | 2010-03-10 12:00 | 2010-03-10 12:00 → 2010-03-10 12:00–13:00 IST (hour, tier 1) | 193.0 W | 164–222 | answered |
| hit_2010 | 2010-06-15 (month) | 2010-06-15 → 2010-06-01 to 2010-06-30 IST (month, tier 1) | 25,602 Wh | — | A7 |
| pune_demo | 2026-12-16 | 2026-12-16 → 2026-12-16, 00:00–23:59 IST (day, tier 3) | — | — | REFUSED: beyond_horizon |
| pune_demo | next hour | next hour → 2026-11-27 01:00–01:10 IST (sub_hourly, tier 3) | — | — | REFUSED: granularity |
| pune_demo | tomorrow | tomorrow → 2026-11-28, 00:00–23:59 IST (day, tier 3) | — | — | A8_INPUT_DATA_REJECTED (fault injected) |

**A day-ahead answer shows no expected-error figure of any kind.** "Tomorrow" is Tier 3 forecast weather; its error has never been measured. The 9.5 / 14.2 / 19.8 % skill is intra-hour and Tier 1, and the 4.6× Tier 1 → Tier 2 penalty is not a day-ahead number, so neither is shown. **A daily target is a daily total.** On the record (Tier 1) it carries the interval calibrated on daily residuals, leave-one-out. On forecast weather it carries none, because no daily residuals of that tier exist. Hourly bounds are never summed, and the daily-energy caveat rides along.

**The three refusals, reachable from one control:**
1. **Beyond the source horizon:** the target ends after the furthest time the forecast source serves for this site (2026-12-11T23:00 UTC, i.e. 2026-12-11); it is refused, not extrapolated.
2. **Sub-hourly at a remote site:** refused, with decorrelation given as the cause.
3. **A8:** 46% of the window's hours were quarantined → A8_INPUT_DATA_REJECTED. The real forecast was clean, so this case uses a **labelled fault injection**: an impossible 95 °C air temperature written into the fetched weather before cleaning (`target_demo.py`). The control shows the label whenever a fault was injected.

## 10. The residual series at weekly aggregation

![weekly residuals](weekly_residuals.png)

51 weeks. Mean weekly residual -152 Wh, range -500 to +252 Wh; 0 weeks lie above the weekly interval and 5 below it. The negative mean says the 60-min forecasts under-predict measured energy at weekly scale (fallback hours at the start of each day are among them), the opposite of the soiling signature, which is a sustained positive residual. The series is plotted against the aggregate interval and left to be read. No detection or alerting logic exists.

## 11. What got worse

- **Live forecasts for remote sites never get an actual**, so nothing measures their skill.
- **Live mode uses Open-Meteo GTI, which over-estimated measured plane-of-array irradiance by 79 W/m² on average** at the one site where it can be checked. The better choice under the rule is still a biased one, and live cards carry no correction.
- **The monthly 90 % interval rests on 11 calibration months.** It is valid by the arithmetic, but wide and fragile.
- **Aggregates count only paired hours**, so a day with gaps has a smaller "daily" total. The caveat says so; the numbers are still partial.
- **Weekly and monthly totals mix the persistence-fallback hours** (morning starts) with model hours.
- **`src/weather.py` became a package** (`src/weather/__init__.py`); every existing import is unchanged.
- **No remote site can become VALIDATED in this pass.** The transition is implemented and tested, but no remote site has measured power, and the own-model path for a remote site is not built.
- **Ask cannot forecast "tomorrow".** The agent's prediction tool uses the one resolver, and grounding now accepts a relative word written in the question. But the agent has no day-ahead tool, and adding one changes the router prompt, which invalidates every cached router answer, including the evaluation's. The day-ahead target lives in the control.
- **A8 was demonstrated only by fault injection**: the real forecast windows were clean.
- **The replay archive's 9,324 rows predate the cleaning layer.** The append-only design forbids rebuilding them. Two weeks were re-run through the layer path and reproduced them exactly (435/435 rows, maximum difference 0.0 W), so the values stand; those rows simply carry no stored `cleaning_record`.
- **Night hours are now archived for live sites** (with `in_metrics` 0), so live row counts grew.
- **The Models page crashed for a site without a trained model** (a live site), a bug introduced by the first live-sites commit. It now shows an empty state and the target control.

## 12. What this does not establish

- **No Tier 3 figure is validated.** Archived forecast runs do not reach 2010, and no live forecast has an actual. No Tier 3 error is reported anywhere, extrapolated or otherwise.
- **No satellite product can be checked against our measurements**: the earliest data is 2025-01-01 (IODC) and 2025-10-29 (Himawari).
- **The GTI result holds for one site, one plane, ERA5 and Gt ≥ 100 W/m² only**; low-light hours are absent from the reference.
- **Replay over the measured record is not live operation.** The 2010 forecasters use measured on-site history; nothing here shows how a remote site would perform.
- **The PVWatts chain at a new site is unvalidated** (and its mounting and technology parameters are defaults unless entered).
- **No day-ahead figure is validated**, for any site.

## 13. The cleaning-layer dependency

This branch was rebased onto `cleaning-layer` and defines no cleaning rule of its own. Each path's cleaning:
- **the live path:** cleans every forecast frame with `src.cleaning.stage.clean_weather` before derivation (`scheduler.remote_weather`), refuses a target hour that does not survive with A8, and writes quarantine rows to the shared table;
- **replay:** reads the record through the same layer's record cleaner, and each forecast carries its cleaning record;
- **the GTI experiment's ERA5 input:** passes the layer untouched (8,808 hours, 0 quarantined, 0 imputed), so its result stands;
- **replay through the layer:** reproduces the archived rows (435/435, maximum difference 0.0 W).
