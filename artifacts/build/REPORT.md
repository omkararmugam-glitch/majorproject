# Build report: audit, then finish the work

Branch `audit-finish`, cut from `production` at `7a3de71`. `master` (`13d3559`) is untouched and nothing was written
to `artifacts/evaluation/`. Commits, in order:

| commit | what |
|---|---|
| `0fe377e` | Part A audit, written before any change (`artifacts/build/audit.md`) |
| `46f7ca1` | B1: results JSON moved into the site namespace (SHA-256 proven); B3: training-time estimate moved to CONFIG |
| `5922d7a` | C1, C2, C3, C6: onboarding deleted; the chain runs itself; sheet and header picked by content; site registered from its dataset |
| `b18a76a` | B3/B4: no single-site value is a default anywhere; the inference irradiance bound comes from physics |

Reproduce:

- `python scripts/build/audit_numbers.py` (B3 grep and classification)
- `python scripts/build/run_uploads.py` (the two uploads)
- `python scripts/build/worked_summary.py` (C9 ledger)
- `python scripts/build/prediction_fingerprint.py` (frozen-site predictions)
- `python -m pytest` (full suite)

---

## 1. The Part A audit, and what happened to each item

The baseline is `artifacts/build/audit.md`.

| item | at audit | outcome |
|---|---|---|
| B1 per-site namespace | partial | **built now.** The frozen site's 17 result JSONs and `site_inference.json` moved from the flat `artifacts/results/` and `artifacts/` into `artifacts/sites/hit_2010/`, all 18 byte-identical (`move_results_sha256.json`). `results_dir()` is `artifacts/sites/<id>/results/` for every site, with no frozen special case. What stays in `artifacts/results/` is the QA system's own evaluation runs (retrieval, phase 5–7, verifier), which are not site data. The tracked Part A markdown reports stay at the top level: they are documents, and no surface reads them. |
| B2 ActiveContext required | holds | **already present** (`src/context.py`, `NoActiveContext`, `NoSite`). |
| B3 every number classified | held, with strays | **built now.** The audit found one stray (the training-time estimate). Deeper grepping found real violations. Single-site FITTED values sat in CONFIG and were used as **defaults for any site**: the frozen site's latitude, longitude, tilt, azimuth, UTC offset, altitude, rated capacity and power bounds. v1's fitted clear-sky tolerance and temperature/wind ranges were applied to **every** site's weather. All are removed (section 2). |
| B4 physics quality limits | holds (cleaning) | **built now (inference).** Cleaning already had no fixed ceiling. The inference physical check still used the fixed `GT_BOUNDS = 1500` W/m² and the v1 temperature and wind bounds. It now uses PHYSICS records and Sa-derived bounds chosen by the site's fitted irradiance kind (section 4). |
| B5 ingestion graph | holds | **already present** (`src/ingestion/graph.py`). |
| B6 capability ladders | holds | **already present** (`src/ingestion/ladders.py`, `train.py`). |
| B7 five refusals | holds | **already present.** |
| C1 delete onboarding | absent | **built now.** Add a site (all three paths), the country field, place search and geocoding are deleted: `src/site_estimate.py`, `api/routes/estimate.py`, `register_live_site`, `weather.client.geocode`, `scripts/live_sites/demo_site.py`, `target_demo.py`, `tests/test_site_estimate.py`. `pune_demo` is deleted. Sites is read-only: the registry, each site's state and the selected site's derived record. Its empty state points to Data. |
| C2 the chain runs itself | absent | **built now** (`app/components/upload_chain.py`). |
| C3 pick the right sheet | absent | **built now** (`src/ingestion/sheets.py`). |
| C4 two prediction surfaces | holds | **already present.** |
| C5 self-description | holds | **already present.** |
| C6 automatic registration | partial | **built now** (`src/ingestion/identity.py`). |
| C7 replay archive | holds | **already present.** |
| C8 hour / day / week views | holds | **already present.** |
| C9 verified summary | holds | **already present.** A real-archive worked ledger was added (section 7). |
| C10 live weather | holds | **already present, adapted.** Live sites came only from the deleted register-by-location path. Live is now for a site whose dataset gave **read** geographic coordinates. Its PVWatts chain uses the site's fitted capacity and γ, never typed mounting, loss or technology defaults. |
| D1 / D2 | hold | **checked**, sections 9 and 10. |

How the C items work now:

- **C2.** On upload, every step runs in one script run with no clicks. The single stop is a required field with no
  detected column but candidate columns: the chain waits on Confirm, naming the field and the candidates. A failed
  step halts there and names itself; earlier results are kept. Each step keeps one **Re-run** for debugging. A re-run
  continues up to, but not including, Train, so it never registers a second site. Training runs inside `st.status`
  with elapsed time and a row-count estimate. No threads.
- **C3.** The header row is found by content (alias hits in the first 30 rows). Each sheet is scored by its canonical
  fields, required ones double; ties go to usable rows. Documentation-named sheets are skipped unless nothing else
  scores. The choice and why are stated, and the dropdown remains as an override. A workbook where no sheet maps is
  refused, naming each sheet and its score. CSV preambles and delimiters are detected the same way. The frame equals a
  plain `read_excel` of the chosen sheet exactly (frozen workbook and fixture both checked).
- **C6.** The id and name come from a constant identifier column, else the file name, with a numeric suffix when the
  id is taken (never an overwrite). Every field records read / fitted / inferred / absent with its method and
  confidence, and the site state is recorded too. Fields can be edited afterwards on Sites. An edit is recorded as
  `edited` along with the value it replaced.

## 2. B3 classification

Grep: the prompt's list, plus every single-site CFG field. Base `7a3de71` → now.
Every hit, with file, line, class and rule, is in `artifacts/build/audit_numbers.json`.

| pattern | before | after |
|---|---|---|
| literals `0.430 0.0043 4.66 8.08 18581 341 1087 0.96 0.88 0.79 hit_2010 HIT` | 45 | 42 |
| irradiance vs bare 100 | 16 | 15 |
| hour vs 6 / 18 | 2 | 2 |
| 15 / 0.15 flag-rate | 1 | 1 |
| 90 / 3 day or month count | 1 | 1 |
| **single-site CFG field read** | **43** | **0** |

What moved, and where:

| value | was | now |
|---|---|---|
| latitude 28.5, longitude 77.25, tilt 33, azimuth 180, UTC offset 5.5 | CONFIG, used as the default for **any** caller of `solar_features`, `to_aware`, `solar_day_position`, the weather providers and `site_tz` | FITTED, in `hit_2010`'s own `site.json` / `fitted_parameters.json`. Callers pass `registry.site_geometry(site_id)`. The solar functions raise `NoGeometry` without it. |
| altitude 200 m | CONFIG default for every clear-sky computation | `hit_2010/site.json` `altitude_m`, marked *assumed*. Other sites use their own recorded altitude, else sea level (pvlib's reference). |
| rated capacity 205 W | CONFIG; `pipeline.assumed_capacity` fell back to it for uploads | deleted from CONFIG; `assumed_capacity` deleted. Capacity comes from the capacity ladder (FITTED). |
| power bounds 0–300 W | CONFIG; `predict.power_bounds` fell back to it for any model | each model's own record. Absent → non-negative (PHYSICS), no upper clip. |
| `GT_BOUNDS` 0–1500, Tamb −10..60, Tmod −10..90, WS 0..40 | CONFIG, used by the inference physical check, `validate.check_bounds` and report text | deleted. Inference uses PHYSICS records and Sa-derived irradiance bounds. v1's own values live only in the frozen rule record. |
| clear-sky tolerance, temp / wind ranges of v1 | applied by `clean_weather` to **every** site's weather (live forecasts for other sites included) | `stage.rules_for_site`: v1 unchanged for the site it was derived on. Every other site gets PHYSICS ranges and its own fitted tolerance; without one, the check is recorded as *could not run*. |
| training-time 479 s / 18,581 rows | literal in UI code | CONFIG `TRAIN_SECONDS_PER_1000_ROWS`, labelled a machine timing |
| UTC offset in `predict_physics` (GHI path) | implicitly IST for any location | the location's own solar-time clock (longitude / 15), stated in the notes |
| `Gt >= 100` | no surviving code copy (checked) | – |
| 06–18 daylight | no surviving code copy; the daylight ladder derives it | – |

The 63 remaining hits are all text or frozen-evaluation facts:

| class | n | why it stays |
|---|---|---|
| PROVENANCE TEXT | 31 | comments and docstrings describing the frozen record |
| PROVENANCE | 20 | frozen-evaluation scripts (14), API example bodies that must name a site (4), the persisted enum `gt_below_100` in the frozen traces (2) |
| CONFIG | 7 | `FROZEN_EVALUATION_SITE_ID` / `BENCHMARK_SITE_ID`, and the frozen raw-file, sheet and mapping paths |
| CONFIG (frozen v1 only) | 1 | `ABORT_FLAGGED_FRACTION`, which runs only in the frozen v1 rule set |
| PROVENANCE TEXT (main graph) | 1 | A1's description in `src/abstain.py`; the check reads each model's derived domain; not edited (C9 rule 2) |
| not a dataset value | 1 | a figure-text coordinate in the PDF export |

**The refactor changed no number for the evaluated site:**

- The cleaned output re-derived from raw is byte-identical (section 10).
- 21 prediction fingerprints are identical with the B3 edits stashed and applied
  (`artifacts/build/prediction_fingerprint.json`). They cover the performance model, the v2 interval annotation, the
  10/30/60-min solar forecasters, the physics chain on GHI, hard OOD at 1700 W/m² and soft OOD at 1450 W/m².
- No benchmark input lies in a band where the new physics bounds change a verdict. The only inputs ≥ 1300 W/m² are
  1700, which is impossible under both bounds, and 1300, possible under both. No temperature or wind input crosses
  either set of bounds.

## 3. Cross-dataset isolation

`tests/test_no_default_site.py::test_fitted_parameters_cannot_cross_datasets` **passes**:

- It fits SYNTHETIC site A and site B.
- No fitted value is shared between them.
- With A's directory deleted, B's store loads, `context.for_site` builds, and B's capacity is still its own.

New, also passing:

- `clean_weather` for a non-frozen site borrows neither v1's tolerance nor its ranges. −25 °C is not quarantined, and
  the tolerance check reads *could not run* (`test_cleaning_layer.py`).
- `solar_features` with no geometry raises (`test_dayahead.py`).
- Live weather needs coordinates **read** from the file; an envelope-inferred or clock longitude is refused
  (`test_live_sites.py`).

## 4. DNI exponent; which checks are pvanalytics'

**DNI extremely-rare exponent.** Verified against Long & Dutton, BSRN recommended QC tests V2.0, page 2, by the earlier
branch and still asserted by `tests/test_physics_standards.py`. The limit is `0.95·Sa·μ0^0.2 + 10`, and **0.2 is
correct**: it is the direct-horizontal `μ0^1.2` divided once by μ0 (DNI = direct horizontal / μ0).

**From pvanalytics** (`src/qc.py`):

- QCRad physically-possible and extremely-rare limits for GHI, DHI and DNI
- closure and diffuse-ratio consistency
- clear-sky limits for POA
- temperature, wind and module-temperature limits (PHYSICS bounds passed explicitly)
- module-temperature-tracks-irradiance
- stale values
- clipping
- data shifts
- the daytime mask (daylight-ladder rung 2)

A test asserts that pvanalytics' tables equal the paper.

**Our own:**

- the −4 W/m² lower bound and its clamp
- the POA ≤ Sa + 100 loose bound
- row PR above 1.3
- negative power
- the stuck-sensor, temperature-conditioned-ratio and midday-inversion rules
- new: the inference envelope `physics.irradiance_bounds`. With no time or place known, it is max Sa + 100 for POA
  and 1.5·max Sa + 100 for GHI, the BSRN p.1 limit at μ0 = 1; the looser of the two applies when the kind is unknown.

## 5. The two uploads (no clicks, real Data page, headless)

- **`SYNTHETIC_ambiguous_test.xlsx`**
  - The chain ran with **0 clicks**.
  - **Sheet chosen: `data`**, score 9 (timestamp, irradiance, module_temp, ambient_temp, power, wind_speed; 342
    usable rows). `READ_ME` (score 0) and `ANSWER_KEY` (score 2, header found on row 3) were skipped as
    documentation. Detection never saw the readme; before this branch the default was index 0, which is `READ_ME`.
  - Detect and Confirm ran without input, then the chain halted at **3. Clean**, refused under ***Mixed units in one
    column***: `Ambient_Temp_C`, 24 values on a °F scale beside °C on 2012-03-12. The message names the rule, the
    count and the fix ("export it on one unit throughout and upload again"). Nothing was registered.
  - Details: `artifacts/build/uploads.json`.
- **`SYNTHETIC_holdout_test.xlsx`**: **not on this machine.** Searched `tests/fixtures`, Downloads, Documents,
  Desktop and OneDrive. Not run. `python scripts/build/run_uploads.py PATH` runs it once supplied.

End to end, the chain registers a site with no form:
`test_app.py::test_upload_registers_the_site_it_describes_with_no_form` uploads 45 days of the frozen record as a new
file. In about 100 s it ran detect → register. The site id was **read** from the constant `module` column, capacity was
**fitted** with a CI, and the state was ACCUMULATING. The probe site is then deleted.

## 6. Archive and calibration (real store, `data/activity.db`)

| mode | site | rows | with actual |
|---|---|---|---|
| replay | hit_2010 | 9,324 (3,108 each at 10 / 30 / 60 min) | 8,417 |
| live | pune_demo (deleted site) | 57 | 0 |

- Duplicate (issue, target, model version, tier) rows: **0**. Re-running a range adds none.
- The 57 live rows belong to the deleted `pune_demo`. The archive is append-only (triggers refuse DELETE), so they
  remain as history, and no surface shows them because the site is gone.
- No view mixes modes.

Calibration per granularity, replay, conformal on aggregate residuals, leave-one-out:

| granularity | periods | n calibration | 90 % (needs ≥ 9) | 95 % (needs ≥ 19) |
|---|---|---|---|---|
| hour | each forecast carries its model's own split-conformal interval | – | yes | – |
| day | 340 | 339 | yes | yes |
| week | 51 | 50 | yes | yes |
| month | 12 | 11 | yes | **abstains (A7)** |

Live has 0 paired periods, so every granularity abstains under A7.

## 7. Worked summary and claim ledger (real archive)

Window: hit_2010, **replay over the measured record**, 2010-09-17 to 09-24. This is the week whose measured output
fell furthest below the forecast: −6.3 %. The evidence was the window's DATA statement (re-executable query) plus the
corpus passages the summary retrieves. Each sentence went through the existing verifier (`verify_all`).

| claim | type | verdict | how |
|---|---|---|---|
| Measured output was 6.3 % below the forecast across this window. | NUMERICAL | **SUPPORTED** | exact number; the query re-executed to the same value |
| Output was 6.3 % below expectation and the available evidence does not identify why. | NUMERICAL | **SUPPORTED** | as above |
| Output fell because dust and soiling accumulated on the modules during this week. | MECHANISTIC | **UNSUPPORTED, abstained** | joint NLI: the corpus does not entail a cause for this week (p = 0.0003) |
| Output fell because the inverter was clipping at its rated power. | MECHANISTIC | **UNSUPPORTED, abstained** | joint NLI (p = 0.0003) |
| Soiling reduces the light reaching the cells and so reduces photovoltaic output. | MECHANISTIC | **SUPPORTED**, cited D5 | NLI entailed (p = 0.95) |

The general mechanism is citable; attributing this week's shortfall to it is not. The sentences were **given, not
LLM-generated**, so the ledger is deterministic and spent no quota. A Gemini key exists in `.env`, but I did not send
archive data to an external service unasked.

## 8. The main agent graph is unchanged

```
git diff --stat 7a3de71 -- src/agents src/rag src/verify src/abstain.py src/premise.py src/confidence.py \
                           src/synthesize.py src/answer.py src/evidence.py src/data_query.py
(empty)
git diff --stat 7a3de71 -- artifacts/evaluation
(empty)
```

`src/config.py` changed in two ways:

- **+2 CONFIG entries:** `HEADER_SEARCH_ROWS` and `TRAIN_SECONDS_PER_1000_ROWS`.
- **−12 single-site fields and `bounds_by_column`.** None is read by any graph module (grep, exit 1).

The prediction tool the graph calls (`src/predict.py`) changed:

- the frozen-site geometry is now passed explicitly
- the physical check uses PHYSICS bounds

Its outputs for the frozen site are fingerprint-identical (section 2), so no node, edge or threshold the graph applies
changed.

## 9. The contamination test

`tests/test_site_isolation.py` asserts that `4.66`, `8.08`, `18581`, `341`, `0.430`, `9.5`, `14.2` and `19.8` never
appear on a site with no artifacts, on Sites, Data, Models, Ask and Knowledge, nor after switching away from hit_2010.

- **Failed in `1f1af01`** ("cross-site contamination test (fails: hit_2010's dataset survives a site switch)").
- **Passed from `e8d5fdc`** ("every surface reads the selected site; every cache keyed on the site key").
- It still passes on this branch: 8 passed. The page tests stop the self-running chain before Train
  (`AUTO_STOP_BEFORE`), so the switch test does not train an 18,581-row model.

## 10. SHA-256: the evaluated site's output is unchanged

| check | value |
|---|---|
| `data/processed/clean_dataset.parquet` at the start | `2d3141b60aadecde86fa3a71f77bd91fead43ed725f95038156294a11d673a44` |
| …after B3 (re-derived from raw by `rerun_frozen`) | identical bytes and identical content (`frozen_equivalence_after_b3.json`) |
| …at the end (file, and re-derived) | `2d3141b6…a44`, identical bytes and content (`frozen_equivalence_final.json`) |
| `artifacts/evaluation/` tree hash, start → end | `888c061f…33cc` → `888c061f…33cc` |
| `artifacts/sites/hit_2010/` other than the 18 moved files | identical, except `site.json`, which gained `altitude_m` |

## 11. What is still broken

1. **The holdout upload was not run.** `SYNTHETIC_holdout_test.xlsx` is not on this machine.
2. **The thesis sentence passes on its number only.** "…and the available evidence does not identify why" is
   SUPPORTED because its number re-executes. The verifier never evaluates the "does not identify why" clause. A
   summary could therefore pair a supported number with a false meta-claim (for example "…does not identify why"
   when an event *was* recorded) and still pass.
3. **No live LLM summary was produced** (section 7). The ledger is real; the prose generation is not demonstrated
   here.
4. **Two known test failures remain.** Both are provenance guards pinned to run commit `fe35867`
   (`tests/known_failures.json`). The other two known failures went with the deleted `test_site_estimate.py`. The
   suite: 359 passed, 2 failed (both known).
5. **Orphaned live rows.** 57 live archive rows for the deleted `pune_demo` remain, since the archive cannot delete.
   They are unreachable from the UI but still counted in raw table totals.
6. **The physics bound is looser without time and place.** With no timestamp and location, the inference irradiance
   bound is the year-envelope (max Sa), so it is looser than a per-timestamp check would be. In-domain and
   validity-domain checks still bound what the model is trusted on.
7. **IEC 61724-1 is still not obtained** (carried over). PR is labelled `iec_text_verified: false`, and no monitoring
   class is assigned.
8. **Debugging re-runs stop before Train.** After a manual Re-run the chain halts at Train, and pressing Re-run: Train
   registers a *new* site (the old one is never overwritten), which leaves two sites from one file until one is
   deleted by hand.
9. **The frozen site's fitted store points at a moved path.** The `derived_from` of `location` and `irradiance_kind`
   in `hit_2010/fitted_parameters.json` still says `artifacts/site_inference.json`, which now lives at
   `artifacts/sites/hit_2010/site_inference.json`. It was left unedited to keep the tracked store byte-identical.
