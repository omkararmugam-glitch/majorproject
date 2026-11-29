# Part A audit: the baseline before any change

Taken on branch `audit-finish`, cut from `production` at `7a3de71`, before any file was changed. `master` (`13d3559`)
is untouched.

**D1 at the start.** The evaluated site's cleaned output is `data/processed/clean_dataset.parquet`.

- SHA-256: `2d3141b60aadecde86fa3a71f77bd91fead43ed725f95038156294a11d673a44`
- This equals `committed_file_sha256` in `artifacts/automatic/frozen_equivalence.json` and in
  `artifacts/cleaning/equivalence_baseline.json`.
- `artifacts/evaluation/` tree hash (sorted per-file SHA-256, then hashed):
  `888c061f3cede6ecefb78dac9133d7ed8e5016a417315a13c2870fbf55b533cc`.

Legend:

- **holds**: the contract is met as written.
- **partial**: some of it is met; the gap is named.
- **absent**: not built.

## Part B

| item | state | where it lives / what is missing |
|---|---|---|
| B1 artifacts namespaced per site | **partial** | Models, site.json, fitted store, figures and reports are under `artifacts/sites/<site_id>/` (`src/registry.py::site_dir`, moved with SHA-256 in `artifacts/sites/MOVE_SHA256.json`). **Gap:** results JSON. `src/registry.py::results_dir` returns the flat `artifacts/results/` for the frozen site and `artifacts/results/sites/<id>/` for every other site. `src/models.py::RESULTS_DIR`, `src/tier2.py`, `src/predict.py::_persistence_by_regime`, `src/physics_model.py` and `src/learning_curve.py` read that bare path. `artifacts/site_inference.json` is site-specific data at the top level. |
| B2 ActiveContext required | **holds** | `src/context.py`, `ActiveContext` with all eleven fields. `require()` raises `NoActiveContext`. `src/answer.py::run_tool` and `src/data_query.py::run` raise without one. `src/registry.py::_sid` raises `NoSite`. Contamination test: `tests/test_site_isolation.py`, asserting on the eight sentinels. It failed in `1f1af01` and passed from `e8d5fdc`. |
| B3 every number classified | **holds, one stray** | PHYSICS `src/physics.py`. CONFIG `src/config.py`. FITTED `artifacts/sites/<id>/fitted_parameters.json` (`src/fitted.py`; `get()` on an absent parameter raises `MissingFitted`). Cross-dataset test: `tests/test_no_default_site.py::test_fitted_parameters_cannot_cross_datasets`. **Stray:** `app/components/upload_chain.py::SECONDS_PER_1000_ROWS = 479 / 18.581` is a timing measured on the frozen dataset, sitting in UI code. It is used for every upload's estimate. |
| B4 physics quality limits | **holds** | `src/physics.py` holds the BSRN tables, page-cited. `src/qc.py` runs them through pvanalytics QCRad. `Sa` and `θz` come from pvlib. The −4 lower bound, closure and diffuse-ratio checks are there, recorded as could-not-run without components. POA versus GHI comes from irradiance kind detection. The DNI 0.2 exponent is verified (`tests/test_physics_standards.py`). |
| B5 ingestion graph | **holds** | `src/ingestion/graph.py`, LangGraph, INSPECT→PLAN→EXECUTE→ASSESS→(ADAPT\|REPORT). ASSESS is the one conditional edge, with `GRAPH_MAX_RETRIES = 1`. All five ASSESS rows are implemented. |
| B6 capability ladders | **holds** | `src/ingestion/ladders.py`: capacity, location, irradiance type, temperature coefficient, daylight window. The model ladder is in `src/ingestion/train.py`. Check states are ran / not applicable / could not run / suppressed. |
| B7 five refusals only | **holds** | `src/ingestion/graph.py::REFUSALS`. `tests/test_ingestion_graph.py::test_refusals_are_the_five_and_only_the_five`. |

## Part C

| item | state | where it lives / what is missing |
|---|---|---|
| C1 delete site onboarding | **absent** | Sites still has **Add a site** with *Register by location* (`app/components/live_sites.py::register_view`, country field and place search) and *Estimate a plant with no data* (`app/components/tools.py::estimate_site_view`, `src/site_estimate.py`, `api/routes/estimate.py`). It also has *Train on measured data*. Geocoding is in `src/weather/client.py::geocode`, `src/site_estimate.py::geocode` and `src/site_state.py::register_live_site`. `artifacts/sites/pune_demo/` exists, with a typed capacity. `scripts/live_sites/demo_site.py` creates it. |
| C2 the chain runs itself | **absent** | `app/components/upload_chain.py`: every step is a button, and Train is a form. `st.status` with an elapsed-time display already exists for training. |
| C3 pick the right sheet | **absent** | `app/app_pages/data.py` defaults the sheet to `CFG.SHEET_NAME` ("HIT") or index 0. On `SYNTHETIC_ambiguous_test.xlsx` that is `READ_ME`, a one-column readme. No header-row search exists for CSV preambles. |
| C4 two prediction surfaces | **holds** | Performance model on Models, forecast on Sites. `tests/test_site_isolation.py::test_performance_model_and_forecast_never_share_a_page`. Hard out-of-domain renders no number (`app/components/prediction_card.py`). |
| C5 self-description | **holds** | `app/components/self_description.py`, on Data (Detect), Models and Sites. |
| C6 automatic registration | **partial** | `src/ingestion/train.py::train_and_register` writes site.json from the derived values. **Gaps:** the site id and name are typed into a form, a separate Register button follows, and site.json carries no per-field read / fitted / inferred record with method and confidence. The fields cannot be edited afterwards. |
| C7 replay archive | **holds** | `app/components/activity.py` holds the `forecasts` table: append-only triggers, `horizon_min` CHECK-derived, `mode` column, unique per (issue, target, model version, tier). The scheduler (`app/components/scheduler.py`) calls the model directly with an injected clock. Replay: 9,324 rows. |
| C8 hour / day / week views | **holds** | `app/components/aggregates.py` computes at read time. Conformal intervals are calibrated per granularity on aggregate residuals, with A7 abstention. The caveat is derived per site. |
| C9 verified summary | **holds** (worked example on SYNTHETIC rows only) | `app/components/summary.py`, `app/components/window_evidence.py` → `src.answer.answer`. Cached by window. |
| C10 live weather | **holds** | `src/weather/client.py`: azimuth converters, `averaging` with no default, UTC, sub-hourly flag, cache and a daily ceiling that refuses. A live forecast carries no expected error (`src/targets.py`). |

## Part D

| item | state | where |
|---|---|---|
| D1 frozen output byte-identical | **holds** | `src/cleaning/equivalence.py::rerun_frozen`. Hash as above. |
| D2 contamination test | **holds** | `tests/test_site_isolation.py` (fail `1f1af01`, pass `e8d5fdc`) |

## Inputs for the uploads

- `SYNTHETIC_ambiguous_test.xlsx`: in `tests/fixtures/` and `~/Downloads/`, byte-identical. Sheets: `READ_ME`
  (7×1), `data` (342×13), `ANSWER_KEY` (22×4).
- `SYNTHETIC_holdout_test.xlsx`: **not found** on this machine (Downloads, Documents, Desktop, OneDrive searched).

## Work this audit implies

B1 (results move), B3 (the timing stray), C1, C2, C3, C6. Then a real-archive C9 worked example, and the report.
