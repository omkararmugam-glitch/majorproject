# GridMind development ledger

Session opened 17 December 2026. See BASELINE_METRICS.md for exact commands. Run identifiers and files are local to solar-prediction.

|ID|Phase and task|Status|Files and tests|Result and resources|Blocker and next action|
|---|---|---|---|---|---|
|A00|0 inventory and rubric|IMPLEMENTED|docs audit, roadmap, architecture, baseline, tracker, scorecard. No code tests added.|580 files hashed. Python CPU snapshot, no model changes.|Initial groups in BASELINE_METRICS.md.|
|A01|0 baseline|TESTED|Existing pytest suite and focused selection|105 focused passes in 16.45s. Isolated snapshot.|1297 passed, 22 failed, 270 skipped. See A02.|
|R01|8 public data screening|TESTED|OPSD 2020-04-15 hourly CSV|38,454 time rows, nine PV channels. Public download in temporary storage.|Interpolation markers excluded. See research/RESULTS.md.|
|F09|9 replacement frontend|DEFERRED|No UI changes|No new resource use|Requires stable backend contracts and acceptance gates.|

## Engineering increments

Status describes the named increment only. Tests overlap. A separate archive in research/results holds the study outputs. The baseline copy and logs are under %TEMP%/gm_baseline_f642668_17dec. No paid calls or live model changes were required.

|ID|Phase and task|Status|Files and tests|Result and resources|Blocker and next action|
|---|---|---|---|---|---|
|M11|1 candidate and residual engine|TESTED|src/research_ml.py, scripts/research_site.py, test_research_ml.py|107 passes including focused baseline. Synthetic residual MAE 14.98 W. CPU, single thread.|524 raw limit violations. Compare with trained AC conversion before review.|
|M12|1 Optuna|TESTED|scripts/research_tune.py, test_research_tune.py|4 development trials, one pruned. 17.94 W best development MAE. Isolated optional packages.|No final score or promotion. Evaluate on independent inputs.|
|F21|2 native forecast controls|FAILED_EXPERIMENT|src/forward_study.py, scripts/research_opsd.py, test_forward_study.py|23 tests passed with related suites. 81 comparisons, +0.00540 kWh average MAE for adaptive. 5.31 s wall.|Keep existing behavior. Test reporting delay and seasonal stability.|
|F22|2 issue archive and worker|TESTED|outlook_archive.py, verification.py, site_outlook.py, src/weather/client.py, scripts/rolling_worker.py, tests/test_rolling_worker.py and test_weather_snapshot.py|26 related passes before metadata addition. Two real CLI process launches on isolated DB produced one snapshot and 720 values. CPU local only.|Provider issue time absent. Worker uses offline history only. Add stale-weather policy, inspect DB growth.|
|F23|2 quantile screen|TESTED|scripts/research_quantiles.py and test_quantile_study.py|6.56 s wall, 24-hour direct, empirical 89.07% for nominal 80%.|Check daylight calibration and season splits.|
|K31|3 full-index diagnostics|TESTED|scripts/research_retrieval.py, test_research_retrieval.py, tests/test_copilot_tools.py|59 passed and one stale tab assertion. Added Solar Library to exact expectation. Rerun 60 passed. Mean title search 25.5 ms.|Human review required, no production ranking change.|
|G41|4 existing router benchmark|TESTED|scripts/research_ops.py and existing test_copilot_tools.py|8/8 authored cases matched offline plans. No answer generation, no LLM calls.|Independent tool argument and completion review. MCP deferred pending authorization.|
|S51|5 advisory physics and screening|TESTED|src/solar_advisory.py, tests/test_solar_advisory.py|9 joint checks in 3.25 s. Weather scenario, gap and prior-only review signal.|No fault labels. Validate meter alignment and false positives.|
|B61|6 local HTTP policy|TESTED|api/access.py, api/main.py, src/registry.py, tests/test_api_access.py|33 joint passes. 40 health checks, 0 errors, 204.85 MiB max sampled process RSS.|No public release. Cover UI identity and real endpoint load.|
|O71|7 evidence and drift|TESTED|src/research_governance.py, tests/test_governance.py, results/manifest.json|Repeat scored arrays and v2 estimator bytes match. Registered champion unchanged.|No independent release evidence. Optional MLflow mirror still untested.|
|R81|8 studies and draft|IMPLEMENTED|research documentation, results and review sheet|Two solar and two RAG studies linked. 38,454 source rows and nine channels reviewed.|Expand literature, independent sites and blinded evidence.|
|P91|9 interface requirements|DEFERRED|docs/FRONTEND_CONTRACT.md|Current Streamlit retained, no client installed.|Acceptance gates remain open.|
|T10|10 focused release checks|TESTED|README, docs/RESEARCH_OPERATIONS.md and focused suites|237 passed, 15 warnings in 47.33 s before final estimator serialization adjustment.|Do not combine counts with baseline. Review failures and warning causes.|
|A02|0 baseline disposition|TESTED|research/results/pytest_baseline.json and docs/BASELINE_METRICS.md|1,589 collected in 1,639.90 s. Three failing cases now pass in targeted runs.|19 original cases still need confirmation.|
|F24|2 backup and recovery|TESTED|scripts/backup_activity.py and tests/test_rolling_worker.py|Local SQLite backup and restore checks in focused suite.|Rehearse recovery on an isolated larger copy before deployment.|
|T11|10 local regression|TESTED|tests/test_static_sweeps.py, tests/test_privacy.py and commands in research/REPRODUCIBILITY.md|242 passed in 36.58 s, 15 warnings. Separate privacy suite 7 passed in 0.51 s. Ruff E9/F passed for selected modules.|No full post-edit rerun. Release blocked.|

## 17 December follow-up

|ID|Status|Evidence|Remaining work|
|---|---|---|---|
|T12|TESTED|Dashboard bounds, independent finding expanders and current navigation. Upload and Findings passed together in 170.44 seconds. Updated generated pins. 129 related checks passed in 175.30 seconds.|Two Phase 7 provenance guards remain unresolved.|
|B62|TESTED|Shared model selection in src/model_selection.py and API metadata. Incomplete folds rejected and retraining clears choice cache. Matched benchmark p95 fell from 1436 to 115 ms.|Measure an actual deployed service before making production claims.|
|F25|TESTED|app/components/verification.py and tests/test_rolling_comparison.py. 60 checks passed in 61.02 seconds. Includes comparison, forecast, reports and archive tests.|Wait for matched field data before ranking products.|
|R82|TESTED|scripts/benchmark_local.py and scripts/benchmark_navigation.py. See LOCAL_VALIDATION.md for workload details and scores.|External evaluation, release safety and CI remain open.|

## Independent data and repeatability

|ID|Status|Work and evidence|Next decision|
|---|---|---|---|
|ML13|TESTED|scripts/research_pvdaq.py, src/forward_study.py, tests/test_pvdaq_transfer.py. 95,458 matched pairs. Three measured installations. Original and corrected runs preserved.|No promotion. Daily repetition won one Colorado comparison.|
|F26|TESTED|src/site_outlook.py and app/components/site_outlook.py plus archive metadata. Three-day low daytime production notice and missing data tests.|Review with verified incidents.|
|B63|TESTED|api/access.py, api/deps.py, src/predict.py and scripts/validate_service.py. 300 mixed requests, 10 concurrent clients and one model load. Tests cover retries and site separation.|Transport, UI permissions and production recovery remain.|
|G42|TESTED|gridmind_rag/data_agent.py, collection.py and scripts/evaluate_routes.py. 49/50 exact plans, 48/50 expected arguments.|Freeze a new, human-reviewed holdout.|
|O72|TESTED|src/research_ml.py, scripts/replay_manifest.py, scripts/ci/research_smoke.py and CI job. Independent environment matched v2 plus 12 PVDAQ results. 20 local smoke tests passed.|Hosted CI unverified.|
|T13|TESTED|176 and 103 passing checks in overlapping selections. 204 distinct cases. See research/results/validation_checks.json.|Two historical guards unresolved. No full-suite rerun.|

|F24|TESTED|scripts/pvdaq_seasonal.py and research/PVDAQ_2023_RESULTS.md. Reproduced all 12 comparisons. Signed meter and inverter check included.|8 calibration passes and 7 baseline wins. No model promotion.|
|U14|TESTED|src/solar.py and src/ingestion/ladders.py share sky calculations. Ingestion records signed counts and Data Hub warns. 103 upload, repair and recovery cases passed.|Geometry scan median 0.51 s from 2.64 s. End-to-end registration still expensive.|
|O73|TESTED|scripts/recovery_drill.py. Research bundle corruption refused and verified previous bytes restored in a temporary directory.|Live registry recovery remains open.|
|T14|TESTED|Pinned Windows environment, strict manual workflow and aggregate counts. 29 smoke cases passed locally. See RELEASE_REVIEW.md.|Historical identity checks block release.|

|O74|TESTED|scripts/verify_pvdaq.py and tests/test_verify_pvdaq.py. 112 files fingerprinted, 24 records verified, 2 tests passed.|Same-host verification. Preserve historical API provenance.|
|U15|TESTED|research/results/upload_sampling.json. Registration followed by separately requested historical analysis passed in 287.65 s combined.|Most sampled training stacks were model fitting. Reducing XGBoost workers altered predictions. Kept existing configuration.|

|F25|TESTED|scripts/rolling_worker.py and app/components/outlook_archive.py, verification.py and site_outlook.py. 21 checks including worker recovery, feedback and strict archive reads passed. See research/results/rolling_integrity.json.|Cold restart drill also passed separately in 13.32 s with three subprocesses. Prospective observations remain. No service installed.|

|B64|TESTED|18 December. Read-only job history with explicit bearer scope, revision-aware model cache, input check preloading. 68 focused tests passed. Loopback cold and preloaded runs each matched 300/300 responses and six recovery checks. See RESEARCH_OPERATIONS.md.|Deployment, long-running load and browser isolation remain open.|
|O75|TESTED|Replayed all 24 PVDAQ cases after cache changes. See research/results/pvdaq_snapshot_18dec.json.|No external replication or API reference change.|

## Resume here

Preserve fe35867 as the original evaluated reference. Run a separately versioned evaluation on a reviewed current source snapshot, then check its provenance alongside the historical run. Obtain independent labels and fresh held-out plant measurements before evaluating a new candidate. See RELEASE_REVIEW.md.
