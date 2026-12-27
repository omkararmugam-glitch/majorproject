# GridMind local validation | 17 December 2026

## What changed for a user

My Sites > Analysis displays unavailable coverage when bounds are absent. It keeps the interval unavailable during preparation and no longer assigns duplicate Streamlit IDs to evidence panels. Summary still opens separately from historical analysis. Upload registration leaves the expensive replay behind an explicit action.

My Sites > Verification > Comparisons now checks whether enabling weather reduced error. It compares the first available pair per target, lead band and model version with identical hourly issue cycles. An issue must precede its target. A rolling hour must finish before its meter reading can be accepted. Weather skill is 100 times (1 minus weather MAE divided by local MAE). A zero local MAE leaves skill undefined. The comparison includes zero-output hours. The two issues can differ by minutes. A small or selectively observed sample cannot establish general accuracy. A site without matched cycles gets a waiting message. The existing first-issue archive cannot reconstruct missing alternative runs.

## Measurements

Windows, Python 3.12, CPU only, approximately 16 GB installed. No live provider or browser. Peak working sets were 251 MiB for the extended benchmark and 304 MiB for navigation. These are per-process peaks.

|Workload|Result|Performance threshold|
|---|---|---|
|Metadata, 10 clients, 100 authenticated ASGI requests for hit_2010|p95 1435.88 ms before, 114.65 ms after, 141.80 ms on extended repeat. No invalid response or unauthorized success.|500 ms|
|720 simulated site hours, 30 warm calls|p95 0.86 ms. One cold calculation took 201 ms.|2000 ms warm|
|Synthetic one-year performance and anomaly screening, five passes|p95 260 ms|30 seconds|
|48 installed-library title searches|p95 59.41 ms|2000 ms|
|Eight offline routing cases repeated 20 times|p95 0.067 ms|1000 ms|
|Histogram boosting, extra trees, elastic net, direct and residual fits|Longest complete candidate experiment 1.06 s rounded up|600 s per candidate|
|Five synthetic estimator recovery drills with digest checks and identical predictions on 720 inputs|p95 42.45 ms rounded up|600 s|
|20 warm Streamlit AppTest page switches|p95 153 ms. Per-page p95 Data Hub 69 ms, My Sites 97 ms, Forecast 71 ms, Overview 157 ms.|2000 ms|
|Research screen|5.31 s OPSD and 6.56 s quantile follow-up, previous study|600 s|

The metadata path reads CV sidecars without loading the training stack. Both prediction and the API use the same selection function. A candidate with fewer paired folds cannot be promoted. The local metadata test excludes network transport, server startup and deployment middleware outside the ASGI app. The navigation run excludes page painting, uploads, weather calls and historical replay. Synthetic model recovery uses newly fitted local candidates and a temporary directory. It does not exercise production rollback. The title and routing probes are development checks. No independent evaluation or security gate was credited from these timings.

## Reproduction

Use the offline settings in research/REPRODUCIBILITY.md. From the project root run the following commands. The original pre-change run is preserved under research/results/local_before.json. Current runs include the additional retrieval and recovery work.

```powershell
python -B -m scripts.benchmark_local
python -B -m scripts.benchmark_navigation
python -B -m pytest -q -p no:cacheprovider --disable-warnings --tb=short tests/test_model_selection.py tests/test_api_access.py tests/test_api_contract.py tests/test_dashboard.py tests/test_backend_status.py tests/test_version_boundary_chart.py tests/test_forecast_physics_working.py tests/test_site_isolation.py tests/test_predict.py tests/test_prediction_v2.py tests/test_registry.py tests/test_rolling_worker.py tests/test_sites_prediction.py tests/test_static_sweeps.py tests/test_governance.py tests/test_weather_snapshot.py tests/test_research_ml.py tests/test_solar_advisory.py tests/test_research_retrieval.py tests/test_requirements_generated.py tests/test_activity.py
python -B -m pytest -q -p no:cacheprovider --disable-warnings --tb=short tests/test_rolling_comparison.py tests/test_verification.py tests/test_rolling_worker.py tests/test_sites_prediction.py tests/test_static_sweeps.py tests/test_overview.py tests/test_reports.py
```

The broader selection passed 129 tests with 1,674 warnings. After the comparison changes the second selection passed 60 tests with 14 warnings. The selections overlap. The upload and Findings pair passed separately. The original 22 baseline failures have 20 corresponding passing checks across focused runs. Tests were adapted to current navigation, explicit replay and one-run publication, so these are not identical historical test binaries. No complete post-change suite was run. The two remaining checks explicitly require the legacy fe35867 source and version string. The current tree has diverged. Neither check was waived.

## Release decision

Keep the active model and local-only deployment. The weighted evidence score is 59/100. P credit is limited to the measured workloads. Remaining work includes a fresh trace evaluation, independent multi-site forecast trials with archived issue-time weather, human-adjudicated retrieval and routing, labeled incidents, tenant and recovery drills, a usability study, and a clean CI run. See ENGINEERING_MATURITY_SCORECARD.md for acceptance criteria.

## Rolling issue integrity

The offline worker and My Sites now share a history extension rule. Append complete hourly power readings for the same site only when available at calculation time, newer than the uploaded record and strictly before the current hour. Original rows and subhourly histories remain unchanged. Scheduled snapshots include the input cutoff, last observation, schedule interval, time zone and retry budget.

The worker commits the active lease, job event, first issue and verification rows together. A worker with an expired or superseded lease cannot publish its computation. Retries record exception types only. Inspect rolling_events in the activity database for per-attempt history. The offline worker continues to require explicit startup. It uses no remote weather service.

Use restore_snapshot with require_integrity=True for new prospective evidence. The checksum covers issue identity, timestamps, settings and the forecast payload hash. The raw weather response, when available, is verified separately. This detects accidental changes and supplies no cryptographic proof against a database administrator. Older snapshots are readable with the default compatibility mode and report issue_verified=False. No old records have been rewritten.

```powershell
python -B -m pytest -q -p no:cacheprovider tests/test_rolling_worker.py tests/test_weather_snapshot.py tests/test_sites_prediction.py tests/test_verify_pvdaq.py
```

The [focused run](../research/results/rolling_integrity.json) includes a synthetic Asia/Kolkata worker replay with all 720 hourly values and simulated lease takeover and transaction failure. These tests do not measure long-term prospective accuracy or a deployed scheduler.

A separate offline process drill passed with `python -B -m pytest -q -p no:cacheprovider tests/test_worker_restart.py`. After an abandoned claim, the first fresh process respected the outstanding lease. The second took over after expiry. The third restarted from a SQLite backup and skipped the completed job. All 720 UTC targets and their values agreed with the strict snapshot replay. This drill used temporary files, generated power and a controlled clock.
