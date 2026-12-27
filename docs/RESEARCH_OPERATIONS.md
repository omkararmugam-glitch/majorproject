# Experimental operations and release boundaries

Review docs/REPOSITORY_AUDIT.md, research/REPRODUCIBILITY.md and docs/ENGINEERING_MATURITY_SCORECARD.md before enabling anything outside local evaluation. The application remains Streamlit. No service, model replacement or scheduled task was installed.

## Browser-independent rolling worker

From the repository root create a UTF-8 JSON configuration with a list of objects like the example below. Select a registered site with geographic coordinates, timezone and enough clean hourly production. Keep configuration and data private.

```json
[{"site":"01_upload_synthetic_udaipur_4c22c9b0","every_hours":1,"attempts":3}]
```

```powershell
$env:SOLAR_ACTIVITY_DB = Join-Path $env:TEMP 'gridmind_worker_sandbox.sqlite'
python -B -m scripts.rolling_worker jobs.json --once
python -B -m scripts.rolling_worker jobs.json
```

Use a separate PowerShell session. The first form handles the current slot and exits. The second checks once a minute until stopped with Ctrl+C. The test override above intentionally separates writes. Sharing a production database requires an explicit local choice and a verified backup. The worker uses registered production and solar position only. It does not call weather, start Streamlit, mutate a model, or replay past issue times on restart. The interactive profile can incorporate newly matched meter readings, while this worker currently reads the registered clean file only.

One-hour jobs use absolute future-hour slots. Longer intervals divide 24 and use the site's wall-clock blocks. Duplicate site configurations with different intervals are unsupported. Each job keeps last state, lease and attempt count. Failed jobs wait two minutes. A lost worker's ten-minute lease can expire. No synthetic catch-up. Lease expiry during unusually long computation can duplicate work. Issuance keys and a write transaction protect archived values. An OS-level service manager and long-duration recovery experiment remain pending.

## Storage, errors and recovery

The existing activity DB retains first-issued values by horizon band. Rolling saves now add rolling_issues, rolling_weather and rolling_jobs in the same SQLite file. Compressed UTC series preserve input columns, source, kWh and experimental bounds. Response data is captured for the interactive forecast when returned by the weather client. Decoded JSON is stored by digest. A missing provider issue timestamp remains null. Read time may be a cache read. Seasonal reanalysis and manually supplied weather are separate and lack a full response snapshot. The same slot/version/mode keeps the first snapshot even if values later change. Old issues cannot be reconstructed from missing data.

These records can include sensitive site and weather information. Restrict DB and backup access. To test recovery run python -m scripts.backup_activity with an unused destination path. It uses sqlite3.Connection.backup and checks SQLite integrity. Compare row counts before any recovery. The internal restore_snapshot reader verifies the stored payload digest and linked weather digest before reconstructing a time series. Start a separate process using SOLAR_ACTIVITY_DB pointing at the copy. Never overwrite a running DB. Schema creation is additive. Backup and retention automation remains pending.

## Optional FastAPI authorization

Local compatibility mode is unchanged when GRIDMIND_ACCESS_POLICY is absent. When configured, supply a JSON object via a protected process environment mapping each random token's lowercase SHA-256 hex digest to an object with role admin or reader. Reader entries also include a sites array of explicit alphanumeric, underscore or hyphen identifiers. Bearer tokens must be 32 to 256 URL-safe characters. Use a high-entropy random machine token such as secrets.token_urlsafe(32). Do not use human passwords. Keep credentials outside Git and logs. An empty or invalid policy denies service.

A reader can GET an authorized /api/v1/sites/{id} or /sites/{id}. Adding the boolean field job_history=true grants read access to rolling job events for those same sites. Admin has full HTTP access including monitoring. Requests without valid bearer credentials are denied when configured. This includes health checks and docs, so the existing deployment probe configuration needs adaptation before any shared rollout. The UI imports domain code directly and is outside the HTTP policy. No claim of tenant isolation, managed identities or production readiness. Keep the application local.

## Research controls and troubleshooting

The review function in src/research_governance.py returns blockers. It cannot promote models. A candidate requires independent evidence, identical sample identity, improvement and resource checks. The existing active registry does not use the optional MLflow adapter. Local monitoring computes median shift relative to reference IQR, out-of-range frequency and missingness. Use matching daylight and season strata. A constant reference has no interpretable IQR.

If weather is missing check permission, location and compatible model features. Check local units before accepting forecast inputs. The offline worker never requests coordinates externally. For an existing output path choose a fresh run ID. For failed API auth check the server-side policy, role and approved site without displaying tokens. Do not modify existing reference artifacts to make tests pass.

## Rolling job history

GET `/api/v1/sites/{site_id}/jobs?limit=25&offset=0` returns the site's rolling worker events in insertion order. Supply a bearer token with administrator access or the explicitly scoped reader permission above. The route requires a configured policy even in local mode. Follow next_offset until null. Limits range from 1 through 100. Only slot, version, attempt, state and UTC event time are returned. Missing job tables produce an empty history. A database read failure yields HTTP 503 and does not trigger database replacement. The API exposes no job submission or mutation operation.

Model cache entries include the site, model, paths and both files' filesystem revision information. A change during a successful deserialization raises a retryable error for prediction routes. This guards against stale entries across processes. It does not make separate writer operations atomic or validate the origin of serialized objects. Keep model directories restricted to trusted writers.

## Local HTTP experiment

Run each command in a fresh process from the project root with the full locked environment and bundled hit_2010 site.

```powershell
python -B -m scripts.validate_service --loopback
python -B -m scripts.validate_service --loopback --preload
```

The harness uses randomly generated credentials and system-assigned ports on 127.0.0.1. It turns off proxy forwarding and client environment proxies. Only the test process receives the temporary policy and activity DB. Model inference uses local files. No weather or LLM requests are required. After the timed burst two fresh listeners in the same process read an isolated activity DB and a SQLite backup. Each verifies an unauthenticated denial, a cross-site denial and an authorized read.

Ten concurrent clients each make 30 requests. The stopwatch starts after all clients are constructed. It ends after the last response check. Errors include wrong authorization outcomes, content mismatches, absent request IDs and missing private cache policy. This workload includes 100 expected denials and 200 permitted requests split equally between site metadata and conditional inference. Preload covers the conditional model and physical input checks. Full application lifespan, TLS, remote networks, sustained saturation and browser isolation are outside the experiment.

|Windows run|Requests/s|Metadata p95 ms|Inference p95 ms|Allowed p99 ms|Errors|
|---|---:|---:|---:|---:|---:|
|[Cold](../research/results/loopback_burst_cold_18dec.json)|75.7|44.5|3149.0|3199.6|0/300|
|[Preloaded](../research/results/loopback_burst_18dec.json)|338.8|42.8|41.0|56.0|0/300|

The preloaded run spent 3.62 seconds loading the model and 1.05 seconds initializing input checks before timing requests. Peak process working set was 274,034,688 bytes. These are two single runs. Earlier loopback files included concurrent client initialization in latency measurements. Treat them as diagnostic records only. [Focused regressions](../research/results/backend_validation_18dec.json) passed in a separate run.
