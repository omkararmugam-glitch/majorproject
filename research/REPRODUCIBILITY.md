# Reproduction notes

Use Windows PowerShell at solar-prediction. Python 3.12.10. Start with the existing environment or follow docs/REPRODUCIBILITY.md. Research commands use CPU. The optional tuning run used optuna 4.3.0 and colorlog 6.9.0 isolated in a temporary directory. Install optional packages in a separate environment for future use. MLflow and CatBoost are optional and unverified. Fresh output paths are mandatory. Preserve previous studies.

```powershell
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$site='01_upload_synthetic_udaipur_4c22c9b0'
python -B -m scripts.research_site $site artifacts/research/replay_site --capacity-w 10000 --gamma -0.0035 --origin synthetic --night-zero
python -B -m scripts.research_tune $site artifacts/research/replay_tune --capacity-w 10000 --gamma -0.0035 --trials 4
$csv=Join-Path $env:TEMP 'gm_baseline_f642668_17dec/household_data_60min_singleindex.csv'
python -B -m scripts.research_opsd $csv artifacts/research/replay_meter.csv
python -B -m scripts.research_quantiles $csv artifacts/research/replay_quantiles.csv
python -B -m scripts.research_retrieval artifacts/research/replay_search
python -B -m scripts.research_ops artifacts/research/replay_ops.json
python -B -m pytest -q -p no:cacheprovider tests/test_research_ml.py tests/test_quantile_study.py tests/test_research_tune.py tests/test_forward_study.py tests/test_rolling_worker.py tests/test_weather_snapshot.py tests/test_research_retrieval.py tests/test_api_access.py tests/test_governance.py tests/test_solar_advisory.py
```

If the temporary CSV has expired, download the exact version linked in DATASET_INVENTORY.md and set $csv to its location. The script checks its hash. OPSD needs no registered site. Site experiments require the same registered cleaned workbook. Solar search requires the local library. Run the ASGI benchmark against the default local configuration. Do not use real credentials in fixtures. Timings vary. Compare the metrics and fingerprints rather than expecting identical timestamps or model serialization across Python versions.

The result manifest identifies output files, versions and artifact digests. The pre-change inventory under results/baseline_source.json contains source and documentation hashes only. No private data or model executable is included in the tracked results.

## Regression commands

Run the first command only in the isolated pre-edit snapshot described in docs/BASELINE_METRICS.md. Run the remaining commands in the updated project root with the same offline settings. Keep test databases separate from user activity.

```powershell
python -B -m pytest -q -p no:cacheprovider --disable-warnings --tb=short --junitxml=../baseline.xml
python -B -m pytest -q -p no:cacheprovider --disable-warnings --tb=short tests/test_api_access.py tests/test_weather_snapshot.py tests/test_research_tune.py tests/test_rolling_worker.py tests/test_solar_advisory.py tests/test_research_retrieval.py tests/test_forward_study.py tests/test_research_ml.py tests/test_quantile_study.py tests/test_governance.py tests/test_sites_prediction.py tests/test_verification.py tests/test_tomorrow.py tests/test_month_ahead.py tests/test_solar_library.py tests/test_future_live.py tests/test_weather_client.py tests/test_api_contract.py tests/test_gridmind_safety.py tests/test_copilot_tools.py tests/test_registry.py tests/test_reports.py tests/test_site_reliability.py tests/test_overview.py tests/test_static_sweeps.py
python -B -m pytest -q -p no:cacheprovider --disable-warnings --tb=short tests/test_privacy.py
```

## Independent transfer and service checks

Use the thread settings above. The six public inputs listed in the table can be saved in a single directory, here called $meters. The SHA-256 values in scripts/pvdaq_hashes.json are checked before analysis. Two additional hashes there document the screened-out Hawaii channel. No output path may overwrite a completed study.

|Source|Data file|Metadata|
|---|---|---|
|2107|[2107_meter_15m_data.csv](https://oedi-data-lake.s3.amazonaws.com/pvdaq/2023-solar-data-prize/2107_OEDI/data/2107_meter_15m_data.csv)|[2107_system_metadata.json](https://oedi-data-lake.s3.amazonaws.com/pvdaq/2023-solar-data-prize/2107_OEDI/metadata/2107_system_metadata.json)|
|9068|[9068_meter_data_20240101_20250430.csv](https://oedi-data-lake.s3.amazonaws.com/pvdaq/2023-solar-data-prize/9068_OEDI/data/9068_meter_data_20240101_20250430.csv)|[9068_system_metadata.json](https://oedi-data-lake.s3.amazonaws.com/pvdaq/2023-solar-data-prize/9068_OEDI/metadata/9068_system_metadata.json)|
|9069|[9069_meter_data.csv](https://oedi-data-lake.s3.amazonaws.com/pvdaq/2023-solar-data-prize/9069_OEDI/data/9069_meter_data.csv)|[9069_system_metadata.json](https://oedi-data-lake.s3.amazonaws.com/pvdaq/2023-solar-data-prize/9069_OEDI/metadata/9069_system_metadata.json)|

In the original project environment, use the project root and the existing demo data. The service probe is in-process and uses temporary credentials. Only aggregate output is printed.

```powershell
python -B -m scripts.validate_service
python -B -m scripts.evaluate_routes data/eval_agent/items.jsonl artifacts/research/route_repeat.json
python -B -m scripts.review_workbook artifacts/research/reviewer_copy.xlsx
python -B -m pytest -q -p no:cacheprovider --disable-warnings --tb=short tests/test_model_concurrency.py tests/test_pvdaq_transfer.py tests/test_forward_study.py tests/test_api_access.py tests/test_api_contract.py tests/test_predict.py tests/test_prediction_v2.py tests/test_sites_prediction.py tests/test_rolling_worker.py tests/test_verification.py tests/test_rolling_comparison.py tests/test_weather_snapshot.py tests/test_governance.py tests/test_static_sweeps.py tests/test_solar_advisory.py tests/test_model_selection.py tests/test_requirements_generated.py tests/test_research_ml.py tests/test_replay_manifest.py tests/test_output_review.py tests/test_overview.py tests/test_dashboard.py tests/test_solar_library.py tests/test_copilot_tools.py tests/test_gridmind_safety.py
python -B -m pytest -q -p no:cacheprovider --disable-warnings --tb=short tests/test_route_evaluation.py tests/test_gridmind_reference.py tests/test_copilot_tools.py tests/test_gridmind_safety.py tests/test_solar_library.py tests/test_api_access.py tests/test_model_concurrency.py tests/test_static_sweeps.py tests/test_requirements_generated.py
```

Create a new Windows research environment with Python 3.12.10 for the isolated run. The manifest replay needs the original synthetic site in the local registry. The PVDAQ run requires the six downloaded files. The smoke tests require neither.

```powershell
$meters=Join-Path $env:TEMP 'gm_pvdaq_17dec'
$work=Join-Path $env:TEMP ('gm-study-' + [guid]::NewGuid())
python -m venv $work
$py=Join-Path $work 'Scripts/python.exe'
& $py -m pip --isolated install --only-binary=:all: -r research/replay-requirements.txt
& $py -m pip check
& $py -B scripts/ci/research_smoke.py
& $py -B -m scripts.replay_manifest
& $py -B -m scripts.research_pvdaq $meters (Join-Path $work 'aligned.json')
```

Compare records against research/results/pvdaq_aligned.json. Runtime seconds vary. The old pvdaq_transfer.json used misaligned lag controls and is superseded. Historical routes50.json predates the planner fixes. routes50_after.json captures the intermediate run and routes50_final.json is current.

## Seasonal holdout and local recovery

Use the same environment and data folder as above. Include both Colorado inverter files from the [historical archive](https://oedi-data-lake.s3.amazonaws.com/pvdaq/2023-solar-data-prize/9068_OEDI/data/9068_ac_power_data.csv) and [2024-25 extension](https://oedi-data-lake.s3.amazonaws.com/pvdaq/2023-solar-data-prize/9068_OEDI/data/9068_ac_power_data_20240101_20250430.csv). The script checks SHA-256, channel identity, units and scaling before scoring. Supply a fresh output path.

```powershell
& $py -B -m scripts.pvdaq_seasonal $meters (Join-Path $work 'seasonal.json')
& $py -B -m scripts.recovery_drill
```

Compare records to results/pvdaq_2023.json and channel_check to results/colorado_signed_check.json. The recovery drill additionally needs both trusted local research bundles in artifacts/research (udaipur_17dec and udaipur_bundle_v2). It verifies the older bundle after a simulated damaged candidate in a temporary copy. It never deserializes a model or replaces a registered site.

To time the upload scan in the full app environment, run this from the repository root before and after the change. Compare the complete result dictionary and median duration.

```python
import pandas as pd,numpy as np,time,json,warnings
from src.ingestion.ladders import envelope_fit
t=pd.Series(pd.date_range('2024-06-01',periods=96*10,freq='15min'))
g=pd.Series(np.maximum(0,np.sin((t.dt.hour+t.dt.minute/60-6)*np.pi/12))*900)
runs=[]
with warnings.catch_warnings(record=True) as w:
 warnings.simplefilter('always',RuntimeWarning)
 for _ in range(3):
  start=time.perf_counter()
  result=envelope_fit(t,g,15)
  runs.append(time.perf_counter()-start)
print(json.dumps(dict(result=result,runs=runs,warnings=len(w))))
```

## Source-bound replay

From the project root with the pinned research environment and public data folder above, run the following command with an unused report path.

```powershell
& $py -B -m scripts.verify_pvdaq $meters (Join-Path $work 'verified-replay.json')
```

Compare snapshot_sha256 with research/results/pvdaq_snapshot_18dec.json. The previous pvdaq_snapshot.json and pvdaq_snapshot_cache_revision.json retain earlier source states. The report covers Python sources under src, the two benchmark programs and verifier, pinned package list, input checksum list and three reference outputs. Raw bytes include line endings. The verifier checks the source and reference fingerprint before and after both studies, validates installed versions and compares all 24 forecast records and the signed meter diagnostics. This local integrity check uses the saved benchmark references. Independent replication, human approval and API evaluation remain separate requirements.
