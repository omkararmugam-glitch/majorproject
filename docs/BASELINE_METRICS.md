# Baseline evidence | 17 December 2026

Reference commit f642668 plus the pre-existing working tree. Full pytest started against a separate snapshot before modifications. Windows Python 3.12.10, CPU thread caps 2/2/1 for OMP/MKL/OpenBLAS, HF and transformers offline, no .env. The copy has no Git metadata or personal activity DB. Full collection is separate from the focused regression run.

Focused run passed 105 tests with 14 warnings in 16.45 s. Command from project root

```
python -B -m pytest -q -p no:cacheprovider --disable-warnings --tb=short tests/test_sites_prediction.py tests/test_verification.py tests/test_tomorrow.py tests/test_month_ahead.py tests/test_solar_library.py tests/test_future_live.py tests/test_weather_client.py
```

|Evidence|Scope|
|---|---|
|1,403 unique catalog SHA-256 strings, 90,659 locations|kb/solar_library.csv and local solar_library.sqlite. Index counts do not grade answers.|
|BM25 88%, dense 72%, hybrid 85%, reranked 74% at rank 1|results/rag/retrieval/retrieval_eval.json. 100 items, 76 chunks, zero reviewed. Hit@5 was 99%, 99%, 99%, 100% respectively.|
|Historical Udaipur conditional 28.6815 W vs PVWatts 28.6950 W|Prior site status report v1.0.7. Difference interval crosses zero. ACCUMULATING. No new validation claim.|
|53.38 vs 46.72 kWh over 22 matched synthetic hours|Parent Forecast_test/Mentor_Demo_16_Dec archive. Prior result +14.25%. No extrapolation to real generation.|
|Python package check|Two environment conflicts recorded in REPOSITORY_AUDIT.md. No package changes.|

Prior development reports are historical evidence. Do not pool overlapping test runs. Check progress tracker for full-suite status.

## Completed baseline

The isolated pre-edit run took 1,639.90 s. Of 1,589 tests, 1,297 passed, 22 failed and 270 skipped. Pytest reported 128,239 warnings. See ../research/results/pytest_baseline.json for identifiers. Initial triage groups by observed symptom follow.

|Cases|Observation and next check|
|---|---|
|3|Copilot tab expectation, UTF-8 byte order mark during AST scanning and empty hourly cache fixture. Updated the checks to cover the current tabs, Python source decoding and valid plus invalid cache cases. All three now pass locally.|
|7|Dashboard data and control expectations, including missing low_w. Check actual UI state and forecast schema before changing tests.|
|8|Activity (2), upload, backend status, forecast and replay (2), site isolation and version chart. Inspect rendering and event handling separately.|
|2|API answer metadata and Git provenance. The isolated copy lacks Git metadata. Recheck provenance from the original tree.|
|2|Generated requirements and missing distribution pin. Review runtime versus optional dependencies in a clean environment.|

The focused post-edit checks passed 242 cases with 15 warnings in 36.58 s. A separate privacy run passed 7 in 0.51 s. The other 19 original failures remain unresolved. The broad baseline and the focused runs cover different workloads and cannot establish a speedup or a new full-suite pass rate.

## Later verification

See LOCAL_VALIDATION.md for follow-up results. Two legacy source provenance checks remain open after focused rechecks. All numbers above are preserved as historical evidence.
