# Local experiment results | 17 December 2026

## Conditional Udaipur experiment, synthetic

The 5,760 hourly rows split into 3,456 fit, 1,152 selection and 1,152 final rows. No rows failed the input screen. The last block begins 29 October 2026. Temperature and irradiance are concurrent. The 10 kW PVWatts DC control is compared with synthetic AC power, with no fitted inverter or system-loss correction. Residual improvements may therefore reflect a systematic conversion offset.

|Variant|MAE W|RMSE W|Bias W|Daylight MAE W|Paired MAE difference vs physics, 95% interval W|
|---|---:|---:|---:|---:|---|
|Physics|67.97|120.07|67.15|154.14|reference|
|Histogram boosting|31.08|60.59|-23.41|70.47|-40.57 to -33.12|
|Physics + residual|14.98|28.23|4.32|33.97|-58.45 to -47.40|
|Selected mixture|20.60|39.01|-5.30|46.73|-52.25 to -42.48|

Validation chose 80% direct ML. The unconstrained residual output breached physical limits on 524 final rows before correction. The result cannot justify replacing a registered model. An independent four-trial tuning smoke check completed three trials and pruned one. Its best development MAE was 17.94 W. No final rescoring. See [conditional evidence](results/conditional.json) and [tuning record](results/tuning.json).

## Public hourly meter backtest

OPSD, nine PV channels and nine lead times. Across 81 channel-lead combinations, 268,739 of 269,334 scheduled pairs had an observation and all controls. Repeated targets across leads are counted separately. Equal-weight averages of per-channel errors in kWh per hourly interval follow.

|Lead h|Fixed MAE|Adaptive MAE|Empirical 90% coverage|
|---:|---:|---:|---:|
|1|0.4072|0.4093|86.83%|
|3|0.4076|0.4098|86.83%|
|6|0.4081|0.4102|86.83%|
|12|0.4074|0.4095|86.84%|
|24|0.4078|0.4096|86.91%|
|48|0.4404|0.4433|87.12%|
|168|0.4926|0.4914|87.78%|
|336|0.5201|0.5351|87.37%|
|720|0.6029|0.6245|87.69%|

Adaptive won 28 of 81 comparisons. Mean MAE increased from 0.45489 to 0.46029 kWh. Mean interval coverage was 87.13%. At 24 hours the industrial3 roof was covered only 64.40% of the time. Retain the failure. No production blend or uncertainty settings changed. [Full results](results/opsd_hourly.csv).

## Quantile follow-up

A separate 24-hour-lead screen used three histogram boosting models at P10, P50 and P90. Inputs include issued lags, 24-hour rolling statistics and cyclical UTC time. Fit before the 65% boundary. Use the next block for widening only, then evaluate after the 80% issue boundary. The previously inspected period is reused. Quantiles were rearranged to prevent crossing. Average pinball losses were 0.07925, 0.21859 and 0.11719 kWh. The middle 80% interval covered 89.07% including nights with mean width 1.286 kWh. The one-sided widening rule added zero on all channels. This is overcoverage and requires daylight and seasonal analysis. No calibration claim. [Quantile results](results/opsd_quantiles.csv).

## Retrieval and agents

The historic hybrid-to-reranker top result changed from correct to incorrect on 18 items and the reverse on seven. Factual and numerical groups each lost seven and recovered two. Version questions lost three and recovered one. Multi-source gained two and lost one. Score shifts alone cannot identify the cause. Inspect the [lost question IDs](results/retrieval_17dec/summary.json) against gold clauses and distractors before changing ranking.

The full SQLite index returned the source document first on 48 of 48 title-prefix probes, with 25.5 ms mean search time. These are intentionally easy identity checks, six per topic, with automatic labels. No independent QA conclusion. Eight written development scenarios matched the expected offline route and tool selection. No paid model invocation or end-to-end answer grading. See [operations sample](results/ops.json).

## Runtime

A four-client in-process ASGI sample made 40 health requests, zero errors. Throughput 18.96 per second. Latency p50/p95/p99 was 28.46/1815.04/1850.23 ms. Sampled process RSS peaked at 204.85 MiB. Client construction and cold startup were included and a separate full test process was active. No inference throughput claim. Repeat cold and warm runs independently on the target host.

## Repeatability check

Repeated fitting reproduced the paired CSV and metrics exactly. The first estimator bundle included elapsed times, causing byte differences. Timing and held-out results were moved outside the serialized estimator. Two new runs with the same inputs then produced identical estimator bytes and matched the original scores. The original bundle remains untouched. The new local bundle is in artifacts/research/udaipur_bundle_v2. This same-machine result does not establish portability.

## Further measured data

See [three-site transfer results](PVDAQ_RESULTS.md) for the measured-meter study and [validation update](../docs/VALIDATION_UPDATE.md) for service evaluation and isolated rebuild results.
