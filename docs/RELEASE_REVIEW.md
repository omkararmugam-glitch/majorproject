# GridMind AI | 17 December release review

**Release held at 63/100 weighted engineering maturity.** The [scorecard](ENGINEERING_MATURITY_SCORECARD.md) requires evidence in every domain. The score measures engineering evidence separately from forecast accuracy. No model promotion, public deployment or changes to registered sites were made.

## Data Hub

The orientation search now calculates irradiance once per location and atmospheric setting, then evaluates panel tilts together. It skips below-horizon division and preserves the scan order for ties. On ten synthetic days sampled every 15 minutes, the three-run median for this step fell from 2.64 to 0.51 seconds. The full fit dictionary matched exactly and the warning count in this microbenchmark fell from 3,354 to zero. [Timings](../research/results/envelope_scan.json) were taken under concurrent test load. Model training and registration can still take minutes.

Data Hub now counts negative power values before mapped repairs and resampling. Its warning distinguishes potential meter conventions, net export and nighttime consumption. The application leaves signs unchanged. This matters because the Colorado historical experiment had 5,037 negative meter samples during 5,041 simultaneous observations with strong inverter output in November and December 2024.

## Forecast development

The [2023 study](../research/PVDAQ_2023_RESULTS.md) evaluated 81,700 matched hourly targets across three plants and four leads. The seasonal candidate passed seven baseline comparisons and eight calibration checks out of twelve each. The previous tree performed better in several long-lead comparisons. Both the original and seasonal results reproduced across separate environments on one computer. Independent replication and prospective weather evaluation remain open.

## Recovery and CI

A [local recovery drill](../research/results/recovery_drill.json) rejected damaged research artifacts and restored the previous model bytes and paired predictions against known hashes in a temporary directory. This leaves live registry recovery untested. Manual CI dispatch now requires a clean test verdict. CI stores aggregate test counts only. Hosted execution remains unverified.

## Windows test evidence

The first clean install run had 1,382 passes, 270 skips and three failures. The requirements generator embedded the local installed version in a comment for a deliberately pinned dependency. Making the comment independent of the host fixed the mismatch without changing any package pins. Both requirements checks passed in both environments.

The second snapshot had **1,390 passes, 270 skips and six failures**, with 50,110 warnings. The host experienced extended interruptions. Three Streamlit tests timed out. A fourth flagged the digits 341 inside a random download identifier as the previous site's day count. All four passed separately. The registration test still took 286 seconds on that repeat. After restricting the isolation check to ignore only the generated download UUID field, all eight isolation tests passed, including a regression check for visible day counts. The full suite has not been rerun since that test-only correction.

Two API guards still require the current source tree and response to match the original fe35867 evaluation. The source has changed and the API correctly reports that difference. The historical assertions remain intact. The strict verdict is still failed. Skipped cases remain unverified.

[Aggregate results](../research/results/release_suite.json) include the two full snapshots and overlapping selections. The 103 upload and recovery cases, 70 physics and related cases, eight configuration checks and 29 research smoke cases passed in their respective runs. The repeated UI matrix cases rendered offline service errors as handled messages. No live weather or hosted LLM result is claimed.

## Next validation

Profile end-to-end registration on an uninterrupted runner, including model training and report generation. Preserve the historical run and evaluate a separate current source snapshot before changing provenance expectations. Independent human judgments, prospective plant observations and hosted release checks remain outstanding. The included workbook is for collecting judgments and contains no completed independent review.
