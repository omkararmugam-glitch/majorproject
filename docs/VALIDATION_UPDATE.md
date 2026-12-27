# GridMind validation update | 17 December 2026

See the [latest release review](RELEASE_REVIEW.md) for the follow-up study and full test runs.

**Release held.** Weighted evidence score 63/100. Backend and MLOps each reached 80. Seven domains are at 60 and testing is at 40. Each domain must independently pass all five gates. The live prediction model was preserved.

## Forecasting

[Three-plant study](../research/PVDAQ_RESULTS.md) and [protocol](../research/PVDAQ_PROTOCOL.md). The three [DOE PVDAQ](https://data.openei.org/submissions/4568) records were used for historical meter-only evaluation. All 12 rows beat the fixed blend. The strongest alternative still won one 24-hour comparison. The 720-hour Colorado interval covered only 64.1% against 90% nominal. A 720-hour lead predicts one hourly value 30 days in advance. It is distinct from predicting a 30-day energy total. These results do not establish live accuracy.

My Sites now surfaces a review notice after three consecutive full days with at least 20 readings and four high clear-sky hours each, when daytime peak output stays at or below 1% of the preceding 90th percentile daytime peak. The reference requires at least 14 qualifying days in the preceding 60-day window. Gaps and darkness do not count as zero. This is an advisory. It does not diagnose equipment, change predictions or trigger maintenance.

## Service and reproducibility

The mixed in-process test exercises real FastAPI routes, metadata, in-domain predictions, low-irradiance refusals and reader scope boundaries. It uses 10 concurrent clients with ephemeral credentials, 200 permitted requests and 100 requests that must be denied. All returned the expected results with zero detected credential echoes. Duplicate policy fields fail closed. Model loading now serializes cache fills and clearing. Ten simultaneous requests for one uncached model produced one load instead of ten. Cold calls for different models can queue behind each other. Prediction itself occurs outside the lock. Final allowed request p95 was 331 ms and p99 was 3.38 seconds. The earlier 115 ms figure was for metadata alone. No network transport or publicly exposed service was tested.

Fresh Windows Python 3.12.10 environment, 40 pinned packages and a passing dependency check. An initial replay mismatch came from serializing the nameplate as an integer via Python and a float via CLI. Normalization now reproduces the original v2 model and prediction hashes, including the exact metrics. All 12 real-data results matched independently in the same second environment. This is same-host reproducibility. No external scientific replication is claimed.

## Copilot and RAG

An existing site identifier containing the word location caused unnecessary status calls. Tool planning now removes explicit site identifiers before interpreting dates and intent. A bare world cue also caused unrelated questions to enter reference search. Requiring solar context for that cue corrected the observed case.

|Development question set|Before|After|
|---|---:|---:|
|Correct deterministic route|49/50|50/50|
|Exact permitted tool names|32/50|49/50|
|Exact tool names and required argument values|32/50|48/50|

A05 omits the explicit end date for a day, which the tool infers. A26 requests site status in addition to validation metrics. Both count as mismatches. The input is a reused development set. No paid model call, answer grading or end-to-end tool execution was included in this diagnostic.

The local review reports list zero human approvals among 120 procedure prompts and 40 reference prompts. The separate workbook contains these draft questions without answer keys and blank forms for new blinded questions, scoring and usability observations. Use separate copies for reviewers. Existing drafts cannot become an unseen holdout by relabeling.

## Checks and limits

The 176-case and 103-case runs passed with 15 warnings each. They overlap and cover 204 distinct IDs. The routing changes were followed by the 103-case run. The clean research subset passed 20 tests, zero skipped, in 7.94 seconds including startup. A Windows CI job now runs the same command. No hosted CI run occurred. No full post-change suite pass is claimed. Two historical source provenance checks still require the old evaluated commit. No checks were waived.

## What remains before release

1. Obtain verified incident logs, additional untouched sites or dates and actual issue-time weather. Repeat paired and calibration evaluation without tuning on the same observations.
2. Obtain independent reviewer judgments for the full library and agent workflows. Run the usability study with consenting participants, including accessibility and error recovery.
3. Validate isolation across the browser and API, rehearse production rollback and run the complete CI suite against a reviewed build and runtime bundle. Preserve the historical source reference.

[Scorecard](ENGINEERING_MATURITY_SCORECARD.md) ? [Reproduction commands](../research/REPRODUCIBILITY.md) ? [Progress tracker](PROGRESS_TRACKER.md)
