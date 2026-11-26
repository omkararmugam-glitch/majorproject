# The cleaning layer: report

Branch `cleaning-layer`, cut from `prediction-v2` after the closeout (`22579ab`). `master` is untouched. Post-evaluation work, not part of the graded run. Nothing is written to `artifacts/evaluation/`.

## 1. The equivalence test

|  | file SHA-256 | content SHA-256 (columns, dtypes, every value) |
|---|---|---|
| committed `data/processed/clean_dataset.parquet` | `2d3141b60aadecde…` | `5de66331761ada4e…` |
| before the move: old `src/clean.py` rerun from the raw workbook | `2d3141b60aadecde…` | `5de66331761ada4e…` |
| after the move: `src/cleaning/record.py` rerun from the raw workbook | `2d3141b60aadecde…` | `5de66331761ada4e…` |

All three are identical, byte for byte and value for value (18,581 rows × 16 columns). The run reads `data/raw/Solar PV HIT-data.xlsx`, not the interim cache. Full hashes are in `equivalence_baseline.json` and `equivalence_after_move.json`, and `tests/test_cleaning_layer.py` reruns the check. The earlier MD5 test (`test_schema.py`) also passes; the read-time provenance column is dropped before it hashes.

**2011 `hit_rw`: not done, because it does not exist.** There is no 2011 record and no `hit_rw` path anywhere in the tree: not in code, scripts, tests or `data/raw/`, which holds only the 2010 workbook. There is nothing to hash.

## 2. One implementation

The rules were **moved**, not rewritten, with `git mv src/clean.py src/cleaning/record.py`. Because `src/clean.py` was then recreated as an alias, a plain commit diff shows `record.py` as a new file. Compared file to file (`git diff prediction-v2:src/clean.py cleaning-layer:src/cleaning/record.py`), the move changed 7 lines and no rule. They add the PREDICTED check at the top of `clean()` and the MEASURED tag in `load_clean()`. `src/clean.py` is now a few lines that make it the same module object as `src.cleaning.record`; it contains no function. Everything else in the layer is new: `provenance.py`, `rules.py`, `stage.py`, `equivalence.py`.

Every path now reaches cleaning through the layer:
- **the 2010 record and uploaded plant files:** `src.cleaning.record.clean` (`run_pipeline`, the Data page, site training);
- **every gridded weather series** (day-ahead, day profile, site estimation, Tier 2, site inference): `ReanalysisProvider` / `ForecastProvider.get` call `clean_raw` (steps 1–4 of `src.cleaning.stage`) before transposition and cell temperature, which are step 5;
- **what-if inputs and short-horizon history:** a cleaning record per prediction (`point_record`).

**A search for a second implementation** (flagging, dedupe, interpolation, fill and clip calls outside `src/cleaning/`) finds none. What it does find, and why each is not a cleaning path, so you can judge:
- `np.clip` on model **outputs**, to the power bounds (`predict.py`, `tier2.py`);
- the clear-sky index clip in **derivation**, step 5 (`solar.py`, `features.py`);
- the ERA5 **bias corrections** in `tier2.py` and `site_estimate.py`, which adjust values rather than exclude rows;
- the A1 physical-consistency check on a **requested** what-if input (`predict.physical_inconsistencies`). That is the model's domain gate, not data cleaning, and it is recorded in the cleaning record as "physically_inconsistent (requested input: A1)".

**No cleaning rule references a model output.** A test scans `src/cleaning/` for model loading, prediction calls, out-of-fold residuals or `src.predict` / `src.models` imports. The ratio rule is the existing binned-median lookup of power over irradiance against temperature, a data statistic and not a model.

## 3. The clear-sky tolerance

**1.3132**, frozen in `artifacts/cleaning/rules_v1.json`: the 99.9% quantile of measured Gt / clear-sky POA (Ineichen, Linke 4.0, inferred hit_2010 geometry) over every row of the 341-day record with clear-sky POA >= 200 W/m2. That's 17,436 rows; median index 0.8478, maximum observed 1.6153. Derived once by `src.cleaning.rules.derive_v1`, which refuses to overwrite an existing version, and loaded thereafter. Above it a row is **flagged and kept**: cloud-edge enhancement is real, so nothing is capped. The tolerance was derived on plane-of-array irradiance and is applied to the clear-sky index of GHI as well; that transfer is an assumption. At Delhi the band between the tolerance and the top-of-atmosphere bound is narrow (one test hour: clear-sky 873, tolerance 1,146, extraterrestrial 1,193 W/m²).

## 4. Quarantine counts by reason, every source

| source | reason | rows |
|---|---|---:|
| the 2010 record (626 flagged rows) | ratio_high | 277 |
| the 2010 record (626 flagged rows) | null_target | 171 |
| the 2010 record (626 flagged rows) | ratio_low | 162 |
| the 2010 record (626 flagged rows) | temp_inversion_midday | 16 |
| ERA5 reanalysis, hit_2010, 2010 (8,760 hour means) | any rule | 0 |
| Open-Meteo forecast (8 cached runs, 240 hours) | any rule | 0 |
| satellite jma_jaxa_himawari (4 probed days, native 10-min) | satellite_null_at_high_zenith (dropped, not imputed) | 17 |
| satellite eumetsat_lsa_saf_iodc (7 probed days, native 15-min) | satellite_null_at_high_zenith (dropped, not imputed) | 19 |

The 2010 record's flagged rows were backfilled into the `quarantine` table (`data/activity.db`; 626 rows, rule version `record_2010`). The table has triggers that refuse every DELETE and UPDATE. Weather quarantine rows from the stage are written to the same table when the app logs a prediction. The cached reanalysis and forecast series hit no physical rule; the layer's quarantine path is exercised only by constructed cases in the tests.

## 5. Imputation, by source and method

| source | rows imputed | method |
|---|---:|---:|
| ERA5 reanalysis 2010 | 0 | linear in time between the two neighbouring valid hourly values |
| Open-Meteo forecast (all cached runs) | 0 | linear in time between the two neighbouring valid hourly values |
| satellite jma_jaxa_himawari (4 probed days, native 10-min) | 0 | never (satellite gaps are not imputed) |
| satellite eumetsat_lsa_saf_iodc (7 probed days, native 15-min) | 0 | never (satellite gaps are not imputed) |
| the 2010 record | 0 | none: null targets stay null (existing rule) |

No weather gap-fill existed before this layer. The method is new, recorded in the rule set (one missing step at most; longer gaps stay missing) and marks rows `IMPUTED`. no weather gap-fill existed before this layer; the only earlier gap-fill (predict.reconstruct_null_targets) is model output, i.e. PREDICTED, and barred from training. Quarantined hours are never imputed over.

## 6. The night gate

| source | rows kept | night rows kept | rows excluded from metrics | rows in metrics |
|---|---:|---:|---:|---:|
| ERA5 reanalysis 2010 | 8760 | 4334 | 4334 | 4426 |
| forecast (all cached runs) | 240 | 132 | 132 | 108 |
| satellite jma_jaxa_himawari (4 probed days, native 10-min) | 541 | 310 | 310 | — |
| satellite eumetsat_lsa_saf_iodc (7 probed days, native 15-min) | 653 | 354 | 354 | — |
| the 2010 record | 18581 | 0 | 0 | 18581 |

Night rows (solar elevation ≤ 0) are genuine zeros: kept in every series, and `in_metrics` is false. The domain in force is data-derived: irradiance ≥ **100.0113 W/m²**, the minimum Gt over the 2010 record's trainable rows. It is applied to plane-of-array irradiance after derivation, together with the night gate (`stage.metric_mask`), and set explicitly in the rule set rather than inherited from the old dataset's shape. The day-profile energy total now counts an hour only if it passes that gate. The 2010 record itself has no night rows: it was already Gt ≥ 100.

## 7. A8

**Threshold:** a prediction is refused with `A8_INPUT_DATA_REJECTED` if its target hour did not survive cleaning (quarantined, or missing and not imputable), or if more than **25%** of its window's hours were quarantined. Both are in `rules_v1.json`.

**How often it fired:** 0 of 4,515 daylight target hours across the 2010 reanalysis year and the cached forecast runs. The real sources were clean, so it was demonstrated only by the constructed cases in `tests/test_cleaning_layer.py`: a quarantined target hour, an unfillable gap, and a window more than 25 % quarantined. One of those runs day-ahead end to end and gets back `fallback_reason = input_data_rejected` with no number.

A8 is its own code, not an A1 sub-reason, so the reason-code table now has eight entries. It appears in `src/abstain.py` (checked before A1 and routed as `cleaning_layer`), the abstention card title, the prediction card's no-prediction text and `/limitations` (`input_data_rejected`). Reaching it through the agent needs a tool that returns a cleaning rejection. The agent's tools are the what-if and the short-horizon forecaster, whose inputs are a supplied value (A1 when impossible) and the cleaned record, so in the agent A8 is wired but unreachable today. It is reachable through day-ahead, the day profile and the API.

## 8. The provenance audit

| store | rows by origin |
|---|---|
| clean_dataset (2010 record, tagged on read) | MEASURED 18,581 |
| reconstructed_pmax.csv (model gap-fill) | PREDICTED 171 |
| activity store: predictions | empty |
| activity store: queries | empty |
| activity store: quarantine | MEASURED 626 |
| stage output: ERA5 reanalysis, hit_2010, 2010 (hour means) | REANALYSIS 8,760 |
| stage output: forecast runs | FORECAST 240 |

Provenance values: MEASURED, REANALYSIS, FORECAST, SATELLITE, IMPUTED, PREDICTED (`src.cleaning.provenance`). Where each one lives:
- **the committed parquet:** cannot gain a column without breaking the equivalence hash, so `load_clean` tags its rows MEASURED on read;
- **stage output:** every row carries its own origin;
- **the app store:** `predictions` and `queries` carry PREDICTED, and `quarantine` carries the excluded row's origin. An existing database is migrated in place (columns added), never recreated.

Not tagged, because their rows are not measurements: `ingestions` (document metadata), `errors` (system failures), the chunk store and the LLM cache.

**The training-path test passes.** `build_conditional_matrix` and `build_forecast_matrix`, which every training path goes through, accept MEASURED rows only and refuse loudly otherwise:
- a single PREDICTED row is refused;
- FORECAST, REANALYSIS and IMPUTED rows are refused;
- a frame with no provenance at all is refused;
- `clean()` refuses PREDICTED rows before fitting its ratio statistics;
- the existing model gap-fill (`reconstructed_pmax.csv`, PREDICTED) is refused at both gates.

The column-level leakage detector would pass all of these cases: they are row-provenance failures.

## 9. What got worse

- **Behaviour changed for every gridded weather path.** Day-ahead, the day profile, site estimation, Tier 2 and site inference now see cleaned series: dropped quarantined hours, imputed single gaps, the energy gate. On the cached data nothing changed, but Part A's Tier 2 and site-inference numbers were produced before the layer and were not rerun.
- **A bug found and fixed in this pass.** The first version compared hour-mean GHI with the extraterrestrial value at the interval midpoint. That quarantined 200 genuine sunrise hours of an ERA5 typical year. The bound now uses the hour-mean extraterrestrial irradiance, and a test fixes it.
- **A new confidence component, `input_data`** (weight 0.05, share of inputs that survived cleaning), re-weights every confidence score that has model evidence by a small amount.
- **`PredictionResult` gained one appended optional field, `cleaning`.** The contract test was updated.
- **A8 is unreachable in the agent today** (see 7).
- **The 2011 equivalence test cannot be run**: there is no 2011 data.
- **The clear-sky tolerance transfers a POA-derived value to GHI**, which is an assumption.
- **The live-sites branch was built before this layer.** It must be rebased onto it, and its replay and live paths switched to these functions, before it can merge.
