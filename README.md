# Solar PV Prediction — Part A

Data integrity layer and solar PV prediction layer for *Agentic AI-Based Renewable
Energy Prediction and Evidence-Grounded Decision Support System*.

Part A produces every number. Its only external surface is `src/predict.py`, which
returns a `PredictionResult` (see `src/contracts.py`, frozen).

## Validity domain

**The model is valid only for Gt ≥ 100 W/m².** The source file is pre-filtered at
that threshold (min Gt = 100.0113), so dawn, dusk, night and heavy overcast are
absent. Total daily energy **cannot** be computed from this data. Inputs below
100 W/m² return a prediction with `in_domain = False` and reason `gt_below_100`.

## Data

`data/raw/Solar PV HIT-data.xlsx`, sheet `HIT`: 18,581 rows, 10-minute daylight
samples, 2010-01-01 → 2010-12-31, single HIT module `S20_REV205`.

Known gaps (detected by `src/validate.py`, recorded in `cleaning_report.json`):

- 2010-07-12 → 2010-07-31 missing (20 days; July has 11 days only)
- 2010-09-06/07, 2010-09-30, 2010-12-10 missing (341 days observed in total)
- 177 intra-day gaps > 20 min. Because the file is pre-filtered at Gt ≥ 100, an
  intra-day gap may be a sub-threshold irradiance dip rather than a logger outage.
- 171 rows with Isc/Voc/Ipmax/Vpmax/Pmax all null (I-V tracer outage, 11 days)

## Leakage exclusions (RULE 1)

`Isc`, `Voc`, `Ipmax`, `Vpmax` are measured in the **same I–V sweep** as `Pmax`
(`Pmax ≈ Ipmax × Vpmax` to within rounding), so they are unavailable in advance and
would leak the target (`Isc` r = 0.997). They stay in the clean file for audit but
are **never** model features. `src/config.LEAKAGE_COLUMNS` is a frozen constant and
`src/features.assert_no_leakage` raises (`LeakageError`, not `assert`, so `-O`
cannot disable it). Permitted features: `Gt`, `Temp_Mid_avg`, `Tamb`, `WS`, and
features derived from `time`.

Dropped columns: `module`, `ModuleYear` (constant), `ModuleMonth` (= `time.month`).
No degradation analysis is possible (one module, one year).

## Cleaning: flag, never delete

`src/clean.py` keeps every row and adds `quality_flag` and `is_trainable`. Rules:
`null_target`, `bound_violation:<col>`, `ratio_high` / `ratio_low`
(temperature-conditioned Pmax/Gt, MAD z-score, plus hard cap ratio > 0.30),
`temp_inversion_midday` (hours 10–16 only; 06–08 inversions are physical),
`stuck_sensor` (≥ 3 environmental channels frozen simultaneously; repeated
integer `Pmax` values are expected and ignored). `Pmax` is never imputed.
`Pmax` is whole-watt quantised: irreducible MAE floor ≈ 0.25 W.

## Prediction interface (Part B's only entry point)

```python
from src.predict import predict_conditional, predict_forecast, predict_historical
r = predict_conditional(gt=800, temp_mid_avg=50, tamb=35, ws=2, timestamp=None)   # what-if
r = predict_forecast(history_df, horizon_minutes=30)                               # 10 / 30 / 60
r = predict_historical(datetime(2010, 4, 12, 12, 0))
```

Each returns a frozen `PredictionResult` (`src/contracts.py`). Out-of-domain input never
raises; it returns `in_domain=False` plus `ood_reasons`; in-domain results carry `[none]`.
Predictions are clipped to [0, 300] W. With a timestamp the time-aware model is used; without one,
the environment-only model.

**Error estimate: three states**

| State | `expected_mae` / `prediction_interval` | `expected_mae_extrapolated` |
|---|---|---|
| In domain | CV MAE and 90% split-conformal interval for the input's irradiance regime | `False` |
| Soft OOD only | the same figures for the **nearest validated regime**: usable, but not validated for this input | `True` |
| Any hard reason | `None` / `None`: no estimate exists, and none is borrowed | `False` |

**Decision signals are structured fields; `notes` is prose for humans only.**

| Field | Meaning |
|---|---|
| `in_domain`, `ood_reasons` | domain verdict and reason codes (tiered below) |
| `expected_mae_extrapolated` | `True` ⇒ the error figures were borrowed from the nearest validated regime (soft OOD) |
| `used_fallback`, `fallback_reason` | `True`, `"insufficient_history"` when a forecast's 50-min lag window is incomplete and plain persistence was returned instead of the model |
| `in_sample` | historical mode: `True` if that day was used for training (reconstruction is optimistic) |
| `measured_actual_available`, `observed_pmax` | historical mode: whether a measurement exists, and its value; `False` ⇒ the output is a reconstruction, never a measurement |

### OOD reason tiers (`contracts.SOFT_OOD_REASONS` / `HARD_OOD_REASONS`)

| Tier | Reasons | Meaning |
|---|---|---|
| **Soft** | `gt_above_training`, `temp_out_of_training`, `ws_out_of_training`, `multivariate_outlier` | Outside training coverage. The prediction may be fine, but its error is unvalidated. Examples: Gt between the training maximum (~1100) and 1500 W/m²; a module at 75 °C, which is physically ordinary and flagged only because training never reached it. `multivariate_outlier` = unusual but physically possible combination. |
| **Hard** | `gt_below_100`, `physically_inconsistent` | Reject. Below the validity domain, or an input that cannot occur: a value outside the physical plausibility bounds (Gt > 1500 W/m², module temperature outside −10–90 °C, ambient outside −10–60 °C, wind outside 0–40 m/s), or a sunlit module colder than the air at Gt ≥ 400 W/m² (no trainable row shows this). When the multivariate check fires on such an input it reports `physically_inconsistent`, not `multivariate_outlier`. |

**Why 1500 W/m² for Gt:** cloud-edge enhancement on a tilted plane can briefly push irradiance
above 1400 W/m², so 1500 is the edge of physical possibility rather than an impossibility. The same
bound (`CFG.GT_BOUNDS`) is used by cleaning, which is unaffected: the data never exceeds 1100.

Only API misuse raises (an untrained horizon, an empty history, a timestamp not in the dataset).

Terminal check: `python scripts/run_pipeline.py predict conditional --gt 50 --temp 25 --tamb 20 --ws 1`

## Gap-fill: reconstructed Pmax (model output, NOT measurements)

`python scripts/run_pipeline.py reconstruct` writes `data/processed/reconstructed_pmax.csv`. It
has one row for each of the 171 null-target rows (I-V tracer outage) with: the input features,
`reconstructed_pmax`, the interval, `expected_mae`, the domain verdict, and
`source = "model_reconstruction"`. **These are model reconstructions, not measurements.** They are
deliberately not merged into `clean_dataset.parquet`, which keeps those targets missing.

## Scope decisions

- **No sequence models (LSTM / GRU / TCN).** This is deliberate. They would cost substantial
  development and tuning time for a likely small gain at 10–60 min horizons, where tree ensembles on
  explicit lag/ramp features already beat clear-sky-index persistence. The 13k-origin dataset is also small for
  deep sequence models.
- **No solar-elevation feature.** The site's coordinates are not in the data
  (`CFG.SITE_LATITUDE_DEG` enables it).
- **No degradation analysis.** There is one module and one year.

## Running

```bash
pip install -r requirements.txt
python scripts/run_pipeline.py clean      # raw -> data/processed/{clean_dataset.parquet, cleaning_report.json}
python scripts/run_checkpoint.py 1        # cleaning summary + assertions
python -m pytest -q
```

## Status

| Section | Status |
|---|---|
| 4 contracts, 5 scaffold, 6 config | done |
| 7 ingest, 8 validate, 9 clean | done — Checkpoint 1 |
| 10 EDA, 11 features (conditional) + splits, 12 Task A | done — Checkpoint 2 |
| 11.3 forecast lags, 12 Task B | done — Checkpoint 3 |
| 13 predict | done — Checkpoint 4 |
| Close-out: forecast baselines, censoring diagnostic, structured signals, OOD tiers, gap-fill | done |

```bash
python scripts/run_pipeline.py eda        # artifacts/figures/*.png + eda_findings.md
python scripts/run_pipeline.py train-a    # ~3 min; artifacts/model_comparison.md, artifacts/models/conditional_*
python scripts/run_checkpoint.py 2
python scripts/run_pipeline.py train-b    # ~5 min; artifacts/models/forecast_h{10,30,60}
python scripts/run_checkpoint.py 3
python scripts/run_checkpoint.py 4        # prediction interface demo incl. out-of-domain calls
python scripts/run_pipeline.py reconstruct  # data/processed/reconstructed_pmax.csv (171 rows)
```

Forecast baselines are scored on the same folds as every model but are never selected:

- plain persistence `P(t)`
- **clear-sky-index persistence** `CSI(t)·E(tod(t+h),m)` with `CSI(t) = P(t)/E(tod(t),m)`
- climatology `C(tod(t+h),m)`

`E` is an empirical clear-sky envelope: a high quantile (90th or 95th, chosen by CV) of Pmax per
(10-min time-of-day, month) cell, smoothed over 3 adjacent bins. It needs no site latitude. `C` is
the cell median. Both are re-fitted inside each CV fold from that fold's training rows only. A
validation month absent from training uses the nearest training month. **Headline forecast skill
is quoted against whichever of the three simple baselines is best at that horizon**, and the
reference is named next to every skill figure.

Forecast metrics are computed on a censored set: origins whose target t+h is absent cannot be
scored, and those are mostly end-of-day ramp-downs (see `artifacts/model_comparison.md`).
Absolute forecast errors are optimistic; comparisons against the baselines stay fair.

Forecast lags are exact-timestamp lookups over [t-50 min, t]; an origin is used only if every sample in
that window and the target t+h exists, is on the same day and is unflagged. Gt(t+h) is never a feature.

Evaluation protocol: 15% of the days of every month held out as whole days (final test);
month-blocked expanding-window CV on the rest (train months 1..k, validate k+1). The
persisted model is chosen by mean CV MAE, never by test MAE.
