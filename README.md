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
raises: `in_domain=False` plus `ood_reasons` (`gt_below_100`, `gt_above_training`,
`temp_out_of_training`, `ws_out_of_training`, `multivariate_outlier`); in-domain results carry
`[none]`. `expected_mae` is the cross-validated MAE for the input's irradiance regime and
`prediction_interval` a 90% split-conformal interval. Predictions are clipped to [0, 300] W.
With a timestamp the time-aware model is used; without one, the environment-only model.
If a forecast's 50-min history window is incomplete, the persistence value is returned with
`in_domain=False` and a note starting `INSUFFICIENT_HISTORY`. Only API misuse raises (an
untrained horizon, an empty history, a timestamp not in the dataset).

Terminal check: `python scripts/run_pipeline.py predict conditional --gt 50 --temp 25 --tamb 20 --ws 1`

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

```bash
python scripts/run_pipeline.py eda        # artifacts/figures/*.png + eda_findings.md
python scripts/run_pipeline.py train-a    # ~3 min; artifacts/model_comparison.md, artifacts/models/conditional_*
python scripts/run_checkpoint.py 2
python scripts/run_pipeline.py train-b    # ~5 min; artifacts/models/forecast_h{10,30,60}
python scripts/run_checkpoint.py 3
python scripts/run_checkpoint.py 4        # prediction interface demo incl. out-of-domain calls
```

Forecast lags are exact-timestamp lookups over [t-50 min, t]; an origin is used only if every sample in
that window and the target t+h exists, is on the same day and is unflagged. Gt(t+h) is never a feature.

Evaluation protocol: 15% of the days of every month held out as whole days (final test);
month-blocked expanding-window CV on the rest (train months 1..k, validate k+1). The
persisted model is chosen by mean CV MAE, never by test MAE.
