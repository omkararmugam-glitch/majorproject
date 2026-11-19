# Part A extension — day-ahead forecasting (Checkpoint 5)

| Tier | Weather input | Measurable on 2010 data? |

|---|---|---|

| 1 | On-site measured | yes |

| 2 | Gridded reanalysis (ERA5) | yes — this report |

| 3 | Live forecast (Open-Meteo) | no — `predict_dayahead`; Tier 2 is its lower bound |

## Task 1 — inferred site (full report: `site_inference.md`)

**28.5° N, 77.25° E, tilt 33°, azimuth 180°, Gt = POA, time = UTC+5.5** — inferred from data, not supplied. Uncertainty: latitude 27.5–29.0°, longitude 76.2–77.8°, tilt 25–41°. Climate-consistent: yes.

## Task 2a — conditional model: CV scheme and solar-geometry features

**CV scheme per task** (`CFG.CV_SCHEME_BY_TASK`): the conditional task now uses **day-blocked 10-fold CV** (whole days, stratified by month — the same construction as the hold-out). Its deployment question, "what is Pmax at these conditions?", is interpolation inside the operating envelope. The earlier month-blocked expanding-window CV (train months 1..k, validate k+1) forces extrapolation to unseen temperatures, which trees cannot do and linear models can, so it measured a skill the task does not need. The short-horizon forecast keeps expanding-window CV: there the deployment task genuinely is "trained on the past, predict forward".

### `env` (6 features)

| Model | Day-blocked CV MAE (rank) | Expanding-window CV MAE (rank) | Test MAE |
|---|---|---|---|
| gradient_boosting | 5.45 ± 0.41 (1) | 6.65 ± 1.61 (6) | 5.62 |
| xgboost | 5.54 ± 0.42 (2) | 6.72 ± 1.63 (7) | 5.68 |
| lightgbm | 5.54 ± 0.41 (3) | 6.73 ± 1.61 (8) | 5.66 |

Selected: **`gradient_boosting`** under day-blocked CV; `lasso` under expanding-window CV — **the selection changes**.

### `env_time` (10 features)

| Model | Day-blocked CV MAE (rank) | Expanding-window CV MAE (rank) | Test MAE |
|---|---|---|---|
| gradient_boosting | 4.61 ± 0.51 (1) | 6.19 ± 2.33 (6) | 4.68 |
| xgboost | 4.62 ± 0.51 (2) | 6.45 ± 2.01 (7) | 4.66 |
| lightgbm | 4.63 ± 0.51 (3) | 6.14 ± 1.78 (5) | 4.64 |

Selected: **`gradient_boosting`** under day-blocked CV; `random_forest` under expanding-window CV — **the selection changes**.

### `env_solar` (13 features)

| Model | Day-blocked CV MAE (rank) | Expanding-window CV MAE (rank) | Test MAE |
|---|---|---|---|
| xgboost | 4.73 ± 0.50 (1) | 5.96 ± 1.70 (8) | 4.88 |
| gradient_boosting | 4.73 ± 0.52 (2) | 5.78 ± 1.65 (4) | 4.96 |
| random_forest | 4.74 ± 0.50 (3) | 5.67 ± 1.18 (1) | 4.85 |

Selected: **`xgboost`** under day-blocked CV; `random_forest` under expanding-window CV — **the selection changes**.

### `env_time_solar` (17 features)

| Model | Day-blocked CV MAE (rank) | Expanding-window CV MAE (rank) | Test MAE |
|---|---|---|---|
| gradient_boosting | 4.57 ± 0.51 (1) | 6.38 ± 2.67 (6) | 4.66 |
| lightgbm | 4.60 ± 0.53 (2) | 5.89 ± 1.68 (2) | 4.65 |
| xgboost | 4.61 ± 0.51 (3) | 6.31 ± 2.03 (5) | 4.65 |

Selected: **`gradient_boosting`** under day-blocked CV; `random_forest` under expanding-window CV — **the selection changes**.

**Does CV track the held-out test set?** Across every fitted model and feature set: day-blocked CV vs test MAE r = 0.987 (mean CV − test -0.10 W); expanding-window r = 0.297 (mean CV − test +0.93 W). The expanding scheme is pessimistic because each fold extrapolates into an unseen month.

### Decision: the active conditional model has NO solar features

| Feature set | Day-blocked CV (selected) | Expanding CV (selected) | Test MAE |
|---|---|---|---|
| `env_time` | gradient_boosting 4.61 | random_forest 5.73 | 4.68 |
| `env_time_solar` | gradient_boosting 4.57 | random_forest 5.65 | 4.66 |
| `env_solar` | xgboost 4.73 | random_forest 5.67 | 4.88 |

Under expanding-window CV the solar variant passed the replacement gate at Checkpoint 5 (CV 5.65 vs 5.73, 8/10 paired folds) but did not improve the held-out test set (4.68 vs 4.67 W). Under day-blocked CV the solar variant is again marginally ahead (CV 4.57 vs 4.61 W; test 4.66 vs 4.68 W), a gap well inside one fold standard deviation (~0.5 W). Gt is measured in the plane of the array, so solar geometry is already embedded in the measurement, and the variant adds pvlib to the inference path for no material gain. **`conditional_env` and `conditional_env_time` (non-solar) are the active models**; the solar variants stay on disk for the record. Solar-geometry features are KEPT in the short-horizon forecasters (below), where they produced real gains.

## Task 2b — short-horizon forecast with clear-sky-index features

Added: clear-sky index at t and over the last 30 min, clear-sky POA at t and at the target time (pure geometry, known in advance; measured Gt(t+h) is still never used), solar elevation at the target, and the physical clear-sky-index persistence estimate CSI(t)·clear-sky POA(t+h). Skill is against the best simple baseline on test, named per row (unchanged reference set).

| Horizon | Variant | CV-selected model | CV MAE | Test MAE | Reference baseline (test MAE) | Skill vs reference | Folds beaten (CV) |
|---|---|---|---|---|---|---|---|
| 10 min | lags | random_forest | 8.50 | 6.72 | csi_persistence (7.29) | +7.8 % | 9/10 |
| 10 min | lags + clear-sky | linear | 8.38 | 6.51 | csi_persistence (7.29) | +10.8 % | 7/10 |
| 30 min | lags | random_forest | 11.85 | 8.82 | csi_persistence (10.40) | +15.2 % | 9/10 |
| 30 min | lags + clear-sky | linear | 11.51 | 8.67 | csi_persistence (10.40) | +16.6 % | 10/10 |
| 60 min | lags | random_forest | 14.33 | 10.48 | csi_persistence (13.71) | +23.5 % | 9/10 |
| 60 min | lags + clear-sky | random_forest | 13.89 | 10.03 | csi_persistence (13.71) | +26.8 % | 10/10 |

Promotion gate per horizon (lower mean CV MAE AND a strict majority of paired CV folds):

| Horizon | Incumbent CV MAE | Solar variant CV MAE | Paired folds won | Model used |
|---|---|---|---|---|
| 10 min | 8.499 | 8.384 | 6/10 | `forecast_h10_solar` |
| 30 min | 11.854 | 11.512 | 7/10 | `forecast_h30_solar` |
| 60 min | 14.334 | 13.893 | 8/10 | `forecast_h60_solar` |

## Task 4 — Tier 2: ERA5 reanalysis inputs vs on-site measurement

Model: `conditional_env_time`. Alignment: hourly subset: measured samples at whole local hours = ERA5 hour midpoints (UTC+5:30); no interpolation of ERA5. Rows: 3083 whole-hour samples matched; 2497 trainable rows scored (382 on held-out days). **24 rows (1.0 %) were excluded because ERA5 POA irradiance was below 100 W/m² while the site measured ≥ 100** — in deployment those hours would be hard out-of-domain. Hours where ERA5 is sunny but the site was < 100 W/m² cannot be scored at all (source file pre-filtered), so Tier 2 is censored towards sunny site conditions and is optimistic.

### 1. Weather variables, ERA5 vs measured (before any model)

Bias = ERA5 − measured. ERA5 Gt is GHI transposed to the inferred plane (isotropic, using ERA5's own diffuse/direct split).

| Variable | n | MAE | Bias | RMSE | r | Mean measured | Mean ERA5 |
|---|---|---|---|---|---|---|---|
| Gt (W/m²) vs instantaneous sample | 3083 | 137.92 | +83.56 | 187.19 | 0.790 | 500.58 | 584.13 |
| Gt (W/m²) vs measured hour mean | 2604 | 133.28 | +85.89 | 173.41 | 0.790 | 529.07 | 614.96 |
| Tamb (°C) vs 2-m temperature | 3083 | 1.34 | +0.86 | 1.75 | 0.982 | 28.46 | 29.32 |
| WS (m/s) vs 10-m wind | 3083 | 1.23 | +1.00 | 1.54 | 0.620 | 1.71 | 2.71 |

For scale: the measured instantaneous Gt differs from its own hour mean by MAE 38.53 W/m² — the representativeness error any hourly source carries.

ERA5 irradiance error by measured-Gt regime:

| Measured Gt regime | n | MAE | Bias | r |
|---|---|---|---|---|
| 100-300 | 900 | 147.3 | +124.5 | 0.244 |
| 300-600 | 987 | 146.6 | +99.5 | 0.428 |
| 600-900 | 1053 | 121.8 | +53.8 | 0.349 |
| 900+ | 143 | 137.6 | -64.9 | -0.454 |

ERA5 irradiance error by month:

| Month | n | MAE | Bias | r |
|---|---|---|---|---|
| 01 | 226 | 260.0 | +239.6 | 0.601 |
| 02 | 255 | 142.0 | +128.9 | 0.883 |
| 03 | 304 | 93.9 | +88.7 | 0.939 |
| 04 | 288 | 88.8 | +71.3 | 0.931 |
| 05 | 317 | 81.9 | +67.6 | 0.927 |
| 06 | 311 | 78.1 | +22.1 | 0.872 |
| 07 | 104 | 163.7 | -60.3 | 0.680 |
| 08 | 281 | 159.8 | -48.0 | 0.627 |
| 09 | 229 | 149.0 | -51.8 | 0.677 |
| 10 | 288 | 124.1 | +119.3 | 0.908 |
| 11 | 237 | 204.5 | +199.0 | 0.841 |
| 12 | 243 | 187.7 | +184.6 | 0.872 |

### 2. Module-temperature estimate (Temp_Mid_avg is not a weather variable)

Each standard model driven by MEASURED Gt/Tamb/WS (10-min, trainable rows); chosen on dev days.

| Model | Dev MAE | Dev bias | Test MAE | Test bias | Test r |
|---|---|---|---|---|---|
| sapm_module_open_rack_glass_glass | 3.19 | +0.42 | 3.25 | +0.45 | 0.940 |
| sapm_module_open_rack_glass_polymer | 3.11 | -1.13 | 3.18 | -1.19 | 0.942 |
| sapm_cell_open_rack_glass_glass | 3.70 | +1.91 | 3.80 | +2.02 | 0.938 |
| faiman_default **(chosen)** | 3.02 | +0.17 | 3.13 | +0.01 | 0.941 |
| noct_45 | 4.05 | +2.10 | 4.16 | +2.28 | 0.930 |

### 3. Model performance and the Tier 1 → Tier 2 degradation, decomposed

Same rows in every column (whole-hour rows with ERA5 Gt ≥ 100 and a complete measured hour). Sequential: each step swaps one more input to its Tier 2 form.

**Held-out days (primary)** — degradation factor Tier 2 / Tier 1 = **4.6×**

| Step | MAE | RMSE | R² | nMAE | ΔMAE | Share of gap |
|---|---|---|---|---|---|---|
| S0 measured, instantaneous (Tier 1) | 4.64 | 8.16 | 0.969 | 4.2 % | - | - |
| S1 + hour-mean inputs (resolution) | 7.67 | 12.73 | 0.925 | 6.9 % | +3.03 | 18 % |
| S2 + estimated module temperature | 7.66 | 12.70 | 0.925 | 6.9 % | -0.01 | -0 % |
| S3 + ERA5 irradiance | 21.68 | 29.38 | 0.598 | 19.6 % | +14.02 | 83 % |
| S4 + ERA5 air temperature & wind (Tier 2) | 21.57 | 29.21 | 0.603 | 19.5 % | -0.11 | -1 % |

One input at a time from S0 (order-free view):

| Swap only | MAE | ΔMAE vs S0 |
|---|---|---|
| hour-mean inputs | 7.67 | +3.03 |
| estimated module temperature | 4.70 | +0.06 |
| ERA5 irradiance | 22.03 | +17.39 |
| ERA5 Tamb & wind | 4.59 | -0.06 |

**All days (stability check; model in-sample on dev days)** — degradation factor Tier 2 / Tier 1 = **5.9×**

| Step | MAE | RMSE | R² | nMAE | ΔMAE | Share of gap |
|---|---|---|---|---|---|---|
| S0 measured, instantaneous (Tier 1) | 4.41 | 7.80 | 0.972 | 4.2 % | - | - |
| S1 + hour-mean inputs (resolution) | 8.29 | 14.38 | 0.905 | 7.8 % | +3.88 | 18 % |
| S2 + estimated module temperature | 8.30 | 14.35 | 0.905 | 7.8 % | +0.01 | 0 % |
| S3 + ERA5 irradiance | 26.01 | 35.96 | 0.406 | 24.5 % | +17.70 | 82 % |
| S4 + ERA5 air temperature & wind (Tier 2) | 25.96 | 35.91 | 0.407 | 24.5 % | -0.05 | -0 % |

One input at a time from S0 (order-free view):

| Swap only | MAE | ΔMAE vs S0 |
|---|---|---|
| hour-mean inputs | 8.29 | +3.88 |
| estimated module temperature | 4.55 | +0.14 |
| ERA5 irradiance | 26.34 | +21.93 |
| ERA5 Tamb & wind | 4.56 | +0.15 |

### 4. Tier 2 stratified (held-out days; strata by MEASURED conditions)

| Stratum | n | Tier 1 MAE | Tier 2 MAE | Tier 2 R² |
|---|---|---|---|---|
| gt:100-300 | 71 | 2.46 | 22.80 | -9.429 |
| gt:300-600 | 129 | 4.99 | 23.15 | -1.292 |
| gt:600-900 | 159 | 5.02 | 19.90 | -0.418 |
| gt:900+ | 23 | 6.83 | 20.46 | -5.434 |
| tod:afternoon | 150 | 4.67 | 21.91 | 0.548 |
| tod:midday | 162 | 5.47 | 23.34 | 0.246 |
| tod:morning | 70 | 2.67 | 16.74 | 0.058 |
| month:01 | 26 | 5.31 | 33.59 | -0.048 |
| month:02 | 35 | 5.97 | 13.28 | 0.859 |
| month:03 | 43 | 6.40 | 21.07 | 0.734 |
| month:04 | 30 | 4.97 | 11.81 | 0.916 |
| month:05 | 37 | 3.23 | 15.28 | 0.776 |
| month:06 | 35 | 2.54 | 12.30 | 0.752 |
| month:07 | 13 | 3.55 | 31.28 | 0.331 |
| month:08 | 38 | 9.29 | 37.26 | 0.068 |
| month:09 | 22 | 3.90 | 10.24 | 0.857 |
| month:10 | 42 | 2.94 | 12.51 | 0.873 |
| month:11 | 29 | 3.64 | 35.82 | 0.120 |
| month:12 | 32 | 2.50 | 32.30 | 0.271 |

### 5. Tier 2 error figures stored in the model metadata (source of day-ahead `expected_mae`)

Regime = the gridded INPUT Gt (what is known when forecasting). Always returned with `expected_mae_extrapolated=True`: Tier 2 is a lower bound on day-ahead error.

| Input Gt regime | n | MAE | 90 % abs-error band | Source |
|---|---|---|---|---|
| global | 382 | 21.57 | ±49.67 | held-out days |
| 100-300 | 39 | 10.97 | ±21.64 | held-out days |
| 300-600 | 136 | 23.25 | ±48.91 | held-out days |
| 600-900 | 145 | 25.36 | ±53.47 | held-out days |
| 900+ | 62 | 15.69 | ±30.33 | held-out days |

Tier 1 headline for this model (10-min held-out test set): 4.68 W.

### 6. Systematic vs random: monthly ERA5 irradiance correction

> **Caveat — read before quoting.** This correction is fitted to ERA5 *reanalysis*. It does **not** transfer to the Open-Meteo *forecast* API, which runs different models with different biases, and it is **not** applied in `predict_dayahead`. The result is **not** "day-ahead accuracy improved": it partitions the Tier 1 → Tier 2 degradation into a part site calibration could remove and a part it could not. A forecast-specific correction needs its own calibration period (forecasts logged against measured output going forward) — future work.

Form: **additive** per calendar month (12 numbers, not a model), fitted on dev (training) days only (2611 whole-hour rows); chosen by dev-day irradiance MAE (additive 96.4, multiplicative 96.9; uncorrected 140.6 W/m²).

| Month | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ERA5 bias b (W/m²) | +255 | +135 | +85 | +76 | +66 | +23 | -49 | -29 | -57 | +128 | +201 | +188 |

Held-out days, irradiance (W/m²):

| ERA5 irradiance | MAE | Bias | r |
|---|---|---|---|
| uncorrected | 121.8 | +59.7 | 0.812 |
| corrected | 86.6 | -29.4 | 0.860 |

Held-out days, model (same rows as section 3):

| Run | MAE | nMAE |
|---|---|---|
| Tier 1 (measured) | 4.64 | 4.2 % |
| Tier 2, ERA5 as delivered | 21.57 | 19.5 % |
| Tier 2, ERA5 irradiance corrected | 16.24 | 14.7 % |

**Partition of the Tier 1 → Tier 2 gap (16.93 W, held-out days): systematic 5.33 W (31 %) — removable by site calibration; random 11.60 W (69 %) — irreducible without better input data.** Degradation factor after correction: 3.5× (was 4.6×). 0 held-out rows fall below 100 W/m² after correction and are kept for comparability. The correction was fitted on the same censored set as Tier 2 (hours the site measured ≥ 100 W/m²).

### 7. Coordinate-selection circularity: sensitivity at neighbouring grid points

> **Caveat.** The coordinates were selected partly by maximising ERA5 agreement with the measured record, and ERA5's error was then measured at those coordinates, so Tier 2 is mildly optimistic by construction. Independently, hours where ERA5 reads sunny but the site measured < 100 W/m² cannot be scored at all (the source file is pre-filtered), which biases Tier 2 optimistic for a second reason.

| Grid point | Offset | ERA5 Gt MAE (W/m²) | Bias | r | Tier 2 model MAE, held-out days (W) | n |
|---|---|---|---|---|---|---|
| 28.50, 77.25 **(chosen)** | +0.00°, +0.00° | 137.9 | +83.6 | 0.790 | 21.88 | 448 |
| 28.25, 77.25 | -0.25°, +0.00° | 138.3 | +85.3 | 0.792 | 21.96 | 448 |
| 28.75, 77.25 | +0.25°, +0.00° | 137.5 | +82.3 | 0.789 | 21.68 | 449 |
| 28.00, 77.25 | -0.50°, +0.00° | 138.3 | +84.5 | 0.791 | 22.33 | 450 |
| 29.00, 77.25 | +0.50°, +0.00° | 138.4 | +80.8 | 0.783 | 21.90 | 450 |
| 28.50, 76.75 | +0.00°, -0.50° | 138.3 | +90.2 | 0.797 | 21.65 | 450 |
| 28.50, 77.75 | +0.00°, +0.50° | 139.4 | +79.6 | 0.782 | 22.18 | 448 |

Bound on the selection effect: neighbours' median Tier 2 MAE 21.93 W vs 21.88 W at the chosen point (+0.05 W, +0.2 %); irradiance MAE 138.3 vs 137.9 W/m². Worst neighbour: 22.33 W.
