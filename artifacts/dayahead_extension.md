# Part A extension — day-ahead forecasting (Checkpoint 5)

| Tier | Weather input | Measurable on 2010 data? |

|---|---|---|

| 1 | On-site measured | yes |

| 2 | Gridded reanalysis (ERA5) | yes — this report |

| 3 | Live forecast (Open-Meteo) | no — `predict_dayahead`; Tier 2 is its lower bound |

## Task 1 — inferred site (full report: `site_inference.md`)

**28.5° N, 77.25° E, tilt 33°, azimuth 180°, Gt = POA, time = UTC+5.5** — inferred from data, not supplied. Uncertainty: latitude 27.5–29.0°, longitude 76.2–77.8°, tilt 25–41°. Climate-consistent: yes.

## Task 2a — conditional model with solar-geometry features

Identical whole-day hold-out and month-blocked rolling-origin CV as Task A (the protocol already in use; the brief's "day-blocked K-fold" refers to the same day-blocked splitting). Previous models are kept; nothing was overwritten. New features: solar elevation/azimuth/zenith, air mass, clear-sky GHI and POA, and clearsky_index = Gt / clear-sky POA (denominator floored at 50 W/m², clipped to (0.0, 1.5)).

| Feature set | # features | CV-selected model | CV MAE | Test MAE | Test R² | Best on test | vs env_time test MAE |
|---|---|---|---|---|---|---|---|
| `env` | 6 | lasso | 6.07 ± 1.48 | 5.82 | 0.9673 | random_forest (5.62) | +24.5 % |
| `env_time` | 10 | random_forest | 5.73 ± 1.45 | 4.67 | 0.9715 | lightgbm (4.64) | +0.0 % |
| `env_solar` | 13 | random_forest | 5.67 ± 1.18 | 4.85 | 0.9706 | random_forest (4.85) | +3.9 % |
| `env_time_solar` | 17 | random_forest | 5.65 ± 1.41 | 4.68 | 0.9715 | xgboost (4.65) | +0.2 % |

**Promotion gate** (lower mean CV MAE AND wins a strict majority of paired CV folds; the test set is never used). Incumbent `conditional_env_time`, CV MAE 5.731:

| Challenger | CV MAE | Paired folds won | Promoted? |
|---|---|---|---|
| `conditional_env_solar` | 5.671 | 7/10 | yes |
| `conditional_env_time_solar` | 5.653 | 8/10 | yes |

**Time-aware model used by `predict_conditional(timestamp=…)` and day-ahead: `conditional_env_time_solar`.**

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

Model: `conditional_env_time_solar`. Alignment: hourly subset: measured samples at whole local hours = ERA5 hour midpoints (UTC+5:30); no interpolation of ERA5. Rows: 3083 whole-hour samples matched; 2497 trainable rows scored (382 on held-out days). **24 rows (1.0 %) were excluded because ERA5 POA irradiance was below 100 W/m² while the site measured ≥ 100** — in deployment those hours would be hard out-of-domain. Hours where ERA5 is sunny but the site was < 100 W/m² cannot be scored at all (source file pre-filtered), so Tier 2 is censored towards sunny site conditions and is optimistic.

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
| S0 measured, instantaneous (Tier 1) | 4.53 | 8.13 | 0.969 | 4.1 % | - | - |
| S1 + hour-mean inputs (resolution) | 7.51 | 12.70 | 0.925 | 6.8 % | +2.98 | 18 % |
| S2 + estimated module temperature | 7.60 | 12.66 | 0.925 | 6.9 % | +0.09 | 1 % |
| S3 + ERA5 irradiance | 21.07 | 28.97 | 0.609 | 19.0 % | +13.47 | 82 % |
| S4 + ERA5 air temperature & wind (Tier 2) | 20.93 | 28.77 | 0.615 | 18.9 % | -0.14 | -1 % |

One input at a time from S0 (order-free view):

| Swap only | MAE | ΔMAE vs S0 |
|---|---|---|
| hour-mean inputs | 7.51 | +2.98 |
| estimated module temperature | 4.57 | +0.04 |
| ERA5 irradiance | 21.44 | +16.91 |
| ERA5 Tamb & wind | 4.66 | +0.12 |

**All days (stability check; model in-sample on dev days)** — degradation factor Tier 2 / Tier 1 = **6.9×**

| Step | MAE | RMSE | R² | nMAE | ΔMAE | Share of gap |
|---|---|---|---|---|---|---|
| S0 measured, instantaneous (Tier 1) | 3.66 | 6.74 | 0.979 | 3.5 % | - | - |
| S1 + hour-mean inputs (resolution) | 8.00 | 14.20 | 0.907 | 7.5 % | +4.34 | 20 % |
| S2 + estimated module temperature | 8.11 | 14.23 | 0.907 | 7.7 % | +0.11 | 1 % |
| S3 + ERA5 irradiance | 25.24 | 35.41 | 0.424 | 23.8 % | +17.14 | 80 % |
| S4 + ERA5 air temperature & wind (Tier 2) | 25.21 | 35.35 | 0.425 | 23.8 % | -0.04 | -0 % |

One input at a time from S0 (order-free view):

| Swap only | MAE | ΔMAE vs S0 |
|---|---|---|
| hour-mean inputs | 8.00 | +4.34 |
| estimated module temperature | 3.94 | +0.28 |
| ERA5 irradiance | 25.71 | +22.05 |
| ERA5 Tamb & wind | 4.15 | +0.49 |

### 4. Tier 2 stratified (held-out days; strata by MEASURED conditions)

| Stratum | n | Tier 1 MAE | Tier 2 MAE | Tier 2 R² |
|---|---|---|---|---|
| gt:100-300 | 71 | 2.33 | 23.14 | -9.795 |
| gt:300-600 | 129 | 4.82 | 22.85 | -1.251 |
| gt:600-900 | 159 | 4.87 | 18.59 | -0.278 |
| gt:900+ | 23 | 7.37 | 19.59 | -5.304 |
| tod:afternoon | 150 | 4.37 | 21.42 | 0.564 |
| tod:midday | 162 | 5.63 | 22.15 | 0.277 |
| tod:morning | 70 | 2.33 | 17.08 | 0.016 |
| month:01 | 26 | 5.53 | 32.10 | 0.024 |
| month:02 | 35 | 5.92 | 12.13 | 0.864 |
| month:03 | 43 | 6.25 | 20.40 | 0.744 |
| month:04 | 30 | 4.41 | 11.21 | 0.919 |
| month:05 | 37 | 3.03 | 14.76 | 0.793 |
| month:06 | 35 | 2.28 | 12.12 | 0.754 |
| month:07 | 13 | 3.43 | 29.03 | 0.412 |
| month:08 | 38 | 9.47 | 37.65 | 0.068 |
| month:09 | 22 | 3.95 | 10.31 | 0.857 |
| month:10 | 42 | 2.81 | 11.77 | 0.879 |
| month:11 | 29 | 3.15 | 35.09 | 0.114 |
| month:12 | 32 | 2.70 | 31.51 | 0.305 |

### 5. Tier 2 error figures stored in the model metadata (source of day-ahead `expected_mae`)

Regime = the gridded INPUT Gt (what is known when forecasting). Always returned with `expected_mae_extrapolated=True`: Tier 2 is a lower bound on day-ahead error.

| Input Gt regime | n | MAE | 90 % abs-error band | Source |
|---|---|---|---|---|
| global | 382 | 20.93 | ±46.87 | held-out days |
| 100-300 | 39 | 10.97 | ±23.36 | held-out days |
| 300-600 | 136 | 23.30 | ±47.79 | held-out days |
| 600-900 | 145 | 24.40 | ±51.32 | held-out days |
| 900+ | 62 | 13.91 | ±28.47 | held-out days |

Tier 1 headline for this model (10-min held-out test set): 4.68 W.
