# Model comparison — Part A

All models evaluated on identical splits. Metrics in watts unless stated. MAPE is computed only on rows with Pmax ≥ 20 W because it explodes near zero. Pmax is recorded in whole watts, so MAE has an irreducible floor of ≈0.25 W. Validity domain: Gt ≥ 100 W/m².

## Task A — conditional mapping, feature set `env_time`
Features (10): `irradiance, module_temp, ambient_temp, wind_speed, temp_delta, gt_x_temp, tod_sin, tod_cos, doy_sin, doy_cos`  
Dev rows 15228, test rows 2727 on 51 held-out days. test = held-out whole days (stratified by month), trainable (unflagged) rows only.  
CV: day-blocked 10-fold (whole days, stratified by month), folds k1(n=1495), k2(n=1569), k3(n=1576), k4(n=1428), k5(n=1578), k6(n=1510), k7(n=1546), k8(n=1543), k9(n=1477), k10(n=1506).  
Selected for persistence (rule: lowest mean CV MAE): **`gradient_boosting`**. Lowest test MAE: `lightgbm`.

| Rank | Model | CV MAE (mean ± std) | Test MAE | vs best | Test RMSE | Test R² | Test MAPE % (Pmax≥20 W) | Fit s |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | lightgbm | 4.63 ± 0.51 | 4.64 | best | 8.63 | 0.9713 | 5.24 | 0.3 |
| 2 | xgboost | 4.62 ± 0.51 | 4.66 | +0.5% | 8.61 | 0.9715 | 5.28 | 0.3 |
| 3 | random_forest | 4.67 ± 0.49 | 4.67 | +0.7% | 8.61 | 0.9715 | 5.31 | 0.9 |
| 4 | gradient_boosting | 4.61 ± 0.51 | 4.68 | +1.0% | 8.52 | 0.9720 | 5.32 | 6.3 |
| 5 | mlp | 5.17 ± 0.49 | 5.41 | +16.6% | 8.96 | 0.9691 | 6.64 | 0.8 |
| 6 | linear | 5.40 ± 0.36 | 5.51 | +18.8% | 8.98 | 0.9689 | 6.56 | 0.0 |
| 7 | ridge | 5.40 ± 0.36 | 5.51 | +18.8% | 8.98 | 0.9689 | 6.56 | 0.0 |
| 8 | lasso | 5.41 ± 0.36 | 5.51 | +18.8% | 8.99 | 0.9689 | 6.56 | 0.5 |
| 9 | pvwatts_physics *(baseline, no training)* | - | 8.08 | +74.3% | 11.21 | 0.9516 | 8.52 | 0.0 |
| 10 | mean | 44.15 ± 1.31 | 44.83 | +866.8% | 51.18 | -0.0083 | 67.05 | 0.0 |

The best simple model (`linear`) is 18.8% worse than the best (`lightgbm`) on test MAE (threshold for 'competitive': 5%).

### Stratified test MAE (W) — top 3 by test MAE + the physics baseline

Temperature quartile edges come from the dev (training) data. Ramp = |ΔGt| over 30 min > 100 W/m²; `unknown` = t−30 min not observed.

| Stratum | n | lightgbm | xgboost | random_forest | pvwatts_physics |
|---|---:|---:|---:|---:|---:|
| gt:100-300 | 716 | 2.59 | 2.57 | 2.62 | 3.99 |
| gt:300-600 | 840 | 4.81 | 4.91 | 5.00 | 7.58 |
| gt:600-900 | 1038 | 5.46 | 5.49 | 5.43 | 10.69 |
| gt:900+ | 133 | 8.09 | 7.90 | 7.66 | 12.90 |
| temp:Q1 (min..34C) | 579 | 3.31 | 3.35 | 3.44 | 5.53 |
| temp:Q2 (34..43C) | 633 | 3.78 | 3.85 | 3.93 | 7.48 |
| temp:Q3 (43..51C) | 690 | 5.09 | 5.16 | 5.22 | 9.64 |
| temp:Q4 (51..maxC) | 825 | 5.84 | 5.79 | 5.64 | 9.05 |
| tod:afternoon | 938 | 3.77 | 3.83 | 3.93 | 6.06 |
| tod:midday | 1091 | 6.38 | 6.36 | 6.18 | 11.15 |
| tod:morning | 698 | 3.08 | 3.13 | 3.30 | 6.01 |
| ramp:ramping | 984 | 5.89 | 5.92 | 5.90 | 8.10 |
| ramp:stable | 1523 | 4.05 | 4.05 | 4.09 | 8.30 |
| ramp:unknown | 220 | 3.08 | 3.24 | 3.17 | 6.83 |
| month:01 | 207 | 5.33 | 5.26 | 5.15 | 8.57 |
| month:02 | 220 | 6.77 | 7.36 | 7.07 | 13.11 |
| month:03 | 288 | 4.58 | 4.62 | 4.70 | 9.35 |
| month:04 | 233 | 3.71 | 3.79 | 3.56 | 6.91 |
| month:05 | 281 | 3.27 | 3.09 | 3.22 | 4.51 |
| month:06 | 254 | 2.68 | 2.70 | 3.00 | 5.30 |
| month:07 | 100 | 4.71 | 4.72 | 4.67 | 6.18 |
| month:08 | 267 | 10.29 | 9.90 | 9.82 | 10.06 |
| month:09 | 189 | 4.47 | 4.75 | 4.58 | 7.72 |
| month:10 | 292 | 3.09 | 3.19 | 3.24 | 9.84 |
| month:11 | 188 | 4.06 | 4.16 | 4.04 | 9.57 |
| month:12 | 208 | 2.58 | 2.45 | 2.90 | 4.98 |

### Stratified test RMSE (W) — top 3

| Stratum | n | lightgbm | xgboost | random_forest | pvwatts_physics |
|---|---:|---:|---:|---:|---:|
| gt:100-300 | 716 | 4.04 | 4.01 | 4.13 | 5.29 |
| gt:300-600 | 840 | 8.58 | 8.60 | 8.70 | 10.64 |
| gt:600-900 | 1038 | 10.00 | 9.97 | 9.85 | 13.63 |
| gt:900+ | 133 | 13.90 | 13.76 | 13.86 | 16.16 |
| temp:Q1 (min..34C) | 579 | 5.82 | 5.84 | 5.93 | 8.01 |
| temp:Q2 (34..43C) | 633 | 6.28 | 6.32 | 6.55 | 9.96 |
| temp:Q3 (43..51C) | 690 | 9.76 | 9.74 | 9.77 | 12.66 |
| temp:Q4 (51..maxC) | 825 | 10.61 | 10.53 | 10.37 | 12.66 |
| tod:afternoon | 938 | 6.80 | 6.84 | 7.00 | 8.55 |
| tod:midday | 1091 | 11.28 | 11.19 | 11.07 | 14.48 |
| tod:morning | 698 | 5.48 | 5.55 | 5.66 | 8.08 |
| ramp:ramping | 984 | 10.68 | 10.70 | 10.55 | 11.52 |
| ramp:stable | 1523 | 7.28 | 7.19 | 7.35 | 10.85 |
| ramp:unknown | 220 | 6.81 | 6.97 | 6.84 | 12.07 |
| month:01 | 207 | 8.98 | 8.83 | 8.99 | 11.85 |
| month:02 | 220 | 11.49 | 11.88 | 11.77 | 16.09 |
| month:03 | 288 | 8.13 | 8.26 | 8.34 | 11.96 |
| month:04 | 233 | 7.23 | 7.21 | 6.94 | 9.39 |
| month:05 | 281 | 5.78 | 5.63 | 5.74 | 6.52 |
| month:06 | 254 | 4.57 | 4.60 | 4.92 | 6.93 |
| month:07 | 100 | 8.43 | 8.48 | 8.49 | 9.14 |
| month:08 | 267 | 16.76 | 16.37 | 16.24 | 15.85 |
| month:09 | 189 | 8.01 | 8.22 | 8.28 | 10.59 |
| month:10 | 292 | 4.57 | 4.76 | 4.76 | 11.88 |
| month:11 | 188 | 6.78 | 6.64 | 6.62 | 11.62 |
| month:12 | 208 | 3.44 | 3.36 | 3.68 | 6.07 |

### Prediction interval — `gradient_boosting`
Split-conformal, α = 0.1, half-widths from out-of-fold CV residuals per Gt regime: global: ±9.83 W, 100-300: ±5.67 W, 300-600: ±12.50 W, 600-900: ±11.05 W, 900+: ±14.67 W. Empirical test coverage 0.901 (target 0.90), mean width 20.52 W.

## Task A — conditional mapping, feature set `env`
Features (6): `irradiance, module_temp, ambient_temp, wind_speed, temp_delta, gt_x_temp`  
Dev rows 15228, test rows 2727 on 51 held-out days. test = held-out whole days (stratified by month), trainable (unflagged) rows only.  
CV: day-blocked 10-fold (whole days, stratified by month), folds k1(n=1495), k2(n=1569), k3(n=1576), k4(n=1428), k5(n=1578), k6(n=1510), k7(n=1546), k8(n=1543), k9(n=1477), k10(n=1506).  
Selected for persistence (rule: lowest mean CV MAE): **`gradient_boosting`**. Lowest test MAE: `random_forest`.

| Rank | Model | CV MAE (mean ± std) | Test MAE | vs best | Test RMSE | Test R² | Test MAPE % (Pmax≥20 W) | Fit s |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | random_forest | 5.55 ± 0.39 | 5.62 | best | 9.19 | 0.9675 | 6.33 | 0.6 |
| 2 | gradient_boosting | 5.45 ± 0.41 | 5.62 | +0.1% | 9.18 | 0.9675 | 6.37 | 5.4 |
| 3 | mlp | 5.63 ± 0.41 | 5.65 | +0.5% | 9.21 | 0.9674 | 6.50 | 0.4 |
| 4 | lightgbm | 5.54 ± 0.41 | 5.66 | +0.8% | 9.22 | 0.9673 | 6.37 | 0.3 |
| 5 | xgboost | 5.54 ± 0.42 | 5.68 | +1.2% | 9.23 | 0.9672 | 6.39 | 0.3 |
| 6 | linear | 5.66 ± 0.39 | 5.82 | +3.5% | 9.22 | 0.9673 | 6.81 | 0.0 |
| 7 | ridge | 5.66 ± 0.39 | 5.82 | +3.5% | 9.22 | 0.9673 | 6.81 | 0.0 |
| 8 | lasso | 5.66 ± 0.39 | 5.82 | +3.5% | 9.22 | 0.9673 | 6.80 | 0.3 |
| 9 | pvwatts_physics *(baseline, no training)* | - | 8.08 | +43.9% | 11.21 | 0.9516 | 8.52 | 0.0 |
| 10 | mean | 44.15 ± 1.31 | 44.83 | +697.9% | 51.18 | -0.0083 | 67.05 | 0.0 |

**A simple model is competitive:** `linear` is within 3.5% of the best (`random_forest`) on test MAE.

### Stratified test MAE (W) — top 3 by test MAE + the physics baseline

Temperature quartile edges come from the dev (training) data. Ramp = |ΔGt| over 30 min > 100 W/m²; `unknown` = t−30 min not observed.

| Stratum | n | random_forest | gradient_boosting | mlp | pvwatts_physics |
|---|---:|---:|---:|---:|---:|
| gt:100-300 | 716 | 3.11 | 3.20 | 3.39 | 3.99 |
| gt:300-600 | 840 | 5.92 | 5.90 | 5.86 | 7.58 |
| gt:600-900 | 1038 | 6.75 | 6.70 | 6.71 | 10.69 |
| gt:900+ | 133 | 8.40 | 8.56 | 8.13 | 12.90 |
| temp:Q1 (min..34C) | 579 | 4.11 | 4.14 | 4.40 | 5.53 |
| temp:Q2 (34..43C) | 633 | 4.58 | 4.60 | 4.82 | 7.48 |
| temp:Q3 (43..51C) | 690 | 6.04 | 6.08 | 6.05 | 9.64 |
| temp:Q4 (51..maxC) | 825 | 7.12 | 7.07 | 6.83 | 9.05 |
| tod:afternoon | 938 | 4.79 | 4.80 | 5.02 | 6.06 |
| tod:midday | 1091 | 7.35 | 7.31 | 7.28 | 11.15 |
| tod:morning | 698 | 4.02 | 4.10 | 3.95 | 6.01 |
| ramp:ramping | 984 | 6.63 | 6.60 | 6.56 | 8.10 |
| ramp:stable | 1523 | 5.23 | 5.24 | 5.30 | 8.30 |
| ramp:unknown | 220 | 3.80 | 3.94 | 3.94 | 6.83 |
| month:01 | 207 | 5.49 | 5.52 | 5.81 | 8.57 |
| month:02 | 220 | 8.26 | 8.52 | 8.06 | 13.11 |
| month:03 | 288 | 6.01 | 5.83 | 6.11 | 9.35 |
| month:04 | 233 | 5.17 | 5.30 | 4.79 | 6.91 |
| month:05 | 281 | 3.92 | 3.79 | 3.77 | 4.51 |
| month:06 | 254 | 4.73 | 5.12 | 4.61 | 5.30 |
| month:07 | 100 | 6.54 | 6.66 | 6.83 | 6.18 |
| month:08 | 267 | 9.63 | 9.62 | 9.70 | 10.06 |
| month:09 | 189 | 4.91 | 4.71 | 4.43 | 7.72 |
| month:10 | 292 | 4.13 | 4.22 | 3.81 | 9.84 |
| month:11 | 188 | 4.67 | 4.56 | 3.96 | 9.57 |
| month:12 | 208 | 4.30 | 3.98 | 6.49 | 4.98 |

### Stratified test RMSE (W) — top 3

| Stratum | n | random_forest | gradient_boosting | mlp | pvwatts_physics |
|---|---:|---:|---:|---:|---:|
| gt:100-300 | 716 | 4.51 | 4.60 | 4.73 | 5.29 |
| gt:300-600 | 840 | 9.35 | 9.30 | 9.38 | 10.64 |
| gt:600-900 | 1038 | 10.55 | 10.47 | 10.49 | 13.63 |
| gt:900+ | 133 | 14.19 | 14.59 | 14.24 | 16.16 |
| temp:Q1 (min..34C) | 579 | 6.44 | 6.41 | 6.53 | 8.01 |
| temp:Q2 (34..43C) | 633 | 6.96 | 6.94 | 7.19 | 9.96 |
| temp:Q3 (43..51C) | 690 | 10.18 | 10.24 | 10.33 | 12.66 |
| temp:Q4 (51..maxC) | 825 | 11.24 | 11.19 | 11.02 | 12.66 |
| tod:afternoon | 938 | 7.52 | 7.52 | 7.71 | 8.55 |
| tod:midday | 1091 | 11.77 | 11.73 | 11.75 | 14.48 |
| tod:morning | 698 | 6.14 | 6.19 | 5.97 | 8.08 |
| ramp:ramping | 984 | 11.03 | 11.04 | 11.02 | 11.52 |
| ramp:stable | 1523 | 8.07 | 8.02 | 8.08 | 10.85 |
| ramp:unknown | 220 | 7.19 | 7.43 | 7.48 | 12.07 |
| month:01 | 207 | 9.16 | 9.12 | 9.28 | 11.85 |
| month:02 | 220 | 12.35 | 12.46 | 12.26 | 16.09 |
| month:03 | 288 | 9.14 | 9.08 | 9.43 | 11.96 |
| month:04 | 233 | 8.21 | 8.34 | 7.89 | 9.39 |
| month:05 | 281 | 6.25 | 6.06 | 6.10 | 6.52 |
| month:06 | 254 | 6.48 | 6.66 | 6.30 | 6.93 |
| month:07 | 100 | 9.47 | 9.25 | 9.33 | 9.14 |
| month:08 | 267 | 16.33 | 16.40 | 16.30 | 15.85 |
| month:09 | 189 | 8.24 | 8.19 | 7.95 | 10.59 |
| month:10 | 292 | 5.82 | 5.90 | 5.57 | 11.88 |
| month:11 | 188 | 7.08 | 6.99 | 6.54 | 11.62 |
| month:12 | 208 | 5.23 | 4.74 | 7.28 | 6.07 |

### Prediction interval — `gradient_boosting`
Split-conformal, α = 0.1, half-widths from out-of-fold CV residuals per Gt regime: global: ±11.44 W, 100-300: ±6.49 W, 300-600: ±13.01 W, 600-900: ±13.23 W, 900+: ±14.44 W. Empirical test coverage 0.898 (target 0.90), mean width 22.91 W.

## Task A — conditional mapping, feature set `env_solar`
Features (13): `irradiance, module_temp, ambient_temp, wind_speed, temp_delta, gt_x_temp, solar_elevation, solar_azimuth, solar_zenith, airmass, clearsky_ghi, clearsky_poa, clearsky_index`  
Dev rows 15228, test rows 2727 on 51 held-out days. test = held-out whole days (stratified by month), trainable (unflagged) rows only.  
CV: day-blocked 10-fold (whole days, stratified by month), folds k1(n=1495), k2(n=1569), k3(n=1576), k4(n=1428), k5(n=1578), k6(n=1510), k7(n=1546), k8(n=1543), k9(n=1477), k10(n=1506).  
Selected for persistence (rule: lowest mean CV MAE): **`xgboost`**. Lowest test MAE: `random_forest`.

| Rank | Model | CV MAE (mean ± std) | Test MAE | vs best | Test RMSE | Test R² | Test MAPE % (Pmax≥20 W) | Fit s |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | random_forest | 4.74 ± 0.50 | 4.85 | best | 8.74 | 0.9706 | 5.43 | 2.0 |
| 2 | xgboost | 4.73 ± 0.50 | 4.88 | +0.5% | 8.73 | 0.9707 | 5.45 | 1.5 |
| 3 | lightgbm | 4.78 ± 0.53 | 4.92 | +1.4% | 8.73 | 0.9707 | 5.47 | 1.0 |
| 4 | gradient_boosting | 4.73 ± 0.52 | 4.96 | +2.1% | 8.82 | 0.9701 | 5.49 | 39.4 |
| 5 | mlp | 4.83 ± 0.47 | 5.10 | +5.0% | 8.76 | 0.9705 | 5.86 | 2.4 |
| 6 | linear | 5.24 ± 0.42 | 5.34 | +10.0% | 8.88 | 0.9696 | 6.28 | 0.0 |
| 7 | ridge | 5.24 ± 0.42 | 5.34 | +10.0% | 8.88 | 0.9696 | 6.28 | 0.0 |
| 8 | lasso | 5.24 ± 0.41 | 5.34 | +10.1% | 8.88 | 0.9696 | 6.29 | 1.3 |
| 9 | pvwatts_physics *(baseline, no training)* | - | 8.08 | +66.5% | 11.21 | 0.9516 | 8.52 | 0.0 |
| 10 | mean | 44.15 ± 1.31 | 44.83 | +823.5% | 51.18 | -0.0083 | 67.05 | 0.0 |

The best simple model (`linear`) is 10.0% worse than the best (`random_forest`) on test MAE (threshold for 'competitive': 5%).

### Stratified test MAE (W) — top 3 by test MAE + the physics baseline

Temperature quartile edges come from the dev (training) data. Ramp = |ΔGt| over 30 min > 100 W/m²; `unknown` = t−30 min not observed.

| Stratum | n | random_forest | xgboost | lightgbm | pvwatts_physics |
|---|---:|---:|---:|---:|---:|
| gt:100-300 | 716 | 2.58 | 2.61 | 2.66 | 3.99 |
| gt:300-600 | 840 | 5.17 | 5.11 | 5.09 | 7.58 |
| gt:600-900 | 1038 | 5.74 | 5.78 | 5.88 | 10.69 |
| gt:900+ | 133 | 8.16 | 8.68 | 8.60 | 12.90 |
| temp:Q1 (min..34C) | 579 | 3.61 | 3.57 | 3.57 | 5.53 |
| temp:Q2 (34..43C) | 633 | 4.17 | 4.09 | 4.14 | 7.48 |
| temp:Q3 (43..51C) | 690 | 5.40 | 5.47 | 5.52 | 9.64 |
| temp:Q4 (51..maxC) | 825 | 5.79 | 5.91 | 5.97 | 9.05 |
| tod:afternoon | 938 | 4.04 | 3.98 | 4.07 | 6.06 |
| tod:midday | 1091 | 6.50 | 6.68 | 6.68 | 11.15 |
| tod:morning | 698 | 3.38 | 3.28 | 3.33 | 6.01 |
| ramp:ramping | 984 | 6.07 | 6.17 | 6.22 | 8.10 |
| ramp:stable | 1523 | 4.30 | 4.25 | 4.32 | 8.30 |
| ramp:unknown | 220 | 3.27 | 3.46 | 3.33 | 6.83 |
| month:01 | 207 | 5.65 | 5.74 | 5.91 | 8.57 |
| month:02 | 220 | 7.43 | 7.22 | 7.11 | 13.11 |
| month:03 | 288 | 4.79 | 4.96 | 5.08 | 9.35 |
| month:04 | 233 | 3.80 | 3.96 | 3.85 | 6.91 |
| month:05 | 281 | 3.18 | 3.18 | 3.19 | 4.51 |
| month:06 | 254 | 3.04 | 2.84 | 2.93 | 5.30 |
| month:07 | 100 | 4.41 | 4.98 | 4.93 | 6.18 |
| month:08 | 267 | 10.01 | 10.35 | 10.46 | 10.06 |
| month:09 | 189 | 4.56 | 4.40 | 4.23 | 7.72 |
| month:10 | 292 | 3.46 | 3.44 | 3.58 | 9.84 |
| month:11 | 188 | 4.45 | 4.17 | 4.36 | 9.57 |
| month:12 | 208 | 3.28 | 3.31 | 3.29 | 4.98 |

### Stratified test RMSE (W) — top 3

| Stratum | n | random_forest | xgboost | lightgbm | pvwatts_physics |
|---|---:|---:|---:|---:|---:|
| gt:100-300 | 716 | 4.02 | 4.05 | 4.06 | 5.29 |
| gt:300-600 | 840 | 8.80 | 8.70 | 8.74 | 10.64 |
| gt:600-900 | 1038 | 10.06 | 10.00 | 10.07 | 13.63 |
| gt:900+ | 133 | 14.15 | 14.64 | 14.06 | 16.16 |
| temp:Q1 (min..34C) | 579 | 5.98 | 5.91 | 5.89 | 8.01 |
| temp:Q2 (34..43C) | 633 | 6.77 | 6.46 | 6.59 | 9.96 |
| temp:Q3 (43..51C) | 690 | 9.98 | 10.02 | 9.96 | 12.66 |
| temp:Q4 (51..maxC) | 825 | 10.44 | 10.54 | 10.54 | 12.66 |
| tod:afternoon | 938 | 6.95 | 6.86 | 6.89 | 8.55 |
| tod:midday | 1091 | 11.33 | 11.38 | 11.35 | 14.48 |
| tod:morning | 698 | 5.73 | 5.63 | 5.70 | 8.08 |
| ramp:ramping | 984 | 10.80 | 10.81 | 10.79 | 11.52 |
| ramp:stable | 1523 | 7.39 | 7.30 | 7.35 | 10.85 |
| ramp:unknown | 220 | 6.91 | 7.24 | 6.97 | 12.07 |
| month:01 | 207 | 9.25 | 9.26 | 9.47 | 11.85 |
| month:02 | 220 | 11.92 | 11.64 | 11.48 | 16.09 |
| month:03 | 288 | 8.32 | 8.50 | 8.55 | 11.96 |
| month:04 | 233 | 7.08 | 7.21 | 7.07 | 9.39 |
| month:05 | 281 | 5.74 | 5.64 | 5.67 | 6.52 |
| month:06 | 254 | 4.94 | 4.74 | 4.80 | 6.93 |
| month:07 | 100 | 8.10 | 9.02 | 8.67 | 9.14 |
| month:08 | 267 | 16.49 | 16.52 | 16.55 | 15.85 |
| month:09 | 189 | 8.43 | 8.15 | 8.01 | 10.59 |
| month:10 | 292 | 5.04 | 4.93 | 5.04 | 11.88 |
| month:11 | 188 | 6.82 | 6.67 | 6.83 | 11.62 |
| month:12 | 208 | 4.10 | 4.07 | 4.16 | 6.07 |

### Prediction interval — `xgboost`
Split-conformal, α = 0.1, half-widths from out-of-fold CV residuals per Gt regime: global: ±10.10 W, 100-300: ±5.57 W, 300-600: ±12.50 W, 600-900: ±11.59 W, 900+: ±14.66 W. Empirical test coverage 0.900 (target 0.90), mean width 20.88 W.

## Task A — conditional mapping, feature set `env_time_solar`
Features (17): `irradiance, module_temp, ambient_temp, wind_speed, temp_delta, gt_x_temp, tod_sin, tod_cos, doy_sin, doy_cos, solar_elevation, solar_azimuth, solar_zenith, airmass, clearsky_ghi, clearsky_poa, clearsky_index`  
Dev rows 15228, test rows 2727 on 51 held-out days. test = held-out whole days (stratified by month), trainable (unflagged) rows only.  
CV: day-blocked 10-fold (whole days, stratified by month), folds k1(n=1495), k2(n=1569), k3(n=1576), k4(n=1428), k5(n=1578), k6(n=1510), k7(n=1546), k8(n=1543), k9(n=1477), k10(n=1506).  
Selected for persistence (rule: lowest mean CV MAE): **`gradient_boosting`**. Lowest test MAE: `xgboost`.

| Rank | Model | CV MAE (mean ± std) | Test MAE | vs best | Test RMSE | Test R² | Test MAPE % (Pmax≥20 W) | Fit s |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | xgboost | 4.61 ± 0.51 | 4.65 | best | 8.60 | 0.9715 | 5.21 | 0.3 |
| 2 | lightgbm | 4.60 ± 0.53 | 4.65 | +0.0% | 8.66 | 0.9711 | 5.21 | 0.3 |
| 3 | gradient_boosting | 4.57 ± 0.51 | 4.66 | +0.1% | 8.50 | 0.9722 | 5.26 | 13.6 |
| 4 | random_forest | 4.62 ± 0.51 | 4.67 | +0.5% | 8.61 | 0.9715 | 5.28 | 2.4 |
| 5 | linear | 5.07 ± 0.46 | 5.09 | +9.5% | 8.76 | 0.9705 | 5.92 | 0.0 |
| 6 | ridge | 5.07 ± 0.46 | 5.09 | +9.5% | 8.76 | 0.9705 | 5.92 | 0.0 |
| 7 | lasso | 5.09 ± 0.45 | 5.11 | +10.0% | 8.77 | 0.9704 | 5.99 | 1.9 |
| 8 | mlp | 5.38 ± 0.49 | 5.55 | +19.4% | 9.03 | 0.9686 | 6.69 | 0.4 |
| 9 | pvwatts_physics *(baseline, no training)* | - | 8.08 | +73.9% | 11.21 | 0.9516 | 8.52 | 0.0 |
| 10 | mean | 44.15 ± 1.31 | 44.83 | +864.1% | 51.18 | -0.0083 | 67.05 | 0.0 |

The best simple model (`linear`) is 9.5% worse than the best (`xgboost`) on test MAE (threshold for 'competitive': 5%).

### Stratified test MAE (W) — top 3 by test MAE + the physics baseline

Temperature quartile edges come from the dev (training) data. Ramp = |ΔGt| over 30 min > 100 W/m²; `unknown` = t−30 min not observed.

| Stratum | n | xgboost | lightgbm | gradient_boosting | pvwatts_physics |
|---|---:|---:|---:|---:|---:|
| gt:100-300 | 716 | 2.50 | 2.54 | 2.58 | 3.99 |
| gt:300-600 | 840 | 4.85 | 4.75 | 4.87 | 7.58 |
| gt:600-900 | 1038 | 5.45 | 5.49 | 5.43 | 10.69 |
| gt:900+ | 133 | 8.75 | 8.79 | 8.47 | 12.90 |
| temp:Q1 (min..34C) | 579 | 3.28 | 3.29 | 3.37 | 5.53 |
| temp:Q2 (34..43C) | 633 | 3.83 | 3.78 | 3.94 | 7.48 |
| temp:Q3 (43..51C) | 690 | 5.26 | 5.21 | 5.22 | 9.64 |
| temp:Q4 (51..maxC) | 825 | 5.74 | 5.80 | 5.64 | 9.05 |
| tod:afternoon | 938 | 3.79 | 3.77 | 3.86 | 6.06 |
| tod:midday | 1091 | 6.39 | 6.43 | 6.30 | 11.15 |
| tod:morning | 698 | 3.07 | 3.05 | 3.16 | 6.01 |
| ramp:ramping | 984 | 5.92 | 5.87 | 5.86 | 8.10 |
| ramp:stable | 1523 | 4.05 | 4.09 | 4.08 | 8.30 |
| ramp:unknown | 220 | 3.12 | 3.04 | 3.26 | 6.83 |
| month:01 | 207 | 5.51 | 5.62 | 5.33 | 8.57 |
| month:02 | 220 | 6.88 | 6.63 | 7.20 | 13.11 |
| month:03 | 288 | 4.74 | 4.62 | 4.62 | 9.35 |
| month:04 | 233 | 3.77 | 3.78 | 4.05 | 6.91 |
| month:05 | 281 | 2.92 | 3.04 | 3.16 | 4.51 |
| month:06 | 254 | 2.68 | 2.73 | 2.68 | 5.30 |
| month:07 | 100 | 4.76 | 4.68 | 4.65 | 6.18 |
| month:08 | 267 | 10.35 | 10.49 | 9.88 | 10.06 |
| month:09 | 189 | 4.55 | 4.41 | 4.36 | 7.72 |
| month:10 | 292 | 3.12 | 3.08 | 3.13 | 9.84 |
| month:11 | 188 | 3.87 | 3.84 | 4.07 | 9.57 |
| month:12 | 208 | 2.61 | 2.77 | 2.69 | 4.98 |

### Stratified test RMSE (W) — top 3

| Stratum | n | xgboost | lightgbm | gradient_boosting | pvwatts_physics |
|---|---:|---:|---:|---:|---:|
| gt:100-300 | 716 | 3.89 | 3.94 | 3.94 | 5.29 |
| gt:300-600 | 840 | 8.61 | 8.51 | 8.54 | 10.64 |
| gt:600-900 | 1038 | 9.81 | 10.00 | 9.72 | 13.63 |
| gt:900+ | 133 | 14.69 | 14.70 | 14.10 | 16.16 |
| temp:Q1 (min..34C) | 579 | 5.77 | 5.73 | 5.78 | 8.01 |
| temp:Q2 (34..43C) | 633 | 6.25 | 6.23 | 6.38 | 9.96 |
| temp:Q3 (43..51C) | 690 | 9.85 | 9.87 | 9.76 | 12.66 |
| temp:Q4 (51..maxC) | 825 | 10.49 | 10.66 | 10.22 | 12.66 |
| tod:afternoon | 938 | 6.75 | 6.73 | 6.81 | 8.55 |
| tod:midday | 1091 | 11.25 | 11.37 | 11.00 | 14.48 |
| tod:morning | 698 | 5.46 | 5.48 | 5.55 | 8.08 |
| ramp:ramping | 984 | 10.73 | 10.73 | 10.46 | 11.52 |
| ramp:stable | 1523 | 7.12 | 7.26 | 7.19 | 10.85 |
| ramp:unknown | 220 | 7.09 | 7.03 | 6.92 | 12.07 |
| month:01 | 207 | 9.11 | 9.14 | 8.90 | 11.85 |
| month:02 | 220 | 11.48 | 11.33 | 11.62 | 16.09 |
| month:03 | 288 | 8.25 | 8.15 | 8.29 | 11.96 |
| month:04 | 233 | 7.12 | 7.17 | 7.25 | 9.39 |
| month:05 | 281 | 5.52 | 5.71 | 5.55 | 6.52 |
| month:06 | 254 | 4.69 | 4.83 | 4.62 | 6.93 |
| month:07 | 100 | 8.61 | 8.19 | 8.38 | 9.14 |
| month:08 | 267 | 16.62 | 16.99 | 15.99 | 15.85 |
| month:09 | 189 | 8.06 | 8.02 | 7.97 | 10.59 |
| month:10 | 292 | 4.62 | 4.66 | 4.75 | 11.88 |
| month:11 | 188 | 6.41 | 6.45 | 6.61 | 11.62 |
| month:12 | 208 | 3.46 | 3.64 | 3.49 | 6.07 |

### Prediction interval — `gradient_boosting`
Split-conformal, α = 0.1, half-widths from out-of-fold CV residuals per Gt regime: global: ±9.90 W, 100-300: ±5.50 W, 300-600: ±12.36 W, 600-900: ±11.26 W, 900+: ±13.97 W. Empirical test coverage 0.904 (target 0.90), mean width 20.44 W.

## Physics baseline — PVWatts, zero training data
pvlib 0.16.1 model chain: measured Gt (already plane-of-array, so no transposition) -> Faiman cell temperature from Gt, Tamb, WS -> `pvwatts_dc` with temperature coefficient -0.0035/°C. Nothing is fitted to the data.  
**Assumption: rated capacity 205 W** — 205 W from the module designation S20_REV205; not recorded in the dataset.  
Rows: trainable (unflagged) rows; 'test' = the held-out whole days used by every trained model.

| Rows | n | MAE | RMSE | R² | nMAE | Bias (pred − measured) |
|---|---:|---:|---:|---:|---:|---:|
| held-out test days | 2727 | 8.08 | 11.21 | 0.9516 | 7.9 % | -3.87 |
| all 2010 trainable rows | 17955 | 7.82 | 10.95 | 0.9530 | 7.9 % | -3.75 |

**Against the trained model:** physics test MAE 8.08 W vs 4.68 W for conditional_env_time (gradient_boosting) on the same held-out rows: **+3.40 W (+73 %) worse**. That is the expected cost of using no site data; it is what a plant with no history can get on day one.

**Capacity sensitivity (±10 %):** 90% capacity (184.5 W): test MAE 15.12 W, bias -13.77 W; 110% capacity (225.5 W): test MAE 8.23 W, bias +6.02 W. Diagnostic only (uses the measured data): the least-squares capacity that best fits the record is 215 W; with the measured module temperature instead of the Faiman estimate the MAE is 7.85 W.

Per-band error stored in the physics metadata (source of `expected_mae` for physics predictions; all 2010 rows, measured weather):

| Gt band | n | MAE | 90 % abs error |
|---|---:|---:|---:|
| global | 17955 | 7.82 | 16.76 |
| 100-300 | 5100 | 3.76 | 8.06 |
| 300-600 | 5790 | 7.51 | 15.53 |
| 600-900 | 6263 | 10.84 | 19.85 |
| 900+ | 802 | 12.38 | 19.62 |

### Stratified test MAE (W) — physics

| Stratum | n | pvwatts_physics |
|---|---:|---:|
| gt:100-300 | 716 | 3.99 |
| gt:300-600 | 840 | 7.58 |
| gt:600-900 | 1038 | 10.69 |
| gt:900+ | 133 | 12.90 |
| temp:Q1 (min..34C) | 579 | 5.53 |
| temp:Q2 (34..43C) | 633 | 7.48 |
| temp:Q3 (43..51C) | 690 | 9.64 |
| temp:Q4 (51..maxC) | 825 | 9.05 |
| tod:afternoon | 938 | 6.06 |
| tod:midday | 1091 | 11.15 |
| tod:morning | 698 | 6.01 |
| ramp:ramping | 939 | 8.10 |
| ramp:stable | 1509 | 8.30 |
| ramp:unknown | 279 | 6.83 |
| month:01 | 207 | 8.57 |
| month:02 | 220 | 13.11 |
| month:03 | 288 | 9.35 |
| month:04 | 233 | 6.91 |
| month:05 | 281 | 4.51 |
| month:06 | 254 | 5.30 |
| month:07 | 100 | 6.18 |
| month:08 | 267 | 10.06 |
| month:09 | 189 | 7.72 |
| month:10 | 292 | 9.84 |
| month:11 | 188 | 9.57 |
| month:12 | 208 | 4.98 |

## Baselines at a glance

Physics is a *conditional* baseline (it needs the weather at the target time), scored on the Task A test rows; persistence, clear-sky-index persistence and climatology are *forecast* baselines scored per horizon. None of them is ever eligible for model selection.

| Baseline | Needs | Task / horizon | Test MAE (W) |
|---|---|---|---:|
| PVWatts physics | site specs + concurrent weather | conditional | 8.08 |
| plain persistence | history | forecast 10 min | 9.19 |
| clear-sky-index persistence | history | forecast 10 min | 7.29 |
| climatology | history | forecast 10 min | 17.51 |
| plain persistence | history | forecast 30 min | 18.40 |
| clear-sky-index persistence | history | forecast 30 min | 10.40 |
| climatology | history | forecast 30 min | 17.66 |
| plain persistence | history | forecast 60 min | 30.55 |
| clear-sky-index persistence | history | forecast 60 min | 13.71 |
| climatology | history | forecast 60 min | 17.57 |

## Task B summary — skill against the best simple baseline (headline)

Three simple baselines are scored on every horizon: plain persistence, clear-sky-index (CSI) persistence with an empirical clear-sky envelope, and climatology. Skill is measured against **whichever of the three has the lowest test MAE at that horizon**, named in the table. Test-set skill leads; CV absolute errors are the cold-start estimate (see the CV caveat in each section).

| Horizon | Plain persist. MAE | CSI persist. MAE (envelope q) | Climatology MAE | **Reference baseline** | Persisted model | Model MAE | **Skill vs reference** | Best fitted on test | its skill vs reference |
|---:|---:|---:|---:|---|---|---:|---:|---|---:|
| 10 min | 9.19 | 7.29 (90th) | 17.51 | **clear-sky-index persistence** | random_forest | 6.72 | **+7.8%** | random_forest | +7.8% |
| 30 min | 18.40 | 10.40 (90th) | 17.66 | **clear-sky-index persistence** | random_forest | 8.82 | **+15.2%** | random_forest | +15.2% |
| 60 min | 30.55 | 13.71 (90th) | 17.57 | **clear-sky-index persistence** | random_forest | 10.48 | **+23.5%** | lightgbm | +24.6% |

## Limitation — target-side censoring makes absolute forecast metrics optimistic

The source file only contains samples with Gt ≥ 100 W/m², so a forecast origin whose target time t+h is missing cannot be scored. In this data, at 10 min, 468 of 13852 valid origins have no target row (mean dGt over the previous 20 min -42.2 W/m² versus -1.9 W/m² when the target exists; Gt falling in 77% versus 50% of cases; mean dPmax -8.4 versus -0.6 W); at 30 min, 1183 of 13852 valid origins have no target row (mean dGt over the previous 20 min -49.4 W/m² versus +1.1 W/m² when the target exists; Gt falling in 81% versus 48% of cases; mean dPmax -10.0 versus -0.0 W); at 60 min, 2122 of 13852 valid origins have no target row (mean dGt over the previous 20 min -51.6 W/m² versus +5.5 W/m² when the target exists; Gt falling in 83% versus 45% of cases; mean dPmax -10.4 versus +0.9 W). Irradiance was falling faster before absent targets, so the censoring is **not random**. Splitting the absent targets (10 min: 286 after the day's last observation (Gt falling in 97%), 182 inside the day (Gt falling in 46%); 30 min: 860 after the day's last observation (Gt falling in 95%), 323 inside the day (Gt falling in 44%); 60 min: 1721 after the day's last observation (Gt falling in 94%), 401 inside the day (Gt falling in 34%)) shows that the effect is concentrated at the **end of the day**: the target falls after the last sample of the day, i.e. into the late-afternoon decline below 100 W/m². Absent targets inside the day show no excess of falling irradiance, so they look like ordinary gaps rather than cloud-driven dips. The excluded cases are therefore disproportionately end-of-day ramp-downs. Absolute forecast MAE/RMSE are therefore **optimistic** relative to real operation, which would also have to forecast those ramp-downs. The **comparison against the baselines remains fair**: plain persistence, clear-sky-index persistence and climatology are scored on exactly the same censored set as every fitted model.

| h = 10 min | n | mean dGt (W/m²) | median dGt | share Gt falling | mean dPmax (W) | median dPmax |
|---|---:|---:|---:|---:|---:|---:|
| target_exists | 13384 | -1.9 | -0.1 | 50% | -0.6 | -1.0 |
| target_absent | 468 | -42.2 | -52.3 | 77% | -8.4 | -10.0 |
| absent_within_day | 182 | -7.6 | +3.0 | 46% | -1.9 | -1.0 |
| absent_after_last_obs_of_day | 286 | -64.2 | -64.7 | 97% | -12.5 | -12.0 |

One-sided Mann–Whitney test (absent-target dGt < existing-target dGt): p = 1e-33.

| h = 30 min | n | mean dGt (W/m²) | median dGt | share Gt falling | mean dPmax (W) | median dPmax |
|---|---:|---:|---:|---:|---:|---:|
| target_exists | 12669 | +1.1 | +4.7 | 48% | -0.0 | +0.0 |
| target_absent | 1183 | -49.4 | -59.3 | 81% | -10.0 | -11.0 |
| absent_within_day | 323 | -6.4 | +11.8 | 44% | -2.0 | +2.0 |
| absent_after_last_obs_of_day | 860 | -65.6 | -65.9 | 95% | -12.9 | -13.0 |

One-sided Mann–Whitney test (absent-target dGt < existing-target dGt): p = 6.9e-118.

| h = 60 min | n | mean dGt (W/m²) | median dGt | share Gt falling | mean dPmax (W) | median dPmax |
|---|---:|---:|---:|---:|---:|---:|
| target_exists | 11730 | +5.5 | +11.6 | 45% | +0.9 | +2.0 |
| target_absent | 2122 | -51.6 | -63.5 | 83% | -10.4 | -12.0 |
| absent_within_day | 401 | +15.9 | +19.4 | 34% | +2.9 | +4.0 |
| absent_after_last_obs_of_day | 1721 | -67.3 | -68.9 | 94% | -13.6 | -14.0 |

One-sided Mann–Whitney test (absent-target dGt < existing-target dGt): p = 4.8e-279.

## Task B — forecast, horizon 10 min
Origins surviving the gap/day/flag validity mask: 13217 of 18581 rows (dev 11195, test 2022 on 50 held-out days).  
Features (26): `pmax_lag0, pmax_lag10, pmax_lag20, pmax_lag30, gt_lag0, gt_lag10, gt_lag20, gt_lag30, pmax_mean30, pmax_std30, gt_mean30, gt_std30, pmax_mean60, pmax_std60, gt_mean60, gt_std60, dgt10, dgt30, module_temp, ambient_temp, wind_speed, temp_delta, target_tod_sin, target_tod_cos, target_doy_sin, target_doy_cos`  
CV validation months: m3(n=1277), m4(n=1111), m5(n=1165), m6(n=1137), m7(n=255), m8(n=727), m9(n=628), m10(n=1146), m11(n=965), m12(n=1017).  
Selected for persistence to disk (rule: lowest mean CV MAE; pool: fitted models only (baselines excluded)): **`random_forest`**. Lowest test MAE among fitted models: `random_forest`.

| Rank | Model | CV MAE (mean ± std) | Test MAE | vs best | Test RMSE | Test R² | Test MAPE % (Pmax≥20 W) | Fit s |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | random_forest | 8.50 ± 5.14 | 6.72 | best | 13.23 | 0.9224 | 8.38 | 2.0 |
| 2 | xgboost | 9.50 ± 5.34 | 6.75 | +0.4% | 13.25 | 0.9222 | 8.48 | 0.9 |
| 3 | gradient_boosting | 9.03 ± 4.88 | 6.84 | +1.7% | 13.18 | 0.9230 | 8.50 | 18.1 |
| 4 | lightgbm | 9.16 ± 5.39 | 6.90 | +2.6% | 13.49 | 0.9193 | 8.61 | 0.3 |
| 5 | linear | 8.85 ± 4.96 | 7.12 | +6.0% | 13.24 | 0.9223 | 9.13 | 0.0 |
| 6 | ridge | 8.84 ± 4.96 | 7.13 | +6.0% | 13.24 | 0.9223 | 9.13 | 0.0 |
| 7 | csi_persistence *(baseline)* | 8.94 ± 5.30 | 7.29 | +8.5% | 14.74 | 0.9037 | 8.85 | 0.0 |
| 8 | mlp | 10.19 ± 5.33 | 7.35 | +9.2% | 13.46 | 0.9197 | 8.97 | 0.5 |
| 9 | lasso | 8.74 ± 4.88 | 7.40 | +10.0% | 13.41 | 0.9203 | 9.35 | 2.6 |
| 10 | persistence *(baseline)* | 10.34 ± 4.50 | 9.19 | +36.7% | 15.47 | 0.8940 | 11.72 | 0.0 |
| 11 | climatology *(baseline)* | 23.95 ± 10.26 | 17.51 | +160.4% | 27.04 | 0.6761 | 21.08 | 0.0 |
| 12 | mean *(baseline)* | 40.95 ± 4.63 | 40.94 | +508.8% | 47.67 | -0.0070 | 54.33 | 0.0 |

### Skill against the best simple baseline

Simple baselines at 10 min — test MAE: plain persistence 9.19 W (CV 10.34), clear-sky-index persistence 7.29 W (CV 8.94), climatology 17.51 W (CV 23.95). Clear-sky-index persistence uses the 90th-percentile envelope (chosen by CV). **Reference for skill = best simple baseline on test: clear-sky-index persistence** (best in CV: clear-sky-index persistence). Skill = 1 − MAE_model / MAE_reference.

| Model | Test MAE | **Skill vs clear-sky-index persistence (test)** | Beats it? | Skill vs clear-sky-index persistence (CV) | Folds beaten (CV) | vs plain | vs CSI | vs climatology |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|
| random_forest | 6.72 | **+7.8%** | YES | +5.0% | 9/10 | +26.9% | +7.8% | +61.6% |
| xgboost | 6.75 | **+7.5%** | YES | -6.2% | 1/10 | +26.6% | +7.5% | +61.4% |
| gradient_boosting | 6.84 | **+6.2%** | YES | -1.0% | 4/10 | +25.6% | +6.2% | +60.9% |
| lightgbm | 6.90 | **+5.4%** | YES | -2.5% | 1/10 | +24.9% | +5.4% | +60.6% |
| linear | 7.12 | **+2.3%** | YES | +1.0% | 5/10 | +22.5% | +2.3% | +59.3% |
| ridge | 7.13 | **+2.3%** | YES | +1.1% | 5/10 | +22.5% | +2.3% | +59.3% |
| mlp | 7.35 | **-0.7%** | NO | -14.0% | 1/10 | +20.1% | -0.7% | +58.0% |
| lasso | 7.40 | **-1.4%** | NO | +2.3% | 7/10 | +19.5% | -1.4% | +57.7% |
| persistence *(baseline)* | 9.19 | **-26.0%** | NO | -15.6% | 1/10 | — | -26.0% | +47.5% |
| climatology *(baseline)* | 17.51 | **-140.0%** | NO | -167.9% | 0/10 | -90.4% | -140.0% | — |
| mean *(baseline)* | 40.94 | **-461.2%** | NO | -357.9% | 0/10 | -345.3% | -461.2% | -133.8% |

### Clear-sky-index baseline provenance

Envelope E(tod, month) = high quantile of Pmax per (10-min time-of-day, month) cell, smoothed by a centred rolling median over 3 adjacent bins, re-fitted inside every CV fold from that fold's training rows only, and on all dev days for the test score. Quantile search: q=0.9: CV MAE 8.94; q=0.95: CV MAE 9.12 → kept q = 0.9.

*Caveat on CV vs test:* a CV validation month never appears in its training months, so its envelope is borrowed from the nearest training month. This mirrors a genuine cold start, where the baseline would also lack the upcoming month's profile, so both model and baseline are handicapped — though the profile likely degrades more. Lead with the test-set skill; read the CV absolute errors as the cold-start estimate.

| Fold training months | rows | denominator < 5 W → plain persistence | target-envelope cells: exact / nearest-month / pooled / missing |
|---|---:|---:|---|
| 1–2 | 1277 | 46 | 0 / 1252 / 0 / 25 |
| 1–3 | 1111 | 30 | 0 / 1099 / 0 / 12 |
| 1–4 | 1165 | 40 | 0 / 1149 / 0 / 16 |
| 1–5 | 1137 | 4 | 0 / 1134 / 0 / 3 |
| 1–6 | 255 | 1 | 0 / 255 / 0 / 0 |
| 1–7 | 727 | 0 | 0 / 727 / 0 / 0 |
| 1–8 | 628 | 0 | 0 / 628 / 0 / 0 |
| 1–9 | 1146 | 0 | 0 / 1146 / 0 / 0 |
| 1–10 | 965 | 0 | 0 / 965 / 0 / 0 |
| 1–11 | 1017 | 0 | 0 / 1017 / 0 / 0 |
| all dev days (test score) | 2022 | 0 | 2019 / 3 / 0 / 0 |

Denominator fallbacks to plain persistence: 121 of 9428 CV predictions, 0 of 2022 test predictions.

### Stratified test MAE (W) — top 3 fitted models + the three simple baselines
Gt regime, temperature and ramp are measured at the forecast origin t (known when the forecast is issued); month and time of day refer to the target time t+h.

| Stratum | n | random_forest | xgboost | gradient_boosting | persistence | csi_persistence | climatology |
|---|---:|---:|---:|---:|---:|---:|---:|
| gt:100-300 | 337 | 6.05 | 6.28 | 6.50 | 9.29 | 6.68 | 18.48 |
| gt:300-600 | 761 | 6.91 | 6.70 | 6.84 | 10.70 | 7.81 | 14.92 |
| gt:600-900 | 822 | 6.54 | 6.71 | 6.69 | 7.69 | 6.76 | 18.34 |
| gt:900+ | 102 | 9.00 | 8.96 | 9.22 | 9.71 | 9.81 | 26.84 |
| temp:Q1 (min..37C) | 441 | 5.91 | 5.95 | 6.11 | 9.34 | 6.42 | 18.70 |
| temp:Q2 (37..44C) | 490 | 6.13 | 5.89 | 6.14 | 8.98 | 6.66 | 17.68 |
| temp:Q3 (44..50C) | 501 | 6.35 | 6.81 | 6.79 | 9.11 | 7.30 | 17.16 |
| temp:Q4 (50..maxC) | 590 | 8.15 | 8.01 | 8.02 | 9.34 | 8.48 | 16.77 |
| tod:afternoon | 773 | 5.97 | 6.11 | 6.12 | 9.40 | 6.49 | 16.18 |
| tod:midday | 844 | 8.46 | 8.30 | 8.50 | 9.30 | 8.93 | 21.46 |
| tod:morning | 405 | 4.54 | 4.73 | 4.76 | 8.57 | 5.42 | 11.81 |
| ramp:ramping | 750 | 8.77 | 8.58 | 8.68 | 11.99 | 9.44 | 18.50 |
| ramp:stable | 1272 | 5.52 | 5.67 | 5.75 | 7.55 | 6.03 | 16.93 |
| month:01 | 150 | 9.27 | 8.88 | 8.81 | 10.74 | 9.58 | 25.06 |
| month:02 | 179 | 5.35 | 5.42 | 5.86 | 8.46 | 5.94 | 13.45 |
| month:03 | 228 | 7.93 | 7.62 | 7.89 | 11.16 | 9.01 | 14.61 |
| month:04 | 165 | 6.80 | 6.34 | 6.45 | 10.24 | 7.94 | 7.81 |
| month:05 | 214 | 3.37 | 3.70 | 3.64 | 5.56 | 3.72 | 10.11 |
| month:06 | 186 | 3.81 | 3.83 | 3.92 | 5.70 | 4.06 | 8.36 |
| month:07 | 52 | 7.02 | 7.66 | 7.25 | 9.65 | 8.18 | 12.87 |
| month:08 | 141 | 21.86 | 21.67 | 21.42 | 21.00 | 21.24 | 34.87 |
| month:09 | 123 | 7.15 | 7.84 | 7.66 | 9.67 | 7.98 | 44.37 |
| month:10 | 239 | 3.04 | 3.33 | 3.53 | 6.54 | 3.74 | 15.76 |
| month:11 | 161 | 7.86 | 8.06 | 8.13 | 10.02 | 8.53 | 24.57 |
| month:12 | 184 | 3.11 | 2.99 | 3.25 | 6.27 | 3.62 | 11.57 |

### Prediction interval — `random_forest`
Split-conformal α = 0.1, Mondrian by origin Gt regime: global: ±17.73 W, 100-300: ±19.65 W, 300-600: ±20.66 W, 600-900: ±14.47 W, 900+: ±14.11 W. Test coverage 0.903 (target 0.90), mean width 35.29 W.

## Task B — forecast, horizon 30 min
Origins surviving the gap/day/flag validity mask: 12481 of 18581 rows (dev 10563, test 1918 on 50 held-out days).  
Features (26): `pmax_lag0, pmax_lag10, pmax_lag20, pmax_lag30, gt_lag0, gt_lag10, gt_lag20, gt_lag30, pmax_mean30, pmax_std30, gt_mean30, gt_std30, pmax_mean60, pmax_std60, gt_mean60, gt_std60, dgt10, dgt30, module_temp, ambient_temp, wind_speed, temp_delta, target_tod_sin, target_tod_cos, target_doy_sin, target_doy_cos`  
CV validation months: m3(n=1220), m4(n=1029), m5(n=1085), m6(n=1072), m7(n=240), m8(n=678), m9(n=595), m10(n=1086), m11(n=916), m12(n=966).  
Selected for persistence to disk (rule: lowest mean CV MAE; pool: fitted models only (baselines excluded)): **`random_forest`**. Lowest test MAE among fitted models: `random_forest`.

| Rank | Model | CV MAE (mean ± std) | Test MAE | vs best | Test RMSE | Test R² | Test MAPE % (Pmax≥20 W) | Fit s |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | random_forest | 11.85 ± 7.05 | 8.82 | best | 16.74 | 0.8769 | 11.17 | 1.5 |
| 2 | lightgbm | 12.81 ± 7.20 | 9.03 | +2.4% | 16.63 | 0.8786 | 11.08 | 0.3 |
| 3 | xgboost | 13.13 ± 7.74 | 9.08 | +3.0% | 16.63 | 0.8786 | 11.26 | 0.4 |
| 4 | gradient_boosting | 13.16 ± 7.31 | 9.13 | +3.5% | 16.44 | 0.8812 | 11.20 | 12.6 |
| 5 | mlp | 13.99 ± 6.70 | 9.18 | +4.1% | 16.24 | 0.8841 | 11.08 | 0.4 |
| 6 | linear | 12.78 ± 6.75 | 10.17 | +15.3% | 17.12 | 0.8712 | 12.86 | 0.0 |
| 7 | ridge | 12.72 ± 6.86 | 10.19 | +15.6% | 17.12 | 0.8713 | 12.88 | 0.0 |
| 8 | csi_persistence *(baseline)* | 13.59 ± 8.41 | 10.40 | +18.0% | 19.58 | 0.8316 | 12.47 | 0.0 |
| 9 | lasso | 12.47 ± 6.69 | 10.53 | +19.4% | 17.43 | 0.8666 | 13.15 | 1.9 |
| 10 | climatology *(baseline)* | 24.28 ± 10.84 | 17.66 | +100.3% | 27.26 | 0.6737 | 21.20 | 0.0 |
| 11 | persistence *(baseline)* | 19.69 ± 5.42 | 18.40 | +108.7% | 24.38 | 0.7390 | 23.74 | 0.0 |
| 12 | mean *(baseline)* | 40.89 ± 4.93 | 41.08 | +366.0% | 47.88 | -0.0070 | 54.80 | 0.0 |

### Skill against the best simple baseline

Simple baselines at 30 min — test MAE: plain persistence 18.40 W (CV 19.69), clear-sky-index persistence 10.40 W (CV 13.59), climatology 17.66 W (CV 24.28). Clear-sky-index persistence uses the 90th-percentile envelope (chosen by CV). **Reference for skill = best simple baseline on test: clear-sky-index persistence** (best in CV: clear-sky-index persistence). Skill = 1 − MAE_model / MAE_reference.

| Model | Test MAE | **Skill vs clear-sky-index persistence (test)** | Beats it? | Skill vs clear-sky-index persistence (CV) | Folds beaten (CV) | vs plain | vs CSI | vs climatology |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|
| random_forest | 8.82 | **+15.2%** | YES | +12.8% | 9/10 | +52.1% | +15.2% | +50.1% |
| lightgbm | 9.03 | **+13.2%** | YES | +5.7% | 6/10 | +50.9% | +13.2% | +48.9% |
| xgboost | 9.08 | **+12.7%** | YES | +3.4% | 5/10 | +50.6% | +12.7% | +48.6% |
| gradient_boosting | 9.13 | **+12.2%** | YES | +3.2% | 7/10 | +50.4% | +12.2% | +48.3% |
| mlp | 9.18 | **+11.8%** | YES | -2.9% | 6/10 | +50.1% | +11.8% | +48.0% |
| linear | 10.17 | **+2.2%** | YES | +6.0% | 6/10 | +44.7% | +2.2% | +42.4% |
| ridge | 10.19 | **+2.0%** | YES | +6.4% | 6/10 | +44.6% | +2.0% | +42.3% |
| lasso | 10.53 | **-1.2%** | NO | +8.3% | 7/10 | +42.8% | -1.2% | +40.4% |
| climatology *(baseline)* | 17.66 | **-69.8%** | NO | -78.6% | 0/10 | +4.0% | -69.8% | — |
| persistence *(baseline)* | 18.40 | **-76.9%** | NO | -44.9% | 1/10 | — | -76.9% | -4.2% |
| mean *(baseline)* | 41.08 | **-295.0%** | NO | -200.8% | 0/10 | -123.3% | -295.0% | -132.7% |

### Clear-sky-index baseline provenance

Envelope E(tod, month) = high quantile of Pmax per (10-min time-of-day, month) cell, smoothed by a centred rolling median over 3 adjacent bins, re-fitted inside every CV fold from that fold's training rows only, and on all dev days for the test score. Quantile search: q=0.9: CV MAE 13.59; q=0.95: CV MAE 13.67 → kept q = 0.9.

*Caveat on CV vs test:* a CV validation month never appears in its training months, so its envelope is borrowed from the nearest training month. This mirrors a genuine cold start, where the baseline would also lack the upcoming month's profile, so both model and baseline are handicapped — though the profile likely degrades more. Lead with the test-set skill; read the CV absolute errors as the cold-start estimate.

| Fold training months | rows | denominator < 5 W → plain persistence | target-envelope cells: exact / nearest-month / pooled / missing |
|---|---:|---:|---|
| 1–2 | 1220 | 90 | 0 / 1195 / 0 / 25 |
| 1–3 | 1029 | 76 | 0 / 1017 / 0 / 12 |
| 1–4 | 1085 | 91 | 0 / 1069 / 0 / 16 |
| 1–5 | 1072 | 33 | 0 / 1070 / 0 / 2 |
| 1–6 | 240 | 6 | 0 / 240 / 0 / 0 |
| 1–7 | 678 | 2 | 0 / 678 / 0 / 0 |
| 1–8 | 595 | 1 | 0 / 595 / 0 / 0 |
| 1–9 | 1086 | 0 | 0 / 1086 / 0 / 0 |
| 1–10 | 916 | 0 | 0 / 916 / 0 / 0 |
| 1–11 | 966 | 0 | 0 / 966 / 0 / 0 |
| all dev days (test score) | 1918 | 17 | 1914 / 4 / 0 / 0 |

Denominator fallbacks to plain persistence: 299 of 8887 CV predictions, 17 of 1918 test predictions.

### Stratified test MAE (W) — top 3 fitted models + the three simple baselines
Gt regime, temperature and ramp are measured at the forecast origin t (known when the forecast is issued); month and time of day refer to the target time t+h.

| Stratum | n | random_forest | lightgbm | xgboost | persistence | csi_persistence | climatology |
|---|---:|---:|---:|---:|---:|---:|---:|
| gt:100-300 | 258 | 9.86 | 10.04 | 10.04 | 20.61 | 13.04 | 20.68 |
| gt:300-600 | 753 | 8.76 | 8.90 | 8.90 | 22.43 | 10.78 | 15.23 |
| gt:600-900 | 806 | 8.51 | 8.69 | 8.79 | 14.77 | 9.10 | 17.94 |
| gt:900+ | 101 | 8.96 | 10.01 | 10.29 | 11.64 | 11.16 | 25.75 |
| temp:Q1 (min..37C) | 416 | 8.34 | 8.17 | 8.10 | 21.20 | 11.44 | 18.99 |
| temp:Q2 (37..44C) | 470 | 8.54 | 9.11 | 9.06 | 18.37 | 9.39 | 19.15 |
| temp:Q3 (44..51C) | 462 | 8.13 | 8.25 | 8.26 | 18.23 | 9.43 | 15.80 |
| temp:Q4 (51..maxC) | 570 | 9.95 | 10.21 | 10.48 | 16.50 | 11.26 | 16.96 |
| tod:afternoon | 755 | 7.63 | 7.93 | 8.09 | 21.19 | 8.84 | 16.45 |
| tod:midday | 844 | 10.94 | 10.98 | 11.06 | 14.89 | 11.56 | 20.90 |
| tod:morning | 319 | 6.00 | 6.46 | 6.19 | 21.08 | 11.04 | 11.92 |
| ramp:ramping | 696 | 10.81 | 10.97 | 10.83 | 22.99 | 13.30 | 17.93 |
| ramp:stable | 1222 | 7.68 | 7.92 | 8.09 | 15.78 | 8.75 | 17.50 |
| month:01 | 144 | 11.46 | 11.38 | 11.43 | 20.26 | 14.37 | 23.05 |
| month:02 | 170 | 6.69 | 7.11 | 6.91 | 18.36 | 7.61 | 13.13 |
| month:03 | 217 | 8.51 | 7.96 | 8.00 | 18.82 | 9.96 | 15.45 |
| month:04 | 148 | 6.40 | 6.96 | 6.77 | 18.51 | 8.73 | 7.92 |
| month:05 | 200 | 4.30 | 4.48 | 4.65 | 13.36 | 5.24 | 10.32 |
| month:06 | 178 | 5.24 | 5.62 | 5.68 | 12.90 | 5.96 | 8.22 |
| month:07 | 49 | 10.73 | 10.10 | 10.12 | 24.98 | 16.00 | 9.97 |
| month:08 | 136 | 30.59 | 29.12 | 30.49 | 34.46 | 33.83 | 36.13 |
| month:09 | 117 | 11.84 | 13.15 | 12.66 | 19.33 | 11.73 | 44.82 |
| month:10 | 230 | 4.12 | 5.34 | 5.31 | 16.12 | 5.92 | 16.30 |
| month:11 | 153 | 11.51 | 11.82 | 11.55 | 19.00 | 12.42 | 25.17 |
| month:12 | 176 | 4.30 | 4.45 | 4.57 | 15.15 | 5.69 | 11.46 |

### Prediction interval — `random_forest`
Split-conformal α = 0.1, Mondrian by origin Gt regime: global: ±26.58 W, 100-300: ±35.83 W, 300-600: ±26.29 W, 600-900: ±19.58 W, 900+: ±27.77 W. Test coverage 0.915 (target 0.90), mean width 49.66 W.

## Task B — forecast, horizon 60 min
Origins surviving the gap/day/flag validity mask: 11555 of 18581 rows (dev 9778, test 1777 on 50 held-out days).  
Features (26): `pmax_lag0, pmax_lag10, pmax_lag20, pmax_lag30, gt_lag0, gt_lag10, gt_lag20, gt_lag30, pmax_mean30, pmax_std30, gt_mean30, gt_std30, pmax_mean60, pmax_std60, gt_mean60, gt_std60, dgt10, dgt30, module_temp, ambient_temp, wind_speed, temp_delta, target_tod_sin, target_tod_cos, target_doy_sin, target_doy_cos`  
CV validation months: m3(n=1136), m4(n=928), m5(n=996), m6(n=1003), m7(n=221), m8(n=638), m9(n=552), m10(n=1012), m11(n=842), m12(n=899).  
Selected for persistence to disk (rule: lowest mean CV MAE; pool: fitted models only (baselines excluded)): **`random_forest`**. Lowest test MAE among fitted models: `lightgbm`.

| Rank | Model | CV MAE (mean ± std) | Test MAE | vs best | Test RMSE | Test R² | Test MAPE % (Pmax≥20 W) | Fit s |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | lightgbm | 15.49 ± 7.97 | 10.33 | best | 17.79 | 0.8672 | 12.87 | 0.5 |
| 2 | xgboost | 15.70 ± 8.30 | 10.39 | +0.5% | 17.97 | 0.8645 | 12.84 | 0.5 |
| 3 | random_forest | 14.33 ± 7.40 | 10.48 | +1.4% | 18.57 | 0.8554 | 12.98 | 1.2 |
| 4 | gradient_boosting | 16.11 ± 8.64 | 10.95 | +6.0% | 18.27 | 0.8600 | 13.48 | 11.0 |
| 5 | mlp | 16.35 ± 7.84 | 11.79 | +14.1% | 19.38 | 0.8424 | 14.81 | 0.3 |
| 6 | linear | 16.43 ± 7.69 | 12.92 | +25.0% | 19.80 | 0.8356 | 16.41 | 0.0 |
| 7 | ridge | 16.26 ± 7.75 | 12.95 | +25.3% | 19.76 | 0.8363 | 16.41 | 0.0 |
| 8 | lasso | 16.01 ± 7.56 | 13.42 | +29.9% | 20.05 | 0.8315 | 16.77 | 0.0 |
| 9 | csi_persistence *(baseline)* | 17.85 ± 8.58 | 13.71 | +32.7% | 23.63 | 0.7658 | 15.73 | 0.0 |
| 10 | climatology *(baseline)* | 24.47 ± 11.06 | 17.57 | +70.0% | 27.09 | 0.6923 | 21.19 | 0.0 |
| 11 | persistence *(baseline)* | 30.94 ± 4.38 | 30.55 | +195.7% | 36.47 | 0.4421 | 39.69 | 0.0 |
| 12 | mean *(baseline)* | 41.26 ± 5.08 | 42.20 | +308.3% | 49.04 | -0.0086 | 57.25 | 0.0 |

### Skill against the best simple baseline

Simple baselines at 60 min — test MAE: plain persistence 30.55 W (CV 30.94), clear-sky-index persistence 13.71 W (CV 17.85), climatology 17.57 W (CV 24.47). Clear-sky-index persistence uses the 90th-percentile envelope (chosen by CV). **Reference for skill = best simple baseline on test: clear-sky-index persistence** (best in CV: clear-sky-index persistence). Skill = 1 − MAE_model / MAE_reference.

| Model | Test MAE | **Skill vs clear-sky-index persistence (test)** | Beats it? | Skill vs clear-sky-index persistence (CV) | Folds beaten (CV) | vs plain | vs CSI | vs climatology |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|
| lightgbm | 10.33 | **+24.6%** | YES | +13.2% | 9/10 | +66.2% | +24.6% | +41.2% |
| xgboost | 10.39 | **+24.2%** | YES | +12.0% | 9/10 | +66.0% | +24.2% | +40.9% |
| random_forest | 10.48 | **+23.5%** | YES | +19.7% | 9/10 | +65.7% | +23.5% | +40.4% |
| gradient_boosting | 10.95 | **+20.1%** | YES | +9.8% | 9/10 | +64.1% | +20.1% | +37.7% |
| mlp | 11.79 | **+14.0%** | YES | +8.4% | 7/10 | +61.4% | +14.0% | +32.9% |
| linear | 12.92 | **+5.7%** | YES | +7.9% | 6/10 | +57.7% | +5.7% | +26.5% |
| ridge | 12.95 | **+5.5%** | YES | +8.9% | 8/10 | +57.6% | +5.5% | +26.3% |
| lasso | 13.42 | **+2.1%** | YES | +10.3% | 9/10 | +56.1% | +2.1% | +23.6% |
| climatology *(baseline)* | 17.57 | **-28.2%** | NO | -37.1% | 1/10 | +42.5% | -28.2% | — |
| persistence *(baseline)* | 30.55 | **-122.8%** | NO | -73.4% | 0/10 | — | -122.8% | -73.9% |
| mean *(baseline)* | 42.20 | **-207.8%** | NO | -131.2% | 0/10 | -38.1% | -207.8% | -140.1% |

### Clear-sky-index baseline provenance

Envelope E(tod, month) = high quantile of Pmax per (10-min time-of-day, month) cell, smoothed by a centred rolling median over 3 adjacent bins, re-fitted inside every CV fold from that fold's training rows only, and on all dev days for the test score. Quantile search: q=0.9: CV MAE 17.85; q=0.95: CV MAE 17.93 → kept q = 0.9.

*Caveat on CV vs test:* a CV validation month never appears in its training months, so its envelope is borrowed from the nearest training month. This mirrors a genuine cold start, where the baseline would also lack the upcoming month's profile, so both model and baseline are handicapped — though the profile likely degrades more. Lead with the test-set skill; read the CV absolute errors as the cold-start estimate.

| Fold training months | rows | denominator < 5 W → plain persistence | target-envelope cells: exact / nearest-month / pooled / missing |
|---|---:|---:|---|
| 1–2 | 1136 | 155 | 0 / 1111 / 0 / 25 |
| 1–3 | 928 | 148 | 0 / 916 / 0 / 12 |
| 1–4 | 996 | 169 | 0 / 980 / 0 / 16 |
| 1–5 | 1003 | 91 | 0 / 1001 / 0 / 2 |
| 1–6 | 221 | 18 | 0 / 221 / 0 / 0 |
| 1–7 | 638 | 34 | 0 / 638 / 0 / 0 |
| 1–8 | 552 | 17 | 0 / 552 / 0 / 0 |
| 1–9 | 1012 | 33 | 0 / 1012 / 0 / 0 |
| 1–10 | 842 | 0 | 0 / 842 / 0 / 0 |
| 1–11 | 899 | 0 | 0 / 899 / 0 / 0 |
| all dev days (test score) | 1777 | 88 | 1773 / 4 / 0 / 0 |

Denominator fallbacks to plain persistence: 665 of 8227 CV predictions, 88 of 1777 test predictions.

### Stratified test MAE (W) — top 3 fitted models + the three simple baselines
Gt regime, temperature and ramp are measured at the forecast origin t (known when the forecast is issued); month and time of day refer to the target time t+h.

| Stratum | n | lightgbm | xgboost | random_forest | persistence | csi_persistence | climatology |
|---|---:|---:|---:|---:|---:|---:|---:|
| gt:100-300 | 149 | 16.87 | 16.23 | 15.98 | 31.60 | 24.95 | 31.06 |
| gt:300-600 | 726 | 9.67 | 9.71 | 10.09 | 38.40 | 15.42 | 13.59 |
| gt:600-900 | 803 | 9.86 | 9.99 | 9.73 | 24.67 | 10.22 | 17.85 |
| gt:900+ | 99 | 9.26 | 9.83 | 11.18 | 19.12 | 12.57 | 24.22 |
| temp:Q1 (min..38C) | 373 | 11.38 | 11.17 | 11.60 | 35.65 | 17.33 | 21.23 |
| temp:Q2 (38..45C) | 436 | 9.73 | 9.68 | 9.74 | 31.83 | 14.81 | 17.71 |
| temp:Q3 (45..51C) | 432 | 8.62 | 8.54 | 8.87 | 30.63 | 10.50 | 13.80 |
| temp:Q4 (51..maxC) | 536 | 11.48 | 11.91 | 11.60 | 25.91 | 12.89 | 17.96 |
| tod:afternoon | 731 | 8.85 | 8.88 | 8.76 | 36.24 | 9.40 | 15.60 |
| tod:midday | 852 | 12.13 | 12.27 | 12.50 | 23.78 | 14.43 | 20.49 |
| tod:morning | 194 | 8.05 | 7.80 | 8.12 | 38.86 | 26.81 | 12.18 |
| ramp:ramping | 635 | 12.43 | 12.41 | 12.88 | 37.28 | 18.35 | 17.81 |
| ramp:stable | 1142 | 9.17 | 9.27 | 9.15 | 26.82 | 11.13 | 17.44 |
| month:01 | 135 | 12.61 | 13.40 | 13.44 | 31.19 | 15.49 | 23.20 |
| month:02 | 162 | 8.37 | 8.44 | 9.38 | 32.78 | 9.72 | 12.81 |
| month:03 | 202 | 9.88 | 9.79 | 10.01 | 31.15 | 12.60 | 14.49 |
| month:04 | 131 | 7.51 | 8.34 | 7.51 | 31.20 | 12.32 | 7.16 |
| month:05 | 182 | 5.23 | 5.12 | 5.00 | 25.10 | 8.44 | 10.61 |
| month:06 | 168 | 6.70 | 6.91 | 6.14 | 24.11 | 9.88 | 8.12 |
| month:07 | 44 | 15.54 | 16.87 | 17.19 | 40.16 | 23.64 | 16.00 |
| month:08 | 127 | 31.87 | 32.02 | 34.56 | 47.25 | 41.39 | 39.71 |
| month:09 | 105 | 16.51 | 15.03 | 14.64 | 28.93 | 15.16 | 39.84 |
| month:10 | 215 | 5.67 | 5.65 | 4.99 | 29.36 | 8.67 | 16.07 |
| month:11 | 142 | 11.55 | 11.24 | 12.09 | 28.59 | 14.02 | 25.37 |
| month:12 | 164 | 5.63 | 5.63 | 5.33 | 28.02 | 9.74 | 11.43 |

### Prediction interval — `random_forest`
Split-conformal α = 0.1, Mondrian by origin Gt regime: global: ±32.85 W, 100-300: ±49.54 W, 300-600: ±31.11 W, 600-900: ±25.05 W, 900+: ±32.68 W. Test coverage 0.926 (target 0.90), mean width 60.02 W.

## Hyper-parameter search space (light grid inside CV)

| Model | Grid |
|---|---|
| linear | none |
| ridge | ridge__alpha in {0.1, 1.0, 10.0, 100.0} |
| lasso | lasso__alpha in {0.01, 0.1, 1.0} |
| random_forest | max_depth in {None, 14}; min_samples_leaf in {2, 8} |
| gradient_boosting | max_depth in {3, 5} |
| xgboost | max_depth in {4, 6} |
| lightgbm | num_leaves in {15, 31} |
| mlp | hidden_layer_sizes in {(64, 32), (128, 64)}; alpha in {0.0001, 0.001} |
| persistence, climatology | none — baselines, forecast only, never eligible for selection |
| csi_persistence | quantile in {0.9, 0.95} (envelope, chosen by CV); 3-bin rolling-median smoothing — baseline, never eligible for selection |
