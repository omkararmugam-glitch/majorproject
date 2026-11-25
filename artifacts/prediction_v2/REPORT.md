# Prediction v2: report

**Post-evaluation section. Not part of the graded run.** The evaluated system is `master`; every number below comes from branch `prediction-v2`. No Phase 7 metric is restated here as a result of this branch.

## 1. What was pre-registered, and when

| step | commit | timestamp |
|---|---|---|
| pre-registration (`preregistration.md`) | `a960286` | 2026-11-25 22:37:58 +05:30 |
| lock: Track D, selection, CP w, Track E tuning, deviation D1 (`selection.json`, `lock_manifest.json`) | `ac79db5` | 2026-11-25 23:33:49 +05:30 |
| the single evaluation-period run (sentinel `FINAL_TEST_TOUCHED.json`, run from `ac79db5`) | `c428e0c` | 2026-11-25 23:34:04+05:30 (outputs committed 23:34:41) |

Pre-registered: the 1-SE selection rule over ridge, random forest, gradient boosting and the existing best model; CP with one w per horizon fitted on dev; the coverage strata and the 100-point reporting floor; the physics-block paired decision rule; context-aware conformal (KNN, RBF) tuned on dev and accepted on worst-hour coverage; the interval verifier's scope (world claims only), claim set and default rule; one read of the evaluation period. Disclosed in advance: the evaluation days were already used by Part A for reporting (never for selection), so they are a **reused evaluation period**, not a held-out or unseen test set; and the physics block had already been tested in Part A. The reused evaluation period was read once on this branch, by `final_test.py`, which refuses a second run. Deviations: D1 (found before the evaluation-period run: an infinite interval also triggers A7), and D2–D3 (integration only, made after it; no evaluation-period number affected). See `deviations.md`.

## 2. Forecast skill against four references (PV power forecast)

| horizon | model | CP w | eval vs persistence | eval vs smart persistence | eval vs climatology | eval vs CP | CV vs smart persistence | CV vs CP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h = 10 min | linear | 0.96 | 29.2 % | 10.8 % | 62.8 % | **9.5 %** | 6.5 % | 5.3 % |
| h = 30 min | linear | 0.88 | 52.8 % | 16.6 % | 50.9 % | **14.2 %** | 15.0 % | 11.6 % |
| h = 60 min | ridge | 0.79 | 66.3 % | 25.0 % | 41.5 % | **19.8 %** | 22.2 % | 17.3 % |

*Skill S = 1 − MAE_model / MAE_reference, on the 51 days of the reused evaluation period (used for reporting in Part A). CP = w · smart persistence + (1 − w) · climatology, the reference recommended by the meta-analysis of arXiv 2208.10536, where skill against smart persistence alone runs 9–27 points higher than against CP. w was fitted once per horizon on dev out-of-fold predictions; CV skill against CP is therefore slightly conservative.*

Moving the reference from smart persistence to CP lowers the evaluation-period skill by 1.3, 2.4 and 5.2 points at 10, 30 and 60 min. That is far less than 9–27, because the fitted w (0.96, 0.88, 0.79) leaves CP close to smart persistence at this site and resolution.

## 3. The two tasks, their references, their metrics

|  | Task 1: PV performance model | Task 2: PV power forecast |
|---|---|---|
| maps | measured Gt, temperatures, wind, time → Pmax at the same instant | history to t, geometry at t+h → Pmax(t+h) |
| code names | `conditional_*` | `forecast_h*` |
| reference | the calibrated physical model chain (PVWatts/pvlib, Faiman cell temperature) | CP; persistence, smart persistence, climatology alongside |
| metric | MAE (W) | skill against CP |
| selected model (1-SE rule) | random_forest on `env_time_physics` | linear (h = 10), linear (h = 30), ridge (h = 60) |
| reused evaluation period | MAE 4.660 W vs physics chain 8.084 W | 9.5 % (h = 10), 14.2 % (h = 30), 19.8 % (h = 60) |

Persistence is not a Task 1 reference; CP is not a Task 1 metric. For orientation only, not as a result of this branch: the deployed `master` performance model (gradient boosting on `env_time`) scored 4.682 W on the same days in Part A. Task 1 rows: 2727 evaluation-period points.

Naming: labels, docstrings, the Models page and the API summary now say *PV performance model* and *PV power forecast*. Identifiers that load stored models and traces (`conditional_env_time`, `forecast_h30_solar`) and Part A's committed artifacts (`model_comparison.md`, README), which use "Task A / Task B", are unchanged: Task A = Task 1, Task B = Task 2.

## 4. Conditional coverage, before and after (nominal 90 %)

Before = the existing split interval (Mondrian by Gt regime). After = the context-aware interval kept by section 6. Reused evaluation period. A cell with fewer than 100 evaluation points is reported as insufficient, never scored. "n calibration" counts the dev calibration residuals in that stratum. Task 2 has none in winter: the expanding-window folds never validate January–February.

![coverage by hour](coverage_by_hour_reused_period.png)

*Redrawn from the stored hour tables with the period correctly labelled; the figure the single run wrote, `coverage_by_hour.png`, is kept unedited.*

| model | marginal PICP split | marginal PICP context-aware | worst-hour deviation from 0.90, split | worst-hour context-aware | mean width split (W) | mean width context-aware (W) |
|---|---:|---:|---:|---:|---:|---:|
| PV performance model | 0.905 | 0.909 | 0.087 (h07) | 0.061 (h17) | 10.3 | 9.9 |
| PV power forecast, h = 10 min | 0.908 | 0.909 | 0.091 (h17) | 0.059 (h09) | 17.2 | 14.5 |
| PV power forecast, h = 30 min | 0.909 | 0.912 | 0.082 (h17) | 0.040 (h10) | 23.2 | 18.7 |
| PV power forecast, h = 60 min | 0.922 | 0.927 | 0.086 (h16) | 0.061 (h09) | 28.3 | 23.0 |

The split interval over-covers at the ends of the day (0.97–0.99 at 07 and 17 h) and under-covers around midday (down to 0.83–0.85), although its marginal coverage is nominal. That is the reverse of the pattern arXiv 2510.15780 reports. At this site the morning and evening errors are small in watts, while the Mondrian-by-Gt half-width is not.

### PV performance model

**By hour**

| hour | n eval | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
|---|---:|---:|---:|---:|---:|---:|
| 6 | 4 | 32 | insufficient (n = 4) | — | insufficient (n = 4) | — |
| 7 | 158 | 750 | 0.987 | 5.9 | 0.956 | 4.2 |
| 8 | 264 | 1358 | 0.924 | 9.3 | 0.939 | 6.6 |
| 9 | 272 | 1506 | 0.908 | 11.6 | 0.893 | 9.2 |
| 10 | 277 | 1543 | 0.895 | 10.9 | 0.942 | 12.4 |
| 11 | 268 | 1549 | 0.866 | 11.2 | 0.896 | 13.7 |
| 12 | 281 | 1606 | 0.854 | 11.7 | 0.872 | 13.9 |
| 13 | 265 | 1566 | 0.879 | 11.6 | 0.902 | 13.1 |
| 14 | 277 | 1573 | 0.910 | 11.2 | 0.895 | 11.4 |
| 15 | 279 | 1593 | 0.914 | 11.1 | 0.896 | 8.7 |
| 16 | 251 | 1393 | 0.912 | 9.1 | 0.896 | 6.2 |
| 17 | 129 | 729 | 0.969 | 5.8 | 0.961 | 4.2 |
| 18 | 2 | 30 | insufficient (n = 2) | — | insufficient (n = 2) | — |

**By clear-sky index (< 0.40 overcast, < 0.80 partly cloudy)**

| csi_bin | n eval | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
|---|---:|---:|---:|---:|---:|---:|
| overcast | 177 | 1571 | 0.814 | 6.5 | 0.910 | 9.1 |
| partly cloudy | 703 | 4573 | 0.825 | 9.9 | 0.873 | 12.5 |
| clear | 1847 | 9084 | 0.944 | 10.9 | 0.923 | 9.0 |

**By season (IMD)**

| season | n eval | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
|---|---:|---:|---:|---:|---:|---:|
| winter | 427 | 2277 | 0.848 | 10.3 | 0.852 | 10.7 |
| pre-monsoon | 802 | 4611 | 0.934 | 10.5 | 0.911 | 8.2 |
| monsoon | 810 | 4461 | 0.854 | 10.0 | 0.912 | 13.0 |
| post-monsoon | 688 | 3879 | 0.965 | 10.5 | 0.939 | 7.8 |

**By predicted-value decile (dev edges)**

| pred_decile | n eval | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 255 | 1523 | 0.965 | 5.7 | 0.973 | 5.0 |
| 2 | 226 | 1523 | 0.881 | 5.7 | 0.916 | 5.7 |
| 3 | 268 | 1523 | 0.873 | 7.1 | 0.903 | 7.6 |
| 4 | 249 | 1522 | 0.916 | 12.0 | 0.916 | 8.8 |
| 5 | 253 | 1523 | 0.877 | 12.6 | 0.885 | 10.8 |
| 6 | 276 | 1523 | 0.880 | 12.4 | 0.870 | 11.3 |
| 7 | 280 | 1522 | 0.914 | 11.6 | 0.900 | 11.7 |
| 8 | 302 | 1523 | 0.901 | 11.2 | 0.930 | 12.6 |
| 9 | 283 | 1523 | 0.940 | 11.3 | 0.929 | 12.0 |
| 10 | 335 | 1523 | 0.899 | 12.2 | 0.881 | 11.8 |

### PV power forecast, h = 10 min

**By hour**

| hour | n eval | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
|---|---:|---:|---:|---:|---:|---:|
| 6 | 0 | 0 | insufficient (n = 0) | — | insufficient (n = 0) | — |
| 7 | 4 | 32 | insufficient (n = 4) | — | insufficient (n = 4) | — |
| 8 | 155 | 704 | 0.948 | 20.1 | 0.935 | 11.6 |
| 9 | 246 | 1119 | 0.959 | 19.2 | 0.959 | 13.6 |
| 10 | 232 | 1085 | 0.909 | 15.6 | 0.922 | 15.4 |
| 11 | 198 | 919 | 0.833 | 14.8 | 0.874 | 16.2 |
| 12 | 212 | 986 | 0.840 | 14.7 | 0.868 | 16.9 |
| 13 | 202 | 1005 | 0.871 | 14.8 | 0.926 | 17.1 |
| 14 | 192 | 925 | 0.870 | 15.6 | 0.865 | 16.9 |
| 15 | 235 | 1050 | 0.902 | 18.2 | 0.885 | 14.6 |
| 16 | 231 | 1015 | 0.974 | 20.0 | 0.918 | 11.4 |
| 17 | 113 | 563 | 0.991 | 20.2 | 0.956 | 8.2 |
| 18 | 2 | 25 | insufficient (n = 2) | — | insufficient (n = 2) | — |

**By clear-sky index (< 0.40 overcast, < 0.80 partly cloudy)**

| csi_bin | n eval | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
|---|---:|---:|---:|---:|---:|---:|
| overcast | 71 | 698 | insufficient (n = 71) | — | insufficient (n = 71) | — |
| partly cloudy | 532 | 2634 | 0.853 | 18.8 | 0.857 | 18.4 |
| clear | 1419 | 6096 | 0.949 | 16.5 | 0.937 | 11.9 |

**By season (IMD)**

| season | n eval | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
|---|---:|---:|---:|---:|---:|---:|
| winter | 329 | 0 | 0.900 | 16.6 | 0.848 | 11.5 |
| pre-monsoon | 607 | 3553 | 0.919 | 17.4 | 0.891 | 11.3 |
| monsoon | 502 | 2747 | 0.849 | 17.5 | 0.918 | 21.6 |
| post-monsoon | 584 | 3128 | 0.950 | 17.0 | 0.955 | 13.3 |

**By predicted-value decile (dev edges)**

| pred_decile | n eval | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 174 | 943 | 0.994 | 20.2 | 0.960 | 10.7 |
| 2 | 166 | 943 | 0.928 | 20.1 | 0.928 | 17.0 |
| 3 | 195 | 943 | 0.872 | 20.1 | 0.877 | 16.6 |
| 4 | 182 | 942 | 0.874 | 20.0 | 0.879 | 15.2 |
| 5 | 205 | 943 | 0.898 | 19.6 | 0.902 | 15.3 |
| 6 | 203 | 943 | 0.877 | 17.8 | 0.901 | 15.7 |
| 7 | 208 | 942 | 0.861 | 15.2 | 0.870 | 14.4 |
| 8 | 212 | 943 | 0.887 | 14.0 | 0.901 | 14.3 |
| 9 | 217 | 943 | 0.926 | 13.7 | 0.926 | 13.3 |
| 10 | 260 | 943 | 0.958 | 14.0 | 0.946 | 12.7 |

### PV power forecast, h = 30 min

**By hour**

| hour | n eval | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
|---|---:|---:|---:|---:|---:|---:|
| 6 | 0 | 0 | insufficient (n = 0) | — | insufficient (n = 0) | — |
| 7 | 0 | 0 | insufficient (n = 0) | — | insufficient (n = 0) | — |
| 8 | 90 | 411 | insufficient (n = 90) | — | insufficient (n = 90) | — |
| 9 | 229 | 1056 | 0.952 | 26.6 | 0.939 | 16.1 |
| 10 | 232 | 1101 | 0.927 | 21.6 | 0.940 | 17.9 |
| 11 | 206 | 911 | 0.869 | 20.4 | 0.917 | 22.3 |
| 12 | 196 | 950 | 0.842 | 20.2 | 0.878 | 21.4 |
| 13 | 210 | 995 | 0.852 | 20.0 | 0.905 | 23.1 |
| 14 | 188 | 912 | 0.883 | 20.5 | 0.904 | 24.1 |
| 15 | 219 | 988 | 0.904 | 22.5 | 0.881 | 18.8 |
| 16 | 233 | 981 | 0.974 | 26.8 | 0.918 | 14.2 |
| 17 | 113 | 561 | 0.982 | 30.5 | 0.920 | 9.8 |
| 18 | 2 | 21 | insufficient (n = 2) | — | insufficient (n = 2) | — |

**By clear-sky index (< 0.40 overcast, < 0.80 partly cloudy)**

| csi_bin | n eval | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
|---|---:|---:|---:|---:|---:|---:|
| overcast | 66 | 636 | insufficient (n = 66) | — | insufficient (n = 66) | — |
| partly cloudy | 488 | 2469 | 0.852 | 25.5 | 0.873 | 24.7 |
| clear | 1364 | 5782 | 0.949 | 22.2 | 0.937 | 14.8 |

**By season (IMD)**

| season | n eval | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
|---|---:|---:|---:|---:|---:|---:|
| winter | 314 | 0 | 0.901 | 22.3 | 0.885 | 15.2 |
| pre-monsoon | 565 | 3334 | 0.947 | 23.6 | 0.904 | 14.1 |
| monsoon | 480 | 2585 | 0.823 | 24.2 | 0.900 | 30.5 |
| post-monsoon | 559 | 2968 | 0.948 | 22.6 | 0.946 | 15.0 |

**By predicted-value decile (dev edges)**

| pred_decile | n eval | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 162 | 889 | 0.994 | 31.2 | 0.932 | 11.6 |
| 2 | 160 | 889 | 0.956 | 27.4 | 0.912 | 18.6 |
| 3 | 185 | 888 | 0.849 | 27.8 | 0.870 | 26.0 |
| 4 | 193 | 889 | 0.850 | 25.4 | 0.896 | 23.8 |
| 5 | 181 | 888 | 0.878 | 23.6 | 0.906 | 18.2 |
| 6 | 183 | 889 | 0.869 | 22.7 | 0.913 | 20.5 |
| 7 | 200 | 889 | 0.880 | 20.7 | 0.890 | 18.5 |
| 8 | 200 | 888 | 0.890 | 19.3 | 0.920 | 21.0 |
| 9 | 187 | 889 | 0.947 | 18.7 | 0.920 | 15.5 |
| 10 | 267 | 889 | 0.970 | 19.3 | 0.951 | 13.8 |

### PV power forecast, h = 60 min

**By hour**

| hour | n eval | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
|---|---:|---:|---:|---:|---:|---:|
| 6 | 0 | 0 | insufficient (n = 0) | — | insufficient (n = 0) | — |
| 7 | 0 | 0 | insufficient (n = 0) | — | insufficient (n = 0) | — |
| 8 | 16 | 87 | insufficient (n = 16) | — | insufficient (n = 16) | — |
| 9 | 178 | 820 | 0.944 | 34.3 | 0.961 | 22.9 |
| 10 | 233 | 1073 | 0.957 | 29.2 | 0.948 | 23.3 |
| 11 | 218 | 999 | 0.899 | 25.8 | 0.927 | 26.2 |
| 12 | 194 | 913 | 0.881 | 25.7 | 0.938 | 26.0 |
| 13 | 207 | 963 | 0.845 | 26.4 | 0.899 | 26.5 |
| 14 | 194 | 951 | 0.912 | 25.9 | 0.933 | 28.0 |
| 15 | 199 | 917 | 0.899 | 25.7 | 0.869 | 23.4 |
| 16 | 220 | 920 | 0.986 | 29.4 | 0.941 | 16.2 |
| 17 | 116 | 564 | 0.983 | 32.9 | 0.922 | 11.1 |
| 18 | 2 | 20 | insufficient (n = 2) | — | insufficient (n = 2) | — |

**By clear-sky index (< 0.40 overcast, < 0.80 partly cloudy)**

| csi_bin | n eval | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
|---|---:|---:|---:|---:|---:|---:|
| overcast | 67 | 574 | insufficient (n = 67) | — | insufficient (n = 67) | — |
| partly cloudy | 423 | 2263 | 0.891 | 30.8 | 0.894 | 28.9 |
| clear | 1287 | 5390 | 0.955 | 27.0 | 0.954 | 19.2 |

**By season (IMD)**

| season | n eval | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
|---|---:|---:|---:|---:|---:|---:|
| winter | 297 | 0 | 0.916 | 27.3 | 0.923 | 20.0 |
| pre-monsoon | 515 | 3060 | 0.959 | 28.5 | 0.915 | 18.1 |
| monsoon | 444 | 2414 | 0.829 | 30.3 | 0.926 | 36.2 |
| post-monsoon | 521 | 2753 | 0.967 | 27.0 | 0.944 | 18.4 |

**By predicted-value decile (dev edges)**

| pred_decile | n eval | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 144 | 823 | 1.000 | 34.0 | 0.938 | 12.2 |
| 2 | 168 | 823 | 0.952 | 30.9 | 0.917 | 19.7 |
| 3 | 177 | 822 | 0.904 | 33.2 | 0.898 | 30.9 |
| 4 | 170 | 823 | 0.829 | 30.9 | 0.882 | 32.9 |
| 5 | 160 | 822 | 0.856 | 28.4 | 0.931 | 27.3 |
| 6 | 180 | 823 | 0.872 | 26.8 | 0.933 | 26.3 |
| 7 | 189 | 823 | 0.942 | 25.7 | 0.947 | 23.4 |
| 8 | 172 | 822 | 0.907 | 25.3 | 0.901 | 20.5 |
| 9 | 170 | 823 | 0.971 | 25.1 | 0.953 | 19.4 |
| 10 | 247 | 823 | 0.972 | 25.1 | 0.960 | 18.1 |

## 5. Physics feature block (PV performance model, dev only)

| configuration | inner-fold MAE (W) | SE | paired improvement vs base (W) | paired SE | folds improved |
|---|---:|---:|---:|---:|---:|
| base | 4.6141 | 0.1704 | — | — | — |
| whole block | 4.5449 | 0.1664 | +0.0692 | 0.0271 | 9/10 |
| block minus clearsky ghi | 4.5549 | 0.1668 | +0.0592 | 0.0239 | 9/10 |
| block minus clearsky index | 4.5732 | 0.1692 | +0.0409 | 0.0179 | 7/10 |
| block minus solar position | 4.5588 | 0.1700 | +0.0553 | 0.0307 | 9/10 |
| block minus airmass | 4.5442 | 0.1687 | +0.0699 | 0.0257 | 9/10 |
| block minus extra radiation | 4.5664 | 0.1718 | +0.0477 | 0.0198 | 8/10 |
| block minus clearsky poa | 4.5414 | 0.1615 | +0.0726 | 0.0237 | 9/10 |
| block minus faiman cell temp | 4.5376 | 0.1652 | +0.0765 | 0.0234 | 9/10 |

*Gradient boosting, max_depth 3, the same 10 day-blocked folds; the leave-one-out rows are descriptive. Leakage: `detect_leakage` (four rules) flagged 0 of the 19 columns; the name guard passed. Base fold MAEs reproduce Part A to 4.0e-11 W.*

**Decision rule:** mean paired improvement 0.069 W > paired SE 0.027 W, so **the block stays**. Its size: 1.5 % of MAE. Under an unpaired reading (difference 0.069 W against the base's fold SE 0.170 W) it would have been dropped. The result is consistent with Part A and with arXiv 2610.38976: physics in the features helps a little and reliably, not much. With the block kept, the 1-SE rule selected a random forest over gradient boosting. Its MAE on the reused evaluation period, read once, was 4.660 W.

## 6. Context-aware conformal

| model | scheme (tuned on dev) | worst-hour deviation split | worst-hour deviation context-aware | marginal PICP context-aware (floor 0.88) | decision |
|---|---:|---:|---:|---:|---:|
| PV performance model | knn:200 | 0.087 | 0.061 | 0.909 | **stays** |
| PV power forecast, h = 10 min | rbf:1.0 | 0.091 | 0.059 | 0.909 | **stays** |
| PV power forecast, h = 30 min | knn:200 | 0.082 | 0.040 | 0.912 | **stays** |
| PV power forecast, h = 60 min | knn:200 | 0.086 | 0.061 | 0.927 | **stays** |

*Context: sin/cos hour, sin/cos day of year, position in the solar day, clear-sky index, predicted value; `StandardScaler` statistics from the dev calibration contexts. Weighted split conformal with the query's mass at +∞. Grids: KNN k ∈ {50, 100, 200, 400, 800}, RBF h ∈ {0.25, 0.5, 1, 2}. Tuning objective on the dev calibration surface: mean over hours of |PICP − 0.90|.*

## 7. Interval-grounded numerical verification

| claim (all four models, evaluation-period rows) | n | accepted (SUPPORTED): existing verifier | NOT_REFUTED: interval verifier | A7 abstentions |
|---|---:|---:|---:|---:|
| world claim = realised Pmax (TRUE) | 8444 | 2.3 % | 91.4 % | 1 |
| world claim = realised ± 20.5 W (FALSE) | 8444 | 0.3 % | 20.0 % | 1 |
| world claim = realised ± 51.25 W (FALSE) | 8444 | 0.0 % | 4.4 % | 1 |
| world claim = point prediction (no truth label) | 8444 | 100.0 % | 100.0 % | 1 |
| restatement = model output (TRUE) | 8444 | 100.0 % | 100.0 % | 0 |
| restatement = output ± 20.5 W (FALSE) | 8444 | 0.5 % | 0.5 % | 0 |

| model | true world claims NOT_REFUTED | false (±20.5 W) NOT_REFUTED | false (±51.25 W) NOT_REFUTED | A7 |
|---|---:|---:|---:|---:|
| PV performance model | 90.9 % | 7.3 % | 1.6 % | 1 |
| PV power forecast, h = 10 min | 90.9 % | 15.0 % | 2.9 % | 0 |
| PV power forecast, h = 30 min | 91.2 % | 26.1 % | 6.3 % | 0 |
| PV power forecast, h = 60 min | 92.7 % | 38.4 % | 8.2 % | 0 |

True world claims NOT_REFUTED by the interval verifier: 91.4 %; accepted by the existing verifier: 2.3 %. The existing one accepts a world claim only when its number happens to equal a number in the model's payload. False world claims REFUTED (or A7) at ±20.5 W: 80.0 % against 99.7 %. A7 fired on 1 of 8444 evaluation-period rows. Restatements are unchanged by construction. Pre-registered default rule (at least as many true world claims accepted): **met**, so on the branch the interval verifier is the default for world claims, and `typed` remains runnable.

On the agent's own dev questions the change is small. The benchmark's prediction questions give no timestamp, so they use the environment-only model: no context, no ESS, no A7, split interval. The drafts state the model's output, which both verifiers accept.

## 8. Confidence decomposition, before and after

| dev question | timestamp | cell | prediction_reliability before | after | score before | score after | bucket |
|---|---:|---:|---:|---:|---:|---:|---:|
| T3-02 | no | gt_regime 300-600 | 0.8865 | 0.8998 | 0.9716 | 0.9749 | High → High |
| T3-03 | no | gt_regime 900+ | 0.9187 | 0.8954 | 0.9797 | 0.9738 | High → High |
| T3-05 | yes | gt_regime 600-900 | 0.9284 | 0.9003 | 0.9821 | 0.9751 | High → High |
| T3-07 | yes | gt_regime 600-900 | 0.8928 | 0.9003 | 0.9732 | 0.9751 | High → High |
| T4-03 | no | gt_regime 300-600 | 0.8063 | 0.8998 | 0.9516 | 0.9749 | High → High |
| T4-04 | no | gt_regime 600-900 | 0.9151 | 0.9003 | 0.9788 | 0.9751 | High → High |
| T4-10 | no | gt_regime 600-900 | 0.8799 | 0.9003 | 0.9700 | 0.9751 | High → High |
| T4-12 | no | gt_regime 900+ | 0.9185 | 0.8954 | 0.9796 | 0.9738 | High → High |

*The 8 Phase 7 dev traces with model evidence, read-only; no call made. The recomputed 'before' scores equal the stored ones (max difference 0.0). Mean score 0.9733 → 0.9747; 0 bucket changes. The old value is kept in every new trace as `prediction_reliability_old`. These traces predate the selected model, so even T3-05 and T3-07, which have timestamps, read the Gt-regime cell (deviation D2).*

## 9. What got worse

- **False world claims NOT_REFUTED.** At ±20.5 W the interval verifier fails to refute 20.0 % (existing: 0.3 %), rising with horizon to 38.4 % at 60 min, because the intervals are wide there. NOT_REFUTED says a value is consistent with the model's uncertainty, not that it is correct.
- **The new confidence component is nearly constant** for untimed queries (0.895–0.900). Mondrian-by-Gt split coverage per Gt regime is 0.90 by construction. It is calibrated, but it carries less information about the query than the formula it replaced.
- **A7 almost never fires.** It fired on 1 evaluation-period row and 10 dev points; every forecaster's minimum evaluation-period ESS is above 180. With a year of 10-minute data the calibration set is dense in the 7-dimensional context, so the statistical abstention trigger is real but rare here.
- **Strata the context-aware interval made worse:** performance model, clear sky 0.944 → 0.923 and top decile 0.899 → 0.881; 10 min, winter 0.900 → 0.848 (no winter calibration residuals for any forecaster); 60 min marginal coverage 0.927, now over-covered. Its marginal coverage rose above nominal for every model.
- **Still uncovered:** under-populated hours (06, 18, and 07–08 and 17 for the forecasters) and overcast skies for every forecaster (66–71 evaluation points) are not scored, and nothing here makes them so.
- **The branch performance model is a different model, not just more features.** Random forest replaced gradient boosting through the 1-SE rule, and the block's 0.07 W dev gain does not show as a clear evaluation-period difference (4.660 W here; 4.682 W for `master`'s model in Part A, not a comparison this pass was designed to make). Day-ahead and the API keep the old model (D3).

## 10. What the paper can claim

*Superseded by the Closeout section below, which narrows these sentences further.*

1. We are not aware of prior work in which the verification verdict for a numerical claim is the conformal validity of a prediction interval, nor of an abstention trigger derived from effective calibration sample size.
2. On a reused evaluation period at one site, checking claims about predicted PV output against a context-weighted conformal interval left 91.4 % of true claims NOT_REFUTED and refuted 95.6 % of claims off by a quarter of rated power, where exact matching accepted 2.3 % of true claims; claims off by a tenth of rated power were left NOT_REFUTED 20.0 % of the time.
3. Context-weighted conformal calibration, a post-hoc wrapper on unchanged point models, reduced the worst hourly coverage deviation of four PV models from 0.082–0.091 to 0.040–0.061 and narrowed the intervals, while the skill of the PV power forecast measured against the convex persistence–climatology reference was 9.5 % to 19.8 %.


---

# Closeout

## C1. Zero new reads of the evaluation period

No step of the closeout read the reused evaluation period. The α grid, the shipped-α rule and the protocols for the accepted-set and learning-curve analyses were committed in the pre-registration addendum **`7f00a1d`** (2026-11-26 00:52:32 +05:30) before any of them ran. The single run at `c428e0c` stored aggregates only, with no per-row predictions, residuals, ESS or A7 decisions. An α sweep "against the stored claims", or accepted-set coverage "from the stored A7 decisions", on that period would therefore have needed it re-predicted: a new read. Under the closeout's own rule those analyses were **not run** on it. They ran on the dev calibration surface and on dev-only learning-curve blocks instead. Choosing the shipped α there is also the correct protocol: choosing it on the evaluation period would be selection on it. Every script asserts that it received no evaluation row (`assert_not_touching_test`).

**Provenance, corrected.** `src/` on `master` was already not byte-identical to the Phase 7 run commit (`fe35867`) before this branch existed: `d9282fd` added `src/site_estimate.py`, and `bbbede5` changed it. Earlier wording that assumed byte-identity was wrong. The reused evaluation period is the 51 days Part A used for reporting. Throughout this report it is called the **reused evaluation period**, never a held-out, unseen or fresh test set.

## C2. The interval verdict is NOT_REFUTED

**NOT_REFUTED means the claimed value lies inside a conditionally valid interval: the model cannot rule it out. It does not mean the claim is correct.** Formerly named VERIFIED. The three verdicts are NOT_REFUTED, REFUTED and A7_NO_VALID_INTERVAL. The typed verifier's deterministic exact match keeps its strong verdict (SUPPORTED, shown as "supported").

The rename flows through `src/verify/interval.py`, the trace (`Verdict.strength`, method `interval_not_refuted` / `interval_refuted` / `interval_a7`), the reason-code table (`src/abstain.py`), `/limitations` (`no_valid_interval`), the UI and this report. The agent graph is unchanged, so its internal routing category for a NOT_REFUTED claim is still SUPPORTED: the sentence is kept in the answer, and `verification_pass_rate` counts it as passing. Readers see `strength`. The UI renders it muted, italic and not bold ("supported" is bold and green), never in the error style, with one line beside it: *consistent with the model's prediction interval at 90 %; the model cannot distinguish claims closer than its own uncertainty.*

## C3. Track C is a confirmation; Track E is continuous weighting against fixed strata

| model (reused evaluation period, hours with ≥ 100 points) | max/min hourly miscoverage, split | range, split | max/min, context-aware | range, context-aware |
|---|---:|---:|---:|---:|
| PV performance model | 11.5× | 1.3–14.6 % | 3.3× | 3.9–12.8 % |
| PV power forecast, h = 10 min | 18.8× | 0.9–16.7 % | 3.3× | 4.1–13.5 % |
| PV power forecast, h = 30 min | 8.9× | 1.8–15.8 % | 2.0× | 6.0–12.2 % |
| PV power forecast, h = 60 min | 11.3× | 1.4–15.5 % | 3.3× | 3.9–13.1 % |

*Geometry-Conditioned Conformal Calibration for Guaranteed False-Alarm Control in Uncertain Nonlinear Photovoltaic Systems*, Applied Sciences 16(20):10156, reports that the false-alarm rate of pooled split-conformal calibration varies by a factor of **58.3** across solar-elevation strata (100.44 kWp near Madrid, 33 measured days, α = 0.05). It fixes this with Mondrian conformal over elevation strata (cuts at 29°, 20°, 10°): per-stratum false-alarm rates 5.4–6.2 % and 5.7 % marginally, against 5 %. Our pooled-by-Gt split interval shows the same phenomenon, measured on power rather than on a fault score: hourly miscoverage varies by the factors above. **Track C is therefore an independent confirmation on different hardware, not a discovery.**

**Conformity score.** Ours is the **absolute** residual |y − ŷ|, not normalised (`src/models.py`, `conformal_quantiles`; the same score in `src/conformal_context.py`). With an absolute score, a stratum's half-width is set by its pooled error scale. Hours whose errors are smaller in watts than that scale (07 and 17 h, low output) are over-covered, and hours whose errors are larger (midday) are under-covered. The direction of miscoverage follows from the score's scaling. A normalised score would move it.

**Track E, repositioned.** The geometry-conditioned paper calibrates within **fixed geometric strata**. Track E weights calibration residuals **continuously** by similarity in a 7-dimensional context. Fixed strata give a per-stratum finite-sample guarantee. Continuous weighting adapts more smoothly, with no such guarantee. Measured here, it reduced the worst-hour deviation from 0.082–0.091 to 0.040–0.061 on the reused evaluation period, and a **residual gap remains**: no model reaches nominal in every hour. Cross-day correlation of 10-minute residuals breaks exchangeability in practice, here as there.

![coverage by hour](coverage_by_hour_reused_period.png)

## C4. α sweep: the precision–recall trade of interval-grounded checking

![alpha sweep](alpha_sweep.png)

**PV performance model** (dev calibration surface, scheme knn:200, n claims per class per α = 15228)

| α | true NOT_REFUTED | false ±20.5 W NOT_REFUTED | false ±51.25 W NOT_REFUTED | mean half-width (W) | A7 | mean offset of NOT_REFUTED false claims from truth (W) | their mean distance from the prediction, ±20.5 W class (W) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 68.9 % | 2.5 % | 0.3 % | 4.7 | 0 (0.00 %) | 24.0 | 6.0 |
| 0.2 | 79.4 % | 3.9 % | 0.5 % | 6.4 | 2 (0.01 %) | 24.1 | 9.0 |
| 0.1 | 90.0 % | 8.0 % | 1.1 % | 9.8 | 10 (0.07 %) | 24.1 | 12.8 |
| 0.05 | 95.2 % | 18.0 % | 2.2 % | 14.1 | 30 (0.20 %) | 23.9 | 16.2 |
| 0.01 | 89.0 % | 56.8 % | 9.3 % | 28.6 | 1563 (10.26 %) | 24.8 | 19.7 |

**PV power forecast, h = 10 min** (dev calibration surface, scheme rbf:1.0, n claims per class per α = 9428)

| α | true NOT_REFUTED | false ±20.5 W NOT_REFUTED | false ±51.25 W NOT_REFUTED | mean half-width (W) | A7 | mean offset of NOT_REFUTED false claims from truth (W) | their mean distance from the prediction, ±20.5 W class (W) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 69.7 % | 6.3 % | 0.9 % | 6.8 | 0 (0.00 %) | 24.4 | 7.4 |
| 0.2 | 80.2 % | 9.5 % | 1.5 % | 9.5 | 0 (0.00 %) | 24.6 | 10.4 |
| 0.1 | 90.9 % | 23.5 % | 4.0 % | 16.3 | 1 (0.01 %) | 25.0 | 15.6 |
| 0.05 | 96.1 % | 55.6 % | 10.7 % | 27.7 | 3 (0.03 %) | 25.5 | 19.2 |
| 0.01 | 94.9 % | 94.5 % | 66.7 % | 66.6 | 444 (4.71 %) | 33.2 | 21.6 |

**PV power forecast, h = 30 min** (dev calibration surface, scheme knn:200, n claims per class per α = 8887)

| α | true NOT_REFUTED | false ±20.5 W NOT_REFUTED | false ±51.25 W NOT_REFUTED | mean half-width (W) | A7 | mean offset of NOT_REFUTED false claims from truth (W) | their mean distance from the prediction, ±20.5 W class (W) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 67.7 % | 10.8 % | 3.2 % | 9.9 | 0 (0.00 %) | 27.5 | 10.0 |
| 0.2 | 78.2 % | 16.3 % | 4.8 % | 13.3 | 0 (0.00 %) | 27.5 | 13.0 |
| 0.1 | 89.0 % | 32.1 % | 9.0 % | 20.8 | 0 (0.00 %) | 27.2 | 17.5 |
| 0.05 | 94.5 % | 55.1 % | 18.1 % | 31.7 | 0 (0.00 %) | 28.1 | 19.9 |
| 0.01 | 99.0 % | 91.9 % | 51.3 % | 62.0 | 0 (0.00 %) | 31.5 | 22.2 |

**PV power forecast, h = 60 min** (dev calibration surface, scheme knn:200, n claims per class per α = 8227)

| α | true NOT_REFUTED | false ±20.5 W NOT_REFUTED | false ±51.25 W NOT_REFUTED | mean half-width (W) | A7 | mean offset of NOT_REFUTED false claims from truth (W) | their mean distance from the prediction, ±20.5 W class (W) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 66.8 % | 18.4 % | 4.8 % | 12.9 | 0 (0.00 %) | 26.8 | 10.2 |
| 0.2 | 77.7 % | 26.4 % | 6.6 % | 16.8 | 0 (0.00 %) | 26.6 | 13.1 |
| 0.1 | 89.1 % | 45.8 % | 11.9 % | 25.8 | 0 (0.00 %) | 26.8 | 17.2 |
| 0.05 | 94.9 % | 67.9 % | 25.4 % | 38.3 | 0 (0.00 %) | 28.9 | 20.0 |
| 0.01 | 98.8 % | 93.8 % | 64.5 % | 69.1 | 0 (0.00 %) | 33.0 | 22.9 |

**Shipped α = 0.1**, by the pre-registered rule: smallest alpha whose false (+-0.10*P_rated) NOT_REFUTED rate for the PV performance model on the dev surface is <= 0.10; else 0.30. At that α the PV performance model leaves 90.0 % of true claims NOT_REFUTED and 8.0 % / 1.1 % of the ±20.5 / ±51.25 W false claims, so the verifier's level is unchanged. The same rule would return α = 0.2 at h = 10 min, 0.3 at h = 30 min, 0.3 at h = 60 min for the forecasters: their intervals are wider, so a tolerable false-accept rate needs a lower level. These are reported, not shipped: the forecast tool has no interval verifier (D3). Untimed queries keep 0.10. At α = 0.01 A7 binds: the ESS threshold rises to 99 and A7 abstains on 1,563 of the performance model's dev points, which is why that model's true-claim rate falls at that level.

## C5. The covariate-measurability audit

**Passed, on every path, including D1** (`a7_measurability_audit.md`). The A7 decision reads the query context (time, measured input irradiance or the origin's clear-sky index, the model's prediction), the calibration contexts and, for D1, only the calibration weights. Whether the interval is finite depends on Σw alone. A7 is decided before any claimed or realised value is looked at.

**What the audit does not give.** A width-based rule passes the same audit, because the half-width is also a function of covariates and calibration residuals. Measurability therefore does not separate A7 from a width rule. And conditioning on any covariate event changes the accepted query's distribution relative to an unfiltered calibration set. Mondrian calibration avoids that by calibrating within the group; A7's interval does not. **No coverage guarantee on the accepted set follows from the audit, for either rule.** The measurements in C6 are what remain.

## C6. Coverage on the accepted set, against a width rule at matched count (α = 0.10)

**Dev calibration surface.**

| model | A7 abstentions | PICP accepted, A7 | gap vs 0.90 | PICP accepted, width rule | gap |
|---|---:|---:|---:|---:|---:|
| PV performance model | 10 | 0.9005 | +0.0005 | 0.9004 | +0.0004 |
| PV power forecast, h = 10 min | 1 | 0.9090 | +0.0090 | 0.9090 | +0.0090 |
| PV power forecast, h = 30 min | 0 | 0.8900 | -0.0100 | 0.8900 | -0.0100 |
| PV power forecast, h = 60 min | 0 | 0.8911 | -0.0089 | 0.8911 | -0.0089 |

A7 abstains on at most 10 points here, so the two rules cannot be told apart on this surface.

**Learning-curve blocks (dev only; calibration inside the block, queries outside).** Mean over the four starts.

| volume | abstained (A7 = width count) | PICP all queries | PICP accepted, A7 | gap | PICP abstained, A7 | PICP accepted, width rule | gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7 d | 98.3 % | 0.742 | 0.754 | -0.146 | 0.742 | 0.922 | +0.022 |
| 14 d | 95.1 % | 0.633 | 0.819 | -0.081 | 0.624 | 0.762 | -0.138 |
| 30 d | 86.9 % | 0.775 | 0.799 | -0.101 | 0.772 | 0.843 | -0.057 |
| 61 d | 34.9 % | 0.737 | 0.701 | -0.199 | 0.796 | 0.707 | -0.193 |
| 91 d | 19.3 % | 0.690 | 0.654 | -0.246 | 0.823 | 0.679 | -0.221 |
| 182 d | 14.8 % | 0.743 | 0.719 | -0.181 | 0.834 | 0.722 | -0.178 |

Coverage on the A7-accepted set is **well below nominal** at every volume, with gaps from −0.08 to −0.25 on the means and down to −0.50 in single blocks. The queries lie outside the block's season, so this is covariate shift, which neither rule corrects. A7 is not consistently better than the width rule at a matched count. It is worse at 7 and 30 days, better at 14 days, and within 0.03 of it (slightly below) from 61 days on. In 11 of the 12 blocks from 61 days on, the A7-abstained set covered **better** than the accepted set: A7 refused queries the interval had got right, the same pattern the selective-prediction literature reports for width rules. **The claim that a covariate-measurable abstention rule preserves coverage while a width rule does not is not supported by these data.** Per-stratum tables (hour, clear-sky index) and the abstained-set profiles are in `closeout_dev.json` and `closeout_lc.json`.

## C7. A7 by learning-curve volume

![A7 by volume](a7_by_volume.png)

| volume | mean calibration rows | A7 firing rate (mean) | range over starts | ESS quartiles (mean over starts) vs threshold 9 | dev-query MAE (W) |
|---|---:|---:|---:|---:|---:|
| 7 d | 302 | 98.3 % | 96.9 % – 99.0 % | 0.0 / 0.0 / 0.0 | 9.49 |
| 14 d | 564 | 95.1 % | 93.1 % – 96.5 % | 0.0 / 0.0 / 0.0 | 8.71 |
| 30 d | 1105 | 86.9 % | 80.0 % – 95.3 % | 0.0 / 0.0 / 3.6 | 8.73 |
| 61 d | 2461 | 34.9 % | 23.1 % – 44.6 % | 7.5 / 11.9 / 19.6 | 8.28 |
| 91 d | 3810 | 19.3 % | 1.8 % – 35.2 % | 12.1 / 20.2 / 31.2 | 8.00 |
| 182 d | 7609 | 14.8 % | 5.6 % – 24.2 % | 13.5 / 22.5 / 35.3 | 6.96 |

A7 fires on nearly every out-of-block query at one week (98 %), and on 35 % at two months, 19 % at three months and 15 % at six months. It never falls below the pre-registered 5 %, so **the A7 crossover is not reached within six months** (`a7_crossover_days` = None). Part A's accuracy crossover, where the mean learning-curve MAE first beats the physics model, is **91 days**, measured on the reused evaluation period. The two do not coincide. Accuracy catches up with physics at three months, while A7 still judges 15–19 % of out-of-season queries to lack comparable calibration data at three to six months. The two are measured on different surfaces (A7: dev queries outside the block; accuracy: the evaluation period) and are reported side by side, not merged. Note: the 30-day block from 1 July holds the same rows as the 14-day block (July has a data gap).

## C8. Confidence, split by group, with the component labelled

| dev question | group | cell | basis | component before | after | score before | score after |
|---|---:|---:|---:|---:|---:|---:|---:|
| T3-02 | untimed or forecast (by construction) | gt_regime 300-600 | by construction | 0.8865 | 0.8998 | 0.9716 | 0.9749 |
| T3-03 | untimed or forecast (by construction) | gt_regime 900+ | by construction | 0.9187 | 0.8954 | 0.9797 | 0.9738 |
| T3-05 | timed what-if (measured) | hour 12 | measured | 0.9284 | 0.8898 | 0.9821 | 0.9725 |
| T3-07 | untimed or forecast (by construction) | gt_regime 600-900 | by construction | 0.8928 | 0.9003 | 0.9732 | 0.9751 |
| T4-03 | untimed or forecast (by construction) | gt_regime 300-600 | by construction | 0.8063 | 0.8998 | 0.9516 | 0.9749 |
| T4-04 | untimed or forecast (by construction) | gt_regime 600-900 | by construction | 0.9151 | 0.9003 | 0.9788 | 0.9751 |
| T4-10 | untimed or forecast (by construction) | gt_regime 600-900 | by construction | 0.8799 | 0.9003 | 0.9700 | 0.9751 |
| T4-12 | untimed or forecast (by construction) | gt_regime 900+ | by construction | 0.9185 | 0.8954 | 0.9796 | 0.9738 |

| group | n | component after (range) | mean score before → after | bucket changes |
|---|---:|---:|---:|---:|
| timed what-if (measured) | 1 | 0.8898–0.8898 | 0.9821 → 0.9725 | 0 |
| untimed or forecast (by construction) | 7 | 0.8954–0.9003 | 0.9721 → 0.9747 | 0 |

For untimed queries (and the forecast tool) the component is the split interval's coverage in its own Gt stratum, about 0.90 **by construction**. It is a tautology, not a measurement, and it is labelled so in the trace (`basis: by_construction`), in the UI detail and here. Only a timed what-if query reads a **measured**, out-of-fold hour cell of the context-aware interval. One dev question (T3-05) qualifies; its tool call was re-run locally on the selected model, with no LLM call. **Deviation D2:** untimed queries read their cell from the performance model's data, because no out-of-fold residuals exist for the environment-only model. The component is kept, and labelled.

## C9. Deployment scope

**Context-aware conformal is deployed on one path of four.** Only the agent's timed what-if path (`predict_conditional` with a timestamp, default site) uses the selected model, its context-aware interval and A7 (deviation D3). Day-ahead, the API and the forecast tool keep the deployed models and the split interval. Paper text must not say the system uses context-aware conformal. It says the what-if path does: worst-hour coverage deviation 0.087 → 0.061 and mean width 10.3 → 9.9 W for the PV performance model on the reused evaluation period.

**Housekeeping.** The UI rebuild and the activity-history work were committed on their own branch, **`ui-rebuild`** (`825a1d6`, from `master`), merged into `prediction-v2` (`3dfee30`). The v2-only UI edits (the A7 title, the ESS line on the abstention card, NOT_REFUTED rendering, task-name labels) are `139d13a` on `prediction-v2`. `master` is untouched (`13d3559`). Three tests fail on this branch by design: `test_api.py::test_ask_returns_the_whole_glass_box_from_one_response` (every functional assertion passes; it stops at the provenance line), `test_api.py::test_app_is_not_in_debug_and_src_pipeline_files_are_byte_identical_to_the_run_commit` and `test_site_estimate.py::test_router_and_pipeline_are_untouched`. In each, the guard correctly detects that `src/` changed since the run commit. Separately, `test_site_estimate.py::test_dashboard_page_shows_assumptions_beside_the_numbers` was already failing before this branch and is unrelated. The SHA-256 hashes in `lock_manifest.json` still match (confirmed). The saved model and data hashes after the closeout are in `closeout_manifest.json`.

## C10. What got worse

- **The accepted-set claim did not survive measurement.** A7's accepted set under-covers badly out of season, and A7 is not better than a width rule at a matched count (C6).
- **The A7 crossover is not reached within six months, and does not coincide with the 91-day accuracy crossover** (C7).
- **NOT_REFUTED still counts as passing** in the graph and in `verification_pass_rate`, because the graph is frozen. Only the reader-facing verdict is weaker.
- **The α sweep could not be run on the evaluation period**, because per-row outputs were never stored. Its numbers are dev-surface numbers.
- **The forecasters would need α = 0.20–0.30** for a false-accept rate the performance model reaches at 0.10. Interval-grounded checking is much weaker on forecasts than on the performance model.
- **The timed confidence group has one member.** Its "measured" label is real, but n = 1 says nothing about its typical value.

## C11. What the paper may claim

1. We are not aware of prior work in which the verdict on a numerical claim about a predicted quantity is whether it lies inside a conditionally valid conformal interval, reported three-valued (NOT_REFUTED, REFUTED, no valid interval), nor of an abstention trigger derived from the effective calibration sample size.
2. On one PV site, the level α of interval-grounded checking trades true claims left NOT_REFUTED against false claims left NOT_REFUTED, and the trade worsens with forecast horizon (measured on the dev calibration surface, α ∈ {0.30, …, 0.01}).
3. We verify that our abstention criterion is a measurable function of the covariates and the calibration set alone, and we measure coverage on the accepted set under that condition. On this site's learning-curve blocks, coverage on the accepted set stayed below nominal, and was not better than that of a width-based rule at the same acceptance rate.
4. The stratum-dependent miscoverage of pooled split-conformal intervals reported for PV fault detection (Applied Sciences 16(20):10156) recurs, in its direction predicted by an absolute conformity score, for PV power prediction on different hardware; continuous context weighting reduced it without removing it.

Not claimed: conformal prediction, selective prediction, abstention, Mondrian calibration, risk–coverage analysis, or any guarantee on the accepted set. The earlier claim that covariate-measurable abstention "preserves conformal coverage on the accepted set" is withdrawn. The audit does not establish it, and the measurement contradicts it here.
