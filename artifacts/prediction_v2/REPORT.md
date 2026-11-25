# Prediction v2: report

**Post-evaluation section. Not part of the graded run.** The evaluated system is `master`; every number below comes from branch `prediction-v2`. No Phase 7 metric is restated here as a result of this branch.

## 1. What was pre-registered, and when

| step | commit | timestamp |
|---|---|---|
| pre-registration (`preregistration.md`) | `a960286` | 2026-11-25 22:37:58 +05:30 |
| lock: Track D, selection, CP w, Track E tuning, deviation D1 (`selection.json`, `lock_manifest.json`) | `ac79db5` | 2026-11-25 23:33:49 +05:30 |
| the single test run (sentinel `FINAL_TEST_TOUCHED.json`, run from `ac79db5`) | `c428e0c` | 2026-11-25 23:34:04+05:30 (outputs committed 23:34:41) |

Pre-registered: the 1-SE selection rule over ridge, random forest, gradient boosting and the existing best model; CP with one w per horizon fitted on dev; the coverage strata and the 100-point reporting floor; the physics-block paired decision rule; context-aware conformal (KNN, RBF) tuned on dev and accepted on worst-hour coverage; the interval verifier's scope (world claims only), claim set and default rule; one test touch. Disclosed in advance: the test days were already used by Part A for reporting (never for selection), and the physics block had already been tested in Part A. The test period was read once, by `final_test.py`, which refuses a second run. Deviations: D1 (found before the test run: an infinite interval also triggers A7), and D2–D3 (integration only, made after it; no test number affected). See `deviations.md`.

## 2. Forecast skill against four references (PV power forecast)

| horizon | model | CP w | test vs persistence | test vs smart persistence | test vs climatology | test vs CP | CV vs smart persistence | CV vs CP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h = 10 min | linear | 0.96 | 29.2 % | 10.8 % | 62.8 % | **9.5 %** | 6.5 % | 5.3 % |
| h = 30 min | linear | 0.88 | 52.8 % | 16.6 % | 50.9 % | **14.2 %** | 15.0 % | 11.6 % |
| h = 60 min | ridge | 0.79 | 66.3 % | 25.0 % | 41.5 % | **19.8 %** | 22.2 % | 17.3 % |

*Skill S = 1 − MAE_model / MAE_reference, on the 51 held-out days. CP = w · smart persistence + (1 − w) · climatology, the reference recommended by the meta-analysis of arXiv 2208.10536, where skill against smart persistence alone runs 9–27 points higher than against CP. w was fitted once per horizon on dev out-of-fold predictions; CV skill against CP is therefore slightly conservative.*

Moving the reference from smart persistence to CP lowers the test skill by 1.3, 2.4 and 5.2 points at 10, 30 and 60 min. That is far less than 9–27, because the fitted w (0.96, 0.88, 0.79) leaves CP close to smart persistence at this site and resolution.

## 3. The two tasks, their references, their metrics

|  | Task 1: PV performance model | Task 2: PV power forecast |
|---|---|---|
| maps | measured Gt, temperatures, wind, time → Pmax at the same instant | history to t, geometry at t+h → Pmax(t+h) |
| code names | `conditional_*` | `forecast_h*` |
| reference | the calibrated physical model chain (PVWatts/pvlib, Faiman cell temperature) | CP; persistence, smart persistence, climatology alongside |
| metric | MAE (W) | skill against CP |
| selected model (1-SE rule) | random_forest on `env_time_physics` | linear (h = 10), linear (h = 30), ridge (h = 60) |
| test result | MAE 4.660 W vs physics chain 8.084 W | 9.5 % (h = 10), 14.2 % (h = 30), 19.8 % (h = 60) |

Persistence is not a Task 1 reference; CP is not a Task 1 metric. For orientation only, not as a result of this branch: the deployed `master` performance model (gradient boosting on `env_time`) scored 4.682 W on the same days in Part A. Task 1 rows: 2727 test points.

Naming: labels, docstrings, the Models page and the API summary now say *PV performance model* and *PV power forecast*. Identifiers that load stored models and traces (`conditional_env_time`, `forecast_h30_solar`) and Part A's committed artifacts (`model_comparison.md`, README), which use "Task A / Task B", are unchanged: Task A = Task 1, Task B = Task 2.

## 4. Conditional coverage, before and after (nominal 90 %)

Before = the existing split interval (Mondrian by Gt regime). After = the context-aware interval kept by section 6. Test days. A cell with fewer than 100 test points is reported as insufficient, never scored. "n calibration" counts the dev calibration residuals in that stratum. Task 2 has none in winter: the expanding-window folds never validate January–February.

![coverage by hour](coverage_by_hour.png)

| model | marginal PICP split | marginal PICP context-aware | worst-hour deviation from 0.90, split | worst-hour context-aware | mean width split (W) | mean width context-aware (W) |
|---|---:|---:|---:|---:|---:|---:|
| PV performance model | 0.905 | 0.909 | 0.087 (h07) | 0.061 (h17) | 10.3 | 9.9 |
| PV power forecast, h = 10 min | 0.908 | 0.909 | 0.091 (h17) | 0.059 (h09) | 17.2 | 14.5 |
| PV power forecast, h = 30 min | 0.909 | 0.912 | 0.082 (h17) | 0.040 (h10) | 23.2 | 18.7 |
| PV power forecast, h = 60 min | 0.922 | 0.927 | 0.086 (h16) | 0.061 (h09) | 28.3 | 23.0 |

The split interval over-covers at the ends of the day (0.97–0.99 at 07 and 17 h) and under-covers around midday (down to 0.83–0.85), although its marginal coverage is nominal. That is the reverse of the pattern arXiv 2510.15780 reports. At this site the morning and evening errors are small in watts, while the Mondrian-by-Gt half-width is not.

### PV performance model

**By hour**

| hour | n test | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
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

| csi_bin | n test | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
|---|---:|---:|---:|---:|---:|---:|
| overcast | 177 | 1571 | 0.814 | 6.5 | 0.910 | 9.1 |
| partly cloudy | 703 | 4573 | 0.825 | 9.9 | 0.873 | 12.5 |
| clear | 1847 | 9084 | 0.944 | 10.9 | 0.923 | 9.0 |

**By season (IMD)**

| season | n test | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
|---|---:|---:|---:|---:|---:|---:|
| winter | 427 | 2277 | 0.848 | 10.3 | 0.852 | 10.7 |
| pre-monsoon | 802 | 4611 | 0.934 | 10.5 | 0.911 | 8.2 |
| monsoon | 810 | 4461 | 0.854 | 10.0 | 0.912 | 13.0 |
| post-monsoon | 688 | 3879 | 0.965 | 10.5 | 0.939 | 7.8 |

**By predicted-value decile (dev edges)**

| pred_decile | n test | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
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

| hour | n test | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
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

| csi_bin | n test | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
|---|---:|---:|---:|---:|---:|---:|
| overcast | 71 | 698 | insufficient (n = 71) | — | insufficient (n = 71) | — |
| partly cloudy | 532 | 2634 | 0.853 | 18.8 | 0.857 | 18.4 |
| clear | 1419 | 6096 | 0.949 | 16.5 | 0.937 | 11.9 |

**By season (IMD)**

| season | n test | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
|---|---:|---:|---:|---:|---:|---:|
| winter | 329 | 0 | 0.900 | 16.6 | 0.848 | 11.5 |
| pre-monsoon | 607 | 3553 | 0.919 | 17.4 | 0.891 | 11.3 |
| monsoon | 502 | 2747 | 0.849 | 17.5 | 0.918 | 21.6 |
| post-monsoon | 584 | 3128 | 0.950 | 17.0 | 0.955 | 13.3 |

**By predicted-value decile (dev edges)**

| pred_decile | n test | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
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

| hour | n test | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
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

| csi_bin | n test | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
|---|---:|---:|---:|---:|---:|---:|
| overcast | 66 | 636 | insufficient (n = 66) | — | insufficient (n = 66) | — |
| partly cloudy | 488 | 2469 | 0.852 | 25.5 | 0.873 | 24.7 |
| clear | 1364 | 5782 | 0.949 | 22.2 | 0.937 | 14.8 |

**By season (IMD)**

| season | n test | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
|---|---:|---:|---:|---:|---:|---:|
| winter | 314 | 0 | 0.901 | 22.3 | 0.885 | 15.2 |
| pre-monsoon | 565 | 3334 | 0.947 | 23.6 | 0.904 | 14.1 |
| monsoon | 480 | 2585 | 0.823 | 24.2 | 0.900 | 30.5 |
| post-monsoon | 559 | 2968 | 0.948 | 22.6 | 0.946 | 15.0 |

**By predicted-value decile (dev edges)**

| pred_decile | n test | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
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

| hour | n test | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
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

| csi_bin | n test | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
|---|---:|---:|---:|---:|---:|---:|
| overcast | 67 | 574 | insufficient (n = 67) | — | insufficient (n = 67) | — |
| partly cloudy | 423 | 2263 | 0.891 | 30.8 | 0.894 | 28.9 |
| clear | 1287 | 5390 | 0.955 | 27.0 | 0.954 | 19.2 |

**By season (IMD)**

| season | n test | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
|---|---:|---:|---:|---:|---:|---:|
| winter | 297 | 0 | 0.916 | 27.3 | 0.923 | 20.0 |
| pre-monsoon | 515 | 3060 | 0.959 | 28.5 | 0.915 | 18.1 |
| monsoon | 444 | 2414 | 0.829 | 30.3 | 0.926 | 36.2 |
| post-monsoon | 521 | 2753 | 0.967 | 27.0 | 0.944 | 18.4 |

**By predicted-value decile (dev edges)**

| pred_decile | n test | n calibration | PICP split | width split (W) | PICP context-aware | width context-aware (W) |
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

**Decision rule:** mean paired improvement 0.069 W > paired SE 0.027 W, so **the block stays**. Its size: 1.5 % of MAE. Under an unpaired reading (difference 0.069 W against the base's fold SE 0.170 W) it would have been dropped. The result is consistent with Part A and with arXiv 2610.38976: physics in the features helps a little and reliably, not much. With the block kept, the 1-SE rule selected a random forest over gradient boosting. Its single test MAE was 4.660 W.

## 6. Context-aware conformal

| model | scheme (tuned on dev) | worst-hour deviation split | worst-hour deviation context-aware | marginal PICP context-aware (floor 0.88) | decision |
|---|---:|---:|---:|---:|---:|
| PV performance model | knn:200 | 0.087 | 0.061 | 0.909 | **stays** |
| PV power forecast, h = 10 min | rbf:1.0 | 0.091 | 0.059 | 0.909 | **stays** |
| PV power forecast, h = 30 min | knn:200 | 0.082 | 0.040 | 0.912 | **stays** |
| PV power forecast, h = 60 min | knn:200 | 0.086 | 0.061 | 0.927 | **stays** |

*Context: sin/cos hour, sin/cos day of year, position in the solar day, clear-sky index, predicted value; `StandardScaler` statistics from the dev calibration contexts. Weighted split conformal with the query's mass at +∞. Grids: KNN k ∈ {50, 100, 200, 400, 800}, RBF h ∈ {0.25, 0.5, 1, 2}. Tuning objective on the dev calibration surface: mean over hours of |PICP − 0.90|.*

## 7. Interval-grounded numerical verification

| claim (all four models, test rows) | n | accepted: existing verifier | accepted: interval verifier | A7 abstentions |
|---|---:|---:|---:|---:|
| world claim = realised Pmax (TRUE) | 8444 | 2.3 % | 91.4 % | 1 |
| world claim = realised ± 20.5 W (FALSE) | 8444 | 0.3 % | 20.0 % | 1 |
| world claim = realised ± 51.25 W (FALSE) | 8444 | 0.0 % | 4.4 % | 1 |
| world claim = point prediction (no truth label) | 8444 | 100.0 % | 100.0 % | 1 |
| restatement = model output (TRUE) | 8444 | 100.0 % | 100.0 % | 0 |
| restatement = output ± 20.5 W (FALSE) | 8444 | 0.5 % | 0.5 % | 0 |

| model | true world claims accepted | false (±20.5 W) accepted | false (±51.25 W) accepted | A7 |
|---|---:|---:|---:|---:|
| PV performance model | 90.9 % | 7.3 % | 1.6 % | 1 |
| PV power forecast, h = 10 min | 90.9 % | 15.0 % | 2.9 % | 0 |
| PV power forecast, h = 30 min | 91.2 % | 26.1 % | 6.3 % | 0 |
| PV power forecast, h = 60 min | 92.7 % | 38.4 % | 8.2 % | 0 |

True world claims accepted: interval verifier 91.4 %, existing verifier 2.3 %. The existing one accepts a world claim only when its number happens to equal a number in the model's payload. False world claims rejected at ±20.5 W: 80.0 % against 99.7 %. A7 fired on 1 of 8444 test rows. Restatements are unchanged by construction. Pre-registered default rule (at least as many true world claims accepted): **met**, so on the branch the interval verifier is the default for world claims, and `typed` remains runnable.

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

- **False world claims accepted.** At ±20.5 W the interval verifier accepts 20.0 % (existing: 0.3 %), rising with horizon to 38.4 % at 60 min, because the intervals are wide there. The interval tests whether a value is plausible, not whether it is accurate.
- **The new confidence component is nearly constant** for untimed queries (0.895–0.900). Mondrian-by-Gt split coverage per Gt regime is 0.90 by construction. It is calibrated, but it carries less information about the query than the formula it replaced.
- **A7 almost never fires.** It fired on 1 test row and 10 dev points; every forecaster's minimum test ESS is above 180. With a year of 10-minute data the calibration set is dense in the 7-dimensional context, so the statistical abstention trigger is real but rare here.
- **Strata the context-aware interval made worse:** performance model, clear sky 0.944 → 0.923 and top decile 0.899 → 0.881; 10 min, winter 0.900 → 0.848 (no winter calibration residuals for any forecaster); 60 min marginal coverage 0.927, now over-covered. Its marginal coverage rose above nominal for every model.
- **Still uncovered:** under-populated hours (06, 18, and 07–08 and 17 for the forecasters) and overcast skies for every forecaster (66–71 test points) are not scored, and nothing here makes them so.
- **The branch performance model is a different model, not just more features.** Random forest replaced gradient boosting through the 1-SE rule, and the block's 0.07 W dev gain does not show as a clear test difference (4.660 W here; 4.682 W for `master`'s model in Part A, not a comparison this pass was designed to make). Day-ahead and the API keep the old model (D3).

## 10. What the paper can claim

1. We are not aware of prior work in which the verification verdict for a numerical claim is the conformal validity of a prediction interval, nor of an abstention trigger derived from effective calibration sample size.
2. On held-out days at one site, verifying claims about predicted PV output against a context-weighted conformal interval accepted 91.4 % of true claims and rejected 95.6 % of claims off by a quarter of rated power, where exact matching accepted 2.3 % of true claims; claims off by a tenth of rated power were accepted 20.0 % of the time.
3. Context-weighted conformal calibration, a post-hoc wrapper on unchanged point models, reduced the worst hourly coverage deviation of four PV models from 0.082–0.091 to 0.040–0.061 and narrowed the intervals, while the skill of the PV power forecast measured against the convex persistence–climatology reference was 9.5 % to 19.8 %.
