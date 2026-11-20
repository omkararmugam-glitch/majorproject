# EDA findings (facts computed from the data)

- Rows: 18,581; trainable: 17,955; flagged/untrainable: 626 (3.37%).
- Gt range 100.0113–1099.88 W/m²: the file contains no rows below 100 W/m² (Fig 6).
- Distinct days observed: 341. Missing-date runs: 2010-07-12→2010-07-31 (20 days); 2010-09-06→2010-09-07 (2 days); 2010-09-30→2010-09-30 (1 days); 2010-12-10→2010-12-10 (1 days) (Fig 5).

## Efficiency ratio Pmax/Gt by month (Fig 2)

| Month | Days | Mean Pmax/Gt (trainable) | Mean Pmax/Gt (all rows with Pmax) | Mean module temp °C |
|---|---:|---:|---:|---:|
| Jan | 31 | 0.2140 | 0.2151 | 29.0 |
| Feb | 28 | 0.2091 | 0.2151 | 35.7 |
| Mar | 31 | 0.2000 | 0.2008 | 44.0 |
| Apr | 30 | 0.1896 | 0.1900 | 48.8 |
| May | 31 | 0.1795 | 0.1798 | 49.9 |
| Jun | 30 | 0.1769 | 0.1774 | 48.0 |
| Jul | 11 | 0.1811 | 0.1840 | 46.7 |
| Aug | 31 | 0.1972 | 0.2003 | 43.7 |
| Sep | 27 | 0.2022 | 0.2060 | 41.9 |
| Oct | 31 | 0.2039 | 0.2045 | 44.8 |
| Nov | 30 | 0.2112 | 0.2117 | 36.7 |
| Dec | 30 | 0.2045 | 0.2056 | 31.0 |

- Trainable-row ratio: highest 0.2140 (Jan), lowest 0.1769 (Jun). Correlation between monthly mean ratio and monthly mean module temperature: -0.827.
- The 'all rows' column includes rows later flagged by the ratio rule; flagged rows raise the mean because most ratio flags are on the high side.

## Correlation with Pmax — permitted features only, trainable rows (Fig 4)

- irradiance: 0.9770
- module_temp: 0.6115
- wind_speed: 0.2874
- ambient_temp: 0.1423

## Diurnal shape (Fig 3a/3b)

- Mean trainable Pmax peaks at hour 12 (143.4 W).
- Earliest/latest observation: 06:40 / 18:20.

## Cleaning flags (Fig 7)

- null_target: 171
- ratio_high: 277
- ratio_low: 162
- temp_inversion_midday: 16
- any_flag_total: 626

## Figures

01_pmax_vs_gt · 02_monthly_efficiency_ratio · 03a/03b diurnal profiles · 04_correlation_permitted · 05_availability_calendar · 06_gt_distribution · 07_ratio_residual_flags
