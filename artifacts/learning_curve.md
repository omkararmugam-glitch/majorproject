# Learning curve — how much history does a new plant need?

The conditional model was refitted on **contiguous** blocks of history of increasing length, each repeated from four seasonal start points (1 Jan, 1 Apr, 1 Jul, 1 Oct; first available day on or after). Every point is scored on the **same fixed test set**: the held-out whole days sampled across all months that every other result uses. The persisted algorithm and hyper-parameters are reused (no re-tuning per block). A block that runs past 31 Dec continues from 1 Jan (one-year record). July has few days of data, so a July-start block contains fewer days than its calendar length.

**Zero-data anchor: PVWatts physics model, test MAE 8.08 W** (205 W capacity assumed, measured weather; see model_comparison.md).

![learning curve](figures/learning_curve.png)

## `env_time` (gradient_boosting) — test MAE (W) on 2727 rows / 51 held-out days

| History | Start Jan | Start Apr | Start Jul | Start Oct | Mean | Spread (max−min) | Beats physics? |
|---|---:|---:|---:|---:|---:|---:|---|
| 1 week | 11.69 (6 d) | 8.60 (7 d) | 11.78 (6 d) | 7.47 (5 d) | **9.88** | 4.31 | some starts |
| 2 weeks | 11.67 (12 d) | 6.90 (13 d) | 10.64 (9 d) | 6.88 (10 d) | **9.02** | 4.79 | some starts |
| 1 month | 10.78 (26 d) | 6.53 (26 d) | 10.64 (9 d) | 7.49 (25 d) | **8.86** | 4.25 | some starts |
| 2 months | 9.93 (52 d) | 6.53 (52 d) | 7.25 (34 d) | 8.71 (52 d) | **8.10** | 3.40 | some starts |
| 3 months | 6.63 (77 d) | 8.06 (78 d) | 7.65 (58 d) | 7.42 (77 d) | **7.44** | 1.43 | all 4 starts |
| 6 months | 5.39 (155 d) | 5.82 (136 d) | 6.16 (134 d) | 6.59 (154 d) | **5.99** | 1.20 | all 4 starts |
| 1 year | 4.68 (290 d) | 4.68 (290 d) | 4.68 (290 d) | 4.68 (290 d) | **4.68** | 0.00 | all 4 starts |

Persisted model on the full dev set (with CV tuning): 4.68 W. Cells show test MAE (days of data actually in the block).

**Crossover:** the trained model beats physics on average from **3 months** of history, and from every seasonal start from **3 months**.

## `env` (gradient_boosting) — test MAE (W) on 2727 rows / 51 held-out days

| History | Start Jan | Start Apr | Start Jul | Start Oct | Mean | Spread (max−min) | Beats physics? |
|---|---:|---:|---:|---:|---:|---:|---|
| 1 week | 12.23 (6 d) | 7.75 (7 d) | 11.29 (6 d) | 7.23 (5 d) | **9.63** | 5.00 | some starts |
| 2 weeks | 12.40 (12 d) | 7.01 (13 d) | 11.30 (9 d) | 6.70 (10 d) | **9.36** | 5.70 | some starts |
| 1 month | 9.32 (26 d) | 6.61 (26 d) | 11.30 (9 d) | 7.22 (25 d) | **8.61** | 4.69 | some starts |
| 2 months | 8.01 (52 d) | 6.48 (52 d) | 8.38 (34 d) | 7.41 (52 d) | **7.57** | 1.90 | on average |
| 3 months | 6.69 (77 d) | 8.45 (78 d) | 8.44 (58 d) | 6.99 (77 d) | **7.64** | 1.75 | on average |
| 6 months | 5.85 (155 d) | 7.56 (136 d) | 6.41 (134 d) | 6.31 (154 d) | **6.53** | 1.71 | all 4 starts |
| 1 year | 5.62 (290 d) | 5.62 (290 d) | 5.62 (290 d) | 5.62 (290 d) | **5.62** | 0.00 | all 4 starts |

Persisted model on the full dev set (with CV tuning): 5.62 W. Cells show test MAE (days of data actually in the block).

**Crossover:** the trained model beats physics on average from **2 months** of history, and from every seasonal start from **6 months**.

## Finding

- With one week of history the model averages 9.88 W (range 7.47–11.78 W across start seasons) against 8.08 W for physics. Below the crossover, a new plant is better served by the physics model.
- The spread across start points is the seasonal-coverage effect: a short block from one season has never seen the temperatures of the others. It shrinks as the block covers more of the year.
- Practical rule for commissioning: use the physics model from day one, and switch to a site model once the history passes the crossover. The training guard warns below 90 days and refuses below 14 days.
- Caveat: one site, one year, one module. The curve shows how fast this model learns this plant; other plants and climates will differ in level, not in the qualitative shape.
