# Benchmark summary (Phase 3)

90 questions; test split 18 (held back).

| Type | Name | Total | Dev | Test |
|---:|---|---:|---:|---:|
| 1 | Direct factual | 15 | 12 | 3 |
| 2 | Multi-document | 12 | 9 | 3 |
| 3 | Prediction | 12 | 9 | 3 |
| 4 | Prediction + explanation | 15 | 12 | 3 |
| 5 | Analytical (dataset) | 12 | 10 | 2 |
| 6 | Unanswerable | 12 | 10 | 2 |
| 7 | False premise | 12 | 10 | 2 |

## Metric definitions

**Numerical fidelity** (Types 3, 4, 5). Numerical fidelity measures whether the pipeline reports the prediction model's (or data query's) output without corrupting, rounding, converting or inventing it. It is NOT predictive accuracy: a fidelity of 100 % means the system faithfully relays what the model computed, not that the model predicts perfectly. Predictive accuracy is Part A's held-out test error, reported separately (see predictive_accuracy).

**Predictive accuracy** (Part A, reported separately — cross-reference to numerical fidelity): held-out test MAE 4.68 W for `conditional_env_time` (gradient_boosting, used with a timestamp) and 5.62 W for `conditional_env` (gradient_boosting, used without one). Never report one as the other.