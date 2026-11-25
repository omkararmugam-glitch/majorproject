# Deviations from the pre-registration

Each entry was found during implementation and is committed **before** the single test run
(`FINAL_TEST_TOUCHED.json`). None was chosen after seeing a result it affects.

## D1. An infinite interval is also treated as A7 (section 8)

**Found:** while unit-checking `src/conformal_context.py` on synthetic data, before any dev or test result
existed.

**Problem:** the pre-registered A7 trigger is ESS = (Σw)² / Σw² < (1 − α)/α. With the query's own mass at +∞, the
weighted quantile is finite only if Σw / (Σw + 1) ≥ 1 − α, i.e. Σw ≥ (1 − α)/α = 9. Every weight is at most 1, so
Σw² ≤ Σw and ESS ≥ Σw. Therefore ESS ≥ 9 does **not** imply Σw ≥ 9: a query can pass the ESS rule and still have
an infinite half-width (observed on synthetic data with RBF h = 1.0: 25 of 300 queries). Under the pre-registered
rule such a query would mark every claimed value VERIFIED, because every value lies inside (−∞, ∞).

**Change:** a world claim whose interval in force has an infinite half-width also abstains with
`A7_NO_VALID_INTERVAL`. The trace records which condition fired (`ess_below_threshold` or
`calibration_mass_below_threshold`). The ESS rule itself is unchanged, and both quantities are reported.
This can only add abstentions, never verdicts.

---

The entries below were made **after** the single test run. None of them changes a test number. They concern
integration (step 7) only.

## D2. Untimed queries read the performance model's Gt-regime coverage (section 8, confidence)

The pre-registration says the confidence cell is "the hour if a timestamp is given, else the Gt regime" of the dev
calibration surface. That surface exists only for the selected timed PV performance model. Queries without a
timestamp are answered by the environment-only model (`conditional_env`), for which no out-of-fold residuals were
computed in this pass. Those queries read the **split** interval's Gt-regime cell of the performance model's
surface. That cell is about 0.90 by construction (the split interval is Mondrian by Gt regime), so for untimed
queries the new component is close to constant. This is reported as a weakness, not hidden.

## D3. Only the agent's what-if path uses the selected model

`predict_conditional` with a timestamp at the default site uses `conditional_env_time_physics`, the selected
model saved by `scripts/prediction_v2/save_branch_model.py`. Day-ahead and the API keep the deployed
`conditional_env_time`, because its Tier 2 (reanalysis) error was measured and the new model's was not. The forecast
tool keeps its deployed models and the split interval. The context-aware interval and A7 apply to the performance
model only.
