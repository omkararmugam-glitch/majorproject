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
