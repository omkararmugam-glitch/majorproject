# A7 covariate-measurability audit (closeout item 5a)

**Question.** Is the A7 decision a function of the query's covariates, the model's own prediction and the
calibration set only? It must never read the query's outcome, the query's residual, or anything derived from the
realised value.

**Result: it passes, on every path, including D1.** One consequence matters for what may be claimed and is stated
at the end: the audit is necessary for the intended argument, but it is not sufficient.

## Paths audited (commit `7f00a1d` plus the closeout working tree)

| # | Input to the A7 decision | Where | Reads the outcome? |
|---|---|---|---|
| 1 | ESS = (Σw)² / Σw² | `src/conformal_context.py`, `weighted_halfwidths`: `tot = w.sum(1)`, `ess = tot**2 / (w*w).sum(1)` | No. The weights are a function of the distances between the query context and the calibration contexts only; ESS never touches the scores. |
| 2 | RBF weights w = exp(−d² / 2h²) | same function | No. d² is computed from the standardised contexts `Zq`, `Zc`. |
| 3 | Query context: hour, day of year, position in the solar day | `context_frame(times, …)` | No. Task 1 uses the observation time; Task 2 uses the target time t+h, which is known when the forecast is issued. |
| 4 | Query context: clear-sky index | Task 1: `solar_features(times, gt=Gt)`, with Gt the measured **input** irradiance (`dev_prepare.py` l. 98, `final_test.py` Task 1, `interval_runtime.annotate`). Task 2: `csi_lag0` at the origin (`dev_prepare.py` l. 101, `final_test.py` l. 250) | No. Gt is a model input, not the target Pmax. The **realised** target-time CSI (`csi_real`, l. 104 / l. 249) feeds only the stratification tables, never the context or ESS. |
| 5 | Query context: predicted value | the point model's output | No: a function of the covariates. |
| 6 | Standardisation | `ContextConformal.fit`: mean and std of the **calibration** contexts | No. |
| 7 | **D1**: infinite half-width | `weighted_halfwidths`: `cum = cumsum(w) / (tot + 1)`; finite iff some `cum ≥ 1 − α` | No. Finiteness depends on the weights alone, i.e. on the condition Σw ≥ (1 − α)/α. The calibration scores choose **which** finite value is returned, never whether one exists. The query's residual is not an input. |
| 8 | Verdict order | `src/verify/interval.py`, `verify_world`: the ESS check, then the finiteness check, and only then the claimed value | No. A7 is decided before the claimed value or any realised value is looked at. |
| 9 | Evaluation scripts | `final_test.py`, `closeout_dev.py`, `closeout_lc.py`: `a7 = (ess < threshold) | ~isfinite(hw)`; the query residual `res` is used only afterwards, to score coverage | No. |

## The limit of the argument

Measurability establishes that A7 **does not peek at the outcome**. It does not, by itself, give a coverage guarantee
on the accepted set:

1. **A width-based abstention rule passes the same audit.** The context-aware half-width is also a function of the
   query context and the calibration residuals only (path 7 computes it). Covariate-measurability therefore does not
   separate A7 from a width rule. Any difference between them is empirical, not a consequence of measurability.
2. **Selecting on covariates is not enough for coverage given acceptance.** Abstaining on an event A(X_{n+1}) changes
   the distribution of the accepted query relative to a calibration set that was **not** filtered by the same event.
   Mondrian conformal obtains coverage within a group by calibrating within that group. A7's interval is calibrated
   on all calibration residuals, by weight, not on the A7-accepted ones. No finite-sample guarantee on the accepted
   set follows, for either rule.

So the sentence "abstention on a covariate-measurable validity criterion **preserves** conformal coverage on the
accepted set" would claim a property that has not been proven and does not follow from this audit. What can be
stated is the verified condition plus measured numbers: the A7 decision is measurable in the covariates and the
calibration set; here is the coverage measured on its accepted set, and on a width rule's at a matched count.
