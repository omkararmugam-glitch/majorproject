# Prediction v2: pre-registration

Branch `prediction-v2`, cut from `master` at `13d3559`. This file is committed before any experiment in this pass
runs; its commit hash and timestamp are the evidence. Nothing here changes the evaluated (Phase 7) system, which is
`master`. Every result produced on this branch is a **post-evaluation section, not part of the graded run**.

Seed: `42` (`CFG.RANDOM_SEED`) everywhere. One run per configuration. No best-of-n. A disappointing result is
reported, never re-run with other settings. Library versions at registration: scikit-learn 1.5.2, pvlib 0.16.1,
numpy 2.4.6, pandas 2.2.3, scipy 1.17.1.

## 0. What is already known (disclosure)

This pre-registration is not blind on every point, and says where it is not.

- **The test days are not fresh.** They are the 51 held-out whole days (`splits.holdout_days`, 15 % per month, seed
  42) that Part A already used to *report* every model and feature set. They were never used to *select* anything.
  On this branch they are touched exactly once (section 9), by one script guarded by a sentinel file. "Touched once"
  means once on this branch, not "never seen".
- **The physics feature block was already tested in Part A** on the same data, folds and test days. Inner-fold MAE
  (day-blocked 10-fold): `env` 5.454 W vs `env_solar` 4.726 W (Δ 0.73 W); `env_time` 4.614 W vs `env_time_solar`
  4.571 W (Δ 0.04 W, well under one standard error). The deployed timed model stayed `env_time`. Track D is therefore
  a **disclosed confirmatory re-test** with two features Part A never tried added. The prior result predicts that
  the block will not clear the decision rule on the `env_time` base. If it fails, that is reported.
- **Smart persistence is already in the reference pool** (`clearsky_index_persistence`), and the reported forecast
  skill is already measured against the best simple baseline. CP (section 3) is the new reference.
- **The data cover hours 06–18 unevenly.** Trainable rows per hour across the year: 06 → 36, 07 → 908, 08–16 →
  1,622–1,887, 17 → 858, 18 → 32. Cells for 06 and 18 are expected to be under-populated (section 5 rule).
- **The site measures plane-of-array irradiance (Gt), not GHI.** Where the brief says "measured GHI / clear-sky GHI",
  this pass uses Gt / clear-sky POA. Where it says "POA from transposition", it uses the transposed **clear-sky** POA:
  measured Gt needs no transposition.

## 1. Tasks and their names

| | Task 1 | Task 2 |
|---|---|---|
| Name | **PV performance model** | **PV power forecast** |
| Code names (unchanged, so stored models still load) | `conditional_*` | `forecast_h*` |
| Maps | measured Gt, temperatures, wind (+ time) → Pmax at the same instant | history up to t (+ geometry at t+h) → Pmax(t+h), h ∈ {10, 30, 60} min |
| Reference | the calibrated physical model chain (PVWatts/pvlib, Faiman cell temperature, `artifacts/results/physics_validation.json`) | CP (section 3); persistence, smart persistence and climatology also reported |
| Primary metric | MAE (W) on held-out days | skill S = 1 − MAE_model / MAE_CP |
| Feature set under test | `env_time` (deployed timed model), plus the physics block (section 6) | `lags_solar` (deployed for every horizon) |

No table mixes the two tasks. Persistence is never reported as a Task 1 reference.

## 2. Model selection rule

- **Families:** ridge, random forest (`DeterministicRandomForest`), gradient boosting (scikit-learn
  `GradientBoostingRegressor`, the only boosting library), and the existing best model. The existing best is
  gradient boosting for Task 1 (already in the set), linear regression for Task 2 at h = 10 and h = 30, and random
  forest at h = 60 (already in the set). Nothing else: no xgboost, lightgbm, MLP, transformer or foundation model.
- **Grids:** exactly those in `src.models.model_registry` at `13d3559` (ridge α ∈ {0.1, 1, 10, 100}; RF
  `max_depth` ∈ {None, 14} × `min_samples_leaf` ∈ {2, 8}, 200 trees; GB `max_depth` ∈ {3, 5}, 300 trees, learning
  rate 0.05, subsample 0.8; linear: none).
- **Folds:** the existing inner folds of the training (dev) period: Task 1 day-blocked 10-fold, Task 2
  month-blocked expanding window (`splits.cv_folds`).
- **Rule:** lowest mean inner-fold MAE. SE = sample standard deviation of the fold MAEs (ddof = 1) / √K. Any model
  whose mean is within one SE of the best mean loses to a simpler one. Simplicity order: linear < ridge < random
  forest < gradient boosting. The simplest model within one SE of the best is selected.
- **Reuse:** the fold MAEs of these families on `env_time` and `lags_solar` were computed in Part A on identical
  folds, grids and seeds. They are reused, not recomputed. The selected model's fold MAEs are reproduced once as a
  determinism check (tolerance 1e-6 W). A mismatch is reported, and the reproduced numbers are used.
- If Track D keeps the physics block, selection is re-run on the augmented Task 1 feature set with the same rule.

## 3. Track A: the CP reference (Task 2)

- `CP(t) = w · SP(t) + (1 − w) · CLIM(t)`. SP = `ClearSkyIndexPersistence`, with the envelope quantile Part A's CV
  chose for that horizon. CLIM = `ClimatologyBaseline`.
- `w` is one scalar **per horizon**: never per hour or per season. It is fitted on the training (dev) period only,
  on the out-of-fold baseline predictions of the existing expanding-window folds. Grid 0.00–1.00 in steps of 0.01;
  the w with the lowest MAE wins; ties go to the smaller w. On the test day, SP and CLIM are fitted on all dev rows
  (as in Part A) and combined with that w.
- Reported: one table, per horizon, with skill against persistence, smart persistence, climatology and CP, on CV
  and on test, and the fitted w. The caption states that CP is the reference recommended by arXiv 2208.10536, and
  that skill against smart persistence alone runs 9–27 points higher there.
- Known bias, stated in advance: the CV skill against CP uses a w fitted on all dev out-of-fold rows, so CP is
  slightly favoured in CV. That makes the CV skill conservative. The test number has no such bias.

## 4. Track B: naming

Labels, docstrings, artifact headings, UI text and the report use the section 1 names. Identifiers that would break
stored models or saved traces (`conditional_env_time`, `forecast_h30_solar`, …) are not renamed. Nothing is
recomputed.

## 5. Track C: conditional coverage audit

- **Models audited:** the selected Task 1 model and the three selected Task 2 models, each with its **existing**
  interval: split conformal on out-of-fold |residual|, Mondrian by Gt regime, α = 0.10 (nominal 90 %).
- **Strata** (Task 2 uses the target time t+h):
  - hour of day: each integer local-standard-time hour 06–18 separately;
  - clear-sky index CSI = Gt / clear-sky POA, realised at the target time: overcast < 0.40 ≤ partly cloudy < 0.80 ≤ clear;
  - season (IMD): winter Jan–Feb, pre-monsoon Mar–May, monsoon Jun–Sep, post-monsoon Oct–Dec;
  - predicted magnitude: deciles of the prediction, with edges fixed from the dev out-of-fold predictions.
- **Reporting rule:** a cell is scored only if it holds at least **100 evaluation points**. Below that it is shown
  as "insufficient (n = …)" with no coverage figure. Each cell also states how many calibration residuals lie in
  that stratum. Marginal PICP and mean width are reported beside the stratified table. One figure, for hours: the
  nominal level as a horizontal line, measured PICP per hour, and n per hour, with insufficient hours marked rather
  than plotted as a value.
- **Evaluation surface:** the **test** days, in the single final run (section 9). A separate **dev calibration
  surface** exists: the same strata on dev, where for each inner fold k the residuals of all other folds calibrate
  and fold k is evaluated. It is used for tuning Track E and for the Track F confidence component. It is labelled
  as a calibration surface, never as a result.

## 6. Track D: physics feature block (Task 1)

- **Base:** `env_time` (10 features). **Block** (all computed with pvlib from timestamp, inferred site and measured
  inputs; none uses the target):
  1. Ineichen clear-sky GHI (`clearsky_ghi`)
  2. clear-sky index, Gt / clear-sky POA (`clearsky_index`)
  3. solar position: elevation, azimuth, zenith (one unit; elevation and zenith are exactly redundant)
  4. relative air mass (`airmass`)
  5. extraterrestrial irradiance (`extra_radiation`): **new, not in Part A**
  6. transposed clear-sky POA, fitted site geometry (`clearsky_poa`)
  7. Faiman cell temperature from Gt, ambient temperature and wind, pvlib default u0 = 25, u1 = 6.84
     (`faiman_cell_temp`): **new, not in Part A**
- **Ablation:** base; base + whole block; base + block minus each of the 7 units (leave-one-out). Model family and
  hyperparameters are fixed to the base's selection (gradient boosting, `max_depth` = 3), with no re-gridding per
  configuration. Same 10 folds, seed 42.
- **Decision rule:** paired fold differences dₖ = MAE_base,k − MAE_block,k. The block **stays only if
  mean(d) > SE(d) = sd(d, ddof = 1) / √10**. Otherwise it is dropped, and the negative result is reported, cited
  against arXiv 2610.38976. The unpaired comparison is shown but is not decisive. Leave-one-out rows are
  descriptive; they cannot rescue a failed block.
- **Leakage:** `src.leakage.detect_leakage` (all four rules) is run over the augmented matrix with Pmax as target,
  and `features.assert_no_leakage` over its columns. Both outcomes are reported.

## 7. Track E: context-aware conformal

- **Wrapper only.** The point models are not retrained or modified.
- **Context** (Task 2 uses the target time, except CSI): sin/cos of fractional hour; sin/cos of day of year;
  position within the solar day, (t − sunrise) / (sunset − sunrise) clipped to [0, 1], with sunrise and sunset from
  pvlib at the inferred site; CSI (Task 1: measured Gt / clear-sky POA at t; Task 2: `csi_lag0` at the origin, the
  value known when the forecast is made); and the predicted value. Seven dimensions.
- **Standardisation:** scikit-learn `StandardScaler`, fitted on the dev calibration contexts (training statistics
  only), applied to queries. Distance: Euclidean in standardised units.
- **Score and quantile:** |y − ŷ|, as now. Weighted split conformal with the query's own mass at +∞ (weight 1).
  Half-width = the weighted (1 − α) quantile, α = 0.10.
- **Two weighting schemes, no more:** KNN (weight 1 for the k nearest calibration points, else 0),
  k ∈ {50, 100, 200, 400, 800}; RBF, w = exp(−d² / 2h²), h ∈ {0.25, 0.5, 1.0, 2.0}.
- **Tuning (training period only):** on the dev calibration surface (section 5), the objective is the mean over
  hour cells (n ≥ 100) of |PICP_h − 0.90|; ties within 0.001 go to the smaller mean width. The scheme and parameter
  with the lowest objective is the context-aware candidate for that model. The test stratification is never used
  for tuning.
- **Acceptance (per model, on test):** the candidate stays only if its worst-hour deviation, max over hours with
  n ≥ 100 of |PICP_h − 0.90|, is smaller than split conformal's over the same hours, **and** its marginal PICP is
  ≥ 0.88. Marginal coverage alone never decides.
- **Known property:** under KNN every query has ESS = k ≥ 50, so ESS carries no information. A7 (section 8)
  therefore always uses the **RBF** weights at the RBF bandwidth selected on dev, whichever scheme supplies the
  interval.

## 8. Track F: interval-grounded numerical verification

- **Scope (decided 2026-11-25):** only **world claims**, numerical claims about the physical quantity ("the module
  will produce 170 W at 12:00"), are verified against the interval. **Restatements of the model's output** ("the
  model predicts 162.0 W") keep the existing exact-match path unchanged, which preserves the "quoted, never computed"
  rule. Routing is deterministic: a claim citing MODEL evidence is a restatement if its text names the model or its
  act (`model`, `predict…`, `estimat…`, `forecast…`); otherwise it is a world claim. Non-model claims (documents,
  dataset statistics) never route here.
- **Verdicts at level 1 − α = 0.90** (the level is recorded in every verdict):
  - `A7_NO_VALID_INTERVAL` (abstain) if ESS = (Σwᵢ)² / Σwᵢ² < (1 − α)/α = 9, computed with the RBF weights of
    section 7. ESS and the threshold go into the trace.
  - **VERIFIED** if the claimed value lies inside the interval in force for that model: context-aware if Track E
    kept it, split conformal otherwise. The interval is never widened.
  - **REFUTED** if it lies outside.
  - A query with no timestamp (environment-only model) has no context, so ESS cannot be computed. It uses the split
    interval, A7 is not evaluated, and the trace says "context unavailable".
- `A1_OUT_OF_DISTRIBUTION` is kept for hard physical-domain violations. A7 is added to the reason-code table, the UI
  and `/limitations`.
- The new verifier is built **alongside** the existing one; both stay runnable.
- **Claim set (synthetic, deterministic, zero LLM calls).** For every test row of each selected model (in the
  section 9 run), with P_rated = 205 W:
  - **TRUE world claim:** the realised Pmax, rounded to 0.1 W;
  - **FALSE world claims:** realised Pmax ± 0.10·P_rated (20.5 W) and ± 0.25·P_rated (51.25 W), sign alternating
    by row order;
  - **unlabelled world claim:** the point prediction stated as a fact (acceptance rate reported, no truth label);
  - **restatements:** the exact model output (TRUE) and the output ± 0.10·P_rated (FALSE), routed to exact match
    in both verifiers.

  Both verifiers score every claim. The existing one goes through the real `src.verify.verify.verify_claim` with
  evidence built by `src.evidence.from_prediction`. Reported: true claims accepted, false claims rejected, A7
  abstentions, per verifier and model.
- **Default rule:** the interval verifier becomes the default for world claims only if it accepts at least as many
  true world claims as the existing verifier. False-claim acceptance is reported either way under "what got worse".
- **Confidence:** `prediction_reliability` is replaced by the measured conditional coverage of the interval in the
  query's cell of the **dev calibration surface** (not the test table, so the test days never feed back into the
  system). The cell is the hour if a timestamp is given, else the Gt regime; a cell with fewer than 100 points makes
  the component not applicable, with the reason stated. Every other component is unchanged. The old value is kept
  in the trace as `prediction_reliability_old`. Before/after decomposition: recomputed, with no LLM call, on the
  saved Phase 7 dev traces that contain MODEL evidence (read-only).

## 9. Order of work and the single test touch

1. Commit this file. 2. Track D on dev. 3. Selection (section 2). 4. Out-of-fold residuals of the selected models,
the dev calibration surface, CP's w, Track E tuning. 5. **Lock commit**: `artifacts/prediction_v2/selection.json`
fixes every model, feature set, w, scheme and parameter. 6. **Single test run**,
`scripts/prediction_v2/final_test.py`: it refuses to run if `artifacts/prediction_v2/FINAL_TEST_TOUCHED.json`
exists, writes that sentinel first, and produces every test number in this pass (Tasks 1 and 2, Track C before and
after, Track E acceptance, Track F claim scoring). 7. Track F integration, A7, confidence, UI, `/limitations`.
8. `REPORT.md`.

## 10. Not done

No neural architecture, no physics-informed loss, no second site or dataset, no feature search beyond section 6,
no per-hour or per-season w, no tuning on the test stratification, and no re-run of a disappointing configuration.

---

# Addendum (closeout): pre-registered 2026-11-26, before the α sweep, the accepted-set measurement or the learning-curve A7 run

## C0. Where these analyses run, and why not on the evaluation period

The single run at `c428e0c` stored **aggregates only** (`final_test.json`: claim counts and coverage tables), not per-row
predictions, residuals, ESS or A7 decisions. An α sweep "against the stored claims", or accepted-set coverage "from the
stored A7 decisions", on the reused evaluation period would need its predictions recomputed: a new read. It is not
done. Choosing a shipped α on the evaluation period would also be selection on it. Items C1–C3 therefore run on the
**dev calibration surface** (section 5: each inner fold calibrated on the other folds' out-of-fold residuals) and on
**dev-only learning-curve blocks**. Zero evaluation-period rows are read.

## C1. α sweep (closeout item 4)

- Grid, fixed: α ∈ {0.30, 0.20, 0.10, 0.05, 0.01}. No additions.
- Models, each reported separately: PV performance model; PV power forecast h = 10, 30, 60 min (the selected models).
- Interval at each α: the model's selected context-aware scheme and parameter (`selection.json`, fixed), recomputed at
  that α. A7 at each α: RBF ESS (selected RBF bandwidth) < (1 − α)/α, or an infinite interval (D1).
- Claims, one set per validated dev row: TRUE = realised Pmax rounded to 0.1 W; FALSE = realised ± 0.10·P_rated and
  ± 0.25·P_rated (P_rated = 205 W), sign alternating by row order.
- Metric pair: true-claim NOT_REFUTED rate against false-claim NOT_REFUTED rate, each over all claims of its class (an
  A7 claim is not NOT_REFUTED). Also per cell: A7 rate, mean finite half-width, n claims, and, for accepted false
  claims, the mean |claim − realised| and the mean |claim − prediction|.
- **Shipped-α rule:** the verifier α ships on the only path that has calibration residuals, the timed what-if path
  (PV performance model). Shipped α = the **smallest** α in the grid whose false (± 0.10·P_rated) NOT_REFUTED rate
  for the PV performance model on the dev surface is **≤ 0.10**. If none qualifies, α = 0.30. Whatever it returns is
  shipped. For each forecaster the α the same rule would return is reported, not shipped (the forecast tool has no
  interval verifier, D3). Untimed queries keep α = 0.10, because no residuals exist to recompute their split interval.
  Every verdict records its level.

## C2. Accepted-set coverage (closeout item 5), at α = 0.10

- Gate: the covariate-measurability audit of A7, including D1 (closeout item 5a), done before any measurement.
- Sets: (a) the dev calibration surface of each model; (b) the learning-curve blocks of C3.
- Reported: PICP on the A7-accepted set against 0.90, the gap as a signed number, and stratification by hour and by
  clear-sky-index bin (the section 5 floor: cells < 100 points reported as insufficient). Also the abstained set's size
  and how it differs (mean hour, CSI, prediction, month, against the accepted set).
- Comparator: width-based abstention at a matched count. In the same set, abstain on the m widest intervals (ties by
  row order), m = the number A7 abstained on. Same report.

## C3. A7 by learning-curve volume (closeout item 6), dev only

- Model and blocks as Part A's learning curve (`src/learning_curve.py`): gradient boosting with the persisted
  `conditional_env_time` hyperparameters; contiguous dev-day blocks of {7, 14, 30, 61, 91, 182} days from the starts
  {1 Jan, 1 Apr, 1 Jul, 1 Oct}. The 365-day block is omitted: it covers every dev day and leaves no query.
- Calibration: out-of-fold residuals inside the block (day-blocked K-fold within the block, K = min(5, days with
  data)). Point model for queries: fitted on the whole block. Queries: every dev row outside the block. No evaluation
  row is read.
- Context and rule: section 7 context, standardised on the block's calibration contexts; interval = KNN with
  k = min(200, n_calibration); A7 = RBF (h = 0.5, the performance model's selected A7 bandwidth) ESS < 9, or an
  infinite interval; α = 0.10.
- Reported per volume (mean and range over starts): A7 firing rate, the ESS distribution (quartiles) against 9, and
  accepted-set coverage per C2, with the width comparator.
- **A7 crossover:** the smallest volume whose mean A7 firing rate is below 5 %. It is compared with Part A's accuracy
  crossover (`learning_curve.json`, `crossover_mean_days`; measured on the evaluation period in Part A, an existing
  artifact). The two are reported as measured on their own surfaces, never merged.

---

# Addendum (live sites): the GTI experiment, pre-registered 2026-11-26 before any Open-Meteo request on this branch

## G1. Question

How accurate is Open-Meteo's `global_tilted_irradiance` (fixed 20 % albedo, isotropic sky, computed by the provider)
against our own pvlib transposition of Open-Meteo GHI, when both are scored against **measured plane-of-array
irradiance** (Gt) at `hit_2010`, whose tilt (33°) and azimuth (180°, pvlib convention) were fitted from the data?

## G2. Data and alignment

- Reference: measured Gt in the cleaned 2010 record. The record holds only rows with Gt ≥ 100 W/m² (minimum exactly
  100), so **every comparison is conditional on measured Gt ≥ 100**: low-light and night hours are absent from the
  reference by construction. No row is excluded on its quality flag (the flags concern power, not irradiance).
- Weather: **Tier 2 reanalysis only** (Open-Meteo Historical Weather API, `models=era5`, the same model as Part A's
  Tier 2), so the comparison isolates the transposition, not forecast error.
- Averaging: the **`_instant`** variables (`shortwave_radiation_instant`, `direct_normal_irradiance_instant`,
  `diffuse_radiation_instant`, `global_tilted_irradiance_instant`), requested explicitly. They are values at the UTC
  timestamp. At UTC+5:30 a UTC whole hour falls at local :30, so each instant row is matched to the measured row at
  exactly that local :30 timestamp (3,108 rows, 341 days). No interpolation. If the API refuses the instant variables
  for this model, that is reported and the experiment is **not** silently run on hour-mean values.
- GTI request geometry: `tilt=33`, `azimuth=0` (Open-Meteo convention, = 180° in pvlib), through the single
  conversion function, which is unit-tested before the request.

## G3. The five rows

1. measured Gt (the reference; MAE 0, listed for counts and mean);
2. Open-Meteo GTI, direct;
3. Open-Meteo GHI/DNI/DHI transposed with pvlib, **isotropic** sky;
4. the same, **Hay–Davies**;
5. the same, **Perez** (pvlib default coefficient set, `allsitescomposite1990`).

pvlib rows use albedo 0.20 (the value Open-Meteo assumes, so the sky model is the only difference), the fitted
geometry, sun position at the UTC instant, `dni_extra` from pvlib, and relative air mass (Kasten–Young) for Perez.
No other sky model is run.

## G4. Metrics

Primary: MAE in W/m² over all matched rows. Secondary: mean bias (modelled − measured), and MAE stratified by
clear-sky-index bin (measured Gt / clear-sky POA: < 0.40 overcast, < 0.80 partly cloudy, ≥ 0.80 clear) and by local
hour. A cell with fewer than 100 rows is reported as insufficient, not scored.

## G5. Decision rule for live mode (fixed now)

Live mode transposes with the path of **lowest overall MAE** among rows 2–5. If GTI (row 2) is within **2.0 W/m²**
of that lowest MAE, GTI is used, because it needs no client-side transposition and no DNI/DHI split. The answer is
accepted as it stands. One run; a disappointing result is reported, not re-run.

## G6. Not claimed

The result holds for one site, one module plane, one reanalysis model and Gt ≥ 100 W/m². It says nothing about
Tier 3 (forecast) or satellite irradiance: neither reaches 2010.
