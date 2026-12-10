# Automatic ingestion: diverse solar plant datasets, end to end (documented limits: docs/ANY_DATASET.md)

Branch `automatic-ingestion`. Base: `ui-fix` at `b95aaba`, not bare `prediction-v2`. `ui-fix` sits 15 commits on top of the
`prediction-v2` closeout (`22579ab`, an ancestor) and already carries four pieces this work needs: the per-site namespace,
the SHA-256 move, the contamination test (failed first) and the upload chain. Branching from bare `prediction-v2` would
have thrown those away. `master` is untouched.

Every number below was produced by the code on this branch. Traces are in `artifacts/automatic/runs/`. Re-run with
`python scripts/automatic/run_test_datasets.py`, `python scripts/automatic/audit.py` and
`python scripts/automatic/chrome_counts.py`.

---

## 1. Audit: every number is PHYSICS, FITTED or CONFIG

| kind | where it lives now |
|---|---|
| PHYSICS | `src/physics.py`: BSRN limit tables (page-cited), −4 / −2 W/m² lower bounds, POA allowance, STC, PR_MAX 1.3 / PR_MIN 0.05, PR-median band, temperature-coefficient band, temperature and wind records, °C/°F/K bands. Each constant has a justification comment. |
| CONFIG | `src/config.py`, one block, "automatic ingestion": sentinel IQR multiplier, mixed-scale row minimum, STC fit quantile and row minimum, capacity quantile, bootstrap count and CI, envelope grids and tolerance, enhancement quantile, midday fraction, inversion window, ASSESS rule-share and near-zero thresholds, Faiman u0/u1, leakage copy share. Also `src/units.py`: `ROBUST_Q`, `ROBUST_MIN_N`. |
| FITTED | `artifacts/sites/<site_id>/fitted_parameters.json`, each entry `{value, derived_from, method, n_rows, ci, derived_at, kind, rung}` (`src/fitted.py`). There is no default store; `get()` on an absent parameter raises `MissingFitted`. |

Grep counts, base `b95aaba` → working tree (`artifacts/automatic/audit_hits.json` lists every hit with file and line):

| pattern | before | after |
|---|---|---|
| literals `0.430 0.0043 4.66 8.08 18581 341 1087 0.96 0.88 0.79 hit_2010 HIT` | 43 | 47 |
| irradiance compared with a bare 100 | 17 | 17 |
| hour compared with 6 / 18 | 3 | 3 |
| 15 / 0.15 as a flag-rate ceiling | 1 | 1 |
| 90 / 3 as a day or month count | 1 | 1 |
| reads of a CFG field that held one site's fitted value | 148 | 63 |

Classification of the hits that remain:

- **Literals (47).** Provenance text that names a site where it is about that site: docstrings of the live-sites
  replay surface, the reviewed mapping file `configs/hit_2010_mapping.json`, the frozen raw-file path, and the frozen
  site's namespace paths. These are not values used elsewhere. Five lines are new and deliberate: the API example
  bodies now name `"site_id": "hit_2010"` because a request must name its site, and `BENCHMARK_SITE_ID = "hit_2010"`
  in `src/agents/systems.py` states that the benchmark's questions were written about that record.
  `VALIDATED_PHYSICS_MAE_W = 8.08` and `TIER2_DEGRADATION = 4.6` were FITTED values quoted for other sites; both are
  deleted. The 341 in `src/cleaning/rules.py` is the provenance of the frozen v1 clear-sky tolerance. That tolerance is
  FITTED to its site and now lives in its store.
- **Irradiance vs 100 (17).** All 17 are comments and docstrings describing the frozen record's pre-filter, plus the enum
  string `gt_below_100`. That enum is a persisted value in the frozen evaluation's traces, so renaming it would break
  them. No code compares irradiance with a bare 100: the domain test reads each model's derived
  `validity_domain.irradiance.min`.
- **06–18 daylight (3).** Comments only. The daylight window is a ladder: solar geometry → this dataset's irradiance
  distribution (pvanalytics) → non-zero power. Midday and after-sunrise hours for the inversion rule are derived from
  it (`ladders._window`).
- **0.15 flag-rate (1).** `ABORT_FLAGGED_FRACTION` runs only inside the frozen v1 rule set (`flag_rate_policy: "abort"`).
  Uploads use `"assess"`: no abort, and ASSESS diagnoses instead.
- **90 days (1).** `WARN_TRAIN_DAYS`, CONFIG. The warning no longer quotes the 2010 learning curve.
- **Single-site CFG reads (63).** Removed from cleaning, intake, the registry, model save/load, the performance-model
  API, the question-answering tools, DATA queries, evidence, the upload chain and site training. The 63 left are in
  the frozen evaluation path (`run_pipeline`, `tier2`, `extension_report`, `run_checkpoint`) and the live-sites
  replay surface. See section 13.

Particular items from the prompt:

- **`Gt >= 100`:** no copy survives in code. Upload bounds are PHYSICS plus per-timestamp `Sa`.
- **Clear-sky tolerance:** FITTED. For the frozen site it is stored in its store (from `rules_v1.json`). For uploads it
  is re-derived per dataset (`ladders.enhancement_tolerance`, 99.9 % quantile of G / clear-sky POA). It drives a
  *suspect* check, not a quarantine.
- **Five-electrical-columns-null rule:** generalised. `intake.co_null_groups` discovers any set of ≥ 2 columns with an
  identical missing pattern in this file and reports it. When the target is in the set, the rows are quarantined as
  `null_target`.

`tests/test_no_default_site.py::test_new_modules_never_read_a_single_site_constant` fails if any new module
(`src/ingestion/*`, `qc`, `physics`, `fitted`, `context`, `site_data`) reads one of those CFG fields.

## 2. Cross-dataset isolation

`tests/test_no_default_site.py::test_fitted_parameters_cannot_cross_datasets` **passes**:

- It fits site A (SYNTHETIC: −33.9°, 15 min, 4.8 kW, γ −0.38 %/°C) and site B (SYNTHETIC: 45.2°, 60 min, 1.3 kW,
  γ −0.29 %/°C).
- No fitted value is shared between them.
- With A's directory deleted, B's store loads, `context.for_site("iso_b")` builds, and B's capacity is still its own
  (1,247 W, matching 1,300 × 0.96 derate).

Related tests, all passing:

- `clean()` without limits raises ("no default dataset").
- `registry.site_dir(None)` raises `NoSite`.
- `run_tool` and `data_query.run` without an ActiveContext raise `NoActiveContext`.
- A site registered with no location gets no borrowed location or UTC offset.

## 3. Standards-based checks

Source for the limits: C. N. Long and E. G. Dutton, *BSRN Global Network recommended QC tests, V2.0*
(https://bsrn.awi.de/fileadmin/user_upload/bsrn.awi.de/Publications/BSRN_recommended_QC_tests_V2.pdf). I read the PDF
itself; the transcription with page numbers is in `src/physics.py`, and
`tests/test_physics_standards.py::test_library_tables_equal_the_primary_source` asserts pvanalytics' tables equal it.

| check | basis | implementation | action |
|---|---|---|---|
| GHI / DHI / DNI physically possible | Long & Dutton p.1 | **pvanalytics** `check_*_limits_qcrad` | quarantine |
| GHI / DHI / DNI extremely rare | Long & Dutton p.2 | **pvanalytics** | suspect |
| lower bound −4 W/m² (all kinds) | Long & Dutton p.1 | ours | quarantine below; clamp −4..0 to 0 (the one permitted clip) |
| closure GHI / (DHI + DNI cos z) | Long & Dutton p.3 | **pvanalytics** `check_irradiance_consistency_qcrad` | quarantine |
| diffuse ratio DHI / GHI | Long & Dutton p.3 | **pvanalytics** | quarantine |
| POA ≤ Sa + 100 W/m² (loose; no location needed) | `src/physics.py` (BSRN has no POA limit) | ours | quarantine |
| POA ≤ clear-sky POA × fitted tolerance | tolerance FITTED per dataset | **pvanalytics** `clearsky_limits` | suspect |
| air temperature limits | world records (`src/physics.py`) | **pvanalytics** `temperature_limits` | quarantine |
| wind limits | world-record gust | **pvanalytics** `wind_limits` | quarantine |
| module temperature limits | `src/physics.py` | **pvanalytics** `check_limits` | quarantine |
| module temperature tracks irradiance | correlation | **pvanalytics** `module_temperature_check` | report |
| stale values per channel | | **pvanalytics** `stale_values_diff` | suspect |
| inverter clipping | | **pvanalytics** `clipping.levels` (sunlit rows only) | suspect |
| data shifts in daily output | | **pvanalytics** `detect_data_shifts` (ruptures) | report |
| row performance ratio above 1.3 | `src/physics.py` | ours | quarantine |
| power below 0 | max-power-point power is non-negative | ours | quarantine |
| multi-channel stuck sensor, temperature-conditioned ratio (MAD), midday inversion | | ours (`src/cleaning/record.py`, now fed this dataset's sampling interval and daylight hours) | quarantine |

pvanalytics' defaults for temperature (−35..50 °C) and wind (0..50 m/s) are themselves fixed choices, so they are
never used: the PHYSICS limits are passed explicitly.

**DNI exponent, verified 2026-11-27 against the primary source, page 2.** The direct normal extremely-rare limit is
`Sa × 0.95 × μ0^0.2 + 10`, and the 0.2 is correct. The same page gives the direct horizontal form
`Sa × 0.95 × μ0^1.2 + 10`. Since DNI = direct horizontal / μ0, `μ0^1.2 / μ0 = μ0^0.2`: it is the 1.2 of every other
term, divided by μ0 once. `test_dni_extremely_rare_exponent_is_0_2_and_is_the_direct_horizontal_1_2_over_mu0` checks
the identity.

**No fixed irradiance ceiling anywhere in cleaning.** The frozen site's rule set no longer has the 1,500 W/m² bound.
It uses the per-timestamp bound instead, which flags the same 0 of 18,581 rows (min headroom 326 W/m²), so its output
is unchanged (section 12). The inference-time hard-OOD test in `predict.py` still reads each model's derived domain.

Every check carries a state: **ran**, **not applicable**, **could not run** or **suppressed**. A check that could not run
has `n_evaluated = 0` and is never counted as passed.

## 4. IEC 61724-1

**Not obtained.** The standard is paywalled and has to come through the university library, which I cannot reach from
here. Following the instruction not to implement from a summary:

- **Implemented, labelled unverified:** `qc.performance_ratio` computes PR = Σ P / (P0 · Σ G / G_STC) and the
  temperature-corrected form dividing each rated term by (1 + γ (T_mod − 25 °C)). The form follows the public NREL
  description of clause 10.3 (Dierauf et al., NREL/TP-5200-57991, 2013). Every result carries
  `iec_text_verified: false`. PR is the IEC in-plane quantity only when the irradiance column is POA. For GHI the
  trace says so.
- **Not implemented:** the monitoring-class assignment (Tables 1 and 3), sampling-interval conformance (6.1 / Table 2),
  and the clause 8.2 / 11 filtering rules. The trace records the measurements a dataset has (in-plane / horizontal
  irradiance, module and ambient temperature, wind, recording interval), with `class: null` and
  `class_note: "IEC 61724-1 Tables 1 and 3 not obtained: class not assigned"`.

To finish: obtain the PDF, transcribe Tables 1 to 3 into `src/physics.py` with clause references, and fill
`graph.monitoring_measurements`.

## 5. The ingestion graph

`src/ingestion/graph.py`, LangGraph:

```
INSPECT → PLAN → EXECUTE → ASSESS ─(adapt)→ ADAPT → EXECUTE        (one retry: CFG.GRAPH_MAX_RETRIES = 1)
                              └──(report)→ REPORT → END
```

- **INSPECT:** intake phase 1 (sentinels and text before any statistic), mapping detection (the pre-filled default;
  an ambiguity takes the plane-of-array column, by rule), leakage, intake phase 2 (structure, units, physics bounds,
  co-null groups), sampling interval, irradiance kinds.
- **PLAN:** location and irradiance-type ladders, daylight ladder, the two volume refusals, capacity and γ ladders,
  enhancement tolerance, and which checks are runnable.
- **EXECUTE:** the `src/qc` checks, then the **one** cleaner (`src/cleaning/record.clean`) with this dataset's limits
  and the quarantining checks as `extra_flags`, then the PR summary.
- **ASSESS:** the only conditional edge (`test_six_nodes_one_conditional_edge_at_assess`).
- **ADAPT:** applies the diagnosed correction once.
- **REPORT:** writes the decision trace (`llm_calls: 0`).

What ASSESS checks:

| symptom | action | tested by |
|---|---|---|
| PR median outside 0.5–1.1 | re-derive capacity on the cleaned rows one rung down, retry | `test_pr_median_far_from_one_re_derives_capacity_instead_of_flagging_rows`: a stated capacity 3× too large; retry; capacity back to 4.6 kW, PR median in range, exactly one adaptation |
| a suppressible rule flags more than 25 % of daylight rows | suppress it, report, continue | code path in `assess_node` |
| γ outside −0.1 to −0.6 %/°C | drop the thermal term, report | code path; model ladder rung 2 |
| trained model loses to the physics chain | report plainly, no retry | fired on SYNTHETIC site A (section 6) |
| near-zero flags on every check | **fail loudly**, training blocked | `test_checks_that_do_not_run_fail_loudly` |

**Refusal is limited to the five** (`test_refusals_are_the_five_and_only_the_five` scans every `refuse("...")`):

- no parseable timestamp column
- no power or energy column
- no daylight rows
- too few rows to train
- mixed units in one column

The test caught a sixth name, "Timestamp column absent", which is now the first rule. The old rule that refused the
whole file over a single unparseable timestamp now quarantines that row instead. No message says a rule is too
aggressive: the 15 % abort runs only in the frozen v1 rule set.

**The ladders** (`src/ingestion/ladders.py`):

- **capacity:** stated → STC robust fit (Huber IRLS) → high quantile of P/G·1000 → none
- **temperature coefficient:** module temperature → Faiman-estimated cell temperature (*estimated*) → none
- **location:** in the file → clear-day envelope fit → none. Latitude is fitted on a horizontal column when there is
  one; clock longitude comes from solar noon.
- **irradiance type:** column name → envelope evidence → unknown
- **daylight window:** geometry → pvanalytics daytime → non-zero power
- **model:** full feature set → irradiance only → PVWatts physics chain

The robust fit is a numpy Huber IRLS because `statsmodels.api` is blocked on this machine by an Application Control
policy on one of its compiled DLLs.

## 6. Per test dataset (no human input anywhere)

| dataset | status | location | irr. type | daylight | capacity (CI) | γ %/°C (CI) | checks ran / n.a. / could not run | PR median | adaptations |
|---|---|---|---|---|---|---|---|---|---|
| `SYNTHETIC_ambiguous_test.xlsx` | **refused: Mixed units in one column** (`Ambient_Temp_C`, 24 rows on a °F scale, 2012-03-12) | – | – | – | – | – | – | – | – |
| frozen-site raw workbook, read as an upload | ok | L3 none | L1 POA (name) | L2 irradiance distribution | L2 223.0 W (219.8–225.8) | L1 −0.441 (−0.487 to −0.396) | 15 / 0 / 3 | 0.889 | 0 |
| SYNTHETIC site A (−33.9°, 15 min) | ok | L2 −35.0° (−36.25 to −33.75), tilt 30°, clock lon −11.56° | L1 POA | L1 geometry | L2 4,612 W | L1 −0.384 | 30 / 0 / 0 | 0.958 | 0 |
| SYNTHETIC site B (45.2°, 60 min) | ok | L3 none | L1 POA | L2 irradiance distribution | L2 1,247 W | L1 −0.288 | 15 / 0 / 3 | 0.972 | 0 |

Notes on these rows:

- **Ambiguous fixture.** Every defect in its ANSWER_KEY is in the report with its count:
  - −999 / 9999 / −9999 sentinels: 14 / 9 / 7
  - text sentinel `missing`: 5
  - non-coercible text: 3
  - `Notes` empty
  - duplicates: 2 agreed, 1 disagreed
  - 9 trailing target nulls
  - unsorted
  - 3 rows at +15 min (never resampled)
  - `Array_ID` constant
  - the impossible values: −45 W/m², 1,680 W/m², −31.5 W, 251 °C

  Zero counts are listed as "none found". Before this branch, three bugs would have refused or mis-cleaned this
  file: `9999` was never nulled, so `Module_Temp_C` was unmappable; a single −31.5 W made `P_max_W` unmappable;
  and night rows (P > 0 at G = 0) gave P/G = ∞, which pushed the ratio rule over the 15 % abort.
- **Frozen site, γ.** The fitted −0.441 %/°C agrees with the −0.430 %/°C measured for that module.
- **Frozen site, capacity.** 223 W against the 205 W previously *assumed* from the module name; the ladder records
  which rung produced it.
- **Synthetic truth.** Site A was generated with 4,800 W × 0.96 derate and γ −0.38 %/°C. Site B with 1,300 W × 0.96
  and γ −0.29 %/°C.

**End to end** (`artifacts/automatic/runs/SYNTHETIC_site_A_end_to_end.*`, 855 s): graph → `train_and_register` → site
`probe_synthetic_a`. Then `context.for_site` → `answer.run_tool` returned `conditional_env@probe_synthetic_a`,
in domain. Model rung: full feature set.

ASSESS fired "trained model test MAE 21.8 W > physics chain 13.8 W" and the trace reports it plainly. That is the
correct outcome: the fixture was generated by the very PVWatts form the physics chain uses. The probe site was then
deleted; synthetic data is never left registered.

**`SYNTHETIC_holdout_test.xlsx` was not found** anywhere on this machine (Downloads, Documents, Desktop, OneDrive). It
has not been run. `run_test_datasets.py --holdout PATH` runs it once supplied.

## 7. The two degraded copies (of SYNTHETIC site A)

- **Module temperature deleted.**
  - γ falls to **rung 2, "fit with ESTIMATED cell temperature"** (Faiman from ambient and wind), `estimated: true`.
    It still recovers −0.384 %/°C.
  - The model trains on the reduced input set (`inputs_absent: module_temp`). The self-description says the measured
    thermal term is absent.
  - The temperature-corrected PR is not computed, because that form needs a module temperature.
  - Tested by `test_copy_without_module_temperature_estimates_gamma_and_says_so`.
- **All irradiance columns but POA deleted.**
  - The run completes (`status: ok`). Closure and diffuse ratio are recorded as **could not run: "needs GHI, DHI and
    DNI; DHI, DNI, GHI not in this dataset"**.
  - Tested by `test_copy_with_one_irradiance_column_records_consistency_could_not_run`.
  - Weakness found: on POA alone the location rung lands at −42.5° (CI −43.75 to −38.75) against the true −33.9°. The
    trace marks it `latitude_tilt_degenerate`, but the CI is overconfident (section 13).

## 8. The contamination test

The contamination test was written first in `1f1af01` ("cross-site contamination test (fails: hit_2010's dataset
survives a site switch)"). It passed from `e8d5fdc` ("every surface reads the selected site; every cache keyed on the
site key"). Both commits are on `ui-fix`, which this branch builds on.

On this branch the session starts with **no** site selected (`sitekey.NO_SITE`, selector placeholder "Choose a site"),
so there is no initial site whose numbers could leak. The test's current state is in section 13.

## 9. Monitoring class per dataset

Not assigned for any dataset (section 4). Measurements present:

| dataset | in-plane irradiance | horizontal | module T | ambient T | wind | interval |
|---|---|---|---|---|---|---|
| frozen-site workbook | yes | no | yes | yes | yes | 10 min |
| SYNTHETIC A | yes | yes (+DHI, DNI) | yes | yes | yes | 15 min |
| SYNTHETIC B | yes | no | yes | yes | yes | 60 min |
| ambiguous fixture | refused before classification | | | | | |

## 10. Chrome and caveats

Chrome counts over `app/`, base `b95aaba` → now (`artifacts/automatic/chrome_counts.json`):

| pattern | before | after |
|---|---|---|
| `st.caption(` | 0 | 0 |
| `st.info(` | 0 | 0 |
| `st.warning(` | 0 | 0 |
| `st.success(` | 0 | 0 |
| About / Notes expanders | 0 | 0 |
| the listed phrases | 0 | 0 |
| a fixed site named in UI code | 38 | 18 |

`ui-fix` (`e9be0d3`) had already removed the chrome; the 18 remaining site names are in the live-sites replay surface.

**Caveats are derived** (`src/ingestion/caveats.py`). Each comes from the dataset's own record, and appears only when
that record calls for it:

- **Energy exclusion.** `predict.energy_exclusion_note(meta)` reads the model's own domain floor. It is present when
  the domain starts above 0 W/m² (the frozen site: "below 100 W/m²", from 100.0113) and absent when the domain starts
  at 0. Replaces the fixed `ENERGY_EXCLUSION_NOTE`.
- **Small sample.** `small_sample` states `n` only when it is below 30. SYNTHETIC A's 18 held-out days would carry
  "n = 18 held-out days". A site with ≥ 30 does not.
- **Extrapolated.** Per prediction, from `expected_mae_extrapolated`, unchanged.
- **Quota tier.** `quota_tier` appears only while `CFG.LLM_QUOTA_CONSTRAINED`.

Across the test datasets they differ:

- frozen site: domain floor 100 W/m², so the energy caveat applies
- SYNTHETIC A and B: they have night rows and a domain floor set by their own daylight, so the caveat follows their
  floors
- ambiguous fixture: refused, so no figure carries a caveat

## 11. No LLM selects a numeric parameter

`tests/test_ingestion_graph.py::test_no_llm_anywhere_in_ingestion` parses every ingestion, QC, physics, fitted-store,
intake and cleaner module. None imports `src.llm`, `src.synthesize`, `src.agents`, `google`, `anthropic` or `openai`.
Every trace records `llm_calls: 0`. In the question-answering graph the LLM still only routes, synthesises and gets
verified. Every threshold is in `src/physics.py`, `src/config.py` or a site's fitted store.

## 12. The evaluated site's cleaned output is unchanged

`src.cleaning.equivalence.rerun_frozen("hit_2010")` reruns the cleaner from the raw workbook with that site's frozen
limits, read from its own `fitted_parameters.json`, plus the location-free standards checks. Result
(`artifacts/automatic/frozen_equivalence.json`):

- file SHA-256 `2d3141b60aadecde86fa3a71f77bd91fead43ed725f95038156294a11d673a44`
- content SHA-256 `5de66331761ada4eca680f8680b11ecfd03c13becd4e8b965454c3b850405c86`

Both are identical to the committed artifact and to the pre-branch baseline in `artifacts/cleaning/equivalence_baseline.json`.

Row-by-row comparison of the standards limits against the old fixed bounds on that record:

| bound | rows flagged |
|---|---|
| old irradiance 0..1500 | 0 |
| standard −4..Sa+100 | 0 |
| old module / ambient / wind | 0 / 0 / 0 |
| physics module / ambient / wind | 0 / 0 / 0 |

Nothing was written to `artifacts/evaluation/`.

## 13. What is still broken

1. **Four tests fail, the same four that failed before this branch** (baseline at `b95aaba`: 332 passed, 4 failed).
   Two assert that `src/` is unchanged since run commit `fe35867`, which has not been true since the cleaning-layer
   phase. One looks for a dashboard string that moved in `ui-fix`. One is the API glass-box test, which checks the
   same `fe35867` stamp. Every other test passes, including the 26 new ones (`test_physics_standards`,
   `test_ingestion_graph`, `test_no_default_site`). The old tests that relied on "no site = the 2010 site" now name
   their site once (`tests/site_calls.py`, `SITE` in `test_app.py` and `test_api.py`). Tests that encoded borrowing
   an error from one site for another were rewritten to assert the opposite.
2. **Day-ahead for an unregistered location** still feeds a registered site's model an "equivalent clock" and marks
   `SITE_EXTRAPOLATION`. The borrowed error floor is removed: such a result now carries no error estimate.
   *Fixed on `still-broken-fixes`:* the replay surface (scheduler, target resolver, target forecast, live-sites view,
   weather tier 1, record quarantine) no longer tests a site id. It tests two properties of the site's own
   `site.json`:
   - `replays_measured_record`: the site has its own measured record and its own short-horizon forecasters
   - `measured_record_span`: tier 1 holds only inside that record

   The frozen site's VALIDATED state is stored in its `site.json` with its evidence rather than implied by its name.
   `assert_own_model` refuses an unnamed owner.
3. **The remaining single-site CFG reads** are in the frozen evaluation's own scripts (`run_pipeline`, `tier2`,
   `extension_report`, `run_checkpoint`), where the fact really is about that evaluation. *Fixed:*
   `CFG.DEFAULT_SITE_ID` is deleted. Nothing in `src`, `app`, `api`, `scripts` or `tests` refers to it.
4. *Fixed:* **location on a POA-only file.** A tilted column alone no longer yields a location. The joint
   latitude–tilt fit is recorded in the rung's `tried` list and not accepted. The SYNTHETIC A POA-only copy now stops
   at "none" instead of claiming −42.5° (CI −43.75 to −38.75) against a true −33.9°. With a horizontal column,
   latitude still comes from it (SYNTHETIC A: −35°).
5. **IEC 61724-1** is not obtained (section 4).
6. **`SYNTHETIC_holdout_test.xlsx`** is not available, so not run.
7. **A file with no irradiance column** is refused under "no power or energy column" with the reason "no irradiance".
   That stretches the five-refusal rule: without irradiance there is no performance model and no physics chain.
   *Fixed:* **energy-only files** are converted, not refused. A per-interval energy column, or a cumulative meter
   (differenced first), becomes mean power dE/dt over each interval, with Δt from the file's own timestamps. The
   unit must be stated in the column name (Wh or kWh). An unlabelled energy column is refused naming it, never
   guessed. On SYNTHETIC B as hourly Wh, the derived capacity matches the power version.
8. *Fixed:* **the self-description block** is on Data (Detect), Models and Sites, from each site's own
   `decision_trace.json`.
9. *Fixed:* **the "same site as the training file" gate** is deleted, along with the bundled-dataset loader. Replay
   reads the selected site's own measured record directly; no upload is compared against any other site.
