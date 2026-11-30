# Fully automatic: upload a file, and nothing else

Branch `fully-automatic`, cut from `audit-finish` at `0eabeed`. `master` is still `13d3559`. Nothing was written to
`artifacts/evaluation/` (`git status` on it: empty). The evaluated site's cleaned output re-derived from raw is
byte-identical: file and content SHA-256 `2d3141b6…a44` / `5de66331…c86` (`frozen_equivalence.json`).

Reproduce:

- `python -m pytest tests/test_fully_automatic.py` (26 tests, ~35 s)
- `python scripts/fully_automatic/llm_search.py` (section 7)
- `python scripts/fully_automatic/e2e_demo.py OUT.json` (the whole flow on the Data page, headless)
- `python scripts/fully_automatic/prewarm.py SITE …` (section 8)
- `python scripts/fully_automatic/frozen_retype.py`, `reverify_cached.py SITE …` (section 9)

---

## 1. The page shows results, not procedure

**Data** (`app/app_pages/data.py`, `app/components/upload_chain.py`):

- **While it runs:** one live line in one placeholder. For example:
  `⣾ Training — model 2 of 18 · 1 min 40 s elapsed · about 3 min remaining` (9 algorithms × 2 feature sets).
  - The model count is read from training's own log, one `[conditional] model …` line per candidate.
  - The remaining time is the existing row-count estimate.
  - Only steps that take over a second are announced: reading and checking the file, training, the replay and window
    search, and each summary. Confirm, clean, check, explore and register finish in under a second and are not
    shown.
- **Afterwards:** one outcome line, then the result.
  - `{site} registered` with `17,926 rows · 341 days · model v1.0.0 · MAE … W · domain derived`, then the findings.
  - `Refused at Clean` with `Mixed units in one column: 24 (column 'Ambient_Temp_C': 24 values are on a °F scale
    beside °C (on 2012-03-12) …)` and the fix.
- **Everything else is under `How this was derived`, collapsed.** That covers the sheet choice and its override, the
  seven step cards with unchanged content (mapping, physics scores, defect report, check states, EDA, ladders, number
  kinds) and every Re-run control. `test_data_shows_one_outcome_line_and_the_steps_only_inside_the_disclosure`
  asserts that no Re-run button exists outside it.
- **Glyphs:** the spec's `✓` (U+2713) falls inside the project's banned emoji range
  (`test_no_hex_colour_…_no_emoji`). The outcome line therefore uses the project's own SVG glyphs. The live line uses
  a braille spinner frame `⣾`, which is plain text.

**The same rule on other surfaces.** Sites front-loaded the derivation. It now shows:

1. the selected site's findings
2. the forecast tool
3. `Full archive`, collapsed: the expectation replay with its hour / day / week switch, plus the forecast archive
4. `How this was derived`, collapsed: the derived record, the self-description and forecast skill
5. `All registered sites`, collapsed

No other page showed stages as cards; Ask's trace was already in a drawer.

## 2. Confirm verifies itself

`src/ingestion/mapping_check.py` scores every candidate assignment. `graph._auto_mapping` now uses it in place of the
old rules ("plane of array preferred", "first").

**Candidates for a field:**

- the columns named as that field
- only when a required field has no named column, every unlabelled numeric column. Energy columns are excluded
  (the energy path converts them), and so are constant columns.

So `P_max_dup_W` in the fixture is never a power candidate; the leakage check handles it, as before.

**Score:** the product of the field's tests, each a share or a fit quality in [0, 1]. "Fit" means
1 − residual SD / SD, which does not saturate near R² = 1. A product is used because the mean failed: tests that every
valid column passes diluted the one test that separates two columns, so POA and GHI tied at 1.00 against 0.99.

| field | tests |
|---|---|
| timestamp | parses; unique after sort; share of steps at the dominant step |
| power | non-negative; fit on the irradiance candidate (the target is what irradiance explains best) |
| irradiance | ≥ −4 W/m² (BSRN); ≤ physical ceiling (Sa + allowance); fit against power; with lat/lon in the file, sun-above-horizon agrees with reading-above-radiometer-floor (zero at night, positive in daylight, plane-neutral) |
| module_temp | slope of (module − ambient) on irradiance against the Faiman slope 1/(u0 + u1·wind); convergence with ambient at the lowest irradiance decile |
| ambient_temp | inside the air-temperature records; lag-1 smoothness; 1 − slope·u0 (no module-sized rise) |
| wind_speed | inside the wind record; 1 − \|r\| with irradiance |

**Decision rule.** The best score wins. A person is asked only when two or more candidates for a **required** field
fall within `CFG.MAPPING_TIE_MARGIN = 0.05` of the top score. Every candidate within the margin is offered, not just
the top two. That rule came out of the smoke test: with power unnamed, the two current columns `Ipmax` and `Isc`
scored 0.73 and the real power column 0.71. The first version offered only the two currents.

**Results:**

| input | outcome |
|---|---|
| HIT workbook | all six fields decided, no question |
| ambiguous fixture | all six decided; then refused at Clean (mixed units), as before |
| SYNTHETIC site A (POA + GHI) | POA 0.96 against GHI 0.87: decided by physics. Still decided with the columns renamed so nothing is named POA |
| SYNTHETIC site B | all decided |
| HIT with `Pmax` renamed `X1` | tie: `Ipmax` 0.73, `Isc` 0.73, `X1` 0.71 all offered; a person picks; the chain continues (page test) |

**What failed, and was removed.** A temperature-coefficient test was meant to separate power from current: power
falls with heat, current does not. On the fixture's horizontal irradiance, P/G also varies with sun angle, and sun
angle correlates with temperature. The fitted γ came out at +0.018 /°C on valid power, so the test zeroed a correct
column. On HIT, `Ipmax` also landed inside the band. Power and current can therefore tie, and then a person is asked.

`MAPPING_MIN_SCORE = 0.5` applies to unlabelled candidates only. Unit checks are unchanged.

## 3. The chain continues past registration

After Register, in the same script run and with no input, `app/components/findings.py` runs:

`replay → aggregates → windows → summaries`

**Replay** (`src/expectation.py`):

- **Model:** the site's own `conditional_env` over every trainable row of its own record. It takes measured
  conditions in and gives power out, and has no time features, so it cannot memorise a week. Each expectation has a
  measured actual.
- **Without a trained model:** the site's own PVWatts chain, with no interval.
- **Not written to the forecast archive.** An expectation computed from conditions measured at the time is not a
  forecast. It is stored as `artifacts/sites/<id>/replay/expectation_<version>.parquet`.
- **In-sample rows are marked.** `holdout` uses the model's own whole-day hold-out.
- **Aggregates:** day / week totals per model version. Each has its own leave-one-period-out conformal interval
  under the same A7 rule as the forecast archive.

No LLM call is made anywhere before the summary step (section 7).

## 4. The system decides what to explain

`src/notable.py` ranks every day and week. Each criterion's threshold comes from the model or from a stated test:

| criterion | threshold |
|---|---|
| residual | outside the period's own conformal interval |
| shortfall against the model's interval | rows below the row interval more often than α/2: exact binomial, p < `FINDINGS_TEST_LEVEL` 0.01 |
| coverage outside nominal | **hold-out rows only**, two-sided binomial. In-sample rows over-cover by construction, because the interval was calibrated out of fold |
| no valid interval (regions) | the site's own ESS map (A7); listed beside the windows, not summarised |

**Ranking:** windows meeting more criteria come first, then the larger |residual| / q. Windows sharing a calendar
week are one episode. The top three are kept. Rows within a day are autocorrelated, so the p-values rank windows
rather than report significance.

**Summaries.** Each window gets two parts, both cached by window and evidence in `summaries/`:

1. **Written summary.** The existing `src.answer.answer` runs on new DATA evidence plus corpus passages. The DATA
   evidence (`app/components/expectation_evidence.py`) is the window's residual, its interval facts and its mean
   conditions against the record. Each item is re-executed by the verifier and must give the same value; a tampered
   value fails (tested).
2. **Candidate-cause ledger, with no LLM.** Fixed causal sentences go through `verify_all` together with the clause
   "N % below expectation and the available evidence does not identify why", typed `NO_EXPLANATION`:
   - for shortfalls: soiling, clipping, shading, outage, inverter fault, module heat
   - for excesses: sensor reading low, cloud enhancement, cold modules

   The clause is SUPPORTED only if no candidate cause is.

The landing line comes from the ledger, so "does not identify why" is always a verified claim. Refused causes are
listed with their verdicts.

**Results** (identical on both sites, which share one record):

| window | criteria met | outcome |
|---|---|---|
| Day of 10 June 2010, −7.6 % | residual; shortfall (10 of 68 rows below the interval) | no cause identified; all 6 candidates refused (UNSUPPORTED) |
| Day of 3 July 2010, −9.5 % | residual; shortfall (15 of 61) | no cause identified; all 6 refused |
| Week of 22 March 2010, +4.1 % | residual; coverage on hold-out rows | no cause identified; 3 refused (2 CONTRADICTED, 1 UNSUPPORTED) |

hit_2010 also lists three regions without a valid interval for some observed states. For example, 600–700 W/m² at
36–44 °C has a minimum effective calibration sample of 3.3 against the 9 needed. The uploaded site has no
context-aware calibration set, and the landing says so.

A revisit spends no quota. With the LLM client replaced by one that raises, both sites' findings reloaded in 0.2 s
with 0 calls. `test_a_revisited_window_is_read_from_the_cache_and_spends_no_quota` also covers it.

## 5. The landing surface

Data, after registration, and Sites for the selected site both show:

```
s20_rev205_42cb93e9 · 341 days replayed · 17,926 expectations, each beside its measured value
  Day of 10 June 2010 — 7.6 % below expectation
    The evidence does not identify why. [SUPPORTED]
    Soiling, clipping, shading, outage, inverter fault and module heat explanations were refused as unsupported.
    ▸ the window, its evidence and its claim ledger
  …
  ▸ Full archive        ▸ How this was derived
```

## 6. What still stops the system

Unchanged: the five refusals. `test_refusal_is_still_limited_to_the_five` and the existing scan both pass. Graph
refusals now name their step in the outcome line: timestamp or power at Detect, daylight or mixed units at Clean.

## 7. No LLM chooses a number

The search (`llm_search.json`) parses every module in `src/`, `app/`, `api/` and `scripts/`. **No module on the chain
from upload to the notable windows imports an LLM** (18 modules: mapping, graph, ladders, training, cleaning, QC,
replay, windows, ESS, window evidence, the Data chain).

The LLM is reachable only from:

- Ask (app and API): routing and synthesis
- the archive's window summary
- `findings.summarize`: the written summary, after the window is chosen

`test_findings_reach_the_llm_only_in_the_written_summary` pins the last of these. A dynamic test also runs mapping,
replay and window-finding with the LLM client replaced by one that raises. Every threshold is PHYSICS
(`src/physics.py`), CONFIG (`MAPPING_TIE_MARGIN`, `MAPPING_MIN_SCORE`, `FINDINGS_TEST_LEVEL`, `FINDINGS_TOP`) or
FITTED.

## 8. Before the demo

- **Calls today** (Pacific day 2026-11-30): **10 used, 440 of 450 remaining.** 1 call went to the end-to-end run, 7
  to the pre-warm, and 0 to re-verification.
- **Pre-warmed** (`prewarm.json`):
  - the registered site `s20_rev205_42cb93e9`, its replay, windows and three summaries
  - the same for `hit_2010`
  - page load times: Sites 3.6 s and 1.1 s, Evaluation 0.7 s, Data 0.4 s

  Evaluation only reads committed files, and Streamlit's in-process caches do not carry into a new `streamlit run`.
  "Warm" there therefore means everything it reads is on disk.
- **Cached-only toggle:** off by default in every page session (`cached_only_default: false`).
- **Site left registered:** `s20_rev205_42cb93e9`, uploaded from `data/raw/Solar PV HIT-data.xlsx` with zero clicks.
  Its summaries are cached.

**End-to-end run** (Data page, headless; `e2e.json`). These steps took over ten seconds:

| step | time | note |
|---|---|---|
| reading and checking the file | 6.8 s | under 10 s |
| **Train** | **3,542 s wall** | **the laptop entered Modern Standby twice** (17:27:49–18:07:51 and 18:11:06–18:22:51, System log). Effective training **435 s**, which matches the 479 s CONFIG estimate |
| replay, aggregates, windows | ≈ 2 s | |
| **summary, per window** | **52–156 s** | the local NLI verifier on CPU, dominated by the candidate-cause ledger. The LLM call itself took 4.4 s. Cached afterwards |

**The run did not finish inside the harness.** AppTest's 3,600 s per-run limit expired during summary 2, because 52
minutes of that hour were standby. The site was already registered. The pre-warm script completed summaries 2 and 3.

The scripts now hold a Windows keep-awake request while they run. **For the live demo:** keep the laptop plugged in
and awake. The registered site means nobody has to watch training.

## 9. One fix in the existing verifier

The first live summary wrote "The retrieved evidence does not identify **a specific cause** for this difference." The
`NO_EXPLANATION` rule needed the article directly before "cause", so the sentence was typed META and **exempt from
verification**.

- **Fix:** the rule now allows up to two modifiers (`src/verify/extract_claims.py`, one line).
- **Frozen traces:** re-typed under both the old and new rule, 0 of 374 typed sentences in 144 files change type
  (`frozen_retype.json`).
- **Cached summaries:** re-verified from the LLM call cache with 0 calls. That sentence is now NO_EXPLANATION,
  SUPPORTED (`reverify.json`).

## 10. Tests

**Full suite: 391 passed, 2 failed.** The 2 are the documented guards pinned to run commit `fe35867`
(`test_api.py`), unchanged from baseline (364 / 2).

- **Added:** `tests/test_fully_automatic.py` (26 tests), plus two page tests: the tie question, and outcome-only above
  the disclosure.
- **Updated to the new spec:**
  - the "unresolvable mapping" test is now the physics-tie test
  - "Cleaning rejected the dataset" became "Refused at Clean"
  - "Registered" became `{site} registered`, plus findings computed after registration
- **Contamination test:** passes (`test_site_isolation.py`, 7 passed).

## 11. Not done, or weaker than asked

- **In-sample replay.** 85 % of replayed rows were in the model's training set, so shortfalls on those rows are
  understated, never invented. Each window reports its hold-out row count. Coverage is judged on hold-out rows only.
- **Regions are not summarised.** A condition-space region is not a time window the summary's evidence can describe.
  Regions are listed with their numbers, outside the top three.
- **ESS regions exist only for hit_2010.** Uploaded sites have no context-aware calibration set, so their landing
  states that the regions are not defined.
- **No explained window in this record.** The explained path (a supported cause REFUTES the clause) is exercised by
  the earlier constructed case (`artifacts/build/no_explanation_cases.json`) and by the test branch, but no real window
  here has a supported cause.
- **Power and current can tie** when no column is named as power (section 2). That is the rare case where a person
  is asked.
- **`SYNTHETIC_holdout_test.xlsx`** is still not on this machine.
