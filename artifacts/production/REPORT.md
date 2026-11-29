# Production-grade: versioned history, system health, events, comparison, export

Branch `production`, from `still-broken-fixes` at `c4d2613`. `master` is untouched, nothing was written to
`artifacts/evaluation/`, and the main agent graph is unchanged (section 6). All five items are built, in the order
given.

**Precondition.** This prompt says to run after `CONTINUOUS_RESULTS_PROMPT.md`, which was interrupted and never built.
Most of what it assumes already existed from the earlier live-sites work: the append-only `forecasts` archive, replay
over the measured record, and read-time hour / day / week / month aggregates. The **verified window summary** did not
exist, so it is built here (section 3) on the existing synthesis and verification pipeline, not as a new reasoning
path.

Reproduce:

- `python -m pytest tests/test_production.py` (11 tests)
- `python scripts/production/samples.py`
- `python scripts/production/retrain_demo.py`
- `python scripts/production/record_tests.py`

---

## 1. Version-aware history

**A real bug was found and fixed.** The archive's uniqueness key was
`(mode, site, issue, target, model_name, tier)`, with no model version. A backfill under a retrained model was
therefore silently dropped by `INSERT OR IGNORE` as a "duplicate". The replay scheduler also skipped any issue time
already archived under *any* version. Both were fixed:

- **Archive key:** now includes `model_version` (`forecasts_one_per_version`). A migration drops the old index without
  touching a row. Rows remain append-only (the existing triggers).
- **Scheduler:** idempotent per model version. An issue time archived only under a superseded version is issued again
  as new rows, and the old rows are never touched. Every run is recorded in `replay_runs`, with `completed = 0` when
  it raised.
- **Aggregates:** each version is aggregated and conformally calibrated on its own rows. `rows` carries
  `model_version`, and `by_version` holds each version's own counts, calibration and A7 state. `boundaries` names
  each change as `from → to`, and `pooled` is always `False`. The weekly residual chart draws one line per version,
  never joined across a change, with a dashed rule at each boundary labelled with both versions. The archive table
  gains a model-version column.
- **Caveat:** the aggregate caveat is now derived from the site's own record. It replaces the hard-coded
  "06–18 h / 100 W/m²" line, which was one dataset's. It always says the total counts only hours with both a
  forecast and a measured value. It adds the validity-domain clause only when the site's domain has a floor above
  zero.
- **Version history:** `registry.record_version` appends to `site.json`'s `version_history` and never edits it.
  Each entry records what changed, the version, when, why, and the parameters before and after. Registration writes
  the first entry; `retrain_site` writes one for each retrain.

**The retrain test.** `test_a_retrain_writes_new_rows_and_never_touches_the_old` uses SYNTHETIC archive rows in a
temporary store:

- 60 rows are archived under `1.0.0` with actuals attached.
- The same 60 issue/target pairs under `1.0.0+r1` are inserted as 60 **new** rows. A second insert adds 0
  (idempotent within the version).
- The `1.0.0` rows are byte-for-byte unchanged, and an `UPDATE` on them is refused by the append-only trigger.

`test_no_metric_pools_across_versions_and_the_boundary_is_named`: a 24-day span crossing the retrain yields
`versions ['1.0.0', '1.0.0+r1']`, one boundary `1.0.0 → 1.0.0+r1`, separate `by_version` calibration, and no daily
period holding two versions.

**A real retrain on a test dataset** (`retrain_demo.json`). SYNTHETIC site B was ingested, then retrained on the
first 60 days of its own record:

| | version | test MAE | training days |
|---|---|---|---|
| before | 1.0.0 | 8.92 W | 77 |
| after | 1.0.0+r1 | 4.23 W | 51 |

The version history records both. **The two MAEs are not a like-for-like comparison:** each is on its own version's
whole-day hold-out, and the history entry now says so explicitly rather than implying an improvement. The probe site
was deleted afterwards.

Only the frozen site has replay forecasters, and it is never retrained (`retrain_site` refuses it), so no real
archive rows span a retrain yet. The archive behaviour above is therefore shown on SYNTHETIC rows.

## 2. System health

The health surface sits at the bottom of **Evaluation**, not as a new navigation item (`app/components/health.py`).
It is read-only: every row comes from `site.json`, `fitted_parameters.json`, `decision_trace.json`, the activity
store (`replay_runs`, archive counts), the corpus index metadata, the LLM call log, or the last recorded test run
(`artifacts/production/test_status.json`, written by `scripts/production/record_tests.py`).
`test_health_surface_computes_nothing_it_only_reads` asserts it trains, predicts, aggregates and records nothing.

A normal row has a blank status. An abnormal one is marked `attention`; a documented known failure is marked
`expected`, with its reason (`tests/known_failures.json`).

**What it showed as abnormal on first run:**

- **`pune_demo`:** UNVALIDATED, no trained model, no fitted parameters.
- **Corpus:** 12 documents against a plan of at least 30; thin topic: grid integration (from the corpus probe).
- **Replay:** no `replay_runs` recorded yet, because the table is new. The frozen site's 9,324 archive rows predate
  it. This is shown quietly, not as abnormal, since the site has an archive.
- **Checks and degradations:** none for the registered sites. None was ingested by the automatic graph, so there is
  no decision trace; this is stated, not hidden.
- **Tests:** the four known failures, listed as `expected` with their reasons. There are four, not the three the
  prompt mentions: three provenance guards pinned to run commit `fe35867`, plus one dashboard heading removed by
  `ui-fix`.

## 3. Event annotations, and the window summary

`events` is an append-only table: triggers refuse `UPDATE` and `DELETE`. It holds `site_id`, `start_utc`, `end_utc`,
`kind`, `note`, `recorded_by` (required) and `recorded_at`.

- **Corrections** are new rows naming the row they correct (`corrects`). A withdrawal is a correction of kind
  `withdrawn`.
- **Two views:** "effective" (latest in each correction chain) and the full history.
- **Recording:** a form on Sites, under the archive.
- **Charts:** events render as shaded spans.
- **Never automatic:** `test_no_event_is_ever_created_automatically` scans `src/` and the scheduler for any call that
  creates one.

**Events as DATA evidence** (`app/components/window_evidence.py`):

- **Residual statement:** one per model version, never pooled.
- **Event statement:** ends with *"The record says the event happened; it does not say what effect it had."*
- **Re-execution:** both carry the query that produced them. `data_query` gained a re-executor registry
  (`REEXECUTORS`), which `window_evidence` registers its two ops into. A numeric claim about them is accepted only if
  the query re-executes to the same value, the same rule as any DATA claim.
- **Location:** these modules read the activity store, so they live in `app/components/`. `src/` never imports the
  app (`test_no_new_navigation_item_and_src_never_writes_the_store`). An op that is not registered falls through to
  the ordinary path and fails closed as an unknown query.

**The summary** (`app/components/summary.py`):

- **Evidence:** the window's DATA evidence plus corpus passages, handed to the existing `src.answer.answer` synthesis
  and claim-type-aware verification. No graph node, edge or threshold changes.
- **Display:** every sentence shows its provenance badge, with the claim ledger beneath. A PDF export is offered.
- **Cache:** results are cached by window (site, mode, range, the evidence's queries and values), so re-selecting a
  window spends no quota.
- **LLM:** synthesis needs one. With no API key configured on this machine, the button serves only cached summaries.

**Worked example: a cited event and refused causal claims** (`event_claims.json`, `summary_sample.pdf`). This ran on
SYNTHETIC archive rows in a temporary store. Over 2010-06-10 to 06-16, actual output was 129 W against a 150 W
forecast every paired hour, and a cleaning event was recorded on 12 June. Four candidate summary sentences went
through the real verifier: the claims were given, and no LLM was involved.

| claim | verdict | how |
|---|---|---|
| Measured output was 14 % below the forecast across this window. | **SUPPORTED** | exact number, and the window query re-executed to −14.0 |
| A cleaning event is recorded at the site on 12 June. | **SUPPORTED** | entailed by the event record (NLI) |
| Output was low because the modules were dirty before the cleaning. | **UNSUPPORTED** | neutral: nothing entails a cause |
| Output recovered after the cleaning because the cleaning removed soiling. | **UNSUPPORTED** | neutral: nothing entails a cause |

The coincidence is citable; the causation is not.

## 4. Period comparison

`app/components/periods.py` puts two windows side by side, on any site. Each part is labelled with site, mode, range, model
version and weather tier, and nothing is pooled. No interval is given for the difference, because none has been
calibrated for a difference of two periods; the result says so.

**Declined on the real archive** (`comparison_declined.json`):

- **Different granularities:** "totals of different lengths are not comparable".
- **Live vs replay:** "replay and live are different claims and are never compared in one view".
- **No actuals:** a January 2011 window has no paired forecast and actual, so "there is nothing to compare".
- Sites whose validity domains do not overlap are refused as well (tested in code; no such pair is registered).

**Made:** June 1–8 vs July 1–8, 2010, at the frozen site. Difference of residuals −294 Wh, described as "same site,
model version and tier". Across versions, sites or tiers, the difference is described as "NOT a change in
performance". When a window spans more than one version or tier, no single difference is computed.

## 5. Export

Every export begins with the provenance header: site, model version, rule version, corpus version, mode, window and
computed-at time.

- **CSV:** writes the rows behind the view, not a figure. `export_sample.csv` is the frozen site's real June 2010
  day view: 8 header lines, then rows that each carry `model_version`.
- **PDF:** writes a summary and its claim ledger (`summary_sample.pdf`). It uses matplotlib text pages, because no
  PDF library is installed and none was added.

## 6. The main graph is unchanged

```
git diff --stat c4d2613 -- src/agents src/rag src/verify src/abstain.py src/premise.py src/confidence.py \
                           src/synthesize.py src/answer.py src/config.py src/evidence.py
(empty)
git diff --stat c4d2613 -- artifacts/evaluation
(empty)
```

`src/data_query.py` gained 5 lines: an empty re-executor registry and the lookup in `verify_by_reexecution`. Its list
of operations, which the router sees, is unchanged, so the router can never produce the window ops.
`src/registry.py` gained `carries_frozen_evaluation`, so the ingestion code refuses the frozen site without reading a
single-site constant.

**Full suite:** 382 tests. 378 pass, and the 4 failures are exactly the documented known ones, with no unexpected
failures (`test_status.json`). The first recorded run found 3 unexpected failures, all fixed before commit:

- `src/` imported `app.components`: the modules were moved.
- `retrain_site` read the frozen-site constant: it now uses the registry predicate.
- The derived caveat returned nothing for a site with no domain floor: it now always states what is counted.

## 7. What got worse

- **Unpinned aggregate fields.** An aggregate spanning a retrain now reports its top-level calibration fields for the
  most recent version only. The older version's are in `by_version`. A caller that reads only the top level sees
  less than before, which is deliberate: it previously saw a pooled figure.
- **No real archive spans a retrain yet.** The frozen site is never retrained and no other site replays a measured
  record. The boundary marker is therefore demonstrated on SYNTHETIC rows only.
- **The summary needs an API key** for anything not already cached. Here, with no key, the claim-verification
  demonstration is deterministic (given claims), not a live LLM summary.
- **The replay health row** cannot say "last run completed" for archives written before `replay_runs` existed. It
  says "none recorded".
- **Version history covers only new events.** It starts from this branch: sites registered earlier have an empty
  history until their next change.
