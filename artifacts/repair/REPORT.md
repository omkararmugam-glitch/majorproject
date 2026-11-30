# Repair, don't refuse — when the data can confirm the fix

Branch `repair-ladder` (from `fully-automatic`). `master` untouched (`13d3559`). Nothing written to `artifacts/evaluation/`.

## What changed

Mixed units in one column used to refuse the dataset. Every unit, scale, clock and format defect now goes through a
**repair ladder** (`src/cleaning/repair.py`):

```
detect -> hypothesise a repair (fixed candidate set, in code) -> TEST it against the data -> apply only on a pass
```

Each defect ends in one recorded outcome: **repaired** (test passed; applied, with test, before/after, threshold,
margin), **quarantined** (test failed or no candidate fits; rows leave training with their reason), **refused** (a
required field is unusable after every candidate failed). Three further states are recorded so nothing is hidden:
**reverted** (a person disabled it; its rows are quarantined instead), **reported** (a whole-file property whose test
failed: no single row is wrong, so none is removed), **not testable** (the data cannot run the test; nothing applied),
and **none found** (zero counts are reported, never omitted).

**Thresholds.** No test uses a fixed cut-off. The column's unaffected rows are scored by the same statistic against
their own reference, and a repaired value passes inside the 95th percentile of that distribution
(`CFG.REPAIR_REFERENCE_QUANTILE`), in the column's own units of spread (1.4826 × MAD). A screen that fires but whose
"before" already sits inside the threshold is "none found": the data does not confirm a defect.

## The ladder

| Defect | Candidates | Test (reference = the column's own behaviour) | Constructed case → outcome |
|---|---|---|---|
| Mixed temperature units | °F→°C, K→°C, °C-read-as-°F undone | values vs the same hours on the nearest unaffected days | °F day → repaired; garbage offset → quarantined |
| Mixed power / irradiance scale | power ×10^±3, ±6; irradiance ×10^±3 | (1) P/G log ratio vs unaffected rows AND (2) the moved column's same-hour continuity (sunlit rows) — (2) decides *which* column moved | kW power subset → repaired in `p_ac`; kW/m² subset → repaired in `poa_global`; ×1/300 → quarantined |
| Whole column on the wrong scale | power ×10^±3, ±6; temperature unit read from values undone | PR median vs a **stated** capacity inside the physical band; temperature: night convergence with the other temperature | ×1000 with stated capacity → repaired; no stated capacity → not testable |
| Module/ambient swapped | swap on the affected days | per-day median (module − ambient) under sun vs unaffected days | 5 swapped days → repaired |
| Clock offset / wrong zone | offset rounded to 15 min | clock solar noon vs computed solar noon at **stated** coordinates | naive UTC−6 → offset recorded; +1 h error on aware clock → shifted −1 h; no coordinates → not testable |
| Daylight-saving step | shift the span −1 h | span days' solar noon (equation of time removed) vs unaffected days | 2-month DST span → repaired |
| Cumulative energy as power | dE/dt | correlation with irradiance > original's and > null band z/√n | Wh meter → repaired (r 0.01 → 1.00) |
| Sign flip on a subset | negate | |value| log ratio vs unaffected rows; ≥ `MIXED_SCALE_MIN_ROWS` rows | 2 days flipped → repaired; 2 rows → quarantined |
| Decimal comma | reparse ',' as decimal point | only numeric reading, or within the column's plain numbers | → repaired; ambiguous `1,234` with nothing to test → nulled |
| Repeated header row | drop | every filled cell equals its column name | → repaired |
| Numeric sentinels | (unchanged, already handled) | | |

Unrepairable: W and kW on **alternate days** (near-equal shares) — each half is consistent with itself, so neither is a
reference and no conversion can be tested → **refused** (`Mixed units in one column`), on SITE_B and on the fixture.

## The fixture: `SYNTHETIC_ambiguous_test.xlsx`

Processes to a trained model (scratch sites directory, not `artifacts/sites/`): full feature set, 14 days,
342 rows in, 145 trainable, 12 quarantined at intake; test MAE 1.29 W (`conditional_env`) vs 1.37 W for its own
physics chain.

> Ambient_Temp_C — 24 values on 2012-03-12 were on a °F scale. Converted to °C. Repaired values fall within 0.9 σ of
> the same hours on 2012-03-11, 2012-03-13; before conversion they sat 54.3 σ away (pass ≤ 2.10 σ).

**Reverting it** quarantines 12 March: 13 days remain, under the 14-day minimum, and the file is refused (Too few rows
to train). The repair is what makes this file trainable.

Every ANSWER_KEY defect with its outcome: [answer_key.md](answer_key.md) (`scripts/repair/answer_key.py`). Nothing is
missed. Partial: the five-column electrical null is found as a co-null group of 3 columns (P_max_W and V_mp_V carry
their own extra nulls); the 5 rows are quarantined as null target either way. Night rows: 178 by the daylight ladder vs
157 by the key's fixed hours.

## Pre-existing defects fixed on the way (each surfaced by a repair case)

* `src/units.py`: the unit was read from the 0.5–99.5 % bulk, so a 1 % minority (one °F day, two days of flipped
  sign) re-read or rejected the whole column. The minority-sensitive gates now read the 5 % bulk (`MIXED_SHARE`); the
  minority is the ladder's. Before, a hint-less `air_temp` with one °F day was silently converted whole to °F.
* `src/ingestion/mapping_check.py`: crashed on tz-aware timestamps.
* `src/models.py` / `src/evaluate.py`: training crashed on null inputs (NaN temperature-strata edges; LinearRegression
  on NaN). Now `nanquantile`, and rows missing an input are excluded from that feature set and counted. No effect on
  NaN-free data.

## Proofs

* Frozen `hit_2010` re-clean: byte-identical (file SHA-256 `2d3141b6…`, 18,581 rows) before and after.
* HIT workbook through the graph, SYNTHETIC sites A and B: cleaned and fixed frames content-identical before/after.
* 811 files under `artifacts/evaluation/`, `artifacts/sites/hit_2010/`, `data/processed/`: SHA-256 identical.
* No LLM: `tests/test_repair.py::test_no_llm_proposes_tests_or_approves_a_repair` (import search + `src.llm.generate`
  patched to raise); `llm_calls: 0` in every trace.
* Tests: 413 pass; 2 fail, both listed in `tests/known_failures.json` (provenance guard on `src/` since commit
  fe35867). `test_upload_registers_the_site_it_describes_with_no_form` was deselected (it writes a probe site).

## Open decisions

* **Whole power column without a stated capacity** is *not testable*: a fitted capacity absorbs any scale. The
  existing value-range reading (e.g. max < 10 → kW) still stands and is shown as unconfirmed. Strictly, that is a
  conversion on plausibility; refusing such files instead would be a policy change.
* A **naive** clock with stated coordinates is repaired by recording its UTC offset for the solar-geometry checks
  (timestamps unchanged), not by shifting the timestamps; an **aware** clock with an error is shifted.
