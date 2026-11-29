# Two read-only additions: corpus coverage probe, and where the model needs data

Branch `corpus-probe`, from `automatic-ingestion` at `0bcfcac`. Both additions are analyses over artifacts that already
exist. Neither adds a node, changes an edge, moves a threshold, or writes to `artifacts/evaluation/` (section 6).

**Precondition not met:** the 54 rows are **not graded yet**. Every grading column of `hand_grading.csv` is empty and
`hand_grading_scores.json` does not exist. Everything that does not depend on the grades is done. The A2
cross-reference (section 3) is written, but it refuses to run until the sheet is scored. Listing which questions the
proposed system abstained on now would tell the grader which blinded rows came from which system.

Reproduce:

- `python scripts/corpus_probe/run_probe.py`
- `python scripts/corpus_probe/run_ess_maps.py`
- `python scripts/corpus_probe/a2_crossref.py` (after scoring)

---

## 1. The probe set

- **Size:** 48 questions, 4 for each of 12 topics, in `artifacts/corpus_probe/probe_questions.csv`. Stored apart from
  every evaluation; it enters no metric, no grading and no results table.
- **Author:** the questions were drafted by an AI assistant (Claude), as the 90 evaluation questions were. They are
  used only to probe retrieval, never to score the system.
- **Topics:** module physics and I–V behaviour · temperature effects · soiling and cleaning · degradation mechanisms ·
  shading and mismatch · inverters and clipping · irradiance measurement and instrumentation · forecasting methods ·
  grid integration · performance standards and monitoring · fault detection and O&M · bifacial and newer module types.

**Duplication check** (`duplication_check.json`). Every probe question was compared against all 90 benchmark questions
(72 dev, 18 test) two ways: normalised content-word Jaccard (flag at ≥ 0.5) and cosine similarity of the corpus's own
local query embeddings (bge-small, flag at ≥ 0.85).

- **Two questions replaced.** P25 ("thermopile pyranometer vs reference cell") was flagged automatically at cosine
  0.892 against T2-08. P06 ("models that estimate cell temperature from ambient and irradiance") sat just under the
  flag at 0.841 against T2-04, but on reading it is a paraphrase, so it was replaced too.
- **Final result:** 0 flagged, max cosine 0.830, max Jaccard 0.333.
- **The four nearest remaining pairs, read by hand, ask different things:**
  - P05 temperature-coefficient measurement vs T5-02 correlation in one site's data
  - P46 bifaciality factor vs T2-11 bifacial market trends
  - P07 wind and module temperature vs T2-09 temperature, output and reliability
  - P38 IEC 61724 requirements in general vs T1-07 sensor-cleaning frequency
- **Exact matches:** none (asserted in `tests/test_corpus_probe.py`).

## 2. Coverage

Retrieval only: the same hybrid + rerank `search` Ask uses. No answer is generated and no LLM is called. For each
question it records the best rerank probability, how many of the 5 kept passages clear the A2 gate
(`A2_MIN_RERANK_PROB` = 0.15), and their documents (`probe_results.csv`).

Topic verdict, from the existing gate only:

- **covered:** median best rerank ≥ gate, so a majority of the topic's questions would reach synthesis
- **absent:** no question in the topic clears the gate
- **thin:** otherwise

| topic | n | max rerank | median | share above gate | documents hit | verdict |
|---|---|---|---|---|---|---|
| module physics and I–V behaviour | 4 | 0.983 | 0.404 | 0.75 | 3 | covered |
| temperature effects | 4 | 0.994 | 0.790 | 1.00 | 4 | covered |
| soiling and cleaning | 4 | 0.998 | 0.592 | 0.75 | 2 | covered |
| degradation mechanisms | 4 | 1.000 | 0.968 | 1.00 | 4 | covered |
| shading and mismatch | 4 | 0.950 | 0.822 | 0.75 | 4 | covered |
| inverters and clipping | 4 | 0.973 | 0.268 | 0.50 | 4 | covered (borderline) |
| irradiance measurement and instrumentation | 4 | 0.998 | 0.993 | 1.00 | 2 | covered |
| forecasting methods | 4 | 0.999 | 0.994 | 1.00 | 2 | covered |
| **grid integration** | 4 | 0.727 | **0.081** | **0.25** | 4 | **thin** |
| performance standards and monitoring | 4 | 0.999 | 0.994 | 1.00 | 6 | covered |
| fault detection and O&M | 4 | 0.943 | 0.521 | 0.75 | 6 | covered |
| bifacial and newer module types | 4 | 0.992 | 0.954 | 1.00 | 5 | covered |

What the table supports saying:

- **Covered:** the corpus covers module physics, temperature, soiling, degradation, shading, instrumentation,
  forecasting, standards and monitoring, O&M, and newer module types.
- **Thin:** grid integration. Curtailment, storage smoothing and grid codes all fall below the gate, at 0.035,
  0.020 and 0.126.
- **Borderline:** inverters. Clipping (0.109) and partial-load efficiency (0.104) fall below the gate.
- **Absent:** no topic.

Nine of the 48 questions miss the gate: P01 fill factor, P11 dust in arid vs humid climates, P20 small-shadow
string loss, P21 clipping, P23 partial-load inverter efficiency, P34 curtailment, P35 storage ramps, P36 grid
codes, P41 infrared hot-spot detection.

Two cautions on reading this table:

- **The gate measures retrieval relevance, not whether the passage answers the question.** "Covered" means a passage
  the reranker scores as relevant exists, not that a correct answer is guaranteed.
- **Coverage is concentrated.** Two documents supply most of it: the NREL solar-resource handbook (22 above-gate
  passages across the probe) and IEA-PVPS T13-06 (16). Forecasting reads as covered although the forecasting folder
  of the corpus is empty, because the NREL handbook covers it.

## 3. Graded A2 abstentions against the table

**Not run: the sheet is not scored.** `scripts/corpus_probe/a2_crossref.py` refuses with exit code 1 while
`artifacts/evaluation/hand_grading_scores.json` is absent. `tests/test_corpus_probe.py` asserts that it refuses.

Once the sheet is scored, for each proposed-system row with `A2_INSUFFICIENT_EVIDENCE` it:

- assigns the question to the probe topic whose questions are nearest in the corpus's own embedding space (mean
  cosine)
- re-runs retrieval only, to record the question's own best rerank
- reports **a corpus gap** when that topic is thin or absent, and **a RETRIEVAL FAILURE** when the topic is covered

Output goes to `a2_crossref.csv`. Given the table above, any A2 outside grid integration, and arguably inverters, is a
candidate retrieval failure. That will be the most informative line of this section.

## 4. The document count

**Every record agrees on 12 documents:** the index (`kb_index_meta.json`: `n_docs` 12, 1,654 chunks, built
2026-11-20), `sources.csv` (12 rows), and the corpus folders on disk (12 PDFs). Nothing was rejected
(`kb_rejected.json`: no scanned PDFs, no metadata problems). `sources.csv` has been committed once, with these 12 rows
(`1196693`).

**I cannot name "the six missing" from any record.** The figure 18 appears nowhere in the repository: not in the
README, `docs/`, the reports, `known_gaps.md` or `scripts/check_kb.py`. It is not in the project proposal PDF either.
So there is no evidence of six documents ever being acquired or ingested. Where did 18 come from? With that source,
the six can be identified.

**What the records do show:** the corpus plan in `scripts/check_kb.py` targets **30–40** documents over seven families.
The present 12 fill them unevenly:

| family | target | present |
|---|---|---|
| A generation physics | 7–8 | 5 |
| B problems and failures | 4–5 | 3 |
| C diagnosis and remedies | 2–3 | 1 |
| **D forecasting and metrics** | 4–5 | **0** |
| E technology | 3–6 | 2 |
| **F grid** | 4 | **0** |
| G India | 4–5 | 1 |

The probe locates the effect. The empty grid family is exactly the thin topic. The empty forecasting family does not
show as a gap, because the NREL handbook carries forecasting.

The graded set was produced against these 12 documents. That is stated here, not changed.

## 5. Where the model needs data (A7 inverted)

`src/ess_map.py` reads each site's own context-aware calibration set, without refitting anything. It uses the same
weighting A7 uses: RBF over the standardised 7-dimensional context (time features, solar-day position, clear-sky
index, prediction) at the pre-registered A7 bandwidth 0.5. For every calibration context it evaluates the effective
sample `ESS = (Σw)² / Σw²`, leave-one-out so a row never counts itself, and summarises over a 10 × 8 grid of
irradiance × module temperature spanning **that site's** validity domain. The requirement at α = 0.10 is
`(1 − α)/α = 9`.

A cell whose module temperature is outside the steady state a module can reach at that irradiance is
**unreachable**. Reachability uses the Faiman model over the site's own air-temperature and wind ranges. Unreachable
cells are not drawn and are not listed as gaps.

### hit_2010

`artifacts/sites/hit_2010/ess_map.json`; the panel is on Models.

- 15,228 calibration contexts mapped.
- 0.06 % of them (≈ 9) have ESS below 9. This matches the pre-registered audit's own count,
  `dev_ess_below_threshold_rbf: 10` in `selection.json`, so the map reports the same quantity A7 audits.
- Cells: 61 ok, 0 with a median below the requirement, 10 reachable but never measured, 9 unreachable.

Measurements most likely to extend this model's valid range:

1. 600–700 W/m² at 36–44 °C: some states down to ESS 3.3, needs 9
2. 100–200 W/m² at 27–36 °C: some states down to ESS 3.8, needs 9
3. 100–200 W/m² at 18–27 °C: some states down to ESS 6.5, needs 9
4. 300–400 W/m² at 0–9 °C: reachable, never measured
5. 600–1100 W/m² at 9–18 °C: reachable, never measured (5 cells)
6. 900–1100 W/m² at 18–36 °C: reachable, never measured (4 cells)

No cell's median falls short. The short states inside cells 1–3 are short because of their time context: an unusual
hour or day of year for that irradiance and temperature, not the irradiance or temperature alone. The list says only
what would extend the valid range. It makes no claim about how much accuracy would change, which is unmeasured.

### pune_demo

**Unavailable:** "this site has no context-aware calibration set, so A7's effective sample is not defined for it (its
intervals are split-conformal by irradiance regime)". The Models page shows the panel with that reason, even though
the site has no trained model.

Sites registered by the automatic ingestion get split-conformal intervals, so their panel says the same until a
context-aware calibration set exists for them.

## 6. The main graph is unchanged

```
git diff --stat 0bcfcac -- src/agents src/rag src/verify src/abstain.py src/premise.py src/confidence.py \
                           src/synthesize.py src/answer.py src/config.py src/evidence.py
(empty)
git diff --stat 0bcfcac -- artifacts/evaluation
(empty)
```

The files this branch adds or changes:

- **added:** `src/ess_map.py`, `app/components/ess_panel.py`, `scripts/corpus_probe/*`, `artifacts/corpus_probe/*`,
  `tests/test_corpus_probe.py`
- **changed:** `app/app_pages/models.py` (one panel), `scripts/automatic/write_frozen_store.py` (records the frozen
  site's calibration-set path and validity domain in its `site.json`), `.gitignore`

---

## Future work: three extensions not built, and one that should not be

The 54 hand-graded answers came from the present router and retrieval. Each extension below alters one of them, so
building it would mean those rows describe a system that no longer exists. Checkpoint G, the calibration figures,
the failure analysis and the main results table would all have to be re-run and re-graded.

**Retrieval retry before abstention.**
- **What it does:** on an A2, identify which claim lacked support, reformulate the query against that gap, retry
  retrieval once, and abstain only if the second attempt also fails.
- **Bound:** identical to the existing single retry.
- **Expected effect:** fewer false abstentions. A false abstention damages usefulness as much as a false answer
  damages reliability.
- **First target:** the probe above. A2s landing in covered topics are exactly the cases a retry would address.
- **Not built because:** it alters the retrieval path the graded answers came from.

**Multi-hop planning.**
- **What it covers:** questions such as "compare this month with last and explain the difference", which need two
  data queries, then the model, then the corpus. The present router is single-shot.
- **What it would be:** a bounded planner with a fixed maximum number of hops, each hop's result verified before
  the next is planned.
- **Not built because:** it alters routing, and each additional hop multiplies the ways verification can be evaded.

**Per-query retrieval strategy.**
- **What it does:** chooses dense, lexical or a hybrid weighting by query type, instead of a fixed blend. An
  established technique.
- **Not built because:** it alters retrieval.

**Not to be built: the system writing its own evaluation questions.** The project already discloses that the 90
evaluation questions were drafted by an AI. A system that writes its own test set and then passes it is
unfalsifiable. The probe set here was AI-drafted too, which is why it is quarantined from every metric and used
only to measure retrieval, never to score answers.
