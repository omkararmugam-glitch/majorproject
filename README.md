# Solar PV Prediction — Part A

Data integrity layer and solar PV prediction layer for *Agentic AI-Based Renewable
Energy Prediction and Evidence-Grounded Decision Support System*.

Part A produces every number. Its only external surface is `src/predict.py`, which
returns a `PredictionResult` (see `src/contracts.py`, frozen).

## Canonical schema (any PV dataset)

Every module below ingestion uses canonical column names (`src/schema.py`):

| canonical | unit | required |
|---|---|---|
| `timestamp` | local time | yes |
| `power` | W | yes |
| `irradiance` | W/m² | yes |
| `module_temp` | °C | no |
| `ambient_temp` | °C | no |
| `wind_speed` | m/s | no |

A dataset's own names live only in the alias table (`src/schema.py`) and in that dataset's
confirmed `ColumnMapping` (bundled file: `configs/hit_2010_mapping.json`; uploads:
`artifacts/models/<site>/column_mapping.json`). `detect_schema` **proposes** a mapping from
aliases plus value plausibility; an ambiguous slot (e.g. GHI and POA both present) stays
unassigned until a person chooses. `src/units.py` detects kW/MW, °F/K, km/h/mph and kW/m²
from the column name or the value range, with the evidence (min/max/mean), and refuses to
convert until the conversion is confirmed. Other columns are auxiliary: audit and leakage
detection only, never features. Missing optional columns give a reduced feature set,
recorded in model metadata, and are never imputed. `src/profiler.py` profiles a new file and
states what it can be used for. Results on synthetic variants of the 2010 file:
`artifacts/schema_generalization.md` (`python scripts/run_schema_checks.py`).

The clean parquet is persisted in the dataset's own column names, so the 2010 file is
byte-identical to the pre-refactor one (md5 `efb0ff7d55f23b4dc0f4fcf956421916`).

## Validity domain

Two different things:

- **Physical bounds** (constants in `src/config.py`): what *can* occur. They drive
  `bound_violation` flags and `PHYSICALLY_INCONSISTENT`.
- **Derived domain** (data): what the model has *seen* — per-feature min/max of a site's
  trainable rows, stored in the cleaning report and in every model sidecar
  (`validity_domain`). Irradiance below the derived minimum returns `in_domain = False`
  with reason `gt_below_100` (the enum value is frozen; the threshold is not).

For the 2010 file the derived minimum is **100.0113 W/m²**: the source file is pre-filtered
there, so dawn, dusk, night and heavy overcast are absent and total daily energy **cannot**
be computed. A dataset that does contain night rows gets a warning in its cleaning report:
near-zero-power rows are trivially predictable and inflate R².

## Data

`data/raw/Solar PV HIT-data.xlsx`, sheet `HIT`: 18,581 rows, 10-minute daylight
samples, 2010-01-01 → 2010-12-31, single HIT module `S20_REV205`.

Known gaps (detected by `src/validate.py`, recorded in `cleaning_report.json`):

- 2010-07-12 → 2010-07-31 missing (20 days; July has 11 days only)
- 2010-09-06/07, 2010-09-30, 2010-12-10 missing (341 days observed in total)
- 177 intra-day gaps > 20 min. Because the file is pre-filtered at Gt ≥ 100, an
  intra-day gap may be a sub-threshold irradiance dip rather than a logger outage.
- 171 rows with Isc/Voc/Ipmax/Vpmax/Pmax all null (I-V tracer outage, 11 days)

## Leakage exclusions (RULE 1)

Leakage is **detected from the data** (`src/leakage.py`), not listed by hand. A column is
flagged when any of four rules holds: (1) |r| with power ≥ 0.99; (2) a pair's product
reconstructs power (r ≥ 0.999 *and* median error ≤ 2 %, so a merely proportional product
such as Isc × Voc, off by the fill factor, is not flagged); (3) the same for a pair's sum;
(4) an identical missing-value pattern to power.

Irradiance is never a candidate (`src.leakage.NEVER_LEAKAGE`): it is the physical driver, and a clean plant's power
tracks it at r ≥ 0.99. Flagging it once excluded the only input of irradiance-only files, so zero features reached
sklearn ("at least one array or dtype is required"). A fit now never sees zero rows or features:
`src.models.EmptyTrainingSet` names the stage that emptied the frame first.

On the 2010 file it flags exactly the four electrical columns, measured in the same I–V
sweep as `Pmax`:

| column | r with Pmax | rules |
|---|---:|---|
| Ipmax | 0.9979 | correlation, product (Ipmax × Vpmax), missingness |
| Isc | 0.9974 | correlation, missingness |
| Vpmax | −0.544 | product, missingness |
| Voc | 0.097 | missingness only |

Flagged columns stay in the clean file for audit but are **never** model features. A
person may override a flag explicitly (`ColumnMapping.acknowledge_not_leakage`), and the
override is recorded. `src/features.assert_no_leakage` raises (`LeakageError`, not
`assert`, so `-O` cannot disable it) on the target, on any detected column, and on any
column outside the feature vocabulary. Permitted features: the canonical environmental
inputs present, plus features derived from them and from `timestamp`.

Dropped columns are found the same way: constant auxiliary columns (`module`,
`ModuleYear`) and columns equal to a calendar part of the timestamp (`ModuleMonth`). No
degradation analysis is possible (one module, one year).

## Cleaning: flag, never delete

`src/clean.py` keeps every row and adds `quality_flag` and `is_trainable`. Rules:
`null_target`, `bound_violation:<col>`, `ratio_high` / `ratio_low`
(temperature-conditioned Pmax/Gt, MAD z-score, plus hard cap ratio > 0.30),
`temp_inversion_midday` (hours 10–16 only; 06–08 inversions are physical),
`stuck_sensor` (≥ 3 environmental channels frozen simultaneously; repeated
integer `Pmax` values are expected and ignored). `Pmax` is never imputed.
`Pmax` is whole-watt quantised: irreducible MAE floor ≈ 0.25 W.

## Prediction interface (Part B's only entry point)

```python
from src.predict import (predict_conditional, predict_forecast, predict_historical,
                         predict_dayahead, predict_day_profile, format_energy)
r = predict_conditional(gt=800, temp_mid_avg=50, tamb=35, ws=2, timestamp=None)   # what-if
r = predict_forecast(history_df, horizon_minutes=30)                               # 10 / 30 / 60
r = predict_historical(datetime(2010, 4, 12, 12, 0))
r = predict_dayahead(datetime(2026, 11, 20, 12, 0))          # forecast weather; naive = site time UTC+5:30
df = predict_day_profile(date(2026, 11, 20)); print(format_energy(df))
```

Every result carries `weather_source` (`measured` | `reanalysis` | `forecast`). `measured` covers
on-site sensors and user-supplied values of that kind.

Each returns a frozen `PredictionResult` (`src/contracts.py`). Out-of-domain input never
raises; it returns `in_domain=False` plus `ood_reasons`; in-domain results carry `[none]`.
Predictions are clipped to [0, 300] W. With a timestamp the time-aware model is used; without one,
the environment-only model. Both active conditional models are non-solar (`conditional_env_time`,
`conditional_env`).

**Error estimate: three states.** `predicted_pmax` is `Optional[float]`.

| State | `predicted_pmax` | `expected_mae` / `prediction_interval` | `expected_mae_extrapolated` |
|---|---|---|---|
| In domain | number | CV MAE and 90% split-conformal interval for the input's irradiance regime | `False` |
| Soft OOD only | number | the same figures for the **nearest validated regime**: usable, but not validated for this input | `True` |
| Any hard reason | **`None`** | `None` / `None`: no number at all, so Part B cannot report one by accident | `False` |

The hard rule applies in all five functions: `predict_conditional`, `predict_forecast`,
`predict_historical`, `predict_dayahead` and `predict_day_profile` (where hard hours are NaN). A
day-ahead weather failure also returns `predicted_pmax=None`.

**Decision signals are structured fields; `notes` is prose for humans only.**

| Field | Meaning |
|---|---|
| `in_domain`, `ood_reasons` | domain verdict and reason codes (tiered below) |
| `expected_mae_extrapolated` | `True` ⇒ the error figures were borrowed from the nearest validated regime (soft OOD) |
| `used_fallback`, `fallback_reason` | `True`, `"insufficient_history"` when a forecast's 50-min lag window is incomplete and plain persistence was returned instead of the model; `True`, `"weather_unavailable"` when a day-ahead call could not get forecast weather (prediction is NaN, nothing raised) |
| `weather_source` | `measured` / `reanalysis` / `forecast`; for gridded sources the error figures are Tier 2 (see below) |
| `in_sample` | historical mode: `True` if that day was used for training (reconstruction is optimistic) |
| `measured_actual_available`, `observed_pmax` | historical mode: whether a measurement exists, and its value; `False` ⇒ the output is a reconstruction, never a measurement |

### OOD reason tiers (`contracts.SOFT_OOD_REASONS` / `HARD_OOD_REASONS`)

| Tier | Reasons | Meaning |
|---|---|---|
| **Soft** | `gt_above_training`, `temp_out_of_training`, `ws_out_of_training`, `multivariate_outlier`, `site_not_validated` | Outside training coverage. `site_not_validated`: a day-ahead request for a location more than 25 km from the inferred site, or a different tilt/azimuth. The prediction may be fine, but its error is unvalidated. Examples: Gt between the training maximum (~1100) and 1500 W/m²; a module at 75 °C, which is physically ordinary and flagged only because training never reached it. `multivariate_outlier` = unusual but physically possible combination. |
| **Hard** | `gt_below_100`, `physically_inconsistent` | Reject. Below the validity domain, or an input that cannot occur: a value outside the physical plausibility bounds (Gt > 1500 W/m², module temperature outside −10–90 °C, ambient outside −10–60 °C, wind outside 0–40 m/s), or a sunlit module colder than the air at Gt ≥ 400 W/m² (no trainable row shows this). When the multivariate check fires on such an input it reports `physically_inconsistent`, not `multivariate_outlier`. |

**Why 1500 W/m² for Gt:** cloud-edge enhancement on a tilted plane can briefly push irradiance
above 1400 W/m², so 1500 is the edge of physical possibility rather than an impossibility. The same
bound (`CFG.GT_BOUNDS`) is used by cleaning, which is unaffected: the data never exceeds 1100.

Only API misuse raises (an untrained horizon, an empty history, a timestamp not in the dataset).

Terminal check: `python scripts/run_pipeline.py predict conditional --gt 50 --temp 25 --tamb 20 --ws 1`

## Gap-fill: reconstructed Pmax (model output, NOT measurements)

`python scripts/run_pipeline.py reconstruct` writes `data/processed/reconstructed_pmax.csv`. It
has one row for each of the 171 null-target rows (I-V tracer outage) with: the input features,
`reconstructed_pmax`, the interval, `expected_mae`, the domain verdict, and
`source = "model_reconstruction"`. **These are model reconstructions, not measurements.** They are
deliberately not merged into `clean_dataset.parquet`, which keeps those targets missing.

## Scope decisions

- **No sequence models (LSTM / GRU / TCN).** This is deliberate. They would cost substantial
  development and tuning time for a likely small gain at 10–60 min horizons, where tree ensembles on
  explicit lag/ramp features already beat clear-sky-index persistence. The 13k-origin dataset is also small for
  deep sequence models.
- **Solar geometry comes from an inferred site.** The data has no coordinates. They were inferred
  (see the day-ahead section below) and every value in `src/config.py` is marked *inferred from
  data, not supplied*.
- **No degradation analysis.** There is one module and one year.

## Day-ahead extension (Tiers 1–3)

| Tier | Weather input | Measurable on 2010 data? |
|---|---|---|
| 1 | on-site measured | yes |
| 2 | ERA5 reanalysis (Open-Meteo archive) | yes: `scripts/run_tier2_experiment.py` |
| 3 | live forecast (Open-Meteo forecast) | no: `predict_dayahead`; Tier 2 is its **lower bound** |

Full results: `artifacts/dayahead_extension.md` and `artifacts/site_inference.md`.

**Inferred site** (`src/site_inference.py`, `scripts/run_site_inference.py`): **28.5° N, 77.25° E,
tilt 33°, azimuth 180°; `Gt` is plane-of-array; `time` is local standard time UTC+5:30.**

- Geometry: modelled clear-sky irradiance is fitted to the clear-day envelope of Gt. This fixes
  the clock-time-to-solar-noon offset and the tilt, and rules out GHI. It leaves latitude between
  28° and 36°, because latitude and tilt trade off.
- Clock time only fixes longitude − 15° × UTC offset. The UTC offset and the final location were
  chosen by correlating ERA5 day-to-day weather anomalies with the measured record (r = 0.69 for
  irradiance and 0.94 for temperature at the chosen point).
- Uncertainty: latitude 27.5–29.0°, longitude 76.2–77.8°, tilt 25–41°.

**Weather providers** (`src/weather.py`): `MeasuredProvider`, `ReanalysisProvider` (ERA5) and
`ForecastProvider`. All three return `time, Gt, Tamb, WS, Temp_Mid_avg`.

- Responses are cached in `data/interim/weather_cache/`, keyed by provider, coordinates, date
  range and, for forecasts, the issue date.
- Open-Meteo hourly values are means over the preceding hour. Each one is stamped at the midpoint
  of its hour; at UTC+5:30 that falls on a whole local hour.
- **Open-Meteo returns horizontal irradiance, so it is transposed to the array plane with pvlib**
  (isotropic sky model, ERA5's own diffuse/direct split, albedo 0.2). This changes the quantity
  itself, not just its units, and its error is part of Tier 2.
- **`Temp_Mid_avg` is estimated, not fetched.** No weather API provides module temperature. The
  Faiman model was chosen on dev days; its error against measured 2010 module temperature is
  3.1 °C MAE on held-out days.

**`predict_dayahead`**:

- Uses the hourly forecast interval that contains the target time.
- Sets `mode=FORECAST`, `weather_source="forecast"`, and `horizon_minutes` = lead time from now.
- Takes `expected_mae` and the interval from the **Tier 2 per-regime figures** (regime = forecast
  Gt) stored in the model sidecar, always with `expected_mae_extrapolated=True`.
- **Resolves the location through the site registry.** A registered site (within 25 km, tilt and
  azimuth within 5°) uses its own model. An **unregistered** location uses the **PVWatts physics
  model**, and says so in `model_name="pvwatts_physics"` and the first note: "PHYSICS FALLBACK". This
  needs `rated_capacity_w`; without it no prediction is made (`fallback_reason="no_model_for_site"`).
  `force_physics=True` requests physics explicitly.
- At an unregistered location `expected_mae` and the interval are **floored at the trained model's
  worst Tier 2 band** (scaled by capacity), so an unvalidated location never reports a smaller error
  than the inferred site.
- Uses **uncorrected** ERA5 Tier 2 figures. The ERA5 bias correction (below) is never applied
  here: it does not transfer to the forecast API.
- Forecast Gt < 100 W/m² gives `in_domain=False`, `gt_below_100` and `predicted_pmax=None`.
- At another longitude the model is fed the equivalent site clock (same solar time).

**`predict_day_profile`** returns one row per forecast hour. Its energy total sits in
`df.attrs["energy"]` together with its exclusion statement, and `format_energy` prints the two
together. **The energy total excludes every hour with forecast irradiance below 100 W/m²**
(dawn, dusk, night, heavy overcast), so the true daily energy is higher.

**Model variants:**

- **Conditional: active models have no solar features (decision).** The solar variant showed no
  held-out gain (4.68 vs 4.67 W). Gt is already plane-of-array, and the variant would add pvlib to
  the inference path for nothing. `conditional_env_solar` and `_env_time_solar` stay on disk for
  the record.
- **Forecast: solar variants are kept** where they pass `predict.promotion_decision` (lower mean CV
  MAE **and** a win on a strict majority of paired CV folds; the test set is not used).

**Tier 2 extras** (`artifacts/dayahead_extension.md`, sections 6–7):

- A monthly ERA5 irradiance correction is fitted on training days only. It splits the
  Tier 1 → Tier 2 gap into a **systematic** part (removable by site calibration) and a
  **random** part. **It is reanalysis-only: it does not transfer to the forecast API and is not
  used in `predict_dayahead`.**
- A neighbouring-grid-point sensitivity check bounds the optimism from choosing the coordinates
  partly by ERA5 agreement.

## Cold start: physics model, learning curve, per-site training

**Physics model** (`src/physics_model.py`, `predict_physics`): PVWatts from the site specification
alone, with **no training data**. It reuses the existing pvlib chain in `src/solar.py`:
1. solar position;
2. GHI transposed to the plane of array (skipped when `irradiance_is_poa=True`);
3. Faiman cell temperature;
4. `pvlib.pvsystem.pvwatts_dc`.

It returns the same `PredictionResult` (`model_name="pvwatts_physics"`, `model_version` = the pvlib
version) and applies the same domain rule (Gt < 100 W/m² gives `gt_below_100` and no number).

**Validation on 2010** (`python scripts/run_pipeline.py physics`) uses measured weather and an
**assumed 205 W capacity** (from the module designation S20_REV205; capacity is not in the data):
- **Test MAE 8.08 W vs 4.68 W for the trained model** (+73 %).
- Capacity sensitivity: ±10 % gives 15.1 W at −10 % and 8.2 W at +10 %.
- Per-band errors are stored in `artifacts/models/hit_2010/pvwatts_physics.json` and are the source of `expected_mae` for physics.
- Physics is a baseline row in every Task A table of `model_comparison.md`.

**Learning curve** (`python scripts/run_pipeline.py learning-curve`, `artifacts/learning_curve.md`):
- The conditional model is refitted on contiguous blocks of 1 week to 1 year, each started at four seasons (Jan, Apr, Jul, Oct).
- Every block is scored on the fixed held-out test days, with physics as the zero-data anchor.
- **The trained model beats physics on average from 3 months of history** (and from every start season at 3 months).

**Site registry** (`src/registry.py`):
- Models live in `artifacts/models/<site_id>/`, alongside `site.json` (coordinates, tilt, azimuth, capacity, UTC offset).
- The 2010 site is `hit_2010`.
- `load_model(name)` keeps working (default site, plus a fallback to the old flat layout); `migrate_legacy()` moves old files in.

**Per-site training** (`src/site_training.py`, `train_site_models(df, site_id, site_metadata)`;
CLI `scripts/train_site.py`) runs the existing pipeline on another plant's data: clean, features,
whole-day hold-out, per-task CV, comparison, evaluation and persistence.
- It refuses below **14 days** of usable history.
- Below **90 days** it trains but warns, citing the learning curve.
- Every site model's validity domain (training ranges, Mahalanobis reference, regime errors) comes from that site's own data.

In the dashboard, a *different site* upload now **offers** to train a site model, showing the
expected accuracy for that much history, or to use the physics model straight away. A sidebar
selector picks the site model, and every prediction names the model it used.

## Part B — knowledge base and retrieval (`src/rag/`)

Documents live in `data/knowledge_base/<family>/` (families `A_generation_physics` … `G_india`),
each with a `sources.csv` row (title, publisher, year, url, tier, family). The PDFs themselves are
not tracked. `python scripts/check_kb.py` checks metadata and extractability;
`python scripts/build_kb.py` builds or updates the index incrementally — only new or changed
documents are processed (extraction, chunks and embeddings are cached by content hash).

| Stage | Module | Choice |
|---|---|---|
| Extraction | `extract.py` | pdfplumber, per page (citations point to a page); < 200 chars/page = scanned, rejected loudly |
| Cleaning | `clean_text.py` | running headers/footers (odd/even pages), page numbers, ToC lines, bibliographies, line-break hyphens removed; numbers and units kept |
| Chunking | `chunk.py` | 512 tokens (embedder's tokenizer) with 64-token overlap, paragraph-first, never mid-sentence, section heading kept |
| Embedding | `embed.py` | `BAAI/bge-small-en-v1.5`, local; exact cosine search over a normalised numpy matrix on disk (~2.5 MB) |
| Retrieval | `retrieve.py` | dense top-20 + BM25 top-20, Reciprocal Rank Fusion (k = 60) |
| Reranking | `rerank.py` | `BAAI/bge-reranker-base` cross-encoder, top 5; logit and probability kept as a confidence signal |

Retrieval evaluation (`python scripts/eval_retrieval.py`, 25 questions,
`artifacts/retrieval_eval.md`), MRR on original / pooled labels: dense 0.479 / 0.649, BM25
0.487 / 0.618, hybrid 0.542 / 0.687, hybrid + MiniLM rerank 0.609 / 0.785, hybrid + bge rerank
0.583 / 0.792. The two rerankers are statistically indistinguishable at 25 questions; MiniLM is the
default because it is ~6x faster (about 1.1 s vs 7.0 s per query on CPU). Reranking gains over
hybrid point in the right direction but their 95 % bootstrap intervals include zero.

Extraction is column-aware for documents where at least 10 % of pages have a two-column layout (5 of
the 12: the LFM and Jordan & Kurtz papers, the Fraunhofer slides, IRENA, NISE); pdfplumber's line
order interleaves the two columns otherwise.

## GridMind knowledge copilot (RAG module, `gridmind_rag/`)

A decision-support assistant that answers questions about operating procedures, equipment manuals, a compliance
guide, an internal standard and a glossary for solar, wind, BESS, substation, grid and thermal assets, with a
citation on every sentence, a confidence score, abstention with an escalation path, and
`requires_human_approval` on anything touching safety or equipment state. It never operates equipment: no code path
calls an actuator or control API. The 30 knowledge documents and the 5 red-team documents are **synthetic**, written
for this project (fictional equipment and regulator); they are not real SOPs or regulations.

Quickstart (mock first: no API key, no network; outputs labelled MOCK):

```bash
python -m gridmind_rag.cli build-index                                   # local bge-small embeddings + BM25
python -m gridmind_rag.cli ask "How long is a switching programme valid?" --mock
python -m gridmind_rag.cli eval-run --profile lean --mock                 # pipeline test, results/rag/mock/
```

Live: set `OPENAI_API_KEY` as an environment variable (or `GRIDMIND_BASE_URL`, `GRIDMIND_MODEL` and
`GRIDMIND_API_KEY_ENV` for any OpenAI-compatible provider), then drop `--mock`. The code reads environment
variables only: `.env.example` lists the names, and a `.env` file is git-ignored but not loaded automatically. Check the cost
first with `python -m gridmind_rag.cli eval-estimate --profile lean`. Calls are cached on disk, rate-limited and
capped per question and per day; an interrupted evaluation resumes where it stopped.

API (`uvicorn api.main:app`):

```bash
curl -s -X POST http://127.0.0.1:8000/rag/ask -H "Content-Type: application/json" \
  -d '{"query": "What does alarm E-204 mean on the HX-250?", "asset_context": "solar", "include_trace": false}'
curl -s http://127.0.0.1:8000/rag/trace/<trace_id>        # full trace of one answer
curl -s "http://127.0.0.1:8000/rag/sources/SOP-PTW-01%231" # a cited chunk with provenance
curl -s -X POST http://127.0.0.1:8000/rag/reindex           # localhost only, or X-Admin-Token
curl -s http://127.0.0.1:8000/rag/health
```

**Reference collection (real published PV reports, off by default).** The 12 real reports in `data/knowledge_base/`
(IEA PVPS, NREL, Sandia, Fraunhofer ISE, IRENA, NISE; listed in `sources.csv`, PDFs not tracked) can be searched as a
second collection, kept separate from the synthetic one: citations name the page (`[T13-21 p.14#2]`) and are labelled
as real published sources, and a report never counts as an approved procedure.

```bash
python -m gridmind_rag.cli build-index --collection reference      # incremental; progress and ETA per file/batch
python -m gridmind_rag.cli ask "What soiling losses does IEA PVPS report?" --include-reference --mock
python -m gridmind_rag.cli eval-build --collection reference       # DRAFT eval set + automatic support review
python -m gridmind_rag.cli eval-retrieval --collection reference   # reviewed questions only -> results/rag/reference/
python scripts/gridmind/compare_reference_retrieval.py             # old (Ask page) vs new retrieval, side by side
```

Set `GRIDMIND_INCLUDE_REFERENCE_CORPUS=1` to let the Copilot use it. Its 40 draft eval questions
(`data/eval_rag/reference_draft.jsonl`) await review: list approved ids in `data/eval_rag/reference_reviewed_ids.txt`
and rebuild; until then reference retrieval is not yet measured (`--draft` runs a labelled pipeline check only).

The Streamlit app (`powershell -ExecutionPolicy Bypass -File scripts/dev.ps1`, http://localhost:8501) has a **Knowledge Copilot** page and a **RAG Evaluation** page, which reads `results/rag/` and `data/eval_rag/` at load time and shows "Not measured" until a live run has written its results; `gridmind_rag.tool.make_tool()` wraps the service as a
LangChain tool (`scripts/gridmind/tool_example.py`).

| Path | What |
|---|---|
| `data/knowledge/`, `data/knowledge_poisoned/` | synthetic corpus; red-team documents (indexed only with `--include-poisoned`) |
| `gridmind_rag/` | ingestion, chunking, index, hybrid retrieval, LLM client, LangGraph graph, verification, safety, service |
| `gridmind_rag/evaluation/` | eval set build and review, retrieval eval, ablation runs, metrics, calibration, red team, docs |
| `data/eval_rag/` | 120-item synthetic eval set, its source YAML and the review report (items await author review) |
| `data/knowledge_base/` | real published PV reports (reference collection; PDFs untracked, `sources.csv` tracked) |
| `gridmind_rag/reference.py`, `gridmind_rag/collection.py` | reference PDF loader (page/paragraph chunks), collection router |
| `results/rag/` | real results (tracked), one folder per collection (`reference/` for the real reports); `results/rag/mock/` and `results/rag/reference/draft/` are git-ignored |
| `api/routes/rag.py`, `api/rag_middleware.py`, `app/app_pages/copilot.py` | API routes, request ids/CORS/rate limit, UI page |
| `docs/RAG_ARCHITECTURE.md`, `docs/RAG_EVALUATION.md`, `docs/RAG_LIMITATIONS.md` | design, generated results, limits |

Checks: `python -m scripts.gridmind.check` (ruff, secret scan, GridMind tests) and
`python -m scripts.gridmind.verify_claims` (every decimal number in the RAG docs traces to `results/rag/`).

## Project structure

```
src/        all logic (contracts, config, cleaning, features, models, evaluation, solar, weather,
            site inference, Tier 2, physics_model, learning_curve, registry, site_training,
            predict = Part B's only entry point)
scripts/    CLI: run_pipeline.py, run_checkpoint.py 1-5, run_site_inference.py, run_tier2_experiment.py,
            train_site.py
tests/      pytest suite
artifacts/  model_comparison.md, dayahead_extension.md, site_inference.md, learning_curve.md,
            figures/ (tracked); models/<site_id>/ and results/ (untracked, reproducible)
data/       raw / interim (incl. weather_cache) / processed (untracked)
```

There are no notebooks. Every figure is written to `artifacts/figures/` and every result to
tracked markdown by the CLI.

## Dashboard (Streamlit)

**The only way to run it** (one address, always the same):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/dev.ps1     # Windows PowerShell
```

```bash
bash scripts/dev.sh                                          # bash / Git Bash
```

Either script stops whatever holds port 8501 (a stale Streamlit from an earlier run), starts Streamlit once and prints
one line: `http://localhost:8501`. The port comes from `.streamlit/config.toml`; never pass `--server.port` and never
start a second instance. If 8501 cannot be freed the script names the process holding it and exits instead of moving
to 8502. With `runOnSave`, saving any file under `app/` or `src/` reloads the open tab: no restart, no new link.

Physics comparators (clear-sky detection, a single-diode model fitted from the record's own I–V columns, an
incidence-angle modifier; never a feature of any trained model): `python scripts/physics_extended.py SITE_ID` writes
`artifacts/sites/<site_id>/physics/physics_models.md`. Why no fourth model family: `docs/related_work.md`.

Before a demo, render every page under every state headlessly (no uncaught exception, nothing caught by the failure
net):

```bash
python -m pytest tests/test_smoke_matrix.py tests/test_static_sweeps.py -q
```

A presentation layer over `src/`: it imports the pipeline's functions and re-implements none of
them. It needs the trained models and `data/processed/` from the CLI stages above. It is organised around what
someone is trying to do, in three zones (`st.navigation` sections):

```
ASK          app/app_pages/ask.py          one conversation; the router decides what runs. Each sentence carries a
                                           provenance badge, its evidence opens beneath it, and the full trace opens
                                           in a drawer on that answer (Escape closes it). There is no trace page.
WORKSPACE    app/app_pages/sites.py        registry, validity domain, add a site (train / physics / estimate with no
                                           data), day-ahead and day profile for a site
FORECAST     app/app_pages/forecast.py     the row-level schedule: replay (predicted, 90 % conformal interval, actual,
                                           residual, status inside / outside / no prediction / no interval) or live
                                           (forecast weather, tier per row, no outcome and no expected error); a
                                           hypothetical what-if that is never archived; click a row for its provenance
             app/app_pages/data.py         upload, detect-and-correct summary, three-tier gate, cleaning report, EDA
             app/app_pages/models.py       per site: models in use, comparison, baselines, stratified metrics,
                                           interval coverage, what-if and short-horizon replay
             app/app_pages/knowledge.py    documents by family, chunk counts, a retrieval probe, known gaps
ASSURANCE    app/app_pages/evaluation.py   Phase 7 results, read only; sealed until the grading sheet is scored
             app/app_pages/limitations.py  the list GET /limitations serves (the same function)
             app/app_pages/runlog.py       what ran, when, against which commit, with what budget
(hidden)     /states                       previews of every designed empty, refused and failure state
app/components/                            ui (badges, tiles, cards, footers, status strip), answer, prediction_card,
                                           states, tools, artifacts (cached reads + provenance), fmt (numbers)
app/theme.py                               the token dictionary, the generated theme files, inject_css()
```

**Themes.** One token dictionary in `app/theme.py`, keyed by semantic name (`surface`, `accent`, `prov_doc`,
`state_refused`, ...). No page or component contains a colour value. Switching is one config value:
`[theme] base` in `.streamlit/config.toml` (`app/themes/emerald.toml`, the default, `daylight.toml` or
`graphite.toml`); the app's custom properties read the same value. After editing a token, run
`python -m app.theme` to regenerate the theme files. Inter for the interface and JetBrains Mono for numbers are
loaded from Google Fonts. A refusal is slate, never red; red is kept for genuine technical failures.

**One status surface.** The sidebar strip shows site, model version, corpus version, LLM calls left and the Ask
mode, on every page. A limitations line with a link to the canonical list closes every page.

**Upload gate.**
1. **Schema invalid:** missing columns, wrong dtypes, or unparseable/duplicate timestamps. Everything downstream is disabled, and each failing column is listed.
2. **Different site:** the `module` identifier differs from the trained module, the monthly mean Gt profile correlates below `SITE_GT_PROFILE_MIN_CORR` (0.90), or fewer than 3 months overlap. Cleaning and EDA still run. The 2010 models are not used; instead the page offers to train a model for this site, or to use the physics model with the plant's capacity, tilt and azimuth.
3. **Same site:** the full pipeline runs.

**Prediction card.** The three states look different on screen:
- **In domain:** shown normally.
- **Soft OOD:** shown with a caution, and the error estimate is marked unvalidated.
- **Hard OOD:** no number at all.

The day-profile energy total is always shown with its exclusion statement (`src.predict.format_energy`).

Ask is the default page. Live chat needs `GEMINI_API_KEY`; cached questions cost nothing.
"Cached answers only" (on the Ask page) is off by default; switch it on while grading blind. While it is on, a
banner with the switch says so before any question is asked.

## HTTP API (FastAPI)

```bash
uvicorn api.main:app --reload            # from the project root; http://127.0.0.1:8000/docs
```

**Unauthenticated and intended for localhost.** uvicorn binds 127.0.0.1 by default; do not pass
`--host 0.0.0.0` or expose the service on a network. There is no authentication.

The API is additive: `api/` imports and calls `src/` and changes nothing in it. The dashboard does not use the
API; the two run side by side, so a stopped API cannot break the demo.

| Method | Path | What it returns |
|---|---|---|
| POST | `/predict/conditional`, `/forecast`, `/historical`, `/dayahead`, `/physics` | a serialised `PredictionResult` |
| POST | `/predict/day-profile` | hourly profile plus `energy: {wh, excludes, hours_counted, hours_excluded}` |
| POST | `/ask` | the full agent payload: answer, routing, evidence, claims and verdicts, confidence, abstention, trace |
| GET | `/sites`, `/sites/{site_id}` | geometry (inferred or supplied), validity domain, per-regime errors, horizons |
| GET | `/health`, `/budget`, `/limitations` | load state; today's LLM calls and reset time; constraints as data |

- **Out-of-domain input is HTTP 200.** The response has `in_domain: false` and the reason codes. On hard
  out-of-domain, `predicted_pmax`, `expected_mae` and `prediction_interval` are JSON `null`, never omitted and never 0.
- **An abstention is HTTP 200** with its code.
- **4xx means a malformed request.** 422 names the field; 404 is an unknown timestamp or site.
- **`/ask` is budgeted.** A question asked before is served from the cache for free. A new one needs a key (otherwise
  503 `no_api_key`) and enough of today's budget (otherwise 429 `daily_budget_exhausted`, with the numbers and the
  reset time). A language-model failure mid-run is a 503, never shown as an abstention.
- **Blind grading.** Held-out test questions get a 403 until the grading sheet is scored.
- **Safety.** The process cannot write to `artifacts/evaluation/`, and the API key is never logged or returned.

## Site estimation: plants with no data (post-evaluation extension)

`src/site_estimate.py` answers "how much will our plant generate?" from a location and a capacity (or panel area),
with no historical data. Dashboard: **Extension → Estimate a site**. API: `POST /estimate/site`.

- **Chain.** It geocodes the place name with Open-Meteo; an ambiguous name returns candidates instead of a guess, and
  "Pune, Maharashtra" narrows it. Weather comes from the Open-Meteo forecast (day or week) or a recent complete ERA5
  year (the typical year). Power uses the existing Faiman and PVWatts components, times (1 − system losses), and
  hourly power is summed into daily, monthly and annual kWh and specific yield.
- **No 100 W/m² cut-off.** `predict_physics` keeps that rule, which comes from how the 2010 file was filtered. This
  path runs over every hour of the day, bounded only physically.
- **Assumptions beside the number.** Every default used (tilt, azimuth, efficiency, losses, temperature model,
  albedo, clock, weather year) is listed with its value.
- **Honest accuracy.** The estimate is unvalidated. `expected_accuracy` quotes the physics model's measured 8.08 W MAE
  at the 2010 site with measured weather, and the 4.6× degradation seen with modelled irradiance. `caveats` say it is
  for planning, not settlement.
- **Not an agent tool.** The router's action space is part of the evaluated system. No pipeline file changed:
  `tests/test_api.py` checks every `src/` file against the run commit `fe35867`.

## Running

```bash
pip install -r requirements.txt
python scripts/run_pipeline.py clean      # raw -> data/processed/{clean_dataset.parquet, cleaning_report.json}
python scripts/run_checkpoint.py 1        # cleaning summary + assertions
python -m pytest -q
```

## Status

| Section | Status |
|---|---|
| 4 contracts, 5 scaffold, 6 config | done |
| 7 ingest, 8 validate, 9 clean | done — Checkpoint 1 |
| 10 EDA, 11 features (conditional) + splits, 12 Task A | done — Checkpoint 2 |
| 11.3 forecast lags, 12 Task B | done — Checkpoint 3 |
| 13 predict | done — Checkpoint 4 |
| Close-out: forecast baselines, censoring diagnostic, structured signals, OOD tiers, gap-fill | done |
| Day-ahead extension: site inference, solar features, weather providers, Tier 2, `predict_dayahead` | done — Checkpoint 5 |

```bash
python scripts/run_pipeline.py eda        # artifacts/figures/*.png + eda_findings.md
python scripts/run_pipeline.py train-a    # ~3 min; artifacts/model_comparison.md, artifacts/models/conditional_*
python scripts/run_checkpoint.py 2
python scripts/run_pipeline.py train-b    # ~5 min; artifacts/models/forecast_h{10,30,60}
python scripts/run_checkpoint.py 3
python scripts/run_checkpoint.py 4        # prediction interface demo incl. out-of-domain calls
python scripts/run_pipeline.py reconstruct  # data/processed/reconstructed_pmax.csv (171 rows)
# day-ahead extension (needs network once; responses are cached)
python scripts/run_site_inference.py                                   # artifacts/site_inference.{md,json}
python scripts/run_pipeline.py train-a --feature-set env_solar env_time_solar
python scripts/run_pipeline.py train-b --forecast-set lags_solar
python scripts/run_tier2_experiment.py                                 # artifacts/results/tier2.json
python scripts/run_checkpoint.py 5                                     # live predict_dayahead demo
```

Forecast baselines are scored on the same folds as every model but are never selected:

- plain persistence `P(t)`
- **clear-sky-index persistence** `CSI(t)·E(tod(t+h),m)` with `CSI(t) = P(t)/E(tod(t),m)`
- climatology `C(tod(t+h),m)`

`E` is an empirical clear-sky envelope: a high quantile (90th or 95th, chosen by CV) of Pmax per
(10-min time-of-day, month) cell, smoothed over 3 adjacent bins. It needs no site latitude. `C` is
the cell median. Both are re-fitted inside each CV fold from that fold's training rows only. A
validation month absent from training uses the nearest training month. **Headline forecast skill
is quoted against whichever of the three simple baselines is best at that horizon**, and the
reference is named next to every skill figure.

Forecast metrics are computed on a censored set: origins whose target t+h is absent cannot be
scored, and those are mostly end-of-day ramp-downs (see `artifacts/model_comparison.md`).
Absolute forecast errors are optimistic; comparisons against the baselines stay fair.

Forecast lags are exact-timestamp lookups over [t-50 min, t]; an origin is used only if every sample in
that window and the target t+h exists, is on the same day and is unflagged. Gt(t+h) is never a feature.

Evaluation protocol: 15% of the days of every month are held out as whole days (the final test).
The CV scheme on the rest is **set per task** in `CFG.CV_SCHEME_BY_TASK`:

- **Conditional: day-blocked 10-fold.** Whole days, stratified by month, the same construction as
  the hold-out. The question is interpolation inside the operating envelope.
- **Forecast: month-blocked expanding window** (train months 1..k, validate k+1). The task really
  is predicting forward from the past.

The persisted model is chosen by mean CV MAE, never by test MAE.
