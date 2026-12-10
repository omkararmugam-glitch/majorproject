"""Single source of configuration for Part A.

No magic numbers anywhere else in the codebase: every threshold, path and
column list lives here. ``CFG`` is a frozen dataclass instance, so values
cannot be mutated at runtime.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

# Column vocabulary: every module below ingestion uses the CANONICAL names of src/schema.py.
# A dataset's own column names exist only in the alias table (src/schema.py) and in that
# dataset's persisted ColumnMapping (for the bundled 2010 file: DATASET_MAPPING_JSON).
# Leakage columns are no longer listed here: src/leakage.py detects them from the data.


@dataclass(frozen=True)
class Settings:
    """Immutable project settings. Access through the module-level ``CFG``."""

    # ---- paths --------------------------------------------------------------
    RAW_PATH: Path = PROJECT_ROOT / "data" / "raw" / "Solar PV HIT-data.xlsx"
    SHEET_NAME: str = "HIT"
    INTERIM_RAW_PARQUET: Path = PROJECT_ROOT / "data" / "interim" / "raw.parquet"
    CLEAN_PARQUET: Path = PROJECT_ROOT / "data" / "processed" / "clean_dataset.parquet"
    CLEANING_REPORT_JSON: Path = PROJECT_ROOT / "data" / "processed" / "cleaning_report.json"
    MODELS_DIR: Path = PROJECT_ROOT / "artifacts" / "sites"
    FIGURES_DIR: Path = PROJECT_ROOT / "artifacts" / "sites" / "hit_2010" / "figures"
    MODEL_COMPARISON_MD: Path = PROJECT_ROOT / "artifacts" / "sites" / "hit_2010" / "model_comparison.md"
    # reviewed, versioned confirmation of the bundled file's column mapping (detect_schema must
    # reproduce it exactly, otherwise the pipeline stops)
    DATASET_MAPPING_JSON: Path = PROJECT_ROOT / "configs" / "hit_2010_mapping.json"
    CLEAN_MAPPING_JSON: Path = PROJECT_ROOT / "data" / "processed" / "column_mapping.json"

    # ---- schema (canonical names, src/schema.py) -------------------------------
    TIME_COL: str = "timestamp"
    TARGET: str = "power"
    FEATURE_POOL: tuple[str, ...] = ("irradiance", "module_temp", "ambient_temp", "wind_speed")

    # ---- automatic leakage detection (src/leakage.py) ---------------------------
    LEAKAGE_CORR_THRESHOLD: float = 0.99   # rule 1: |r| with the target
    LEAKAGE_RECON_MIN_R: float = 0.999     # rules 2/3: reconstruction must track the target...
    LEAKAGE_RECON_RTOL: float = 0.02       # ...AND match it (median relative error), not just scale
    LEAKAGE_MIN_SHARED_NULLS: int = 10     # rule 4 needs at least this many missing target rows
    LEAKAGE_MIN_ROWS: int = 30             # minimum overlapping rows for any statistic
    LEAKAGE_MAX_PAIR_COLUMNS: int = 60     # pair search cap (C(60,2) = 1770 pairs)

    # ---- validity domain (RULE 3) ------------------------------------------
    # Two different things, deliberately kept apart:
    #  * PHYSICAL bounds (below, *_BOUNDS) say what CAN occur. Constants: physics, not data.
    #    They drive bound_violation flags and PHYSICALLY_INCONSISTENT (hard OOD).
    #  * The DERIVED domain says what the model has SEEN: per-feature min/max of a site's
    #    trainable rows, computed at cleaning/training time and stored in the cleaning report and
    #    model metadata. Irradiance below the derived minimum is GT_BELOW_DOMAIN (hard OOD). For
    #    the 2010 file (pre-filtered at Gt >= 100 W/m^2) it derives to 100.0113 W/m^2.
    # Rows at night / near-zero irradiance inflate R^2; cleaning warns when a dataset has them.
    NIGHT_IRRADIANCE_W: float = 20.0
    SAMPLING_MINUTES: int = 10
    FORECAST_HORIZONS: tuple[int, ...] = (10, 30, 60)

    # ---- gap detection ------------------------------------------------------
    INTRADAY_GAP_MINUTES: int = 20       # diff > this within a calendar day = gap

    # ---- physical plausibility bounds --------------------------------------
    # Gt upper bound 1500 W/m^2: cloud-edge enhancement on a tilted plane can briefly exceed
    # 1400 W/m^2, so 1500 is the edge of physical possibility, not an impossibility. Used by
    # cleaning (bound_violation) AND by the inference physical check: Gt in (training max ~1100,
    # 1500] is SOFT OOD (gt_above_training); Gt > 1500 is HARD (physically_inconsistent).
    RATIO_BOUNDS: tuple[float, float] = (0.10, 0.30)   # Pmax/Gt, before temperature conditioning

    # ---- cleaning: ratio anomaly rule (Section 9 step 5) --------------------
    RATIO_TEMP_BIN_WIDTH_C: float = 5.0  # binned-median reference of ratio vs Temp_Mid_avg
    RATIO_MIN_BIN_COUNT: int = 30        # bins thinner than this are merged into neighbours
    RATIO_MAD_THRESHOLD: float = 5.0     # |residual| / (1.4826*MAD) above this is flagged
    RATIO_HARD_MAX: float = 0.30         # efficiency above any silicon limit
    RAMP_LOOKBACK_STEPS: int = 2         # |dGt| over previous two steps
    RAMP_DGT_THRESHOLD: float = 100.0    # W/m^2 over the lookback = fast-changing cloud
    # Flag-rate guard. Above MAX_FLAGGED_FRACTION the report carries a WARNING (rate reviewed by a person);
    # above ABORT_FLAGGED_FRACTION cleaning aborts. The guard exists to catch a broken rule (wrong units,
    # wrong capacity, mis-mapped column), which flags a large share of rows. A full year of the 2010 file
    # flags 3.4 %, but short winter subsets of the same file flag 5.1-5.7 % (the MAD reference is fitted on
    # fewer, narrower-temperature rows); a single 5 % abort made a few months of history uncleanable.
    MAX_FLAGGED_FRACTION: float = 0.05   # warn above this
    ABORT_FLAGGED_FRACTION: float = 0.15  # abort above this

    # ---- cleaning: temperature inversion (step 6) --------------------------
    INVERSION_LEGIT_HOURS: tuple[int, ...] = (6, 7, 8)
    INVERSION_MIDDAY_HOURS: tuple[int, ...] = (10, 11, 12, 13, 14, 15, 16)

    # ---- cleaning: stuck sensor (step 7) -----------------------------------
    STUCK_SENSOR_COLUMNS: tuple[str, ...] = ("irradiance", "ambient_temp", "wind_speed", "module_temp")
    STUCK_SENSOR_MIN_COLUMNS: int = 3

    # ---- quantisation ------------------------------------------------------
    PMAX_QUANTUM_W: float = 1.0          # Pmax recorded in whole watts

    # ---- site & array geometry: INFERRED FROM DATA, NOT SUPPLIED ------------
    # The dataset records no coordinates. These values come from fitting modelled
    # clear-sky irradiance to the clear-day envelope of observed Gt
    # (src/site_inference.py; report: artifacts/site_inference.md). Clock time fixes only
    # (longitude - 15 x UTC offset); the UTC offset was chosen by ERA5 cloud correlation.
    # Result: 28.5 N, 77.25 E (ERA5-agreement region 27.5-29.0 N, 76.2-77.8 E), tilt 33 deg (25-41).
    GT_IS_POA: bool = True                    # INFERRED from data: Gt is plane-of-array, not GHI
    LINKE_TURBIDITY: float = 4.0              # clear-sky model turbidity (shape nuisance; scale fitted)
    GROUND_ALBEDO: float = 0.2
    CLEARSKY_MIN_W: float = 50.0              # clear-sky denominator floor for clearsky_index
    CLEARSKY_INDEX_CLIP: tuple[float, float] = (0.0, 1.5)
    AIRMASS_MAX: float = 40.0
    SITE_MATCH_KM: float = 25.0               # a day-ahead location farther than this = other site

    # ---- weather providers (Open-Meteo, no API key) ------------------------
    WEATHER_CACHE_DIR: Path = PROJECT_ROOT / "data" / "interim" / "weather_cache"
    OPEN_METEO_ARCHIVE_URL: str = "https://archive-api.open-meteo.com/v1/archive"
    OPEN_METEO_FORECAST_URL: str = "https://api.open-meteo.com/v1/forecast"
    WEATHER_TIMEOUT_S: float = 30.0
    WEATHER_RETRIES: int = 2                  # transient network/5xx/429 errors only
    WEATHER_RETRY_BACKOFF_S: float = 10.0
    FORECAST_MAX_DAYS: int = 7
    # Module-temperature models (Temp_Mid_avg is not a weather variable). Candidates are
    # scored on TRAINING days only; MODULE_TEMP_MODEL is the one chosen there.
    MODULE_TEMP_MODELS: Mapping[str, tuple] = field(default_factory=lambda: MappingProxyType({
        "sapm_module_open_rack_glass_glass": ("sapm_module", (-3.47, -0.0594)),
        "sapm_module_open_rack_glass_polymer": ("sapm_module", (-3.56, -0.0750)),
        "sapm_cell_open_rack_glass_glass": ("sapm_cell", (-3.47, -0.0594, 3.0)),
        "faiman_default": ("faiman", (25.0, 6.84)),
        "noct_45": ("noct", (45.0,)),
    }))
    MODULE_TEMP_MODEL: str = "faiman_default"   # chosen on dev days: MAE 3.02 °C (test 3.13), see tier2.json

    # ---- features ----------------------------------------------------------
    DAYS_PER_YEAR: float = 365.25
    MINUTES_PER_DAY: int = 1440
    RAMP_WINDOW_MINUTES: int = 30        # |dGt| window for ramping-vs-stable strata

    # ---- splits ------------------------------------------------------------
    HOLDOUT_DAY_FRAC: float = 0.15       # whole days per month held out as final test
    # a split's day starts at LOCAL SOLAR midnight, read from the record's own sun. Within this many hours of the clock's
    # midnight the sun is down (outside polar summer), so the calendar day already splits at night and is kept as is;
    # beyond it (a clock in UTC far from Greenwich) the day boundary moves by whole hours to solar midnight
    SOLAR_DAY_SHIFT_MIN_H: float = 3.0
    # the clock test's floor on its standard error (hours): solar noon read from a measured record carries minutes of
    # SYSTEMATIC error the day-to-day spread cannot show (the equation-of-time model, the night threshold on a tilted or
    # turned plane, the label of an averaged row), and a clock is only ever identified to the quarter hour anyway
    CLOCK_SYSTEMATIC_H: float = 5.0 / 60.0
    CV_MIN_TRAIN_MONTHS: int = 2         # expanding window: first fold trains on months 1..2
    # CV scheme PER TASK (explicit, not implicit):
    #  * conditional — "what is Pmax at these conditions?" is INTERPOLATION inside the operating
    #    envelope, so CV uses day-blocked K-fold: whole days, stratified by month, the same
    #    construction as the hold-out. Expanding-window CV would force extrapolation to unseen
    #    temperatures (trees cannot extrapolate), measuring a skill the task does not need.
    #  * forecast — the deployment task IS "trained on the past, predict forward", so it keeps
    #    month-blocked expanding-window rolling-origin CV.
    CV_SCHEME_BY_TASK: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({
        "conditional": "day_blocked_kfold",
        "forecast": "expanding_window",
    }))
    CV_KFOLD_SPLITS: int = 10            # day-blocked K-fold: same fold count as the expanding scheme

    # ---- models ------------------------------------------------------------
    MODEL_VERSION: str = "1.0.0"
    CONFORMAL_ALPHA: float = 0.10        # 90% split-conformal interval
    MAHALANOBIS_QUANTILE: float = 0.999  # multivariate OOD threshold on training data
    SIMPLE_MODEL_GAP_PCT: float = 5.0    # "within a few percent of the best"

    # ---- evaluation --------------------------------------------------------
    MAPE_MIN_PMAX: float = 20.0
    GT_REGIME_EDGES: tuple[float, ...] = (100.0, 300.0, 600.0, 900.0, float("inf"))
    TOD_EDGES_HOURS: tuple[int, int] = (10, 14)   # morning < 10 <= midday < 14 <= afternoon
    # PredictionResult.regime: low_irradiance < 300 <= mid < 600 <= high_irradiance (W/m^2)
    RESULT_REGIME_EDGES: tuple[float, float] = (300.0, 600.0)
    # Physical consistency (hard OOD): a sunlit module cannot be colder than the air.
    # In the clean data no trainable row has Temp_Mid_avg < Tamb at Gt >= 400 W/m^2.
    PHYS_INVERSION_MIN_GT: float = 400.0

    # ---- forecast baselines (Task B) ---------------------------------------
    CLIM_MIN_DENOMINATOR_W: float = 5.0  # CSI persistence falls back to plain below this E(tod(t))
    RAMP_THRESHOLD_WM2: float = 100.0    # |dGt over RAMP_WINDOW_MINUTES| above this = ramping

    # ---- physics model (PVWatts, zero training data) -------------------------
    # Rated capacity is NOT recorded in the dataset: 205 W is an ASSUMPTION read from the module
    # designation "S20_REV205". Sensitivity is reported at +/-10 % (src/physics_model.py).
    PHYSICS_TEMP_COEFF: float = -0.0035      # 1/°C, PVWatts default-class crystalline coefficient
    PHYSICS_CAPACITY_SENSITIVITY: tuple[float, ...] = (0.9, 1.1)

    # ---- site registry & per-site training ----------------------------------
    # The site the frozen Phase 7 evaluation ran on. A historical fact about THAT evaluation (its traces and grading
    # sheet rest on this site's cleaned record), not a default: no code path falls back to it for another site.
    FROZEN_EVALUATION_SITE_ID: str = "hit_2010"
    WARN_TRAIN_DAYS: int = 90                 # below this, train but warn (see learning_curve.md)

    # ---- learning curve (Task 3) --------------------------------------------
    LEARNING_CURVE_DAYS: tuple[int, ...] = (7, 14, 30, 61, 91, 182, 365)
    LEARNING_CURVE_START_MONTHS: tuple[int, ...] = (1, 4, 7, 10)

    RANDOM_SEED: int = 42

    # ---- Part B: knowledge base & retrieval (src/rag/) ------------------------
    KB_DIR: Path = PROJECT_ROOT / "data" / "knowledge_base"
    KB_PAGES_PARQUET: Path = PROJECT_ROOT / "data" / "processed" / "kb_pages.parquet"     # extraction cache
    KB_CHUNKS_PARQUET: Path = PROJECT_ROOT / "data" / "processed" / "kb_chunks.parquet"
    KB_EMBED_CACHE: Path = PROJECT_ROOT / "data" / "processed" / "kb_embeddings.parquet"  # keyed by chunk hash
    KB_INDEX_NPY: Path = PROJECT_ROOT / "data" / "processed" / "kb_index.npy"           # normalised float32 rows
    KB_INDEX_IDS: Path = PROJECT_ROOT / "data" / "processed" / "kb_index_ids.json"      # chunk id per row
    KB_INDEX_META: Path = PROJECT_ROOT / "data" / "processed" / "kb_index_meta.json"
    KB_REJECTED_JSON: Path = PROJECT_ROOT / "data" / "processed" / "kb_rejected.json"
    KB_MAX_DOCUMENTS: int = 40                 # scope cap (retrieval quality falls with low-relevance bulk)
    KB_MIN_CHARS_PER_PAGE: float = 200.0       # below this a PDF is treated as scanned -> rejected loudly
    KB_HEADER_FOOTER_SHARE: float = 0.5        # a top/bottom line on >= this share of pages is boilerplate
    KB_HEADER_FOOTER_MIN_PAGES: int = 4
    KB_TWO_COLUMN_MIN_SHARE: float = 0.10      # docs with >= this share of gutter pages get column-aware extraction
    EMBED_MODEL: str = "BAAI/bge-small-en-v1.5"
    EMBED_QUERY_PREFIX: str = "Represent this sentence for searching relevant passages: "   # bge query instruction
    # Default reranker: MiniLM. On the 25-question retrieval eval (column-aware index, 1,654 chunks) it is
    # statistically indistinguishable from bge-reranker-base (MRR 0.609 vs 0.583 original labels; bge-minus-MiniLM
    # 95% CI -0.150..+0.092) and ~6x faster (rerank p50 1.1 s vs 7.0 s per query, 20 candidates, CPU; an earlier
    # machine state measured 0.6 s vs 3.8 s). bge stays evaluated as the alternative.
    RERANK_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    CHUNK_TOKENS: int = 512                    # embedding-tokenizer tokens, heading included
    CHUNK_OVERLAP_TOKENS: int = 64
    CHUNK_MIN_TOKENS_BEFORE_HEADING: int = 120  # a new section heading starts a new chunk once this is filled
    RETRIEVE_K: int = 20                       # top-k from dense and from BM25, and fused candidates reranked
    RRF_K: int = 60                            # reciprocal rank fusion constant
    RERANK_KEEP: int = 5

    # ---- Part B: LLM synthesis, verification (src/llm.py, src/synthesize.py, src/verify/) -----
    # One provider (Gemini), FREE TIER: the model choice is QUOTA-CONSTRAINED, not chosen on quality alone.
    # gemini-3.8-flash allowed only 20 free requests/day (observed 2026-11-20); gemini-3.5-flash-lite was chosen by
    # the user from their AI Studio rate-limit page (2026-11-22) for its free quota: 450 requests/day.
    LLM_MODEL: str = "gemini-3.5-flash-lite"
    LLM_QUOTA_CONSTRAINED: bool = True
    LLM_DAILY_CALL_LIMIT: int = 450             # API attempts per Pacific day for LLM_MODEL (its free-tier quota)
    LLM_MIN_INTERVAL_S: float = 4.0             # minimum spacing between API attempts (free-tier per-minute limit)
    # No hidden reasoning (deterministic, cheap, auditable). gemini-3.5-flash-lite rejects thinking_budget=0 with
    # 400 INVALID_ARGUMENT; thinking_level=MINIMAL is accepted and produced 0 thinking tokens (probed 2026-11-22).
    LLM_THINKING_LEVEL: str = "MINIMAL"
    LLM_MAX_OUTPUT_TOKENS: int = 2048
    LLM_RETRIES: int = 1                        # transient 429/5xx only; 1 on the free tier (retries cost quota)
    LLM_RETRY_BACKOFF_S: float = 20.0
    LLM_CACHE_DIR: Path = PROJECT_ROOT / "data" / "processed" / "llm_cache"
    LLM_CALL_LOG: Path = PROJECT_ROOT / "data" / "processed" / "llm_calls.jsonl"
    LLM_BUDGET_FILE: Path = PROJECT_ROOT / "data" / "processed" / "llm_budget.json"
    NLI_MODEL: str = "cross-encoder/nli-deberta-v3-base"   # local entailment model for DOC claims
    NLI_ENTAIL_MIN: float = 0.5                 # entailment probability to count as SUPPORTED
    # Two contradiction thresholds, because the two decisions have INVERTED error costs:
    #  * VERIFICATION (a draft claim vs evidence): a false positive strips a TRUE claim from an answer, so require
    #    strong contradiction. At 0.5 a window merely mentioning wind in a temperature model "contradicted" the true
    #    claim that wind lowers module temperature (p = 0.69); the false opposite scored 0.99.
    #  * A6 FALSE-PREMISE DETECTION (the question's presupposition vs evidence): a MISS means the system explains a
    #    phenomenon that does not exist — the failure this project exists to prevent — while flagging a sound premise
    #    only costs a clarifying rejection. So the bar is lower. Phase 7 sweeps it and reports precision/recall.
    VERIFY_CONTRADICTION_THRESHOLD: float = 0.8
    A6_CONTRADICTION_THRESHOLD: float = 0.6
    NLI_WINDOW_SENTENCES: int = 3               # premise windows (sentences) scanned per DOC chunk
    PROCEDURAL_MAX_TIER: int = 2                # procedural claims need Tier 1-2 support
    MAX_UNSUPPORTED_SHARE: float = 0.25         # crude decision rule: above this share -> re-synthesise once
    RERANK_BATCH: int = 32                     # >= RETRIEVE_K: all candidate pairs in one forward pass
    RERANK_ALT_MODEL: str = "BAAI/bge-reranker-base"   # larger alternative, evaluated side by side

    # ---- Part B Phase 5: confidence & abstention (src/confidence.py, src/abstain.py, src/premise.py) -----
    # A6 premise check: NLI over the windows of the DOC evidence most similar to the presupposition (bge).
    A6_TOP_WINDOWS: int = 6
    # A2 retrieval gate (doc-only questions: no MODEL / DATA evidence): abstain before synthesis when the best
    # reranker probability (MiniLM) is below this. Set on the DEV split (2026-11-22): Type 6 max 0.068 (n=10);
    # answerable doc-only questions min 0.357 (Types 1, 2, 7; n=31). 0.15 sits in the gap (logit -1.73; the
    # logit midpoint of the gap is -1.6). Model-specific: the reranker's logit scale differs between models.
    A2_MIN_RERANK_PROB: float = 0.15
    # A1: hard out-of-domain (no prediction) always abstains. Part A rule: when expected_mae approaches the
    # prediction the number is uninformative -> abstain at expected_mae / |predicted| >= this. No benchmark
    # question reaches it (in-domain ratios 0.03-0.10 inside the Gt >= 100 W/m² validity domain).
    A1_MAE_RATIO_MAX: float = 0.5
    # A3: a SUPPORTED claim also contradicted (>= VERIFY_CONTRADICTION_THRESHOLD) by a similar window of a
    # DIFFERENT document -> conflicting sources. Numbers are exempt (figures legitimately differ by context).
    A3_TOP_WINDOWS: int = 6
    # Confidence weights (renormalised over the components that apply to a question). See src/confidence.py.
    CONFIDENCE_WEIGHTS: tuple[tuple[str, float], ...] = (
        ("verification_pass_rate", 0.25), ("citation_correctness", 0.15), ("retrieval_relevance", 0.20),
        ("prediction_reliability", 0.15), ("supporting_breadth", 0.10), ("source_quality", 0.10),
        ("tool_success", 0.05), ("input_data", 0.05))   # input_data: share of inputs that survived cleaning
    CONFIDENCE_BUCKETS: tuple[tuple[str, float], ...] = (("High", 0.75), ("Medium", 0.50), ("Low", 0.0))
    TIER_SCORE: tuple[tuple[int, float], ...] = ((1, 1.0), (2, 0.6), (3, 0.3))

    # ---- Part B Phase 6: orchestration (src/agents/) -----------------------------------------------
    SHAP_BACKGROUND_N: int = 200                # background rows for exact Shapley attribution (src/attribution.py)
    GRAPH_MAX_RETRIES: int = 1                  # decision node: one retry, then abstain
    RETRY_QUERIES_MAX: int = 2                  # retry -> RAG: extra retrieval for at most this many failed claims

    # ---- automatic ingestion (src/ingestion/): CONFIG, the same for every dataset ---------------------------
    # PHYSICS constants live in src/physics.py; FITTED values in artifacts/sites/<site_id>/fitted_parameters.json.
    # Nothing below was fitted to any dataset: each is a stated choice about method, not about a site.
    SENTINEL_ROBUST_K: float = 10.0            # a sentinel-shaped value (9999, -999 ...) farther than k x IQR from the
                                               # column median is a logger default, not a reading
    INTAKE_NUMERIC_SHARE: float = 0.8          # a column whose non-null values are >= this share numbers is numeric
    MIXED_SHARE: float = 0.05                  # ...or this share of the column on a second unit scale
    SUNLIT_W: float = 200.0                    # "the sun is clearly up": exactly 0 °C here is a logger default
    MIXED_SCALE_MIN_ROWS: int = 6             # rows on a second unit scale before a column is called mixed (or MIXED_SHARE)
    # Repair ladder (src/cleaning/repair.py). The pass THRESHOLD of every repair test is computed from the column being
    # repaired (its unaffected rows scored by the same statistic); these three only say how that is done.
    REPAIR_REFERENCE_QUANTILE: float = 0.95   # a repaired value passes inside this quantile of the column's own rows
    REPAIR_NEIGHBOUR_DAYS: int = 3            # same-hour reference: nearest unaffected day either side, out to this far
    REPAIR_STEP_WINDOW_DAYS: int = 14         # daylight-saving step: complete days either side of a candidate transition
    STC_FIT_TOP_QUANTILE: float = 0.75         # capacity rung 2: fit on irradiance above this quantile of sunlit rows
    STC_FIT_MIN_ROWS: int = 30                 # fewer rows -> the STC rung cannot run
    CAPACITY_HIGH_QUANTILE: float = 0.95       # capacity rung 3: this quantile of P/G x 1000
    # a fitted temperature coefficient (1/°C) outside this range is not physical for any commercial PV technology
    # (crystalline ~-0.0035 to -0.005, heterojunction and thin film ~-0.002 to -0.0025): the STC extrapolation that
    # produced it is rejected (module temperature rises with irradiance, so the two terms are collinear and a positive
    # gamma drags the extrapolated capacity down), and the capacity is read as a ratio of sums with gamma ASSUMED
    GAMMA_PHYSICAL_RANGE: tuple = (-0.0065, -0.0010)
    FIT_BOOTSTRAP: int = 200                   # day-block bootstrap resamples for every fitted CI
    FIT_CI: tuple[float, float] = (0.025, 0.975)
    ENVELOPE_LAT_GRID: tuple[float, float, float] = (-60.0, 65.0, 2.5)   # location rung 2 search (start, stop, step)
    ENVELOPE_TILT_GRID: tuple[float, float, float] = (0.0, 60.0, 5.0)
    ENVELOPE_LINKE_GRID: tuple[float, ...] = (3.0, 4.5, 6.0)   # Linke turbidity is a shape nuisance: fitted, coarse
    ENVELOPE_MIN_CLEAR_DAYS: int = 3
    ENVELOPE_TOL: float = 0.05                 # uncertainty region: objective within 5 % of the best
    ENVELOPE_MAX_LAT_REGION_DEG: float = 20.0  # a wider latitude region is "not established"
    ENHANCEMENT_QUANTILE: float = 0.999        # cloud-enhancement tolerance: quantile of G / clear-sky POA
    ENHANCEMENT_MIN_CLEARSKY_W: float = 200.0
    MIDDAY_FRACTION: float = 0.5               # midday hours: median daylight irradiance >= this x the peak hour's
    INVERSION_AFTER_SUNRISE_HOURS: int = 3     # module colder than air in the first hours of daylight is legitimate
    RULE_MAX_SHARE: float = 0.25               # ASSESS: a rule flagging more of the daylight rows is miscalibrated here
    NEAR_ZERO_MIN_ROWS: int = 1000             # ASSESS: below this a file can honestly be spotless
    NEAR_ZERO_RATE: float = 1e-4               # ASSESS: every check under this on a large file -> checks not running
    FAIMAN_U0_U1: tuple[float, float] = (25.0, 6.84)   # pvlib defaults; temp-coefficient rung 2 (cell temp estimated)
    LEAKAGE_COPY_SHARE: float = 0.9            # leakage rule 5: share of rows within LEAKAGE_RECON_RTOL of the target
    HEADER_SEARCH_ROWS: int = 30               # upload: the header row is searched for by content in the first rows
    # Mapping verified by physics (src/ingestion/mapping_check.py). Every test score is a share or a fit quality in
    # [0, 1]; a field's score is the product of its tests that could run.
    MAPPING_TIE_MARGIN: float = 0.05           # top two candidates of a REQUIRED field closer than this: ask a person
    MAPPING_MIN_SCORE: float = 0.5             # an unlabelled column scoring below this is not a candidate at all
    # Handles diverse solar plant datasets, with documented limits (src/ingestion/sheets.py, channels.py, metadata.py, tiers.py, power_only.py). Stated
    # choices about method, the same for every file; none was fitted to a dataset.
    SNIFF_LINES: int = 2000                    # a CSV's header, units row and sheet score are read from its first lines
    LARGE_FILE_BYTES: int = 10_000_000         # a CSV larger than this is read in chunks
    READ_CHUNK_ROWS: int = 200_000             # ...of this many rows each
    LONG_LAYOUT_MAX_VARIABLES: int = 64        # a long table (time, variable, value) pivots to at most this many columns
    MAPPING_CONFIDENT_SCORE: float = 0.8       # a mapped column at or above this physics score (and not tied) is not
                                               # asked about; below it the person is asked to confirm
    RESOLUTION_REGULAR_SHARE: float = 0.9      # steps at the dominant interval: at least this share = regular sampling
    RESOLUTION_JITTER: float = 0.02            # a step within 2 % (at least 1 s) of the dominant one is that interval
    LARGE_RECORD_ROWS: int = 20_000            # a record above this many rows, sampled faster than TRAIN_BLOCK_MINUTES,
    TRAIN_BLOCK_MINUTES: int = 15              # is averaged to blocks of this length AFTER cleaning, before training
    SUBMINUTE_BLOCK_MINUTES: int = 1           # a shorter record sampled faster than 1 min is averaged to 1-min blocks
    # capacity inference: the checks a proposed capacity must pass before it is SHOWN as a number (still confirmed)
    CAPACITY_RANGE_MAX_RATIO: float = 1.5      # its range (high / low) wider than this: not reliable
    CAPACITY_RANGE_HIGH_RATIO: float = 1.2     # at most this, with every check agreeing: confidence high
    CAPACITY_IRR_P99_W: tuple = (400.0, 1600.0)   # the daylight 99th percentile of irradiance on a sunny-day scale
    CAPACITY_OBSERVED_RATIO: tuple = (0.2, 1.5)   # the 99.9th percentile of power / capacity within this
    CAPACITY_UNIT_CLASH: tuple = (300.0, 3000.0)  # another power column this many times the chosen one (or 1/x)
    CHANNEL_TOTAL_RTOL: float = 0.05           # a stated total agrees with its channels' sum within this (median)
    # Remote-site validation (src/ingestion/validation.py): ACCUMULATING -> VALIDATED only on this evidence, measured on
    # the site's OWN whole-day hold-out. The model must beat PVWatts AND every baseline, and the day-block bootstrap
    # 95 % interval of (model MAE - comparator MAE) must lie wholly below zero.
    VALIDATION_MIN_HELDOUT_DAYS: int = 10      # fewer held-out days: the comparison is not evidence yet
    VALIDATION_MIN_HELDOUT_ROWS: int = 200
    VALIDATION_BOOTSTRAP: int = 2000
    # Notable windows after the replay (src/notable.py): the residual threshold is the model's own conformal interval;
    # these two are stated choices about method.
    FINDINGS_TEST_LEVEL: float = 0.01          # exact binomial tests for the shortfall and coverage criteria
    FINDINGS_TOP: int = 3                      # windows summarised after a replay
    # Training-time estimate shown while the chain trains. A property of THIS MACHINE, not of any dataset: measured
    # 2026-11-23, train_site_models took 479 s for 18,581 rows (both performance models, no forecast horizons). It
    # scales the estimate by row count and is never used as a model input or a parameter of any site.
    TRAIN_SECONDS_PER_1000_ROWS: float = 479.0 / 18.581



CFG = Settings()
