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

# RULE 1 — measured in the same I-V sweep as Pmax; never usable as features.
# Module-level frozen constant so it cannot be reassigned through CFG.
LEAKAGE_COLUMNS: frozenset[str] = frozenset({"Isc", "Voc", "Ipmax", "Vpmax"})


@dataclass(frozen=True)
class Settings:
    """Immutable project settings. Access through the module-level ``CFG``."""

    # ---- paths --------------------------------------------------------------
    RAW_PATH: Path = PROJECT_ROOT / "data" / "raw" / "Solar PV HIT-data.xlsx"
    SHEET_NAME: str = "HIT"
    INTERIM_RAW_PARQUET: Path = PROJECT_ROOT / "data" / "interim" / "raw.parquet"
    CLEAN_PARQUET: Path = PROJECT_ROOT / "data" / "processed" / "clean_dataset.parquet"
    CLEANING_REPORT_JSON: Path = PROJECT_ROOT / "data" / "processed" / "cleaning_report.json"
    MODELS_DIR: Path = PROJECT_ROOT / "artifacts" / "models"
    FIGURES_DIR: Path = PROJECT_ROOT / "artifacts" / "figures"
    MODEL_COMPARISON_MD: Path = PROJECT_ROOT / "artifacts" / "model_comparison.md"

    # ---- schema -------------------------------------------------------------
    TIME_COL: str = "time"
    TARGET: str = "Pmax"
    FEATURE_POOL: tuple[str, ...] = ("Gt", "Temp_Mid_avg", "Tamb", "WS")
    LEAKAGE_COLUMNS: frozenset[str] = LEAKAGE_COLUMNS
    DROP_COLUMNS: tuple[str, ...] = ("module", "ModuleYear", "ModuleMonth")
    EXPECTED_SCHEMA: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({
        "time": "datetime64[ns]",
        "ModuleYear": "int64",
        "ModuleMonth": "int64",
        "module": "object",
        "Isc": "float64",
        "Voc": "float64",
        "Ipmax": "float64",
        "Vpmax": "float64",
        "Pmax": "float64",
        "Temp_Mid_avg": "float64",
        "Gt": "float64",
        "WS": "float64",
        "Tamb": "float64",
    }))

    # ---- validity domain (RULE 3) ------------------------------------------
    GT_DOMAIN_MIN: float = 100.0
    SAMPLING_MINUTES: int = 10
    FORECAST_HORIZONS: tuple[int, ...] = (10, 30, 60)

    # ---- gap detection ------------------------------------------------------
    INTRADAY_GAP_MINUTES: int = 20       # diff > this within a calendar day = gap

    # ---- physical plausibility bounds --------------------------------------
    # Gt upper bound 1500 W/m^2: cloud-edge enhancement on a tilted plane can briefly exceed
    # 1400 W/m^2, so 1500 is the edge of physical possibility, not an impossibility. Used by
    # cleaning (bound_violation) AND by the inference physical check: Gt in (training max ~1100,
    # 1500] is SOFT OOD (gt_above_training); Gt > 1500 is HARD (physically_inconsistent).
    GT_BOUNDS: tuple[float, float] = (0.0, 1500.0)
    TAMB_BOUNDS: tuple[float, float] = (-10.0, 60.0)
    TEMP_MID_BOUNDS: tuple[float, float] = (-10.0, 90.0)
    WS_BOUNDS: tuple[float, float] = (0.0, 40.0)
    PMAX_BOUNDS: tuple[float, float] = (0.0, 300.0)
    RATIO_BOUNDS: tuple[float, float] = (0.10, 0.30)   # Pmax/Gt, before temperature conditioning

    # ---- cleaning: ratio anomaly rule (Section 9 step 5) --------------------
    RATIO_TEMP_BIN_WIDTH_C: float = 5.0  # binned-median reference of ratio vs Temp_Mid_avg
    RATIO_MIN_BIN_COUNT: int = 30        # bins thinner than this are merged into neighbours
    RATIO_MAD_THRESHOLD: float = 5.0     # |residual| / (1.4826*MAD) above this is flagged
    RATIO_HARD_MAX: float = 0.30         # efficiency above any silicon limit
    RAMP_LOOKBACK_STEPS: int = 2         # |dGt| over previous two steps
    RAMP_DGT_THRESHOLD: float = 100.0    # W/m^2 over the lookback = fast-changing cloud
    MAX_FLAGGED_FRACTION: float = 0.05   # cleaning aborts above this

    # ---- cleaning: temperature inversion (step 6) --------------------------
    INVERSION_LEGIT_HOURS: tuple[int, ...] = (6, 7, 8)
    INVERSION_MIDDAY_HOURS: tuple[int, ...] = (10, 11, 12, 13, 14, 15, 16)

    # ---- cleaning: stuck sensor (step 7) -----------------------------------
    STUCK_SENSOR_COLUMNS: tuple[str, ...] = ("Gt", "Tamb", "WS", "Temp_Mid_avg")
    STUCK_SENSOR_MIN_COLUMNS: int = 3

    # ---- quantisation ------------------------------------------------------
    PMAX_QUANTUM_W: float = 1.0          # Pmax recorded in whole watts

    # ---- site & array geometry: INFERRED FROM DATA, NOT SUPPLIED ------------
    # The dataset records no coordinates. These values come from fitting modelled
    # clear-sky irradiance to the clear-day envelope of observed Gt
    # (src/site_inference.py; report: artifacts/site_inference.md). Clock time fixes only
    # (longitude - 15 x UTC offset); the UTC offset was chosen by ERA5 cloud correlation.
    # Result: 28.5 N, 77.25 E (ERA5-agreement region 27.5-29.0 N, 76.2-77.8 E), tilt 33 deg (25-41).
    SITE_LATITUDE_DEG: float | None = 28.5    # INFERRED from data, not supplied
    SITE_LONGITUDE_DEG: float | None = 77.25  # INFERRED from data, not supplied
    ARRAY_TILT_DEG: float | None = 33.0       # INFERRED from data, not supplied
    ARRAY_AZIMUTH_DEG: float = 180.0          # ASSUMED south-facing; the azimuth scan also picks 180
    SITE_UTC_OFFSET_HOURS: float = 5.5        # INFERRED from data: `time` is local standard time UTC+5:30
    GT_IS_POA: bool = True                    # INFERRED from data: Gt is plane-of-array, not GHI
    SITE_ALTITUDE_M: float = 200.0            # ASSUMED (only weakly affects clear-sky irradiance)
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
    RATED_CAPACITY_W: float = 205.0
    PHYSICS_TEMP_COEFF: float = -0.0035      # 1/°C, PVWatts default-class crystalline coefficient
    PHYSICS_CAPACITY_SENSITIVITY: tuple[float, ...] = (0.9, 1.1)

    # ---- site registry & per-site training ----------------------------------
    DEFAULT_SITE_ID: str = "hit_2010"         # the 2010 dataset's site: first registry entry
    MIN_TRAIN_DAYS: int = 14                  # refuse to train a site model on fewer days with data
    WARN_TRAIN_DAYS: int = 90                 # below this, train but warn (see learning_curve.md)

    # ---- learning curve (Task 3) --------------------------------------------
    LEARNING_CURVE_DAYS: tuple[int, ...] = (7, 14, 30, 61, 91, 182, 365)
    LEARNING_CURVE_START_MONTHS: tuple[int, ...] = (1, 4, 7, 10)

    RANDOM_SEED: int = 42

    def bounds_by_column(self) -> dict[str, tuple[float, float]]:
        """Return physical plausibility bounds keyed by raw column name."""
        return {
            "Gt": self.GT_BOUNDS,
            "Tamb": self.TAMB_BOUNDS,
            "Temp_Mid_avg": self.TEMP_MID_BOUNDS,
            "WS": self.WS_BOUNDS,
            self.TARGET: self.PMAX_BOUNDS,
        }


CFG = Settings()
