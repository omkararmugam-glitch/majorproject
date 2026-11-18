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

    # ---- features ----------------------------------------------------------
    # Solar elevation needs the site latitude/longitude, which the dataset does
    # not record. Left None => feature skipped (logged), never guessed.
    SITE_LATITUDE_DEG: float | None = None
    DAYS_PER_YEAR: float = 365.25
    MINUTES_PER_DAY: int = 1440
    RAMP_WINDOW_MINUTES: int = 30        # |dGt| window for ramping-vs-stable strata

    # ---- splits ------------------------------------------------------------
    HOLDOUT_DAY_FRAC: float = 0.15       # whole days per month held out as final test
    CV_MIN_TRAIN_MONTHS: int = 2         # first fold trains on months 1..2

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
