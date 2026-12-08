"""Frozen interface contracts for Part A.

These dataclasses are the interface between modules and between Part A and
Part B. Once written they do not change; changes inside a module must not
alter them.
"""
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class PredictionMode(str, Enum):
    CONDITIONAL = "conditional"   # user supplies environmental values; no time component
    FORECAST    = "forecast"      # predict Pmax at t + horizon from history up to t
    HISTORICAL  = "historical"    # reconstruct prediction for a past timestamp in the dataset


class OODReason(str, Enum):
    NONE              = "none"
    GT_BELOW_DOMAIN   = "gt_below_100"      # outside the Gt >= 100 validity domain
    GT_ABOVE_RANGE    = "gt_above_training"
    TEMP_OUT_OF_RANGE = "temp_out_of_training"
    WS_OUT_OF_RANGE   = "ws_out_of_training"
    MULTIVARIATE      = "multivariate_outlier"
    PHYSICALLY_INCONSISTENT = "physically_inconsistent"  # input cannot occur physically
    SITE_EXTRAPOLATION = "site_not_validated"  # day-ahead at a location/geometry other than the inferred site
    REGIME_EXCLUDED   = "regime_mostly_excluded"  # an irradiance regime whose rows were mostly excluded by cleaning


class WeatherSource(str, Enum):
    """Where the model's weather inputs came from (``PredictionResult.weather_source``)."""
    MEASURED   = "measured"     # on-site sensors, or user-supplied values of that kind (Tier 1)
    REANALYSIS = "reanalysis"   # ERA5 via Open-Meteo archive (Tier 2)
    FORECAST   = "forecast"     # Open-Meteo forecast (Tier 3)


# Tiering of OOD reasons (consumed by Part B's abstention logic).
# SOFT: outside training coverage; the prediction may be fine but its error is unvalidated.
SOFT_OOD_REASONS: frozenset = frozenset({
    OODReason.GT_ABOVE_RANGE, OODReason.TEMP_OUT_OF_RANGE, OODReason.WS_OUT_OF_RANGE,
    OODReason.MULTIVARIATE, OODReason.SITE_EXTRAPOLATION,
})
# HARD: the input is outside the validity domain or cannot occur; reject.
HARD_OOD_REASONS: frozenset = frozenset({
    OODReason.GT_BELOW_DOMAIN, OODReason.PHYSICALLY_INCONSISTENT, OODReason.REGIME_EXCLUDED,
})


@dataclass(frozen=True)
class FeatureVector:
    """Exactly the inputs the model consumes. No electrical columns, ever."""
    gt: float
    temp_mid_avg: float
    tamb: float
    ws: float
    timestamp: Optional[datetime] = None
    extras: dict = field(default_factory=dict)   # engineered/lag features


@dataclass(frozen=True)
class PredictionResult:
    """The ONLY thing Part A returns to the outside world.
    Part B consumes this object; do not change its field names."""
    predicted_pmax: Optional[float]       # None on HARD out-of-domain (and when no prediction exists)
    mode: PredictionMode
    horizon_minutes: int                  # 0 for CONDITIONAL
    inputs: FeatureVector
    model_name: str
    model_version: str

    # reliability fields — Part B's confidence layer reads these
    in_domain: bool
    ood_reasons: list                     # list[OODReason]
    expected_mae: Optional[float]         # validation MAE for this regime; None on HARD out-of-domain
    prediction_interval: Optional[tuple] = None   # (low, high); None on HARD out-of-domain
    regime: Optional[str] = None          # "low_irradiance" | "mid" | "high_irradiance"
    feature_contributions: Optional[dict] = None  # SHAP, populated later in Part B
    notes: list = field(default_factory=list)     # human-readable prose ONLY; never decision input

    # decision signals (structured; Part B acts on these, never on notes)
    expected_mae_extrapolated: bool = False       # True => SOFT OOD: error figures borrowed from nearest regime
    used_fallback: bool = False                  # True => trained model NOT applied (persistence returned)
    fallback_reason: Optional[str] = None         # e.g. "insufficient_history" when used_fallback
    in_sample: Optional[bool] = None              # HISTORICAL: True if the day was used for training
    measured_actual_available: Optional[bool] = None  # HISTORICAL: False => no measurement exists
    observed_pmax: Optional[float] = None         # HISTORICAL: the measured Pmax when available
    weather_source: WeatherSource = WeatherSource.MEASURED   # measured | reanalysis | forecast
    cleaning: Optional[dict] = None               # the cleaning record of the inputs (src.cleaning): DATA evidence
    target: Optional[dict] = None                 # the resolved target (src.targets.resolve_target), echoed back


@dataclass
class CleaningReport:
    """Auditable record of every cleaning decision. Part B cites this as evidence."""
    rows_in: int
    rows_out: int
    rows_trainable: int
    schema_errors: list = field(default_factory=list)
    null_target_rows: int = 0
    duplicate_rows_removed: int = 0
    flagged_counts: dict = field(default_factory=dict)   # rule name -> count
    columns_dropped: list = field(default_factory=list)
    monthly_coverage: dict = field(default_factory=dict) # month -> distinct days
    gaps: list = field(default_factory=list)             # (start, end, duration)
    notes: list = field(default_factory=list)


@dataclass
class EvaluationResult:
    model_name: str
    mae: float
    rmse: float
    r2: float
    mape: Optional[float] = None
    by_regime: dict = field(default_factory=dict)     # regime -> {mae, rmse, r2, n}
    by_month: dict = field(default_factory=dict)
    fold_scores: list = field(default_factory=list)
    train_seconds: float = 0.0
    n_test: int = 0
