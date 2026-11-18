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
    predicted_pmax: float
    mode: PredictionMode
    horizon_minutes: int                  # 0 for CONDITIONAL
    inputs: FeatureVector
    model_name: str
    model_version: str

    # reliability fields — Part B's confidence layer reads these
    in_domain: bool
    ood_reasons: list                     # list[OODReason]
    expected_mae: float                   # validation MAE for this condition regime
    prediction_interval: Optional[tuple] = None   # (low, high) if available
    regime: Optional[str] = None          # "low_irradiance" | "mid" | "high_irradiance"
    feature_contributions: Optional[dict] = None  # SHAP, populated later in Part B
    notes: list = field(default_factory=list)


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
