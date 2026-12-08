"""Context-aware conformal intervals and the effective calibration sample size (prediction v2, branch only).

A post-hoc wrapper around an existing point model: it never retrains or modifies the model.
Pre-registration: artifacts/prediction_v2/preregistration.md, sections 7 and 8.

* Context (7 dims): sin/cos fractional hour, sin/cos day of year, position in the solar day (sunrise -> 0,
  sunset -> 1), clear-sky index, predicted value. Standardised with a ``StandardScaler`` fitted on the
  calibration contexts (training statistics only); Euclidean distance.
* Score |y - yhat|. Weighted split conformal with the query's own mass at +infinity (weight 1): the half-width
  is the smallest calibration score whose cumulative normalised weight reaches 1 - alpha; if the calibration
  mass never reaches it, the half-width is +infinity (no finite interval at that level).
* Two weighting schemes only: KNN (weight 1 for the k nearest) and RBF (exp(-d^2 / 2h^2)).
* ESS = (sum w)^2 / sum w^2 over calibration weights. A valid split-conformal quantile needs
  n >= (1 - alpha) / alpha; ESS < that threshold means no valid interval at that level (A7_NO_VALID_INTERVAL).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from src.config import CFG

CONTEXT_COLUMNS = ("hour_sin", "hour_cos", "doy_sin", "doy_cos", "solar_day_pos", "csi", "pred")


def ess_threshold(alpha: float = CFG.CONFORMAL_ALPHA) -> float:
    """Smallest calibration size for which the split-conformal quantile index is finite: (1 - alpha) / alpha."""
    return (1 - alpha) / alpha


def solar_day_position(local_times, lat: float = None, lon: float = None, utc_offset_hours: float = None) -> np.ndarray:
    """(t - sunrise) / (sunset - sunrise), clipped to [0, 1], at the site (its own geometry: required)."""
    import pvlib

    from src.solar import _need, to_aware
    _need(lat=lat, lon=lon, utc_offset_hours=utc_offset_hours)
    t = to_aware(local_times, utc_offset_hours)
    noon = pd.DatetimeIndex(t.normalize().unique()) + pd.Timedelta(hours=12)      # one solar-day lookup per date
    srs = pvlib.solarposition.sun_rise_set_transit_spa(noon, lat, lon)            # tz-aware, same offset as t
    day = t.normalize() + pd.Timedelta(hours=12)
    rise = pd.DatetimeIndex(srs["sunrise"].reindex(day))
    sset = pd.DatetimeIndex(srs["sunset"].reindex(day))
    pos = (t - rise).total_seconds() / np.maximum((sset - rise).total_seconds(), 1.0)
    return np.clip(np.asarray(pos, float), 0.0, 1.0)


def context_frame(times, csi, pred, site: dict) -> pd.DataFrame:
    """The 7-dimensional context for rows with local-standard-time ``times`` at ``site`` (its own geometry)."""
    t = pd.DatetimeIndex(pd.to_datetime(np.asarray(times)))
    hour = t.hour + t.minute / 60.0
    doy = t.dayofyear.to_numpy(float)
    return pd.DataFrame({
        "hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
        "doy_sin": np.sin(2 * np.pi * doy / 365.25), "doy_cos": np.cos(2 * np.pi * doy / 365.25),
        "solar_day_pos": solar_day_position(t, site["lat"], site["lon"], site["utc_offset_hours"]), "csi": np.asarray(csi, float), "pred": np.asarray(pred, float)})


def _sq_dist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T, 0.0)


def weighted_halfwidths(Zq: np.ndarray, Zc: np.ndarray, scores: np.ndarray, scheme: str, param: float,
                        alpha: float = CFG.CONFORMAL_ALPHA, block: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Half-widths and ESS for standardised query contexts ``Zq`` against calibration ``Zc`` with ``scores``.

    KNN: ``param`` = k. RBF: ``param`` = bandwidth h (standardised units). Returns ``(half_width, ess)``.
    """
    order = np.argsort(scores, kind="stable")
    s_sorted, Zc = scores[order], Zc[order]
    hw, ess = np.empty(len(Zq)), np.empty(len(Zq))
    for i in range(0, len(Zq), block):
        d2 = _sq_dist(Zq[i:i + block], Zc)
        if scheme == "knn":
            k = int(param)
            w = np.zeros_like(d2)
            idx = np.argpartition(d2, kth=min(k, d2.shape[1]) - 1, axis=1)[:, :k]
            np.put_along_axis(w, idx, 1.0, axis=1)
        elif scheme == "rbf":
            w = np.exp(-d2 / (2.0 * param * param))
        else:
            raise ValueError(f"unknown scheme {scheme!r}")
        tot = w.sum(1)
        ess[i:i + block] = tot ** 2 / np.maximum((w * w).sum(1), 1e-300)
        cum = np.cumsum(w, axis=1) / (tot + 1.0)[:, None]          # query's own mass (1) sits at +infinity
        reach = cum >= 1 - alpha
        has = reach.any(1)
        j = reach.argmax(1)
        h = np.full(len(j), np.inf)
        h[has] = s_sorted[j[has]]
        hw[i:i + block] = h
    return hw, ess


@dataclass
class ContextConformal:
    """A fitted wrapper: calibration contexts and scores, the scaler, the interval scheme and the A7 bandwidth."""
    scheme: str                       # "knn" | "rbf" | "split" (the existing Mondrian split interval stays in force)
    param: Optional[float]
    rbf_bandwidth: float              # A7 always uses RBF weights (KNN's ESS is k by construction)
    alpha: float = CFG.CONFORMAL_ALPHA
    mean_: np.ndarray = field(default=None, repr=False)
    scale_: np.ndarray = field(default=None, repr=False)
    Zc_: np.ndarray = field(default=None, repr=False)
    scores_: np.ndarray = field(default=None, repr=False)

    def fit(self, contexts: pd.DataFrame, scores: np.ndarray) -> "ContextConformal":
        A = contexts[list(CONTEXT_COLUMNS)].to_numpy(float)
        if len(A) == 0 or len(np.asarray(scores)) == 0:   # never a NaN interval from an empty calibration set
            from src.models import EmptyTrainingSet
            raise EmptyTrainingSet(f"context conformal: 0 calibration rows ({len(A)} contexts, "
                                   f"{len(np.asarray(scores))} scores) after the calibration filter")
        self.mean_, self.scale_ = A.mean(0), A.std(0)
        self.scale_[self.scale_ == 0] = 1.0
        self.Zc_, self.scores_ = (A - self.mean_) / self.scale_, np.asarray(scores, float)
        return self

    def transform(self, contexts: pd.DataFrame) -> np.ndarray:
        return (contexts[list(CONTEXT_COLUMNS)].to_numpy(float) - self.mean_) / self.scale_

    def ess(self, contexts: pd.DataFrame) -> np.ndarray:
        _, e = weighted_halfwidths(self.transform(contexts), self.Zc_, self.scores_, "rbf", self.rbf_bandwidth,
                                   self.alpha)
        return e

    def halfwidth(self, contexts: pd.DataFrame) -> np.ndarray:
        if self.scheme == "split":
            raise ValueError("the split interval is computed by src.models.conformal_quantiles, not here")
        hw, _ = weighted_halfwidths(self.transform(contexts), self.Zc_, self.scores_, self.scheme, self.param,
                                    self.alpha)
        return hw

    def to_dict(self) -> dict:
        return {"scheme": self.scheme, "param": self.param, "rbf_bandwidth": self.rbf_bandwidth, "alpha": self.alpha,
                "scaler": "sklearn-equivalent StandardScaler (population std) fitted on the calibration contexts",
                "mean": self.mean_.tolist(), "scale": self.scale_.tolist(), "n_calibration": int(len(self.scores_))}
