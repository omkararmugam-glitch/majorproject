"""Section 11 — feature engineering. ONE code path for training and inference.

``conditional_features`` is called by both ``build_conditional_matrix``
(training) and ``src.predict`` (inference), so features cannot drift.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from src.config import CFG
from src.schema import AMBIENT_TEMP, ENV_COLUMNS, IRRADIANCE, MODULE_TEMP, WIND_SPEED
from src.utils.logging_setup import get_logger
from src.utils.timeseries import value_at_offset

log = get_logger(__name__)

# Feature sets for Task A. "env" needs no timestamp (pure what-if);
# "env_time" adds cyclical time features of the observation time.
BASE_FEATURES: tuple[str, ...] = ENV_COLUMNS
PHYSICAL_FEATURES: tuple[str, ...] = ("temp_delta", "gt_x_temp")
CYCLICAL_FEATURES: tuple[str, ...] = ("tod_sin", "tod_cos", "doy_sin", "doy_cos")
# Solar geometry at the observation time (pvlib, inferred site; src/solar.py). clearsky_index =
# Gt / clear-sky POA separates geometric availability from cloud attenuation.
SOLAR_FEATURES: tuple[str, ...] = ("solar_elevation", "solar_azimuth", "solar_zenith", "airmass",
                                   "clearsky_ghi", "clearsky_poa", "clearsky_index")
# Prediction v2, Track D (pre-registered): the physics block = SOLAR_FEATURES plus two features Part A never
# tried. Units are the leave-one-out groups of the ablation (solar position is one unit: elevation and zenith are
# exactly redundant).
PHYSICS_NEW_FEATURES: tuple[str, ...] = ("extra_radiation", "faiman_cell_temp")
PHYSICS_BLOCK_UNITS: dict[str, tuple[str, ...]] = {
    "clearsky_ghi": ("clearsky_ghi",),
    "clearsky_index": ("clearsky_index",),
    "solar_position": ("solar_elevation", "solar_azimuth", "solar_zenith"),
    "airmass": ("airmass",),
    "extra_radiation": ("extra_radiation",),
    "clearsky_poa": ("clearsky_poa",),
    "faiman_cell_temp": ("faiman_cell_temp",),
}
PHYSICS_BLOCK: tuple[str, ...] = tuple(c for u in PHYSICS_BLOCK_UNITS.values() for c in u)
CONDITIONAL_FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "env": BASE_FEATURES + PHYSICAL_FEATURES,
    "env_time": BASE_FEATURES + PHYSICAL_FEATURES + CYCLICAL_FEATURES,
    # extension (Task 2): both need a timestamp; "env" stays the only timestamp-free model
    "env_solar": BASE_FEATURES + PHYSICAL_FEATURES + SOLAR_FEATURES,
    "env_time_solar": BASE_FEATURES + PHYSICAL_FEATURES + CYCLICAL_FEATURES + SOLAR_FEATURES,
    # prediction v2 (branch only): the pre-registered physics block on the env_time base
    "env_time_physics": BASE_FEATURES + PHYSICAL_FEATURES + CYCLICAL_FEATURES + PHYSICS_BLOCK,
}
TIMED_CONDITIONAL_SETS: tuple[str, ...] = ("env_time", "env_solar", "env_time_solar")


class LeakageError(AssertionError):
    """Raised when a leakage column reaches a feature matrix."""


# Which canonical inputs each derived feature needs (absent input => feature dropped, never imputed).
FEATURE_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    IRRADIANCE: (IRRADIANCE,), MODULE_TEMP: (MODULE_TEMP,), AMBIENT_TEMP: (AMBIENT_TEMP,),
    WIND_SPEED: (WIND_SPEED,),
    "temp_delta": (MODULE_TEMP, AMBIENT_TEMP), "gt_x_temp": (IRRADIANCE, MODULE_TEMP),
    "faiman_cell_temp": (IRRADIANCE, AMBIENT_TEMP, WIND_SPEED),
}


def feature_vocabulary() -> frozenset[str]:
    """Every feature name the pipeline can produce. Anything else in a matrix is a leak by construction
    (auxiliary columns — including every detected leakage column — can never appear)."""
    names = {n for fs in CONDITIONAL_FEATURE_SETS.values() for n in fs}
    for fs in FORECAST_FEATURE_SETS:
        names |= set(forecast_feature_names(fs))
    return frozenset(names)


def assert_no_leakage(columns: Iterable[str], excluded: Iterable[str] = ()) -> None:
    """Raise ``LeakageError`` if the target, a detected leakage column, or any column outside the
    feature vocabulary is among ``columns``.

    ``excluded`` = canonical columns whose source was detected as leakage for this dataset
    (``ColumnMapping.excluded_canonical``), or any column name the detector flagged. Uses an explicit
    ``raise`` rather than ``assert`` so it cannot be disabled with ``python -O``.
    """
    cols = set(columns)
    if CFG.TARGET in cols:
        raise LeakageError(f"target {CFG.TARGET!r} in feature matrix")
    bad = sorted(cols & set(excluded))
    if bad:
        raise LeakageError(f"detected leakage columns in feature matrix: {bad}")
    unknown = sorted(cols - feature_vocabulary())
    if unknown:
        raise LeakageError(f"non-feature (auxiliary) columns in feature matrix: {unknown}")


def resolve_features(names: Iterable[str], available: Iterable[str], excluded: Iterable[str] = ()) -> list[str]:
    """Keep the features whose canonical inputs are all available and not excluded as leakage."""
    avail = set(available) - set(excluded)
    out = []
    for n in names:
        deps = FEATURE_DEPENDENCIES.get(n)
        if deps is None or all(d in avail for d in deps):
            out.append(n)
    return out


def add_temporal_features(df: pd.DataFrame, time_col: str = CFG.TIME_COL) -> pd.DataFrame:
    """Return a copy with calendar and cyclical time features derived from ``time_col``.

    Calendar columns (hour, minute, minutes_since_midnight, day, dayofweek,
    month, dayofyear) are kept for stratification; the model consumes only the
    sin/cos encodings. Solar geometry is added separately (``add_solar_features``).
    """
    out = df.copy()
    t = pd.to_datetime(out[time_col])
    out["hour"] = t.dt.hour
    out["minute"] = t.dt.minute
    out["minutes_since_midnight"] = out["hour"] * 60 + out["minute"]
    out["day"] = t.dt.day
    out["dayofweek"] = t.dt.dayofweek
    out["month"] = t.dt.month
    out["dayofyear"] = t.dt.dayofyear
    tod = 2 * np.pi * out["minutes_since_midnight"] / CFG.MINUTES_PER_DAY
    doy = 2 * np.pi * out["dayofyear"] / CFG.DAYS_PER_YEAR
    out["tod_sin"], out["tod_cos"] = np.sin(tod), np.cos(tod)
    out["doy_sin"], out["doy_cos"] = np.sin(doy), np.cos(doy)
    return out


def _site(site: dict | None) -> dict:
    """The site's own solar geometry (src.registry.site_geometry). There is no default site."""
    if site is None:
        from src.solar import NoGeometry
        raise NoGeometry("solar-geometry features need the site's own geometry (src.registry.site_geometry); "
                         "no other site's geometry is used")
    return site


def add_solar_features(df: pd.DataFrame, site: dict | None = None) -> pd.DataFrame:
    """Return a copy with ``SOLAR_FEATURES`` computed by pvlib at the (inferred) site.

    ``site`` is the site's own geometry (src.registry.site_geometry: lat/lon/tilt/azimuth/utc_offset_hours/
    altitude); required, there is no default site. Requires ``time``.
    """
    from src.solar import solar_features
    t = pd.to_datetime(df[CFG.TIME_COL])
    if t.isna().any():
        raise ValueError("solar features need a timestamp for every row")
    sf = solar_features(t.to_numpy(), gt=df[IRRADIANCE].to_numpy(float), **_site(site))
    out = df.copy()
    for c in SOLAR_FEATURES:
        out[c] = sf[c].to_numpy()
    return out


def add_physics_new_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with the two Track D features Part A never tried (prediction v2, branch only):

    * ``extra_radiation``: extraterrestrial normal irradiance (W/m²) for the day of year (pvlib, Spencer);
    * ``faiman_cell_temp``: Faiman cell temperature (°C) from measured Gt (plane of array), air temperature and
      wind, pvlib defaults u0 = 25, u1 = 6.84.

    Both are deterministic functions of the timestamp and measured inputs; neither touches the target.
    """
    import pvlib
    out = df.copy()
    t = pd.to_datetime(out[CFG.TIME_COL])
    if t.isna().any():
        raise ValueError("extra_radiation needs a timestamp for every row")
    out["extra_radiation"] = np.asarray(pvlib.irradiance.get_extra_radiation(pd.DatetimeIndex(t).dayofyear), float)
    if all(c in out for c in (IRRADIANCE, AMBIENT_TEMP, WIND_SPEED)):
        out["faiman_cell_temp"] = np.asarray(pvlib.temperature.faiman(
            out[IRRADIANCE].to_numpy(float), out[AMBIENT_TEMP].to_numpy(float), out[WIND_SPEED].to_numpy(float)), float)
    return out


def add_physical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with ``temp_delta = module_temp - ambient_temp`` and
    ``gt_x_temp = irradiance * module_temp`` — each only when its inputs exist."""
    out = df.copy()
    if MODULE_TEMP in out and AMBIENT_TEMP in out:
        out["temp_delta"] = out[MODULE_TEMP] - out[AMBIENT_TEMP]
    if MODULE_TEMP in out and IRRADIANCE in out:
        out["gt_x_temp"] = out[IRRADIANCE] * out[MODULE_TEMP]
    return out


def gt_ramp(df: pd.DataFrame, minutes: int = CFG.RAMP_WINDOW_MINUTES) -> pd.Series:
    """``|irradiance(t) - irradiance(t - minutes)|`` by gap-safe timestamp lookup (NaN if not observed)."""
    return (df[IRRADIANCE] - value_at_offset(df, IRRADIANCE, minutes, CFG.TIME_COL)).abs()


def conditional_features(df: pd.DataFrame, feature_set: str = "env_time",
                         site: dict | None = None, features: list[str] | None = None,
                         excluded: Iterable[str] = ()) -> pd.DataFrame:
    """Build the Task 1 (PV performance model) feature frame for any rows (training or inference).

    ``df`` needs the environmental columns present for this dataset and, for every set except
    ``env``, a ``timestamp`` column. Features whose inputs are absent (or ``excluded`` as leakage)
    are dropped — never imputed. ``features`` (a trained model's list) pins the exact columns.
    ``site`` overrides the solar-geometry site (day-ahead elsewhere).
    Returns columns in the canonical order of the feature set.
    """
    if features is not None:
        names = list(features)
        absent = [n for n in names if any(d not in df.columns for d in FEATURE_DEPENDENCIES.get(n, ()))]
        if absent:
            raise ValueError(f"the model needs input(s) for {absent}, which were not supplied")
    else:
        names = resolve_features(CONDITIONAL_FEATURE_SETS[feature_set], df.columns, excluded)
    assert_no_leakage(names, excluded)
    out = add_physical_features(df)
    if any(n in CYCLICAL_FEATURES for n in names):
        out = add_temporal_features(out)
    if any(n in SOLAR_FEATURES for n in names):
        out = add_solar_features(out, site)
    if any(n in PHYSICS_NEW_FEATURES for n in names):
        out = add_physics_new_features(out)
    X = out[names].astype(float)
    assert_no_leakage(X.columns, excluded)
    return X


def build_conditional_matrix(df: pd.DataFrame, feature_set: str = "env_time", excluded: Iterable[str] = (),
                             site: dict | None = None) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Task 1 (PV performance model) design matrix on trainable rows only (reduced automatically when optional inputs are
    absent or excluded as leakage).

    Returns:
        ``(X, y, feature_names)`` indexed like ``df``; leakage-checked.
    """
    from src.cleaning.provenance import assert_training
    assert_training(df, where="training path (conditional matrix)")      # MEASURED rows only, never PREDICTED
    sub = df.loc[df["is_trainable"]]
    X = conditional_features(sub, feature_set, site=site, excluded=excluded)
    y = sub[CFG.TARGET].astype(float)
    if y.isna().any():
        raise ValueError("null target among trainable rows — cleaning contract broken")
    return X, y, list(X.columns)


def evaluation_context(df: pd.DataFrame) -> pd.DataFrame:
    """Columns used only to stratify metrics (never model inputs)."""
    base = [c for c in (CFG.TIME_COL, IRRADIANCE, MODULE_TEMP) if c in df.columns]
    ctx = add_temporal_features(df[base])
    ctx["gt_ramp_30"] = gt_ramp(df)
    return ctx[base + ["hour", "month", "gt_ramp_30"]]


# --------------------------------------------------------------------------- Task B (forecast)
LAG_STEPS_MIN: tuple[int, ...] = (0, 10, 20, 30)        # point lags of Pmax and Gt
ROLL_WINDOWS_MIN: tuple[int, ...] = (30, 60)             # rolling windows ending at t
MAX_LOOKBACK_MIN: int = max(max(LAG_STEPS_MIN), max(ROLL_WINDOWS_MIN) - CFG.SAMPLING_MINUTES)


def _window_offsets(window_min: int) -> list[int]:
    """Offsets (minutes before t) of the samples in a window of ``window_min`` ending at t."""
    return list(range(0, window_min, CFG.SAMPLING_MINUTES))


FORECAST_FEATURE_SETS: tuple[str, ...] = ("lags", "lags_solar")
# Extension (Task 2): clear-sky index of the recent history plus the clear-sky POA at the
# TARGET time (pure geometry, known in advance; NOT the measured Gt(t+h)).
FORECAST_SOLAR_FEATURES: tuple[str, ...] = ("csi_lag0", "csi_mean30", "csi_std30", "clearsky_poa_t",
                                            "clearsky_poa_target", "solar_elevation_target",
                                            "csi_persist_gt_target")


def forecast_feature_names(feature_set: str = "lags", available: Iterable[str] | None = None,
                           excluded: Iterable[str] = ()) -> list[str]:
    """Canonical Task 2 (PV power forecast) feature order (identical for every horizon). With ``available`` (the
    dataset's columns) features of absent optional inputs are dropped."""
    names = [f"pmax_lag{k}" for k in LAG_STEPS_MIN] + [f"gt_lag{k}" for k in LAG_STEPS_MIN]
    for w in ROLL_WINDOWS_MIN:
        names += [f"pmax_mean{w}", f"pmax_std{w}", f"gt_mean{w}", f"gt_std{w}"]
    names += ["dgt10", "dgt30", MODULE_TEMP, AMBIENT_TEMP, WIND_SPEED, "temp_delta"]
    names += [f"target_{c}" for c in CYCLICAL_FEATURES]
    if feature_set == "lags_solar":
        names += list(FORECAST_SOLAR_FEATURES)
    if available is not None:
        names = resolve_features(names, available, excluded)
    return names


def forecast_features(df: pd.DataFrame, horizon_minutes: int,
                      require_trainable_history: bool = True, feature_set: str = "lags",
                      excluded: Iterable[str] = (), site: dict | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Build Task 2 (PV power forecast) features for EVERY row of ``df`` treated as forecast origin t.

    Only information available at t is used: power/irradiance at t-k (k <= MAX_LOOKBACK_MIN),
    current module/ambient temperature and wind (those present), and calendar features of the
    target time t+h (known in advance). irradiance(t+h) is NEVER used.

    Every lag is an exact-timestamp lookup, so a missing sample yields NaN. A row is
    *valid* only if every sample in [t - MAX_LOOKBACK_MIN, t] exists, lies on the same
    calendar day as t and (if ``require_trainable_history``) is trainable.

    Returns:
        ``(X, valid)`` — features for all rows and a boolean validity mask.
    """
    t = df[CFG.TIME_COL]
    day = t.dt.normalize()
    valid = pd.Series(True, index=df.index)
    offsets = sorted(set(range(0, MAX_LOOKBACK_MIN + 1, CFG.SAMPLING_MINUTES)))
    pm: dict[int, pd.Series] = {}
    gt: dict[int, pd.Series] = {}
    lookup = df.assign(_day=day, _ok=df["is_trainable"] if "is_trainable" in df else True)
    for k in offsets:
        pm[k] = value_at_offset(lookup, CFG.TARGET, k, CFG.TIME_COL)
        gt[k] = value_at_offset(lookup, IRRADIANCE, k, CFG.TIME_COL)
        same_day = value_at_offset(lookup, "_day", k, CFG.TIME_COL) == day
        valid &= same_day & pm[k].notna() & gt[k].notna()
        if require_trainable_history:
            valid &= value_at_offset(lookup, "_ok", k, CFG.TIME_COL).eq(True)

    X = pd.DataFrame(index=df.index)
    for k in LAG_STEPS_MIN:
        X[f"pmax_lag{k}"] = pm[k]
    for k in LAG_STEPS_MIN:
        X[f"gt_lag{k}"] = gt[k]
    for w in ROLL_WINDOWS_MIN:
        P = pd.concat([pm[k] for k in _window_offsets(w)], axis=1)
        G = pd.concat([gt[k] for k in _window_offsets(w)], axis=1)
        X[f"pmax_mean{w}"], X[f"pmax_std{w}"] = P.mean(axis=1), P.std(axis=1, ddof=0)
        X[f"gt_mean{w}"], X[f"gt_std{w}"] = G.mean(axis=1), G.std(axis=1, ddof=0)
    X["dgt10"] = gt[0] - gt[10]
    X["dgt30"] = gt[0] - gt[30]
    for c in (MODULE_TEMP, AMBIENT_TEMP, WIND_SPEED):
        if c in df.columns:
            X[c] = df[c]
    if MODULE_TEMP in df.columns and AMBIENT_TEMP in df.columns:
        X["temp_delta"] = df[MODULE_TEMP] - df[AMBIENT_TEMP]
    target_time = pd.DataFrame({CFG.TIME_COL: t + pd.Timedelta(minutes=horizon_minutes)}, index=df.index)
    tt = add_temporal_features(target_time)
    for c in CYCLICAL_FEATURES:
        X[f"target_{c}"] = tt[c]
    if feature_set == "lags_solar":
        from src.solar import solar_features
        lo, hi = CFG.CLEARSKY_INDEX_CLIP
        tgt = solar_features(target_time[CFG.TIME_COL].to_numpy(), **_site(site))
        csi, cs_now = {}, None
        for k in _window_offsets(30):
            cs_k = solar_features((t - pd.Timedelta(minutes=k)).to_numpy(), **_site(site))["clearsky_poa"].to_numpy()
            cs_now = cs_k if k == 0 else cs_now
            csi[k] = (gt[k] / np.maximum(cs_k, CFG.CLEARSKY_MIN_W)).clip(lo, hi)
        C = pd.concat([csi[k] for k in _window_offsets(30)], axis=1)
        X["csi_lag0"] = csi[0]
        X["csi_mean30"], X["csi_std30"] = C.mean(axis=1), C.std(axis=1, ddof=0)
        X["clearsky_poa_t"] = cs_now
        X["clearsky_poa_target"] = tgt["clearsky_poa"].to_numpy()
        X["solar_elevation_target"] = tgt["solar_elevation"].to_numpy()
        X["csi_persist_gt_target"] = X["csi_lag0"] * X["clearsky_poa_target"]
    X = X[forecast_feature_names(feature_set, df.columns, excluded)].astype(float)
    assert_no_leakage(X.columns, excluded)
    return X, valid


_MONTH_START_DOY = np.cumsum([1, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30])  # non-leap year


def decode_target_calendar(X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Invert the target-time cyclical encoding of a forecast matrix.

    Returns:
        ``(minutes_since_midnight, month)`` of the TARGET time t+h, snapped to the
        10-minute grid. Month uses a non-leap calendar (exact for the 2010 data).
    """
    tod = np.arctan2(X["target_tod_sin"], X["target_tod_cos"]) % (2 * np.pi)
    minutes = np.round(tod * CFG.MINUTES_PER_DAY / (2 * np.pi) / CFG.SAMPLING_MINUTES) * CFG.SAMPLING_MINUTES
    doy_ang = np.arctan2(X["target_doy_sin"], X["target_doy_cos"]) % (2 * np.pi)
    doy = np.round(doy_ang * CFG.DAYS_PER_YEAR / (2 * np.pi)).astype(int)
    doy = np.where(doy < 1, 365, doy)
    month = np.searchsorted(_MONTH_START_DOY, doy, side="right")
    return (minutes % CFG.MINUTES_PER_DAY).astype(int), month.astype(int)


def forecast_target(df: pd.DataFrame, horizon_minutes: int) -> tuple[pd.Series, pd.Series]:
    """``Pmax(t+h)`` by exact timestamp lookup, plus a mask that the target row exists,
    is on the same day as t and is trainable."""
    t = df[CFG.TIME_COL]
    lookup = df.assign(_day=t.dt.normalize(), _ok=df["is_trainable"])
    y = value_at_offset(lookup, CFG.TARGET, -horizon_minutes, CFG.TIME_COL)
    ok = (value_at_offset(lookup, "_day", -horizon_minutes, CFG.TIME_COL) == t.dt.normalize())
    ok &= value_at_offset(lookup, "_ok", -horizon_minutes, CFG.TIME_COL).eq(True)
    ok &= y.notna()
    return y, ok


def build_forecast_matrix(df: pd.DataFrame, horizon_minutes: int, feature_set: str = "lags",
                          excluded: Iterable[str] = (), site: dict | None = None
                          ) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Task 2 (PV power forecast) design matrix for one horizon: rows whose whole lag window and target are
    observed, same-day and trainable.

    Returns:
        ``(X, y, feature_names)`` indexed by the origin row of ``df``; leakage-checked.
    """
    from src.cleaning.provenance import assert_training
    assert_training(df, where="training path (forecast matrix)")         # MEASURED rows only, never PREDICTED
    X, valid_hist = forecast_features(df, horizon_minutes, feature_set=feature_set, excluded=excluded, site=site)
    y, valid_tgt = forecast_target(df, horizon_minutes)
    keep = valid_hist & valid_tgt
    log.info("Forecast h=%d: %d / %d origins survive (history-invalid %d, target-invalid %d)",
             horizon_minutes, int(keep.sum()), len(df), int((~valid_hist).sum()), int((~valid_tgt).sum()))
    return X.loc[keep], y.loc[keep].astype(float), list(X.columns)


def forecast_context(df: pd.DataFrame, horizon_minutes: int) -> pd.DataFrame:
    """Stratification context for Task 2 (PV power forecast): calendar of the TARGET time, irradiance/temperature/
    ramp at the ORIGIN (what is known when the forecast is issued)."""
    ctx = evaluation_context(df)
    target_time = df[CFG.TIME_COL] + pd.Timedelta(minutes=horizon_minutes)
    ctx[CFG.TIME_COL] = target_time
    ctx["hour"] = target_time.dt.hour
    ctx["month"] = target_time.dt.month
    return ctx
