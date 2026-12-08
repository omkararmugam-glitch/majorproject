"""Baselines, and the evidence that moves a site from ACCUMULATING to VALIDATED.

Every comparison is on the site's OWN whole-day hold-out (the replay's ``holdout`` rows: the days the model was never
trained or calibrated on), row for row, on the rows where every comparator has a value.

Comparators:
  pvwatts            PVWatts from THIS site's fitted capacity and temperature coefficient (src.ingestion.train.physics_chain)
  persistence_step   the previous sample's measured power (a horizon of one sampling interval)
  persistence_day    the measured power at the same clock time on the previous day (a day-ahead baseline)
  climatology_hour   the mean measured power at that clock hour over the NON-held-out days

The rule (CONFIG, src/config.py, "Remote-site validation"): VALIDATED when
  * the hold-out holds at least ``VALIDATION_MIN_HELDOUT_DAYS`` days and ``VALIDATION_MIN_HELDOUT_ROWS`` paired rows, and
  * the model's MAE is below PVWatts' AND below every baseline's, and
  * for each comparator, the day-block bootstrap 95 % interval of (model MAE - comparator MAE) lies wholly below zero.
Otherwise the site stays ACCUMULATING and the record says which condition failed. A T0 site (no irradiance) has no
performance model and no PVWatts: its baselines are measured, and it cannot become VALIDATED.

Nothing here trains, and nothing reads another site: the replay, the record and the fitted store are this site's own.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from src.config import CFG
from src.schema import POWER

BASELINES = ("persistence_step", "persistence_day", "climatology_hour")


def baseline_predictions(rec: pd.DataFrame, holdout_days: set, shift_h: int = 0) -> pd.DataFrame:
    """The three baselines for every row of ``rec`` (canonical names: timestamp, power, is_trainable).

    Persistence reads the MEASURED record at the earlier time (a missing earlier value gives no prediction, never a
    filled one). Climatology is fitted on the rows of days NOT in ``holdout_days`` only (days as
    ``splits.day_of(t, shift_h)``: the split's local solar days)."""
    t = pd.to_datetime(rec[CFG.TIME_COL])
    p = pd.to_numeric(rec[POWER], errors="coerce")
    ok = rec["is_trainable"].to_numpy(bool) if "is_trainable" in rec else p.notna().to_numpy()
    meas = pd.Series(np.where(ok, p.to_numpy(float), np.nan), index=t)
    meas = meas[~meas.index.duplicated()]
    from src.ingestion.ladders import dominant_minutes
    step = pd.Timedelta(minutes=float(dominant_minutes(t) or 60.0))
    prev_step = meas.reindex(t - step).to_numpy(float)
    prev_day = meas.reindex(t - pd.Timedelta(days=1)).to_numpy(float)
    from src.splits import day_of
    dev = ~day_of(t, shift_h).isin(holdout_days).to_numpy() & ok
    hour = t.dt.hour.to_numpy()
    clim = pd.Series(p.to_numpy(float)[dev]).groupby(hour[dev]).mean()
    return pd.DataFrame({"local": t.to_numpy(), "persistence_step": prev_step, "persistence_day": prev_day,
                         "climatology_hour": pd.Series(hour).map(clim).to_numpy(float)})


def _daily_mae(df: pd.DataFrame, col: str) -> pd.Series:
    err = (df[col] - df["actual_w"]).abs()
    return err.groupby(df["local"].dt.normalize()).mean()


def _boot_ci(diff_by_day: pd.Series, n: int, seed: int) -> list:
    """Day-block bootstrap of the mean of per-day MAE differences: [2.5 %, 97.5 %]."""
    v = diff_by_day.dropna().to_numpy(float)
    if len(v) < 2:
        return [None, None]
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return [float(np.quantile(means, CFG.FIT_CI[0])), float(np.quantile(means, CFG.FIT_CI[1]))]


def compare(site_id: str, rep: Optional[pd.DataFrame] = None) -> dict:
    """Model vs PVWatts vs baselines on the site's own hold-out, with the validation decision."""
    from src.expectation import replay
    from src.fitted import load as load_fitted
    from src.ingestion.train import physics_chain
    from src.registry import site_dir
    from src.site_data import load_site_clean
    rep = replay(site_id) if rep is None else rep
    rec = load_site_clean(site_id)
    hold = rep.loc[rep["holdout"]].copy()
    hold["local"] = pd.to_datetime(hold["local"])
    from src.splits import day_of, solar_day_shift
    shift = solar_day_shift(rec)                             # the replay's hold-out days are local solar days
    hdays = set(day_of(hold["local"], shift))
    base = baseline_predictions(rec, hdays, shift)
    hold = hold.merge(base, on="local", how="left")
    model_name = str(rep["model_name"].iloc[0]) if len(rep) else None
    has_model = model_name not in (None, "pvwatts_physics")
    out = {"site_id": site_id, "model": model_name, "model_version": str(rep["model_version"].iloc[0]) if len(rep)
           else None, "rule": _rule_text(), "comparators": {}, "passes": False, "failed": []}
    store = load_fitted(site_id) if (site_dir(site_id) / "fitted_parameters.json").exists() else None
    cap = store.maybe("rated_capacity_w") if store else None
    gam = store.maybe("temp_coefficient") if store else None
    if cap:
        frame = pd.DataFrame({"irradiance": hold["irradiance"].to_numpy(float)})
        if hold["module_temp"].notna().any():
            frame["module_temp"] = hold["module_temp"].to_numpy(float)
        if hold["ambient_temp"].notna().any():
            frame["ambient_temp"] = hold["ambient_temp"].to_numpy(float)
        if hold["wind_speed"].notna().any():
            frame["wind_speed"] = hold["wind_speed"].to_numpy(float)
        hold["pvwatts"] = np.clip(physics_chain(frame, cap, gam), 0.0, None)
    cols = (["expected_w"] if has_model else []) + (["pvwatts"] if cap else []) + list(BASELINES)
    paired = hold.dropna(subset=["actual_w", *cols])
    n_days = int(paired["local"].dt.normalize().nunique())
    out.update(n_rows=int(len(paired)), n_days=n_days, heldout_rows_total=int(len(hold)))
    if not len(paired):
        out["failed"].append("no held-out row has every comparator")
        return out
    daily = {c: _daily_mae(paired, c) for c in cols}
    for c in cols:
        e = (paired[c] - paired["actual_w"]).abs()
        out["comparators"][c] = {"mae_w": float(e.mean()), "n_rows": int(len(e)), "n_days": n_days,
                                 "mae_ci_w": _boot_ci(daily[c], CFG.VALIDATION_BOOTSTRAP, CFG.RANDOM_SEED)}
    if has_model:
        inside = paired["low_w"].notna()
        if inside.any():
            cov = ((paired["actual_w"] >= paired["low_w"]) & (paired["actual_w"] <= paired["high_w"]))[inside]
            out["interval_coverage"] = {"coverage": float(cov.mean()), "n_rows": int(inside.sum()),
                                        "nominal": 1 - CFG.CONFORMAL_ALPHA}
        m = out["comparators"]["expected_w"]["mae_w"]
        for c in cols[1:]:
            d = daily["expected_w"] - daily[c]
            ci = _boot_ci(d, CFG.VALIDATION_BOOTSTRAP, CFG.RANDOM_SEED)
            beats = m < out["comparators"][c]["mae_w"]
            sig = ci[1] is not None and ci[1] < 0
            out["comparators"][c].update(model_minus_this_ci_w=ci, model_beats=beats, significant=sig)
            if not (beats and sig):
                out["failed"].append(f"model does not beat {c} with the bootstrap interval below zero "
                                     f"(model {m:.3g} W vs {out['comparators'][c]['mae_w']:.3g} W, "
                                     f"difference interval {_fmt_ci(ci)})")
    else:
        out["failed"].append("no trained performance model: only baselines and the physics chain were measured")
    if n_days < CFG.VALIDATION_MIN_HELDOUT_DAYS:
        out["failed"].append(f"{n_days} held-out days < {CFG.VALIDATION_MIN_HELDOUT_DAYS} (CONFIG minimum)")
    if len(paired) < CFG.VALIDATION_MIN_HELDOUT_ROWS:
        out["failed"].append(f"{len(paired)} paired held-out rows < {CFG.VALIDATION_MIN_HELDOUT_ROWS} (CONFIG minimum)")
    if not cap:
        out["failed"].append("no fitted capacity: PVWatts could not be scored, so the comparison is incomplete")
    out["passes"] = has_model and not out["failed"]
    return out


def _fmt_ci(ci) -> str:
    return "not computed" if ci[0] is None else f"[{ci[0]:.3g}, {ci[1]:.3g}] W"


def _rule_text() -> str:
    return (f"VALIDATED when the hold-out has >= {CFG.VALIDATION_MIN_HELDOUT_DAYS} days and >= "
            f"{CFG.VALIDATION_MIN_HELDOUT_ROWS} paired rows, and the model's MAE is below PVWatts and every baseline "
            f"with the day-block bootstrap 95 % interval of the difference wholly below zero "
            f"({CFG.VALIDATION_BOOTSTRAP} resamples)")


def power_only_baselines(clean: pd.DataFrame) -> dict:
    """A T0 site: the baselines on its own whole-day hold-out (no model, no PVWatts: there is no irradiance)."""
    from src.splits import day_of, holdout_day_set
    tr = clean.loc[clean["is_trainable"]]
    if tr.empty:
        return {"comparators": {}, "n_rows": 0, "n_days": 0, "failed": ["no trainable row"]}
    shift, hdays = holdout_day_set(tr)
    base = baseline_predictions(clean, hdays, shift)
    t = pd.to_datetime(clean[CFG.TIME_COL])
    frame = base.assign(actual_w=pd.to_numeric(clean[POWER], errors="coerce").to_numpy(float),
                        ok=clean["is_trainable"].to_numpy(bool))
    frame = frame.loc[frame["ok"] & day_of(t, shift).isin(hdays).to_numpy()]
    paired = frame.dropna(subset=["actual_w", *BASELINES])
    out = {"comparators": {}, "n_rows": int(len(paired)), "n_days": int(paired["local"].dt.normalize().nunique()),
           "rule": "T0: baselines only (no irradiance, so no performance model and no PVWatts)", "passes": False,
           "failed": ["T0: no irradiance column, so no performance model can be trained or validated"]}
    for c in BASELINES:
        if len(paired):
            e = (paired[c] - paired["actual_w"]).abs()
            out["comparators"][c] = {"mae_w": float(e.mean()), "n_rows": int(len(e)), "n_days": out["n_days"],
                                     "mae_ci_w": _boot_ci(_daily_mae(paired, c), CFG.VALIDATION_BOOTSTRAP,
                                                          CFG.RANDOM_SEED)}
    return out


def apply(site_id: str, evidence: dict) -> str:
    """Store the comparison and move the state on it (src.site_state.transition). Returns the new state."""
    from src.site_state import transition
    crossover = {"rule": evidence.get("rule"), "passes": bool(evidence.get("passes")),
                 "failed": evidence.get("failed", []), "n_days": evidence.get("n_days"),
                 "n_rows": evidence.get("n_rows"),
                 "trained_mae": (evidence.get("comparators", {}).get("expected_w") or {}).get("mae_w"),
                 "physics_mae": (evidence.get("comparators", {}).get("pvwatts") or {}).get("mae_w"),
                 "comparators": evidence.get("comparators", {})}
    return transition(site_id, measured_power_attached=True, own_crossover=crossover)
