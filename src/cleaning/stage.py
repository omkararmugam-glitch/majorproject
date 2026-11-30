"""The inference-path cleaning stage. Every gridded or satellite weather series passes through it before any model.

Order (derivation is NOT here: the caller derives from what comes out):
    1 structural   timestamps to UTC; the averaging convention must be stated; dedupe on (source, target, issue);
                   a changed grid cell starts a new series
    2 physical     negative irradiance clamped to 0 and flagged; GHI above extraterrestrial -> quarantine;
                   temperature / wind / cloud cover out of range -> quarantine (never clamped);
                   clear-sky index above the frozen tolerance -> flagged (cloud-edge enhancement is real; no cap)
    3 domain       the night gate: solar elevation <= 0 -> kept, excluded from every metric and baseline
    4 gaps         one missing step -> linear in time, provenance IMPUTED, counted; longer -> left missing;
                   satellite nulls at high zenith -> dropped, never imputed
    5 derive       (caller: clear-sky index, solar geometry, POA / GTI, cell temperature)
    6 predict      (caller)

Pure: a function of the rows and the versioned rule set (``src.cleaning.rules``). Nothing is fitted here, and no rule
reads a model output. Rows excluded by a rule become quarantine rows (with values and the rule version), never
deletions. A8 (``reject``) is decided from the record against the rule set's explicit threshold.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from src.cleaning.provenance import PROVENANCE_COL, Provenance
from src.cleaning.rules import load

A8 = "A8_INPUT_DATA_REJECTED"
SOURCE_PROVENANCE = {"measured": Provenance.MEASURED, "reanalysis": Provenance.REANALYSIS,
                     "era5": Provenance.REANALYSIS, "forecast": Provenance.FORECAST, "satellite": Provenance.SATELLITE}
IRRADIANCE = ("ghi", "dhi", "dni", "gti")
RANGES = {"temp_air": "temp_air_c", "wind_speed": "wind_speed_m_s", "cloud_cover": "cloud_cover_pct"}


@dataclass
class StageResult:
    frame: pd.DataFrame                      # cleaned rows (night rows kept, ``in_metrics`` False)
    quarantine: list = field(default_factory=list)
    record: dict = field(default_factory=dict)

    def reject(self, targets_utc: Optional[list] = None) -> Optional[dict]:
        """A8 for a prediction resting on ``targets_utc`` (default: the whole window), or None."""
        a8 = load(self.record["rule_version"])["a8"]
        irr = [c for c in IRRADIANCE if c in self.frame]                 # GHI, or GTI for a GTI-only series
        ok_times = set(self.frame.loc[self.frame[irr].notna().any(axis=1), "time_utc"]) if irr else set()
        if targets_utc is not None and a8["reject_if_target_missing"]:
            missing = [pd.Timestamp(t) for t in targets_utc if pd.Timestamp(t) not in ok_times]
            if missing:
                why = [q["reason"] for q in self.quarantine if pd.Timestamp(q["timestamp_utc"]) in set(missing)]
                return {"code": A8, "reason": f"target hour(s) {[str(m) for m in missing]} did not survive cleaning"
                                              + (f" ({', '.join(sorted(set(why)))})" if why else " (missing from the "
                                                 "source and not imputable)"),
                        "threshold": "target hour must survive", "rule_version": self.record["rule_version"]}
        frac = self.record["hours_quarantined_total"] / max(self.record["hours_requested"], 1)
        if frac > a8["max_quarantined_fraction_of_window"]:
            return {"code": A8, "reason": f"{frac:.0%} of the window's hours were quarantined",
                    "threshold": f"> {a8['max_quarantined_fraction_of_window']:.0%} quarantined",
                    "rule_version": self.record["rule_version"]}
        return None


def _sun(times_utc: pd.Series, lat: float, lon: float) -> tuple[np.ndarray, np.ndarray]:
    import pvlib
    t = pd.DatetimeIndex(times_utc)
    sp = pvlib.solarposition.get_solarposition(t, lat, lon, method="nrel_numpy")
    etr = np.asarray(pvlib.irradiance.get_extra_radiation(t), float)
    return sp["apparent_zenith"].to_numpy(float), etr


def rules_for_site(rules: dict, site_id: Optional[str]) -> dict:
    """A rule set's FITTED parts belong to the site it was derived on. v1 was derived on the frozen evaluation's site:
    that site gets v1 unchanged. Every other site (or none named) gets the PHYSICS temperature and wind records and
    its OWN fitted clear-sky tolerance (src.ingestion.ladders), or no tolerance check at all; never v1's."""
    import copy

    from src import physics as PH
    from src.registry import carries_frozen_evaluation
    if site_id is not None and carries_frozen_evaluation(site_id):
        return rules
    r = copy.deepcopy(rules)
    r["physical"]["temp_air_c"] = list(PH.AIR_TEMP_C)
    r["physical"]["wind_speed_m_s"] = list(PH.WIND_M_S)
    tol = None
    if site_id:
        try:
            from src.fitted import load as load_fitted
            tol = load_fitted(site_id).maybe("clear_sky_tolerance")
        except Exception:  # noqa: BLE001  (no fitted store: no tolerance)
            tol = None
    r["clear_sky_tolerance"] = {"value": tol, "source": f"fitted for {site_id}" if tol else "none for this site"}
    return r


def clean_weather(frame: pd.DataFrame, *, source: str, averaging: str, lat: float, lon: float,
                  site_id: Optional[str] = None, issue_time=None, step: pd.Timedelta = pd.Timedelta(hours=1),
                  version: str = "v1", source_table: str = "weather") -> StageResult:
    """Clean one weather series. ``frame`` needs ``time_utc`` plus any of ghi, dhi, dni, gti, temp_air, wind_speed,
    cloud_cover (and optionally grid_lat / grid_lon). ``averaging``: "instant" | "preceding_hour" (no default)."""
    rules = rules_for_site(load(version), site_id)
    if averaging not in ("instant", "preceding_hour"):
        raise ValueError(f"the averaging convention must be stated: instant | preceding_hour, not {averaging!r}")
    df = frame.copy()
    t = pd.to_datetime(df["time_utc"])
    df["time_utc"] = t.dt.tz_localize("UTC") if t.dt.tz is None else t.dt.tz_convert("UTC")
    df["source"], df["issue_time_utc"] = source, None if issue_time is None else str(pd.Timestamp(issue_time))
    gl, gn = (df["grid_lat"].iloc[0], df["grid_lon"].iloc[0]) if "grid_lat" in df and len(df) else (lat, lon)
    series_id = f"{source}:{float(gl):.4f},{float(gn):.4f}"
    quarantine, flags = [], {}

    def to_q(mask, reason):
        for _, r in df.loc[mask].iterrows():
            quarantine.append({"source_table": source_table, "timestamp_utc": str(r["time_utc"]), "site_id": site_id,
                               "reason": reason, "rule_version": rules["version"],
                               "values_json": json.dumps({k: (None if pd.isna(v) else v) for k, v in r.items()
                                                          if k in (*IRRADIANCE, *RANGES)}, default=str)})

    # 1 structural ------------------------------------------------------------------------------------------
    dup = df.duplicated(subset=["source", "time_utc", "issue_time_utc"], keep="first")
    to_q(dup, "duplicate (source, target_time, issue_time)")
    df = df.loc[~dup].sort_values("time_utc").reset_index(drop=True)
    sun_t = df["time_utc"] - (step / 2 if averaging == "preceding_hour" else pd.Timedelta(0))
    zen, etr = _sun(sun_t, lat, lon)

    # 2 physical --------------------------------------------------------------------------------------------
    for c in IRRADIANCE:
        if c in df:
            neg = df[c] < 0
            if neg.any():
                flags[f"negative_{c}_clamped"] = int(neg.sum())
                df.loc[neg, c] = 0.0
    bad = pd.Series(False, index=df.index)
    if "ghi" in df:
        # the bound has the SAME averaging as the value: an hour-mean GHI is compared with the hour-mean of the
        # extraterrestrial horizontal irradiance (an hour that contains sunrise has a positive mean although its
        # midpoint sun is below the horizon); an instantaneous value with the instantaneous bound
        n_sub = 12 if averaging == "preceding_hour" else 1
        acc = np.zeros(len(df))
        for i in range(n_sub):
            ts = df["time_utc"] - step + step * (i + 0.5) / n_sub if averaging == "preceding_hour" else df["time_utc"]
            z_i, e_i = _sun(ts, lat, lon)
            acc += np.where(z_i < 90, e_i * np.cos(np.radians(np.minimum(z_i, 90))), 0.0)
        etr_h = acc / n_sub
        above = (df["ghi"] > etr_h + 1.0).fillna(False)
        to_q(above, "ghi_above_extraterrestrial")
        bad |= above
    for col, key in RANGES.items():
        if col in df:
            lo, hi = rules["physical"][key]
            out = ((df[col] < lo) | (df[col] > hi)).fillna(False) & ~bad
            to_q(out, f"{col}_out_of_range")
            bad |= out
    if "ghi" in df:
        import pvlib
        am = pvlib.atmosphere.get_relative_airmass(zen)
        cs = pvlib.clearsky.ineichen(zen, pvlib.atmosphere.get_absolute_airmass(am), 4.0,
                                     dni_extra=etr)["ghi"]
        cs = np.nan_to_num(np.asarray(cs, float))
        k = np.where(cs >= 200.0, df["ghi"].to_numpy(float) / np.maximum(cs, 1e-9), np.nan)
        tol = (rules.get("clear_sky_tolerance") or {}).get("value")
        if tol is None:                            # not fitted for this site: the check could not run (not passed)
            flags["above_clear_sky_tolerance: could not run"] = "no clear-sky tolerance fitted for this site"
            df["above_clear_sky_tolerance"] = False
        else:
            enh = k > tol
            if np.nansum(enh):
                flags["above_clear_sky_tolerance"] = int(np.nansum(enh))
            df["above_clear_sky_tolerance"] = np.nan_to_num(enh).astype(bool)
    vals = [c for c in (*IRRADIANCE, *RANGES) if c in df]
    df.loc[bad, vals] = np.nan                                   # quarantined values leave the clean series

    # 3 domain ----------------------------------------------------------------------------------------------
    df["night"] = zen >= 90
    df["in_metrics"] = ~df["night"]

    # 4 gaps ------------------------------------------------------------------------------------------------
    df[PROVENANCE_COL] = SOURCE_PROVENANCE.get(source, Provenance.FORECAST).value
    df["impute_method"] = None
    dropped_sat = 0
    if source == "satellite" and "ghi" in df:
        hi_zen = (df["ghi"].isna()) & (zen > rules["satellite"]["high_zenith_deg"])
        to_q(hi_zen, "satellite_null_at_high_zenith (dropped, not imputed)")
        dropped_sat = int(hi_zen.sum())
        df = df.loc[~hi_zen].reset_index(drop=True)
    grid = pd.date_range(df["time_utc"].min(), df["time_utc"].max(), freq=step) if len(df) else pd.DatetimeIndex([])
    full = df.set_index("time_utc").reindex(grid)
    full.index.name = "time_utc"
    miss = full[vals].isna().all(axis=1) if vals else pd.Series(False, index=full.index)
    run = (miss != miss.shift()).cumsum()
    run_len = miss.groupby(run).transform("sum")
    single = miss & (run_len <= rules["gaps"]["max_impute_steps"])
    q_times = {pd.Timestamp(q["timestamp_utc"]) for q in quarantine if not q["reason"].startswith("duplicate")}
    single &= ~full.index.isin(list(q_times))                     # a quarantined hour is never imputed over
    if source == "satellite":
        single &= False                                           # satellite gaps are never imputed
    interp = full[vals].interpolate(method="time", limit=rules["gaps"]["max_impute_steps"], limit_area="inside")
    edge_ok = single & interp.notna().all(axis=1)
    full.loc[edge_ok, vals] = interp.loc[edge_ok, vals]
    full.loc[edge_ok, PROVENANCE_COL] = Provenance.IMPUTED.value
    full.loc[edge_ok, "impute_method"] = rules["gaps"]["method"]
    out = full.reset_index()
    out["series_id"] = series_id
    for c, d in (("night", False), ("in_metrics", True), ("above_clear_sky_tolerance", False)):
        if c in out:
            out[c] = out[c].astype("boolean").fillna(d).astype(bool)
    if vals:                                                      # the clean frame holds only rows that carry data
        out = out.loc[out[vals].notna().any(axis=1)].reset_index(drop=True)

    reasons = pd.Series([q["reason"] for q in quarantine]).value_counts().to_dict() if quarantine else {}
    record = {"rule_version": rules["version"], "source": source, "averaging": averaging, "series_id": series_id,
              "provenance": SOURCE_PROVENANCE.get(source, Provenance.FORECAST).value,
              "hours_requested": int(len(grid)), "hours_clean": int(out[vals].notna().all(axis=1).sum()) if vals else 0,
              "hours_imputed": int(edge_ok.sum()), "impute_method": rules["gaps"]["method"],
              "hours_missing": int((miss & ~edge_ok & ~full.index.isin(list(q_times))).sum()), "hours_quarantined": {str(k): int(v) for k, v in reasons.items()},
              "hours_quarantined_total": int(len(quarantine)), "flags": flags,
              "night_rows_kept": int(out["night"].sum()), "rows_in_metrics": int(out["in_metrics"].sum()),
              "satellite_dropped_high_zenith": dropped_sat, "quarantine_rows": quarantine}
    return StageResult(out, quarantine, record)


def metric_mask(poa_w_m2, night, version: str = "v1") -> np.ndarray:
    """The rows any metric or baseline may use: daylight and inside the data-derived irradiance domain."""
    floor = load(version)["domain"]["irradiance_min_w_m2"]
    return (~np.asarray(night, bool)) & (np.asarray(poa_w_m2, float) >= floor)


def point_record(*, provenance: Provenance, hours_requested: int, hours_clean: int, quarantined: dict,
                 version: str = "v1", note: str = "") -> dict:
    """The cleaning record of a prediction whose inputs did not come through ``clean_weather`` (a supplied value or a
    window of the cleaned 2010 record)."""
    return {"rule_version": load(version)["version"], "source": provenance.value.lower(),
            "provenance": provenance.value, "hours_requested": int(hours_requested), "hours_clean": int(hours_clean),
            "hours_imputed": 0, "hours_missing": int(hours_requested - hours_clean - sum(quarantined.values())),
            "hours_quarantined": {str(k): int(v) for k, v in quarantined.items()},
            "hours_quarantined_total": int(sum(quarantined.values())), "flags": {}, "note": note}
