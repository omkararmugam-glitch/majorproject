"""Train on what survives cleaning, and let what was lost show in the uncertainty.

A record with real problems still produces a model: the repair ladder fixes what the data can confirm, quarantine
keeps what it cannot, single-step gaps in features are gap-filled (marked imputed), and the model trains on the rest.
The loss is not a banner beside a model that behaves as if the data were clean. It reaches the numbers through
machinery that already exists:

  * expected error   measured on the surviving rows' own whole-day hold-out (src.models.train_and_compare)
  * validity domain  min / max of what survived, and an irradiance regime whose daylight rows were MOSTLY excluded
                     (more than half) is outside the domain: a prediction there is declined like any other
                     out-of-domain input (``domain_exclusions``; src.predict.detect_ood)
  * interval         split conformal per irradiance regime on clean calibration rows only; for an unweighted split
                     interval the effective sample IS the regime's calibration count, so a regime holding fewer than
                     (1 - alpha) / alpha rows has no valid interval and A7 fires through the existing rule
                     (src.verify.interval.verify_world) with no special case

Training is impossible only when the training signal itself is gone. Of those conditions, this module owns the last
one: no irradiance regime retains (1 - alpha) / alpha clean calibration rows, so no interval of the stated coverage
exists anywhere (``training_signal``). That number comes from alpha, not from a chosen row count, and it is the same
condition as A7 at a different scale. The physics chain needs no training and stays available.

The quality record (``base_record`` + ``model_record``) is stored in every model's sidecar and in site.json, and is
the DATA evidence of any prediction that model makes (src.evidence.quality_evidence)."""
from __future__ import annotations

import math
from collections import Counter
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from src.config import CFG
from src.schema import IRRADIANCE, POWER

QUALITY_RULE_VERSION = "survivors-1"
NIGHT = "night"
MOSTLY = 0.5            # "mostly excluded": more than half of a regime's daylight rows. A majority, not a tuned value


def calibration_requirement(alpha: float = CFG.CONFORMAL_ALPHA) -> int:
    """Fewest calibration rows for which a split-conformal interval at miscoverage ``alpha`` is finite:
    the ceil((n+1)(1-alpha))-th smallest score exists iff n >= (1 - alpha) / alpha."""
    from src.conformal_context import ess_threshold
    return int(math.ceil(ess_threshold(alpha) - 1e-9))


def regime_of(gt) -> pd.Series:
    from src.evaluate import gt_regime_label
    return gt_regime_label(np.asarray(gt, float))


# --------------------------------------------------------------------------- 4. can it train at all
def training_signal(clean_df: pd.DataFrame, alpha: float = CFG.CONFORMAL_ALPHA) -> dict:
    """Whether some irradiance regime retains enough clean calibration rows to calibrate an interval.

    Calibration rows are what the interval is fitted on: trainable rows outside the whole-day hold-out with a
    measured target and irradiance (src.models.train_and_compare calibrates on these rows' out-of-fold residuals).
    The error must also be measurable: at least one held-out day and two days to cross-validate on."""
    from src.splits import holdout_days
    needs = calibration_requirement(alpha)
    tr = clean_df.loc[clean_df["is_trainable"]]
    days = int(tr[CFG.TIME_COL].dt.normalize().nunique())
    out = {"n_days": days, "needs": needs, "alpha": alpha, "by_regime": {}, "best_regime": None, "best_n": 0,
           "dev_days": 0, "test_days": 0, "allowed": False, "refusal": None, "warning": None,
           "rule": f"some irradiance regime holds at least (1 - alpha) / alpha = {needs} clean calibration rows "
                   f"(alpha = {alpha:g})"}
    if tr.empty:
        out["refusal"] = ("No row survived cleaning, so nothing can be trained. The physics chain needs no training.")
        return out
    dev_idx, test_idx = holdout_days(tr)
    dev = tr.loc[tr.index.intersection(dev_idx)]
    out["dev_days"] = int(dev[CFG.TIME_COL].dt.normalize().nunique())
    out["test_days"] = int(tr.loc[tr.index.intersection(test_idx), CFG.TIME_COL].dt.normalize().nunique())
    cal = dev.loc[dev[POWER].notna() & dev[IRRADIANCE].notna()]
    counts = regime_of(cal[IRRADIANCE]).value_counts()
    out["by_regime"] = {str(k): int(v) for k, v in counts.items()}
    if len(counts):
        out["best_regime"], out["best_n"] = str(counts.idxmax()), int(counts.max())
    if out["test_days"] < 1 or out["dev_days"] < 2:
        out["refusal"] = (f"Cannot train: after cleaning, {days} day(s) survive; measuring the model's error needs one "
                          "held-out day and two days to cross-validate on. The physics chain is available and needs "
                          "no training.")
    elif out["best_n"] < needs:
        best = f"best regime: {out['best_regime']} W/m², {out['best_n']} rows" if out["best_regime"] else "no regime"
        out["refusal"] = (f"Cannot train: after repair, no regime retains enough clean rows to calibrate an interval "
                          f"({best}, needs {needs}). The physics chain is available and needs no training.")
    else:
        out["allowed"] = True
        if days < CFG.WARN_TRAIN_DAYS:
            out["warning"] = (f"Only {days} days of history (under {CFG.WARN_TRAIN_DAYS}, CONFIG): the hold-out is "
                              "small, so this site's measured error is itself uncertain; compare with its physics "
                              "chain.")
    return out


# --------------------------------------------------------------------------- 2. the domain narrows to clean data
def daylight(clean_df: pd.DataFrame) -> pd.Series:
    flags = clean_df.get("quality_flag", pd.Series("", index=clean_df.index)).fillna("")
    return ~flags.str.split("|").apply(lambda xs: NIGHT in xs)


def domain_exclusions(clean_df: pd.DataFrame, domain: Optional[dict] = None) -> list[dict]:
    """Irradiance regimes whose daylight rows were mostly excluded by cleaning: outside the validity domain.

    Only the part of each regime inside the min / max of what survived is counted: beyond those bounds the domain is
    already closed, so the exclusions mark the holes inside it that a min / max cannot show."""
    d = clean_df.loc[daylight(clean_df) & clean_df[IRRADIANCE].notna()]
    g = (domain or {}).get(IRRADIANCE)
    if g:
        d = d.loc[d[IRRADIANCE].between(g["min"], g["max"])]
    if d.empty:
        return []
    lab = regime_of(d[IRRADIANCE]).to_numpy()
    ok = d["is_trainable"].to_numpy(bool)
    out = []
    for r in pd.unique(lab):
        m = lab == r
        n, kept = int(m.sum()), int(ok[m].sum())
        if kept / n < 1 - MOSTLY:
            out.append({"regime": str(r), "daylight_rows": n, "clean_rows": kept,
                        "share_excluded": round(1 - kept / n, 3),
                        "why": f"{n - kept} of {n} daylight rows at {r} W/m² were excluded by cleaning"})
    return sorted(out, key=lambda x: x["regime"])


def domain_coverage(clean_df: pd.DataFrame, domain: dict, exclusions: Iterable[dict] = ()) -> Optional[dict]:
    """Share of the record's daylight measurements whose conditions lie inside the validity domain (the min / max of
    what survived, less any excluded regime). Rows without a reading of a domain input are not counted."""
    d = clean_df.loc[daylight(clean_df)]
    cols = [c for c in domain if c in d.columns]
    if d.empty or not cols:
        return None
    d = d.dropna(subset=cols)
    if d.empty:
        return None
    inside = np.ones(len(d), bool)
    for c in cols:
        v = d[c].to_numpy(float)
        inside &= (v >= domain[c]["min"]) & (v <= domain[c]["max"])
    bad = {x["regime"] for x in exclusions}
    if bad:
        inside &= ~regime_of(d[IRRADIANCE]).isin(bad).to_numpy()
    return {"share": round(float(inside.mean()), 4), "rows_inside": int(inside.sum()), "rows_observed": int(len(d)),
            "inputs": cols, "method": "share of daylight measurements inside the validity domain"}


# --------------------------------------------------------------------------- 3. the record
def _exclusion_reason(flags: str) -> str:
    xs = [x for x in str(flags or "").split("|") if x]
    return xs[0] if xs else "unflagged"


def base_record(result: dict, clean_df: pd.DataFrame, quarantine: Optional[pd.DataFrame] = None,
                columns_dropped: Iterable[dict] = (), imputed_times: Iterable = ()) -> dict:
    """What happened to the record before any model saw it: from the ingestion result and the cleaned frame."""
    by_reason: Counter = Counter()
    if quarantine is not None and len(quarantine) and "quarantine_reason" in quarantine:
        by_reason.update({f"intake: {k}": int(v) for k, v in quarantine["quarantine_reason"].value_counts().items()})
    flags = clean_df.get("quality_flag", pd.Series("", index=clean_df.index)).fillna("")
    night = ~daylight(clean_df)
    gone = ~clean_df["is_trainable"].to_numpy(bool) & ~night.to_numpy()
    by_reason.update(Counter(f"cleaning: {_exclusion_reason(f)}" for f in flags[gone]))
    reps = [r for r in result.get("repairs") or [] if r.get("outcome") == "repaired"]
    return {"rows_ingested": int(result["rows"]["in"]), "rows_night": int(night.sum()),
            "rows_imputed": len(set(imputed_times)), "values_imputed": dict(result.get("imputed") or {}),
            "rows_quarantined": {"total": int(sum(by_reason.values())), "by_reason": dict(by_reason)},
            "repairs_applied": {"total": len(reps), "rows": int(sum(r.get("rows") or 0 for r in reps)),
                                "by_type": dict(Counter(r["defect"] for r in reps))},
            "columns_dropped": list(columns_dropped),
            "rule_version": f"{result.get('cleaning_rule_version', '')}/{QUALITY_RULE_VERSION}",
            "_imputed_times": sorted(str(t) for t in imputed_times)}


def model_record(base: dict, *, df: pd.DataFrame, used: pd.Index, held_out: pd.Index, missing_input: pd.Index,
                 inputs: Iterable[str], excluded: Iterable[str], domain: dict, exclusions: list[dict],
                 calibration: dict, needs: int, test_mae: float, feature_set: str) -> dict:
    """The base record completed for one model: its own rows, inputs, domain and calibration."""
    imputed = set(base.get("_imputed_times") or ())
    used_times = df.loc[used, CFG.TIME_COL].astype(str)
    by_reason = dict(base["rows_quarantined"]["by_reason"])
    if len(missing_input):
        by_reason[f"missing an input of '{feature_set}' (gap too long to fill)"] = int(len(missing_input))
    dropped = {c["column"]: c["reason"] for c in base.get("columns_dropped") or []}
    excluded = set(excluded)
    absent = []
    for c in CFG.FEATURE_POOL:
        if c in inputs:
            continue
        why = (dropped.get(c) or ("excluded: " + ("leakage" if c not in ("module_temp", "ambient_temp")
                                                  else "thermal term dropped") if c in excluded else None)
               or ("not in this record" if c not in df.columns or df[c].isna().all() else "not in this feature set"))
        absent.append({"feature": c, "reason": why})
    trained = int(len(used))
    q = int(sum(by_reason.values()))
    rec = {k: v for k, v in base.items() if not k.startswith("_")}
    rec.update({
        "rows_trained": trained, "rows_fitted": trained - int(len(held_out)), "rows_held_out": int(len(held_out)),
        "rows_imputed": int(used_times.isin(imputed).sum()),
        "rows_quarantined": {"total": q, "by_reason": by_reason},
        "rows_daylight": base["rows_ingested"] - base["rows_night"],
        "features_absent": absent, "inputs": [c for c in CFG.FEATURE_POOL if c in inputs],
        "domain_coverage": domain_coverage(df, domain, exclusions),
        "domain_exclusions": exclusions,
        "calibration": {"needs": needs, "rows_by_regime": calibration,
                        "regimes_without_interval": sorted(k for k, n in calibration.items()
                                                           if k != "global" and n < needs)},
        "expected_error": {"mae_w": test_mae, "measured_on": f"{int(len(held_out))} held-out surviving rows "
                                                             "(whole days, trainable only)"}})
    return rec


def headline(rec: dict, name: str = "") -> str:
    """'trained on 17,240 of 18,581 rows · 1,341 excluded · 3 repairs · no wind-speed feature · domain covers 86%'.

    A fact about the model, in the order the record was built: what it trained on, what was lost, what was repaired,
    which inputs it has not got, and how much of the observed conditions its validity domain covers."""
    parts = [f"{name + ' — ' if name else ''}trained on {rec['rows_trained']:,} of {rec['rows_daylight']:,} "
             f"{'daylight ' if rec.get('rows_night') else ''}rows"]
    tail = []
    ex = rec["rows_daylight"] - rec["rows_trained"]
    if ex:
        tail.append(f"{ex:,} excluded")
    if rec.get("rows_imputed"):
        tail.append(f"{rec['rows_imputed']:,} with a gap-filled input")
    n = rec["repairs_applied"]["total"]
    if n:
        tail.append(f"{n} repair{'s' if n != 1 else ''}")
    tail += [f"no {f['feature'].replace('_', '-')} feature" for f in rec.get("features_absent") or []]
    cov = rec.get("domain_coverage")
    if cov:
        tail.append(f"domain covers {100 * cov['share']:.0f}%")
    return parts[0] + (" · " + " · ".join(tail) if tail else "")


def domain_line(rec: dict) -> Optional[str]:
    """Where the validity domain has holes the headline's coverage cannot show: regimes outside it, and regimes inside it
    without a valid interval. None when there are none. (Coverage is the share of the observed daylight conditions
    inside the domain: the min / max of the clean rows, less any mostly-excluded regime.)"""
    parts = []
    ex = rec.get("domain_exclusions") or []
    if ex:
        parts.append("Outside the validity domain: " + ", ".join(
            f"{x['regime']} W/m² ({100 * x['share_excluded']:.0f} % excluded)" for x in ex))
    no_iv = (rec.get("calibration") or {}).get("regimes_without_interval") or []
    if no_iv:
        parts.append(f"no valid interval at {', '.join(no_iv)} W/m² (fewer than {rec['calibration']['needs']} clean "
                     "rows)")
    if not parts:
        return None
    s = "; ".join(parts)
    return s[:1].upper() + s[1:] + "."
