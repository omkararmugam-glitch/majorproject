"""Automatic target-leakage detection (replaces the hardcoded electrical-column list).

``detect_leakage(df, target)`` flags a column when ANY of four rules holds:

1. ``corr``     |Pearson r| with the target >= ``CFG.LEAKAGE_CORR_THRESHOLD`` (0.99).
2. ``product``  some pair's PRODUCT reconstructs the target: r >= ``CFG.LEAKAGE_RECON_MIN_R`` AND
                median relative error <= ``CFG.LEAKAGE_RECON_RTOL``. Near-identity is required, not
                just proportionality: Isc x Voc tracks Pmax at r 0.9987 but is off by the fill
                factor (median 28 %), and is correctly NOT a reconstruction.
3. ``sum``      the same for a pair's SUM (per-string powers plus a total).
4. ``nulls``    identical missing-value pattern to the target (at least
                ``CFG.LEAKAGE_MIN_SHARED_NULLS`` missing rows): same instrument, so the column is
                unavailable exactly when the target is, and is measured with it.

Every rule is evaluated for every column, so the report says WHICH rules caught a column — on
the 2010 file Voc (r = 0.097) is caught only by rule 4, which shows the rules do real work rather
than matching a known answer.

Flagged columns are excluded from features by default. A person may acknowledge a flag as a
false positive (``ColumnMapping.acknowledge_not_leakage``); the override is recorded, never implicit.
"""
from __future__ import annotations

from itertools import combinations
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from src.config import CFG
from src.schema import IRRADIANCE, POWER, TIMESTAMP, ColumnMapping

RULE_TEXT = {
    "corr": "rule 1 (correlation)",
    "product": "rule 2 (multiplicative reconstruction)",
    "sum": "rule 3 (additive reconstruction)",
    "nulls": "rule 4 (simultaneous missingness)",
    "copy": "rule 5 (near-copy of the target)",
}


# The physical DRIVER of PV power is never a leak, however well it correlates: a clean plant's power tracks its
# plane-of-array irradiance at r >= 0.99 (that is the physics the model exists to learn). Flagging it excluded the only
# input of an irradiance-only file, so 0 features reached sklearn ("at least one array or dtype is required"), and a
# file with temperatures trained a model with no irradiance at all.
NEVER_LEAKAGE = (IRRADIANCE,)


def _numeric_columns(df: pd.DataFrame, target: str, columns: Optional[Iterable[str]]) -> list[str]:
    cols = list(columns) if columns is not None else [c for c in df.columns if c not in (target, TIMESTAMP)]
    out = []
    for c in cols:
        if c == target or c not in df.columns or c in NEVER_LEAKAGE:
            continue
        s = df[c]
        if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
            continue
        out.append(c)
    return out


def _recon(a: np.ndarray, y: np.ndarray) -> Optional[dict]:
    """r and median relative error of candidate reconstruction ``a`` of ``y`` (rows finite, y != 0)."""
    m = np.isfinite(a) & np.isfinite(y) & (np.abs(y) > 1e-9)
    if m.sum() < CFG.LEAKAGE_MIN_ROWS:
        return None
    a, y = a[m], y[m]
    if a.std() == 0 or y.std() == 0:
        return None
    r = float(np.corrcoef(a, y)[0, 1])
    rel = np.abs(a - y) / np.abs(y)
    return {"r": r, "median_rel_err": float(np.median(rel)), "max_abs_err": float(np.max(np.abs(a - y))),
            "n": int(m.sum())}


def detect_leakage(df: pd.DataFrame, target: str = POWER, columns: Optional[Iterable[str]] = None,
                   threshold: float = CFG.LEAKAGE_CORR_THRESHOLD) -> dict[str, dict]:
    """Flag columns that leak the target. Returns ``{column: {"rules", "reason", "evidence"}}``.

    ``reason`` is plain language; ``rules`` lists every rule that fired (codes ``corr``,
    ``product``, ``sum``, ``nulls``); ``evidence`` holds the numbers behind each.
    """
    y = pd.to_numeric(df[target], errors="coerce").to_numpy(float)
    cols = _numeric_columns(df, target, columns)
    found: dict[str, dict] = {}

    def flag(col: str, rule: str, text: str, ev: dict) -> None:
        f = found.setdefault(col, {"rules": [], "reasons": [], "evidence": {}})
        if rule not in f["rules"]:
            f["rules"].append(rule)
            f["reasons"].append(text)
        f["evidence"].setdefault(rule, ev)

    vals = {c: pd.to_numeric(df[c], errors="coerce").to_numpy(float) for c in cols}

    # rule 1 — correlation
    for c in cols:
        a = vals[c]
        m = np.isfinite(a) & np.isfinite(y)
        if m.sum() < CFG.LEAKAGE_MIN_ROWS or a[m].std() == 0 or y[m].std() == 0:
            continue
        r = float(np.corrcoef(a[m], y[m])[0, 1])
        if abs(r) >= threshold:
            flag(c, "corr", f"correlates r = {r:.4f} with {target} (threshold {threshold:g}): it is effectively "
                            f"the same signal as the target", {"r": r, "n": int(m.sum())})

    # rule 5 — a near-copy of the target, robust to outliers: Pearson r is dragged down by a handful of bad rows
    # (one 999 W duplicate, one negative power), a copy still matches the target on almost every row
    for c in cols:
        a = vals[c]
        m = np.isfinite(a) & np.isfinite(y) & (np.abs(y) > 1e-9)
        if m.sum() < CFG.LEAKAGE_MIN_ROWS:
            continue
        rel = np.abs(a[m] - y[m]) / np.abs(y[m])
        share = float((rel <= CFG.LEAKAGE_RECON_RTOL).mean())
        if share >= CFG.LEAKAGE_COPY_SHARE:
            flag(c, "copy", f"equals {target} within {100 * CFG.LEAKAGE_RECON_RTOL:g} % on {100 * share:.1f} % of "
                            f"rows (median error {100 * float(np.median(rel)):.3f} %): a copy of the target",
                 {"share_within_rtol": share, "median_rel_err": float(np.median(rel)), "n": int(m.sum())})

    # rules 2 and 3 — pairwise reconstruction (near-identity, not mere proportionality)
    cand = cols[:CFG.LEAKAGE_MAX_PAIR_COLUMNS]
    for a_col, b_col in combinations(cand, 2):
        for rule, op, sym, why in (("product", np.multiply, "×", "e.g. current × voltage at the power point"),
                                   ("sum", np.add, "+", "e.g. per-string powers adding up to the total")):
            st = _recon(op(vals[a_col], vals[b_col]), y)
            if st is None or st["r"] < CFG.LEAKAGE_RECON_MIN_R or st["median_rel_err"] > CFG.LEAKAGE_RECON_RTOL:
                continue
            text = (f"{a_col} {sym} {b_col} reconstructs {target} (r = {st['r']:.5f}, median error "
                    f"{100 * st['median_rel_err']:.2f} %; {why})")
            ev = {"pair": [a_col, b_col], **st}
            flag(a_col, rule, text, ev)
            flag(b_col, rule, text, ev)

    # rule 4 — simultaneous missingness
    y_null = ~np.isfinite(y) | pd.isna(df[target]).to_numpy()
    n_null = int(y_null.sum())
    if n_null >= CFG.LEAKAGE_MIN_SHARED_NULLS:
        for c in cols:
            c_null = pd.isna(df[c]).to_numpy()
            if np.array_equal(c_null, y_null):
                flag(c, "nulls", f"missing in exactly the same {n_null} rows as {target}: the same instrument "
                                 "records both, so it is measured together with the target and unavailable "
                                 "whenever the target is", {"shared_null_rows": n_null})

    out = {}
    for c, f in found.items():
        out[c] = {"rules": f["rules"], "rule_names": [RULE_TEXT[r] for r in f["rules"]],
                  "reason": "; ".join(f["reasons"]), "evidence": f["evidence"]}
    return out


def annotate_mapping(df_canonical: pd.DataFrame, mapping: ColumnMapping) -> dict[str, dict]:
    """Run ``detect_leakage`` on a canonical frame and store the result in ``mapping.leakage``,
    keyed by SOURCE column name (so the user sees their own column names)."""
    found = detect_leakage(df_canonical, POWER)
    to_source = {canon: src for canon, src in mapping.columns.items()}
    mapping.leakage = {to_source.get(c, c): v for c, v in found.items()}
    mapping.leakage_overrides = [c for c in mapping.leakage_overrides if c in mapping.leakage]
    return mapping.leakage
