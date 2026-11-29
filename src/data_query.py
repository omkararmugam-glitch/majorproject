"""DATA_QUERY: a bounded set of parameterised queries over the ACTIVE site's cleaned record (no generated code).

Every query runs against one site, named by the ActiveContext (src.context); without one it raises. Every statement
names that site, and the result carries ``site_id`` so re-execution verifies against the same record.

Every result records the exact query, so a DATA evidence item can be verified by re-execution
(``verify_by_reexecution``). Columns and operations are whitelisted; anything else raises
``QueryError`` (a structured failure, never arbitrary computation).
"""
from __future__ import annotations

import pandas as pd

from src.config import CFG

COLUMNS = ("power", "irradiance", "module_temp", "ambient_temp", "wind_speed")
OPS = ("correlation", "argmax_group_mean", "argmin_group_mean", "group_means", "mean_in_band", "mean_in_month",
       "mean_difference", "flag_count", "distinct_days_where", "max_with_time", "summary")
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


class QueryError(ValueError):
    pass


def _frame(site_id: str) -> pd.DataFrame:
    from src.site_data import load_site_clean
    return load_site_clean(site_id)


def _rows(q: dict, site_id: str) -> pd.DataFrame:
    df = _frame(site_id)
    return df if q.get("rows", "trainable") == "all" else df.loc[df["is_trainable"]]


def _col(name: str) -> str:
    if name not in COLUMNS:
        raise QueryError(f"column {name!r} not allowed (allowed: {COLUMNS})")
    return name


def _group_key(d: pd.DataFrame, by: str) -> pd.Series:
    t = d[CFG.TIME_COL]
    if by == "month":
        return t.dt.month
    if by == "hour":
        return t.dt.hour
    raise QueryError(f"group by {by!r} not allowed (month|hour)")


def run(q: dict, ctx=None) -> dict:
    """Execute one whitelisted query on the active site. Returns ``{"query", "value", "statement", "site_id", ...}``."""
    from src.context import require
    site = require(ctx, "data_query").site_id
    out = _run(q, site)
    out["site_id"] = site
    return out


def _run(q: dict, site: str) -> dict:
    from src.site_data import labels
    rec = labels(site)["record"]                     # names the site's record in every statement
    op = q.get("op")
    if op not in OPS:
        raise QueryError(f"operation {op!r} not allowed (allowed: {OPS})")
    d = _rows(q, site)
    scope = "trainable (unflagged) rows" if q.get("rows", "trainable") != "all" else "all rows"
    if op == "correlation":
        x, y = _col(q["x"]), _col(q["y"])
        v = round(float(d[x].corr(d[y])), 4)
        return {"query": q, "value": v, "n": int(len(d)),
                "statement": f"Pearson correlation between {x} and {y} in {rec} ({scope}, n={len(d)}) is {v}."}
    if op in ("argmax_group_mean", "argmin_group_mean", "group_means"):
        val = _col(q["value"])
        g = d.groupby(_group_key(d, q["by"]))[val].mean().round(2)
        if op == "group_means":
            label = (lambda k: MONTHS[k - 1]) if q["by"] == "month" else (lambda k: f"{k:02d}h")
            return {"query": q, "value": {int(k): float(v) for k, v in g.items()},
                    "statement": f"Mean {val} by {q['by']} ({scope}): "
                                 + ", ".join(f"{label(int(k))} {v:.2f}" for k, v in g.items()) + "."}
        k = int(g.idxmax() if op == "argmax_group_mean" else g.idxmin())
        word = "highest" if op == "argmax_group_mean" else "lowest"
        name = MONTHS[k - 1] if q["by"] == "month" else f"hour {k}"
        return {"query": q, "value": k, "group_value": float(g.loc[k]),
                "statement": f"The {word} mean {val} by {q['by']} ({scope}) was in {name} ({q['by']} {k}): "
                             f"{float(g.loc[k]):.2f}."}
    if op == "mean_in_band":
        val, band = _col(q["value"]), _col(q["band_col"])
        m = (d[band] >= q["lo"]) & (d[band] < q["hi"])
        v = round(float(d.loc[m, val].mean()), 2)
        return {"query": q, "value": v, "n": int(m.sum()),
                "statement": f"Mean {val} when {band} was in [{q['lo']}, {q['hi']}) ({scope}, n={int(m.sum())}) was {v}."}
    if op == "mean_in_month":
        val = _col(q["value"])
        mo = int(q["month"])
        v = round(float(d.loc[d[CFG.TIME_COL].dt.month == mo, val].mean()), 2)
        return {"query": q, "value": v, "statement": f"Mean {val} in {MONTHS[mo - 1]} 2010 ({scope}) was {v}."}
    if op == "mean_difference":
        a, b = _col(q["a"]), _col(q["b"])
        thr = float(q.get("irradiance_above", 800))
        m = d["irradiance"] > thr
        v = round(float((d.loc[m, a] - d.loc[m, b]).mean()), 2)
        return {"query": q, "value": v, "n": int(m.sum()),
                "statement": f"Mean {a} minus {b} when irradiance > {thr:g} W/m² ({scope}, n={int(m.sum())}) was {v}."}
    if op == "flag_count":
        flag = str(q["flag"])
        if not flag.replace("_", "").replace(":", "").isalnum():
            raise QueryError("bad flag name")
        n = int(_frame(site)["quality_flag"].str.split("|").apply(lambda xs: flag in xs).sum())
        return {"query": q, "value": n, "statement": f"Cleaning flagged {n} rows as {flag} in {rec}."}
    if op == "distinct_days_where":
        if q.get("where") != "power is null":
            raise QueryError("only 'power is null' is supported")
        df = _frame(site)
        n = int(df.loc[df[CFG.TARGET].isna(), CFG.TIME_COL].dt.normalize().nunique())
        return {"query": q, "value": n, "statement": f"Power is missing on {n} distinct days of {rec}."}
    if op == "max_with_time":
        val = _col(q["value"])
        i = d[val].idxmax()
        v, ts = float(d.loc[i, val]), str(d.loc[i, CFG.TIME_COL])
        return {"query": q, "value": v, "timestamp": ts,
                "statement": f"The highest {val} in {rec} ({scope}) was {v:g} at {ts}."}
    if op == "summary":
        val = _col(q["value"])
        s = d[val].describe().round(2)
        return {"query": q, "value": {k: float(v) for k, v in s.items()},
                "statement": f"{val} ({scope}): mean {s['mean']}, median {s['50%']}, min {s['min']}, max {s['max']}, n {int(s['count'])}."}
    raise QueryError(op)


REEXECUTORS: dict = {}     # op -> re-executor, registered by evidence modules outside src (never seen by the router)


def verify_by_reexecution(result: dict) -> bool:
    """DATA evidence verification rule: re-run the recorded query on the SAME site and compare the value exactly."""
    if result.get("query", {}).get("op") in REEXECUTORS:
        return REEXECUTORS[result["query"]["op"]](result)
    try:
        return _run(result["query"], result["site_id"])["value"] == result["value"]
    except QueryError:
        return False
