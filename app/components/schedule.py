"""Forecast: the row-level schedule. What is predicted, interval by interval, and was it right.

Sites answers "what happened, and why" (record, KPIs, chart, findings, summaries); this page never shows a chart, a
findings list or a summary. It shows one table, and every number in it is computed by ``src`` (nothing re-derived):

  replay rows        src.expectation.replay: the site's own model over its own measured record (every row has an actual)
  no prediction      src.predict.detect_ood on each row's own inputs: a hard reason means no number at all
  interval           the model's split-conformal half-width for the row's irradiance regime (src.evaluate.gt_regime_label,
                     sidecar ``conformal.half_width_by_regime``); A7 where the regime's calibration count (its effective
                     sample, sidecar ``calibration_rows_by_regime``) is below (1 - alpha) / alpha
  regime             src.physics_extended.detect_clear (Reno-Hansen, pvlib)
  live rows          src.predict.predict_day_profile on the forecast weather source, bounded by src.targets.source_horizon

Replay is the default: every row carries predicted, interval, actual, residual and whether the outcome fell inside, so
the table can be audited. Live mode makes a different claim (no outcome exists yet): it drops actual, residual and
status, carries the weather tier per row, and shows NO expected-error figure, because tier-3 error has never been
measured on this record. The what-if (a cloud and a temperature shift) is hypothetical throughout, is never written to
the archive, and gives no number where a shifted input leaves the validity domain.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st

from app import theme
from app.components import fmt, ui
from src.config import CFG

STATUS = ("inside", "outside", "no prediction", "no interval")
FILTERS = ("Daylight", "Peak window", "All intervals")
TICK = "0.4s"                 # rows appear as the replay reaches them: one fragment step per tick
ROWS_PER_TICK = 24
PEAK_SHARE = 0.8              # peak window: hours whose median irradiance is >= this share of the best hour's median


def _wkey(sid: str) -> str:
    return f"fc_window@{sid}"


def link_to_rows(sid: str, start, end) -> None:
    """Sites -> Forecast: open the rows of a window (a finding's days). Called from a Sites button."""
    st.session_state[_wkey(sid)] = (pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize())
    st.session_state[f"fc_mode@{sid}"] = "Replay"


# --------------------------------------------------------------------------- inputs, all from src
@st.cache_data(show_spinner=False, max_entries=8)
def _replay(sid: str, version: str) -> pd.DataFrame:
    from src import expectation as E
    return E.replay(sid).sort_values("local").reset_index(drop=True)


@st.cache_data(show_spinner=False, max_entries=8)
def _clear(sid: str, version: str) -> pd.Series:
    """Clear-sky flag per timestamp: the cached file when the physics script wrote one, else computed in memory."""
    from src.physics_extended import detect_clear
    from src.registry import site_dir
    p = site_dir(sid) / "physics" / "clearsky.parquet"
    df = pd.read_parquet(p) if p.exists() else detect_clear(sid)
    s = pd.Series(df["clear"].to_numpy(), index=pd.DatetimeIndex(df[CFG.TIME_COL]))
    return s[~s.index.duplicated()]


@st.cache_data(show_spinner=False, max_entries=8)
def _record(sid: str, version: str) -> pd.DataFrame:
    from src.site_data import load_site_clean
    return load_site_clean(sid)


@st.cache_data(show_spinner=False, max_entries=8)
def peak_hours(sid: str, version: str) -> list[int]:
    """The site's own peak window: hours of day whose median irradiance reaches PEAK_SHARE of the best hour's."""
    rec = _record(sid, version)
    med = rec.groupby(rec[CFG.TIME_COL].dt.hour)["irradiance"].median().dropna()
    return sorted(int(h) for h, v in med.items() if v >= PEAK_SHARE * med.max()) if len(med) else []


def _model(sid: str):
    from src.models import load_model
    from src.registry import has_model
    if has_model("conditional_env", sid):
        return load_model("conditional_env", sid)
    return None, None


def _tz(sid: str) -> str:
    from src.registry import site_metadata
    off = site_metadata(sid).get("utc_offset_hours")
    if off is None:
        return "site clock (offset not established)"
    h, m = int(abs(off)), int(round(abs(off) % 1 * 60))
    return f"site local, UTC{'+' if off >= 0 else '−'}{h:02d}:{m:02d}"


# --------------------------------------------------------------------------- the rows
def build(sid: str, start: pd.Timestamp, end: pd.Timestamp, cloud: float = 0.0, dtemp: float = 0.0) -> pd.DataFrame:
    """Replay rows in [start, end) with their status. ``cloud`` / ``dtemp``: the what-if (hypothetical)."""
    from src import expectation as E
    from src.conformal_context import ess_threshold
    from src.contracts import HARD_OOD_REASONS
    from src.evaluate import gt_regime_label
    from src.features import conditional_features
    from src.predict import detect_ood, power_bounds
    from src.registry import site_geometry_or_none
    from src.schema import AMBIENT_TEMP, IRRADIANCE, MODULE_TEMP, WIND_SPEED
    from src.solar import module_temperature
    version = str(E.model_version(sid))
    rep = _replay(sid, version)
    w = rep[(rep["local"] >= start) & (rep["local"] < end)].reset_index(drop=True)
    hypothetical = bool(cloud or dtemp)
    rows = pd.DataFrame({CFG.TIME_COL: w["local"], IRRADIANCE: w["irradiance"] * (1 - cloud),
                         MODULE_TEMP: w["module_temp"] + dtemp, AMBIENT_TEMP: w["ambient_temp"] + dtemp,
                         WIND_SPEED: w["wind_speed"]})
    model, meta = _model(sid)
    need = ess_threshold(CFG.CONFORMAL_ALPHA)
    out = pd.DataFrame({"local": w["local"], "irradiance": rows[IRRADIANCE], "ambient": rows[AMBIENT_TEMP],
                        "irradiance_measured": w["irradiance"]})      # filters read the measured row, never the shift
    measured_cell = rows[MODULE_TEMP].notna()
    est = module_temperature(rows[IRRADIANCE].to_numpy(float), rows[AMBIENT_TEMP].to_numpy(float),
                             rows[WIND_SPEED].fillna(0).to_numpy(float)) if rows[AMBIENT_TEMP].notna().any() \
        else np.full(len(rows), np.nan)
    out["cell"] = np.where(measured_cell, rows[MODULE_TEMP], est)
    out["cell_derived"] = ~measured_cell.to_numpy()
    cl = _clear(sid, version)
    flag = cl.reindex(pd.DatetimeIndex(w["local"])).to_numpy()
    out["regime"] = ["clear" if f is True else "cloudy" if f is False else "—" for f in flag]
    out["regime"] = np.where(pd.isna(flag), "—", out["regime"])
    out["holdout"] = w["holdout"].to_numpy(bool)
    out["model"] = w["model_name"].astype(str)
    out["version"] = w["model_version"].astype(str)
    out["actual"] = np.nan if hypothetical else w["actual_w"]
    reg = gt_regime_label(rows[IRRADIANCE]).to_numpy()
    out["gt_regime"] = reg
    if model is not None:
        X = conditional_features(rows, meta["feature_set"], features=meta["features"], site=site_geometry_or_none(sid))
        lo, hi = power_bounds(meta)
        pred = np.clip(model.predict(X).astype(float), lo, hi) if hypothetical else w["expected_w"].to_numpy(float)
        reasons = []
        for i in range(len(rows)):
            base = {k: float(rows[k].iloc[i]) for k in (IRRADIANCE, MODULE_TEMP, AMBIENT_TEMP, WIND_SPEED)
                    if pd.notna(rows[k].iloc[i])}
            reasons.append([r.value for r in detect_ood(X.iloc[i], base, meta)[0]])
        hard = np.array([bool(set(r) & {h.value for h in HARD_OOD_REASONS}) for r in reasons], bool)
        conf = meta.get("conformal") or {}
        halves, counts = conf.get("half_width_by_regime") or {}, conf.get("calibration_rows_by_regime")
        half = np.array([halves.get(r, np.nan) for r in reg], float)      # no regime half-width: no interval (A7)
        ess = np.array([float(counts.get(r, 0)) if counts else np.nan for r in reg], float)
        a7 = np.isnan(half) | (np.isfinite(ess) & (ess < need))
        out["ood"] = ["; ".join(r) for r in reasons]
    else:                                                                # the ladder's physics rung: no interval
        pred = w["expected_w"].to_numpy(float)
        hard = np.zeros(len(w), bool)
        half, ess, a7 = np.full(len(w), np.nan), np.full(len(w), np.nan), np.ones(len(w), bool)
        out["ood"] = ""
    out["predicted"] = np.where(hard, np.nan, pred)
    out["low"] = np.where(hard | a7, np.nan, pred - half)
    out["high"] = np.where(hard | a7, np.nan, pred + half)
    out["ess"], out["ess_need"] = ess, need
    out["residual"] = out["actual"] - out["predicted"]
    inside = (out["actual"] >= out["low"]) & (out["actual"] <= out["high"])
    out["status"] = np.where(hard, "no prediction", np.where(a7, "no interval",
                                                             np.where(inside, "inside", "outside")))
    if hypothetical:
        out["status"] = np.where(hard, "no prediction", "hypothetical")
    out.attrs.update(hypothetical=hypothetical, physics=model is None, need=need, cloud=cloud, dtemp=dtemp,
                     counts_recorded=bool(model is not None and (meta.get("conformal") or {}).get(
                         "calibration_rows_by_regime")))
    return out


def apply_filter(df: pd.DataFrame, which: str, peak: list[int]) -> pd.DataFrame:
    if which == "Daylight":
        return df[df["irradiance_measured"].fillna(0) >= CFG.NIGHT_IRRADIANCE_W]
    if which == "Peak window" and peak:
        return df[df["local"].dt.hour.isin(peak)]
    return df


# --------------------------------------------------------------------------- the table (one CCv2 element)
_TABLE_JS = """
export default function (component) {
  const { data, parentElement, setTriggerValue } = component
  const root = parentElement.querySelector("#sched")
  if (!root || !data) return
  const t = data.tokens || {}
  for (const [k, v] of Object.entries(t)) root.style.setProperty("--" + k, v)
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]))
  const head = "<tr>" + data.columns.map((c) => `<th class="${c.num ? "n" : ""}" title="${esc(c.help || "")}">${esc(c.label)}</th>`).join("") + "</tr>"
  const body = data.rows.map((r, i) => {
    const cls = "st-" + r.status.replace(/ /g, "-") + (data.selected === i ? " sel" : "")
    const tds = data.columns.map((c) => {
      const cell = r.cells[c.key] || {}
      return `<td class="${c.num ? "n" : ""}" title="${esc(cell.tip || "")}">${esc(cell.text ?? "")}</td>`
    }).join("")
    return `<tr class="${cls}" data-i="${i}">${tds}</tr>`
  }).join("")
  root.innerHTML = `<table><thead>${head}</thead><tbody>${body}</tbody></table>`
  root.querySelectorAll("tbody tr").forEach((tr) => {
    tr.onclick = () => setTriggerValue("row", Number(tr.dataset.i))
  })
}
"""

_TABLE_CSS = """
#sched { max-height: clamp(260px, 42vh, 460px); overflow: auto; border: 1px solid var(--border); border-radius: 8px; }
table { width: 100%; border-collapse: collapse; font-family: var(--font-ui); font-size: 0.86rem; color: var(--text); }
th { position: sticky; top: 0; background: var(--surface); color: var(--text_muted); font-weight: 500; text-align: left;
     padding: 6px 10px; border-bottom: 1px solid var(--border); white-space: nowrap; cursor: help; }
td { padding: 5px 10px; border-bottom: 1px solid var(--border); white-space: nowrap; }
th.n, td.n { text-align: right; }
td.n { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }
tbody tr { cursor: pointer; }
tbody tr:hover { background: var(--surface); }
tr.st-outside td { color: var(--state_caution); font-weight: 600; }
tr.st-outside td:first-child { box-shadow: inset 3px 0 0 var(--state_caution); }
tr.st-no-prediction td { color: var(--state_refused); }
tr.st-no-interval td:nth-last-child(1) { color: var(--text_muted); font-style: italic; }
tr.st-hypothetical td { color: var(--prov_model); }
tr.sel td { background: var(--border); }
"""

def _table_component():
    """Registered on each call: the registry belongs to the running Streamlit runtime (a server restart or a headless
    test session starts a new one while this module stays imported). Re-registering the same definition is idempotent."""
    return st.components.v2.component("forecast_schedule", html='<div id="sched"></div>', css=_TABLE_CSS,
                                      js=_TABLE_JS)


def _tokens() -> dict:
    keys = ("text", "text_muted", "surface", "border", "state_caution", "state_refused", "prov_model", "accent")
    return {**{k: theme.token(k) for k in keys}, "font-ui": f"'{theme.FONT_UI}', system-ui, sans-serif",
            "font-mono": f"'{theme.FONT_MONO}', ui-monospace, monospace"}


def _num(v, nd=1) -> str:
    return "" if v is None or (isinstance(v, float) and not np.isfinite(v)) or pd.isna(v) else f"{v:,.{nd}f}"


def replay_columns(alpha: float, hypothetical: bool) -> list[dict]:
    pct = int(round(100 * (1 - alpha)))
    cols = [{"key": "time", "label": "Timestamp"}, {"key": "regime", "label": "Regime",
                                                   "help": "clear / cloudy from pvlib detect_clearsky (Reno-Hansen)"},
            {"key": "irr", "label": "Irradiance W/m²", "num": True, "help": "T1 = measured on site"},
            {"key": "amb", "label": "Ambient °C", "num": True},
            {"key": "cell", "label": "Cell °C", "num": True, "help": "* = derived (Faiman), not measured"},
            {"key": "pred", "label": "Predicted W" + (" (hypothetical)" if hypothetical else ""), "num": True},
            {"key": "int", "label": f"{pct} % interval (conformal)", "num": True,
             "help": "split conformal, Mondrian by irradiance regime; empty = no valid interval (hover for the ESS)"}]
    if not hypothetical:
        cols += [{"key": "act", "label": "Actual W", "num": True}, {"key": "res", "label": "Residual W", "num": True,
                                                                    "help": "actual − predicted"}]
    cols.append({"key": "status", "label": "Status"})
    return cols


def replay_rows(df: pd.DataFrame) -> list[dict]:
    out = []
    for _, r in df.iterrows():
        nopred = r["status"] == "no prediction"
        if np.isfinite(r["ess"]):
            ess_tip = f"effective calibration sample {r['ess']:g} (needs {r['ess_need']:g})"
        else:
            ess_tip = "effective calibration sample not recorded in this model's sidecar"
        int_tip = ("no valid interval: " + ess_tip if r["status"] == "no interval" and not np.isnan(r["ess"])
                   else "no valid interval: this regime has no calibrated half-width" if r["status"] == "no interval"
                   else ess_tip)
        if r["model"] == "pvwatts_physics":
            int_tip = "the physics chain carries no interval"
        cells = {
            "time": {"text": f"{r['local']:%Y-%m-%d %H:%M}"}, "regime": {"text": r["regime"]},
            "irr": {"text": f"{_num(r['irradiance'], 0)} T1", "tip": "tier 1: measured on site"},
            "amb": {"text": _num(r["ambient"])},
            "cell": {"text": _num(r["cell"]) + (" *" if r["cell_derived"] else ""),
                     "tip": "derived: Faiman estimate from irradiance, air temperature and wind" if r["cell_derived"]
                     else "measured"},
            "pred": {"text": "" if nopred else _num(r["predicted"]),
                     "tip": ("outside the validity domain: " + r["ood"]) if nopred else ""},
            "int": {"text": "" if np.isnan(r["low"]) else f"{_num(r['low'])} – {_num(r['high'])}", "tip": int_tip},
            "act": {"text": _num(r["actual"])},
            "res": {"text": "" if nopred or pd.isna(r["residual"]) else f"{r['residual']:+,.1f}".replace("-", "−")},
            "status": {"text": r["status"], "tip": r["ood"] if nopred else ""}}
        out.append({"status": r["status"], "cells": cells})
    return out


def table(columns: list[dict], rows: list[dict], key: str, selected: Optional[int]) -> Optional[int]:
    """Draw the schedule; returns the index of a row clicked in this run, else None."""
    res = _table_component()(data={"columns": columns, "rows": rows, "tokens": _tokens(), "selected": selected}, key=key,
                 on_row_change=lambda: None)
    return getattr(res, "row", None)


# --------------------------------------------------------------------------- footer and provenance
def _rows_word(n: int) -> str:
    return f"{fmt.count(n)} row" + ("" if n == 1 else "s")


def footer(df: pd.DataFrame) -> str:
    n = len(df)
    if df.attrs.get("hypothetical"):
        nop = int((df["status"] == "no prediction").sum())
        return (f"{_rows_word(n)} shown · hypothetical: never archived · {fmt.count(nop)} with no number "
                "(a shifted input left the validity domain)")
    judged = df[df["status"].isin(["inside", "outside"])]
    out_n = int((judged["status"] == "outside").sum())
    nominal = 1 - CFG.CONFORMAL_ALPHA
    cov = f"{100 * (1 - out_n / len(judged)):.1f} %" if len(judged) else "—"
    ho = judged[judged["holdout"]]
    ho_txt = (f" · hold-out rows only {100 * (ho['status'] == 'inside').mean():.1f} % of {fmt.count(len(ho))}"
              if len(ho) else "")
    return (f"{_rows_word(n)} shown · {fmt.count(out_n)} outside the interval · realised coverage {cov} of "
            f"{fmt.count(len(judged))} judged rows against nominal {100 * nominal:.0f} %{ho_txt}")


def provenance(sid: str, r: pd.Series) -> None:
    """Model and version, weather tier and source, the effective sample behind the interval, the cleaning record of the
    row's inputs, and the ladder rungs in force."""
    import json
    from src.registry import site_dir
    rec = _record(sid, r["version"])
    hit = rec[rec[CFG.TIME_COL] == r["local"]]
    flag = (hit["quality_flag"].iloc[0] if len(hit) else "") or "none (kept)"
    origin = (hit["provenance"].iloc[0] if len(hit) and "provenance" in hit else "MEASURED")
    trace_p = site_dir(sid) / "decision_trace.json"
    trace = json.loads(trace_p.read_text(encoding="utf-8")) if trace_p.exists() else {}
    day = r["local"].normalize()
    repairs = [x["defect"] for x in trace.get("repairs", []) if x.get("outcome") == "repaired"
               and any(pd.Timestamp(d).normalize() == day for d in x.get("days") or [])]
    imputed = trace.get("imputed") or {}
    times = {pd.Timestamp(t) for v in imputed.values() if isinstance(v, list) for t in v
             if isinstance(t, str) and t[:2] in ("19", "20")}
    rungs = [f"{x.get('ladder')}: {x.get('rung')}" for x in trace.get("ladders", [])]
    if not rungs:
        fp = site_dir(sid) / "fitted_parameters.json"
        if fp.exists():
            ps = json.loads(fp.read_text(encoding="utf-8")).get("parameters", {})
            rungs = [f"{k}: {v.get('rung') or v.get('method', '')}"[:140] for k, v in ps.items()
                     if isinstance(v, dict) and (v.get("rung") or k in ("rated_capacity_w", "location"))]
    ess = (f"{r['ess']:g} (needs {r['ess_need']:g})" if np.isfinite(r["ess"]) else
           "not recorded in this model's sidecar (trained before per-regime calibration counts were kept)")
    items = [("Model", f"{r['model']} · version {r['version']}"),
             ("Weather", "tier 1 · measured on site (the site's own record)"),
             ("Interval", f"split conformal, Mondrian by irradiance regime {r['gt_regime']} · α {CFG.CONFORMAL_ALPHA:g}"
                          f" · effective calibration sample {ess}"),
             ("Inputs", f"{origin.lower()} · quality flag {flag}"
                        + (f" · repaired that day: {', '.join(repairs)}" if repairs else " · no repair that day")
                        + (" · imputed" if r["local"] in times else " · not imputed")),
             ("In training", "hold-out day (never seen in training)" if r["holdout"] else "development day (in-sample)"),
             ("Ladder rungs in force", "; ".join(rungs) or "not recorded for this site")]
    if r["ood"]:
        items.insert(3, ("Validity domain", r["ood"]))
    st.html('<div class="card card-notice"><h4>' + ui.icon("info") + ui.e(f"Row {r['local']:%Y-%m-%d %H:%M}")
            + "</h4>" + "".join(f'<p><b>{ui.e(k)}</b> · <span class="num">{ui.e(v)}</span></p>' for k, v in items)
            + "</div>")


# --------------------------------------------------------------------------- live mode
def live(sid: str) -> None:
    """The live schedule: forecast weather, tier per row, no actual / residual / status, no expected error."""
    from src.predict import predict_day_profile
    from src.registry import site_metadata
    from src.site_state import has_geographic_coordinates
    from src.weather import WeatherUnavailable
    meta = site_metadata(sid)
    if not has_geographic_coordinates(meta):
        ui.notice("This site's location was inferred, not read from its file, so the forecast weather source cannot "
                  "be queried for it. Replay is the claim this site supports.", "refused", "refused",
                  "Live mode unavailable")
        return
    from src.targets import source_horizon
    try:
        hz = source_horizon(meta)
    except WeatherUnavailable as exc:
        from app.components.privacy import handle
        if handle(exc, f"schedule_{sid}"):              # held back by the coordinate-sharing setting: the notice
            return
        ui.error_state("Forecast weather unavailable", f"{type(exc).__name__}: {exc}",
                       "try again later. Nothing was forecast or logged; the site and its archive are unchanged.",
                       glyph="offline")
        return
    today = pd.Timestamp.now().normalize()
    last = pd.Timestamp(hz["last_date"])
    day = st.date_input("Forecast day (bounded by what the weather source serves)", today, min_value=today,
                        max_value=last, key=f"fc_live_day@{sid}")
    prof = predict_day_profile(day, meta["latitude"], meta["longitude"], meta.get("tilt"), meta.get("azimuth"),
                               rated_capacity_w=meta.get("rated_capacity_w"))
    if prof.attrs.get("error"):
        ui.notice(prof.attrs["error"], "refused", "refused", "No forecast for this day")
        return
    st.session_state[f"fc_live_profile@{sid}"] = {     # what the report downloads read (never refetched there)
        "day": str(day), "profile": prof.copy(), "weather_source": prof.attrs.get("weather_source"),
        "model_name": prof.attrs.get("model_name")}
    # no interval column either: the interval was calibrated on tier-1 (measured) weather, and showing it beside a
    # tier-3 forecast would imply an error figure that has never been measured on this record
    cols = [{"key": "time", "label": "Timestamp"}, {"key": "tier", "label": "Weather tier"},
            {"key": "irr", "label": "Irradiance W/m²", "num": True}, {"key": "amb", "label": "Ambient °C", "num": True},
            {"key": "cell", "label": "Cell °C *", "num": True, "help": "derived from the forecast weather"},
            {"key": "pred", "label": "Predicted W", "num": True}]
    rows = []
    for _, r in prof.iterrows():
        nopred = pd.isna(r["predicted_pmax"])
        rows.append({"status": "no prediction" if nopred else "live", "cells": {
            "time": {"text": f"{pd.Timestamp(r[CFG.TIME_COL]):%Y-%m-%d %H:%M}"},
            "tier": {"text": "3 · forecast", "tip": str(prof.attrs.get("weather_source") or "forecast")},
            "irr": {"text": _num(r["irradiance"], 0)}, "amb": {"text": _num(r["ambient_temp"])},
            "cell": {"text": _num(r["module_temp"]) + " *"},
            "pred": {"text": "" if nopred else _num(r["predicted_pmax"]), "tip": r["ood_reasons"] if nopred else ""}}})
    table(cols, rows, f"fc_live_table@{sid}", None)
    st.caption(f"{fmt.count(len(rows))} rows · model {prof.attrs.get('model_name')} · weather tier 3 (forecast)")
