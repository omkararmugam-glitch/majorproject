"""``build_context(kind, site_id, run_id)``: everything a report shows, as a plain dict, read from the app's stored
results for one site and one run (model version). Nothing is computed for display that the app does not already hold,
except plain arithmetic over stored rows (sums, means, shares), each labelled with its definition and its n.

Kinds:
  data      "Data quality & cleaning report"   the ingestion record: mapping, repairs, quarantine, QC, gaps, EDA
  sites     "Site status report"               identity, state and tier, claims, validation evidence, history
  forecast  "Prediction report: <MODE>"        Forecast, Replay or Live, as the Forecast page shows it

``opts`` carries what only the page knows (the uploaded file's SHA-256, the forecast window and mode, the live
profile the page fetched). The builders never fetch weather, never call an LLM and never write anything.

Every report repeats the app's caveats: site state, capability tier, location read or inferred, the timezone used and
A8 refusals. A value the app does not hold is printed as "not recorded" or "not measured" with the app's own reason.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np
import pandas as pd

from reports import _util as U

KINDS = ("data", "sites", "forecast")
TITLES = {"data": "Data quality & cleaning report", "sites": "Site status report", "forecast": "Prediction report"}
PROV_LABEL = {"read": "read from file", "edited": "entered by user", "inferred": "inferred from the data",
              "fitted": "inferred from the data (fitted)", "measured": "measured", "absent": "not available"}
SETTINGS = (("latitude", "Latitude", "°"), ("longitude", "Longitude", "°"), ("altitude_m", "Altitude", "m"),
            ("utc_offset_hours", "Timezone", ""), ("tilt", "Tilt", "°"), ("azimuth", "Azimuth", "°"),
            ("rated_capacity_w", "Capacity", "W"))
A8_NOTE = ("A8 (input data rejected) refusals are shown on the page when a forecast's inputs do not survive cleaning; "
           "the app does not store them, so none can be listed here.")


class NothingToReport(LookupError):
    """There is no stored result for this site / run / kind yet (the message says what is missing)."""


# --------------------------------------------------------------------------- shared
def _meta(site_id: str) -> dict:
    from src.registry import site_metadata
    try:
        return site_metadata(site_id)
    except KeyError as exc:
        raise NothingToReport(f"site {site_id!r} is not registered") from exc


def _trace(site_id: str, run_id: Optional[str]) -> Optional[dict]:
    return U.read_json(site_id, run_id, "decision_trace.json")


def _aux_column(site_id: str, run_id: Optional[str], word: str) -> Optional[str]:
    cm = U.read_json(site_id, run_id, "column_mapping.json") or {}
    return next((c for c in cm.get("auxiliary") or [] if word in str(c).lower()), None)


def setting_rows(site_id: str, run_id: Optional[str], meta: dict) -> list[dict]:
    """Latitude, longitude, altitude, timezone, tilt, azimuth and capacity, each with where it came from."""
    prov = meta.get("field_provenance") or {}
    trace = _trace(site_id, run_id) or {}
    out = []
    for key, label, unit in SETTINGS:
        v = meta.get(key)
        p = prov.get(key) or {}
        if key == "utc_offset_hours":
            value = U.offset_text(v) if v is not None else U.NOT_RECORDED
        elif v is None:
            value = U.NOT_RECORDED
        else:
            value = f"{U.text(v)} {unit}".strip()
        if p.get("source"):
            source = PROV_LABEL.get(p["source"], p["source"])
            how = p.get("method") or ""
        elif key == "utc_offset_hours":
            clock = next((r for r in trace.get("repairs", []) if str(r.get("id", "")).startswith("clock_offset")
                          and r.get("outcome") == "repaired"), None)
            if v is None:
                source, how = "not available", "the clock's offset from UTC was not established"
            elif clock:
                source, how = "inferred from the data", f"{clock.get('repair')} (test: {clock.get('test')})"
            else:
                source, how = "source not recorded", "the site record holds the offset without its origin"
        elif key in ("latitude", "longitude") and meta.get("coordinates_inferred") is not None:
            source = "inferred from the data" if meta["coordinates_inferred"] else "read from file"
            how = meta.get("notes") or ""
        elif key == "rated_capacity_w" and meta.get("rated_capacity_assumed"):
            source, how = "assumed (not read, not fitted)", meta.get("notes") or ""
        elif key == "altitude_m" and meta.get("altitude_source"):
            source, how = "assumed" if "assumed" in str(meta["altitude_source"]) else "source recorded", \
                str(meta["altitude_source"])
        elif v is None:
            source, how = "not available", "nothing in the site record"
        else:
            source, how = "source not recorded", meta.get("notes") or "the site record holds the value without its origin"
        if key == "altitude_m" and v is None:
            col = _aux_column(site_id, run_id, "altitude")
            if col:
                how = f"a column '{col}' is in the file but the app keeps it as auxiliary, not in the site record"
        if key == "utc_offset_hours":
            col = _aux_column(site_id, run_id, "timezone")
            if col:
                how = (how + "; " if how else "") + f"a column '{col}' is in the file and kept as auxiliary"
        if key in ("latitude", "longitude") and meta.get("longitude_is_clock_longitude"):
            how = (how + "; " if how else "") + "the longitude is a clock longitude, not a place on the map"
        out.append({"setting": label, "value": value, "provenance": source, "how": how or ""})
    return out


def location_caveat(meta: dict) -> str:
    from src.site_state import has_geographic_coordinates
    prov = meta.get("field_provenance") or {}
    if meta.get("latitude") is None or meta.get("longitude") is None:
        return "Location: not established for this site."
    if has_geographic_coordinates(meta):
        how = {(prov.get(k) or {}).get("source") for k in ("latitude", "longitude")}
        return "Location: " + ("entered by user" if how == {"edited"} else "read from the file") + "."
    if meta.get("longitude_is_clock_longitude"):
        return ("Location: INFERRED from the data, not read from the file; the longitude is a clock longitude under the "
                "file's time stamps, not a place on the map.")
    src = {(prov.get(k) or {}).get("source") for k in ("latitude", "longitude")} - {None}
    if src and src <= {"read", "edited"}:
        return "Location: read from the file."
    return "Location: INFERRED from the data, not read from the file" + (
        f" ({meta['notes']})." if meta.get("notes") else ".")


def state_and_tier(site_id: str, meta: dict) -> dict:
    from src.site_state import site_state
    st_ = site_state(site_id)
    tr = meta.get("tier_record") or {}
    return {"state": st_, "state_reason": (meta.get("state_evidence") or {}).get("reason") or U.NOT_RECORDED,
            "tier": tr.get("tier") or meta.get("tier") or "not classified",
            "tier_label": tr.get("label") or "registered before tiers",
            "tier_why": tr.get("why") or "", "next_tier": tr.get("next_tier"), "next_needs": tr.get("next_needs") or ""}


def caveats(site_id: str, meta: dict, st_: dict, extra: Optional[list[str]] = None) -> list[str]:
    c = [f"Site state: {st_['state']}. {st_['state_reason']}",
         f"Registered capability tier: {st_['tier']} ({st_['tier_label']})" + (f": {st_['tier_why']}." if st_['tier_why'] else "."),
         location_caveat(meta),
         "Timezone used: " + ("site local, " + U.offset_text(meta["utc_offset_hours"])
                              if meta.get("utc_offset_hours") is not None else
                              "site clock (offset not established)") + ".",
         A8_NOTE]
    if st_["state"] != "VALIDATED":
        c.insert(0, f"This site is NOT VALIDATED (state {st_['state']}): no figure in this report is a validated "
                    "expected error.")
    for d in meta.get("degradations") or []:
        if d.startswith(("location: none", "cloud-enhancement tolerance: none: tilt and location")) and (
                meta.get("latitude") is not None and meta.get("longitude") is not None):
            c.append(f"During original cleaning, before current site settings were available: {d}. "
                     "Reprocess the workbook to repeat those checks with the site settings.")
        else:
            c.append(f"During training: {d}.")
    return c + (extra or [])


def header(kind: str, site_id: str, run_id: str, meta: dict, opts: dict, now: datetime) -> dict:
    off = meta.get("utc_offset_hours")
    local = U.local_now(off, now)
    h = {"title": TITLES[kind], "site": site_id, "site_name": meta.get("name") or site_id, "run": run_id,
         "generated_at": U.stamp_text(local, off), "generated_utc": now.astimezone(timezone.utc).isoformat(
             timespec="seconds"), "commit": U.commit(),
         "dataset_file": opts.get("file_name") or meta.get("source_file") or U.NOT_RECORDED,
         "dataset_sha256": opts.get("file_sha256") or meta.get("dataset_sha256") or U.NOT_RECORDED,
         "dataset_identity": meta.get("dataset_identity") or U.NOT_RECORDED}
    if h["dataset_sha256"] == U.NOT_RECORDED:
        h["dataset_sha256"] = ("not recorded (this site was registered before the site record kept the file's hash; "
                               "the dataset identity below covers the chosen table and mapping)")
    if isinstance(meta.get("synthetic"), bool):
        h["data_label"] = "Synthetic data" if meta["synthetic"] else "Real data"
    return h


def _base(kind: str, site_id: str, run_id: Optional[str], opts: Optional[dict]) -> tuple[dict, dict, str, dict]:
    opts = dict(opts or {})
    meta = _meta(site_id)
    run = run_id or U.current_run(site_id, meta)
    now = opts.get("now") or datetime.now(timezone.utc)
    if isinstance(now, str):
        now = datetime.fromisoformat(now)
    st_ = state_and_tier(site_id, meta)
    ctx = {"kind": kind, "site_id": site_id, "run_id": run, "header": header(kind, site_id, run, meta, opts, now),
           "state": st_, "settings": setting_rows(site_id, run, meta), "sections": [], "data": {}}
    return ctx, meta, run, opts


def build_context(kind: str, site_id: str, run_id: Optional[str] = None, opts: Optional[dict] = None) -> dict:
    """The report's content as a plain dict (see the module docstring). Raises ``NothingToReport``."""
    if kind not in KINDS:
        raise ValueError(f"unknown report kind {kind!r}; one of {KINDS}")
    if not site_id:
        raise NothingToReport("no site is chosen")
    ctx, meta, run, opts = _base(kind, site_id, run_id, opts)
    {"data": _data, "sites": _sites, "forecast": _forecast}[kind](ctx, meta, run, opts)
    ctx["cover"]["caveats"] = caveats(site_id, meta, ctx["state"], ctx["cover"].get("extra_caveats"))
    ctx["cover"].pop("extra_caveats", None)
    return ctx


def _cover(ctx: dict, verdict: str, extra: Optional[list[str]] = None) -> None:
    st_ = ctx["state"]
    ctx["cover"] = {"verdict": verdict, "state": st_["state"], "tier": st_["tier"],
                    "banner": (None if st_["state"] == "VALIDATED" else
                               f"NOT VALIDATED: this site is {st_['state']}. {st_['state_reason']}"),
                    "extra_caveats": extra or []}


def _settings_section(ctx: dict) -> dict:
    return U.section("Site settings and where each came from", U.table(
        ["setting", "value", "provenance", "how"],
        [[r["setting"], r["value"], r["provenance"], r["how"] or "-"] for r in ctx["settings"]]))


# --------------------------------------------------------------------------- data
CHANNELS = (("irradiance", "Irradiance", "W/m²"), ("power", "Power", "W"), ("module_temp", "Module temperature", "°C"),
            ("ambient_temp", "Ambient temperature", "°C"), ("wind_speed", "Wind speed", "m/s"))
PROVENANCE_LEGEND = (("MEASURED", "on-site instrument: the only origin the training path accepts"),
                     ("IMPUTED", "gap-filled, with the method named; counted, never silent"),
                     ("REANALYSIS", "weather archive (Open-Meteo)"), ("FORECAST", "forecast weather (Open-Meteo)"),
                     ("SATELLITE", "satellite irradiance"), ("PREDICTED", "model output"))


def _clean(site_id: str) -> pd.DataFrame:
    from src.site_data import load_site_clean
    return load_site_clean(site_id)


def _quarantine(site_id: str, run_id: Optional[str]) -> Optional[pd.DataFrame]:
    for base in (U.run_dir(site_id, run_id), U.site_dir(site_id)):
        p = base / "quarantine.csv"
        if p.exists():
            return pd.read_csv(p, dtype=str)          # "nan" / empty cells are missing values
    return None


def _data(ctx: dict, meta: dict, run: str, opts: dict) -> None:
    sid = ctx["site_id"]
    trace = _trace(sid, run)
    rep = U.read_json(sid, run, "cleaning_report.json")
    cm = U.read_json(sid, run, "column_mapping.json")
    if trace is None and rep is None:
        why = ("this site was not ingested by the automatic graph, so no mapping, repair ladder or quarantine record "
               "exists for it")
    else:
        why = ""
    S = ctx["sections"]
    rows = (trace or {}).get("rows") or {}
    quality = (meta.get("quality") or {}).get("conditional_env") or {}
    try:
        clean = _clean(sid)
    except Exception as exc:  # noqa: BLE001  (no cleaned record on disk)
        clean, why = None, why or f"the cleaned record could not be read ({type(exc).__name__})"
    rows_in = rows.get("in") or quality.get("rows_ingested") or (rep or {}).get("rows_in")
    tcol = "timestamp"
    first = last = None
    if clean is not None and len(clean):
        first, last = clean[tcol].min(), clean[tcol].max()
    status = (trace or {}).get("status")
    refusal = (trace or {}).get("refusal")
    verdict = ("REFUSED: " + U.text((refusal or {}).get("rule")) + ": " + U.text((refusal or {}).get("detail"))
               if status == "refused" else
               f"ACCEPTED at tier {ctx['state']['tier']}" if status == "ok" else
               f"verdict not recorded ({why})" if why else "verdict not recorded")
    _cover(ctx, verdict)
    ctx["data"].update(status=status, rows_in=rows_in, rows_trainable=rows.get("trainable"))

    S.append(U.section("Dataset summary", U.kv([
        ("file", ctx["header"]["dataset_file"]), ("file SHA-256", ctx["header"]["dataset_sha256"]),
        ("dataset identity", ctx["header"]["dataset_identity"]),
        ("rows in the file", rows_in), ("rows kept after intake", (rep or {}).get("rows_out")
                                         if rep else (len(clean) if clean is not None else None)),
        ("rows usable for training", rows.get("trainable") or (rep or {}).get("rows_trainable")),
        ("night rows", quality.get("rows_night")),
        ("rows quarantined or excluded (all reasons)", (quality.get("rows_quarantined") or {}).get("total")),
        ("rows imputed", (trace or {}).get("imputed_rows", quality.get("rows_imputed"))),
        ("first timestamp", first), ("last timestamp", last),
        ("recording interval", f"{(trace or {}).get('monitoring', {}).get('recording_interval_minutes')} min"
         if ((trace or {}).get("monitoring") or {}).get("recording_interval_minutes") else None),
        ("cleaning rule version", (trace or {}).get("cleaning_rule_version")),
        ("ingested (UTC)", (trace or {}).get("created_utc"))]),
        U.notice(f"Not recorded for this site: {why}.", "notice") if why else None))
    S.append(_settings_section(ctx))

    # mapping
    if cm:
        units, choices = cm.get("units") or {}, cm.get("choices") or {}
        conv = {c.get("canonical"): c for c in cm.get("conversions") or []}
        mrows = []
        for canon, col in (cm.get("columns") or {}).items():
            ch = choices.get(canon) or {}
            score = next((s.get("score") for s in ch.get("scores") or [] if s.get("column") == col), None)
            c = conv.get(canon)
            mrows.append([col, canon, U.text(score, "not scored"), len(ch.get("candidates") or []) or "-",
                          ("yes: " + ", ".join(map(str, ch.get("tied") or []))) if ch.get("tie") else "no",
                          units.get(canon), f"{c['from_unit']} -> {c['to_unit']} ({c['formula']})" if c else "none",
                          ch.get("why") or (cm.get("evidence") or {}).get(canon, {}).get("reason") or "-"])
        blocks = [U.table(["source column", "canonical", "physics score", "candidates", "tie", "unit detected",
                           "conversion", "why"], mrows,
                          note="Physics score and tie as recorded by the mapping step; 'confirmed' for the whole "
                               f"mapping: {U.text(cm.get('confirmed'))}.")]
        weak = [f"{canon} <- {col}" for canon, col in (cm.get("columns") or {}).items()
                if (choices.get(canon) or {}).get("warning")]
        if weak:
            blocks.append(U.notice("Warning: not verified by physics (score below the confidence bar): "
                                   + ", ".join(weak) + ". These columns were chosen without the physics tests "
                                   "confirming them.", "caution"))
        if cm.get("auxiliary"):
            blocks.append(U.para("Kept as auxiliary (not mapped): " + ", ".join(map(str, cm["auxiliary"])) + "."))
        if cm.get("leakage"):
            blocks.append(U.para("Excluded as leakage: " + U.text(cm["leakage"]) + "."))
        if cm.get("rejected"):
            blocks.append(U.para("Rejected columns: " + U.text(cm["rejected"]) + "."))
        S.append(U.section("Column mapping chosen", *blocks))
    else:
        S.append(U.section("Column mapping chosen", U.notice(f"Not recorded: {why or 'no mapping record'}.",
                                                             "notice")))

    # repairs
    reps = (trace or {}).get("repairs") or []
    applied = [r for r in reps if r.get("outcome") == "repaired"]
    rrows = []
    for r in applied:
        days = [str(d)[:10] for d in (r.get("days") or [])]
        rrows.append([r.get("defect"), r.get("column") or "-", r.get("rows"), r.get("repair"),
                      f"{U.text(r.get('before'))} -> {U.text(r.get('after'))} {r.get('unit') or ''} "
                      f"(threshold {U.text(r.get('threshold'))})",
                      ", ".join(days[:3]) + (f" (+{len(days) - 3} more days)" if len(days) > 3 else "")
                      if days else "not recorded"])
    summ = (trace or {}).get("repair_summary") or {}
    defects = (trace or {}).get("defects") or []
    n_tail = (trace or {}).get("trailing_weather_rows") or 0
    if n_tail:
        from src.cleaning.intake import trailing_weather_message
    S.append(U.section(
        "Repairs applied",
        U.notice(trailing_weather_message(n_tail), "notice") if n_tail else None,
        U.para(f"{U.text(summ.get('applied'), '0')} repair(s) applied to {U.text(summ.get('rows_repaired'), '0')} "
               f"row(s); {U.text(summ.get('quarantined'), '0')} quarantined, {U.text(summ.get('refused'), '0')} refused, "
               f"{U.text(summ.get('reverted'), '0')} reverted.") if trace else U.notice(
            f"Not recorded: {why}.", "notice"),
        U.table(["defect", "column", "rows", "repair", "test statistic before -> after", "example days"], rrows)
        if rrows else None,
        U.table(["structural defect", "count", "action", "detail"],
                [[d.get("defect"), d.get("count"), d.get("action"), d.get("detail") or "-"] for d in defects])
        if defects else None,
        U.para(f"Duplicate rows removed by cleaning: {U.text((rep or {}).get('duplicate_rows_removed'))}.") if rep
        else None))

    # quarantine
    q = _quarantine(sid, run)
    by = (quality.get("rows_quarantined") or {}).get("by_reason") or {}
    qblocks = []
    if by and rows_in:
        qblocks.append(U.table(["reason", "rows", "% of rows in the file"],
                               [[k, v, U.pct(v, rows_in)] for k, v in sorted(by.items(), key=lambda kv: -kv[1])],
                               note="'intake:' rows were removed before cleaning and are in the quarantine file; "
                                    "'cleaning:' rows are kept in the cleaned data with their flag and excluded from "
                                    "training."))
    if q is not None and len(q):
        first_n = 20
        qblocks.append(U.para(f"Quarantine file: {len(q):,} row(s). The first {min(first_n, len(q))} are shown."))
        qblocks.append(U.table(list(q.columns), q.head(first_n).itertuples(index=False), limit=first_n,
                               empty="(empty)"))
        if len(q) > first_n:
            qblocks.append(U.para(f"{len(q) - first_n:,} more row(s) are in the quarantine CSV download."))
    elif q is not None:
        qblocks.append(U.para("The quarantine file is empty: no row was removed at intake."))
    S.append(U.section("Quarantine", *(qblocks or [U.notice(f"Not recorded: {why or 'no quarantine record'}.",
                                                              "notice")])))

    # gaps
    if rep:
        gaps = rep.get("gaps") or []
        md = [g for g in gaps if g.get("kind") == "missing_days"]
        intra = [g for g in gaps if g.get("kind") == "intraday"]
        cov = rep.get("monthly_coverage") or {}
        S.append(U.section(
            "Gaps and missing data",
            U.para(f"Missing days: {sum(int(str(g['duration']).split()[0]) for g in md)} day(s) in {len(md)} run(s); "
                   f"within-day gaps longer than the app's threshold: {len(intra)}; rows with no measured power: "
                   f"{U.text(rep.get('null_target_rows'))} (never imputed)."),
            U.table(["first missing", "last missing", "length"], [[g["start"], g["end"], g["duration"]] for g in md],
                    note="Runs of whole missing days.") if md else None,
            U.table(["start", "end", "length"], [[g["start"], g["end"], g["duration"]] for g in intra],
                    note="Within-day gaps (site local).") if intra else None,
            U.table(["month", "distinct days observed"], [[k, v] for k, v in cov.items()],
                    note="Missing-data map: days observed per calendar month (the availability heatmap is under "
                         "EDA figures).") if cov else None))
    else:
        S.append(U.section("Gaps and missing data", U.notice(f"Not recorded: {why}.", "notice")))

    # QC
    checks = (trace or {}).get("checks") or []
    flagged = rows.get("flagged") or (rep or {}).get("flagged_counts") or {}
    S.append(U.section(
        "Quality-control results (BSRN / pvanalytics and the app's own rules)",
        U.table(["check", "state", "source", "basis", "action", "evaluated", "flagged", "rate"],
                [[c.get("name"), c.get("state"), c.get("source"), c.get("basis") or "-", c.get("action"),
                  c.get("n_evaluated"), c.get("n_flagged"),
                  f"{100 * c['flag_rate']:.3f} %" if isinstance(c.get("flag_rate"), (int, float)) else "-"]
                 for c in checks]) if checks else None,
        U.table(["flag", "rows", "% of rows in the file"],
                [[k, v, U.pct(v, rows_in) if rows_in else "-"] for k, v in flagged.items()]) if flagged else None,
        None if (checks or flagged) else U.notice(f"Not recorded: {why or 'no QC record'}.", "notice")))

    # before / after
    if clean is not None and len(clean):
        train = clean[clean["is_trainable"].astype(bool)] if "is_trainable" in clean else clean.iloc[0:0]
        srows = []
        for col, label, unit in CHANNELS:
            if col not in clean:
                srows.append([label, unit, "not in this dataset", "", "", "", "", ""])
                continue
            for which, d in (("all kept rows", clean), ("accepted (trainable) rows", train)):
                s = pd.to_numeric(d[col], errors="coerce").dropna()
                srows.append([label, unit, which, len(s)] + ([s.mean(), s.min(), s.median(), s.max()] if len(s)
                                                             else ["-", "-", "-", "-"]))
        S.append(U.section(
            "Summary statistics per channel: all kept rows against accepted rows",
            U.para("'All kept rows' are the rows after intake (structural and unit repairs applied, flags not yet "
                   "applied); 'accepted' are the rows the cleaning layer passed for training. The app does not store "
                   "the file's values before repair, so a raw-file column is not shown."),
            U.table(["channel", "unit", "rows", "n", "mean", "min", "median", "max"], srows)))
        prov = clean["provenance"].value_counts().to_dict() if "provenance" in clean else {}
    else:
        prov = {}
    S.append(U.section(
        "Provenance tags",
        U.table(["tag", "meaning", "rows in this dataset"],
                [[t, m, prov.get(t, 0)] for t, m in PROVENANCE_LEGEND]),
        U.para("Quality flags are named per row in the cleaned-data CSV ('quality_flag', several joined by '|'); an "
               "empty flag means the row passed every check.")))

    # figures (filled by reports.figures when asked)
    ctx["figures_for"] = "data"

    # not repaired
    nrows = [[r.get("defect"), r.get("column") or "-", r.get("outcome"),
              r.get("detail") or ("looked for; none found" if r.get("outcome") == "none found" else "-")]
             for r in reps if r.get("outcome") != "repaired"]
    dis = (trace or {}).get("disabled_repairs") or []
    S.append(U.section(
        "What was not repaired, and why",
        U.table(["defect", "column", "outcome", "why"], nrows) if nrows else None,
        U.para("Repairs switched off by the user: " + ", ".join(map(str, dis)) + ".") if dis else
        (U.para("No repair was switched off by the user.") if trace else None),
        U.table(["Limitations recorded during original cleaning and training"], [[d] for d in meta.get("degradations") or []])
        if meta.get("degradations") else None,
        None if (nrows or trace) else U.notice(f"Not recorded: {why}.", "notice")))

    # verdict
    tr = meta.get("tier_record") or {}
    caps = tr.get("capabilities") or []
    S.append(U.section(
        "Verdict and tier",
        U.kv([("verdict", verdict), ("tier", f"{ctx['state']['tier']} ({ctx['state']['tier_label']})"),
              ("why this tier", ctx["state"]["tier_why"] or U.NOT_RECORDED),
              ("next tier", f"{ctx['state']['next_tier']}: needs {ctx['state']['next_needs']}"
               if ctx["state"]["next_tier"] else "none (highest tier reached)" if tr else U.NOT_RECORDED)]),
        _caps_table(caps)))
    ctx["data"]["refusal"] = refusal


def _caps_table(caps: list) -> Optional[dict]:
    if not caps:
        return None
    return U.table(["output", "decision", "why"], [[c.get("label"), c.get("decision"), c.get("reason") or "-"]
                                                   for c in caps])


# --------------------------------------------------------------------------- sites
def _sidecar(site_id: str, run: str, name: str) -> Optional[dict]:
    return U.read_json(site_id, run, f"{name}.json")


def _nmae(mae: Any, cap: Any) -> str:
    return f"{100 * mae / cap:.2f} %" if not U.missing(mae) and not U.missing(cap) and cap else U.NOT_MEASURED


def validation_rows(site_id: str, run: str, meta: dict) -> tuple[list[list], str]:
    """(rows, basis) of stored held-out error figures; empty rows when the site holds none."""
    cap = meta.get("rated_capacity_w")
    v = meta.get("validation") or {}
    if v.get("comparators"):
        rows = []
        for k, c in v["comparators"].items():
            ci = c.get("mae_ci_w") or [None, None]
            rows.append(["own model" if k == "expected_w" else k.replace("_", " "), c.get("mae_w"),
                         _nmae(c.get("mae_w"), cap), c.get("n_rows"), c.get("n_days"),
                         f"[{U.text(ci[0])}, {U.text(ci[1])}]" if ci[0] is not None else "not computed"])
        return rows, (f"this site's own held-out days ({U.text(v.get('n_days'))} days, {U.text(v.get('n_rows'))} paired "
                      f"rows); rule: {v.get('rule')}")
    model = _sidecar(site_id, run, "conditional_env_time") or {}
    phys = _sidecar(site_id, run, "pvwatts_physics") or {}
    rows = []
    for label, rec in (("own model (" + str(model.get("model_name") or "conditional_env_time") + ")", model),
                       ("PVWatts physics chain", phys)):
        m = rec.get("test_metrics") or {}
        if m.get("mae") is not None:
            rows.append([label, m["mae"], _nmae(m["mae"], cap), m.get("n"), "not recorded", "not computed"])
    return rows, "this site's whole-day hold-out (test split recorded with each model)" if rows else ""


def stored_replay(site_id: str) -> Optional[pd.DataFrame]:
    """The replay the app has already stored for the site's current version, or None. Never computed here:
    ``src.expectation.replay`` writes its cache, and a report only reads."""
    from src import expectation as E
    p = E._path(site_id, str(E.model_version(site_id)))
    return pd.read_parquet(p) if p.exists() else None


def period_coverage(site_id: str, alpha: float) -> list[list]:
    """Day and week coverage of the app's leave-one-period-out intervals over the replay (src.expectation)."""
    from src import expectation as E
    out = []
    try:
        rep = stored_replay(site_id)
    except Exception:  # noqa: BLE001  (no replay for this site)
        return out
    if rep is None or rep.empty or rep["actual_w"].notna().sum() == 0:
        return out
    for gran in ("day", "week"):
        agg = E.aggregate(site_id, gran, alpha, rep=rep)
        rows = agg["rows"]
        for ver, info in (agg.get("by_version") or {}).items():
            r = rows[rows["model_version"] == ver]
            first, last = (str(r["period"].min())[:10], str(r["period"].max())[:10]) if len(r) else ("-", "-")
            if info.get("a7"):
                out.append([gran, ver, info["n_periods"], f"{first} to {last}", U.NOT_MEASURED + ": " + info["a7"]["reason"]])
                continue
            judged = r[r["interval_low_wh"].notna() & r["actual_wh"].notna()]
            inside = ((judged["actual_wh"] >= judged["interval_low_wh"])
                      & (judged["actual_wh"] <= judged["interval_high_wh"])).sum()
            out.append([gran, ver, len(judged), f"{first} to {last}",
                        f"{100 * inside / len(judged):.1f} % ({int(inside)} of {len(judged)})" if len(judged)
                        else U.NOT_MEASURED])
    return out


def _history(site_id: str, limit: int = 50) -> tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], dict]:
    """Recent archived forecasts and logged predictions, read-only from the activity store."""
    import sqlite3
    from app.components.activity import db_path
    p = db_path()
    if not p.exists():
        return None, None, {}
    con = sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True)
    try:
        def q(sql, params):
            try:
                return pd.read_sql_query(sql, con, params=params)
            except Exception:  # noqa: BLE001  (an older store without this table)
                return None
        fc = q("SELECT mode, issue_time_utc, target_time_utc, predicted_w, interval_low, interval_high, model_name, "
               "model_version, site_state, weather_tier, actual_w FROM forecasts WHERE site_id = ? ORDER BY id DESC "
               "LIMIT ?", (site_id, limit))
        pr = q("SELECT ts, mode, predicted_pmax, interval_low, interval_high, in_domain, ood_reasons, model_name, "
               "model_version, actual_pmax FROM predictions WHERE site_id = ? ORDER BY id DESC LIMIT ?",
               (site_id, limit))
        qr = q("SELECT reason, COUNT(*) AS n FROM quarantine WHERE site_id = ? GROUP BY reason ORDER BY n DESC",
               (site_id,))
        return fc, pr, ({} if qr is None else dict(zip(qr["reason"], qr["n"])))
    finally:
        con.close()


def _sites(ctx: dict, meta: dict, run: str, opts: dict) -> None:
    from src.config import CFG
    sid = ctx["site_id"]
    st_ = ctx["state"]
    S = ctx["sections"]
    _cover(ctx, f"{st_['state']} · tier {st_['tier']}")
    S.append(U.section("Site identity", U.kv([
        ("site id", sid), ("name", meta.get("name")), ("source file", meta.get("source_file")),
        ("registered (UTC)", meta.get("registered_at")), ("current version", run),
        ("dataset identity", meta.get("dataset_identity"))])))
    S.append(_settings_section(ctx))
    S.append(U.section("State and tier", U.kv([
        ("state", st_["state"]), ("why", st_["state_reason"]),
        ("tier", f"{st_['tier']} ({st_['tier_label']})"), ("why this tier", st_["tier_why"] or U.NOT_RECORDED),
        ("next tier", f"{st_['next_tier']}: needs {st_['next_needs']}" if st_["next_tier"] else
         ("none (highest tier reached)" if meta.get("tier_record") else U.NOT_RECORDED))])))
    caps = (meta.get("tier_record") or {}).get("capabilities") or []
    can = [c for c in caps if c.get("decision") == "available"]
    cannot = [c for c in caps if c.get("decision") != "available"]
    claims = [U.table(["this site CAN claim", "note"], [[c.get("label"), "See forecast verification for matched results."
              if "no archived forecast" in str(c.get("reason")) else c.get("reason") or "-"] for c in can])
              if can else None,
              U.table(["this site CANNOT claim", "decision", "why"],
                      [[c.get("label"), c.get("decision"), c.get("reason") or "-"] for c in cannot]) if cannot else None]
    if st_["state"] != "VALIDATED":
        claims.append(U.notice("Not VALIDATED: no validated expected error, no calibrated figure is claimed for this "
                               "site.", "refused"))
    if not caps:
        claims.append(U.notice("Not recorded: this site was registered before capability tiers.", "notice"))
    S.append(U.section("What this site can and cannot claim", *claims))

    rows, basis = validation_rows(sid, run, meta)
    v = meta.get("validation") or {}
    vb = []
    if rows:
        vb.append(U.para("Measured on " + basis + ". nMAE = MAE / the recorded capacity (" +
                         U.text(meta.get("rated_capacity_w")) + " W; its provenance is in the settings table)."))
        vb.append(U.table(["comparator", "MAE (W)", "nMAE", "n rows", "n days", "95 % interval of MAE (W)"], rows))
        cov = v.get("interval_coverage") or {}
        if cov:
            vb.append(U.para(f"Row-level {100 * cov.get('nominal', 1 - CFG.CONFORMAL_ALPHA):.0f} % interval coverage on "
                             f"the held-out rows: {100 * cov['coverage']:.1f} % of {U.text(cov.get('n_rows'))} rows."))
        pc = period_coverage(sid, CFG.CONFORMAL_ALPHA)
        if pc:
            vb.append(U.table(["granularity", "model version", "n periods judged", "period", "coverage of the 90 % "
                                                                                             "interval"], pc,
                              note="Leave-one-period-out split-conformal intervals of the replay's day and week totals "
                                   "(src.expectation.aggregate), over the whole replayed record."))
        if v.get("failed"):
            vb.append(U.notice("Not VALIDATED because: " + "; ".join(v["failed"]), "refused"))
    else:
        vb.append(U.notice("Validation metrics: not measured. This site holds no held-out error figure "
                           "(no measured power on held-out days).", "notice"))
    S.append(U.section("Validation evidence", *vb))

    ev = meta.get("state_evidence") or {}
    oc = ev.get("own_crossover") or {}
    prog = [("state", st_["state"]), ("rule", oc.get("rule") or v.get("rule") or U.NOT_RECORDED),
            ("held-out days so far", oc.get("n_days") or v.get("n_days")),
            ("paired rows so far", oc.get("n_rows") or v.get("n_rows")),
            ("passes", oc.get("passes") if "passes" in oc else v.get("passes")),
            ("not yet met", "; ".join(oc.get("failed") or v.get("failed") or []) or
             ("nothing: VALIDATED" if st_["state"] == "VALIDATED" else U.NOT_RECORDED)),
            ("state set (UTC)", ev.get("set_at"))]
    S.append(U.section("Progress toward VALIDATED", U.kv(prog)))

    mrows = []
    for name in ("conditional_env", "conditional_env_time", "pvwatts_physics"):
        m = _sidecar(sid, run, name)
        if not m:
            continue
        lv = m.get("library_versions") or {}
        mrows.append([name, m.get("model_name") or "-", m.get("model_version") or "-", m.get("trained_at") or "-",
                      ", ".join(f"{k} {v_}" for k, v_ in lv.items()) or U.NOT_RECORDED])
    S.append(U.section("Model version and the libraries it was frozen with",
                       U.table(["model", "algorithm", "version", "trained (UTC)", "library versions"], mrows) if mrows
                       else U.notice("No trained model is on disk for this site: the physics chain serves it.",
                                     "notice")))

    fc, pr, qr = _history(sid)
    hb = []
    import sqlite3
    from app.components import verification
    from src.tomorrow import ForecastRefused
    try:
        issued = verification.history(sid)
        if not issued.empty:
            recent = issued[issued["product"] != "Live"].sort_values("issued", ascending=False)
            if not recent.empty:
                hb.append(U.table(["forecast", "issued UTC", "target UTC", "value", "unit", "actual", "version"],
                                  [[r.product, str(r.issued)[:16], str(r.target)[:16],
                                    round(r.value, 3) if pd.notna(r.value) else "-", r.unit,
                                    round(r.actual, 3) if pd.notna(r.actual) else "-", r.version]
                                   for r in recent.head(24).itertuples()], empty="-"))
            scores, alerts = verification.evaluate(issued, meta)
            blocks = [U.para("First issue per target and product over completed local days. Positive bias means "
                             "overprediction. Power excludes night rows. Normalized MAE uses fitted capacity. Daily energy uses meter totals or integrated readings on a complete grid.")]
            if scores:
                blocks.append(U.table(list(scores[0]), [[round(v, 3) if isinstance(v, float) else v
                                      for v in row.values()] for row in scores], empty="-"))
            if not any(row["Matched"] for row in scores):
                blocks.append(U.para("No completed forecast days with matched measurements yet."))
            blocks.extend(U.notice(msg, "caution") for msg in alerts)
            S.append(U.section("Forecast verification", *blocks))
    except (OSError, sqlite3.Error, pd.errors.DatabaseError, ForecastRefused, ValueError):
        hb.append(U.para("Forecast verification unavailable. Check the site time zone and archive."))

    if fc is not None and len(fc):
        hb.append(U.table(["mode", "issued (UTC)", "target (UTC)", "predicted W", "interval low W", "interval high W",
                           "model", "version", "state", "weather tier", "actual W"],
                          fc.itertuples(index=False), empty="-", note="The 50 most recent archived forecasts."))
    if pr is not None and len(pr):
        hb.append(U.table(["made", "mode", "predicted W", "interval low W", "interval high W", "in domain",
                           "out-of-domain reasons", "model", "version", "actual W"],
                          pr.itertuples(index=False), empty="-", note="The 50 most recent logged predictions."))
    if not hb:
        hb.append(U.para("No forecast or prediction is stored for this site."))
    S.append(U.section("Recent prediction history", *hb))

    quality = (meta.get("quality") or {}).get("conditional_env") or {}
    by = (quality.get("rows_quarantined") or {}).get("by_reason") or {}
    rb = [U.notice(A8_NOTE, "notice")]
    if pr is not None and len(pr):
        rej = pr[pr["in_domain"].fillna(1).astype(int) == 0]
        rb.append(U.para(f"Logged predictions outside the validity domain (refused or flagged): {len(rej)} of the "
                         f"{len(pr)} most recent."))
    if qr:
        rb.append(U.table(["cleaning-layer exclusion of fetched weather", "rows"], list(qr.items())))
    if by:
        rb.append(U.table(["ingestion quarantine / exclusion reason", "rows"],
                          sorted(by.items(), key=lambda kv: -kv[1])))
    S.append(U.section("Refusals and quarantine summary", *rb))


# --------------------------------------------------------------------------- forecast
def _capacity(meta: dict) -> Optional[float]:
    c = meta.get("rated_capacity_w")
    return float(c) if not U.missing(c) and c else None


def replay_rows(site_id: str, opts: dict) -> tuple[pd.DataFrame, dict]:
    """The Forecast page's replay rows for its window and filter (app.components.schedule.build), and the window."""
    from app.components import schedule as S
    from src import expectation as E
    ver = str(E.model_version(site_id))
    if stored_replay(site_id) is None:
        raise NothingToReport("the replay has not been computed for this site yet (the Forecast page computes it "
                              "when it opens in Replay mode)")
    rep = S._replay(site_id, ver)
    if rep.empty:
        raise NothingToReport(f"{site_id} has no trainable measured rows to replay")
    if opts.get("start"):
        start, end = pd.Timestamp(opts["start"]), pd.Timestamp(opts["end"])
    else:                                            # the page's default: the last day of the record
        start = rep["local"].max().normalize()
        end = start + pd.Timedelta(days=1)
    filt = opts.get("filter") or "Daylight"
    df = S.build(site_id, start, end, float(opts.get("cloud") or 0) / 100.0, float(opts.get("dtemp") or 0))
    df = S.apply_filter(df, filt, S.peak_hours(site_id, ver)).reset_index(drop=True)
    step = rep.drop_duplicates("local").set_index("local")["step_h"]
    df["step_h"] = step.reindex(pd.DatetimeIndex(df["local"])).to_numpy()
    return df, {"start": start, "end": end, "filter": filt, "version": ver,
                "hypothetical": bool(df.attrs.get("hypothetical")), "cloud": opts.get("cloud") or 0,
                "dtemp": opts.get("dtemp") or 0, "physics": bool(df.attrs.get("physics"))}


def _metrics(d: pd.DataFrame, cap: Optional[float]) -> dict:
    e = d["predicted"] - d["actual"]
    mae = float(e.abs().mean())
    return {"n": int(len(d)), "mae_w": mae, "rmse_w": float(np.sqrt((e ** 2).mean())), "bias_w": float(e.mean()),
            "nmae": (mae / cap) if cap else None}


def _energy(df: pd.DataFrame, col: str) -> pd.Series:
    return df[col] * df["step_h"]


def mode_title(mode: str) -> str:
    """The report's title names the mode that produced its table: a replay is never titled a forecast."""
    return {"Forecast": f"{TITLES['forecast']}: FORECAST (rows not in the uploaded file)",
            "Live": f"{TITLES['forecast']}: FORECAST (live, forecast weather)",
            }.get(mode, f"{TITLES['forecast']}: REPLAY (the uploaded record scored; not a forecast)")


def _forecast(ctx: dict, meta: dict, run: str, opts: dict) -> None:
    from src.config import CFG
    mode = (opts.get("mode") or "Replay").capitalize()
    ctx["data"]["mode"] = mode
    ctx["header"]["title"] = mode_title(mode)
    if mode == "Month":
        raise NothingToReport("the Month view has no report yet: it is shown on the page only")
    if mode == "Forecast":
        return _tomorrow(ctx, meta, run, opts)
    if mode == "Live":
        return _live(ctx, meta, run, opts)
    sid = ctx["site_id"]
    df, w = replay_rows(sid, opts)
    cap = _capacity(meta)
    pct = int(round(100 * (1 - CFG.CONFORMAL_ALPHA)))
    S = ctx["sections"]
    hyp = w["hypothetical"]
    _cover(ctx, ("HYPOTHETICAL what-if (never archived, not a forecast)" if hyp else
                 "REPLAY: the site's model on the conditions measured at each step, beside what was measured"),
           [f"What-if: irradiance -{w['cloud']} %, temperature {float(w['dtemp']):+g} °C; hypothetical, not a forecast"]
           if hyp else None)
    ctx["_predictions"] = df
    ctx["data"].update(window=w)
    S.append(U.section("Mode, horizon and period", U.kv([
        ("mode", "Replay" + (" (what-if: hypothetical)" if hyp else "")),
        ("period", f"{w['start']:%Y-%m-%d %H:%M} to {w['end']:%Y-%m-%d %H:%M} (site local, end exclusive)"),
        ("rows", f"filter '{w['filter']}': {len(df):,} row(s)"),
        ("horizon", "none: replay scores each measured step with the inputs measured at that step"),
        ("input weather", "MEASURED on site (tier 1): the site's own record, not forecast weather"),
        ("model", f"{'PVWatts physics chain (no trained model)' if w['physics'] else df['model'].iloc[0] if len(df) else '-'}"
                  f", version {w['version']}"),
        ("times", "site local, " + U.offset_text(meta.get("utc_offset_hours")))])))
    S.append(_settings_section(ctx))
    if df.empty:
        S.append(U.section("Forecast table", U.para("The replay holds no row for these dates under this filter.")))
        return
    has_pred = df["predicted"].notna()
    df2 = df.assign(day=df["local"].dt.normalize(), pred_wh=_energy(df, "predicted"), act_wh=_energy(df, "actual"))
    days = []
    for day, g in df2.groupby("day"):
        p = g[g["predicted"].notna()]
        pk = p.loc[p["predicted"].idxmax()] if len(p) else None
        paired = g[g["predicted"].notna() & g["actual"].notna()]
        days.append([f"{day:%Y-%m-%d}", f"{p['pred_wh'].sum() / 1000:.3f}" if len(p) else "-",
                     f"{paired['act_wh'].sum() / 1000:.3f}" if len(paired) and not hyp else "-",
                     f"{pk['predicted'] / 1000:.3f}" if pk is not None else "-",
                     f"{pk['local']:%H:%M}" if pk is not None else "-", int(len(g) - len(p))])
    tot = df2[has_pred]["pred_wh"].sum() / 1000
    S.append(U.section(
        "Forecast summary",
        U.para(f"Energy is the sum of power × step over the rows shown (filter '{w['filter']}'); rows with no "
               "prediction (outside the validity domain) are not summed and are counted per day. Actual kWh is summed "
               "over the rows that have both a prediction and an actual."),
        U.table(["day", "predicted kWh", "actual kWh", "peak predicted kW", "peak at", "rows with no prediction"],
                days),
        U.para(f"Total predicted over the period: {tot:.3f} kWh over {int(has_pred.sum()):,} row(s)."
               + (" (week)" if (w["end"] - w["start"]).days >= 7 else ""))))

    conf = ((_sidecar(sid, run, "conditional_env") or {}).get("conformal") or {})
    calib = ((meta.get("field_provenance") or {}).get("calibration_set") or {}).get("value")
    judged = df[df["status"].isin(["inside", "outside"])]
    ib = [U.kv([("level", f"{pct} % (alpha {CFG.CONFORMAL_ALPHA:g})"),
                ("method", conf.get("method") or ("the physics chain carries no interval" if w["physics"] else
                                                  U.NOT_RECORDED)),
                ("calibrated on", calib or conf.get("calibration_rows") or
                 ("out-of-fold CV residuals of the model's own training data" if conf.get("method") else
                  U.NOT_RECORDED)),
                ("rows with no valid interval (A7)", int((df["status"] == "no interval").sum())),
                ("rows with no prediction", int((df["status"] == "no prediction").sum()))])]
    if not hyp and len(judged):
        inside = int((judged["status"] == "inside").sum())
        ib.append(U.para(f"Realised coverage in this window: {100 * inside / len(judged):.1f} % of {len(judged):,} "
                         f"judged rows against nominal {pct} %."))
    S.append(U.section("Prediction intervals", *ib))

    paired = df[df["predicted"].notna() & df["actual"].notna()] if not hyp else df.iloc[0:0]
    if len(paired):
        m = _metrics(paired, cap)
        ctx["data"]["metrics"] = m
        hours = [[f"{h:02d}", len(g), *(lambda x: [x["mae_w"], x["bias_w"]])(_metrics(g, cap))]
                 for h, g in paired.groupby(paired["local"].dt.hour)]
        regs = [[r, len(g), *(lambda x: [x["mae_w"], x["rmse_w"], x["bias_w"]])(_metrics(g, cap))]
                for r, g in paired.groupby("regime")]
        rows, basis = validation_rows(sid, run, meta)
        S.append(U.section(
            "Actual against predicted (Replay)",
            U.kv([("paired rows", m["n"]), ("MAE (W)", m["mae_w"]), ("RMSE (W)", m["rmse_w"]),
                  ("bias (W, mean of predicted − actual)", m["bias_w"]),
                  ("nMAE (% of capacity)", f"{100 * m['nmae']:.2f} %" if m["nmae"] is not None else
                   U.NOT_MEASURED + ": no capacity recorded")]),
            U.table(["hour", "n", "MAE (W)", "bias (W)"], hours, note="By hour of day (site local)."),
            U.table(["regime", "n", "MAE (W)", "RMSE (W)", "bias (W)"], regs,
                    note="Regime: clear / cloudy from pvlib detect_clearsky (Reno-Hansen); '—' = not classified."),
            U.para("Baselines on this site's held-out days (" + basis + "):") if rows else
            U.notice("Baselines: not measured. This site holds no held-out baseline comparison.", "notice"),
            U.table(["comparator", "MAE (W)", "nMAE", "n rows", "n days", "95 % interval of MAE (W)"], rows)
            if rows else None,
            U.notice("Clear-sky persistence baseline: not measured. The app computes no clear-sky persistence "
                     "baseline for this site.", "notice"),
            U.notice(f"These window figures are observed on {int(paired['holdout'].sum()):,} hold-out and "
                     f"{int((~paired['holdout']).sum()):,} development (in-sample) row(s) of this window. "
                     + ("They are not a validated expected error: the site is not VALIDATED."
                        if ctx["state"]["state"] != "VALIDATED" else
                        "The site's validated error figure is the hold-out comparison above, not these."),
                     "caution")))
    else:
        S.append(U.section("Actual against predicted (Replay)", U.notice(
            "No error metric: " + ("a hypothetical what-if has no actual." if hyp else
                                   "no row in this window has both a prediction and an actual."), "notice")))
    S.append(U.section("Figures", U.para("The Forecast page shows no chart (one table only), so none is reproduced "
                                         "here.")))


def _tomorrow(ctx: dict, meta: dict, run: str, opts: dict) -> None:
    """FORECAST mode: tomorrow's rows (src.tomorrow) as the page drew them; page one says FORECAST."""
    df = opts.get("forecast")
    refused = opts.get("refused")
    if refused and df is None:                 # the refusal is the forecast's outcome: report it, predict nothing
        _cover(ctx, "FORECAST for tomorrow: refused; nothing was predicted",
               [f"Refused ({refused.get('kind')}): {refused.get('reason')}"])
        ctx["sections"].append(U.section("Mode and refusal", U.kv([
            ("mode", "Forecast (not a replay)"), ("outcome", "refused: no rows were produced"),
            ("reason", U.text(refused.get("reason")))]), U.notice("nothing was predicted", "caution")))
        ctx["sections"].append(_settings_section(ctx))
        return
    if df is None or len(pd.DataFrame(df)) == 0:
        raise NothingToReport("no forecast has been drawn on the Forecast page in this session (the Forecast tab "
                              "fetches tomorrow's weather only when it is open)")
    a = getattr(df, "attrs", {}) or {}
    df = pd.DataFrame(df)
    S = ctx["sections"]
    _cover(ctx, f"FORECAST for {a.get('day', '?')}: rows that are not in the uploaded file; no outcome yet",
           ["The interval assumes the forecast weather. Check My Sites for errors on previous forecast days."])
    S.append(U.section("Mode, horizon and period", U.kv([
        ("mode", "Forecast (not a replay)"), ("forecast day", str(a.get("day"))),
        ("record ends", str(a.get("record_last_date"))),
        ("times", f"{a.get('timezone')} · {a.get('step_why')}"),
        ("input weather", "FORECAST weather (tier 3): " + U.text(df["weather_source"].iloc[0] if len(df) else None)),
        ("hourly model interval", U.text(a.get("interval_note"))),
        ("weather uncertainty", a.get("weather_note") or "Weather impact has not been estimated for this run."),
        ("orientation check", "passed" if (a.get("azimuth_check") or {}).get("pass") else "not run / not passed")]),
        U.notice("no outcome yet; tier-3 error not measured", "caution")))
    S.append(_settings_section(ctx))
    S.append(U.section("Forecast rows", U.table(
        ["timestamp", "predicted W", "interval low", "interval high", "status", "weather tier", "weather source"],
        [[r["timestamp"], r["predicted_power_w"], r["interval_low"], r["interval_high"], r["status"],
          r["weather_tier"], r["weather_source"]] for r in df.to_dict("records")], empty="-")))
    S.append(U.section("Actual against predicted", U.notice("No actual generation recorded for this forecast yet.", "caution")))
    ctx["_predictions_forecast"] = df


def _live(ctx: dict, meta: dict, run: str, opts: dict) -> None:
    live = opts.get("live") or {}
    prof = live.get("profile")
    if prof is None or (isinstance(prof, pd.DataFrame) and prof.empty):
        raise NothingToReport("no live forecast has been drawn on the Forecast page in this session (Live mode "
                              "fetches forecast weather only when the page shows it)")
    prof = pd.DataFrame(prof)
    S = ctx["sections"]
    _cover(ctx, "LIVE: forecast weather, no outcome yet",
           ["Live: no outcome yet; tier-3 error not measured."])
    ts = pd.to_datetime(prof["timestamp"])
    step_h = ts.diff().dropna().median().total_seconds() / 3600 if len(ts) > 1 else None
    pred = pd.to_numeric(prof["predicted_pmax"], errors="coerce")
    ok = pred.notna()
    S.append(U.section("Mode, horizon and period", U.kv([
        ("mode", "Live"), ("forecast day", str(live.get("day"))[:10]),
        ("period", f"{ts.min():%Y-%m-%d %H:%M} to {ts.max():%Y-%m-%d %H:%M} (site local)"),
        ("horizon", "bounded by what the weather source serves"),
        ("input weather", "FORECAST weather (tier 3), not measured weather: "
         + U.text(live.get("weather_source"), "source not recorded")),
        ("model", U.text(live.get("model_name"))),
        ("times", "site local, " + U.offset_text(meta.get("utc_offset_hours")))]),
        U.notice("no outcome yet; tier-3 error not measured", "caution")))
    S.append(_settings_section(ctx))
    pk = prof.loc[pred.idxmax()] if ok.any() else None
    S.append(U.section(
        "Forecast summary",
        U.kv([("predicted energy (kWh)", f"{(pred[ok] * step_h).sum() / 1000:.3f}" if step_h and ok.any() else
               U.NOT_RECORDED), ("peak predicted (kW)", f"{pk['predicted_pmax'] / 1000:.3f}" if pk is not None else
                                 U.NOT_RECORDED),
              ("peak at", f"{pd.Timestamp(pk['timestamp']):%H:%M}" if pk is not None else U.NOT_RECORDED),
              ("rows with no prediction", int((~ok).sum()))]),
        U.table(["time", "weather tier", "irradiance W/m²", "ambient °C", "cell °C (derived)", "predicted W"],
                [[f"{pd.Timestamp(r['timestamp']):%Y-%m-%d %H:%M}", "3 · forecast", r.get("irradiance"),
                  r.get("ambient_temp"), r.get("module_temp"), r.get("predicted_pmax")]
                 for r in prof.to_dict("records")], empty="-")))
    S.append(U.section("Prediction intervals", U.notice(
        "No interval is shown in Live mode: the interval was calibrated on tier-1 (measured) weather, and showing it "
        "beside a tier-3 forecast would imply an error figure that has never been measured on this record.",
        "notice")))
    S.append(U.section("Actual against predicted", U.notice("no outcome yet; tier-3 error not measured", "caution")))
    S.append(U.section("Figures", U.para("The Forecast page shows no chart (one table only), so none is reproduced "
                                         "here.")))
    ctx["_predictions_live"] = prof
