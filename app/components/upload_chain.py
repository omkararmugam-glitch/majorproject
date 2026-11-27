"""The upload chain on Data: Detect, Confirm, Clean, Check, Explore, Train, Register.

Every step CALLS ``src`` (schema detection, cleaning, leakage detection, EDA, training, the registry); nothing here
re-implements a rule. The chain only enforces order: a step runs after the one above it succeeded, a re-run clears the
steps below it, and a failed step says which step failed and why.

The bundle lives in the selected site's slot (``pipeline.current``). Register moves it to the new site's slot and
selects that site.
"""
from __future__ import annotations

import logging
import time
from typing import Optional

import pandas as pd
import streamlit as st

from app.components import fmt, ui
from app.components import pipeline as P
from app.components import sitekey as K
from app.components.answer import esc
from src.config import CFG
from src.schema import ColumnMapping

STEPS = ("detect", "confirm", "clean", "check", "explore", "train", "register")
LABEL = {"detect": "Detect", "confirm": "Confirm", "clean": "Clean", "check": "Check", "explore": "Explore",
         "train": "Train", "register": "Register"}
BUTTON = {"detect": "Detect the schema", "confirm": "Confirm this mapping", "clean": "Clean",
          "check": "Run the leakage check", "explore": "Explore", "train": "Train", "register": "Register the site"}

# Measured 2026-11-23 on this machine: train_site_models on 18,581 rows (both performance models, no forecast
# horizons) took 479 s. The estimate scales by row count; forecast horizons were not part of that measurement.
SECONDS_PER_1000_ROWS = 479.0 / 18.581


# --------------------------------------------------------------------------- state
def new_bundle(raw: pd.DataFrame, name: str, bundled: bool = False) -> dict:
    """Sentinels and text in numeric columns are converted BEFORE detection: no statistic ever sees a -999."""
    from src.cleaning.intake import intake_raw
    fixed, first = intake_raw(raw)
    return P._store({"name": name, "key": P.data_key(fixed), "raw": fixed, "raw_original_rows": len(raw),
                     "intake_raw": first, "bundled": bundled, "steps": {}, "assign": {}, "site_id": K.selected_site()})


def status(ds: dict, step: str) -> Optional[str]:
    return (ds.get("steps", {}).get(step) or {}).get("status")


def _set(ds: dict, step: str, ok: bool, **out) -> None:
    """Record a step's outcome and clear every step below it: their inputs just changed."""
    steps = ds.setdefault("steps", {})
    for later in STEPS[STEPS.index(step) + 1:]:
        steps.pop(later, None)
    steps[step] = {"status": "ok" if ok else "failed", **out}


def _ready(ds: dict, step: str) -> bool:
    i = STEPS.index(step)
    return i == 0 or status(ds, STEPS[i - 1]) == "ok"


def current_state(ds: Optional[dict]) -> tuple[str, str, str]:
    """(title, cause, next action) for where the chain stands: the actual cause, never a list of possible ones."""
    if ds is None:
        return ("No dataset uploaded", "Nothing has been uploaded for this site.",
                "upload a .csv or .xlsx file above.")
    s = ds.get("steps", {})
    if "detect" not in s:
        return ("Uploaded, not yet detected", f"{ds['name']} is read ({fmt.count(len(ds['raw']))} rows, "
                f"{len(ds['raw'].columns)} columns); its schema has not been detected.", "run 1. Detect.")
    if s["detect"]["status"] == "failed":
        return ("Detection failed", "No column could be mapped to: " + ", ".join(s["detect"]["missing"])
                + ". Columns in the file that matched nothing: " + (", ".join(s["detect"]["unmapped"]) or "none") + ".",
                "assign those columns by hand in 1. Detect and run it again.")
    if "confirm" not in s:
        return ("Detected, not yet confirmed", "The detected mapping has not been confirmed.",
                "check it in 2. Confirm, correct anything wrong, then confirm it.")
    if "clean" not in s:
        return ("Confirmed, not yet cleaned", "The mapping is confirmed; cleaning has not run.", "run 3. Clean.")
    if s["clean"]["status"] == "failed":
        c = s["clean"]
        return ("Cleaning rejected the dataset", f"Rule: {c['rule']}. Rows affected: {c['rows']}.", c["action"])
    if "check" not in s:
        return ("Cleaned, not yet checked for leakage", "Cleaning passed; the leakage check has not run.",
                "run 4. Check.")
    if s["check"]["status"] == "failed":
        f = s["check"]["fired"][0]
        return ("Leakage check failed", f"Test '{f['test']}' fired on column {f['column']}: {f['reason']}",
                "in 2. Confirm, stop keeping that column as an ordinary input, then run the chain again.")
    if "explore" not in s:
        return ("Checked, not yet explored", "The leakage check passed; EDA has not run on the cleaned data.",
                "run 5. Explore.")
    if "train" not in s:
        return ("Cleaned, not yet trained", "The cleaned data has no trained performance model yet.",
                "run 6. Train.")
    if s["train"]["status"] == "failed":
        return ("Training failed", s["train"]["error"], s["train"]["action"])
    if "register" not in s:
        sid = s["train"]["site_id"]
        return ("Trained, not yet registered", f"Models for {sid} are trained in {K.site_dir(sid).as_posix()}"
                " but the site is not registered, so no page selects it.", "run 7. Register.")
    return ("Registered", f"{s['register']['site_id']} is registered and selected.", "open Models or Sites.")


# --------------------------------------------------------------------------- 1. detect
def _detect(ds: dict) -> None:
    from src.profiler import profile_dataset
    from src.schema import REQUIRED, apply_choice_units
    raw = ds["raw"]
    if ds.get("bundled"):
        from src.ingest import check_bundled_mapping
        m = check_bundled_mapping(raw)              # the reviewed mapping, which detection must reproduce
    else:
        m = profile_dataset(raw, name=ds["name"]).proposed_mapping()
    for canon, col in ds.get("assign", {}).items():
        if col:
            m.resolve(canon, col)
            apply_choice_units(m, raw, canon)
    m._refresh_auxiliary([str(c) for c in raw.columns])
    used = set(m.columns.values()) | set(m.excluded_columns)
    unmapped = [str(c) for c in raw.columns if str(c) not in used]
    missing = [c for c in REQUIRED if c not in m.columns and c not in m.ambiguities]
    ds["mapping"] = m
    _set(ds, "detect", not missing, missing=missing, unmapped=unmapped)


def detect_output(ds: dict) -> None:
    from src.schema import CANONICAL, DESCRIPTIONS, REQUIRED
    s = ds["steps"]["detect"]
    m: ColumnMapping = ds["mapping"]
    rows = [{"canonical": c, "required": c in REQUIRED, "meaning": DESCRIPTIONS[c],
             "column in file": m.columns.get(c) or ("AMBIGUOUS: " + " / ".join(m.ambiguities[c])
                                                    if c in m.ambiguities else fmt.MISSING),
             "unit inferred": m.units.get(c, "") if c in m.columns else "",
             "evidence": m.evidence.get(c, {}).get("reason", "") if c in m.columns else ""} for c in CANONICAL]
    ui.data_table(pd.DataFrame(rows), wide=["evidence"])
    ui.tiles([ui.metric_tile("Mapped", fmt.count(len(m.columns))),
              ui.metric_tile("Not mapped (file columns)", fmt.count(len(s["unmapped"]))),
              ui.metric_tile("Required, no column", fmt.count(len(s["missing"])),
                             tone="refused" if s["missing"] else "ok")])
    if s["unmapped"]:
        st.markdown("**Not mapped:** " + ", ".join(f"`{esc(c)}`" for c in s["unmapped"]))
    if s["status"] == "failed":
        cols = [str(c) for c in ds["raw"].columns]
        with st.form(f"assign_{ds['key']}"):
            picks = {c: st.selectbox(f"Column for {c}", [None] + cols, key=f"assign_{ds['key']}_{c}")
                     for c in s["missing"]}
            if st.form_submit_button("Detect again with these columns"):
                ds["assign"].update({c: v for c, v in picks.items() if v})
                _detect(ds)
                st.rerun()


# --------------------------------------------------------------------------- 2. confirm
def confirm_output(ds: dict) -> None:
    """The detected mapping, editable before anything runs: columns, units, leakage, capacity."""
    from src.schema import CANONICAL, DESCRIPTIONS, REQUIRED, TIMESTAMP, apply_choice_units
    from src.units import CONVERTERS, conversion_record
    raw, proposal = ds["raw"], ds["mapping"]
    done = status(ds, "confirm") == "ok"
    applied: ColumnMapping = ds["steps"]["confirm"]["mapping"] if done else proposal
    cols = [str(c) for c in raw.columns]
    NONE, AUTO = "(not in file)", "detect"
    rev = f"{ds['key']}_{len(ds.get('steps', {}))}_{int(done)}"
    rows = []
    for c in CANONICAL:
        amb = applied.ambiguities.get(c)
        chosen = applied.units.get(c) != proposal.units.get(c)
        rows.append({"canonical": c, "required": c in REQUIRED, "meaning": DESCRIPTIONS[c],
                     "source column": applied.columns.get(c, NONE),
                     "unit in file": (applied.units.get(c) or AUTO) if chosen else AUTO,
                     "detected unit": proposal.units.get(c, ""),
                     "why": ("AMBIGUOUS, choose: " + " / ".join(amb)) if amb else
                            (proposal.evidence.get(c, {}).get("reason", "") if c in proposal.columns
                             else "no plausible column found")})
    all_units = list(dict.fromkeys(u for d in CONVERTERS.values() for u in d))
    edited = st.data_editor(
        pd.DataFrame(rows), hide_index=True, key=f"map_editor_{rev}", width="stretch",
        disabled=["canonical", "required", "meaning", "detected unit", "why"],
        column_config={"source column": st.column_config.SelectboxColumn(options=[NONE] + cols, required=True),
                       "unit in file": st.column_config.SelectboxColumn(
                           options=[AUTO] + all_units, required=True,
                           help="'detect' keeps the detected unit. Choose a unit to override it."),
                       "why": st.column_config.TextColumn("why detected", width="large")})
    m = ColumnMapping.from_dict(proposal.to_dict())
    problems: list[str] = []
    for _, r in edited.iterrows():
        canon, chosen = r["canonical"], (None if r["source column"] == NONE else r["source column"])
        if canon in m.ambiguities and chosen is None:
            continue
        if canon in m.ambiguities or chosen != proposal.columns.get(canon):
            m.resolve(canon, chosen)
            apply_choice_units(m, raw, canon)
        unit = r["unit in file"]
        if chosen is None or canon == TIMESTAMP or unit in (AUTO, m.units.get(canon)):
            continue
        if unit not in CONVERTERS.get(canon, {}):
            problems.append(f"{unit} is not a unit of {canon}")
            continue
        m.choices[f"unit:{canon}"] = {"chosen": unit, "candidates": [m.units.get(canon) or ""]}
        m.units[canon] = unit
        m.conversions = [c for c in m.conversions if c["canonical"] != canon]
        rec = conversion_record(canon, chosen, unit, {}, True, "unit set by the user")
        if rec:
            m.conversions.append(rec)
    m._refresh_auxiliary(cols)
    used = list(m.columns.values())
    problems += [f"`{v}` is mapped to two slots" for v in sorted({v for v in used if used.count(v) > 1})]
    for c in m.conversions:
        st.markdown(f"- :orange-badge[converted] `{esc(c['column'])}` {c['from_unit']} → {c['to_unit']} "
                    f"({esc(c['formula'])}). A wrong unit is a 1000× error.")
    m.confirm_conversions()
    m.leakage = P.live_leakage(ds["key"], P._mapping_key(m), raw, m)
    for col, v in sorted(m.leakage.items()):
        if st.checkbox(f"`{col}` is not leakage ({', '.join(v['rule_names'])}): keep it as an ordinary column",
                       value=col in applied.leakage_overrides, key=f"leak_{rev}_{col}"):
            m.leakage_overrides.append(col)
    default_cap = ds.get("capacity") or P.assumed_capacity(raw, m)[0]
    cap = st.number_input("Rated capacity of the plant (W)", min_value=1.0, value=float(default_cap), step=5.0,
                          key=f"cap_{rev}", help="Sets the power bound and efficiency cap used by cleaning.")
    problems += [x for x in m.blocking_reasons() if x != "mapping not yet confirmed"]
    for x in problems:
        st.markdown(f"- Still open: {x}")
    if _button(ds, "confirm", disabled=bool(problems)):
        m.choices["accepted"] = {"chosen": "reviewed and confirmed by the user", "candidates": []}
        m.confirm()
        ds["capacity"] = float(cap)
        _set(ds, "confirm", True, mapping=m)
        st.rerun()


# --------------------------------------------------------------------------- 3. clean
def _clean(ds: dict) -> None:
    from src.clean import CleaningAbort
    from src.cleaning.intake import intake_mapped
    m: ColumnMapping = ColumnMapping.from_dict(ds["steps"]["confirm"]["mapping"].to_dict())
    raw, intake = intake_mapped(ds["raw"], m)
    ds["intake"] = intake
    if intake.refusal:
        r = intake.refusal
        _set(ds, "clean", False, rule=r["rule"], rows=f"{r['count']} ({r['detail']})", failures=[],
             action="correct that in the file and upload it again.")
        return
    for c in intake.dropped_features:                    # constant column: out of the features, noted in the report
        m.resolve(c, None)
    m._refresh_auxiliary([str(c) for c in raw.columns])
    m.confirm()
    ds["raw_clean"], ds["key_clean"] = raw, P.data_key(raw)
    parsed, canon, failures = P.schema_check(raw, m)
    if failures:
        _set(ds, "clean", False, rule="schema validation", rows="; ".join(f"{f['column']}: {f['problem']}"
                                                                          for f in failures),
             failures=failures, action="fix those columns in the file and upload it again, or correct the mapping "
                                       "in 2. Confirm if a column was matched wrongly.")
        return
    try:
        clean, report = P.clean_cached(ds["key_clean"], P._mapping_key(m), ds.get("capacity"), K.key(), canon, m)
    except (CleaningAbort, ValueError) as exc:
        _set(ds, "clean", False, rule=type(exc).__name__, rows=str(exc), failures=[],
             action="correct the file or the capacity in 2. Confirm, then clean again.")
        return
    ds.update(canonical=canon, clean=clean, report=report, mapping_confirmed=m)
    _set(ds, "clean", True)


def defect_table(ds: dict) -> None:
    """Every defect looked for, with its count, zero included."""
    rows = ds["intake_raw"].table() + (ds["intake"].table() if ds.get("intake") else [])
    ui.data_table(pd.DataFrame(rows).rename(columns={"count": "rows"}), formats={"rows": "count"},
                  wide=["detail"])


def clean_output(ds: dict) -> None:
    from app.components.report_tables import render_cleaning_report
    s = ds["steps"]["clean"]
    defect_table(ds)
    if s["status"] == "failed":
        if s.get("failures"):
            ui.data_table(pd.DataFrame(s["failures"]), wide=["problem"])
        return
    render_cleaning_report(ds["report"])


# --------------------------------------------------------------------------- 4. check
def _check(ds: dict) -> None:
    from src.leakage import RULE_TEXT, detect_leakage
    from src.schema import POWER
    m: ColumnMapping = ds["mapping_confirmed"]
    flagged = P.live_leakage(ds["key_clean"], P._mapping_key(m), ds["raw_clean"], m)
    fired = [{"test": ", ".join(v["rule_names"]), "column": col, "reason": "kept as an ordinary input although "
              "the test flags it: " + (v.get("reason") or "")} for col, v in flagged.items()
             if col in m.leakage_overrides]
    clean = ds["clean"]
    feats = [c for c in CFG.FEATURE_POOL if c in clean.columns and c not in m.excluded_canonical]
    for col, v in detect_leakage(clean[feats + [POWER]], POWER, columns=feats).items():
        fired.append({"test": ", ".join(RULE_TEXT[r] for r in v["rules"]), "column": m.columns.get(col, col),
                      "reason": "; ".join(v["reasons"])})
    excluded = [{"column": col, "test": ", ".join(v["rule_names"])} for col, v in flagged.items()
                if col not in m.leakage_overrides]
    gate = P.site_check(ds["canonical"], ds["report"])
    _set(ds, "check", not fired, fired=fired, excluded=excluded, tested=feats, gate=gate)


def check_output(ds: dict) -> None:
    from src.leakage import RULE_TEXT
    s = ds["steps"]["check"]
    if s["status"] == "failed":
        ui.data_table(pd.DataFrame(s["fired"]), wide=["reason"])
    else:
        ui.notice("No input that reaches training leaks the target. Tests: " + ", ".join(RULE_TEXT.values()) + ".",
                  "ok", "ok", "Pass")
    if s["excluded"]:
        st.markdown("**Excluded before training:** " + "; ".join(f"`{esc(x['column'])}` ({x['test']})"
                                                                 for x in s["excluded"]))
    g = s["gate"]
    same = g["tier"] == P.SAME_SITE
    st.markdown(f"**Site:** {'same as' if same else 'different from'} {CFG.DEFAULT_SITE_ID}"
                + ("" if same else f" ({esc(g['reasons'][0])})"))


# --------------------------------------------------------------------------- 5. explore
def explore_output(ds: dict) -> None:
    figs = P.eda_figures(ds["key_clean"], "unflagged", ds["clean"], ds["report"])

    def show(fid, title):
        val = figs.get(fid)
        st.markdown(f"**{title}**")
        if isinstance(val, str):
            ui.notice(f"Not drawn for this dataset: {val}.", "notice", "info")
            return
        for img in val:
            st.image(img, width="stretch")

    show("monthly_efficiency", "Monthly efficiency: Pmax / Gt")
    c1, c2 = st.columns(2)
    with c1:
        show("pmax_vs_gt", "Pmax against irradiance")
    with c2:
        show("correlation", "Correlation of permitted features and target")
    show("diurnal", "Average diurnal profile by month")
    c3, c4 = st.columns(2)
    with c3:
        show("availability", "Data availability")
    with c4:
        show("gt_distribution", "Irradiance distribution")
    show("ratio_residuals", "Flagged rows: ratio residuals")
    findings = figs.get("findings")
    if isinstance(findings, list):
        st.markdown("**EDA findings**")
        st.markdown(findings[0].replace("# EDA findings (facts computed from the data)", ""))


# --------------------------------------------------------------------------- 6. train
def estimate_seconds(n_rows: int) -> float:
    return SECONDS_PER_1000_ROWS * n_rows / 1000


def training_estimate(n_rows: int) -> str:
    minutes = estimate_seconds(n_rows) / 60
    return (f"About {max(1, round(minutes))} min for {fmt.count(n_rows)} rows "
            f"({SECONDS_PER_1000_ROWS:.0f} s per 1,000 rows, measured on this machine). The page waits until it finishes")


class _Elapsed(logging.Handler):
    """Shows elapsed time and the pipeline's latest log line while training blocks. Same thread, no workers: it
    runs inside src's own logging calls, so it updates exactly as often as training reports progress."""

    def __init__(self, slot, start: float, estimate_s: float):
        super().__init__(logging.INFO)
        self.slot, self.start, self.estimate_s = slot, start, estimate_s

    def emit(self, record: logging.LogRecord) -> None:
        el = time.monotonic() - self.start
        self.slot.markdown(f"Elapsed **{int(el // 60)} min {int(el % 60):02d} s** of about "
                           f"{max(1, round(self.estimate_s / 60))} min · `{esc(record.getMessage()[:120])}`")


def _train(ds: dict, sid: str, meta: dict, horizons: tuple[int, ...]) -> None:
    from src.registry import register_site, site_metadata
    from src.site_training import InsufficientHistory, train_site_models
    if K.site_dir(sid).exists():
        _set(ds, "train", False, error=f"A site called '{sid}' already exists in {K.site_dir(sid).as_posix()}.",
             action="choose another site id; an existing site is never overwritten.")
        return
    est = estimate_seconds(len(ds["clean"]))
    start = time.monotonic()
    with st.status(f"Training {sid}. {training_estimate(len(ds['clean']))}", expanded=True) as box:
        slot = box.empty()
        handler = _Elapsed(slot, start, est)
        src_log = logging.getLogger("src")
        src_log.addHandler(handler)
        try:
            summary = train_site_models(ds["raw_clean"], sid, meta, horizons=horizons or None,
                                        mapping=ColumnMapping.from_dict(ds["mapping_confirmed"].to_dict()))
        except (InsufficientHistory, ValueError) as exc:
            box.update(label=f"Training refused after {time.monotonic() - start:.0f} s", state="error")
            _set(ds, "train", False, error=str(exc), action="see the reason above; correct the data or the site "
                                                            "fields and train again.")
            if K.site_dir(sid).exists():
                import shutil
                shutil.rmtree(K.site_dir(sid))           # the partial output of this failed attempt only
            return
        finally:
            src_log.removeHandler(handler)
        register_site(sid, {**site_metadata(sid), "registration": "pending"})
        _write_comparison(sid)
        el = time.monotonic() - start
        box.update(label=f"Trained {sid} in {int(el // 60)} min {int(el % 60):02d} s", state="complete")
    P.predict_cache_clear()
    _set(ds, "train", True, site_id=sid, summary=summary, seconds=el)


def _write_comparison(sid: str) -> None:
    """The site's model comparison, written into its own namespace by src's own section builders."""
    from src import evaluate as E
    from src.registry import results_dir
    from src.utils.io import load_json
    files = sorted(results_dir(sid).glob("conditional_*.json"), key=lambda p: (p.stem != "conditional_env_time", p.stem))
    if not files:
        return
    sections = [f"# Model comparison — {sid}", "All models evaluated on identical splits of this site's own data. "
                "Metrics in watts."] + [E.conditional_section_md(load_json(p)) for p in files]
    E.write_comparison_table(sections, path=K.site_file("model_comparison.md", sid))


def train_form(ds: dict) -> None:
    from src.site_training import history_days, volume_assessment
    vol = volume_assessment(history_days(ds["clean"]))
    ui.tiles([ui.metric_tile("Usable history", f"{fmt.count(vol['n_days'])} days",
                             f"minimum {vol['min_days']}", tone="refused" if vol["refusal"] else ""),
              ui.metric_tile("Rows", fmt.count(len(ds["clean"]))),
              ui.metric_tile("Expected wait", f"about {max(1, round(estimate_seconds(len(ds['clean'])) / 60))} min",
                             "synchronous: the page waits")])
    if vol["refusal"]:
        ui.notice(vol["refusal"], "refused", "refused", "Too little history to train")
        return
    if vol["warning"]:
        ui.notice(f"Under {vol['warn_days']} days: accuracy at this volume is measurably worse and may not beat the "
                  "physics model.", "caution", "caution")
    with st.form(f"train_{ds['key']}"):
        f1, f2, f3 = st.columns(3)
        sid = f1.text_input("Site id", placeholder="plant_a", help="Letters, digits, _ or -")
        name = f2.text_input("Name")
        cap = f3.number_input("Rated capacity (W)", min_value=1.0, value=float(ds.get("capacity") or 205.0), step=5.0)
        g1, g2, g3, g4 = st.columns(4)
        lat = g1.number_input("Latitude (°)", -90.0, 90.0, float(CFG.SITE_LATITUDE_DEG), 0.25)
        lon = g2.number_input("Longitude (°)", -180.0, 180.0, float(CFG.SITE_LONGITUDE_DEG), 0.25)
        tilt = g3.number_input("Tilt (°)", 0.0, 90.0, float(CFG.ARRAY_TILT_DEG), 1.0)
        az = g4.number_input("Azimuth (°)", 0.0, 360.0, float(CFG.ARRAY_AZIMUTH_DEG), 5.0)
        horizons = st.multiselect("Also train forecasters (min ahead)", list(CFG.FORECAST_HORIZONS), default=[],
                                  help="Not part of the timing measurement: each horizon adds a comparison run.")
        go = st.form_submit_button(BUTTON["train"], type="primary")
    if go:
        if not sid.strip():
            _set(ds, "train", False, error="No site id was entered.", action="enter a site id and train again.")
        else:
            _train(ds, sid.strip(), {"latitude": lat, "longitude": lon, "tilt": tilt, "azimuth": az,
                                     "rated_capacity_w": cap, "name": name or sid.strip(), "source_file": ds["name"]},
                   tuple(horizons))
        st.rerun()


def train_output(ds: dict) -> None:
    s = ds["steps"]["train"]
    if s["status"] == "failed":
        return
    sid, summ = s["site_id"], s["summary"]
    st.markdown(f"**{sid}** trained in {int(s['seconds'] // 60)} min {int(s['seconds'] % 60):02d} s.")
    cmp_md = K.site_file("model_comparison.md", sid)
    if cmp_md.exists():
        from app.components import artifacts
        body = artifacts.read_md(cmp_md)
        for sec, text in P.md_sections(body).items():
            if sec.startswith("Task A"):
                st.markdown(f"**{sec}**")
                ui.markdown_with_tables(P.md_sections(text, 3)["_preamble"])
    from src.registry import site_metadata
    dom = site_metadata(sid).get("validity_domain") or {}
    if dom:
        st.markdown("**Domain derived from this data**")
        ui.data_table(pd.DataFrame([{"input": k, "min": v["min"], "max": v["max"]} for k, v in dom.items()]),
                      formats={"min": lambda v: f"{v:,.1f}", "max": lambda v: f"{v:,.1f}"})
    if summ.get("leakage_excluded"):
        st.markdown("**Excluded as leakage:** " + ", ".join(f"`{c}`" for c in summ["leakage_excluded"]))


# --------------------------------------------------------------------------- 7. register
def _register(ds: dict) -> None:
    from datetime import datetime, timezone

    from src.registry import register_site, site_metadata
    from src.site_state import transition
    sid = ds["steps"]["train"]["site_id"]
    meta = site_metadata(sid)
    meta.update(registration="registered", registered_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    register_site(sid, meta)
    state = transition(sid, measured_power_attached=True)    # its own crossover is not measured here: ACCUMULATING
    files = sorted(p.name for p in K.site_dir(sid).iterdir())
    _set(ds, "register", True, site_id=sid, state=state, files=files)
    old = ds.get("site_id")
    ds["site_id"] = sid
    st.session_state.setdefault(P.STATE_KEY, {})[sid] = ds
    if old and old != sid:
        st.session_state[P.STATE_KEY].pop(old, None)
        # the uploader still holds the file: without its marker the new site would ingest it again from scratch
        marker = st.session_state.pop(K.skey("last_upload", old), None)
        if marker is not None:
            st.session_state[K.skey("last_upload", sid)] = marker
    st.session_state[P.SITE_KEY] = sid


def register_output(ds: dict) -> None:
    s = ds["steps"]["register"]
    from src.site_state import site_state
    ui.tiles([ui.metric_tile("Site", s["site_id"]), ui.metric_tile("State", site_state(s["site_id"])),
              ui.metric_tile("Files", fmt.count(len(s["files"])), K.site_dir(s["site_id"]).as_posix())])
    c1, c2 = st.columns(2)
    c1.page_link("app_pages/models.py", label="Performance model on Models")
    c2.page_link("app_pages/sites.py", label="Forecast on Sites")


# --------------------------------------------------------------------------- the chain
def _button(ds: dict, step: str, disabled: bool = False) -> bool:
    done = status(ds, step) is not None
    label = ("Re-run: " if done else "") + BUTTON[step]
    return st.button(label, key=f"run_{step}_{ds['key']}", type="secondary" if done else "primary",
                     disabled=disabled or not _ready(ds, step))


def _head(ds: dict, i: int, step: str) -> None:
    outcome = status(ds, step)
    if outcome == "ok":
        tone, chip = "ok", "done"
    elif outcome == "failed":
        tone, chip = "refused", "failed"
    elif _ready(ds, step):
        tone, chip = "notice", "ready"
    else:
        tone, chip = "notice", f"runs after {i}. {LABEL[STEPS[i - 1]]}"
    ui.card_head(f"{i + 1}. {LABEL[step]}", tone, chips=[chip])


def render(ds: dict) -> None:
    title, cause, action = current_state(ds)
    tone = "refused" if "failed" in title or "rejected" in title else ("ok" if title == "Registered" else "notice")
    ui.notice(f"{cause} Next: {action}", tone, {"refused": "refused", "ok": "ok"}.get(tone, "info"), title)
    trained_here = ds.get("bundled") and K.selected_site() == CFG.DEFAULT_SITE_ID
    for i, step in enumerate(STEPS):
        with st.container(border=True, key=f"step_{step}"):
            _head(ds, i, step)
            if not _ready(ds, step) and status(ds, step) is None:
                continue
            if step == "detect":
                if _button(ds, step):
                    _detect(ds)
                    st.rerun()
                if status(ds, step):
                    detect_output(ds)
            elif step == "confirm":
                confirm_output(ds)
            elif step == "clean":
                if _button(ds, step):
                    _clean(ds)
                    st.rerun()
                if status(ds, step):
                    clean_output(ds)
            elif step == "check":
                if _button(ds, step):
                    _check(ds)
                    st.rerun()
                if status(ds, step):
                    check_output(ds)
            elif step == "explore":
                if _button(ds, step):
                    _set(ds, "explore", True)
                    st.rerun()
                if status(ds, step):
                    explore_output(ds)
            elif step in ("train", "register") and trained_here:
                ui.empty_state(f"{CFG.DEFAULT_SITE_ID} is already trained and registered",
                               f"This is {CFG.DEFAULT_SITE_ID}'s own reviewed dataset; its models are in "
                               f"{K.site_dir(CFG.DEFAULT_SITE_ID).as_posix()}.",
                               "open Models. Retraining it is scripts/run_pipeline.py's job.", glyph="ok")
            elif step == "train":
                if status(ds, step) == "failed":
                    ui.notice(ds["steps"]["train"]["error"], "refused", "refused", "Training failed")
                if status(ds, step) != "ok":
                    train_form(ds)
                if status(ds, step) == "ok":
                    train_output(ds)
            else:
                if _button(ds, step):
                    _register(ds)
                    st.rerun()
                if status(ds, step):
                    register_output(ds)
