"""The upload chain in Data Hub: Detect, Confirm, Clean, Check, Explore, Train, Register, then optional findings.

Confirm decides by itself (src.ingestion.mapping_check: every candidate scored by physics) and asks a person only when
the top two candidates of a required field tie within the stated margin. After Register the user can request the
replay of the full record, the notable windows and their verified summaries (app.components.findings).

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

SECONDS_PER_1000_ROWS = CFG.TRAIN_SECONDS_PER_1000_ROWS     # a machine timing, CONFIG (src/config.py)


# --------------------------------------------------------------------------- state
def new_bundle(raw: pd.DataFrame, name: str, bundled: bool = False) -> dict:
    """Sentinels and text in numeric columns are converted BEFORE detection: no statistic ever sees a -999."""
    from src.cleaning.intake import intake_raw
    fixed, first = intake_raw(raw)
    return P._store({"name": name, "key": P.data_key(fixed), "raw": fixed, "raw_original": raw,
                     "raw_original_rows": len(raw),
                     "intake_raw": first, "bundled": bundled, "steps": {}, "assign": {}, "site_id": K.selected_site()})


def status(ds: dict, step: str) -> Optional[str]:
    return (ds.get("steps", {}).get(step) or {}).get("status")


def _set(ds: dict, step: str, ok: bool, **out) -> None:
    """Record a step's outcome and clear every step below it: their inputs just changed."""
    for key in ("findings_ran", "findings_error", "findings_timings", "findings_llm"):
        ds.pop(key, None)
    steps = ds.setdefault("steps", {})
    for later in STEPS[STEPS.index(step) + 1:]:
        steps.pop(later, None)
    steps[step] = {"status": "ok" if ok else "failed", **out}


def _error(ds: dict, step: str, exc: BaseException, action: str) -> None:
    """A technical failure, NOT a refusal: a file-system state (exists, missing directory, permission), a defect in a
    step, anything but "the data cannot be used". Its own status and its own surface (the error style); it is never
    counted with refusals."""
    import logging
    import traceback as tb

    from src.errors import explain
    steps = ds.setdefault("steps", {})
    for later in STEPS[STEPS.index(step) + 1:]:
        steps.pop(later, None)
    e = explain(exc, f"running the {LABEL[step]} step")            # specific; the traceback goes to the log only
    logging.getLogger(__name__).error("Data step %s failed:\n%s", step,
                                      "".join(tb.format_exception(type(exc), exc, exc.__traceback__)))
    steps[step] = {"status": "error", "error": f"{e['rule']}: {e['detail']}", "action": action}


def _error_text(ds: dict, step: str, text: str, action: str) -> None:
    """An already-explained error (e.g. the ingestion graph's own error result) on a step."""
    steps = ds.setdefault("steps", {})
    for later in STEPS[STEPS.index(step) + 1:]:
        steps.pop(later, None)
    steps[step] = {"status": "error", "error": text, "action": action}


def _ready(ds: dict, step: str) -> bool:
    i = STEPS.index(step)
    return i == 0 or status(ds, STEPS[i - 1]) == "ok"


def current_state(ds: Optional[dict]) -> tuple[str, str, str]:
    """(title, cause, next action) for where the chain stands: the actual cause, never a list of possible ones."""
    if ds is None:
        return ("No dataset uploaded", "Nothing has been uploaded yet. A site is what a dataset describes: uploading "
                "one runs the whole chain and registers the site it describes.", "upload a .csv or .xlsx file above.")
    s = ds.get("steps", {})
    for i, step in enumerate(STEPS):
        out = s.get(step)
        if out is None:
            u = (s.get("detect") or {}).get("unresolved")
            if step == "confirm" and u:
                return ("Waiting for a mapping", "; ".join(f"{len(v)} columns fit {c} equally well by the physics "
                                                          f"tests ({', '.join(v)})" for c, v in u.items()) + ".",
                        "choose one of the two; the chain then carries on by itself.")
            stop = ds.get("stop_before") or AUTO_STOP_BEFORE
            if stop and i >= STEPS.index(stop):
                return (f"Stopped before {i + 1}. {LABEL[step]}", "A debugging re-run re-runs the chain up to, not "
                        "including, Train, so it never registers a second site.",
                        f"press Re-run on {i + 1}. {LABEL[step]} to continue, or upload the file again.")
            return (f"Running: {i + 1}. {LABEL[step]}", f"{ds['name']} ({fmt.count(len(ds['raw']))} rows, "
                    f"{len(ds['raw'].columns)} columns) is going through the chain.", "nothing: it runs by itself.")
        if out["status"] == "failed":
            if step == "clean":
                return ("Cleaning rejected the dataset", f"Rule: {out['rule']}. Rows affected: {out['rows']}.",
                        out["action"])
            if step == "check":
                f = out["fired"][0]
                return ("Leakage check failed", f"Test '{f['test']}' fired on column {f['column']}: {f['reason']}",
                        "in 2. Confirm, stop keeping that column as an ordinary input.")
            return (f"{i + 1}. {LABEL[step]} refused", out.get("error", ""), out.get("action", "see the step."))
        if out["status"] == "error":
            return (f"{i + 1}. {LABEL[step]}: error (not a refusal)", out["error"], out["action"])
    sid = s["register"]["site_id"]
    return ("Registered", f"{sid} is registered from this dataset and selected. Every field records whether it was "
            "read, fitted or inferred.", "open Models (performance model) or Sites (forecast).")


# --------------------------------------------------------------------------- 1. detect
def _detect(ds: dict) -> None:
    """Run the ingestion graph with the automatic (pre-filled) mapping: mapping, units, GHI vs POA, and every ladder,
    including the DERIVED capacity and temperature coefficient with their confidence intervals."""
    from src.ingestion.graph import run
    from src.schema import REQUIRED, apply_choice_units
    raw = ds["raw"]
    state = run(ds["raw_original"], ds["name"], site_sheet=(ds.get("table_choice") or {}).get("site_sheet"),
                disabled_repairs=ds.get("disabled_repairs", ()))
    m = state["mapping"]
    for canon, col in ds.get("assign", {}).items():
        if col:
            m.resolve(canon, col)
            apply_choice_units(m, raw, canon)
    m._refresh_auxiliary([str(c) for c in raw.columns])
    used = set(m.columns.values()) | set(m.excluded_columns)
    unmapped = [str(c) for c in raw.columns if str(c) not in used]
    missing = [c for c in REQUIRED if c not in m.columns and c not in m.ambiguities]
    ds["mapping"], ds["ingest"] = m, state
    _set(ds, "detect", True, missing=missing, unmapped=unmapped, unresolved=unresolved(m),
         ties={c: [x for x in v["scores"] if x["column"] in v["tied"]] for c, v in ties(m).items()})


def ties(m: ColumnMapping) -> dict[str, dict]:
    """Required fields with two or more candidates within the stated margin of the top score (mapping_check)."""
    return {c: v for c, v in m.choices.items() if isinstance(v, dict) and v.get("tie") and len(v.get("tied", [])) > 1}


def unresolved(m: ColumnMapping) -> dict[str, list[str]]:
    """The one thing the chain stops for: a REQUIRED field whose best candidates the physics tests cannot tell apart
    (every candidate within the margin is offered). Everything else is decided by the scores (Confirm reports how). A
    required field with no candidate at all is not a question for a person: the ingestion graph refuses the file."""
    return {c: list(v["tied"]) for c, v in ties(m).items()}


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
    if s.get("unresolved"):
        st.markdown("**Could not decide:** " + "; ".join(
            f"{c} (candidates: {', '.join(f'`{esc(x)}`' for x in v[:8])})" for c, v in s["unresolved"].items())
            + ". The chain waits on 2. Confirm.")
    from app.components import self_description
    self_description.render(ds["ingest"]["result"])
    _figures(ds, ("capacity", "temperature_coefficient"))      # beside the capacity and gamma rungs just listed


def _figures(ds: dict, which: tuple) -> None:
    """Show the working (app.components.working) for the numbers this step derived; never stops the step."""
    from app.components import failure, working
    from src.clean import derived_domain_from_report
    state = ds.get("ingest")
    if not state:
        return
    for name in which:
        with failure.guard(f"Data: figure ({name})", f"The {name.replace('_', ' ')} figure could not be drawn",
                           intact="Nothing was changed: the step's result and its numbers above are unaffected."):
            if name == "validity_domain":
                if state.get("power_only"):
                    st.caption("The validity chart needs irradiance and module temperature. "
                               "This file contains power readings only.")
                    continue
                rep = ds.get("report") or state.get("report")
                working.validity_domain(state, derived_domain_from_report(rep) if rep is not None else None)
            else:
                getattr(working, name)(state)


# --------------------------------------------------------------------------- 2. confirm
def _auto_confirm(ds: dict) -> None:
    """Everything resolvable was resolved by detection (ambiguities by stated rule): accepted without a click."""
    _set(ds, "confirm", True, mapping=ds["mapping"], auto=True)


def decisions_table(m: ColumnMapping) -> None:
    """What Confirm decided for every field, and why: the physics score of each candidate (src.ingestion.mapping_check)."""
    rows = []
    for c, v in m.choices.items():
        if not isinstance(v, dict) or c.startswith("_") or "scores" not in v:
            continue
        sc = v["scores"]
        rows.append({"field": c, "column": v.get("chosen"), "score": sc[0]["score"] if sc else None,
                     "runner-up": f"{sc[1]['column']} ({sc[1]['score']:.2f})" if len(sc) > 1 else "none",
                     "decided by": v.get("decided_by") or ("a person (tie)" if v.get("tie") else
                                                           "not confirmed by physics" if v.get("warning") else
                                                           "physics score"),
                     "tests": "; ".join(f"{k}: {x:.2f}" if isinstance(x, float) else f"{k}: {x}"
                                        for k, x in (sc[0]["tests"] if sc else {}).items())})
    if rows:
        ui.data_table(pd.DataFrame(rows), formats={"score": "ratio"}, wide=["tests"])
    weak = [f"{c} ← {v.get('chosen')}" for c, v in m.choices.items()
            if isinstance(v, dict) and not c.startswith("_") and v.get("warning")]
    if weak:
        ui.notice(f"Not verified by physics: {', '.join(weak)}. The physics score is below "
                  f"{CFG.MAPPING_CONFIDENT_SCORE}, so the column was chosen without the tests confirming it. "
                  "Check it before relying on this site's results.", "caution", "caution")
    v = m.choices.get("_verification") or {}
    if v:
        st.markdown(f"Each score is the product of its tests (each in [0, 1]). A person is asked only when the top two "
                    f"candidates of a required field are within {v.get('margin')} of each other. "
                    f"LLM calls: {v.get('llm_calls', 0)}.")


def confirm_output(ds: dict) -> None:
    s = ds["steps"].get("confirm") or {}
    if s.get("status") == "ok":
        m: ColumnMapping = s["mapping"]
        st.markdown(f"Decided without input: {fmt.count(len(m.columns))} fields mapped." if s.get("auto") else
                    f"{fmt.count(len(m.columns))} fields mapped; one decided by a person (the scores tied).")
        decisions_table(m)
        with st.expander("Override the mapping (debugging: re-runs the chain up to Train)"):
            mapping_editor(ds)
        return
    if ds.get("mapping") is not None:
        decisions_table(ds["mapping"])


def tie_question(ds: dict) -> None:
    """The single remaining human input: two candidates for a required field that the tests cannot tell apart."""
    from src.ingestion.graph import run
    from src.schema import apply_choice_units
    t = (ds["steps"].get("detect") or {}).get("ties") or {}
    for canon, tied in t.items():
        ui.outcome(f"Which column is {canon}?", [
            ", ".join(f"'{s['column']}' scores {s['score']:.2f}" for s in tied) + ": all within the "
            f"{CFG.MAPPING_TIE_MARGIN} margin of the best, so the data cannot tell them apart."],
            tone="caution", glyph="caution")
        for s in tied:
            st.markdown(f"- `{esc(s['column'])}`: " + "; ".join(
                f"{k} {x:.2f}" if isinstance(x, float) else f"{k} ({x})" for k, x in s["tests"].items()))
        cols = [s["column"] for s in tied]
        pick = st.radio(f"Column for {canon}", cols, key=f"tie_{canon}_{ds['key']}", horizontal=True)
        if st.button(f"Use '{pick}' for {canon}", key=f"tie_go_{canon}_{ds['key']}", type="primary"):
            m = ColumnMapping.from_dict(ds["mapping"].to_dict())
            m.resolve(canon, pick)
            apply_choice_units(m, ds["raw"], canon)
            m.choices[canon] = {"chosen": pick, "candidates": cols, "scores": tied, "tie": True, "tied": cols,
                                "decided_by": "a person (the top two scored within the margin)",
                                "why": "chosen by a person: the physics scores tied"}
            m.confirm_conversions()
            m.confirm()
            ds["ingest"] = run(ds["raw_original"], ds["name"], site_sheet=(ds.get("table_choice") or {}).get("site_sheet"),
                               confirmed_mapping=m,
                               disabled_repairs=ds.get("disabled_repairs", ()))
            ds["mapping"] = m
            _set(ds, "confirm", True, mapping=m, auto=False)
            st.rerun()
        return                                         # one question at a time


def mapping_editor(ds: dict) -> None:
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
    problems += [x for x in m.blocking_reasons() if x != "mapping not yet confirmed"]
    for x in problems:
        st.markdown(f"- Still open: {x}")
    if _button(ds, "confirm", disabled=bool(problems)):
        from src.ingestion.graph import run
        override = status(ds, "confirm") == "ok"             # a debugging re-run, not the normal path
        m.choices["accepted"] = {"chosen": "reviewed and confirmed by the user", "candidates": []}
        m.confirm()
        ds["ingest"] = run(ds["raw_original"], ds["name"], site_sheet=(ds.get("table_choice") or {}).get("site_sheet"),
                           confirmed_mapping=m,
                           disabled_repairs=ds.get("disabled_repairs", ()))
        _set(ds, "confirm", True, mapping=m)
        if override:
            ds["stop_before"] = "train"
        else:
            ds.pop("stop_before", None)
        st.rerun()


# --------------------------------------------------------------------------- 3. clean
def _clean(ds: dict) -> None:
    state = ds["ingest"]
    r = state["result"]
    ds["intake"] = state.get("intake")
    if r["status"] == "refused":
        x = r["refusal"]
        _set(ds, "clean", False, rule=x["rule"], rows=f"{x['count']} ({x['detail']})", failures=[],
             action="correct that in the file and upload it again.")
        return
    if r["status"] == "error":                    # a node raised: the graph's explained error, never a traceback
        x = r.get("refusal") or {}
        _error_text(ds, "clean", f"{x.get('rule')}: {x.get('detail')}",
                    x.get("action") or "nothing was registered or trained; earlier steps are intact.")
        return
    if r["status"] != "ok":
        # not a refusal: the graph's own ASSESS step says the CHECKS failed ("the checks are not running"), which is
        # the system's condition, not the file's. An ERROR (src.errors): never counted with refusals.
        why = "; ".join(f"{f['symptom']}: {f['diagnosis']}" for f in r["findings"]) or r["status"]
        _error(ds, "clean", RuntimeError(f"{r['status']} ({why})"),
               "nothing was registered or trained; earlier steps are intact. If the file is genuinely clean, the "
               "near-zero-flag guard (CFG.NEAR_ZERO_RATE) is what stopped it.")
        return
    raw = state["fixed"]
    ds.update(canonical=state["canonical"], clean=state["clean"], report=state["report"],
              mapping_confirmed=state["mapping"], raw_clean=raw, key_clean=P.data_key(raw))
    _set(ds, "clean", True)


def defect_table(ds: dict) -> None:
    """Every defect looked for, with its count, zero included."""
    rows = (ds["ingest"]["result"]["defects"] if ds.get("ingest") else
            ds["intake_raw"].table() + (ds["intake"].table() if ds.get("intake") else []))
    ui.data_table(pd.DataFrame(rows).rename(columns={"count": "rows"}), formats={"rows": "count"},
                  wide=["detail"])


def clean_output(ds: dict) -> None:
    from app.components.report_tables import render_cleaning_report
    s = ds["steps"]["clean"]
    defect_table(ds)
    n_tail = ((ds.get("ingest") or {}).get("result") or {}).get("trailing_weather_rows") or 0
    if n_tail:
        from src.cleaning.intake import trailing_weather_message
        ui.notice(trailing_weather_message(n_tail), "notice", "info")
    if s["status"] == "failed":
        if s.get("failures"):
            ui.data_table(pd.DataFrame(s["failures"]), wide=["problem"])
        return
    render_cleaning_report(ds["report"])
    _figures(ds, ("cleaning", "defect_timeline", "validity_domain"))


# --------------------------------------------------------------------------- 4. check
def _check(ds: dict) -> None:
    from src.leakage import RULE_TEXT, detect_leakage
    from src.schema import POWER
    m: ColumnMapping = ds["mapping_confirmed"]
    flagged = P.live_leakage(ds["key_clean"], P._mapping_key(m), ds["raw_clean"], m)
    fired = [{"test": ", ".join(v["rule_names"]), "column": col, "reason": "kept as an ordinary input although "
              "the test flags it: " + (v.get("reason") or "")} for col, v in flagged.items()
             if col in m.leakage_overrides]
    from src.schema import OPTIONAL
    clean = ds["clean"]
    feats = [c for c in CFG.FEATURE_POOL if c in clean.columns and c not in m.excluded_canonical]
    excluded = [{"column": col, "test": ", ".join(v["rule_names"])} for col, v in flagged.items()
                if col not in m.leakage_overrides]
    for col, v in detect_leakage(clean[feats + [POWER]], POWER, columns=feats).items():
        src = m.columns.get(col, col)
        if col in OPTIONAL and src not in m.leakage_overrides:
            # an optional input that leaks is DROPPED and training goes on without it (recorded as leakage, so the
            # quality record lists it under columns_dropped); it never stops the chain
            m.leakage[src] = v
            excluded.append({"column": src, "test": ", ".join(v["rule_names"])})
            continue
        fired.append({"test": ", ".join(RULE_TEXT[r] for r in v["rules"]), "column": src, "reason": v["reason"]})
    _set(ds, "check", not fired, fired=fired, excluded=excluded, tested=feats)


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


def duration(seconds: float) -> str:
    s = int(round(max(seconds, 0)))
    return f"{s // 60} min {s % 60:02d} s" if s >= 60 else f"{s} s"


class Live:
    """The ONE live progress line. Steps that finish in under a second are never announced: only the steps that take
    longer (reading and checking the file, training, the replay and the summaries) write to it."""

    def __init__(self, slot):
        self.slot = slot

    def say(self, text: str) -> None:
        if self.slot is not None:
            self.slot.markdown(ui.live_line(text))


def n_models() -> int:
    """Candidates trained: every algorithm of the zoo for each conditional feature set (src.models)."""
    from src.models import model_registry
    from src.site_training import DEFAULT_FEATURE_SETS
    return len(DEFAULT_FEATURE_SETS) * len(model_registry("conditional"))


class _Elapsed(logging.Handler):
    """Updates the live line from training's own log: which model of how many, elapsed, and the row-count estimate of
    what remains. Same thread, no workers: it runs inside src's logging calls."""

    def __init__(self, live: Live, start: float, estimate_s: float):
        super().__init__(logging.INFO)
        self.live, self.start, self.estimate_s = live, start, estimate_s
        self.k, self.n = 0, n_models()

    def emit(self, record: logging.LogRecord) -> None:
        if record.getMessage().startswith("[conditional] model "):
            self.k += 1
        el = time.monotonic() - self.start
        left = self.estimate_s - el
        rest = f"about {duration(left)} remaining" if left > 0 else "longer than the row-count estimate"
        self.live.say(f"Training — model {max(self.k, 1)} of {self.n} · {duration(el)} elapsed · {rest}")


def _train(ds: dict, live: Optional[Live] = None) -> None:
    """Train and persist the site. Its id and name are DERIVED (an identifier column in the file, else the file name),
    never typed; capacity, location, tilt and the temperature coefficient come from the ladders (1. Detect)."""
    from src.ingestion.identity import derive_identity
    from src.ingestion.train import Refused, train_and_register
    from src.ingestion.identity import dataset_identity
    did = dataset_identity(ds.get("file_sha256") or P.data_key(ds["raw_original"]),
                           (ds.get("table_choice") or {}).get("sheet"), ds["mapping_confirmed"])
    ident = {**derive_identity(ds["raw_original"], ds["name"], dataset_id=did),
             "dataset_sha256": ds.get("file_sha256")}      # the uploaded file's own hash; None if never computed
    sid, update = ident["site_id"], bool(ident.get("existing"))
    live = live or Live(st.empty())
    est = estimate_seconds(len(ds["clean"]))
    start = time.monotonic()
    handler = _Elapsed(live, start, est)
    handler.emit(logging.LogRecord("src", logging.INFO, "", 0, "starting", None, None))
    src_log = logging.getLogger("src")
    src_log.addHandler(handler)
    try:
        if ds["ingest"].get("power_only"):            # T0: no model can be trained; baselines are measured at Register
            from src.ingestion.power_only import register as register_t0
            out = register_t0(ds["ingest"], sid, name=ident["name"], identity=ident, update=update)
        else:
            from src.models import BOOSTING_JOBS
            token = BOOSTING_JOBS.set(4)
            try:
                out = train_and_register(ds["ingest"], sid, name=ident["name"], identity=ident, update=update,
                                         why="re-ingested on Data" if update else "first ingestion")
            finally:
                BOOSTING_JOBS.reset(token)
    except Refused as exc:                                  # the data cannot be used
        _set(ds, "train", False, error=str(exc), action="see the reason above; earlier steps are intact.",
             seconds=time.monotonic() - start)
        return
    except Exception as exc:  # noqa: BLE001  (an ERROR: the previous version stays live, nothing half-written)
        _error(ds, "train", exc, "nothing was changed: the previous model version is still live. Re-run Train once "
                                 "the cause is fixed.")
        return
    finally:
        src_log.removeHandler(handler)
    _write_comparison(sid)
    el = time.monotonic() - start
    P.predict_cache_clear()
    _set(ds, "train", True, site_id=sid, identity=ident, model_version=out["model_version"], updated=update,
         summary=out["summary"] or {}, seconds=el, physics_test_mae_w=out.get("physics_test_mae_w"),
         model_rung=out["model_rung"], findings=out["findings"])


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


def train_volume(ds: dict) -> None:
    from src.site_training import volume_assessment
    vol = volume_assessment(ds["clean"])
    best = (f"best regime {vol['best_regime']} W/m²: {fmt.count(vol['best_n'])} rows, needs {vol['needs']}"
            if vol["best_regime"] else f"needs {vol['needs']} in one irradiance regime")
    ui.tiles([ui.metric_tile("Usable history", f"{fmt.count(vol['n_days'])} days", "no fixed minimum"),
              ui.metric_tile("Calibration rows", fmt.count(vol["best_n"]), best,
                             tone="refused" if vol["refusal"] else ""),
              ui.metric_tile("Rows", fmt.count(len(ds["clean"]))),
              ui.metric_tile("Expected wait", f"about {max(1, round(estimate_seconds(len(ds['clean'])) / 60))} min",
                             "estimated from the row count")])


def train_output(ds: dict) -> None:
    s = ds["steps"]["train"]
    if s["status"] == "failed":
        return
    sid, summ = s["site_id"], s["summary"]
    ident = (s.get("identity") or {}).get("provenance") or {}
    st.markdown(f"**{sid}** trained in {int(s['seconds'] // 60)} min {int(s['seconds'] % 60):02d} s. "
                f"Model rung: {s.get('model_rung', '')}. Model version {s.get('model_version', '')}"
                + (" (this dataset was already registered: the site was UPDATED, the earlier version archived)"
                   if s.get("updated") else "") + f". Site id {ident.get('source', '')}: {ident.get('method', '')}.")
    from app.components import quality
    from src.registry import site_metadata as _meta
    if not summ and _meta(sid).get("cannot_train"):          # the training signal is gone: the physics chain stands
        quality.cannot_train(sid, _meta(sid)["cannot_train"], key=f"data_{sid}")
    else:
        q = (summ.get("models") or {})
        main = "conditional_env_time" if "conditional_env_time" in q else next(iter(q), None)
        quality.render((q.get(main) or {}).get("quality"), main or "", key=f"data_{sid}")
    for f in s.get("findings", []):
        ui.notice(f"{f['symptom']}: {f['diagnosis']}.", "caution", "caution", "Trained model loses to the physics chain")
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
    from src.ingestion.pipeline import classify_site, finish_registration
    sid = ds["steps"]["train"]["site_id"]
    # registered, then measured against its own baselines and PVWatts on its own held-out days: the state moves to
    # VALIDATED only on that evidence and the CONFIG minimum-evidence rule (src.ingestion.validation)
    ev = finish_registration(sid)
    state = ev["state"]
    sheet = (ds.get("table_choice") or {}).get("site_sheet")
    if sheet:                                  # the workbook's site sheet: coordinates, timezone, tilt... read
        from src.ingestion.site_sheet import apply_site_sheet
        apply_site_sheet(sid, sheet)
    trained = None if ds["ingest"].get("power_only") else bool(ds["steps"]["train"].get("summary"))
    classify_site(sid, ds["ingest"], trained=trained)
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
# Upload runs through Register. Full replay and summaries run on request. The chain stops for
# exactly one reason: two candidates for a required field that the physics tests cannot tell apart. A failed step halts
# the chain there and is named in the outcome line; earlier results are kept.
#
# The page shows RESULTS, not procedure: while it runs, one live line; afterwards, one outcome line and the result.
# Every step's detail (and its one debugging Re-run, which re-runs up to but not including Train, so it never registers
# a second site) is inside "How this was derived", collapsed. Tests set AUTO_STOP_BEFORE to keep a run short.
AUTO_STOP_BEFORE: Optional[str] = None
RUNNERS = {"detect": _detect, "clean": _clean, "check": _check, "explore": lambda ds: _set(ds, "explore", True),
           "train": _train, "register": _register}
ANNOUNCE = {"detect": "Reading and checking the file", "clean": "Cleaning measurements",
            "check": "Checking training inputs", "register": "Validating and registering the site"}


def _may_advance(ds: dict, step: str) -> bool:
    if status(ds, step) is not None or not _ready(ds, step):
        return False
    for stop in (ds.get("stop_before"), AUTO_STOP_BEFORE):
        if stop and STEPS.index(step) >= STEPS.index(stop):
            return False
    if step == "confirm":
        return not (ds["steps"].get("detect") or {}).get("unresolved")
    return True


def _advance(ds: dict, i: int, step: str, live: Live) -> bool:
    """Run ``step`` if it is next and the chain may advance; True if it ran."""
    if not _may_advance(ds, step):
        return False
    if step == "confirm":
        _auto_confirm(ds)
        return True
    if step == "train":
        _train(ds, live)
        return True
    if step in ANNOUNCE:
        live.say(f"{ANNOUNCE[step]} — {fmt.count(len(ds['raw']))} rows")
    try:
        RUNNERS[step](ds)
    except Exception as exc:  # noqa: BLE001  (a step that raises halts the chain: an ERROR, never a refusal)
        _error(ds, step, exc, "this is a defect in the step, not in the file; earlier steps are intact.")
    return True


def _button(ds: dict, step: str, disabled: bool = False) -> bool:
    done = status(ds, step) is not None
    label = ("Re-run: " if done else "") + BUTTON[step]
    return st.button(label, key=f"run_{step}_{ds['key']}", type="secondary" if done else "primary",
                     disabled=disabled or not _ready(ds, step))


def _rerun_button(ds: dict, step: str) -> None:
    """One Re-run per finished step, for debugging, inside the disclosure. Not the normal path."""
    if status(ds, step) is None or step == "confirm":         # confirm's re-run is the mapping override
        return
    note = {"train": "Re-run: Train (same dataset: updates this site to a new model version)",
            "register": "Re-run: Register"}.get(step, f"Re-run: {BUTTON[step]}")
    if st.button(note, key=f"run_{step}_{ds['key']}", type="tertiary"):
        if step == "train":
            _train(ds)
            ds.pop("findings_ran", None)                       # a new model version: replay and findings again
        else:
            RUNNERS[step](ds)
            if STEPS.index(step) < STEPS.index("train"):
                ds["stop_before"] = "train"
        st.rerun()


def _head(ds: dict, i: int, step: str) -> None:
    outcome_ = status(ds, step)
    waiting = step == "confirm" and outcome_ is None and (ds["steps"].get("detect") or {}).get("unresolved")
    if outcome_ == "ok":
        tone, chip = "ok", "done"
    elif outcome_ == "failed":
        tone, chip = "refused", "failed"
    elif outcome_ == "error":
        tone, chip = "error", "error"
    elif waiting:
        tone, chip = "caution", "waiting for a person: two columns tie"
    elif _ready(ds, step):
        stop = ds.get("stop_before") or AUTO_STOP_BEFORE
        tone, chip = "notice", ("stopped: re-run above" if stop and STEPS.index(step) >= STEPS.index(stop)
                                else "next")
    else:
        tone, chip = "notice", f"after {i}. {LABEL[STEPS[i - 1]]}"
    ui.card_head(f"{i + 1}. {LABEL[step]}", tone, chips=[chip])


OUTPUT = {"detect": detect_output, "clean": clean_output, "check": check_output, "explore": explore_output,
          "train": train_output, "register": register_output}

REFUSED_AT = {"No parseable timestamp column": "Detect", "No power or energy column": "Detect"}


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


def outcome(ds: dict) -> tuple[str, str, list[str]]:
    """(tone, title, lines): the one outcome line of the run."""
    s = ds.get("steps", {})
    for i, step in enumerate(STEPS):
        out = s.get(step)
        if out is None:
            if step == "confirm" and (s.get("detect") or {}).get("unresolved"):
                f = next(iter(s["detect"]["unresolved"]))
                return "caution", f"Waiting for one decision: which column is {f}", [
                    "Its best candidates score within the stated margin of each other; everything else was decided."]
            stop = ds.get("stop_before") or AUTO_STOP_BEFORE
            if stop and i >= STEPS.index(stop):
                return "notice", f"Stopped before {LABEL[step]}", [
                    "A debugging re-run runs the chain up to, not including, Train, so it never registers a second "
                    "site. Re-run Train inside 'How this was derived' to continue, or upload the file again."]
            return "notice", f"Running: {LABEL[step]}", []
        if out["status"] == "error":
            return "error", f"Error at {LABEL[step]} (not a refusal)", [out["error"], _cap(out["action"])]
        if out["status"] == "failed":
            if step == "clean":
                at = REFUSED_AT.get(out.get("rule"), "Clean")
                return "refused", f"Refused at {at}", [f"{out['rule']}: {out['rows']}.", _cap(out["action"])]
            if step == "check":
                f = out["fired"][0]
                return "refused", "Refused at Check", [f"Test '{f['test']}' fired on column {f['column']}: "
                                                       f"{f['reason']}"]
            return "refused", f"Refused at {LABEL[step]}", [out.get("error", ""), _cap(out.get("action", ""))]
    t, reg = s["train"], s["register"]
    summ = t.get("summary") or {}
    m = (summ.get("models") or {}).get("conditional_env") or {}
    mae = m.get("test_mae") if m else t.get("physics_test_mae_w")
    days = (summ.get("volume") or {}).get("n_days")
    rows = len(ds["clean"]) if ds.get("clean") is not None else None
    parts = [f"{fmt.count(rows)} rows" if rows else None, f"{fmt.count(days)} days" if days else None,
             f"model v{t.get('model_version')}", f"MAE {mae:.2f} W" if mae is not None else None,
             "domain derived" if _has_domain(reg["site_id"]) else None]
    return "ok", f"{reg['site_id']} registered", [" · ".join(p for p in parts if p)] + repair_line(ds)


def repair_line(ds: dict) -> list[str]:
    """'3 repairs applied · 12 rows quarantined': the repair ladder's count, under the result."""
    r = (ds.get("ingest") or {}).get("result") or {}
    if "repair_summary" not in r:
        return []
    s = r["repair_summary"]
    n, q = s["applied"], r.get("quarantined_rows", 0)
    parts = [f"{n} repair{'s' if n != 1 else ''} applied", f"{fmt.count(q)} row{'s' if q != 1 else ''} quarantined"]
    if s.get("reverted"):
        parts.append(f"{s['reverted']} reverted")
    return [" · ".join(parts)]


SHOWN = ("repaired", "quarantined", "refused", "reverted", "reported")


def _snapshot(ds: dict) -> dict:
    r = (ds.get("ingest") or {}).get("result") or {}
    t = (ds.get("steps") or {}).get("train") or {}
    m = ((t.get("summary") or {}).get("models") or {}).get("conditional_env") or {}
    return {"trainable": (r.get("rows") or {}).get("trainable"), "quarantined": r.get("quarantined_rows"),
            "status": r.get("status"), "mae": m.get("test_mae") if m else t.get("physics_test_mae_w"),
            "outcomes": {x["id"]: x["outcome"] for x in r.get("repairs", []) if x["outcome"] in SHOWN}}


def _toggle_repair(ds: dict, rid: str) -> None:
    """Revert (or restore) one repair: the chain re-runs with it disabled, up to but not including Train (a debugging
    re-run never registers a second site), and the page shows what changed."""
    before = _snapshot(ds)
    off = set(ds.get("disabled_repairs", ()))
    off ^= {rid}
    ds["disabled_repairs"] = sorted(off)
    ds["repair_change"] = {"id": rid, "action": "reverted" if rid in off else "restored", "before": before}
    ds["steps"] = {}
    ds["stop_before"] = "train"


def repairs_panel(ds: dict) -> None:
    """One line per repair, each with its test, its measured result and margin, and a button to revert it."""
    r = (ds.get("ingest") or {}).get("result") or {}
    recs = [x for x in r.get("repairs", []) if x["outcome"] in SHOWN]
    st.markdown("**Repairs**")
    if not recs:
        looked = len({x["defect"] for x in r.get("repairs", [])})
        st.markdown(f"No repair applied: {looked} kinds of defect looked for, none found that needed one.")
    for x in recs:
        tone = {"repaired": "ok", "quarantined": "caution", "reverted": "caution", "refused": "refused",
                "reported": "notice"}[x["outcome"]]
        margin = (f" Margin {x['margin']:+.2f} {x['unit']}." if x.get("margin") is not None
                  and x["outcome"] in ("repaired", "reverted") else "")
        ui.notice(f"{x['detail']}{margin}", tone, tone if tone != "notice" else "info", x["outcome"].capitalize())
        if x["outcome"] in ("repaired", "reverted"):
            label = "Revert this repair" if x["outcome"] == "repaired" else "Restore this repair"
            if st.button(label, key=f"repair_{x['id']}_{ds['key']}", type="tertiary"):
                _toggle_repair(ds, x["id"])
                st.rerun()
    ch = ds.get("repair_change")
    if ch and status(ds, "clean") is not None:
        now = _snapshot(ds)
        b = ch["before"]
        rows = [{"": "status", "before": b["status"], "after": now["status"]},
                {"": "trainable rows", "before": b["trainable"], "after": now["trainable"]},
                {"": "rows quarantined", "before": b["quarantined"], "after": now["quarantined"]}]
        for rid in sorted(set(b["outcomes"]) | set(now["outcomes"])):
            if b["outcomes"].get(rid) != now["outcomes"].get(rid):
                rows.append({"": rid, "before": b["outcomes"].get(rid, "none found"),
                             "after": now["outcomes"].get(rid, "none found")})
        st.markdown(f"**What changed** ({ch['action']}: `{esc(ch['id'])}`; the chain re-ran up to Train"
                    + (f"; the registered model's MAE was {b['mae']:.2f} W — re-run Train below to measure it "
                       "without this repair" if b.get("mae") is not None else "") + ")")
        ui.data_table(pd.DataFrame(rows).astype(str))


def _has_domain(sid: str) -> bool:
    from src.registry import site_metadata
    try:
        return bool(site_metadata(sid).get("validity_domain"))
    except KeyError:
        return False


def derivation(ds: dict, selected=None) -> None:
    """Every step's detail and its one debugging Re-run: the content is unchanged, only collapsed."""
    for i, step in enumerate(STEPS):
        if selected is not None and step != selected:
            continue
        with st.container(border=True, key=f"step_{step}"):
            _head(ds, i, step)
            if step == "confirm":
                if _ready(ds, step):
                    confirm_output(ds)
                continue
            if step == "train" and status(ds, step) != "ok" and _ready(ds, step):
                train_volume(ds)
                if status(ds, step) == "failed":
                    ui.notice(ds["steps"]["train"]["error"], "refused", "refused", "6. Train refused")
            if status(ds, step) == "error":
                ui.error_state(f"{LABEL[step]}: error", ds["steps"][step]["error"], ds["steps"][step]["action"])
                _rerun_button(ds, step)
                continue
            if status(ds, step) is not None:
                OUTPUT[step](ds)
            _rerun_button(ds, step)


def _findings(ds: dict, live: Live) -> None:
    """Registration is not the end: replay the full record, aggregate, find the notable windows and summarise them."""
    from app.components import agent as A
    from app.components import findings as F
    sid = ds["steps"]["register"]["site_id"]
    q = A.quota()
    llm = bool(q.get("key")) and bool(q.get("enough")) and not A.cached_only_on()
    labels = {"replay": "Replaying the full record", "aggregates": "Computing aggregates",
              "windows": "Finding the windows that need explaining"}
    t0 = time.monotonic()

    def say(step, info):
        el = duration(time.monotonic() - t0)
        if step == "summaries":
            live.say(f"Summarising — {info['window']} ({info['i']} of {info['n']}) · {el} elapsed")
        elif step in labels:
            live.say(f"{labels[step]} · {el} elapsed")
    try:
        out = F.run(sid, live=llm, progress=say)
        ds["findings_timings"] = out.get("timings_s")
        ds.pop("findings_error", None)
    except Exception as exc:  # noqa: BLE001  (reported beside the outcome, never hidden)
        ds["findings_error"] = f"{type(exc).__name__}: {exc}"
    ds["findings_ran"] = True
    ds["findings_llm"] = llm


def result(ds: dict) -> None:
    """Below the outcome line: the tie question, or the findings of a registered site."""
    if (ds["steps"].get("detect") or {}).get("unresolved") and status(ds, "confirm") is None:
        tie_question(ds)
        return
    if status(ds, "register") != "ok":
        return
    if (ds.get("ingest") or {}).get("power_only"):
        ui.notice("Tier T0 (power only): no performance model, so there is no replay of expected power and no window "
                  "to explain. The site's baselines on its own held-out days are on Sites.", "notice", "info")
        return
    sid = ds["steps"]["register"]["site_id"]
    if not ds.get("findings_ran") or ds.get("findings_error"):
        st.caption("Registration is complete. You can open Forecast or Sites now. "
                   "Optional historical analysis replays the full record and can take several minutes.")
        if st.button("Run historical analysis and verified summaries", key=f"findings_{sid}"):
            slot = st.empty()
            _findings(ds, Live(slot))
            slot.empty()
        if not ds.get("findings_ran"):
            return
    from app.components import findings as F
    if ds.get("findings_error"):
        ui.error_state("The findings could not be computed", ds["findings_error"],
                       "The site is registered. Retry the analysis above without retraining.")
        return
    f = F.cached(sid)
    if f is None:
        return
    F.landing(sid, f)
    with st.expander("Full archive", on_change="rerun") as archive:
        if archive.open:
            F.full_archive(sid)


def render(ds: dict, prelude=None) -> None:
    """One live line while it runs; then the outcome line, the result, and the collapsed derivation. ``prelude``
    draws the page's own detail (which sheet was read) at the top of the derivation."""
    top = st.empty()
    live = Live(top)
    registered = False
    for i, step in enumerate(STEPS):
        ran = _advance(ds, i, step, live)
        registered |= ran and step == "register" and status(ds, step) == "ok"
    if registered:
        st.rerun()  # select the new site before building the result UI
    tone, title, lines = outcome(ds)
    from app.components import any_dataset
    if status(ds, "register") == "ok":
        sid = ds["steps"]["register"]["site_id"]
        summary, settings, quality, analysis, steps = st.tabs(
            ["Summary", "Site details", "Data quality", "Analysis", "Processing"],
            key=f"data_tabs_{sid}", on_change="rerun")
        if summary.open:
            with summary:
                ui.outcome("Site registered", lines, tone=tone)
                with st.container(horizontal=True):
                    st.page_link("app_pages/forecast.py", label="Open forecast", icon=":material/trending_up:")
                    st.page_link("app_pages/sites.py", label="View site", icon=":material/location_on:")
                if ds.get("ingest"):
                    any_dataset.upload_panel(ds, summary_only=True)
                    if ds["ingest"].get("power_only"):
                        st.info("Tier T0 (power only). See My Sites for baseline comparisons.")
                from src.registry import site_metadata
                from src.site_state import has_geographic_coordinates
                meta = site_metadata(sid)
                if not has_geographic_coordinates(meta) or (meta.get("t3_probe") or {}).get("needs_consent"):
                    st.info("Open Site details to confirm the location or weather access.")
                st.caption("Review capacity and weather settings in Site details.")
        elif settings.open:
            with settings:
                any_dataset.setup_panel(ds)
                with st.expander("Metadata from the file", on_change="rerun") as info:
                    if info.open:
                        any_dataset.metadata_panel(ds)
        elif quality.open:
            with quality:
                section = st.segmented_control("Quality details", ["Repairs", "Column mapping", "Downloads"],
                                               default="Repairs", required=True, label_visibility="collapsed",
                                               key=f"quality_part_{sid}")
                if section == "Repairs":
                    any_dataset.why_panel(ds)
                    repairs_panel(ds)
                elif section == "Column mapping":
                    any_dataset.mapping_confidence(ds)
                else:
                    any_dataset.downloads(ds)
        elif analysis.open:
            with analysis:
                result(ds)
        elif steps.open:
            with steps:
                if prelude is not None:
                    prelude()
                selected = st.selectbox("Processing step", STEPS, format_func=LABEL.get, key=f"step_view_{sid}",
                                        width=270)
                derivation(ds, selected)
        return
    with top.container():
        ui.outcome(title, lines, tone=tone)
    result(ds)
    if ds.get("ingest"):
        any_dataset.upload_panel(ds)          # tier, quality, "Why this tier / why refused", the questions
    with st.expander("How this was derived"):
        if prelude is not None:
            prelude()
        if ds.get("ingest"):
            repairs_panel(ds)
            any_dataset.inside_fold(ds)       # mapping confidence, metadata, downloads
        derivation(ds)
