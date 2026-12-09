"""Turn artifacts/conformance/results.json into RESULTS.md and the summary tables the app and the docs read.

Every number is computed here from the per-file rows of one suite run; nothing is typed by hand. Each rate carries its
n (the files or checks it is over). A cell with no file behind it is "not measured" with the reason. Development and
held-out files are always reported separately and never pooled.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

NM = "not measured"
KINDS = ("outcome", "mapping", "metadata", "repair", "untestable", "tier", "end_to_end")
KIND_LABEL = {"outcome": "Accepted (not refused, no error)", "mapping": "Column mapping", "metadata": "Metadata inference", "repair": "Repair success",
              "untestable": "Repair declared untestable when the file is too short (correctly)",
              "tier": "Tier correct", "end_to_end": "End to end (upload -> site -> forecast, right tier)"}


ROOT_ART = Path(__file__).resolve().parents[2] / "artifacts" / "conformance"


def freeze() -> dict:
    """The code-freeze record of the fresh held-out set (artifacts/conformance/freeze.json), or {}."""
    p = ROOT_ART / "freeze.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


FIRST_CONTACT = ROOT_ART / "first_contact_before_fixes.json"


def first_contact() -> dict:
    """The nine systems' records as the run at d7213ec (code frozen at 8417c35) scored them: kept, never re-scored."""
    return json.loads(FIRST_CONTACT.read_text(encoding="utf-8")) if FIRST_CONTACT.exists() else {}


def splits() -> tuple:
    fz = freeze()
    at = (f" until the code freeze at commit {fz['commit'][:7]}" if fz.get("commit") else "")
    fc = first_contact()
    fc_at = (f" (run {fc['run_commit']}, code frozen at {fc['code_commit']}; these systems are development files "
             "now)" if fc else "")
    return (("dev", "Development files"),
            ("first_contact", f"First contact (before fixes){fc_at}"),
            ("held_out", f"New held-out set (keys generated from published metadata; never opened{at})"))


def _rate(ok: int, n: int, why: str = "no file in this group has a check of this kind") -> dict:
    return {"ok": ok, "n": n, "rate": (ok / n if n else None), "why": "" if n else why,
            "text": f"{ok}/{n} ({ok / n:.0%})" if n else f"{NM} (n = 0)"}


def _expected_tier(f: dict) -> str:
    e = f["key"]["expect"]
    return e.get("tier") or "refusal expected"


def _rows(f: dict) -> list:
    return f["score"]["rows"]


def summarise(body: dict) -> dict:
    """The tables, as plain dicts: by split x (tier | defect) x metric, plus refusals, errors and forecast error."""
    files = list(body["files"])
    for f in first_contact().get("files", []):          # their own scores from that run, as a group of their own
        files.append({**f, "key": {**f["key"], "split": "first_contact", "split_at_first_contact": f["key"]["split"]}})
    out: dict = {"generated_at": body.get("generated_at"), "n_files": len(body["files"]), "splits": {},
                 "split_titles": [list(x) for x in splits()], "freeze": freeze()}
    for split, _ in splits():
        fs = [f for f in files if f["key"]["split"] == split]
        s: dict = {"n_files": len(fs)}
        # --- per-check metrics, by expected tier and by defect
        for group_name, keyf in (("by_tier", _expected_tier), ("by_defect", lambda f: f["key"]["defect"])):
            g: dict = defaultdict(lambda: {k: [0, 0] for k in KINDS} | {"files": 0})
            for f in fs:
                if f["key"]["expect"]["outcome"] != "accept":
                    continue
                row = g[keyf(f)]
                row["files"] += 1
                for kind, _item, _exp, _got, ok in _rows(f):
                    if kind in KINDS:
                        row[kind][0] += int(bool(ok))
                        row[kind][1] += 1
            s[group_name] = {k: {"files": v["files"], **{kind: _rate(*v[kind]) for kind in KINDS}}
                             for k, v in sorted(g.items())}
        # --- refusals: correct-refusal rate, false acceptance, false refusal
        exp_ref = [f for f in fs if f["key"]["expect"]["outcome"] == "refuse"]
        exp_acc = [f for f in fs if f["key"]["expect"]["outcome"] == "accept"]
        refused_right = sum(1 for f in exp_ref if all(r[4] for r in _rows(f)))
        refused_any = sum(1 for f in exp_ref if f["record"].get("outcome") == "refused")
        accepted_wrongly = sum(1 for f in exp_ref if f["record"].get("outcome") == "accepted")
        refused_wrongly = sum(1 for f in exp_acc if f["record"].get("outcome") == "refused")
        errors = [f for f in fs if f["record"].get("outcome") == "error"]
        s["refusals"] = {
            "correct_refusal": _rate(refused_right, len(exp_ref), "no file in this split should be refused"),
            "refused_for_any_reason": _rate(refused_any, len(exp_ref), "no file in this split should be refused"),
            "false_acceptance": _rate(accepted_wrongly, len(exp_ref), "no file in this split should be refused"),
            "false_refusal": _rate(refused_wrongly, len(exp_acc), "no file in this split should be accepted"),
            "errors": _rate(len(errors), len(fs), "no file in this split"),
        }
        s["refused_files"] = [{"file": f["key"]["name"], "expected": f["key"]["expect"]["outcome"],
                               "rule": (f["record"].get("refusal") or {}).get("rule"),
                               "detail": (f["record"].get("refusal") or {}).get("detail")}
                              for f in fs if f["record"].get("outcome") == "refused"]
        s["error_files"] = [{"file": f["key"]["name"], "error": f["record"].get("error")} for f in errors]
        # --- forecast error on each site's own held-out days
        fc = []
        for f in fs:
            v = (f["record"].get("validation") or {})
            if not v.get("comparators"):
                continue
            row = {"file": f["key"]["name"], "tier": f["record"].get("tier"), "n_days": v.get("n_days"),
                   "n_rows": v.get("n_rows"), "state": f["record"].get("state"), "model": v.get("model")}
            for c, d in v["comparators"].items():
                row[c] = {"mae_w": d.get("mae_w"), "ci": d.get("mae_ci_w"), "model_minus_ci": d.get(
                    "model_minus_this_ci_w"), "significant": d.get("significant")}
            cov = v.get("interval_coverage")
            row["coverage"] = cov
            cap = (f["record"].get("metadata_scored") or {}).get("capacity_w")
            row["capacity_w"] = cap
            fc.append(row)
        s["forecast"] = fc
        s["failing_checks"] = [{"file": f["key"]["name"], "kind": r[0], "item": r[1], "expected": r[2], "got": r[3]}
                               for f in fs for r in _rows(f) if not r[4]]
        out["splits"][split] = s
    return out


def _fmt(v, nd=3):
    if v is None:
        return NM
    if isinstance(v, float):
        return f"{v:.{nd}g}"
    return str(v)


def _ci(ci) -> str:
    if not ci or ci[0] is None:
        return NM
    return f"[{ci[0]:.3g}, {ci[1]:.3g}]"


def _esc(s) -> str:
    return str(s).replace("$", "\\$").replace("|", "\\|").replace("\n", " ")


def markdown(summ: dict, capacity_rtol: float) -> str:
    L = ["# Conformance results", "",
         f"Generated by `scripts/conformance/run_suite.py` at {summ['generated_at']} from "
         "`artifacts/conformance/results.json`; every number below is computed from that file "
         "(`scripts/conformance/report.py`). n is given for every rate. Development and held-out files are reported "
         "separately and never pooled.", "",
         f"Capacity counts as correct within ±{capacity_rtol:.0%} of the published nameplate (the published value is "
         "DC nameplate; the file may measure AC).", ""]
    for split, title in splits():
        s = summ["splits"].get(split) or {}
        L += [f"## {title}", "", f"Files: {s.get('n_files', 0)}.", ""]
        if not s.get("n_files"):
            L += [f"{NM}: no file in this split.", ""]
            continue
        for group, label in (("by_tier", "expected tier"), ("by_defect", "defect")):
            L += [f"### By {label} (files expected to be accepted)", "",
                  f"| {label} | files | " + " | ".join(KIND_LABEL[k] for k in KINDS) + " |",
                  "|---|---|" + "---|" * len(KINDS)]
            for k, v in s[group].items():
                L.append(f"| {_esc(k)} | {v['files']} | " + " | ".join(v[kind]["text"] for kind in KINDS) + " |")
            if not s[group]:
                L.append(f"| {NM} | 0 | " + " | ".join([NM] * len(KINDS)) + " |")
            L += ["", f"*{NM} (n = 0)*: no file in that group has a check of that kind (for example no injected "
                  "repairable defect, or a file that was refused before its mapping was scored).", ""]
        r = s["refusals"]
        L += ["### Refusals", "", "| measure | value |", "|---|---|",
              f"| Correct refusal (refused, for the keyed reason) | {r['correct_refusal']['text']} |",
              f"| Refused for any reason | {r['refused_for_any_reason']['text']} |",
              f"| False acceptance (accepted a file that should be refused) | {r['false_acceptance']['text']} |",
              f"| False refusal (refused a file that should be accepted) | {r['false_refusal']['text']} |",
              f"| Errors (the system failed, not a refusal) | {r['errors']['text']} |", ""]
        if s["refused_files"]:
            L += ["Files refused, and why:", "", "| file | expected | rule | reason |", "|---|---|---|---|"]
            L += [f"| {_esc(x['file'])} | {x['expected']} | {_esc(x['rule'])} | {_esc((x['detail'] or '')[:220])} |"
                  for x in s["refused_files"]]
            L.append("")
        if s["error_files"]:
            L += ["Errors:", "", "| file | error |", "|---|---|"]
            L += [f"| {_esc(x['file'])} | {_esc((x['error'] or '')[:220])} |" for x in s["error_files"]]
            L.append("")
        L += ["### Forecast error on each site's own held-out days (MAE in W, day-block bootstrap 95 % interval)", "",
              "Read with care: *model* is the site's own performance model driven by the MEASURED irradiance and "
              "temperature of each held-out row (the expectation the VALIDATED rule tests), and *PVWatts* likewise; "
              "the persistence and climatology baselines use only measured power from before the row. A day-ahead "
              "forecast from forecast weather is a different quantity, and its error is not measured here (no "
              "archived forecasts exist for these sites). Large records were averaged to 15-min blocks before "
              "training, so *persistence (step)* is a 15-min-ahead baseline on them.", ""]
        if not s["forecast"]:
            L += [f"{NM}: no accepted file in this split produced held-out comparisons.", ""]
        else:
            L += ["| file | tier | state | held-out days | paired rows | model | PVWatts | persistence (step) | "
                  "persistence (day) | hour-of-day climatology | interval coverage |", "|---" * 11 + "|"]
            for x in s["forecast"]:
                def cell(c):
                    d = x.get(c)
                    if not d:
                        return f"{NM} (no {c.replace('_', ' ')} at {x['tier']})" if c in ("expected_w", "pvwatts") \
                            else NM
                    return f"{_fmt(d['mae_w'])} {_ci(d['ci'])}"
                cov = x.get("coverage")
                covt = (f"{cov['coverage']:.1%} of {cov['n_rows']} rows (nominal {cov['nominal']:.0%})" if cov
                        else NM)
                L.append(f"| {_esc(x['file'])} | {x['tier']} | {x['state']} | {x['n_days']} | {x['n_rows']} | "
                         f"{cell('expected_w')} | {cell('pvwatts')} | {cell('persistence_step')} | "
                         f"{cell('persistence_day')} | {cell('climatology_hour')} | {covt} |")
            L.append("")
        if s["failing_checks"]:
            L += ["### Every failing check", "", "| file | kind | item | expected | got |", "|---|---|---|---|---|"]
            L += [f"| {_esc(x['file'])} | {x['kind']} | {_esc(x['item'])} | {_esc(str(x['expected'])[:120])} | "
                  f"{_esc(str(x['got'])[:160])} |" for x in s["failing_checks"]]
            L.append("")
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------- docs (generated, never hand-written)
STATIC_REFUSALS = (
    ("Legacy Excel .xls", "the xlrd reader is not installed; the file is refused with that reason (save as .xlsx or .csv)",
     "src/ingestion/sheets.py check_readable"),
    ("Corrupt or truncated .xlsx / .parquet, binary bytes in a .csv, a file with no delimiter or fewer than two lines",
     "refused with the specific reason; nothing is guessed from a damaged file", "src/ingestion/sheets.py check_readable"),
    ("No parseable timestamp column", "no time axis: nothing can be aligned, cleaned or forecast",
     "src/ingestion/graph.py REFUSALS"),
    ("No power or energy column (or energy with no Wh/kWh unit in its name)",
     "nothing to model; a bare energy number could be Wh or kWh and a 1000x error is never guessed",
     "src/ingestion/graph.py power_from_energy"),
    ("Two unit scales in one column that no repair can separate", "the values cannot be put on one scale",
     "src/ingestion/graph.py REFUSALS, src/cleaning/repair.py"),
    ("No daylight rows / too few rows to train", "no signal to fit", "src/ingestion/graph.py REFUSALS"),
)


def docs_section(summ: dict) -> str:
    """The "Handles diverse solar plant datasets, with documented limits" section: the tier table from
    src.ingestion.tiers, the refusals, and the suite's numbers from summary.json."""
    import sys
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    from src.ingestion import tiers as T
    L = ["## Handles diverse solar plant datasets, with documented limits", "",
         "<!-- generated by scripts/conformance/report.py from artifacts/conformance/summary.json; do not edit -->", "",
         "The claim is limited to what the conformance suite below measured, per group and with n: it is NOT a "
         "claim that every file works. The limits are listed at the end of this section. "
         "An uploaded file is classified by what it MEASURES, and only the outputs its tier supports are produced. "
         "A refused output is never computed and never shown as a number; the Data page's \"Why this tier / why "
         "refused\" panel gives the reason.", "",
         "| tier | measures | " + " | ".join(T.OUTPUT_LABEL[o] for o in T.OUTPUTS) + " |",
         "|---|---|" + "---|" * len(T.OUTPUTS)]
    for tier in T.TIERS:
        cells = []
        for o in T.OUTPUTS:
            low, lacks = T.NEEDS[o]
            cells.append("yes" if T.TIERS.index(low) <= T.TIERS.index(tier) else f"refused: needs {low}")
        L.append(f"| {tier} | {T.LABEL[tier]} | " + " | ".join(cells) + " |")
    L += ["", "Why each output is refused below its tier:", ""]
    L += [f"* **{T.OUTPUT_LABEL[o]}**: needs {T.NEEDS[o][1]}." for o in T.OUTPUTS if T.NEEDS[o][1]]
    L += ["", "A supported output can still be *not available* for one record (for example too few clean "
          "calibration rows for an interval): the reason names the test that failed.", "",
          "**Site coordinates and the weather service.** T3 and every forecast that needs weather send the site's "
          "latitude and longitude to Open-Meteo. By default nothing is sent for a site until a person has seen what "
          "would be sent, to whom and why, and allowed it for that site. The switch is on the Data page (ask / always "
          "/ never). See `docs/PRIVACY.md`.", "",
          f"### Conformance suite results (run {summ['generated_at']}, {summ['n_files']} files)", "",
          "Full tables, every failing check and every refused file: `artifacts/conformance/RESULTS.md`.", ""]
    for split, title in splits():
        s = summ["splits"].get(split) or {}
        L += [f"**{title}** ({s.get('n_files', 0)} files)", ""]
        if not s.get("n_files"):
            L += [f"{NM}: no file in this split.", ""]
            continue
        tot = {k: [0, 0] for k in KINDS}
        for v in s["by_tier"].values():
            for k in KINDS:
                tot[k][0] += v[k]["ok"]
                tot[k][1] += v[k]["n"]
        L += ["| measure | value (n) |", "|---|---|"]
        L += [f"| {KIND_LABEL[k]} | {_rate(*tot[k])['text']} |" for k in KINDS]
        r = s["refusals"]
        L += [f"| Correct refusal | {r['correct_refusal']['text']} |",
              f"| False acceptance | {r['false_acceptance']['text']} |",
              f"| False refusal | {r['false_refusal']['text']} |", f"| Errors | {r['errors']['text']} |", ""]
    L += ["### LIMITATIONS: what is still refused or fails", "",
          "| file type or defect | what happens | where |", "|---|---|---|"]
    L += [f"| {_esc(a)} | {_esc(b)} | `{c}` |" for a, b, c in STATIC_REFUSALS]
    seen = set()
    for split, _ in splits():
        s = summ["splits"].get(split) or {}
        for x in s.get("failing_checks", []):
            if x["kind"] == "outcome":
                continue
            key = (x["file"], x["kind"], x["item"])
            if key in seen:
                continue
            seen.add(key)
            L.append(f"| {_esc(x['file'])} ({split}): {x['kind']} `{_esc(x['item'])}` | expected "
                     f"{_esc(str(x['expected'])[:80])}, got {_esc(str(x['got'])[:100])} | conformance suite |")
        for x in s.get("refused_files", []):
            if x["expected"] == "accept":
                L.append(f"| {_esc(x['file'])} ({split}): refused although it should be accepted | "
                         f"{_esc(x['rule'])}: {_esc((x['detail'] or '')[:160])} | conformance suite |")
        for x in s.get("error_files", []):
            L.append(f"| {_esc(x['file'])} ({split}): system error | {_esc((x['error'] or '')[:160])} | "
                     "conformance suite |")
    fails = open_failures()
    if fails:
        L += ["", "Causes of the open failures (from `artifacts/conformance/open_failures.json`; the full table is in "
              "`artifacts/conformance/RESULTS.md`):", ""]
        L += [f"* **{x['file']}** ({x['split']}), {_esc(x['check'])}: {_esc(x['cause'])}" for x in fails]
    return "\n".join(L) + "\n"


BEGIN, END = "<!-- any-dataset:begin -->", "<!-- any-dataset:end -->"


def write_docs(summ: dict) -> None:
    root = Path(__file__).resolve().parents[2]
    sec = docs_section(summ)
    (root / "docs" / "ANY_DATASET.md").write_text(sec.replace("## Handles", "# Handles", 1), encoding="utf-8")
    readme = root / "README.md"
    text = readme.read_text(encoding="utf-8")
    block = f"{BEGIN}\n{sec}{END}"
    if BEGIN in text and END in text:
        text = text[: text.index(BEGIN)] + block + text[text.index(END) + len(END):]
    else:
        anchor = "## Validity domain"
        text = text.replace(anchor, block + "\n\n" + anchor, 1) if anchor in text else text + "\n" + block + "\n"
    readme.write_text(text, encoding="utf-8")


def first_contact_md(root: Path) -> str:
    """The held-out files' FIRST scored run (artifacts/conformance/held_out_first_contact.json), beside the final one."""
    p = root / "held_out_first_contact.json"
    if not p.exists():
        return ""
    d = json.loads(p.read_text(encoding="utf-8"))
    L = [f"## Earlier held-out set (1423, 1239, 4): first scored run ({d['source_run']})", "",
         "The first run that scored the EARLIER held-out systems, frozen before any later change. pvdaq_1239 was then "
         "retired to development (its refusal, a power column named 'metered', was fixed: fix f), and 1423 and 4, "
         "whose results have been seen, are reported apart from the fresh held-out set. Changes made after this run, "
         "each driven by a DEVELOPMENT file:", ""] + [f"* {_esc(c)}" for c in d.get("changes_after", [])] + [
         "", "| file | outcome | tier | checks passed | failing checks |", "|---|---|---|---|---|"]
    for f in d["files"]:
        fail = "; ".join(f"{x['kind']} {x['item']}: expected {str(x['expected'])[:60]}, got {str(x['got'])[:80]}"
                         for x in f["failing"]) or "none"
        L.append(f"| {_esc(f['file'])} | {f['outcome']} | {f['tier'] or NM} | {f['checks_passed']}/{f['checks']} | "
                 f"{_esc(fail)} |")
    L += ["", "pvdaq_4's key was corrected after this run (it said T0; the file's own header has poa_irradiance__313): "
          "its failing tier checks here are a key error, not a system error. See the note in "
          "scripts/conformance/run_suite.py REAL_KEYS.", ""]
    return "\n".join(L) + "\n"


def open_failures() -> list:
    p = Path(__file__).resolve().parents[2] / "artifacts" / "conformance" / "open_failures.json"
    return json.loads(p.read_text(encoding="utf-8"))["failures"] if p.exists() else []


def open_failures_md(root: Path) -> str:
    """Causes of the open failures (open_failures.json) and the generated-key audit (held_out_key_audit.json)."""
    L = []
    fails = open_failures()
    if fails:
        meta = json.loads((root / "open_failures.json").read_text(encoding="utf-8"))
        L += ["## Open failures and their causes", "", f"{_esc(meta['written'])}. {_esc(meta['how'])}.", "",
              "| file | group | failing check | cause | evidence |", "|---|---|---|---|---|"]
        L += [f"| {x['file']} | {x['split']} | {_esc(x['check'])} | {_esc(x['cause'])} | {_esc(x['evidence'])} |"
              for x in fails]
        L.append("")
    p = root / "held_out_key_audit.json"
    if p.exists():
        a = json.loads(p.read_text(encoding="utf-8"))
        bad = [r for r in a["files"] if not r.get("key_valid", True)]
        L += ["## Audit of the generated held-out keys (after the run)", "",
              f"Source: {_esc(a['source'])} (`scripts/conformance/audit_keys.py`). {len(a['files']) - len(bad)} of "
              f"{len(a['files'])} keys name only columns present in the downloaded file. A key slot whose every "
              "column is absent is a fault of the key; the score above is left as it ran.", "",
              "| file | header columns | keyed tier | slots keyed but not in the file |", "|---|---|---|---|"]
        L += [f"| {r['file']} | {r.get('header_columns', NM)} | {r.get('keyed_tier', NM)} | "
              f"{', '.join(r.get('slots_keyed_but_not_in_file', [])) or 'none'} |" for r in a["files"]]
        L.append("")
    return "\n".join(L) + ("\n" if L else "")


def write_report(body: dict, path: Path, docs: bool = True) -> dict:
    summ = summarise(body)
    path.write_text(markdown(summ, body.get("capacity_rtol", 0.3)) + "\n" + open_failures_md(path.parent) + "\n"
                    + first_contact_md(path.parent), encoding="utf-8")
    (path.parent / "summary.json").write_text(json.dumps(summ, indent=1, default=str), encoding="utf-8")
    if docs:
        write_docs(summ)
    return summ


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2] / "artifacts" / "conformance"
    write_report(json.loads((root / "results.json").read_text(encoding="utf-8")), root / "RESULTS.md")
