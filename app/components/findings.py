"""After registration the chain continues by itself: replay the full record, compute aggregates, find the windows
that need explaining, summarise each through the existing agent and verification layer, and show what it found.

  replay       src.expectation.replay      the site's own performance model over every row of its own record
  aggregates   src.expectation.aggregate   day / week totals with their own conformal intervals (A7)
  windows      src.notable.findings        ranked by the model's own calibration (no LLM)
  summaries    summarize(...)              per window, two parts:
      * the deterministic ledger (no LLM): fixed candidate causes, each a causal sentence verified against the
        window's evidence by ``src.verify.verify.verify_all``; and the closing clause "N % <below|above>
        expectation and the available evidence does not identify why", verified as NO_EXPLANATION against those
        candidates' verdicts in the same ledger. Refused candidates stay visible with their verdicts.
      * the written summary: ``src.answer.answer`` (the same synthesis and claim-type-aware verification as Ask and
        the archive's window summary). The LLM writes sentences; it chooses no number, window, threshold or rule.
  Every summary is cached by window and evidence (``artifacts/sites/<site>/summaries/``): revisiting spends no quota.

No step before the written summary makes an LLM call.
"""
from __future__ import annotations

import hashlib
import json
import time
from typing import Callable, Optional

import pandas as pd

QUESTION = ("How did output at site {site} from {start} to {end} compare with its performance model's expectation, "
            "and what does the recorded evidence say about why? State the size of the difference. Do not state a cause "
            "the evidence does not support; if the evidence does not identify a cause, say so.")
DOC_QUERY = "causes of photovoltaic output differing from the expected output: soiling, shading, outages, clipping, " \
            "inverter faults, module temperature, irradiance sensor error"
# Candidate causes tested on every window (fixed text; the verifier decides, never an LLM).
CAUSES_BELOW = {"soiling": "dust and soiling accumulated on the modules",
                "clipping": "the inverter was clipping at its rated power",
                "shading": "part of the array was shaded",
                "outage": "part of the plant was in an outage",
                "inverter fault": "an inverter fault reduced the output",
                "module heat": "high module temperature reduced the output"}
CAUSES_ABOVE = {"irradiance sensor": "the irradiance sensor read lower than the light the modules received",
                "cloud enhancement": "cloud enhancement raised the light on the modules",
                "cold modules": "low module temperature raised the output"}


def _label(w: dict) -> str:
    s = pd.Timestamp(w["start"])
    return f"{'Week' if w['granularity'] == 'week' else 'Day'} of {s.day} {s:%B %Y}"


def _key(site_id: str, w: dict, ev) -> str:
    sig = json.dumps({"kind": "expectation", "s": site_id, "a": w["start"], "b": w["end"], "g": w["granularity"],
                      "q": [e.raw.get("query") for e in ev], "v": [e.raw.get("value") for e in ev]},
                     sort_keys=True, default=str)
    return hashlib.sha1(sig.encode()).hexdigest()[:16]


def _hypotheses(site_id: str, w: dict, ev) -> dict:
    """Candidate causes and the no-explanation clause, verified together (deterministic: no LLM)."""
    from src.verify.extract_claims import Claim, claim_numbers
    from src.verify.verify import verify_all
    below = w["pct_vs_expected"] < 0
    causes = CAUSES_BELOW if below else CAUSES_ABOVE
    verb = "fell below expectation" if below else "exceeded expectation"
    texts = [(k, f"Output {verb} in this window because {v}.", "MECHANISTIC") for k, v in causes.items()]
    closing = (f"Output was {abs(w['pct_vs_expected']):g} % {'below' if below else 'above'} expectation and the "
               "available evidence does not identify why.")
    texts.append(("no explanation", closing, "NO_EXPLANATION"))
    cited = [e.evidence_id for e in ev]
    claims = [Claim(f"H{i + 1}", t, cited, k, claim_numbers(t)) for i, (_, t, k) in enumerate(texts)]
    vds = verify_all(claims, ev)
    keep = ("verdict", "evidence_id", "method", "detail", "score", "strength")
    ledger = [{"cause": name, "claim": c.text, "type": c.type, **{k: v for k, v in vd.to_dict().items() if k in keep}}
              for (name, _, _), c, vd in zip(texts, claims, vds)]
    supported = [x for x in ledger if x["type"] != "NO_EXPLANATION" and x["verdict"] == "SUPPORTED"]
    clause = ledger[-1]
    return {"ledger": ledger, "explained": bool(supported), "supported_causes": [x["cause"] for x in supported],
            "refused_causes": [x["cause"] for x in ledger[:-1] if x["verdict"] != "SUPPORTED"],
            "no_explanation": clause, "llm_calls": 0}


def summary_path(site_id: str, key: str):
    from src.registry import site_dir
    return site_dir(site_id) / "summaries" / f"{key}.json"


def summarize(site_id: str, w: dict, *, live: bool = True) -> dict:
    """One window: deterministic ledger plus the written summary (cached). ``live`` False: cache-only, nothing sent."""
    from contextlib import nullcontext

    from app.components import expectation_evidence as XE
    ev = XE.evidence(site_id, w["start"], w["end"], w["granularity"])
    if not ev:
        return {"status": "no_data", "reason": "no replayed row in this window"}
    key = _key(site_id, w, ev)
    path = summary_path(site_id, key)
    cached = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if cached and cached.get("answer"):
        cached["from_cache"] = True
        return cached
    out = cached or {"window": {"site_id": site_id, **{k: w[k] for k in ("granularity", "start", "end",
                                                                          "model_version")}}, "key": key}
    from src.evidence import from_chunk
    from src.rag.rerank import search
    n = len(ev)
    ev = ev + [from_chunk(h, n + i + 1) for i, h in enumerate(search(DOC_QUERY))]
    if "hypotheses" not in out:
        out["hypotheses"] = _hypotheses(site_id, w, ev)
    from src.answer import Policy, answer
    from src.llm import cache_only
    q = QUESTION.format(site=site_id, start=w["start"], end=str((pd.Timestamp(w["end"]) - pd.Timedelta(days=1)).date()))
    t0 = time.perf_counter()
    with (nullcontext() if live else cache_only()):
        a = answer(q, ev, Policy()).to_dict()
    ok = a.get("status") in ("answered", "abstained", "partial") and a.get("abstain_code") != "LLM_UNAVAILABLE"
    out.update(from_cache=False, seconds=round(time.perf_counter() - t0, 1))
    if ok:
        out["answer"] = a
    else:
        out["answer"] = None
        out["answer_missing"] = {"status": a.get("status"), "code": a.get("abstain_code"),
                                 "reason": a.get("abstain_reason")}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    return out


# --------------------------------------------------------------------------- the chain after registration
STEPS = ("replay", "aggregates", "windows", "summaries")


def run(site_id: str, *, live: bool = True, progress: Optional[Callable[[str, dict], None]] = None,
        force: bool = False) -> dict:
    """Replay -> aggregates -> notable windows -> summaries. ``progress(step, info)`` is called as each step starts.
    Returns the findings with each window's summary attached."""
    from src import expectation as E
    from src import notable as N
    say = progress or (lambda s, i: None)
    timings = {}
    t = time.perf_counter()
    say("replay", {})
    rep = E.replay(site_id, force=force)
    timings["replay"] = time.perf_counter() - t
    t = time.perf_counter()
    say("aggregates", {"rows": len(rep)})
    for g in ("day", "week"):
        E.aggregate(site_id, g, rep=rep)
    timings["aggregates"] = time.perf_counter() - t
    t = time.perf_counter()
    say("windows", {})
    f = N.findings(site_id, force=force)
    timings["windows"] = time.perf_counter() - t
    sums = []
    for i, w in enumerate(f["windows"]):
        t = time.perf_counter()
        say("summaries", {"i": i + 1, "n": len(f["windows"]), "window": _label(w)})
        sums.append(summarize(site_id, w, live=live))
        timings[f"summary {i + 1}"] = time.perf_counter() - t
    return {**f, "summaries": sums, "timings_s": {k: round(v, 1) for k, v in timings.items()}}


def cached(site_id: str) -> Optional[dict]:
    """The findings and summaries already on disk (no computation that is not cached, no LLM call), or None."""
    from src import expectation as E
    from src.registry import site_dir
    p = site_dir(site_id) / E.REPLAY_DIR / f"notable_paired_{str(E.model_version(site_id)).replace('+', '_')}.json"
    if not p.exists():
        return None
    f = json.loads(p.read_text(encoding="utf-8"))
    if not any((site_dir(site_id) / "summaries").glob("*.json")):
        return {**f, "summaries": [None] * len(f["windows"])}
    sums = []
    from app.components import expectation_evidence as XE
    for w in f["windows"]:
        ev = XE.evidence(site_id, w["start"], w["end"], w["granularity"])
        sp = summary_path(site_id, _key(site_id, w, ev))
        sums.append(json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else None)
    return {**f, "summaries": sums}


# --------------------------------------------------------------------------- the landing surface
def _badge(snt: dict) -> str:
    from app.components import ui
    ids = snt.get("evidence_ids") or []
    if snt.get("type") == "NO_EXPLANATION":
        return ui.provenance_md(None)
    return ui.provenance_md("data" if any(i.startswith("Q") for i in ids) else "doc" if ids else None)


def _verdict_badge(v: str) -> str:
    return {"SUPPORTED": ":green-badge[SUPPORTED]", "UNSUPPORTED": ":orange-badge[UNSUPPORTED]",
            "CONTRADICTED": ":red-badge[CONTRADICTED]"}.get(v, f":gray-badge[{v}]")


def _window_lines(w: dict, s: Optional[dict]) -> tuple[str, list[str]]:
    """(headline, body lines) for one window on the landing surface."""
    from src.verify.extract_claims import is_causal_attribution
    side = "below" if w["pct_vs_expected"] < 0 else "above"
    head = f"**{_label(w)}** — {abs(w['pct_vs_expected']):g} % {side} expectation"
    if not s:
        return head, ["Not yet summarised."]
    h = s.get("hypotheses") or {}
    a = s.get("answer") or {}
    causal = [x for x in a.get("final_sentences", []) if x.get("verdict") == "SUPPORTED"
              and is_causal_attribution(x["text"])]
    lines = []
    if causal or h.get("explained"):
        for x in causal:
            lines.append(f"{x['text']} {_badge(x)}")
        for c in h.get("supported_causes", []):
            claim = next(y["claim"] for y in h["ledger"] if y["cause"] == c)
            lines.append(f"{claim} {_verdict_badge('SUPPORTED')}")
    else:
        ne = h.get("no_explanation") or {}
        lines.append(f"The evidence does not identify why. {_verdict_badge(ne.get('verdict', '?'))}")
        refused = h.get("refused_causes", [])
        if refused:
            names = ", ".join(refused[:-1]) + (" and " if len(refused) > 1 else "") + refused[-1]
            lines.append(f"{names[0].upper() + names[1:]} explanations were refused as unsupported.")
    if s.get("answer") is None and s.get("answer_missing"):
        m = s["answer_missing"]
        lines.append(f"Written summary not generated: {m.get('code') or m.get('status')}.")
    return head, lines


def window_detail(site_id: str, w: dict, s: Optional[dict]) -> None:
    """The window, its evidence and its claim ledger (written summary + candidate causes)."""
    import streamlit as st

    from app.components import ui
    crit = pd.DataFrame([{"criterion": c["name"], "met": "yes" if c["met"] else "no", "detail": c["detail"]}
                         for c in w["criteria"]])
    ui.data_table(crit, wide=["detail"])
    st.markdown(f"Expected {w['expected_wh']:,.0f} Wh · measured {w['actual_wh']:,.0f} Wh · {w['rows']:,} rows "
                f"({w['holdout_rows']:,} on hold-out days) · model version {w['model_version']}"
                + (f" · period interval {w['interval_wh'][0]:,.0f}–{w['interval_wh'][1]:,.0f} Wh"
                   if w.get("interval_wh") else ""))
    if not s:
        return
    a = s.get("answer")
    if a:
        st.markdown("**Written summary** (every sentence verified; badge = its evidence)"
                    + (" · stored, no quota spent" if s.get("from_cache") else ""))
        for snt in a.get("final_sentences", []):
            st.markdown(f"{_badge(snt)} {snt['text']}  `{', '.join(snt.get('evidence_ids', []))}`")
        ledger = [v for att in a.get("attempts", []) for v in att.get("verdicts", [])]
        if ledger:
            st.markdown("**Claim ledger: written summary**")
            ui.data_table(pd.DataFrame([{"claim": v["claim"], "type": v["type"], "verdict": v["verdict"],
                                         "evidence": v.get("evidence_id"), "method": v.get("method"),
                                         "reason": v.get("detail")} for v in ledger]), wide=["claim", "reason"])
    h = s.get("hypotheses") or {}
    if h.get("ledger"):
        st.markdown("**Claim ledger: candidate causes** (fixed sentences, verified without an LLM)")
        ui.data_table(pd.DataFrame([{"claim": x["claim"], "type": x["type"], "verdict": x["verdict"],
                                     "evidence": x.get("evidence_id"), "method": x.get("method"),
                                     "reason": x.get("detail")} for x in h["ledger"]]), wide=["claim", "reason"])
    ev = (a or {}).get("evidence") or []
    if ev:
        st.markdown("**Evidence**")
        for e in ev:
            st.markdown(f"{ui.provenance_md(e.get('type'))} `{e['evidence_id']}` {e.get('content', '')[:600]}")


def landing(site_id: str, f: dict) -> None:
    """Findings first: one line per notable window and region; each opens its window, evidence and ledger."""
    import streamlit as st
    r = f["replay"]
    st.markdown(f"#### {site_id} · {r['days']:,} days replayed · {r['rows']:,} expectations, each beside its measured "
                f"value")
    sums = f.get("summaries") or [None] * len(f["windows"])
    if not f["windows"]:
        st.markdown("No window is outside the model's own calibration: no day or week needs explaining.")
    for w, s in zip(f["windows"], sums):
        head, lines = _window_lines(w, s)
        st.markdown(head + "  \n" + "  \n".join(lines))
        with st.expander(f"{_label(w)}: the window, its evidence and its claim ledger"):
            window_detail(site_id, w, s)
    reg = f.get("regions") or {}
    if reg.get("available"):
        for x in reg["regions"]:
            what = ("no valid interval" if x["kind"] == "median below the requirement"
                    else "no valid interval for some observed states")
            ess = x["ess_median"] if x["kind"] == "median below the requirement" else x["ess_min"]
            st.markdown(f"**{x['irradiance']} at {x['module_temp']}** — {what}  \n"
                        f"Effective calibration sample {ess:g}, needs {x['needs']:g} ({x['n']:,} measured states).")
    elif reg.get("reason"):
        st.markdown(f"Regions without a valid interval: not defined for this site ({reg['reason']}).")


def full_archive(site_id: str) -> None:
    """The replay with the hour / day / week switch."""
    import streamlit as st

    from app.components import ui
    from src import expectation as E
    g = st.segmented_control("Granularity", ["hour", "day", "week"], default="day", required=True,
                             key=f"xagg_{site_id}", label_visibility="collapsed")
    a = E.aggregate(site_id, g)
    rows = a["rows"]
    if g == "hour":
        show = rows.tail(500)
        ui.data_table(pd.DataFrame({"hour (site time)": show["local"].dt.strftime("%Y-%m-%d %H:%M"),
                                    "expected (Wh)": show["predicted_w"], "measured (Wh)": show["actual_w"],
                                    "difference (%)": show["pct_vs_expected"], "rows": show["rows"],
                                    "below interval": show["below"], "model version": show["model_version"]}),
                      formats={"expected (Wh)": lambda v: f"{v:,.1f}", "measured (Wh)": lambda v: f"{v:,.1f}",
                               "difference (%)": lambda v: f"{v:+.1f}"}, max_height=420)
        return
    for v, b in a["by_version"].items():
        if b["a7"]:
            ui.notice(b["a7"]["reason"], "refused", "refused", f"A7_NO_VALID_INTERVAL ({g}, model version {v})")
    ui.data_table(pd.DataFrame({
        g: rows["period"].dt.strftime("%Y-%m-%d"), "model version": rows["model_version"],
        "expected (Wh)": rows["predicted_wh"], "measured (Wh)": rows["actual_wh"],
        "difference (%)": rows["pct_vs_expected"],
        "90 % interval (Wh)": ["—" if pd.isna(lo) else f"{lo:,.0f} – {hi:,.0f}"
                               for lo, hi in zip(rows["interval_low_wh"], rows["interval_high_wh"])],
        "rows below model interval": rows["below"], "hold-out rows": rows["holdout"]}),
        formats={"expected (Wh)": lambda v: f"{v:,.0f}", "measured (Wh)": lambda v: f"{v:,.0f}",
                 "difference (%)": lambda v: f"{v:+.1f}"}, max_height=420)
    ui.note("Energy is summed over the rows the model was run over (trainable rows: daylight, in its validity domain, "
            "measured power present), so a total is not the plant's whole-day yield. In-sample rows are included and "
            "marked; the interval criteria are explained under each finding.")
