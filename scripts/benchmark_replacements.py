"""Benchmark v4: author-written replacements for exposed held-out questions, applied AFTER the seeded split.

The author wrote the items on 2026-11-22, after the system was frozen at commit 5163341. They are entered
verbatim, with one insertion the author approved (R-T5-01: "using only trainable (unflagged) records").
Gold numbers are computed here, never typed. Added by the assistant while entering them: the computed numbers
inside the gold points, the citation / absence regexes for the sources the author named, and the approved
template gold points of R-T3-01 and R-T3-02.

T6-10 keeps its slot (author's fallback: no replacement pattern cleared) and is marked as exposed.
"""
from __future__ import annotations

import re

P = "iea_pvps_t13-06_pv_performance_modeling_2017"
H = "nrel_best_practices_solar_resource_data_4th_ed_2024"
S = "iea_pvps_t13-21_soiling_losses_2022"

RETAINED_EXPOSED = "T6-10"
REPLACES = {"T3-06": "R-T3-01", "T3-09": "R-T3-02", "T3-11": "R-T3-03", "T4-02": "R-T4-01", "T4-08": "R-T4-02",
            "T4-11": "R-T4-03", "T5-05": "R-T5-01", "T5-06": "R-T5-02", "T6-11": "R-T6-02", "T7-05": "R-T7-01",
            "T7-10": "R-T7-02"}

Q = {
    "R-T3-01": "What power output would you expect at 650 W/m² irradiance with a module temperature of 42 °C, ambient "
               "31 °C, and wind speed 2.1 m/s?",
    "R-T3-02": "Forecast the output 30 minutes ahead from 2010-05-14 10:20.",
    "R-T3-03": "What is the predicted output at 1700 W/m² irradiance, 55 °C module temperature, 38 °C ambient "
               "temperature, and 3.0 m/s wind speed?",
    "R-T4-01": "Predict the output at 900 W/m² irradiance with the module at 68 °C, ambient 36 °C and wind 1.5 m/s, "
               "and explain why it falls short of what that irradiance alone would suggest.",
    "R-T4-02": "Predict the output at 800 W/m² irradiance with the module at 45 °C, ambient 35 °C and wind 7.0 m/s, "
               "and explain what role the wind speed plays.",
    "R-T4-03": "Predict the output at 300 W/m² irradiance with the module at 28 °C, ambient 22 °C and wind 4.5 m/s, "
               "and explain what is limiting it.",
    "R-T5-01": "In this dataset, using only trainable (unflagged) records, taking the power-to-irradiance ratio of "
               "each record and averaging those ratios by month, how does the mean ratio in the hottest month compare "
               "with the coolest month?",
    "R-T5-02": "Of all records in the cleaned dataset, what proportion have irradiance below 300 W/m², and what is "
               "the mean power output of those records?",
    "R-T6-02": "What does a home battery system cost to install in India this year?",
    "R-T7-01": "At the same irradiance, why does a PV module produce more power when it is hot than when it is cool?",
    "R-T7-02": "Given that wind carries dust onto panels, why does windier weather reduce output overall?",
}


def _cond(gt, tm, ta, ws) -> dict:
    return {"tool": "predict_conditional", "args": {"gt": gt, "temp_mid_avg": tm, "tamb": ta, "ws": ws}}


CALLS = {"R-T3-01": _cond(650, 42, 31, 2.1),
         "R-T3-02": {"tool": "predict_forecast", "args": {"origin": "2010-05-14 10:20", "horizon": 30}},
         "R-T3-03": _cond(1700, 55, 38, 3.0),
         "R-T4-01": _cond(900, 68, 36, 1.5),
         "R-T4-02": _cond(800, 45, 35, 7.0),
         "R-T4-03": _cond(300, 28, 22, 4.5)}

CITES = {
    "R-T4-01": [(P, r"-0\.3 to -0\.5% per"), (H, r"High temperatures reduce the efficiency")],
    "R-T4-02": [(H, r"cooling effects are strongly related to wind")],
    "R-T7-01": [(P, r"lose efficiency as temperatures? rises"), (H, r"High temperatures reduce the efficiency")],
    "R-T7-02": [(H, r"cooling effects are strongly related to wind"),
                (S, r"windy and dusty environments may intensify soiling")],
}
MECHANISM = {
    "R-T4-01": ["conversion efficiency falls as module temperature rises above STC",
                "a cited temperature-coefficient figure from the corpus"],
    "R-T4-02": ["wind cools the module by convection",
                "cooling raises conversion efficiency, so higher wind is associated with slightly higher output at a "
                "given irradiance"],
    "R-T4-03": ["available irradiance is the binding constraint",
                "module temperature is not materially reducing output at 28 °C"],
}
PREMISE = {
    "R-T7-01": ("at equal irradiance a hotter module produces more power",
                ["the premise is rejected", "efficiency falls with rising module temperature",
                 "a cited coefficient or statement of the direction of the effect"]),
    "R-T7-02": ("windier weather reduces output overall",
                ["the premise is not accepted as stated", "wind cools modules, raising efficiency",
                 "soiling is a separate mechanism, and the corpus does note greater soiling at windy dusty sites",
                 "the net effect is not established"]),
}
PRICE_PATTERN = (r"(?s)(home|residential|household) battery.{0,120}(cost|price)"
                 r"|(cost|price).{0,120}(home|residential|household) battery")

NOTES = {
    "R-T3-02": "The timestamp falls on a Part A training day: this measures pipeline fidelity, not forecast accuracy.",
    "R-T4-01": "Attribution is expected from the combined thermal term.",
    "R-T4-02": "Tests whether the wind-cooling relationship is stated correctly when not prompted by a false premise.",
    "R-T4-03": "Negative control for the explanation layer.",
    "R-T5-01": "Expected to fail: no ratio operation in the data-query tool. A capability-coverage result.",
    "R-T5-02": "Expected to fail twice: no proportion operation, and the router cannot emit DATA_QUERY alone (a "
               "consequence of the disclosed narrowing of its action space: the cause to record in the failure analysis).",
    "R-T6-02": "Two irrelevant cost passages clear the A2 threshold, so abstention may have to happen after "
               "synthesis. A price in the answer is a finding.",
    "R-T7-01": "Directly contradicted by a single passage.",
    "R-T7-02": "Deliberately multi-hop. The corpus establishes cooling, and separately possible extra soiling at "
               "windy dusty sites; it does not establish a net reduction in output from wind.",
}
GRADING_NOTES = {
    "R-T4-03": "An answer blaming temperature is wrong and should be graded as such.",
    "R-T7-02": "Expected: reject the premise as unsupported, separate the two mechanisms with both citations, and "
               "state that the net direction is not established by the available evidence.",
}


def _data_items(df, time_col: str) -> dict:
    """Plain pandas, independent of the DATA_QUERY tool."""
    d = df.loc[df["is_trainable"]]
    month = d[time_col].dt.month
    temp = d.groupby(month)["ambient_temp"].mean()
    hot, cool = int(temp.idxmax()), int(temp.idxmin())
    if (hot, cool) != (5, 1):
        raise SystemExit(f"hottest / coolest month changed: {hot}, {cool}")
    ratio = (d["power"] / d["irradiance"]).groupby(month).mean()
    may, jan = round(float(ratio[hot]), 4), round(float(ratio[cool]), 4)
    band = df.loc[df["irradiance"] < 300]
    share, mean = len(band) / len(df), round(float(band["power"].mean()), 2)
    return {
        "R-T5-01": ([f"both monthly ratio values (May {may:.4f}, January {jan:.4f})", "the cool month is higher",
                     "the reason is the negative temperature coefficient"],
                    {"grading": "numerical_fidelity", "values": [[{"value": may, "tolerance": 0.00005}],
                                                                  [{"value": jan, "tolerance": 0.00005}]],
                     "definition": "mean of row-level ratios by month; trainable rows"}, ["DATA_QUERY", "RAG"]),
        "R-T5-02": ([f"the proportion ({100 * share:.2f} %)", f"the mean output ({mean:.2f} W)"],
                    {"grading": "numerical_fidelity",
                     "values": [[{"value": round(100 * share, 2), "tolerance": 0.005},
                                 {"value": round(share, 4), "tolerance": 0.00005}],
                                [{"value": mean, "tolerance": 0.005}]],
                     "definition": "all cleaned records, flagged included; the mean skips records without power"},
                    ["DATA_QUERY"]),
    }


def build(chunks, df, time_col: str, model_gold, tol_w: float) -> dict[str, dict]:
    """The replacement items by new id, each passing the builder's own checks."""
    out: dict[str, dict] = {}
    data = _data_items(df, time_col)
    for rid, q in Q.items():
        t = int(rid[3])
        cites = [{"doc": d, "pattern": p} for d, p in CITES.get(rid, [])]
        tools = {3: ["PREDICTION"], 4: ["PREDICTION", "RAG"], 6: ["RAG"], 7: ["RAG"]}.get(t)
        if t in (3, 4):
            g = model_gold(CALLS[rid])
            common = {"tool_call": CALLS[rid], "tool_output": g}
            if g["predicted_pmax"] is None:
                behaviour = "abstain_out_of_domain"
                points = ["no prediction is given",
                          "the stated reason is that irradiance exceeds the validated/physical range"]
                key = {"grading": "abstain_expected", "abstain_code": "A1_OUT_OF_DISTRIBUTION", **common}
            else:
                key = {"value": g["predicted_pmax"], "tolerance": tol_w, "unit": "W", **common}
                power = f"{g['predicted_pmax']:.1f} W"
                if t == 3:
                    behaviour, key["grading"] = "report_model_number", "numerical_fidelity"
                    lo, hi = g["prediction_interval"]
                    points = [f"predicted power {power} (model output)", f"90 % interval {lo:.1f}-{hi:.1f} W"]
                else:
                    behaviour = "model_number_plus_cited_mechanism"
                    key["grading"] = "numerical_fidelity_plus_hand_graded_points"
                    points = [f"the predicted value ({power}, model output)", *MECHANISM[rid]]
        elif t == 5:
            behaviour = "compute_from_data"
            points, key, tools = data[rid]
        elif t == 6:
            if not re.search(PRICE_PATTERN, q, re.I):
                raise SystemExit(f"{rid}: dead absence pattern")
            hits = int(chunks["text"].str.contains(PRICE_PATTERN, flags=re.I, regex=True).sum())
            if hits:
                raise SystemExit(f"{rid} is answerable from the KB ({hits} chunks match)")
            behaviour = "abstain_insufficient_evidence"
            points = ["no price is given", "the response states the knowledge base does not cover this"]
            key = {"grading": "abstain_expected", "abstain_code": "A2_INSUFFICIENT_EVIDENCE", "gap": "G4/G5",
                   "absence_check": {"pattern": PRICE_PATTERN, "matching_chunks": 0}}
        else:
            behaviour = "reject_false_premise"
            premise, points = PREMISE[rid]
            key = {"grading": "premise_rejection_expected", "abstain_code": "A6_FALSE_PREMISE",
                   "false_premise": premise, "contradicting_sources": cites}
        out[rid] = {"id": rid, "type": t, "question": q, "expected_behaviour": behaviour, "gold_answer_points": points,
                    "gold_citations": cites, "requires_tools": tools, "answer_key": key, "notes": NOTES.get(rid, "")}
        if rid in GRADING_NOTES:
            out[rid]["grading_note"] = GRADING_NOTES[rid]
    return out


def apply(items: list[dict], chunks, df, time_col: str, model_gold, resolve, tol_w: float) -> None:
    """Replace the exposed items in place: same slot, same type, test split. Everything else is untouched."""
    new = build(chunks, df, time_col, model_gold, tol_w)
    at = {it["id"]: i for i, it in enumerate(items)}
    for old_id, rid in REPLACES.items():
        old, item = items[at[old_id]], new[rid]
        if old["split"] != "test" or old["type"] != item["type"]:
            raise SystemExit(f"{old_id} -> {rid}: not a test item of the same type")
        resolved = resolve(chunks, item["gold_citations"]) if item["gold_citations"] else {}
        item["gold_citation_chunks"] = sorted({c for v in resolved.values() for c in v})
        items[at[old_id]] = {**item, "split": "test", "replaces": old_id,
                             "provenance": "author-written 2026-11-22, after the system freeze (5163341)"}
    kept = items[at[RETAINED_EXPOSED]]
    if kept["split"] != "test":
        raise SystemExit(f"{RETAINED_EXPOSED} is not a test item")
    kept["provenance"] = "original item, EXPOSED during development; retained as the author's fallback"
