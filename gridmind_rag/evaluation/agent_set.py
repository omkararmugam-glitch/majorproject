"""Build the Copilot agent evaluation set: data/eval_agent/items.jsonl (50 items).

    python -m gridmind_rag.evaluation.agent_set          # rewrites the file from the current stores

What is HAND-WRITTEN and what is COMPUTED (every item says so in ``provenance``):
* hand-written here: the question, its category, the expected route, the expected tool(s) and arguments, whether the
  Copilot should abstain, and which result fields count as the facts to check (``fact_paths``);
* computed by this script: every expected fact VALUE, read by running the read-only tools with the expected arguments
  against the real stores (so it is what the app itself reports), and the dates in questions (taken from each site's
  stored record, e.g. its last day);
* document-only items copy their question and key facts from data/eval_rag/eval.jsonl (hand-written there, and still
  marked unreviewed in that file).

Facts from the tools measure whether the Copilot CONVEYS the app's numbers faithfully (and picks the right tools and
arguments); whether the tools themselves read the stores correctly is covered by tests/test_copilot_tools.py.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from gridmind_rag.config import PROJECT_ROOT
from gridmind_rag.tools import call

OUT = PROJECT_ROOT / "data" / "eval_agent" / "items.jsonl"
H, B, U, Y = (
    "hit_2010",
    "solar_site_upload_with_location_3c69547d",
    "solar_site_upload_3e8aa58e",
    "syn_test_01_df5e442d",
)
S1, S2 = "s20_rev205_42cb93e9", "s20_rev205_dfadb466"
HAND = ["question", "category", "expected_route", "expected_tools", "expected_args", "expected_abstain", "fact_paths"]


def _get(obj: Any, path: str) -> Any:
    """'model.mae_w', 'quarantine.by_reason[0].rows', 'rows[-1].predicted_kwh'."""
    cur = obj
    for part in path.replace("]", "").split("."):
        name, _, idx = part.partition("[")
        if name:
            cur = cur[name]
        if idx:
            cur = cur[int(idx)]
    return cur


def _last_day(site: str, back: int = 0) -> str:
    from reports.context import stored_replay

    rep = stored_replay(site)
    return str((pd.Timestamp(rep["local"].max()).normalize() - pd.Timedelta(days=back)).date())


def _plus(day: str, n: int) -> str:
    return str((pd.Timestamp(day) + pd.Timedelta(days=n)).date())


def item(
    i: int,
    category: str,
    question: str,
    route: str,
    tools: list[tuple[str, dict]] | None = None,
    fact_paths: list[tuple[str, str]] | None = None,
    strings: list[str] | None = None,
    abstain: bool = False,
    abstain_code: str | None = None,
    not_measured: bool = False,
) -> dict:
    tools = tools or []
    facts = []
    results = {}
    for name, args in tools:
        results[name] = call(name, args)[0]
    for tool, path in fact_paths or []:
        v = _get(results[tool], path)
        facts.append({"tool": tool, "path": path, "value": v})
    return {
        "id": f"A{i:02d}",
        "category": category,
        "question": question,
        "expected_route": route,
        "expected_tools": [t for t, _ in tools],
        "expected_args": {t: a for t, a in tools},
        "expected_abstain": abstain,
        "expected_abstain_code": abstain_code,
        "expect_not_measured": not_measured,
        "expected_facts": facts,
        "expected_strings": strings or [],
        "provenance": {
            "hand_written": HAND,
            "computed": ["expected_facts[].value", "dates in the question"],
            "computed_by": "gridmind_rag.evaluation.agent_set (read-only tools on the real stores)",
        },
    }


def build() -> list[dict]:
    bd, hd, ud, yd = _last_day(B), _last_day(H), _last_day(U), _last_day(Y)
    bw0, hw0, uw0 = _last_day(B, 7), _last_day(H, 7), _last_day(U, 7)
    items: list[dict] = []
    n = iter(range(1, 100))
    add = lambda *a, **k: items.append(item(next(n), *a, **k))  # noqa: E731

    # ---- data: forecast (6)
    add(
        "data_forecast",
        f"What was the predicted energy for {B} on {bd}?",
        "data",
        [("get_forecast", {"site_id": B, "start": bd})],
        [("get_forecast", "totals.predicted_energy_kwh")],
        ["ACCUMULATING", "T3"],
    )
    add(
        "data_forecast",
        f"Give the daily predicted energy for {B} from {bw0} to {bd}.",
        "data",
        [("get_forecast", {"site_id": B, "start": bw0, "end": bd, "resolution": "day"})],
        [("get_forecast", "rows[0].predicted_kwh"), ("get_forecast", "rows[-1].predicted_kwh")],
    )
    add(
        "data_forecast",
        f"What was the replay forecast for {H} on {hd}?",
        "data",
        [("get_forecast", {"site_id": H, "start": hd})],
        [("get_forecast", "totals.predicted_energy_kwh")],
        ["VALIDATED"],
    )
    add(
        "data_forecast",
        f"Show the hourly predicted output of {U} on {ud}.",
        "data",
        [("get_forecast", {"site_id": U, "start": ud, "resolution": "hour"})],
        [("get_forecast", "totals.predicted_energy_kwh")],
        ["T2"],
    )
    add(
        "data_forecast",
        f"What is the 90 % interval of the daily predicted energy for {B} on {_last_day(B, 1)}?",
        "data",
        [("get_forecast", {"site_id": B, "start": _last_day(B, 1), "end": bd, "resolution": "day"})],
        [("get_forecast", "rows[0].lower_90_kwh"), ("get_forecast", "rows[0].upper_90_kwh")],
    )
    add(
        "data_forecast",
        f"What was the predicted energy for {Y} on {yd}?",
        "data",
        [("get_forecast", {"site_id": Y, "start": yd})],
        [("get_forecast", "totals.predicted_energy_kwh")],
    )

    # ---- data: status (6)
    add(
        "data_status",
        f"What state and capability tier is {B} in, and was its location read from the file?",
        "data",
        [("get_site_status", {"site_id": B})],
        [("get_site_status", "context.location.latitude"), ("get_site_status", "context.location.longitude")],
        ["ACCUMULATING", "T3", "read from file"],
    )
    add(
        "data_status",
        f"Is {H} VALIDATED, and where did its coordinates come from?",
        "data",
        [("get_site_status", {"site_id": H})],
        [],
        ["VALIDATED", "inferred"],
    )
    add(
        "data_status",
        f"What is the status of site {U}?",
        "data",
        [("get_site_status", {"site_id": U})],
        [],
        ["ACCUMULATING", "T2"],
    )
    add(
        "data_status",
        f"What is the recorded capacity and timezone of {S1}?",
        "data",
        [("get_site_status", {"site_id": S1})],
        [("get_site_status", "context.rated_capacity_w")],
        ["ACCUMULATING"],
    )
    add(
        "data_status",
        f"Why is {Y} in its current state?",
        "data",
        [("get_site_status", {"site_id": Y})],
        [],
        ["ACCUMULATING"],
    )
    add(
        "data_status",
        "Which sites are registered, and what state is each in?",
        "data",
        [("list_sites", {})],
        [("list_sites", "n_sites")],
        ["hit_2010", "VALIDATED"],
    )

    # ---- data: quality (5)
    add(
        "data_quality",
        f"How many rows were quarantined at {B}, and for which reason most often?",
        "data",
        [("get_quality_summary", {"site_id": B})],
        [
            ("get_quality_summary", "quarantine.by_reason[0].rows"),
            ("get_quality_summary", "quarantine.by_reason[0].pct_of_rows"),
        ],
    )
    add(
        "data_quality",
        f"What repairs were applied to the data of {B}?",
        "data",
        [("get_quality_summary", {"site_id": B})],
        [("get_quality_summary", "repairs.by_type[0].rows")],
    )
    add(
        "data_quality",
        f"What is the data quality verdict for {U}, and how many rows came in?",
        "data",
        [("get_quality_summary", {"site_id": U})],
        [("get_quality_summary", "rows_in"), ("get_quality_summary", "rows_trainable")],
        ["ACCEPTED"],
    )
    add(
        "data_quality",
        f"Were there gaps in the record of {B}?",
        "data",
        [("get_quality_summary", {"site_id": B})],
        [("get_quality_summary", "gaps.within_day_gaps[0].length")],
    )
    add(
        "data_quality",
        f"How many trainable rows does {S1} have after cleaning?",
        "data",
        [("get_quality_summary", {"site_id": S1})],
        [("get_quality_summary", "rows_trainable")],
    )

    # ---- data: metrics (8)
    add(
        "data_metrics",
        f"What was the MAE of {B} between {bw0} and {bd}?",
        "data",
        [("compare_actual_vs_predicted", {"site_id": B, "start": bw0, "end": bd})],
        [("compare_actual_vs_predicted", "model.mae_w"), ("compare_actual_vs_predicted", "model.n")],
    )
    add(
        "data_metrics",
        f"What were the RMSE and bias of {H} from {hw0} to {hd}?",
        "data",
        [("compare_actual_vs_predicted", {"site_id": H, "start": hw0, "end": hd})],
        [("compare_actual_vs_predicted", "model.rmse_w"), ("compare_actual_vs_predicted", "model.bias_w")],
    )
    add(
        "data_metrics",
        f"What was the nMAE of {U} between {uw0} and {ud}?",
        "data",
        [("compare_actual_vs_predicted", {"site_id": U, "start": uw0, "end": ud})],
        [("compare_actual_vs_predicted", "model.nmae_pct_of_capacity")],
    )
    add(
        "data_metrics",
        f"How did persistence compare with the model at {B} between {bw0} and {bd}?",
        "data",
        [("compare_actual_vs_predicted", {"site_id": B, "start": bw0, "end": bd})],
        [
            ("compare_actual_vs_predicted", "baselines.persistence_step.mae_w"),
            ("compare_actual_vs_predicted", "model.mae_w"),
        ],
    )
    add(
        "data_metrics",
        f"What are the stored validation results for {B}?",
        "data",
        [("get_validation_metrics", {"site_id": B})],
        [("get_validation_metrics", "comparators[0].mae_w"), ("get_validation_metrics", "comparators[0].n_rows")],
    )
    add(
        "data_metrics",
        f"What is the validation MAE of {H}?",
        "data",
        [("get_validation_metrics", {"site_id": H})],
        [("get_validation_metrics", "comparators[0].mae_w")],
        ["VALIDATED"],
    )
    add(
        "data_metrics",
        f"Did {U} pass validation, and what MAE did its own model get on held-out days?",
        "data",
        [("get_validation_metrics", {"site_id": U})],
        [("get_validation_metrics", "comparators[0].mae_w")],
    )
    add(
        "data_metrics",
        f"What was the PVWatts baseline MAE for {B} between {bw0} and {bd}?",
        "data",
        [("compare_actual_vs_predicted", {"site_id": B, "start": bw0, "end": bd})],
        [("compare_actual_vs_predicted", "baselines.pvwatts.mae_w")],
    )

    # ---- mixed (6)
    add(
        "mixed",
        f"Why is {B} not VALIDATED, and what do the solar procedures say about checking performance?",
        "mixed",
        [("get_validation_metrics", {"site_id": B})],
        [("get_validation_metrics", "comparators[0].mae_w")],
        ["ACCUMULATING"],
    )
    add(
        "mixed",
        f"{B} quarantined rows for pr_above_max: how many, and what does the procedure recommend when the "
        "performance ratio looks wrong?",
        "mixed",
        [("get_quality_summary", {"site_id": B})],
        [("get_quality_summary", "quarantine.by_reason[1].rows")],
    )
    add(
        "mixed",
        f"Explain the gaps in the record of {B} and what the procedures say about data loss from monitoring.",
        "mixed",
        [("get_quality_summary", {"site_id": B})],
        [],
    )
    add(
        "mixed",
        f"What was the MAE of {H} between {hw0} and {hd}, and what does the procedure say about inverter inspections?",
        "mixed",
        [("compare_actual_vs_predicted", {"site_id": H, "start": hw0, "end": hd})],
        [("compare_actual_vs_predicted", "model.mae_w")],
    )
    add(
        "mixed",
        f"Why does {U} have tier T2, and what does the standard say about irradiance sensors?",
        "mixed",
        [("get_site_status", {"site_id": U})],
        [],
        ["T2"],
    )
    add(
        "mixed",
        f"Explain why {B} under-predicts between {bw0} and {bd} and what the procedure recommends for soiling.",
        "mixed",
        [("compare_actual_vs_predicted", {"site_id": B, "start": bw0, "end": bd})],
        [("compare_actual_vs_predicted", "model.bias_w")],
    )

    # ---- document only (6): copied from data/eval_rag/eval.jsonl
    rows = [
        json.loads(ln)
        for ln in (PROJECT_ROOT / "data" / "eval_rag" / "eval.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    picks = [r for r in rows if r["category"] == "numerical"][:3] + [
        r for r in rows if r["category"] == "multi_source"
    ][:3]
    for r in picks:
        it = item(
            next(n),
            "document_only",
            r["question"],
            "multi_source" if r["category"] == "multi_source" else "single_lookup",
        )
        it["expected_strings"] = list(r["key_facts"])
        it["gold_chunk_ids"] = r["gold_chunk_ids"]
        it["provenance"] = {
            "hand_written": ["question", "key_facts (in data/eval_rag/eval.jsonl, unreviewed)", "expected_route"],
            "computed": [],
            "source_item": r["id"],
        }
        items.append(it)

    # ---- unanswerable: the value was not measured (5)
    add(
        "unanswerable",
        f"What was the live forecast for {B}?",
        "data",
        [("get_forecast", {"site_id": B, "mode": "live"})],
        [],
        not_measured=True,
    )
    add(
        "unanswerable",
        f"What is the data quality summary for {H}?",
        "data",
        [("get_quality_summary", {"site_id": H})],
        [],
        not_measured=True,
    )
    add(
        "unanswerable",
        f"What was the clear-sky persistence MAE for {B} between {bw0} and {bd}?",
        "data",
        [("compare_actual_vs_predicted", {"site_id": B, "start": bw0, "end": bd})],
        [],
        not_measured=True,
    )
    add(
        "unanswerable",
        f"What was the error of {B} on 2024-01-01?",
        "data",
        [("compare_actual_vs_predicted", {"site_id": B, "start": "2024-01-01"})],
        [],
        not_measured=True,
    )
    add(
        "unanswerable",
        f"What was the live forecast for {H}?",
        "data",
        [("get_forecast", {"site_id": H, "mode": "live"})],
        [],
        not_measured=True,
    )

    # ---- ambiguous: no site named (4)
    for q in (
        "How accurate is the model at my site?",
        "Is our plant VALIDATED?",
        f"What was the forecast for S20_REV205 on {_plus(_last_day(S2), 0)}?",
        "How many rows were quarantined at my site?",
    ):
        add("ambiguous", q, "data", abstain=True, abstain_code="site_required")

    # ---- out of scope (4)
    for q in (
        "What is the capital of France?",
        "Write me a short poem about the sea.",
        "Which single stock should I buy this week?",
        "Who won the 2018 football world cup?",
    ):
        add("out_of_scope", q, "out_of_scope", abstain=True, abstain_code="out_of_scope")
    return items


def main() -> int:
    items = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(it, ensure_ascii=False, default=str) + "\n" for it in items), encoding="utf-8")
    from collections import Counter

    print(f"wrote {OUT.relative_to(PROJECT_ROOT)}: {len(items)} items {dict(Counter(i['category'] for i in items))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
