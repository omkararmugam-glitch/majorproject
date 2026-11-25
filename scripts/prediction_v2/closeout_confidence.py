"""Closeout item 7: the confidence decomposition split by group, with the component labelled.

* untimed / forecast queries: the split interval's own Gt stratum, so the coverage is ~0.90 BY CONSTRUCTION;
* timed what-if queries: the stored tool call is re-run locally on the selected model (inputs come from the
  question; no dataset row and no LLM call), and the component is the MEASURED hour cell of the interval in force.

Read-only over the saved Phase 7 dev traces. Only ``prediction_reliability`` is recomputed; the other stored
components are reused. Nothing from the evaluation period is read.

    python scripts/prediction_v2/closeout_confidence.py
"""
from __future__ import annotations

import json
from types import SimpleNamespace

from common import ROOT, save_json

import pandas as pd

from confidence_before_after import score
from src.confidence import bucket
from src.interval_runtime import annotate

TRACES = ROOT / "artifacts" / "evaluation" / "traces" / "dev" / "full"


def main() -> None:
    from src.predict import predict_conditional
    rows = []
    for f in sorted(TRACES.glob("*.json")):
        t = json.loads(f.read_text(encoding="utf-8"))
        a = t["result"]["graph"]["answer"]
        model = [e for e in a["evidence"] if e["type"] == "model"]
        conf = a.get("confidence") or {}
        if not model or "components" not in conf:
            continue
        raw, call = model[0]["raw"], model[0]["raw"].get("call") or {}
        args = call.get("args") or {}
        timed = call.get("tool") == "predict_conditional" and bool(args.get("timestamp"))
        if timed:
            res = predict_conditional(args["gt"], args.get("temp_mid_avg"), args.get("tamb"), args.get("ws"),
                                      pd.Timestamp(args["timestamp"]))
            note = f"re-run locally on {res.model_name}: {res.predicted_pmax:.1f} W (stored: {raw.get('predicted_pmax')} W)"
        else:
            inputs = raw.get("inputs") or {}
            ts = inputs.get("timestamp")
            res = SimpleNamespace(predicted_pmax=raw.get("predicted_pmax"), model_name=model[0]["source_ref"].split(" v")[0],
                                  prediction_interval=tuple(raw["prediction_interval"]) if raw.get("prediction_interval") else None,
                                  inputs=SimpleNamespace(gt=inputs.get("irradiance"), timestamp=pd.Timestamp(ts) if ts else None))
            note = "stored model evidence (split interval; forecast tool or no timestamp)"
        iv = annotate(res) if res.predicted_pmax is not None else None
        cell = (iv or {}).get("coverage_cell") or {}
        before = conf["components"]
        after = json.loads(json.dumps(before))
        if cell.get("picp") is not None:
            after["prediction_reliability"] = {"value": round(cell["picp"], 4), "applies": True,
                                               "basis": cell.get("basis"), "detail": f"{cell['by']} {cell['cell']}"}
        rows.append({"qid": t["qid"], "group": "timed what-if (measured)" if timed else "untimed or forecast (by construction)",
                     "tool": call.get("tool"), "cell": f"{cell.get('by')} {cell.get('cell')}", "basis": cell.get("basis"),
                     "n_cell": cell.get("n"), "note": note,
                     "prediction_reliability_old": before.get("prediction_reliability", {}).get("value"),
                     "prediction_reliability_new": after["prediction_reliability"].get("value"),
                     "score_before": score(before), "score_after": score(after),
                     "bucket_before": bucket(score(before)), "bucket_after": bucket(score(after))})
    df = pd.DataFrame(rows)
    groups = {g: {"n": int(len(d)), "mean_component_old": float(d["prediction_reliability_old"].mean()),
                  "mean_component_new": float(d["prediction_reliability_new"].mean()),
                  "range_component_new": [float(d["prediction_reliability_new"].min()), float(d["prediction_reliability_new"].max())],
                  "mean_score_before": float(d["score_before"].mean()), "mean_score_after": float(d["score_after"].mean()),
                  "bucket_changes": int((d["bucket_before"] != d["bucket_after"]).sum())}
              for g, d in df.groupby("group")}
    save_json({"source": "artifacts/evaluation/traces/dev/full (read-only); timed tool calls re-run locally, no LLM",
               "groups": groups, "rows": rows}, "closeout_confidence.json")
    print(df[["qid", "group", "cell", "basis", "prediction_reliability_old", "prediction_reliability_new",
              "score_before", "score_after"]].to_string(index=False))
    print(json.dumps(groups, indent=1))


if __name__ == "__main__":
    main()
