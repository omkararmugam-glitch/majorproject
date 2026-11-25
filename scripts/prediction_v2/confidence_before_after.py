"""Pre-registration section 8: confidence decomposition before and after replacing ``prediction_reliability``.

Read-only over the saved Phase 7 dev traces (artifacts/evaluation/traces/dev/full) that contain MODEL evidence.
No LLM call, nothing re-run: the stored components are reused and only ``prediction_reliability`` is recomputed
from the stored model evidence (src.interval_runtime + the dev calibration surface). The score is re-weighted with
CFG.CONFIDENCE_WEIGHTS over the components that apply, exactly as src.confidence does.

    python scripts/prediction_v2/confidence_before_after.py
"""
from __future__ import annotations

import json
from types import SimpleNamespace

from common import ROOT, save_json

import pandas as pd

from src.config import CFG
from src.confidence import bucket
from src.interval_runtime import annotate

TRACES = ROOT / "artifacts" / "evaluation" / "traces" / "dev" / "full"


def score(components: dict) -> float:
    w = dict(CFG.CONFIDENCE_WEIGHTS)
    used = {k: w[k] for k, c in components.items() if c.get("applies") and k in w}
    tot = sum(used.values())
    return round(sum(components[k]["value"] * wk for k, wk in used.items()) / tot, 4) if tot else 0.0


def main() -> None:
    rows = []
    for f in sorted(TRACES.glob("*.json")):
        t = json.loads(f.read_text(encoding="utf-8"))
        a = t["result"]["graph"]["answer"]
        model = [e for e in a["evidence"] if e["type"] == "model"]
        conf = a.get("confidence") or {}
        if not model or "components" not in conf:
            continue
        raw = model[0]["raw"]
        inputs = raw.get("inputs") or {}
        name = model[0]["source_ref"].split(" v")[0]
        ts = inputs.get("timestamp")
        res = SimpleNamespace(predicted_pmax=raw.get("predicted_pmax"), model_name=name,
                              prediction_interval=tuple(raw["prediction_interval"]) if raw.get("prediction_interval") else None,
                              inputs=SimpleNamespace(gt=inputs.get("irradiance"), timestamp=pd.Timestamp(ts) if ts else None))
        iv = annotate(res) if res.predicted_pmax is not None else None
        before = conf["components"]
        after = json.loads(json.dumps(before))
        old = before.get("prediction_reliability", {})
        if iv is not None and iv["coverage_cell"].get("picp") is not None:
            cell = iv["coverage_cell"]
            after["prediction_reliability"] = {"value": round(cell["picp"], 4), "applies": True,
                                               "detail": f"{cell['by']} {cell['cell']} (n = {cell['n']})"}
        elif iv is not None:
            after["prediction_reliability"] = {"value": None, "applies": False, "detail": "cell under-populated"}
        rows.append({"qid": t["qid"], "status": a["status"], "abstain_code": a.get("abstain_code"),
                     "timestamp_given": bool(ts), "model": name,
                     "cell": None if iv is None else f"{iv['coverage_cell']['by']} {iv['coverage_cell']['cell']}",
                     "prediction_reliability_old": old.get("value"),
                     "prediction_reliability_new": after["prediction_reliability"].get("value"),
                     "score_stored": conf["score"], "score_before_recomputed": score(before), "score_after": score(after),
                     "bucket_before": bucket(score(before)), "bucket_after": bucket(score(after)),
                     "components_before": {k: v.get("value") for k, v in before.items()},
                     "components_after": {k: v.get("value") for k, v in after.items()}})
    df = pd.DataFrame(rows)
    out = {"source": "artifacts/evaluation/traces/dev/full (Phase 7 dev, read-only)", "n_traces_with_model_evidence": len(df),
           "recomputation_check_max_abs_diff": float((df["score_stored"] - df["score_before_recomputed"]).abs().max())
           if len(df) else None,
           "mean_score_before": float(df["score_before_recomputed"].mean()) if len(df) else None,
           "mean_score_after": float(df["score_after"].mean()) if len(df) else None,
           "bucket_changes": int((df["bucket_before"] != df["bucket_after"]).sum()) if len(df) else 0,
           "rows": rows}
    save_json(out, "confidence_before_after.json")
    print(df[["qid", "status", "timestamp_given", "cell", "prediction_reliability_old", "prediction_reliability_new",
              "score_before_recomputed", "score_after", "bucket_before", "bucket_after"]].to_string(index=False))
    print({k: v for k, v in out.items() if k != "rows"})


if __name__ == "__main__":
    main()
