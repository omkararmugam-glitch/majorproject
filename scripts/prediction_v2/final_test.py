"""THE single test run of the prediction-v2 pass (pre-registration section 9, step 6).

Real mode refuses to run if artifacts/prediction_v2/FINAL_TEST_TOUCHED.json exists or if the lock
(selection.json), the deviations log, this script or src/ have uncommitted changes. It writes the sentinel
(commit hash, timestamp) BEFORE reading any test row, then produces every test number of this pass:
Task 1 and Task 2 test MAE and skill (four references), Track C coverage strata, Track E acceptance, Track F
claim scoring.

``--dry-run`` exercises every code path on a pseudo-split of the DEV days (test rows are never read, no
sentinel is written, outputs go to dry_run_*.json). It exists so that the real run is not spent on a bug.

    python scripts/prediction_v2/final_test.py --dry-run
    python scripts/prediction_v2/final_test.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime

from common import (ALPHA, CSI_EDGES, HOURS, MIN_CELL, OUT, P_RATED, ROOT, SENTINEL, assert_not_touching_test,
                    load_json, save_json)

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.clean import load_clean
from src.config import CFG
from src.conformal_context import ContextConformal, context_frame, ess_threshold
from src.contracts import FeatureVector, OODReason, PredictionMode, PredictionResult
from src.evaluate import gt_regime_label
from src.evidence import from_prediction
from src.features import build_conditional_matrix, build_forecast_matrix, evaluation_context, forecast_context
from src.models import CSI_NAME, conformal_quantiles, model_registry
from src.schema import AMBIENT_TEMP, IRRADIANCE, MODULE_TEMP, WIND_SPEED
from src.solar import solar_features
from src.splits import holdout_days
from src.verify.extract_claims import Claim, claim_numbers
from src.verify.interval import VERIFIED, A7, IntervalInfo, verify_claim_interval
from src.verify.verify import verify_claim

from dev_prepare import parse_params, strata, table

T = CFG.TIME_COL
NOMINAL = 1 - ALPHA


def guard(dry: bool) -> dict:
    if dry:
        return {"mode": "dry-run (dev pseudo-split; no test row read)"}
    if SENTINEL.exists():
        sys.exit(f"REFUSED: the test period was already touched ({SENTINEL.read_text(encoding='utf-8')})")
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "artifacts/prediction_v2/selection.json",
                            "artifacts/prediction_v2/deviations.md", "scripts/prediction_v2", "src"],
                           cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if dirty:
        sys.exit(f"REFUSED: commit the lock, deviations, scripts and src first:\n{dirty}")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    stamp = {"touched_at": datetime.now().astimezone().isoformat(timespec="seconds"), "commit": commit,
             "script": "scripts/prediction_v2/final_test.py", "mode": "real (test days read once)"}
    SENTINEL.write_text(json.dumps(stamp, indent=2), encoding="utf-8")        # written before any test row is read
    return stamp


def split(df: pd.DataFrame, dry: bool):
    dev_idx, test_idx = holdout_days(df)
    if not dry:
        return dev_idx, test_idx
    sub = df.loc[dev_idx]
    d2, t2 = holdout_days(sub, seed=CFG.RANDOM_SEED + 1)                     # pseudo-test = some dev days
    assert_not_touching_test(t2, test_idx)
    return d2, t2


def fit_predict(task, horizon, family, params, Xd, yd, Xt):
    est = clone(model_registry(task, horizon)[family][0]()).set_params(**params)
    return np.asarray(est.fit(Xd, yd).predict(Xt), float)


def interval_eval(key: str, sel_m: dict, times, gt_origin, csi_q, csi_real, y, pred) -> dict:
    cal = pd.read_parquet(OUT / f"calibration_{key}.parquet")
    qs = conformal_quantiles(cal["y"].to_numpy(), cal["pred"].to_numpy(), cal["gt_origin"].to_numpy(), ALPHA)
    hw_split = np.array([qs.get(r, qs["global"]) for r in gt_regime_label(gt_origin)])
    te = sel_m["track_e"]
    scheme, param = te["candidates"][te["selected_candidate"]]["scheme"], te["candidates"][te["selected_candidate"]]["param"]
    cc = ContextConformal(scheme, param, te["a7_rbf_bandwidth"], ALPHA).fit(cal, cal["res"].to_numpy())
    ctx = context_frame(times, csi_q, pred)
    hw_ca, ess = cc.halfwidth(ctx), cc.ess(ctx)
    res = np.abs(y - pred)
    edges = np.asarray(sel_m["pred_decile_edges"])
    st = strata(times, csi_real, pred, edges)
    st_cal = strata(cal["time"].to_numpy(), cal["csi_real"].to_numpy(), cal["pred"].to_numpy(), edges)
    out = {"split_half_width_by_regime": qs, "candidate": te["selected_candidate"]}
    levels = {"hour": HOURS, "csi_bin": ("overcast", "partly cloudy", "clear"),
              "season": ("winter", "pre-monsoon", "monsoon", "post-monsoon"), "pred_decile": tuple(range(1, 11))}
    for name, hw in (("split", hw_split), ("context_aware", hw_ca)):
        cov = res <= hw
        out[name] = {"marginal_picp": float(cov.mean()),
                     "mean_width": float(np.mean(hw)) if np.isfinite(hw).all() else None,
                     "n_infinite": int((~np.isfinite(hw)).sum()),
                     **{col: table(cov, hw, st, col, lv, st_cal[col].value_counts().to_dict())
                        for col, lv in levels.items()}}
    scored = [r["hour"] for r in out["split"]["hour"] if r["status"] == "scored"]

    def worst(name):
        hr = {r["hour"]: r for r in out[name]["hour"]}
        return max((abs(hr[h]["picp"] - NOMINAL), h) for h in scored)

    ws, wc = worst("split"), worst("context_aware")
    accept = wc[0] < ws[0] and out["context_aware"]["marginal_picp"] >= NOMINAL - 0.02
    out["acceptance"] = {"hours_scored": scored, "worst_hour_split": {"hour": ws[1], "abs_dev": ws[0]},
                         "worst_hour_context_aware": {"hour": wc[1], "abs_dev": wc[0]},
                         "marginal_context_aware": out["context_aware"]["marginal_picp"], "marginal_floor": NOMINAL - 0.02,
                         "context_aware_stays": bool(accept)}
    out["ess"] = {"rbf_bandwidth": te["a7_rbf_bandwidth"], "threshold": ess_threshold(ALPHA),
                  "n_below": int((ess < ess_threshold(ALPHA)).sum()), "median": float(np.median(ess)),
                  "min": float(np.min(ess))}
    in_force = hw_ca if accept else hw_split
    return {"report": out, "hw_in_force": in_force, "hw_split": hw_split, "ess": ess,
            "scheme_in_force": te["selected_candidate"] if accept else "split", "per_hour": {
                n: [(r["hour"], r["picp"], r["n_eval"], r["status"]) for r in out[n]["hour"]]
                for n in ("split", "context_aware")}}


CLAIMS = (("world_true", "world", True), ("world_false_10", "world", False), ("world_false_25", "world", False),
          ("world_point", "world", None), ("restate_true", "restatement", True), ("restate_false", "restatement", False))


def claim_scoring(key: str, task: str, horizon: int, y, pred, ie: dict, inputs: pd.DataFrame, times) -> dict:
    """Section 8 synthetic claim set, scored by both verifiers. Zero LLM calls."""
    counts = {c: {"n": 0, "old_accept": 0, "new_accept": 0, "new_a7": 0} for c, _, _ in CLAIMS}
    mode = PredictionMode.CONDITIONAL if task == "conditional" else PredictionMode.FORECAST
    for i in range(len(y)):
        p, hw = round(float(pred[i]), 1), float(ie["hw_in_force"][i])
        shown = hw if np.isfinite(hw) else float(ie["hw_split"][i])
        r = PredictionResult(predicted_pmax=p, mode=mode, horizon_minutes=horizon,
                             inputs=FeatureVector(float(inputs[IRRADIANCE].iloc[i]),
                                                  float(inputs[MODULE_TEMP].iloc[i]),
                                                  float(inputs[AMBIENT_TEMP].iloc[i]),
                                                  float(inputs[WIND_SPEED].iloc[i]), pd.Timestamp(times[i])),
                             model_name=key, model_version="v2", in_domain=True, ood_reasons=[OODReason.NONE],
                             expected_mae=None, prediction_interval=(p - shown, p + shown))
        ev = from_prediction(r, 1, {"tool": "prediction", "args": {}})
        sign = 1 if i % 2 == 0 else -1
        values = {"world_true": round(float(y[i]), 1), "world_false_10": round(float(y[i]) + sign * 0.10 * P_RATED, 2),
                  "world_false_25": round(float(y[i]) + sign * 0.25 * P_RATED, 2), "world_point": p,
                  "restate_true": p, "restate_false": round(p + sign * 0.10 * P_RATED, 1)}
        info = IntervalInfo(point=float(pred[i]), half_width=hw, scheme=ie["scheme_in_force"], ess=float(ie["ess"][i]))
        for name, kind, _ in CLAIMS:
            text = (f"The module will produce {values[name]} W at the target time." if kind == "world"
                    else f"The model predicts {values[name]} W.")
            c = Claim(f"{name}-{i}", text, ["M1"], "NUMERICAL", claim_numbers(text))
            old = verify_claim(c, [ev]).verdict == "SUPPORTED"
            nv = verify_claim_interval(c, [ev], info)
            k = counts[name]
            k["n"] += 1
            k["old_accept"] += int(old)
            k["new_accept"] += int(nv.verdict in (VERIFIED, "SUPPORTED"))
            k["new_a7"] += int(nv.verdict == A7)
    for k in counts.values():
        n = k["n"] or 1
        k.update(old_rate=k["old_accept"] / n, new_rate=k["new_accept"] / n, a7_rate=k["new_a7"] / n)
    return counts


def figure(per_model: dict, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(per_model), figsize=(4.2 * len(per_model), 3.6), sharey=True)
    for ax, (title, ph) in zip(np.atleast_1d(axes), per_model.items()):
        ax.axhline(NOMINAL, color="0.35", lw=1, ls="--", label="nominal 90 %")
        for name, style in (("split", dict(color="#4C78A8", marker="o")), ("context_aware", dict(color="#F58518", marker="s"))):
            hs = [h for h, p, n, s in ph[name] if s == "scored"]
            ax.plot(hs, [p for h, p, n, s in ph[name] if s == "scored"], lw=1.5, ms=4,
                    label="split (Mondrian by Gt)" if name == "split" else "context-aware", **style)
        for h, p, n, s in ph["split"]:
            ax.annotate(f"{n}", (h, 0.62), ha="center", fontsize=6, color="0.4")
            if s != "scored":
                ax.annotate("×", (h, 0.66), ha="center", fontsize=9, color="#B03A2E")
        ax.set_title(title, fontsize=9)
        ax.set_xticks(list(HOURS))
        ax.set_xlabel("hour (local standard time)")
        ax.set_ylim(0.6, 1.02)
    np.atleast_1d(axes)[0].set_ylabel("PICP (test)")
    np.atleast_1d(axes)[0].legend(fontsize=6, loc="upper right")
    fig.suptitle("Conditional coverage by hour; n = test points per hour; × = fewer than 100, not scored", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def main(dry: bool) -> None:
    stamp = guard(dry)
    sel = load_json("selection.json")
    df = load_clean()
    dev_idx, test_idx = split(df, dry)
    phys = json.loads((ROOT / "artifacts/results/physics_validation.json").read_text(encoding="utf-8"))
    out = {"sentinel": stamp, "selection_lock": "artifacts/prediction_v2/selection.json", "tasks": {}}
    per_hour = {}

    # ---------------- Task 1: PV performance model
    m = sel["models"]["performance"]
    X, y, _ = build_conditional_matrix(df, sel["performance_feature_set"])
    dev, test = X.index.intersection(dev_idx), X.index.intersection(test_idx)
    fam = m["selection"]["selected"]
    params = parse_params("conditional", 0, fam, {k: v for k, v in m["selection"]["params"].items()})
    pred = fit_predict("conditional", 0, fam, params, X.loc[dev], y.loc[dev], X.loc[test])
    yt = y.loc[test].to_numpy(float)
    ctx = evaluation_context(df).loc[test]
    times = ctx[T].to_numpy()
    gt = ctx[IRRADIANCE].to_numpy(float)
    csi = solar_features(times, gt=gt)["clearsky_index"].to_numpy()
    ie = interval_eval("performance", m, times, gt, csi, csi, yt, pred)
    per_hour["PV performance model"] = ie["per_hour"]
    out["tasks"]["performance"] = {
        "task": "PV performance model (Task 1)", "model": fam, "feature_set": sel["performance_feature_set"],
        "n_test": int(len(test)), "test_mae": float(np.abs(pred - yt).mean()),
        "reference_physics_chain_test_mae": phys["base"]["test"]["result"]["mae"] if not dry else None,
        "reference_note": "PVWatts/pvlib chain with Faiman cell temperature, same held-out days (Part A, not recomputed)",
        "coverage": ie["report"],
        "claims": claim_scoring("performance", "conditional", 0, yt, pred, ie, df.loc[test], times)}

    # ---------------- Task 2: PV power forecast
    for h in CFG.FORECAST_HORIZONS:
        key = f"forecast_h{h}"
        m = sel["models"][key]
        X, y, _ = build_forecast_matrix(df, h, "lags_solar")
        dev, test = X.index.intersection(dev_idx), X.index.intersection(test_idx)
        fam = m["selection"]["selected"]
        params = parse_params("forecast", h, fam, m["selection"]["params"])
        Xd, yd, Xt = X.loc[dev], y.loc[dev], X.loc[test]
        yt = y.loc[test].to_numpy(float)
        pred = fit_predict("forecast", h, fam, params, Xd, yd, Xt)
        part = json.loads((ROOT / f"artifacts/results/forecast_h{h}_solar.json").read_text(encoding="utf-8"))
        q = parse_params("forecast", h, CSI_NAME, part["baseline_diagnostics"][CSI_NAME]["best_params"])
        sp = fit_predict("forecast", h, CSI_NAME, q, Xd, yd, Xt)
        cl = fit_predict("forecast", h, "climatology", {}, Xd, yd, Xt)
        pe = fit_predict("forecast", h, "persistence", {}, Xd, yd, Xt)
        w = m["cp"]["w"]
        cp = w * sp + (1 - w) * cl
        mae = {k: float(np.abs(v - yt).mean()) for k, v in
               {"model": pred, "persistence": pe, "smart_persistence": sp, "climatology": cl, "cp": cp}.items()}
        ctx = forecast_context(df, h).loc[test]
        times = ctx[T].to_numpy()
        gt_o = ctx[IRRADIANCE].to_numpy(float)
        gt_target = df.set_index(T)[IRRADIANCE].reindex(pd.DatetimeIndex(times)).to_numpy(float)
        csi_real = solar_features(times, gt=np.nan_to_num(gt_target, nan=0.0))["clearsky_index"].to_numpy()
        ie = interval_eval(key, m, times, gt_o, Xt["csi_lag0"].to_numpy(float), csi_real, yt, pred)
        per_hour[f"PV power forecast, h = {h} min"] = ie["per_hour"]
        out["tasks"][key] = {
            "task": f"PV power forecast (Task 2), h = {h} min", "model": fam, "feature_set": "lags_solar",
            "n_test": int(len(test)), "test_mae": mae, "cp_w": w,
            "test_skill": {k: 1 - mae["model"] / v for k, v in mae.items() if k != "model"},
            "coverage": ie["report"],
            "claims": claim_scoring(key, "forecast", h, yt, pred, ie, df.loc[test], times)}

    # pooled claim scoring and the default rule
    pooled = {}
    for t in out["tasks"].values():
        for c, k in t["claims"].items():
            p = pooled.setdefault(c, {"n": 0, "old_accept": 0, "new_accept": 0, "new_a7": 0})
            for f in p:
                p[f] += k[f]
    for p in pooled.values():
        p.update(old_rate=p["old_accept"] / p["n"], new_rate=p["new_accept"] / p["n"], a7_rate=p["new_a7"] / p["n"])
    out["claims_pooled"] = pooled
    out["interval_verifier_default_for_world_claims"] = pooled["world_true"]["new_accept"] >= pooled["world_true"]["old_accept"]
    name = "dry_run_final_test.json" if dry else "final_test.json"
    save_json(out, name)
    figure(per_hour, OUT / ("dry_run_coverage_by_hour.png" if dry else "coverage_by_hour.png"))
    for k, t in out["tasks"].items():
        a = t["coverage"]["acceptance"]
        print(k, t["model"], "MAE", t["test_mae"], "| CA stays", a["context_aware_stays"],
              "| worst split", a["worst_hour_split"], "| worst CA", a["worst_hour_context_aware"])
    print("pooled claims", json.dumps(pooled, indent=1))


if __name__ == "__main__":
    main("--dry-run" in sys.argv)
