"""Dev-period preparation (pre-registration sections 2, 3, 5, 7; order of work steps 3-5). Never reads test rows.

1. Selection (1-SE rule) per model; the selected model's out-of-fold predictions on the existing inner folds
   (determinism check against Part A's fold MAEs).
2. CP: out-of-fold smart persistence and climatology, one w per horizon.
3. The dev calibration surface: for each inner fold, the other folds' residuals calibrate and that fold is
   evaluated (split conformal as deployed, and every context-aware candidate).
4. Track E tuning: mean |PICP_h - 0.90| over hour cells (n >= 100), ties to the smaller mean width.
5. Writes artifacts/prediction_v2/selection.json (the lock) and the calibration data the final run uses.

    python scripts/prediction_v2/dev_prepare.py
"""
from __future__ import annotations

import json

from common import (ALPHA, CSI_EDGES, HOURS, MIN_CELL, OUT, ROOT, SEASON, SEED, assert_not_touching_test,
                    one_se_select, save_json, se)

import numpy as np
import pandas as pd

from src.clean import load_clean
from src.conformal_context import ContextConformal, context_frame, ess_threshold, weighted_halfwidths
from src.config import CFG
from src.evaluate import gt_regime_label
from src.features import (build_conditional_matrix, build_forecast_matrix, evaluation_context, forecast_context)
from src.models import CSI_NAME, conformal_quantiles, grid_search_cv, model_registry
from src.schema import IRRADIANCE
from src.solar import solar_features
from src.splits import cv_folds, holdout_days

KNN_K = (50, 100, 200, 400, 800)
RBF_H = (0.25, 0.5, 1.0, 2.0)
T = CFG.TIME_COL


def part_a(name: str) -> dict:
    return json.loads((ROOT / "artifacts" / "results" / f"{name}.json").read_text(encoding="utf-8"))


def parse_params(task: str, horizon: int, family: str, params: dict) -> dict:
    """Part A stores params as strings; map each back to the registry grid value it names."""
    grid = model_registry(task, horizon)[family][1]
    out = {}
    for k, s in params.items():
        out[k] = next(v for v in grid[k] if str(v) == s)
    return out


def oof(task: str, horizon: int, family: str, params: dict, X, y, folds):
    factory = model_registry(task, horizon)[family][0]
    p, maes, pred, _, _ = grid_search_cv(factory, {k: [v] for k, v in params.items()}, X, y, folds)
    return maes, pred


def strata(times, csi_real, pred, pred_edges) -> pd.DataFrame:
    t = pd.DatetimeIndex(pd.to_datetime(np.asarray(times)))
    csi = np.asarray(csi_real, float)
    return pd.DataFrame({
        "hour": t.hour, "season": [SEASON[m] for m in t.month],
        "csi_bin": np.where(csi < CSI_EDGES[0], "overcast", np.where(csi < CSI_EDGES[1], "partly cloudy", "clear")),
        "pred_decile": np.clip(np.searchsorted(pred_edges, np.asarray(pred, float), side="right"), 0, 9) + 1})


def table(cov: np.ndarray, width: np.ndarray, st: pd.DataFrame, col: str, levels, n_cal: dict | None = None) -> list:
    rows = []
    for lv in levels:
        m = (st[col] == lv).to_numpy()
        n = int(m.sum())
        r = {col: lv, "n_eval": n, "n_cal": (n_cal or {}).get(lv)}
        if n >= MIN_CELL:
            w = width[m]
            r.update(picp=float(cov[m].mean()), mean_width=float(np.mean(w)) if np.isfinite(w).all() else None,
                     n_infinite=int((~np.isfinite(w)).sum()), status="scored")
        else:
            r.update(picp=None, mean_width=None, status=f"insufficient (n = {n})")
        rows.append(r)
    return rows


def hour_objective(cov, width, st) -> tuple[float, float]:
    devs = [abs(cov[(st["hour"] == h).to_numpy()].mean() - (1 - ALPHA)) for h in HOURS
            if (st["hour"] == h).sum() >= MIN_CELL]
    return float(np.mean(devs)), float(np.mean(width))


def prepare(key: str, task: str, horizon: int, X, y, ctx, df, folds, families: dict, existing: str) -> dict:
    sel = one_se_select({f: v["fold_mae"] for f, v in families.items()})
    fam = sel["selected"]
    params = families[fam]["params"]
    maes, pred = oof(task, horizon, fam, params, X, y, folds)
    det = float(np.max(np.abs(np.asarray(maes) - np.asarray(families[fam]["fold_mae"]))))
    valid = ~np.isnan(pred)
    times = ctx[T].to_numpy()
    gt_origin = ctx[IRRADIANCE].to_numpy(float)                   # Mondrian regime as deployed (origin Gt for Task 2)
    if task == "conditional":
        csi_q = solar_features(times, gt=gt_origin)["clearsky_index"].to_numpy()
        csi_real = csi_q
    else:
        csi_q = X["csi_lag0"].to_numpy(float)                       # known at the origin
        gt_map = df.set_index(T)[IRRADIANCE]
        gt_target = gt_map.reindex(pd.DatetimeIndex(times)).to_numpy(float)
        csi_real = solar_features(times, gt=np.nan_to_num(gt_target, nan=0.0))["clearsky_index"].to_numpy()
    y_ = y.to_numpy(float)
    res = np.abs(y_ - pred)
    pred_edges = np.quantile(pred[valid], np.linspace(0.1, 0.9, 9))
    st = strata(times, csi_real, pred, pred_edges)
    ctxf = context_frame(times, csi_q, pred)

    # fold id per row (validated rows only)
    fold_of = np.full(len(y_), -1)
    for k, (_, va) in enumerate(folds):
        fold_of[va] = k
    rows = np.flatnonzero(valid)

    # split conformal, calibrated per fold on the other folds' residuals
    hw_split = np.full(len(y_), np.nan)
    for k in range(len(folds)):
        q_rows = rows[fold_of[rows] == k]
        c_rows = rows[fold_of[rows] != k]
        if not len(q_rows):
            continue
        qs = conformal_quantiles(y_[c_rows], pred[c_rows], gt_origin[c_rows], ALPHA)
        hw_split[q_rows] = [qs.get(r, qs["global"]) for r in gt_regime_label(gt_origin[q_rows])]
    v = rows
    cov_split = res[v] <= hw_split[v]
    st_v = st.iloc[v].reset_index(drop=True)

    # context-aware candidates on the same surface
    cc = ContextConformal("knn", 1, 1.0).fit(ctxf.iloc[v], res[v])
    Z = cc.transform(ctxf)
    cands = {}
    for scheme, grid in (("knn", KNN_K), ("rbf", RBF_H)):
        for p in grid:
            hw = np.full(len(y_), np.nan)
            ess = np.full(len(y_), np.nan)
            for k in range(len(folds)):
                q_rows = rows[fold_of[rows] == k]
                c_rows = rows[fold_of[rows] != k]
                if len(q_rows):
                    hw[q_rows], ess[q_rows] = weighted_halfwidths(Z[q_rows], Z[c_rows], res[c_rows], scheme, p, ALPHA)
            cov = res[v] <= hw[v]
            obj, width = hour_objective(cov, hw[v], st_v)
            cands[f"{scheme}:{p}"] = {"scheme": scheme, "param": p, "objective": obj, "mean_width": width,
                                      "marginal_picp": float(cov.mean()), "n_infinite": int(np.isinf(hw[v]).sum()),
                                      "ess_below_threshold": int((ess[v] < ess_threshold(ALPHA)).sum()),
                                      "_hw": hw, "_ess": ess}
            print(f"  {key} {scheme} {p}: objective {obj:.4f} marginal {cov.mean():.3f} width {width:.2f}")

    def best_of(keys):
        b = min(cands[k]["objective"] for k in keys)
        tied = [k for k in keys if cands[k]["objective"] <= b + 0.001]
        return min(tied, key=lambda k: cands[k]["mean_width"])

    cand = best_of(list(cands))
    rbf = best_of([k for k in cands if k.startswith("rbf")])
    obj_split, width_split = hour_objective(cov_split, hw_split[v], st_v)
    hw_c, ess_rbf = cands[cand]["_hw"], cands[rbf]["_ess"]
    cov_c = res[v] <= hw_c[v]
    n_cal_hour = st_v["hour"].value_counts().to_dict()
    surface = {
        "split": {"hour": table(cov_split, hw_split[v], st_v, "hour", HOURS, n_cal_hour),
                  "gt_regime": table(cov_split, hw_split[v], pd.DataFrame({"gt_regime": gt_regime_label(gt_origin[v])}),
                                     "gt_regime", sorted(set(gt_regime_label(gt_origin[v])))),
                  "marginal_picp": float(cov_split.mean()), "objective": obj_split, "mean_width": width_split},
        "candidate": {"hour": table(cov_c, hw_c[v], st_v, "hour", HOURS, n_cal_hour),
                      "gt_regime": table(cov_c, hw_c[v], pd.DataFrame({"gt_regime": gt_regime_label(gt_origin[v])}),
                                         "gt_regime", sorted(set(gt_regime_label(gt_origin[v])))),
                      "marginal_picp": float(cov_c.mean())},
    }
    # calibration data for the final run (all validated dev rows) and the OOF frame
    pd.DataFrame({"row": X.index[v], "time": pd.DatetimeIndex(times)[v], "csi_real": np.asarray(csi_real)[v],
                  "y": y_[v], "pred": pred[v], "res": res[v], "gt_origin": gt_origin[v],
                  **{c: ctxf[c].to_numpy()[v] for c in ctxf.columns}}).to_parquet(OUT / f"calibration_{key}.parquet")
    return {
        "task": "PV performance model (Task 1)" if task == "conditional" else f"PV power forecast (Task 2), h = {horizon} min",
        "selection": {**sel, "candidates": {f: {"params": {k: str(x) for k, x in v["params"].items()},
                                                 "fold_mae": v["fold_mae"]} for f, v in families.items()},
                      "existing_best": existing, "params": {k: str(x) for k, x in params.items()}},
        "determinism_check": {"max_abs_diff_w": det, "reproduced": det <= 1e-6, "fold_mae_reproduced": maes},
        "n_dev": int(len(y_)), "n_validated": int(valid.sum()),
        "pred_decile_edges": pred_edges.tolist(),
        "conformal_split_dev": {"objective": obj_split, "marginal_picp": float(cov_split.mean())},
        "track_e": {"candidates": {k: {kk: vv for kk, vv in c.items() if not kk.startswith("_")} for k, c in cands.items()},
                    "selected_candidate": cand, "a7_rbf_bandwidth": cands[rbf]["param"],
                    "dev_ess_below_threshold_rbf": int((ess_rbf[v] < ess_threshold(ALPHA)).sum())},
        "dev_calibration_surface": surface,
        "_oof": pred, "_folds": folds, "_valid": valid,
    }


def families_from(name: str, task: str, horizon: int, names: tuple[str, ...]) -> dict:
    d = part_a(name)
    runs = {r["name"]: r for r in d["runs"]}
    return {f: {"params": parse_params(task, horizon, f, runs[f]["best_params"]),
                "fold_mae": runs[f]["result"]["fold_scores"]} for f in names}


def main() -> None:
    df = load_clean()
    dev_idx, test_idx = holdout_days(df)
    td = json.loads((OUT / "track_d.json").read_text(encoding="utf-8"))
    perf_set = "env_time_physics" if td["decision"]["block_stays"] else "env_time"
    out = {"preregistration": "artifacts/prediction_v2/preregistration.md (commit a960286)",
           "track_d_block_stays": td["decision"]["block_stays"], "performance_feature_set": perf_set,
           "alpha": ALPHA, "seed": SEED, "models": {}}

    # ---------------- Task 1
    X, y, _ = build_conditional_matrix(df, perf_set)
    dev = X.index.intersection(dev_idx)
    assert_not_touching_test(dev, test_idx)
    ctx = evaluation_context(df).loc[dev]
    folds = cv_folds("conditional", ctx)
    if perf_set == "env_time":
        fams = families_from("conditional_env_time", "conditional", 0, ("ridge", "random_forest", "gradient_boosting"))
    else:  # block kept: selection re-run on the augmented set, same grids and folds
        fams = {}
        for f in ("ridge", "random_forest", "gradient_boosting"):
            factory, grid = model_registry("conditional")[f]
            p, maes, _, _, _ = grid_search_cv(factory, grid, X.loc[dev], y.loc[dev], folds)
            fams[f] = {"params": p, "fold_mae": maes}
    print("Task 1")
    out["models"]["performance"] = prepare("performance", "conditional", 0, X.loc[dev], y.loc[dev], ctx, df, folds,
                                           fams, "gradient_boosting")

    # ---------------- Task 2
    for h in CFG.FORECAST_HORIZONS:
        X, y, _ = build_forecast_matrix(df, h, "lags_solar")
        dev = X.index.intersection(dev_idx)
        assert_not_touching_test(dev, test_idx)
        ctx = forecast_context(df, h).loc[dev]
        folds = cv_folds("forecast", ctx)
        existing = part_a(f"forecast_h{h}_solar")["selected_model"]
        names = tuple(dict.fromkeys(("ridge", "random_forest", "gradient_boosting", existing)))
        fams = families_from(f"forecast_h{h}_solar", "forecast", h, names)
        print(f"Task 2, h = {h}")
        m = prepare(f"forecast_h{h}", "forecast", h, X.loc[dev], y.loc[dev], ctx, df, folds, fams, existing)

        # CP: out-of-fold smart persistence and climatology; one w per horizon
        diag = part_a(f"forecast_h{h}_solar")["baseline_diagnostics"]
        q = parse_params("forecast", h, CSI_NAME, diag[CSI_NAME]["best_params"])
        yd = y.loc[dev].to_numpy(float)
        _, sp = oof("forecast", h, CSI_NAME, q, X.loc[dev], y.loc[dev], folds)
        _, cl = oof("forecast", h, "climatology", {}, X.loc[dev], y.loc[dev], folds)
        _, pe = oof("forecast", h, "persistence", {}, X.loc[dev], y.loc[dev], folds)
        ok = ~np.isnan(sp) & ~np.isnan(cl)
        grid = np.round(np.arange(0, 1.0001, 0.01), 2)
        maes = [float(np.abs(w * sp[ok] + (1 - w) * cl[ok] - yd[ok]).mean()) for w in grid]
        w = float(grid[int(np.argmin(maes))])                     # argmin returns the first minimum: smaller w on ties
        cp = w * sp + (1 - w) * cl
        model_oof = m["_oof"]
        okm = ok & ~np.isnan(model_oof)

        def mae(p):
            return float(np.abs(p[okm] - yd[okm]).mean())

        m["cp"] = {"w": w, "smart_persistence_quantile": str(q.get("quantile")), "fit_rows": int(ok.sum()),
                   "fit": "out-of-fold dev predictions of the expanding-window folds, grid 0..1 step 0.01",
                   "cv_mae": {"model": mae(model_oof), "persistence": mae(pe), "smart_persistence": mae(sp),
                              "climatology": mae(cl), "cp": mae(cp)},
                   "known_bias": "w fitted on the same dev OOF rows, so CV skill vs CP is conservative"}
        m["cp"]["cv_skill"] = {k: 1 - m["cp"]["cv_mae"]["model"] / v for k, v in m["cp"]["cv_mae"].items()
                               if k != "model"}
        out["models"][f"forecast_h{h}"] = m

    for m in out["models"].values():
        for k in ("_oof", "_folds", "_valid"):
            m.pop(k, None)
    save_json(out, "selection.json")
    for k, m in out["models"].items():
        print(k, m["selection"]["selected"], "| det", m["determinism_check"]["reproduced"],
              "| E candidate", m["track_e"]["selected_candidate"], "| A7 h", m["track_e"]["a7_rbf_bandwidth"],
              "| cp", m.get("cp", {}).get("w"))


if __name__ == "__main__":
    main()
