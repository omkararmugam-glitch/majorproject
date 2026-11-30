"""Re-training never creates a second site: verified on the real Data page (headless, no clicks except the one
"Re-run: Train" the report is about), in a temporary activity store.

1. Upload a file -> the chain registers site S at model version 1.0.0 (site id carries its dataset identity).
2. Archive rows are written for S under 1.0.0, with actuals.            (rows are SYNTHETIC: new sites have no replay
3. Press "Re-run: Train" -> S is UPDATED to 1.0.0+r1. Still one site.    forecasters, so no real rows exist for them)
4. Upload the SAME file in a NEW session -> identity matches -> S is UPDATED to 1.0.0+r2. Still one site.
5. Rows under the newer versions are written for the same issue/target pairs; the 1.0.0 rows are byte-identical.
6. The day aggregate names the version boundaries, pools nothing, and the Sites page draws them.
7. A DIFFERENT dataset (one row dropped) registers a different site.

The probe sites are deleted afterwards. Writes artifacts/build/retrain_same_dataset.json.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["SOLAR_ACTIVITY_DB"] = str(Path(tempfile.mkdtemp()) / "activity.db")
MAIN = str(ROOT / "app" / "main.py")


def short_csv() -> bytes:
    from src.ingest import load_raw
    raw = load_raw()
    return raw[raw["time"] < "2010-02-15"].reset_index(drop=True).to_csv(index=False).encode()


def upload(data: bytes, name: str):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(MAIN, default_timeout=1800).run()
    at.switch_page("app_pages/data.py").run()
    at.file_uploader[0].set_value((name, data, "text/csv")).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def rows(A, sid, version, days, start, pred):
    import pandas as pd
    out = []
    for h in range(days * 24):
        t = start + pd.Timedelta(hours=h)
        if 3 <= t.hour <= 11:
            out.append(A.forecast_row(mode="replay", site_id=sid, issue_time=t - pd.Timedelta(hours=1), target_time=t,
                                      model_name="SYNTHETIC", site_state="ACCUMULATING", weather_tier="1",
                                      predicted_w=pred, model_version=version, notes="SYNTHETIC verification row"))
    return out


def snapshot(A, sid, version) -> str:
    df = A.forecasts(sid, "replay")
    df = df[df["model_version"] == version].sort_values(["issue_time_utc", "target_time_utc"])
    return hashlib.sha256(df.drop(columns=[c for c in ("id",) if c in df]).to_csv(index=False).encode()).hexdigest()


def main() -> int:
    import pandas as pd

    from app.components import activity as A
    from app.components import aggregates as AG
    from src.fitted import load as load_fitted
    from src.registry import list_sites, site_dir, site_metadata
    before_sites = set(list_sites())
    data = short_csv()
    out, made = {}, []
    t0 = time.monotonic()
    try:
        at = upload(data, "retrain_probe.csv")
        sid = at.session_state["site_id"]
        made.append(sid)
        m = site_metadata(sid)
        out["1_first_upload"] = {"site_id": sid, "model_version": m.get("model_version"),
                                 "dataset_identity": m.get("dataset_identity"),
                                 "sites_added": sorted(set(list_sites()) - before_sites)}
        T0 = pd.Timestamp("2010-06-01 00:00", tz="UTC")
        v1 = rows(A, sid, "1.0.0", 12, T0, 150.0)
        A.append_forecasts(v1)
        A.attach_forecast_actuals("replay", sid, {r["target_time_utc"]: 129.0 for r in v1}, "SYNTHETIC")
        h_v1 = snapshot(A, sid, "1.0.0")

        btn = next(b for b in at.button if str(b.label).startswith("Re-run: Train"))
        btn.click().run()
        assert not at.exception, [e.value for e in at.exception]
        m = site_metadata(sid)
        out["3_rerun_train"] = {"button": btn.label, "site_id": at.session_state["site_id"],
                                "model_version": m.get("model_version"),
                                "sites_added": sorted(set(list_sites()) - before_sites)}
        A.append_forecasts(rows(A, sid, m["model_version"], 12, T0 + pd.Timedelta(days=12), 140.0))

        at2 = upload(data, "retrain_probe.csv")
        m = site_metadata(sid)
        out["4_reupload_same_file"] = {"site_id": at2.session_state["site_id"], "model_version": m.get("model_version"),
                                       "sites_added": sorted(set(list_sites()) - before_sites)}
        v3 = rows(A, sid, m["model_version"], 12, T0 + pd.Timedelta(days=24), 135.0)
        A.append_forecasts(v3)
        t = A.forecasts(sid, "replay")
        A.attach_forecast_actuals("replay", sid, {x: 129.0 for x in t["target_time_utc"].map(A.utc_iso)}, "SYNTHETIC")
        out["5_old_rows"] = {"v1_sha256_before": h_v1, "v1_sha256_after": snapshot(A, sid, "1.0.0"),
                             "untouched": h_v1 == snapshot(A, sid, "1.0.0"),
                             "rows_by_version": t.groupby("model_version").size().to_dict()}
        a = AG.aggregate(sid, "replay", "day")
        wk = AG.aggregate(sid, "replay", "week")
        out["6_aggregate"] = {"versions": a["versions"], "boundaries": [(b["from"], b["to"]) for b in a["boundaries"]],
                              "pooled": a["pooled"], "period_mixes_versions":
                                  int(a["rows"].groupby("period")["model_version"].nunique().max()) > 1,
                              "week_boundaries": [(b["from"], b["to"]) for b in wk["boundaries"]]}
        from streamlit.testing.v1 import AppTest
        sites = AppTest.from_file(MAIN, default_timeout=600)
        sites.session_state["site_id"] = sid
        sites.run()
        sites.switch_page("app_pages/sites.py").run()
        sites.session_state[f"agg_{sid}"] = "week"           # the residual chart is the week view
        sites.run()
        from tests.test_site_isolation import page_text
        txt = page_text(sites)
        labels = [(f, to) for f, to in out["6_aggregate"]["week_boundaries"]]
        out["6_chart"] = {"granularity": "week", "boundary_labels_in_chart": {
            f"{f} -> {to}": any(x in txt for x in (f"{f} → {to}", f"{f} \\u2192 {to}", f"{f} \\\\u2192 {to}"))
            for f, to in labels}}
        store = load_fitted(sid)
        d = site_dir(sid)
        out["2_store_and_archive"] = {
            "fitted_history_versions": [h["model_version"] for h in store.history],
            "archived_versions": sorted(p.name for p in (d / "versions").iterdir()),
            "version_history": [(h["what"], h["version"]) for h in site_metadata(sid).get("version_history", [])]}
        made.append(None)
        other = data.decode().splitlines()
        at3 = upload(("\n".join(other[:-1]) + "\n").encode(), "retrain_probe.csv")
        sid3 = at3.session_state["site_id"]
        made.append(sid3)
        out["7_different_dataset"] = {"site_id": sid3, "different_site": sid3 != sid,
                                      "sites_added": sorted(set(list_sites()) - before_sites)}
        out["verdict"] = {
            "one_site_after_two_retrains": out["4_reupload_same_file"]["sites_added"] == [sid],
            "versions": out["6_aggregate"]["versions"], "old_rows_untouched": out["5_old_rows"]["untouched"],
            "boundary_named": bool(out["6_aggregate"]["boundaries"]) and not out["6_aggregate"]["pooled"],
            "different_dataset_new_site": out["7_different_dataset"]["different_site"]}
    finally:
        for s in made:
            if s and s not in before_sites:
                shutil.rmtree(site_dir(s), ignore_errors=True)
        out["seconds"] = round(time.monotonic() - t0)
        (ROOT / "artifacts" / "build" / "retrain_same_dataset.json").write_text(
            json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
