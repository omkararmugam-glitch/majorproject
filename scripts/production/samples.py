"""Worked examples for artifacts/production/REPORT.md.

Usage:  python scripts/production/samples.py

* export_sample.csv: the rows behind the day view of the frozen site's REAL replay archive (read-only), with its header
* comparison_declined.json: two comparisons on the real archive the system declines, and one it makes
* The event / claims example runs in a TEMPORARY activity store with SYNTHETIC archive rows (never the real store):
  event_claims.json and summary_sample.pdf (a deterministic claim check: the claims are given, no LLM is called)
"""
import json
import os
import sys
import tempfile
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
OUT = ROOT / "artifacts" / "production"

import pandas as pd  # noqa: E402

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    from app.components import export as X
    from app.components.periods import compare
    sid = "hit_2010"
    prov = X.provenance(sid, "replay", "2010-06-01", "2010-06-30")
    rows = X.view_rows(sid, "replay", "day", 0.10, "2010-06-01", "2010-06-30")
    (OUT / "export_sample.csv").write_bytes(X.csv_bytes(rows, {**prov, "granularity": "day"}))
    jun = {"site_id": sid, "mode": "replay", "start": "2010-06-01", "end": "2010-06-08"}
    jul = {"site_id": sid, "mode": "replay", "start": "2010-07-01", "end": "2010-07-08"}
    out = {"granularity_mismatch": compare(jun, jul, "day", "week"),
           "live_vs_replay": compare(jun, {**jul, "mode": "live"}),
           "no_actuals": compare(jun, {**jul, "start": "2011-01-01", "end": "2011-01-08"}),
           "made": compare(jun, jul)}
    (OUT / "comparison_declined.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v.get("refused") or v.get("difference") for k, v in out.items()}, indent=1, default=str))

    os.environ["SOLAR_ACTIVITY_DB"] = os.path.join(tempfile.mkdtemp(), "activity.db")     # never the real store
    from app.components import activity as A
    from app.components.summary import check_claims
    t0 = pd.Timestamp("2010-06-10 02:00", tz="UTC")
    rs = [A.forecast_row(mode="replay", site_id=sid, issue_time=t - pd.Timedelta(hours=1), target_time=t,
                         model_name="SYNTHETIC", site_state="VALIDATED", weather_tier="1", predicted_w=150.0,
                         model_version="1.0.0", notes="SYNTHETIC demonstration row")
          for t in (t0 + pd.Timedelta(hours=h) for h in range(6 * 24)) if 2 <= t.hour <= 11]
    A.append_forecasts(rs)
    A.attach_forecast_actuals("replay", sid, {r["target_time_utc"]: 129.0 for r in rs}, "SYNTHETIC")
    A.record_event(sid, "2010-06-12 08:00", "2010-06-12 10:00", "cleaning", "modules washed", "O&M log (demo)")
    claims = check_claims(sid, "replay", "2010-06-10", "2010-06-16", [
        ("Measured output was 14 % below the forecast across this window.", "NUMERICAL"),
        ("A cleaning event is recorded at the site on 12 June.", "MECHANISTIC"),
        ("Output was low because the modules were dirty before the cleaning.", "MECHANISTIC"),
        ("Output recovered after the cleaning because the cleaning removed soiling.", "MECHANISTIC")])
    (OUT / "event_claims.json").write_text(json.dumps(claims, indent=1), encoding="utf-8")
    ans = {"answer": {"final_sentences": [{"text": c["claim"], "evidence_ids": [c["evidence_id"]]} for c in claims
                                          if c["verdict"] == "SUPPORTED"],
                      "attempts": [{"verdicts": [{"claim": c["claim"], "type": c["type"], "verdict": c["verdict"],
                                                  "evidence_id": c["evidence_id"]} for c in claims]}]}}
    p2 = {**X.provenance(sid, "replay", "2010-06-10", "2010-06-16"),
          "note": "SYNTHETIC archive rows in a temporary store; deterministic claim check, no LLM"}
    (OUT / "summary_sample.pdf").write_bytes(X.summary_pdf(ans, p2))
    for c in claims:
        print(c["verdict"], "|", c["claim"])
