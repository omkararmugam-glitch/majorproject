"""Export existing Colorado evidence, with independent CSV round-trip checks. No training or network."""
from __future__ import annotations

import hashlib
from datetime import timedelta, timezone
import json
from pathlib import Path
import sqlite3
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.components.activity import db_path
from reports.context import stored_replay
from src.config import CFG
from src.fitted import load as load_fitted
from src.ingestion.train import physics_chain
from src.ingestion.validation import BASELINES, baseline_predictions
from src.registry import site_dir, site_metadata
from src.site_data import load_site_clean
from src.splits import day_of, solar_day_shift


def export():
    sid = "03_colorado_forecast_pvdaq_4_ec4601d1"
    output = ROOT.parent / "Colorado-Proof"
    output.mkdir(exist_ok=True)
    meta = site_metadata(sid)
    stored = meta["validation"]
    replay = stored_replay(sid)
    assert replay is not None
    record = load_site_clean(sid)
    hold = replay.loc[replay.holdout].copy()
    shift = solar_day_shift(record)
    days = set(day_of(hold.local, shift))
    hold = hold.merge(baseline_predictions(record, days, shift), on="local", how="left", validate="one_to_one")
    fitted = load_fitted(sid)
    features = hold[["irradiance", "module_temp", "ambient_temp", "wind_speed"]].copy()
    hold["pvwatts"] = np.clip(physics_chain(features, fitted.maybe("rated_capacity_w"),
                                           fitted.maybe("temp_coefficient")), 0, None)
    comparators = ["expected_w", "pvwatts", *BASELINES]
    matched = hold.dropna(subset=["actual_w", *comparators]).sort_values("local").copy()
    assert len(matched) == stored["n_rows"]
    assert matched.local.dt.normalize().nunique() == stored["n_days"]
    offset = pd.Timedelta(hours=meta["utc_offset_hours"])
    fixed_zone = timezone(timedelta(hours=meta["utc_offset_hours"]))

    def timestamp(values):
        zone = f"{int(meta['utc_offset_hours']):+03}:00"
        return pd.to_datetime(values).dt.strftime("%Y-%m-%dT%H:%M:%S") + zone

    def write(name, frame):
        frame.to_csv(output / name, index=False, float_format="%.17g", encoding="utf-8-sig")

    matched.insert(0, "timestamp_local", timestamp(matched.local))
    matched.insert(1, "timestamp_utc", (matched.local - offset).dt.strftime("%Y-%m-%dT%H:%M:%SZ"))
    matched["site_id"] = sid
    for column in comparators:
        matched[f"{column}_absolute_error_w"] = (matched[column] - matched.actual_w).abs()
    matched["actual_energy_kwh"] = matched.actual_w * matched.step_h / 1000
    matched["predicted_energy_kwh"] = matched.expected_w * matched.step_h / 1000
    write("01_Heldout_Actual_vs_Predicted_324.csv", matched.drop(columns="local"))
    checks = []
    reread = pd.read_csv(output / "01_Heldout_Actual_vs_Predicted_324.csv", float_precision="round_trip")
    for column in comparators:
        observed = (reread[column] - reread.actual_w).abs().mean()
        expected = stored["comparators"][column]["mae_w"]
        assert np.isclose(observed, expected, rtol=0, atol=1e-9), (column, observed, expected)
        checks.append(dict(check="heldout_mae", model=column, model_version=meta["current_version"],
                           calculated_mae_w=observed, stored_mae_w=expected, displayed_mae_w=f"{expected:.3f}",
                           matched_readings=len(matched), heldout_days=stored["n_days"], match=True))
    write("02_MAE_Proof_Summary.csv", pd.DataFrame(checks))

    # The exact default period used by the RAG get_forecast replay tool.
    start = replay.local.max().normalize()
    recent = replay.loc[(replay.local >= start) & (replay.local < start + pd.Timedelta(days=1))].copy()
    recent.insert(0, "timestamp_local", timestamp(recent.local))
    recent["site_id"] = sid
    recent["predicted_energy_kwh"] = recent.expected_w * recent.step_h / 1000
    recent["actual_energy_kwh"] = recent.actual_w * recent.step_h / 1000
    recent["absolute_error_w"] = (recent.expected_w - recent.actual_w).abs()
    write("03_RAG_Latest_Replay_Actual_vs_Predicted.csv", recent.drop(columns="local"))
    replay_energy = recent.predicted_energy_kwh.sum(min_count=1)
    assert round(replay_energy, 3) == 3.963

    with sqlite3.connect(db_path().resolve().as_uri() + "?mode=ro", uri=True) as con:
        con.execute("BEGIN")
        issued = pd.read_sql_query("SELECT * FROM issued_values WHERE site=?", con, params=(sid,))
    summaries = [dict(product="RAG latest historical replay", issue_utc="not applicable: measured-weather replay",
                      model_version=str(recent.model_version.iloc[0]), period_start_local=str(start),
                      period_end_exclusive_local=str(start + pd.Timedelta(days=1)), rows=len(recent),
                      predicted_energy_kwh=replay_energy, actual_energy_kwh=recent.actual_energy_kwh.sum(min_count=1),
                      evaluation="Historical replay; includes development and held-out rows; not future accuracy")]

    def archive(product_mask, name, hourly):
        data = issued.loc[product_mask & issued.unit.eq("W")].copy()
        assert not data.empty
        data = data.loc[data.issued.eq(data.issued.max())].sort_values("target").copy()
        times = pd.to_datetime(data.target, utc=True)
        diffs = times.diff().dropna()
        expected_step = pd.Timedelta(hours=1) if hourly else pd.Timedelta(minutes=15)
        assert len(data) == (720 if hourly else 96)
        assert diffs.eq(expected_step).all()
        hours = expected_step.total_seconds() / 3600
        data["timestamp_local"] = times.dt.tz_convert(fixed_zone).map(lambda t: t.isoformat())
        data["step_hours"] = hours
        data["predicted_power_w"] = data.value
        data["predicted_power_kw"] = data.value / 1000
        data["predicted_energy_kwh"] = data.value * hours / 1000
        data["actual_power_w"] = np.nan
        data["actual_energy_kwh"] = np.nan
        data["verification_status"] = "Future actuals not available in this exported evidence; no accuracy scored"
        write(name, data)
        exported = pd.read_csv(output / name, float_precision="round_trip")
        np.testing.assert_array_equal(exported.predicted_power_w, data.value.to_numpy())
        for label, n in (("Sites next 24 hours", 24), ("Sites next 7 days", 168),
                         ("Sites next 4 weeks", 672), ("Sites next 30 days", 720)) if hourly else (("Forecast archived day ahead", 96),):
            view = data.iloc[:n]
            summaries.append(dict(product=label, issue_utc=view.issued.iloc[0], model_version=view.version.iloc[0],
                                  period_start_local=view.timestamp_local.iloc[0],
                                  period_end_exclusive_local=(times.iloc[0].tz_convert(fixed_zone) + n * expected_step).isoformat(),
                                  rows=len(view), predicted_energy_kwh=view.predicted_energy_kwh.sum(min_count=1),
                                  actual_energy_kwh=np.nan, evaluation="Archived prediction; future accuracy unmeasured"))
        return data

    sites = archive(issued["product"].str.startswith("Rolling "), "04_My_Sites_Archived_Hourly_720.csv", True)
    forecast = archive(issued["product"].eq("Day ahead"), "05_Forecast_Archived_Day_Ahead_96.csv", False)
    sites["rolling_day"] = np.arange(len(sites)) // 24 + 1
    daily = sites.groupby("rolling_day", sort=True).agg(period_start_local=("timestamp_local", "first"),
                                                       predicted_energy_kwh=("predicted_energy_kwh", "sum"),
                                                       average_kw=("predicted_power_kw", "mean"),
                                                       peak_hourly_kw=("predicted_power_kw", "max"),
                                                       hours=("target", "count")).reset_index()
    write("06_My_Sites_Archived_Daily_30.csv", daily)
    write("07_Generation_Proof_Summary.csv", pd.DataFrame(summaries))
    files = []
    for path in sorted(output.glob("*.csv")):
        files.append(dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          rows=len(pd.read_csv(path))))
    manifest = dict(site_id=sid, current_validation_version=meta["current_version"],
                    validation_state=meta.get("state"), validation_passes=stored["passes"],
                    failed_conditions=stored["failed"], checks="All CSV round-trip MAE and prediction checks passed",
                    files=files, source_files=[])
    for path in (site_dir(sid) / "site.json", site_dir(sid) / "fitted_parameters.json",
                 site_dir(sid) / "replay" / f"expectation_{meta['current_version']}.parquet"):
        manifest["source_files"].append(dict(file=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    readme = f"""# Colorado evidence CSVs

These are exports from the existing registered Colorado site, not new input training data.
No measurements or predictions were modified to make them equal. No model was trained and no weather request was made.

- 01: {len(matched)} matched held-out measurements, model predictions, baselines and absolute errors.
- 02: recomputed MAEs versus stored validation. Model {meta['current_version']}: 7.456 W; PVWatts 11.089 W; previous reading 64.627 W; previous day 123.323 W; hourly climatology 115.704 W.
- 03: latest RAG replay period, {len(recent)} rows on {start.date()}, predicted {replay_energy:.3f} kWh. This is historical measured-weather replay, not a live forecast; the period includes development as well as held-out rows.
- 04: latest saved Sites issue ({sites.issued.iloc[0]}), {len(sites)} hourly values, version {sites.version.iloc[0]}.
- 05: latest saved Forecast issue ({forecast.issued.iloc[0]}), {len(forecast)} quarter-hour values, version {forecast.version.iloc[0]}.
- 06: all 30 rolling-day totals derived from 04, each containing 24 elapsed hours.
- 07: generation totals to compare with the same dated app archive/report.

To check: average the absolute-error column for each comparator in 01. It must match 02. Sum predicted_energy_kwh in 03 to reproduce the RAG total. Sum the first 24 / 168 / 672 / 720 rows of 04 to reproduce its Hours / Days / Weeks / Month totals. Sum 05 for its day-ahead total. Power is W or kW; generation is kWh. Each row's energy equals power W times step_hours divided by 1000.

Compare the SAME issue date, period, mode and version. My Sites moves forward hourly; a new issue can have different totals. Current validation is version {meta['current_version']}; archived future predictions are {forecast.version.iloc[0]} / {sites.version.iloc[0]}, preserved exactly rather than rewritten as current-version forecasts.

Historical actual and predicted values are close, not identical. Future actual columns in 04 and 05 are blank because this evidence contains no matching future measurements. These files prove that saved app outputs and exported calculations agree; they do not prove future accuracy. Nighttime zero generation is retained. Replay exports contain only the stored replay rows, not a fabricated full-day grid.

The site remains ACCUMULATING: {stored['failed']}. A 90% prediction interval is not 90% accuracy. CSVs keep full numerical precision; app display rounds to 3 decimals for MAE and replay energy. manifest.json records SHA256 checksums. Reproduce with scripts/export_colorado_proof.py from the project environment.
"""
    (output / "READ-ME.md").write_text(readme, encoding="utf-8")
    package = ROOT.parent / "Colorado-Proof.zip"
    with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED) as archive_file:
        for path in sorted(output.iterdir()):
            if path.is_file() and (path.suffix == ".csv" or path.name in ("READ-ME.md", "manifest.json")):
                archive_file.write(path, f"Colorado-Proof/{path.name}")
        archive_file.write(Path(__file__), "Colorado-Proof/export_colorado_proof.py")
    with zipfile.ZipFile(package) as archive_file:
        assert archive_file.testzip() is None
    print(json.dumps(dict(package=str(package), files=files, summary=summaries), indent=2, default=str))


if __name__ == "__main__":
    export()
