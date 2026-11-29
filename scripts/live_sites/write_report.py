"""Render artifacts/live_sites/REPORT.md and its figure from the experiment JSON, the registry and the archive.

    python scripts/live_sites/write_report.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from app.components import activity  # noqa: E402
from app.components import aggregates as AG  # noqa: E402
from src.config import CFG  # noqa: E402
from src.registry import list_sites, site_metadata  # noqa: E402
from src.site_state import (UNVALIDATED, decorrelation, decorrelation_scale_m, permitted, site_state)  # noqa: E402

OUT = ROOT / "artifacts" / "live_sites"
SID = CFG.FROZEN_EVALUATION_SITE_ID
LABEL = {"measured_gt": "measured Gt (reference)", "gti_openmeteo": "Open-Meteo GTI (direct)",
         "pvlib_isotropic": "GHI transposed, pvlib isotropic", "pvlib_haydavies": "GHI transposed, pvlib Hay–Davies",
         "pvlib_perez": "GHI transposed, pvlib Perez"}


def table(head, rows, numeric_from=1):
    out = ["| " + " | ".join(head) + " |",
           "|" + "|".join("---:" if i >= numeric_from else "---" for i in range(len(head))) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def f1(x):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.1f}"


def commit_of(path: str) -> str:
    r = subprocess.run(["git", "log", "-1", "--format=%h %cI", "-S", "G5. Decision rule for live mode", "--", path],
                       cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip()


def residual_figure(rows: pd.DataFrame) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.2))
    x = rows["period"]
    lo, hi = rows["interval_low_wh"] - rows["predicted_wh"], rows["interval_high_wh"] - rows["predicted_wh"]
    ax.fill_between(x, lo, hi, color="#2F6FB0", alpha=0.15, lw=0, label="weekly 90 % interval (centred on zero)")
    ax.axhline(0, color="#6B7280", lw=1)
    ax.plot(x, rows["residual_wh"], marker="o", ms=3, lw=1.5, color="#D9822B", label="residual, predicted − actual")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_ylabel("Wh per week", fontsize=8, color="#6B7280")
    ax.tick_params(labelsize=7, colors="#6B7280")
    ax.grid(True, color="#D9DCE1", lw=0.5)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.text(0.5, 0.01, "Replay over the measured record, 60-min horizon; paired hours only (Gt ≥ 100 W/m², ~06–18 h). "
             "Shown, not acted on.", ha="center", fontsize=7, color="#6B7280")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "weekly_residuals.png", dpi=160)
    plt.close(fig)
    return "weekly_residuals.png"


def main() -> None:
    G = json.loads((OUT / "gti_experiment.json").read_text(encoding="utf-8"))
    SAT = json.loads((OUT / "satellite_coverage.json").read_text(encoding="utf-8"))
    idem = json.loads((OUT / "replay_idempotency.json").read_text(encoding="utf-8"))
    L = []
    a = L.append
    a("# Live sites, continuous forecasting and the weather client: report\n")
    a("Branch `live-sites`, cut from `prediction-v2` after the closeout (`22579ab`). `master` is untouched. "
      "**Post-evaluation work, not part of the graded run.** No step calls the LLM or the agent, and nothing is "
      "written to `artifacts/evaluation/`.\n")

    # 1
    a("## 1. Pre-registration of the GTI experiment\n")
    a("Commit **`b7f0087`**, committed **2026-11-26 22:16:44 +05:30**: addendum G1–G6 of "
      "`artifacts/prediction_v2/preregistration.md`, committed before the first Open-Meteo request on this branch. "
      f"When `live-sites` was later rebased onto `cleaning-layer`, that commit was rewritten as "
      f"`{commit_of('artifacts/prediction_v2/preregistration.md').split()[0] or '2cb2ea6'}`. Its author date is "
      "unchanged (22:16:44), but its committer date is the rebase time. The original commit, with both dates intact, "
      "is kept on branch `backup/live-sites-pre-rebase` as the timestamp evidence; the first request was logged "
      "after it (the request counter file and the first cached response).\n")

    # 2
    a("## 2. GTI versus transposition, against measured Gt\n")
    t = G["table"]
    a(table(["path", "n", "MAE (W/m²)", "bias, modelled − measured (W/m²)", "mean (W/m²)"],
            [[LABEL[k], v["n"], f1(v["mae"]), f"{v['bias']:+.1f}", f1(v.get("mean_w_m2"))] for k, v in t.items()]))
    gc = G["grid_cell"]
    a(f"\n*hit_2010, tilt {G['geometry']['tilt']:g}°, azimuth {G['geometry']['azimuth_pvlib']:g}° pvlib "
      f"(= {G['geometry']['azimuth_openmeteo']:g}° Open-Meteo), albedo 0.20 for every pvlib row. ERA5 through the "
      f"Historical Weather API, `_instant` variables, downscaling disabled; ERA5 grid cell {gc['lat']:.2f}, "
      f"{gc['lon']:.2f} ({gc['distance_km']:.1f} km away, {gc['elevation_m']:.0f} m). {G['n_rows']} rows on "
      f"{G['n_days']} days: each UTC whole-hour instant matched to the measured row at local :30. Every comparison "
      "is conditional on measured Gt ≥ 100 W/m², because the record holds no other rows.*\n")
    paths = [k for k in t if k != "measured_gt"]
    a("**By clear-sky index** (MAE, W/m²; cells under 100 rows not scored)\n")
    bins = ("overcast", "partly cloudy", "clear")
    a(table(["path", *[f"{b} (n)" for b in bins]],
            [[LABEL[k], *[f"{f1(G['by_csi'][k][b]['mae'])} ({G['by_csi'][k][b]['n']})" if G['by_csi'][k][b]['mae']
                          is not None else G['by_csi'][k][b]['status'] for b in bins]] for k in paths]))
    hours = sorted(G["by_hour"][paths[0]], key=int)
    a("\n**By local hour** (MAE, W/m²)\n")
    a(table(["path", *[f"{int(h):02d}:30" for h in hours]],
            [[LABEL[k], *[f1(G["by_hour"][k][h]["mae"]) if G["by_hour"][k][h]["mae"] is not None else "insuff."
                          for h in hours]] for k in paths]))
    d = G["decision"]
    a(f"\n**Decision (rule G5, accepted as it stands): live mode uses `{d['live_mode_path']}`**, because it had the "
      f"lowest MAE ({f1(t[d['lowest_mae_path']]['mae'])} W/m²). Every path over-estimates the measured plane-of-array "
      "irradiance by 79–110 W/m². That matches the ERA5 irradiance bias Part A measured at this site (its monthly "
      "additive correction reaches 255 W/m² in January), so the gap is mostly the reanalysis, not the transposition. "
      "Among transpositions the simplest sky model scored best, and the more anisotropic the model, the larger the "
      "positive bias. A diagnostic (not part of the rule) shifted the measured series by ±30 and ±60 min; the "
      "pre-registered zero shift had the highest correlation (r = 0.794) and the lowest MAE, so the alignment is "
      "right.\n")

    # 3
    a("## 3. Satellite coverage, as the API reports it\n")
    rows = [[m, SAT[m]["earliest"], SAT[m].get("probe_at_earliest", {}).get("step_min", "—"),
             "no" if not SAT["_covers_2010_2011"][m] else "yes"] for m in ("jma_jaxa_himawari", "eumetsat_lsa_saf_iodc",
                                                                              "satellite_radiation_seamless")]
    a(table(["model (Satellite Radiation API)", "earliest date with data at hit_2010", "native step (min)",
             "covers 2010–2011"], rows))
    a("\nQueried, not read from the documentation (which gives 2015 and 2023 for Himawari): a binary search over "
      "single-day requests at 28.5 N, 77.25 E. Himawari returns its 10-minute native step and IODC its 15-minute "
      "step over Delhi, Pune and Kolkata. The search assumes no gap after the earliest date; one empty Himawari day "
      "(2026-11-20) was seen. A request **without** a model name returned values for 2010 at an hourly step, which "
      "cannot be satellite data, so the client now refuses a satellite request that does not name its model. "
      "**No satellite product in this API covers India in 2010 or 2011, so none of it can be validated against our "
      "measured Gt.** Over India the Forecast API's 15-minute data is interpolated from hourly; the client records "
      "`resolution_kind` on every row.\n")

    # 4
    a("## 4. The site state machine\n")
    rows = []
    for s in list_sites():
        m = site_metadata(s)
        rows.append([s, site_state(s), m.get("label") or m.get("name"), f"{m['latitude']:.4f}, {m['longitude']:.4f}",
                     f"{m['rated_capacity_w'] / 1000:g} kWp", ", ".join(m.get("assumed") or [])
                     or ("capacity" if m.get("rated_capacity_assumed") else "—")])
    a(table(["site", "state", "label", "coordinates", "capacity", "assumed"], rows, numeric_from=9))
    a("\nUNVALIDATED (no measured power) → ACCUMULATING (measured power attached, the site's own crossover not "
      "reached) → VALIDATED (its own trained model beats the PVWatts chain on its own held-out days). The state and "
      "its evidence are stored on the registry row. The transition reads the site's own crossover, never a day "
      "count. `hit_2010` is VALIDATED by Part A's measured crossover (91 days; trained 4.68 W against PVWatts 8.08 W). "
      "Every site created by location starts UNVALIDATED. The trained hit_2010 model cannot run on another site: "
      "`model_for_site` returns PVWatts for any site that is not VALIDATED with its own model, and "
      "`assert_own_model` raises otherwise. A test registers a site at hit_2010's exact coordinates and geometry and "
      "checks it still gets PVWatts.\n")
    pune = next((s for s in list_sites() if s != SID), None)
    if pune:
        m = site_metadata(pune)
        a(f"The demonstration site `{pune}` was registered through the onboarding path: country IN, search \"Pune\", "
          f"9 results, the Maharashtra one picked. Stored: the returned {m['latitude']}, {m['longitude']}, "
          f"{m['elevation_m']:.0f} m, {m['timezone']}. Capacity was entered (5 kWp); tilt "
          f"{m['tilt']:g}° (≈ latitude), azimuth 180°, open rack, 14 % losses and the standard −0.37 %/°C coefficient "
          "are defaults, flagged assumed on the row and on every card.\n")

    # 5
    a("## 5. What an UNVALIDATED site on Tier 3 may assert\n")
    p = permitted(UNVALIDATED, "3", 60, remote=True)
    a("**Permitted:** " + p.notes[0] + " A watt figure is shown only as a *physics estimate, uncalibrated*, from the "
      "PVWatts chain with the entered capacity.\n")
    a("**Not permitted, at any tier:**\n\n" + "\n".join(f"- {r}" for r in p.refusals) + "\n")
    a(f"\n{p.notes[-1]} The cards say this rather than extrapolating. Unvalidated sites show no error figure in the "
      "site list: the cell is empty, not greyed.\n")

    # 6
    a("## 6. The horizon gate\n")
    a("ρ = (1 + d / (τ·v))⁻¹. An averaging interval τ corresponds to a spatial scale of about τ·v. At v = 10 m/s:\n")
    a(table(["averaging τ", "scale τ·v", "ρ at 2.5 km (half a 5 km pixel)", "ρ at 15 km (half a 0.25° ERA5 cell)"],
            [[lab, f"{decorrelation_scale_m(s) / 1000:.1f} km", f"{decorrelation(2500, s):.2f}", f"{decorrelation(15000, s):.2f}"]
             for lab, s in (("1 min", 60), ("10 min", 600), ("30 min", 1800), ("1 h", 3600), ("1 day", 86400))]))
    a("\nDaily and hourly horizons are allowed at remote sites. Sub-hourly horizons are refused, with decorrelation "
      "given as the reason. The demonstration site's 30-minute request was refused that way. The 10 and 30-minute "
      "skill figures come from on-site persistence: they stay valid for hit_2010 at Tier 1, and the gate does not "
      "suppress them there. Every remote card shows the grid cell used, its distance, and the requested versus the "
      "grid-cell elevation. A difference of 400 m or more is a flag on the card. Pune's cell is 1.5 km away, at "
      "617 m against 554 m: shown, not flagged.\n")

    # 7
    a("## 7. The forecast archive\n")
    a("`forecasts` lives in the existing store (`data/activity.db`, beside `predictions`): `id, mode, site_id, "
      "issue_time_utc, target_time_utc, horizon_min, predicted_w, interval_low, interval_high, alpha, model_name, "
      "model_version, site_state, weather_tier, weather_source, weather_resolution, grid_lat, grid_lon, "
      "grid_distance_km, grid_elevation_m, requested_elevation_m, notes, provenance (PREDICTED), in_metrics (night "
      "rows kept, excluded from metrics), cleaning_record (the layer's record for that row), actual_w, actual_source, "
      "actual_attached_at`. The database enforces the rules itself. A unique key is one row per (mode, site, issue, "
      "target, model, tier). A CHECK derives `horizon_min` from the two timestamps. Triggers refuse every DELETE, "
      "every UPDATE of a forecast column, and any overwrite of an actual. Only an empty actual can be filled.\n")
    counts = activity.forecast_counts()
    a(table(["mode", "site", "tier", "horizon (min)", "rows", "with actual"],
            [[c["mode"], c["site_id"], c["weather_tier"], c["horizon_min"], c["n"], c["with_actual"]]
             for c in counts if c["mode"] == "replay"] +
            [[m, s, "3", "–".join(f"{x:,}" for x in (min(c["horizon_min"] for c in counts if c["mode"] == m and c["site_id"] == s),
                                                      max(c["horizon_min"] for c in counts if c["mode"] == m and c["site_id"] == s))),
              int(sum(c["n"] for c in counts if c["mode"] == m and c["site_id"] == s)), 0]
             for m, s in {(c["mode"], c["site_id"]) for c in counts if c["mode"] == "live"}], numeric_from=3))
    a(f"\n**Idempotency:** a second replay of {idem['range'][0]} to {idem['range'][1]} issued {idem['issued']} and "
      f"inserted {idem['inserted']} rows ({idem['seconds']} s). Replay skips issue times with no observation (night, "
      "and gaps in the record). An issue whose 50-minute history is incomplete is archived as the persistence "
      "fallback, with no interval and the reason in `notes`.\n")

    # 8
    a("## 8. Calibration counts per granularity, and the monthly 95 % A7 abstention\n")
    cal = AG.calibration_table(SID, "replay")
    a(table(list(cal[0].keys()), [list(r.values()) for r in cal]))
    m95 = AG.aggregate(SID, "replay", "month", 0.05)
    m90 = AG.aggregate(SID, "replay", "month", 0.10)
    days = AG.aggregate(SID, "replay", "day", 0.10)
    weeks = AG.aggregate(SID, "replay", "week", 0.10)
    a(f"\nCounts come from the archive (60-min horizon, replay, paired hours). Each aggregate is calibrated on its "
      "own residuals, leaving the period out. **Asked for a 95 % interval on a monthly total, the system abstains: "
      f"{m95['a7']['reason']}.** At 90 % the monthly interval exists (leave-one-out coverage over the "
      f"{m90['n_periods']} months {m90['loo_coverage']:.3f}). Daily and weekly leave-one-out coverage at 90 %: "
      f"{days['loo_coverage']:.3f} over {days['n_periods']} days, {weeks['loo_coverage']:.3f} over "
      f"{weeks['n_periods']} weeks. Hourly bounds are never summed. This is the A7 demonstration the closeout lacked: "
      "arithmetic anyone can check, against the closeout's learning-curve run, where A7 fired on 98 % of queries at "
      "one week but never fell below 5 % within six months. The daily-energy caveat rides on every aggregate at day "
      f"level and above: *{AG.CAVEAT}*\n")

    # 9
    a("## 9. Target resolution: tomorrow, a day, an hour\n")
    TD = json.loads((OUT / "target_demo.json").read_text(encoding="utf-8"))
    hz = TD["source_horizon_pune"]
    a("One resolver, `src.targets.resolve_target(request, site)`, turns \"next hour\", \"today\", \"tomorrow\", a date or "
      "a date and hour into a UTC window. Both surfaces use it:\n"
      "- **the target control:** on Sites, and on the Models page beside the what-if prediction card;\n"
      "- **the agent's prediction tool:** `src.answer.run_tool` sends every timestamp argument through it in instant "
      "mode, which keeps the exact time.\n\n"
      "Relative dates resolve in the **site's** timezone (the geocoded IANA zone; hit_2010's fixed IST clock), never "
      "the server's. A test sets a UTC container clock to 20:30 on 27 November, already 02:00 on the 28th in IST, "
      "and checks that \"tomorrow\" resolves to the IST day of the 29th. Every result echoes its resolution, for "
      "example \"tomorrow → 2026-11-28, 00:00–23:59 IST (day, tier 3)\": beneath the control, and in the agent's "
      "evidence as `_target`, outside the prompt text, so cached answers stay valid.\n")
    a(f"**Source horizon, queried** (Forecast API, `forecast_days` 16, `past_days` 92, {hz['model']}, at the "
      f"demonstration site): non-null data from **{hz['first_date']} to {hz['last_date']}** (last hour "
      f"{hz['last_hour_utc']} UTC). The request asked for 92 past days, but values start {hz['first_date']}; that "
      "window is recorded as served, not as documented. A target past it is refused with the furthest date named.\n")
    from src.targets import permitted_granularities
    mat = []
    for lab, st_, tr in (("VALIDATED, Tier 1 measured", "VALIDATED", "1"), ("VALIDATED, Tier 2 / 3", "VALIDATED", "3"),
                         ("ACCUMULATING", "ACCUMULATING", "3"), ("UNVALIDATED", "UNVALIDATED", "3")):
        m = permitted_granularities(st_, tr)
        mat.append([lab, *["yes" if m[g] is None else "no" for g in ("sub_hourly", "hour", "day", "week", "month")]])
    a(table(["site state, tier", "sub-hourly", "hourly", "daily", "weekly", "monthly"], mat))
    a("\n*As enforced in `src.targets.permitted_granularities`. ACCUMULATING weekly and monthly totals come from its own "
      "record only. A VALIDATED site on forecast weather may ask for a weekly or monthly total, which comes with no "
      "interval (no forecast-weather residuals exist to calibrate one), and the source horizon still bounds it. In the UI an option the site cannot "
      "support is absent, and one line names why.*\n")
    rows = []
    for c in TD["cases"]:
        if c.get("refused"):
            what = "REFUSED: " + c["refused"]["kind"]
        elif c.get("a8"):
            what = "A8_INPUT_DATA_REJECTED" + (" (fault injected)" if c.get("fault_injected") else "")
        else:
            what = "A7" if c.get("a7") else "answered"
        if c.get("value") is None:
            val = "—"
        else:
            val = f"{c['value']:,.0f} Wh" if c["unit"] == "Wh" else f"{c['value']:.1f} W"
        iv = "—" if not c.get("interval") else f"{c['interval'][0]:,.0f}–{c['interval'][1]:,.0f}"
        req = c["request"] + (f" ({c['granularity']})" if c.get("granularity") in ("month", "sub_hourly") else "")
        rows.append([c["site_id"], req, c.get("echo") or "—", val, iv, what])
    a(table(["site", "request", "resolved", "value", "interval", "outcome"], rows, numeric_from=9))
    a("\n**A day-ahead answer shows no expected-error figure of any kind.** \"Tomorrow\" is Tier 3 forecast weather; "
      "its error has never been measured. The 9.5 / 14.2 / 19.8 % skill is intra-hour and Tier 1, and the 4.6× Tier 1 "
      "→ Tier 2 penalty is not a day-ahead number, so neither is shown. **A daily target is a daily total.** On the "
      "record (Tier 1) it carries the interval calibrated on daily residuals, leave-one-out. On forecast weather it "
      "carries none, because no daily residuals of that tier exist. Hourly bounds are never summed, and the "
      "daily-energy caveat rides along.\n")
    a("**The three refusals, reachable from one control:**\n"
      f"1. **Beyond the source horizon:** {TD['cases'][6]['refused']['reason']}.\n"
      "2. **Sub-hourly at a remote site:** refused, with decorrelation given as the cause.\n"
      f"3. **A8:** {TD['cases'][8]['a8']['reason']} → A8_INPUT_DATA_REJECTED. The real forecast was clean, so this case "
      "uses a **labelled fault injection**: an impossible 95 °C air temperature written into the fetched weather "
      "before cleaning (`target_demo.py`). The control shows the label whenever a fault was injected.\n")

    # 10
    a("## 10. The residual series at weekly aggregation\n")
    a(f"![weekly residuals]({residual_figure(weeks['rows'])})\n")
    w = weeks["rows"]
    a(f"{len(w)} weeks. Mean weekly residual {w['residual_wh'].mean():+.0f} Wh, range {w['residual_wh'].min():+.0f} to "
      f"{w['residual_wh'].max():+.0f} Wh; {int((w['residual_wh'] > w['interval_high_wh'] - w['predicted_wh']).sum())} "
      f"weeks lie above the weekly interval and {int((w['residual_wh'] < w['interval_low_wh'] - w['predicted_wh']).sum())} "
      "below it. The negative mean says the 60-min forecasts under-predict measured energy at weekly scale (fallback "
      "hours at the start of each day are among them), the opposite of the soiling signature, which is a sustained "
      "positive residual. The series is plotted against the aggregate interval and left to be read. "
      "No detection or alerting logic exists.\n")

    # 11
    a("## 11. What got worse\n")
    a("\n".join([
        "- **Live forecasts for remote sites never get an actual**, so nothing measures their skill.",
        "- **Live mode uses Open-Meteo GTI, which over-estimated measured plane-of-array irradiance by 79 W/m² on "
        "average** at the one site where it can be checked. The better choice under the rule is still a biased one, "
        "and live cards carry no correction.",
        "- **The monthly 90 % interval rests on 11 calibration months.** It is valid by the arithmetic, but wide and "
        "fragile.",
        "- **Aggregates count only paired hours**, so a day with gaps has a smaller \"daily\" total. The caveat says "
        "so; the numbers are still partial.",
        "- **Weekly and monthly totals mix the persistence-fallback hours** (morning starts) with model hours.",
        "- **`src/weather.py` became a package** (`src/weather/__init__.py`); every existing import is unchanged.",
        "- **No remote site can become VALIDATED in this pass.** The transition is implemented and tested, but no "
        "remote site has measured power, and the own-model path for a remote site is not built.",
        "- **Ask cannot forecast \"tomorrow\".** The agent's prediction tool uses the one resolver, and grounding now "
        "accepts a relative word written in the question. But the agent has no day-ahead tool, and adding one changes "
        "the router prompt, which invalidates every cached router answer, including the evaluation's. The day-ahead "
        "target lives in the control.",
        "- **A8 was demonstrated only by fault injection**: the real forecast windows were clean.",
        "- **The replay archive's 9,324 rows predate the cleaning layer.** The append-only design forbids rebuilding "
        "them. Two weeks were re-run through the layer path and reproduced them exactly (435/435 rows, maximum "
        "difference 0.0 W), so the values stand; those rows simply carry no stored `cleaning_record`.",
        "- **Night hours are now archived for live sites** (with `in_metrics` 0), so live row counts grew.",
        "- **The Models page crashed for a site without a trained model** (a live site), a bug introduced by the first "
        "live-sites commit. It now shows an empty state and the target control.",
    ]) + "\n")

    # 12
    a("## 12. What this does not establish\n")
    a("\n".join([
        "- **No Tier 3 figure is validated.** Archived forecast runs do not reach 2010, and no live forecast has an "
        "actual. No Tier 3 error is reported anywhere, extrapolated or otherwise.",
        "- **No satellite product can be checked against our measurements**: the earliest data is 2025-01-01 (IODC) "
        "and 2025-10-29 (Himawari).",
        "- **The GTI result holds for one site, one plane, ERA5 and Gt ≥ 100 W/m² only**; low-light hours are absent "
        "from the reference.",
        "- **Replay over the measured record is not live operation.** The 2010 forecasters use measured on-site "
        "history; nothing here shows how a remote site would perform.",
        "- **The PVWatts chain at a new site is unvalidated** (and its mounting and technology parameters are "
        "defaults unless entered).",
        "- **No day-ahead figure is validated**, for any site.",
    ]) + "\n")
    a("## 13. The cleaning-layer dependency\n")
    LE = json.loads((OUT / "replay_layer_equivalence.json").read_text(encoding="utf-8"))
    GI = json.loads((OUT / "gti_input_through_layer.json").read_text(encoding="utf-8"))
    a("This branch was rebased onto `cleaning-layer` and defines no cleaning rule of its own. Each path's cleaning:\n"
      "- **the live path:** cleans every forecast frame with `src.cleaning.stage.clean_weather` before derivation "
      "(`scheduler.remote_weather`), refuses a target hour that does not survive with A8, and writes quarantine rows "
      "to the shared table;\n"
      "- **replay:** reads the record through the same layer's record cleaner, and each forecast carries its "
      "cleaning record;\n"
      f"- **the GTI experiment's ERA5 input:** passes the layer untouched ({GI['hours_requested']:,} hours, "
      f"{GI['hours_quarantined_total']} quarantined, {GI['hours_imputed']} imputed), so its result stands;\n"
      f"- **replay through the layer:** reproduces the archived rows ({LE['rows_matched']}/{LE['rows_new']}, maximum "
      f"difference {LE['max_abs_diff_predicted_w']} W).\n")
    (OUT / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print("wrote", OUT / "REPORT.md")


if __name__ == "__main__":
    main()
