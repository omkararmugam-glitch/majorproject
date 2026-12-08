"""Synthetic conformance files: KNOWN defects injected into REAL development files, each with its answer key.

Bases (development systems only; held-out systems are never opened here):
  B1  PVDAQ system 2 (Residential 1a, Golden CO), 2012-05-01..05-31, 1-min: dc power, POA irradiance, module temperature
  B2  PVDAQ system 1230 (FSEC Livermore CA), the downloaded span, 15-min: dc power, POA irradiance, two ambient °F
  B4  PVDAQ system 1429 (RTC-SNL Albuquerque NM), 2017-04-01..04-30, 1-min: two inverters' AC power, POA irradiance,
      module and ambient temperature (a subset of the published columns)
The bases are the published values: nothing is cleaned or filled before a defect is injected; every injection is in
code below, seeded (``SEED``), so the files are reproducible byte for byte.

Each file gets an answer key (``<name>.json``): the outcome it must reach (accept / refuse and why), its tier, the
acceptable source column per mapped field, the metadata it must infer, and the repair outcome per injected defect.
A key states only what the injection makes TRUE; it never states what the pipeline happens to do.

    python scripts/conformance/make_synthetic.py      # writes data/external/synthetic/ (untracked) and copies the keys
                                                      # to artifacts/conformance/keys/ (tracked)
"""
from __future__ import annotations

import io
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "external" / "pvdaq"
OUT = ROOT / "data" / "external" / "synthetic"
KEYS = ROOT / "artifacts" / "conformance" / "keys"
SEED = 20261208

B1_COLS = ["measured_on", "dc_power__346", "poa_irradiance__345", "module_temp_1__349"]
B1_MAP = {"timestamp": ["measured_on"], "power": ["dc_power__346"], "irradiance": ["poa_irradiance__345"],
          "module_temp": ["module_temp_1__349"]}
B1_META = {"capacity_w": 2912.0, "latitude": 39.7214, "longitude": -105.0972}
B2_MAP = {"timestamp": ["measured_on"], "power": ["dc_power__889"], "irradiance": ["poa_irradiance__888"],
          "ambient_temp": ["ambient_temp_1_f__890", "ambient_temp_2_f__891"]}
B2_META = {"capacity_w": 3600.0, "latitude": 37.6478, "longitude": -121.7742}
B4_COLS = ["measured_on", "inv1_ac_power__4917", "inv2_ac_power__4923", "poa_irradiance__4924", "module_temp_1__4928",
           "ambient_temp__4927"]
B4_META = {"capacity_w": 6000.0, "latitude": 35.0549, "longitude": -106.5433}


def b1() -> pd.DataFrame:
    df = pd.read_csv(SRC / "system_2.csv", usecols=B1_COLS)
    t = pd.to_datetime(df["measured_on"])
    return df.loc[(t >= "2012-05-01") & (t < "2012-06-01")].reset_index(drop=True)


def b2() -> pd.DataFrame:
    return pd.read_csv(SRC / "system_1230.csv").drop(columns=["system_id"])


def b4() -> pd.DataFrame:
    df = pd.read_csv(SRC / "system_1429.csv", usecols=B4_COLS)
    t = pd.to_datetime(df["measured_on"])
    return df.loc[(t >= "2017-04-01") & (t < "2017-05-01")].reset_index(drop=True)


def _days(df: pd.DataFrame, col: str = "measured_on") -> list:
    return sorted(pd.to_datetime(df[col]).dt.normalize().unique())


def key(name, base, defect, outcome, *, tier=None, mapping=None, meta=None, repairs=None, refusal=None, fmt="csv",
        note=""):
    return {"name": name, "source": f"synthetic:{base}", "split": "dev", "defect": defect, "format": fmt,
            "expect": {"outcome": outcome, "tier": tier, "mapping": mapping or {}, "metadata": meta or {},
                       "repairs": repairs or {}, "refusal": refusal}, "note": note}


def write(name: str, frame_or_bytes, k: dict, ext: str = "csv", **kw) -> None:
    p = OUT / f"{name}.{ext}"
    if isinstance(frame_or_bytes, (bytes, bytearray)):
        p.write_bytes(frame_or_bytes)
    elif ext == "csv":
        frame_or_bytes.to_csv(p, index=False, **kw)
    elif ext == "parquet":
        frame_or_bytes.to_parquet(p, index=False)
    k["file"] = p.relative_to(ROOT).as_posix()
    old = KEYS / f"{name}.json"                   # a correction recorded on a tracked key is kept, never dropped
    if old.exists():
        prev = json.loads(old.read_text(encoding="utf-8"))
        k.update({f: v for f, v in prev.items() if f.startswith("key_correction")})
    (OUT / f"{name}.json").write_text(json.dumps(k, indent=2, default=str), encoding="utf-8")


def main() -> int:
    if not (SRC / "manifest.json").exists():
        print("run scripts/conformance/fetch_public.py first")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    B1, B2, B4 = b1(), b2(), b4()
    t2 = {"resolution_min": 1, "timezone_aware": False, "coordinates_in_file": False, "capacity_w": B1_META["capacity_w"]}

    # ---- controls (no defect injected): the base as published
    write("b1_control", B1, key("b1_control", "B1", "none (control; also: no coordinates in the file)", "accept",
                                tier="T2", mapping=B1_MAP, meta=t2))
    # ---- unit and scale
    d = B1.copy()
    d["dc_power__346"] = d["dc_power__346"] / 1000.0
    write("b1_power_kw_whole", d, key("b1_power_kw_whole", "B1", "unit/scale: whole power column in kW, unit not named",
                                      "accept", tier="T2", mapping=B1_MAP, meta={**t2, "units": {"power": "kW"}}))
    d = B1.copy()
    days = _days(d)
    pick = [days[5], days[12], days[20]]
    m = pd.to_datetime(d["measured_on"]).dt.normalize().isin(pick)
    d.loc[m, "dc_power__346"] = d.loc[m, "dc_power__346"] / 1000.0
    write("b1_power_kw_days", d, key("b1_power_kw_days", "B1", "unit/scale: 3 days of power in kW beside W", "accept",
                                     tier="T2", mapping=B1_MAP, meta=t2,
                                     repairs={"Mixed power or irradiance scale": "repaired"}))
    d = B1.copy()
    m = pd.to_datetime(d["measured_on"]).dt.normalize() == days[9]
    d.loc[m, "module_temp_1__349"] = d.loc[m, "module_temp_1__349"] * 9 / 5 + 32
    write("b1_temp_f_day", d, key("b1_temp_f_day", "B1", "unit/scale: one day of module temperature in °F", "accept",
                                  tier="T2", mapping=B1_MAP, meta=t2, repairs={"Mixed temperature units": "repaired"}))
    d = B1.copy()
    days = _days(d)
    alt = d.copy()
    for i, day in enumerate(days):
        mm = pd.to_datetime(alt["measured_on"]).dt.normalize() == day
        if i % 2:
            alt.loc[mm, "dc_power__346"] = alt.loc[mm, "dc_power__346"] / 1000.0
    write("refuse_power_w_kw_alternating", alt,
          key("refuse_power_w_kw_alternating", "B1", "unit/scale: power in W and kW on alternating days (no reference "
              "half)", "refuse", refusal="Mixed units in one column"))
    d = B1.copy()
    m = pd.to_datetime(d["measured_on"]).dt.normalize().isin([days[3], days[4]])
    d.loc[m, "dc_power__346"] = -d.loc[m, "dc_power__346"]
    write("b1_sign_flip", d, key("b1_sign_flip", "B1", "unit/scale: power sign flipped on 2 days", "accept", tier="T2",
                                 mapping=B1_MAP, meta=t2, repairs={"Sign flip on a subset": "repaired"}))
    # ---- clock and daylight saving (coordinates stated in the file, so the solar-noon tests can run)
    d = B1.copy()
    d.insert(1, "latitude", B1_META["latitude"])
    d.insert(2, "longitude", B1_META["longitude"])
    t = pd.to_datetime(d["measured_on"])
    span = (t >= days[8]) & (t < days[23])
    d.loc[span, "measured_on"] = (t[span] + pd.Timedelta(hours=1)).dt.strftime("%Y-%m-%d %H:%M:%S")
    # 31 days cannot hold 14 complete days on each side of both steps: the right answer is "not testable", said so
    write("b1_dst_span", d, key("b1_dst_span", "B1", "clock: a one-hour daylight-saving step on 15 days of a 31-day "
                                "file (too short to test: a step needs 14 complete days on each side)", "accept",
                                tier="T2", mapping=B1_MAP, meta={**t2, "coordinates_in_file": True},
                                repairs={"Daylight-saving discontinuity": "not testable"}))
    # the LONG file: all 61 days of the base (May-June 2012), one hour ahead from day 21 to day 41 (21 days), so each
    # step has at least 20 days on either side
    d = pd.read_csv(SRC / "system_2.csv", usecols=B1_COLS)
    d.insert(1, "latitude", B1_META["latitude"])
    d.insert(2, "longitude", B1_META["longitude"])
    t = pd.to_datetime(d["measured_on"])
    d0 = t.dt.normalize().min()
    span = (t >= d0 + pd.Timedelta(days=20)) & (t < d0 + pd.Timedelta(days=41))
    d.loc[span, "measured_on"] = (t[span] + pd.Timedelta(hours=1)).dt.strftime("%Y-%m-%d %H:%M:%S")
    write("b1_dst_long", d, key("b1_dst_long", "B1", "clock: a one-hour daylight-saving step on days 21-41 of a "
                                "61-day file (each step has >= 20 days on either side)", "accept", tier="T2",
                                mapping=B1_MAP, meta={**t2, "coordinates_in_file": True},
                                repairs={"Daylight-saving discontinuity": "repaired"}))
    d = B1.copy()
    d.insert(1, "latitude", B1_META["latitude"])
    d.insert(2, "longitude", B1_META["longitude"])
    d["measured_on"] = (pd.to_datetime(d["measured_on"]) + pd.Timedelta(hours=7)).dt.strftime("%Y-%m-%d %H:%M:%S")
    write("b1_clock_utc", d, key("b1_clock_utc", "B1", "clock: the whole record logged in UTC (naive), site at UTC-7",
                                 "accept", tier="T2", mapping=B1_MAP,
                                 # a UTC clock is not wrong: its offset is 0, nothing is shifted, and the split's days
                                 # run from local solar midnight (src/splits.solar_day_shift)
                                 meta={**t2, "coordinates_in_file": True, "utc_offset_h": 0},
                                 repairs={"Clock offset or wrong timezone": "none found"}))
    # ---- structure
    d = B1.copy()
    t = pd.to_datetime(d["measured_on"])
    drop = t.dt.normalize().isin([days[2], days[11], days[17], days[26]]) | (
        (t >= days[14] + pd.Timedelta(hours=9)) & (t < days[14] + pd.Timedelta(hours=15)))
    write("b1_missing_blocks", d.loc[~drop], key("b1_missing_blocks", "B1", "missing blocks: 4 whole days and a 6-hour "
                                                 "block removed", "accept", tier="T2", mapping=B1_MAP, meta=t2))
    d = B1.copy()
    dup = d.sample(frac=0.03, random_state=SEED)
    diff = d.sample(frac=0.005, random_state=SEED + 1).copy()
    diff["dc_power__346"] = diff["dc_power__346"] * 1.1
    d = pd.concat([d, dup, diff]).sort_values("measured_on", kind="stable")
    write("b1_duplicates", d, key("b1_duplicates", "B1", "duplicated rows: 3 % exact, 0.5 % with a different value",
                                  "accept", tier="T2", mapping=B1_MAP, meta=t2,
                                  note=f"{len(dup)} exact and {len(diff)} disagreeing duplicate rows injected"))
    d = B4.copy()
    d4 = _days(d)
    m = pd.to_datetime(d["measured_on"]).dt.normalize().isin(d4[5:10])
    d.loc[m, ["module_temp_1__4928", "ambient_temp__4927"]] = d.loc[m, ["ambient_temp__4927",
                                                                       "module_temp_1__4928"]].to_numpy()
    b4map = {"timestamp": ["measured_on"], "power": ["ac_power_total"], "irradiance": ["poa_irradiance__4924"],
             "module_temp": ["module_temp_1__4928"], "ambient_temp": ["ambient_temp__4927"]}
    b4meta = {"resolution_min": 1, "timezone_aware": False, "coordinates_in_file": False,
              "capacity_w": B4_META["capacity_w"], "channels_aggregated": True}
    write("b4_swapped_temps", d, key("b4_swapped_temps", "B4", "swapped columns: module and ambient temperature swapped "
                                     "on 5 days", "accept", tier="T2", mapping=b4map, meta=b4meta,
                                     repairs={"Module and ambient temperature swapped": "repaired"}))
    d = B1[["measured_on", "dc_power__346"]].copy()
    write("b1_power_only", d, key("b1_power_only", "B1", "power only: irradiance and temperature removed", "accept",
                                  tier="T0", mapping={"timestamp": ["measured_on"], "power": ["dc_power__346"]},
                                  meta={"resolution_min": 1, "timezone_aware": False, "coordinates_in_file": False}))
    d = B1.copy()
    shares = np.array([0.31, 0.33, 0.36])
    p = d.pop("dc_power__346")
    for i, s in enumerate(shares, start=1):
        d.insert(i, f"inv{i}_dc_power", (p * s).round(3))
    write("b1_multi_inverter", d, key("b1_multi_inverter", "B1", "multi-inverter: power split over 3 inverters, no "
                                      "total column", "accept", tier="T2",
                                      mapping={**B1_MAP, "power": ["dc_power_total"]},
                                      meta={**t2, "channels_aggregated": True}))
    d = B1.sample(frac=0.85, random_state=SEED).sort_index().copy()
    jit = pd.to_timedelta(rng.integers(-20, 21, len(d)), unit="s")
    d["measured_on"] = (pd.to_datetime(d["measured_on"]) + jit).dt.strftime("%Y-%m-%d %H:%M:%S")
    write("b1_irregular", d, key("b1_irregular", "B1", "irregular timestamps: 15 % of rows dropped, ±20 s jitter",
                                 "accept", tier="T2", mapping=B1_MAP, meta={**t2, "resolution_min": "irregular"}))
    # ---- energy instead of power
    d = B1.copy()
    p = d.pop("dc_power__346").clip(lower=0).fillna(0)
    d.insert(1, "energy_kwh", (p / 1000.0 / 60.0).cumsum().round(5))
    write("b1_cumulative_energy", d, key("b1_cumulative_energy", "B1", "energy instead of power: a cumulative kWh "
                                         "meter", "accept", tier="T2",
                                         mapping={**B1_MAP, "power": ["power_from_energy_W"]}, meta=t2))
    # ---- resolution and span
    d = B1.copy()
    d["measured_on"] = pd.to_datetime(d["measured_on"])
    hourly = d.set_index("measured_on").resample("60min").mean().reset_index()
    hourly["measured_on"] = hourly["measured_on"].dt.strftime("%Y-%m-%d %H:%M:%S")
    write("b1_hourly", hourly, key("b1_hourly", "B1", "hourly: the 1-min record as hourly means", "accept", tier="T2",
                                   mapping=B1_MAP, meta={**t2, "resolution_min": 60}))
    y2 = pd.read_csv(SRC / "system_2_2013.csv", usecols=B1_COLS)
    y1 = pd.read_csv(SRC / "system_2.csv", usecols=B1_COLS)
    write("b1_multi_year", pd.concat([y1, y2], ignore_index=True),
          key("b1_multi_year", "B1", "multi-year: May-June 2012 and May-June 2013 in one file", "accept", tier="T2",
              mapping=B1_MAP, meta=t2))
    # ---- formats (B2: 15-min)
    b2meta = {"resolution_min": 15, "timezone_aware": False, "coordinates_in_file": False,
              "capacity_w": B2_META["capacity_w"], "units": {"ambient_temp": "°F"}}
    write("b2_control", B2, key("b2_control", "B2", "none (control)", "accept", tier="T2", mapping=B2_MAP, meta=b2meta))
    buf = io.StringIO()
    B2.to_csv(buf, index=False, sep=";", decimal=",")
    write("b2_semicolon_decimal_comma", buf.getvalue().encode("utf-8"),
          key("b2_semicolon_decimal_comma", "B2", "format: ';' delimiter and decimal commas", "accept", tier="T2",
              mapping=B2_MAP, meta=b2meta))
    units = pd.DataFrame([{"measured_on": "", "ambient_temp_1_f__890": "°F", "ambient_temp_2_f__891": "°F",
                           "dc_power__889": "W", "poa_irradiance__888": "W/m2", "relative_humidity__892": "%"}])
    write("b2_units_row", pd.concat([units, B2.astype(object)], ignore_index=True),
          key("b2_units_row", "B2", "format: a units row under the header", "accept", tier="T2",
              mapping=B2_MAP, meta=b2meta,
              note="a chosen column matches when it is the keyed name, with or without the folded ' [unit]'"))
    long = B2.melt(id_vars="measured_on", var_name="variable", value_name="value").dropna(subset=["value"])
    write("b2_long_layout", long, key("b2_long_layout", "B2", "format: long layout (time, variable, value)", "accept",
                                      tier="T2", mapping=B2_MAP, meta=b2meta))
    d = B2.copy()
    d["measured_on"] = pd.to_datetime(d["measured_on"]).dt.strftime("%d/%m/%Y %H:%M")
    write("b2_day_first", d, key("b2_day_first", "B2", "format: day-first dates (dd/mm/yyyy)", "accept", tier="T2",
                                 mapping=B2_MAP, meta={**b2meta, "first_timestamp": str(B2["measured_on"].iloc[0])}))
    d = B2.copy()
    tt = pd.to_datetime(d.pop("measured_on"))
    d.insert(0, "Time", tt.dt.strftime("%H:%M"))
    d.insert(0, "Date", tt.dt.strftime("%Y-%m-%d"))
    write("b2_date_time_split", d, key("b2_date_time_split", "B2", "format: separate date and time columns", "accept",
                                       tier="T2", mapping={**B2_MAP, "timestamp": ["timestamp"]}, meta=b2meta))
    d = B2.copy()
    d["measured_on"] = (pd.to_datetime(d["measured_on"]).astype("int64") // 10**9)
    d = d.rename(columns={"measured_on": "unix_time"})
    write("b2_epoch", d, key("b2_epoch", "B2", "format: epoch seconds", "accept", tier="T2",
                             mapping={**B2_MAP, "timestamp": ["unix_time"]}, meta={**b2meta, "timezone_aware": True}))
    xbuf = io.BytesIO()
    with pd.ExcelWriter(xbuf, engine="openpyxl") as xw:
        pd.DataFrame({"README": ["Export of a PV monitoring system", "Columns: see Data sheet"]}).to_excel(
            xw, sheet_name="README", index=False)
        pre = pd.DataFrame([["Site export", None], ["Generated by logger", None], [None, None]])
        pre.to_excel(xw, sheet_name="Data", index=False, header=False)
        B2.to_excel(xw, sheet_name="Data", index=False, startrow=3)
    xbytes = xbuf.getvalue()
    write("b2_xlsx_readme_preamble", xbytes, key("b2_xlsx_readme_preamble", "B2", "format: workbook with a README sheet "
                                                 "and 3 preamble rows", "accept", tier="T2", mapping=B2_MAP,
                                                 meta=b2meta, fmt="xlsx"), ext="xlsx")
    write("b4_parquet", B4, key("b4_parquet", "B4", "format: Parquet", "accept", tier="T2", mapping=b4map,
                                meta=b4meta, fmt="parquet"), ext="parquet")
    # ---- refusals: files that are not a usable PV table
    write("refuse_empty", b"", key("refuse_empty", "-", "corrupt: empty file", "refuse", refusal="empty"))
    write("refuse_truncated_xlsx", xbytes[: int(len(xbytes) * 0.6)],
          key("refuse_truncated_xlsx", "B2", "corrupt: workbook truncated to 60 % of its bytes", "refuse",
              refusal="truncated or corrupt", fmt="xlsx"), ext="xlsx")
    write("refuse_binary_csv", rng.integers(0, 256, 20000, dtype=np.uint8).tobytes(),
          key("refuse_binary_csv", "-", "corrupt: random bytes named .csv", "refuse", refusal="binary"))
    write("refuse_one_column", ("value\n" + "\n".join(str(x) for x in range(200))).encode(),
          key("refuse_one_column", "-", "corrupt: a single column, no delimiter", "refuse", refusal="delimiter"))
    write("refuse_no_timestamp", B2.drop(columns=["measured_on"]),
          key("refuse_no_timestamp", "B2", "no timestamp column", "refuse", refusal="No parseable timestamp column"))
    write("refuse_no_power", B2.drop(columns=["dc_power__889"]),
          key("refuse_no_power", "B2", "no power or energy column", "refuse", refusal="No power or energy column"))
    KEYS.mkdir(parents=True, exist_ok=True)
    for j in OUT.glob("*.json"):
        shutil.copy2(j, KEYS / j.name)
    print(f"{len(list(OUT.glob('*.json')))} synthetic files with keys in {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
