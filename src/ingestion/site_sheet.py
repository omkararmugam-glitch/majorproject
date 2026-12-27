"""A workbook's site sheet: a two-column key / value sheet beside the data (``site_metadata``, ``site``, ``info``...).

Sheet choice picks ONE table by schema match; the other sheets were never looked at. This scans them for a key /
value sheet whose keys name site facts, ignoring case, separators and unit suffixes (``latitude_deg``, ``tilt_deg``,
``rated_capacity_w``, ``temperature_coefficient_pct_per_c``), and reads each one it recognises. Every value it
registers is marked ``read`` with the sheet and key it came from; a key it does not recognise is listed, not guessed.

Azimuth is stored in pvlib's convention (180 = south). A stated convention that puts south at 0 (Open-Meteo's) is
converted; with no convention stated the value is read as pvlib's and the record says so.
"""
from __future__ import annotations

import io
import re
from datetime import UTC, datetime

import pandas as pd

# canonical field -> accepted key names (normalised: lower case, no separators, unit tokens removed)
KEYS = {
    "latitude": ("lat", "latitude", "sitelatitude"),
    "longitude": ("lon", "lng", "long", "longitude", "sitelongitude"),
    "altitude_m": ("elevation", "altitude", "alt", "elev", "siteelevation", "sitealtitude", "heightasl"),
    "timezone": ("timezone", "tz", "timezonename", "sitetimezone", "zone"),
    "tilt": ("tilt", "surfacetilt", "arraytilt", "moduletilt", "paneltilt"),
    "azimuth": ("azimuth", "surfaceazimuth", "arrayazimuth", "moduleazimuth", "panelazimuth"),
    "azimuth_convention": ("azimuthconvention", "azimuthreference", "azimuthdefinition"),
    "nameplate_capacity_w": ("capacity", "ratedcapacity", "ratedpower", "nameplate", "nameplatecapacity",
                             "dccapacity", "systemsize", "pnom", "prated"),
    "module_technology": ("technology", "moduletechnology", "celltechnology", "moduletype"),
    "stated_temp_coefficient": ("temperaturecoefficient", "tempcoefficient", "gamma", "powertemperaturecoefficient",
                                "tempco", "pmaxtemperaturecoefficient"),
}
UNIT_TOKENS = {"deg", "degree", "degrees", "m", "masl", "w", "wp", "kw", "kwp", "mw", "mwp", "pct", "percent",
               "perc", "per", "c", "degc", "k", "pc"}
NUMERIC = {"latitude": (-90.0, 90.0), "longitude": (-180.0, 180.0), "altitude_m": (-500.0, 9000.0),
           "tilt": (0.0, 90.0), "azimuth": (0.0, 360.0), "nameplate_capacity_w": (1.0, 5e9),
           "stated_temp_coefficient": (-0.02, 0.0)}
MIN_KEYS = 2                     # fewer recognised keys than this: not a site sheet


def key_tokens(key) -> list[str]:
    return [t for t in re.split(r"[^0-9a-z]+", str(key).lower()) if t]


def canonical_key(key) -> tuple[str | None, list[str]]:
    """(field, unit tokens) for a sheet key; field None when the key names no site fact."""
    toks = key_tokens(key)
    units = []
    while len(toks) > 1 and toks[-1] in UNIT_TOKENS:
        units.insert(0, toks.pop())
    name = "".join(toks)
    for field, names in KEYS.items():
        if name in names:
            return field, units
    return None, units


def azimuth_to_pvlib(value: float, convention: str | None) -> tuple[float, str]:
    """(azimuth in pvlib's convention, how it was read). South = 0 conventions are turned to pvlib's 180 = south."""
    c = re.sub(r"\s+", "", str(convention or "").lower())
    # a whole number 0, never the 0 of "180 = south" (pvlib's own convention)
    south_zero = bool(re.search(r"(?<![0-9])0(deg|°)?=south", c) or re.search(r"south=0(?![0-9])", c)
                      or "openmeteo" in c or "open-meteo" in c)
    if south_zero:
        return (value + 180.0) % 360.0, f"stated convention '{convention}': south = 0, converted to pvlib's 180 = south"
    if convention:
        return value % 360.0, f"stated convention '{convention}': pvlib's (180 = south), taken as it is"
    return value % 360.0, "no convention stated: read as pvlib's (180 = south)"


def _kv_pairs(grid: pd.DataFrame) -> list[tuple] | None:
    g = grid.dropna(how="all").dropna(axis=1, how="all")
    if g.shape[1] < 2 or g.empty:
        return None
    pairs = [(k, v) for k, v in zip(g.iloc[:, 0], g.iloc[:, 1]) if pd.notna(k) and pd.notna(v)]
    return pairs or None


def parse_pairs(pairs: list[tuple], sheet: str) -> dict | None:
    """The recognised fields of one key / value sheet, validated; None when fewer than ``MIN_KEYS`` are recognised."""
    found, unknown, problems = {}, [], []
    for k, v in pairs:
        field, units = canonical_key(k)
        if field is None:
            unknown.append(str(k))
            continue
        if field in found:
            problems.append(f"'{k}' repeats {field}: the first value is kept")
            continue
        found[field] = {"raw": v, "key": str(k), "units": units}
    if len(found) < MIN_KEYS:
        return None
    fields = {}
    for field, f in found.items():
        v, how = f["raw"], f"sheet '{sheet}', key '{f['key']}'"
        if field in NUMERIC:
            x = pd.to_numeric(pd.Series([v]), errors="coerce").iloc[0]
            if pd.isna(x):
                problems.append(f"{f['key']} = {v!r} is not a number: not read")
                continue
            x = float(x)
            if field == "nameplate_capacity_w":
                scale = 1e6 if {"mw", "mwp"} & set(f["units"]) else 1e3 if {"kw", "kwp"} & set(f["units"]) else 1.0
                if scale != 1.0:
                    how += f" (× {scale:g}: the key names {'MW' if scale == 1e6 else 'kW'})"
                x *= scale
            if field == "stated_temp_coefficient" and ({"pct", "percent", "perc", "pc"} & set(f["units"])
                                                        or abs(x) > 0.05):
                x /= 100.0
                how += " (read as %/°C, stored as a fraction per °C)"
            lo, hi = NUMERIC[field]
            if not lo <= x <= hi:
                problems.append(f"{f['key']} = {v!r} is outside {lo:g} to {hi:g}: not read")
                continue
            fields[field] = {"value": x, "how": how}
        else:
            fields[field] = {"value": str(v).strip(), "how": how}
    if "azimuth" in fields:
        conv = (fields.get("azimuth_convention") or {}).get("value")
        az, why = azimuth_to_pvlib(fields["azimuth"]["value"], conv)
        fields["azimuth"].update(value=az, how=fields["azimuth"]["how"] + f"; {why}")
    if "timezone" in fields:
        from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
        try:
            z = ZoneInfo(fields["timezone"]["value"])
        except (ZoneInfoNotFoundError, ValueError):
            problems.append(f"timezone '{fields['timezone']['value']}' is not an IANA zone name: not read")
            fields.pop("timezone")
        else:
            jan = datetime(datetime.now(UTC).year, 1, 15, 12, tzinfo=z)
            std = (jan.utcoffset() - jan.dst()).total_seconds() / 3600.0
            fields["utc_offset_hours"] = {"value": std, "how": f"the standard offset of {z.key}"}
    return {"sheet": sheet, "fields": fields, "unrecognised": unknown, "problems": problems}


def read_site_sheet(data: bytes, filename: str, data_sheet: str | None) -> dict | None:
    """The first sheet other than the data table that reads as a site sheet, or None (and None for non-workbooks)."""
    from src.ingestion.sheets import _is_excel, is_documentation_name
    if not _is_excel(filename):
        return None
    try:
        with pd.ExcelFile(io.BytesIO(data)) as book:
            for name in book.sheet_names:
                if name == data_sheet:
                    continue
                # One extra row distinguishes a metadata sheet from a larger table.
                grid = book.parse(sheet_name=name, header=None, nrows=501)
                if len(grid) > 500 or (is_documentation_name(name) and grid.shape[1] < 2):
                    continue
                pairs = _kv_pairs(grid)
                out = parse_pairs(pairs, str(name)) if pairs else None
                if out:
                    return out
    except (ValueError, OSError):
        return None
    return None


def apply_site_sheet(site_id: str, sheet: dict) -> dict:
    """Register what the site sheet states, each field marked ``read`` with its sheet and key. A field a person
    edited is never overwritten; a fitted or inferred value is (the file states it)."""
    from src.registry import record_version, register_site, site_metadata
    meta = site_metadata(site_id)
    prov = meta.setdefault("field_provenance", {})
    before, after = {}, {}
    for field, f in sheet["fields"].items():
        if field == "azimuth_convention":
            continue
        if (prov.get(field) or {}).get("source") == "edited":
            continue
        before[field], after[field] = meta.get(field), f["value"]
        meta[field] = f["value"]
        prov[field] = {"value": f["value"], "source": "read", "method": f["how"], "replaced": prov.get(field)}
    if {"latitude", "longitude"} & set(after):
        meta["longitude_is_clock_longitude"] = False
    meta["site_sheet"] = {"sheet": sheet["sheet"], "unrecognised": sheet["unrecognised"],
                          "problems": sheet["problems"]}
    register_site(site_id, meta)
    if after:
        record_version(site_id, what="site sheet read", version=None,
                       why=f"the workbook's sheet '{sheet['sheet']}' states these fields", before=before, after=after)
    return after
