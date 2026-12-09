"""Canonical PV schema, alias tables and column-mapping proposal.

Every module downstream of ingestion speaks ONLY the canonical names below. A dataset's own
column names live in exactly two places: the alias table here (used to *propose* a mapping) and
the dataset's persisted :class:`ColumnMapping` (the user-confirmed answer).

==============  ======  ========
canonical       unit    required
==============  ======  ========
timestamp       local   yes
power           W       yes
irradiance      W/m²    yes
module_temp     °C      no
ambient_temp    °C      no
wind_speed      m/s     no
==============  ======  ========

Every other column is AUXILIARY: carried through cleaning for leakage detection and audit, never
used as a model feature.

``detect_schema`` proposes; it never silently proceeds. A canonical slot with more than one
plausible candidate (e.g. a file with both GHI and POA) is left UNASSIGNED and listed in
``ambiguities`` until :meth:`ColumnMapping.resolve` records the user's choice. A mapping whose
units need conversion, or that has open ambiguities, is not ``ready`` until confirmed.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- canonical schema
TIMESTAMP = "timestamp"
POWER = "power"
IRRADIANCE = "irradiance"
MODULE_TEMP = "module_temp"
AMBIENT_TEMP = "ambient_temp"
WIND_SPEED = "wind_speed"

CANONICAL: tuple[str, ...] = (TIMESTAMP, POWER, IRRADIANCE, MODULE_TEMP, AMBIENT_TEMP, WIND_SPEED)
REQUIRED: tuple[str, ...] = (TIMESTAMP, POWER, IRRADIANCE)
OPTIONAL: tuple[str, ...] = (MODULE_TEMP, AMBIENT_TEMP, WIND_SPEED)
# environmental inputs in the fixed model-feature order (order matters: it is the column order
# of every feature matrix, and so of every trained model)
ENV_COLUMNS: tuple[str, ...] = (IRRADIANCE, MODULE_TEMP, AMBIENT_TEMP, WIND_SPEED)
CANONICAL_UNITS: dict[str, str] = {TIMESTAMP: "datetime", POWER: "W", IRRADIANCE: "W/m²",
                                   MODULE_TEMP: "°C", AMBIENT_TEMP: "°C", WIND_SPEED: "m/s"}
DESCRIPTIONS: dict[str, str] = {
    TIMESTAMP: "observation time (local clock)", POWER: "measured DC/AC power (the target)",
    IRRADIANCE: "irradiance on the plane of array or horizontal", MODULE_TEMP: "module / cell temperature",
    AMBIENT_TEMP: "air temperature", WIND_SPEED: "wind speed"}

# --------------------------------------------------------------------------- alias table
# The ONLY place a dataset's own column vocabulary appears in code. Compared after
# ``normalize_name`` (case-insensitive, all punctuation and whitespace removed).
ALIASES: dict[str, tuple[str, ...]] = {
    TIMESTAMP: ("time", "timestamp", "datetime", "date_time", "dt", "measured_on", "local_time", "time_stamp",
                "timestamp_local", "date_and_time",
                "unix_time", "unix_timestamp", "epoch", "epoch_time", "epoch_s", "epoch_ms"),
    POWER: ("pmax", "p_max", "pdc", "p_ac", "power", "power_w", "output", "generation", "yield",
            # generic industry vocabulary (IEC 61724 / SunSpec-style names), not any one dataset's
            "ac_power", "dc_power", "pac", "p_dc", "active_power", "power_ac", "power_dc", "pv_power",
            "inverter_power", "total_power", "plant_power",
            # the plant total src.ingestion.channels writes when it sums inverter / string channels
            "ac_power_total", "dc_power_total", "power_total"),
    IRRADIANCE: ("gt", "g", "ghi", "poa", "poa_global", "irradiance", "insolation", "solar_radiation",
                 "shortwave_radiation", "radiation",
                 "poa_irradiance", "gti", "global_tilted_irradiance", "plane_of_array_irradiance",
                 "global_horizontal_irradiance", "irradiance_poa", "irradiance_ghi", "g_poa", "gpoa"),
    MODULE_TEMP: ("temp_mid_avg", "tmod", "module_temp", "cell_temp", "tcell", "panel_temp",
                  "module_temperature", "back_of_module_temp", "bom_temp", "cell_temperature", "temp_module",
                  "temperature_module", "temperature_cell", "temperature_backsheet", "backsheet_temp"),
    AMBIENT_TEMP: ("tamb", "ambient_temp", "air_temp", "temperature_2m", "temp_air",
                   "ambient_temperature", "air_temperature", "temp_ambient", "outdoor_temp",
                   "temperature_ambient", "temperature_air"),
    WIND_SPEED: ("ws", "wind_speed", "wind", "wind_speed_10m", "windspeed"),
}
# irradiance aliases that name a specific plane (used to explain an ambiguity to the user)
IRRADIANCE_PLANE: dict[str, str] = {"ghi": "horizontal (GHI)", "shortwaveradiation": "horizontal (GHI)",
                                    "poa": "plane of array (POA)", "poaglobal": "plane of array (POA)",
                                    "gt": "plane of array (tilted, Gt)"}


def normalize_name(name: Any) -> str:
    """Lower-case and strip every non-alphanumeric character: ``"Temp_Mid avg"`` -> ``"tempmidavg"``."""
    return re.sub(r"[^0-9a-z]", "", str(name).lower())


def _strip_unit_suffix(norm: str) -> str:
    """``powerkw`` -> ``power``, ``tambdegc`` -> ``tamb``: unit hints are read separately (src.units)."""
    return re.sub(r"(kwm2|wm2|kw|mw|w|degc|degf|degk|kmh|kph|mph|ms|c|f|k)$", "", norm)


_ALIAS_INDEX: dict[str, str] = {normalize_name(a): canon for canon, al in ALIASES.items() for a in al}


def base_name(name: Any) -> str:
    """The name without a logger's measurement id or an instrument index at its end: ``dc_power__346`` ->
    ``dc_power``, ``module_temp_1`` -> ``module_temp``, ``ambient_temp_1_f__890`` -> ``ambient_temp_f`` (an index
    before a unit suffix). A channel TOKEN inside the name (``inv1_ac_power``, ``dc_power_a1``) is not removed: a
    channel is not the plant (src.ingestion.channels)."""
    s = re.sub(r"\s*\[[^\]]*\]\s*$", "", str(name).strip())      # a unit folded in from a units row: "x [°F]"
    s = re.sub(r"__\d+$", "", s)
    return re.sub(r"(?<=[A-Za-z])_\d{1,2}(?=(_[A-Za-z]{1,4})?$)", "", s)


def bracket_unit(name: Any) -> Optional[str]:
    """The unit a units row folded into the name (``"x [°F]"`` -> ``"°F"``), else None."""
    m = re.search(r"\[([^\]]+)\]\s*$", str(name))
    return m.group(1).strip() if m else None


# words that qualify HOW a quantity was measured, never WHICH quantity: 'ac_power_metered_kw' is AC power in kW
QUALIFIER_TOKENS = ("metered", "measured", "meas", "net")


def _without_qualifiers(name: Any) -> str:
    toks = [x for x in re.split(r"[^0-9A-Za-z]+", str(name)) if x]
    kept = [x for x in toks if x.lower() not in QUALIFIER_TOKENS]
    return "_".join(kept) if len(kept) < len(toks) else str(name)


def exact_alias(name: Any) -> Optional[str]:
    """Canonical slot whose alias equals the column name (exactly, or after removing a unit suffix, or after removing
    a trailing measurement id / instrument index: ``base_name``, or after dropping a qualifier word such as
    'metered': ``QUALIFIER_TOKENS``)."""
    for cand in dict.fromkeys((str(name), base_name(name), _without_qualifiers(base_name(name)))):
        n = normalize_name(cand)
        if n in _ALIAS_INDEX:
            return _ALIAS_INDEX[n]
        s = _strip_unit_suffix(n)
        if s and s != n and s in _ALIAS_INDEX:
            return _ALIAS_INDEX[s]
    return None


def alias_match(name: Any) -> Optional[str]:
    """``exact_alias``, else the quantity read from the name's tokens (``token_match``)."""
    return exact_alias(name) or token_match(name)[0]


# --------------------------------------------------------------------------- names with unit / instrument tokens
# Logger and PVDAQ-style names put the quantity FIRST, then a unit, a location or an instrument id, in any order:
# 'module_temp_f_temp2', 'wind_speed_mph_windspeed', 'module_temp_south_f', 'irradiance_poa_o_2203',
# 'temperature_module_o_2206', 'ac_power_1_kwac'; or are only a unit and a statistic: 'w_avg', 'kw_mean'.
UNIT_TOKENS = {"f": "°F", "degf": "°F", "fahrenheit": "°F", "c": "°C", "degc": "°C", "celsius": "°C",
               "mph": "mph", "ms": "m/s", "mps": "m/s", "kmh": "km/h", "kph": "km/h",
               "w": "W", "watt": "W", "watts": "W", "wac": "W", "wdc": "W", "kw": "kW", "kwac": "kW", "kwdc": "kW",
               "kilowatt": "kW", "kilowatts": "kW", "mw": "MW", "wm2": "W/m²", "kwm2": "kW/m²"}
UNIT_STAT_TOKENS = ("avg", "mean", "inst")
_POWER_UNITS = ("W", "kW", "MW")


def _name_tokens(name: Any) -> list[str]:
    s = re.sub(r"([a-z])([A-Z])", r"\1_\2", base_name(name))
    toks = [x.lower() for x in re.split(r"[^0-9A-Za-z]+", s) if x]
    out, i = [], 0
    while i < len(toks):                                   # 'w_m2' / 'kw_m2' is one irradiance unit
        if toks[i] in ("w", "kw") and i + 1 < len(toks) and toks[i + 1] == "m2":
            out.append(toks[i] + "m2")
            i += 2
        else:
            out.append(toks[i])
            i += 1
    return out


def _is_id(tok: str) -> bool:
    """An instrument id / index / location letter, never a quantity word: '2203', 'o', '1', 'temp2'."""
    return tok.isdigit() or len(tok) == 1 or bool(re.fullmatch(r"[a-z]{0,6}\d+", tok))


def token_match(name: Any) -> tuple[Optional[str], Optional[str]]:
    """(canonical, unit stated by a token) for a name the exact alias match missed, else (None, None).

    The quantity is the LONGEST LEADING run of non-unit words that is an alias: two words or more ('module_temp',
    'irradiance_poa'), or one word followed only by ids ('irradiance_o_2203'). A single leading word followed by
    other words ('power_factor', 'time_zone') is not enough. A name made only of a power unit and a statistic word
    ('w_avg') is power in that unit. The unit is the one unit token in the name (none if several disagree)."""
    toks = _name_tokens(name)
    units = {UNIT_TOKENS[t] for t in toks if t in UNIT_TOKENS}
    unit = next(iter(units)) if len(units) == 1 else None
    words = [t for t in toks if t not in UNIT_TOKENS]
    for k in range(len(words), 0, -1):
        cand = normalize_name("".join(words[:k]))
        if cand not in _ALIAS_INDEX:
            continue
        if k == 1 and not all(_is_id(t) for t in words[1:]):
            continue
        return _ALIAS_INDEX[cand], unit
    if unit in _POWER_UNITS and words and all(t in UNIT_STAT_TOKENS for t in words):
        return POWER, unit
    return None, None


# --------------------------------------------------------------------------- mapping
@dataclass
class ColumnMapping:
    """Canonical -> source column assignment for ONE dataset, plus everything decided about it.

    Persisted per dataset (``data/processed/column_mapping.json`` for the bundled one) and per
    registered site (``artifacts/models/<site>/column_mapping.json``).

    Attributes:
        columns: ``{canonical: source column}`` for every assigned slot.
        units: ``{canonical: detected source unit}`` (canonical unit when no conversion is needed).
        conversions: one record per unit conversion, with the min/max/mean evidence that triggered it.
        evidence: ``{canonical: why this column was proposed}`` (plausibility statistics).
        ambiguities: ``{canonical: [candidate source columns]}`` still needing a user choice.
        choices: ``{canonical: {"chosen": col, "candidates": [...]}}`` — recorded resolutions.
        rejected: alias matches refused on implausible values, with the reason.
        auxiliary: source columns that are not canonical (audit / leakage only, never features).
        leakage: ``{source column: reason}`` from ``src.leakage.detect_leakage``.
        leakage_overrides: columns the user explicitly acknowledged as NOT leakage.
        confirmed: True once a person (or a reviewed, versioned config file) accepted the mapping.
        power_only: True when the file has no usable irradiance column and is taken as tier T0 (src.ingestion.tiers):
            irradiance is then not required, and every output that needs it is refused by the tier, never computed.
    """
    columns: dict[str, str] = field(default_factory=dict)
    units: dict[str, str] = field(default_factory=dict)
    conversions: list[dict] = field(default_factory=list)
    evidence: dict[str, dict] = field(default_factory=dict)
    ambiguities: dict[str, list[str]] = field(default_factory=dict)
    choices: dict[str, dict] = field(default_factory=dict)
    rejected: list[dict] = field(default_factory=list)
    auxiliary: list[str] = field(default_factory=list)
    leakage: dict[str, Any] = field(default_factory=dict)
    leakage_overrides: list[str] = field(default_factory=list)
    confirmed: bool = False
    source_name: Optional[str] = None
    power_only: bool = False

    # ---- queries -------------------------------------------------------------------------
    def source(self, canonical: str) -> Optional[str]:
        return self.columns.get(canonical)

    @property
    def missing_required(self) -> list[str]:
        return [c for c in REQUIRED if c not in self.columns and not (self.power_only and c == IRRADIANCE)]

    @property
    def missing_optional(self) -> list[str]:
        return [c for c in OPTIONAL if c not in self.columns]

    @property
    def needs_unit_confirmation(self) -> bool:
        return any(not c.get("confirmed") for c in self.conversions)

    @property
    def excluded_columns(self) -> list[str]:
        """Source columns excluded as suspected leakage (detected minus acknowledged overrides)."""
        return sorted(c for c in self.leakage if c not in self.leakage_overrides)

    @property
    def excluded_canonical(self) -> list[str]:
        """Canonical slots whose source column is excluded as leakage (removed from features)."""
        inv = {v: k for k, v in self.columns.items()}
        return [inv[c] for c in self.excluded_columns if c in inv]

    @property
    def ready(self) -> bool:
        """Usable for cleaning and training: required slots filled, nothing open, confirmed."""
        return (not self.missing_required and not self.ambiguities and not self.needs_unit_confirmation
                and self.confirmed)

    def blocking_reasons(self) -> list[str]:
        out = []
        if self.missing_required:
            out.append(f"required column(s) not mapped: {', '.join(self.missing_required)}")
        for canon, cands in self.ambiguities.items():
            out.append(f"{canon}: {len(cands)} plausible columns ({', '.join(cands)}) — choose one")
        for c in self.conversions:
            if not c.get("confirmed"):
                out.append(f"unit conversion for {c['canonical']} ({c['from_unit']} -> {c['to_unit']}) "
                           "needs confirmation")
        if not self.confirmed:
            out.append("mapping not yet confirmed")
        return out

    # ---- edits (each records the decision) -------------------------------------------------
    def resolve(self, canonical: str, column: Optional[str]) -> None:
        """Record the user's choice for an ambiguous (or any) slot; ``None`` leaves it unmapped."""
        cands = self.ambiguities.pop(canonical, None) or [self.columns.get(canonical)]
        self.choices[canonical] = {"chosen": column, "candidates": [c for c in cands if c]}
        if column is None:
            self.columns.pop(canonical, None)
        else:
            self.columns[canonical] = column
        self._refresh_auxiliary()

    def confirm_conversions(self) -> None:
        for c in self.conversions:
            c["confirmed"] = True

    def confirm(self) -> None:
        """Accept the mapping. Refuses while required slots or ambiguities are open."""
        if self.missing_required or self.ambiguities:
            raise ValueError("cannot confirm: " + "; ".join(self.blocking_reasons()[:-1]))
        self.confirmed = True

    def acknowledge_not_leakage(self, column: str) -> None:
        """Explicit, recorded override: the user states ``column`` is not leakage."""
        if column not in self.leakage:
            raise KeyError(f"{column!r} was not flagged as leakage")
        if column not in self.leakage_overrides:
            self.leakage_overrides.append(column)

    def _refresh_auxiliary(self, all_columns: Optional[list[str]] = None) -> None:
        cols = all_columns if all_columns is not None else (self.auxiliary + list(self.columns.values()))
        used = set(self.columns.values())
        seen = []
        for c in cols:
            if c not in used and c not in seen:
                seen.append(c)
        self.auxiliary = seen

    # ---- frame transforms --------------------------------------------------------------------
    def rename_to_canonical(self, df: pd.DataFrame) -> pd.DataFrame:
        """Rename mapped source columns to canonical names (values untouched; no unit conversion)."""
        inv = {src: canon for canon, src in self.columns.items()}
        if len(inv) < len(self.columns):          # one source in two slots: the rename would silently drop one slot
            dup = {s: [c for c, x in self.columns.items() if x == s] for s in inv if
                   sum(x == s for x in self.columns.values()) > 1}
            raise ValueError(f"one source column fills several slots {dup}: a mapping assigns each column once")
        targets = set(inv.values())
        clash = [c for c in df.columns if c in targets and c not in inv]
        if clash:
            raise ValueError(f"auxiliary column(s) {clash} already use a canonical name; rename them first")
        return df.rename(columns=inv)

    def rename_to_source(self, df: pd.DataFrame) -> pd.DataFrame:
        """Inverse of :meth:`rename_to_canonical` (used to persist files in the dataset's vocabulary)."""
        return df.rename(columns=dict(self.columns))

    # ---- persistence ---------------------------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ColumnMapping":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def save(self, path: Path) -> Path:
        from src.utils.io import save_json
        return save_json(self.to_dict(), path)

    @classmethod
    def load(cls, path: Path) -> "ColumnMapping":
        from src.utils.io import load_json
        return cls.from_dict(load_json(path))

    def same_assignment(self, other: "ColumnMapping") -> bool:
        return self.columns == other.columns and self.units == other.units


# --------------------------------------------------------------------------- detection
def _stats(s: pd.Series) -> dict:
    v = pd.to_numeric(s, errors="coerce")
    fin = v[np.isfinite(v)]
    if fin.empty:
        return {"n": 0}
    return {"n": int(fin.size), "min": float(fin.min()), "max": float(fin.max()), "mean": float(fin.mean()),
            "null_frac": float(1 - fin.size / max(len(s), 1))}


def _timestamp_check(s: pd.Series) -> tuple[bool, dict]:
    if pd.api.types.is_datetime64_any_dtype(s):
        parsed = s
    else:
        parsed = pd.to_datetime(s, errors="coerce")
    ok_frac = float(parsed.notna().mean()) if len(s) else 0.0
    ev = {"parseable_frac": ok_frac}
    if parsed.notna().any():
        ev |= {"min": str(parsed.min()), "max": str(parsed.max())}
    return ok_frac >= 0.95, ev


_DECIMAL_COMMA = re.compile(r"^[-+]?\d+,\d+([eE][-+]?\d+)?$")


def numeric_view(series: pd.Series) -> pd.Series:
    """The column as numbers FOR THE MAPPING'S PLAUSIBILITY CHECK ONLY: a text column written with decimal commas
    ('49,9') is read with a point when most of its non-empty values have that form, unless every one of them has
    exactly three digits after the comma (then each could be a thousands group). The intake's decimal-comma repair converts the data itself, with its own test and ledger entry; this only
    keeps such a column from being rejected as 'not numeric' before that repair runs."""
    if pd.api.types.is_numeric_dtype(series) or not len(series):
        return series
    txt = series.astype("string").str.strip()
    nonempty = txt[txt.notna() & (txt != "")]
    if not len(nonempty) or pd.to_numeric(nonempty, errors="coerce").notna().mean() > 0.95:
        return series
    dec = nonempty.str.match(_DECIMAL_COMMA)
    if dec.mean() < 0.5 or nonempty[dec].str.split(",").str[1].str.len().eq(3).all():
        return series                       # every value '1,234'-shaped could be a thousands group: not read
    return pd.to_numeric(txt.str.replace(",", ".", regex=False), errors="coerce")


def plausibility(canonical: str, series: pd.Series, name: str) -> dict:
    """Is this column's content plausible for ``canonical``, in canonical or a convertible unit?

    Returns ``{"ok": bool, "unit": detected source unit or None, "reason": str, "stats": {...}}``.
    Unit detection itself lives in ``src.units.detect_unit``.
    """
    if canonical == TIMESTAMP:
        ok, ev = _timestamp_check(series)
        return {"ok": ok, "unit": "datetime" if ok else None, "stats": ev,
                "reason": "parseable timestamps" if ok else f"only {ev['parseable_frac']:.0%} parse as dates"}
    series = numeric_view(series)
    if not (pd.api.types.is_numeric_dtype(series) or pd.to_numeric(series, errors="coerce").notna().mean() > 0.95):
        return {"ok": False, "unit": None, "stats": {}, "reason": "not numeric"}
    from src.units import detect_unit
    d = detect_unit(canonical, series, name)
    return {"ok": d.unit is not None, "unit": d.unit, "stats": d.stats, "reason": d.reason,
            "certain": d.certain}


def detect_schema(df: pd.DataFrame, source_name: Optional[str] = None) -> ColumnMapping:
    """Propose a canonical mapping for ``df``. Never confirms it.

    For each column: alias match (case/punctuation-insensitive, unit suffix tolerated) ->
    plausibility check of the values (``plausibility``). A slot with exactly one plausible
    candidate is assigned; with several it goes to ``ambiguities``; implausible alias matches go
    to ``rejected`` with the reason. Detected unit conversions are listed in ``conversions``
    (unconfirmed). Leakage is NOT run here (it needs the power column resolved): call
    ``src.leakage.annotate_mapping`` once the mapping is complete.
    """
    from src.units import conversion_record
    m = ColumnMapping(source_name=source_name)
    candidates: dict[str, list[tuple[str, dict]]] = {c: [] for c in CANONICAL}
    for col in df.columns:
        canon = alias_match(col)
        if canon is None:
            continue
        p = plausibility(canon, df[col], str(col))
        if p["ok"]:
            candidates[canon].append((col, p))
        else:
            m.rejected.append({"column": col, "canonical": canon, "reason": p["reason"], "stats": p["stats"]})
    for canon, cands in candidates.items():
        # a name matched only by its tokens fills a GAP: beside an exact alias match it does not compete (pvdaq_1418:
        # the plant's 'ac_power' and three inverter channels 'ac_power_<n>_kwac'; the channels are not the plant)
        exact = [(c, p) for c, p in cands if exact_alias(c) == canon]
        if exact and len(exact) < len(cands):
            m.choices.setdefault("_token_matches_not_used", {"chosen": None, "candidates": []})["candidates"] += [
                {"field": canon, "column": c} for c, p in cands if exact_alias(c) != canon]
            candidates[canon] = cands = exact
        if len(cands) == 1:
            col, p = cands[0]
            m.columns[canon] = col
            m.units[canon] = p["unit"]
            m.evidence[canon] = {"source": col, "matched_alias": normalize_name(col), "reason": p["reason"],
                                 "stats": p["stats"]}
            rec = conversion_record(canon, col, p["unit"], p["stats"], p.get("certain", True), p["reason"])
            if rec:
                m.conversions.append(rec)
        elif len(cands) > 1:
            m.ambiguities[canon] = [c for c, _ in cands]
            m.evidence[canon] = {"candidates": {c: {"reason": p["reason"], "stats": p["stats"], "unit": p["unit"],
                                                    "plane": IRRADIANCE_PLANE.get(normalize_name(c))}
                                                for c, p in cands}}
    m._refresh_auxiliary(list(df.columns))
    return m


def apply_choice_units(m: ColumnMapping, df: pd.DataFrame, canonical: str) -> None:
    """After :meth:`ColumnMapping.resolve`, (re)derive the unit + conversion for that slot."""
    from src.units import conversion_record
    m.conversions = [c for c in m.conversions if c["canonical"] != canonical]
    m.units.pop(canonical, None)
    col = m.columns.get(canonical)
    if col is None:
        return
    p = plausibility(canonical, df[col], str(col))
    m.units[canonical] = p["unit"]
    m.evidence[canonical] = {"source": col, "reason": p["reason"], "stats": p["stats"], "chosen_by_user": True}
    rec = conversion_record(canonical, col, p["unit"], p["stats"], p.get("certain", True), p["reason"])
    if rec:
        m.conversions.append(rec)


def to_canonical(df: pd.DataFrame, mapping: ColumnMapping) -> tuple[pd.DataFrame, list[dict]]:
    """Rename to canonical names and apply the mapping's unit conversions.

    Refuses an unready mapping (unconfirmed, ambiguous, unconfirmed conversions, or missing a
    required column): a 1000x unit error must never reach training silently.

    Returns:
        ``(canonical_frame, conversion_log)`` — auxiliary columns keep their source names.
    """
    from src.units import apply_conversions
    if not mapping.ready:
        raise ValueError("column mapping is not ready: " + "; ".join(mapping.blocking_reasons()))
    missing = [s for s in mapping.columns.values() if s not in df.columns]
    if missing:
        raise ValueError(f"mapped source column(s) absent from the data: {missing}")
    out = mapping.rename_to_canonical(df)
    out, log = apply_conversions(out, mapping)
    return out, log


def present_env(df_or_columns) -> tuple[str, ...]:
    """Environmental canonical columns present, in model-feature order."""
    cols = set(df_or_columns.columns if hasattr(df_or_columns, "columns") else df_or_columns)
    return tuple(c for c in ENV_COLUMNS if c in cols)
