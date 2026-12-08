"""Several inverters, strings or meters in one file: find the channels of one power quantity and aggregate them.

A plant export often carries one column per inverter (``inv1_ac_power``, ``inv2_ac_power`` ...) or per string
(``dc_power_a1`` ... ``dc_power_c2``), with or without a plant total. The target of a site model is the PLANT's power,
so:

* the channels of one quantity are found BY NAME (the same name with only a channel token different: a number, or a
  letter and a number), and only when they are numeric and on the same unit;
* a stated total (a column with the quantity's name and no channel token) is kept as the target; its agreement with the
  channels' sum is measured and reported (median relative difference against ``CFG.CHANNEL_TOTAL_RTOL``), never
  silently trusted or overwritten;
* with no stated total, the channels are summed into ``<quantity>_total`` (a row is summed only when every channel has
  a value there; a row with a channel missing is left null and counted, never summed short);
* the channel columns stay in the frame: the leakage check excludes them from the features (their sum reconstructs the
  target), and the record names them.

Only power quantities are aggregated (a sum of temperatures or voltages is meaningless). Nothing here reads a value
from another dataset; the vocabulary is the power alias table in ``src.schema`` plus generic channel words.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Optional

import pandas as pd

from src.config import CFG
from src.schema import POWER, alias_match, normalize_name

# a channel token: inv1, inverter_2, string3, str_4, mppt1, array2, block1, meter_1, unit3, or a letter+digit like a1
_CHANNEL_WORD = r"(?:inv|inverter|string|str|mppt|array|block|meter|unit|channel|ch|combiner|cb)"
_TOKEN = re.compile(rf"(?:^|_)(?P<tok>{_CHANNEL_WORD}_?\d+|[a-z]\d{{1,2}})(?=_|$)", re.I)
_TRAILING_ID = re.compile(r"__\d+$")            # a logger's measurement id after a double underscore (``dc_power__346``)
POWER_WORDS = ("power", "pac", "pdc", "pmax", "watts", "kw")


@dataclass
class ChannelGroup:
    quantity: str                       # the shared name without the channel token, e.g. "ac_power"
    channels: list                      # the channel columns
    total: Optional[str]                # the stated total column, if the file has one
    action: str                         # "summed" | "total kept" | "total kept (disagrees)"
    new_column: Optional[str] = None
    rows_summed: int = 0
    rows_left_null: int = 0             # a channel was missing on that row: not summed short
    total_agreement: Optional[float] = None   # median |total - sum| / sum over rows where both exist
    detail: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ChannelRecord:
    groups: list = field(default_factory=list)

    @property
    def aggregated(self) -> bool:
        return any(g.action == "summed" for g in self.groups)

    def to_dict(self) -> dict:
        return {"groups": [g.to_dict() for g in self.groups]}


def _base(col: str) -> str:
    return _TRAILING_ID.sub("", str(col).strip())


def _quantity_and_token(col: str) -> Optional[tuple[str, str]]:
    """('ac_power', 'inv1') for 'inv1_ac_power__4207'; None when the name has no channel token."""
    name = _base(col).lower()
    name = re.sub(r"[^0-9a-z]+", "_", name).strip("_")
    m = None
    for m in _TOKEN.finditer(name):
        pass                                  # the LAST token: 'dc_power_a1' -> a1, 'inv1_ac_power' -> inv1
    if m is None:
        return None
    qty = (name[:m.start("tok")] + name[m.end("tok"):]).strip("_")
    qty = re.sub(r"_+", "_", qty)
    return (qty, m.group("tok")) if qty else None


def _is_power_quantity(qty: str) -> bool:
    n = normalize_name(qty)
    if alias_match(qty) == POWER:
        return True
    # a voltage, current, energy or temperature is never summed as power
    if any(w in n for w in ("volt", "current", "amp", "energy", "kwh", "wh", "temp", "freq", "factor", "reactive",
                            "apparent", "var")):
        return False
    return any(w in n for w in POWER_WORDS)


def find_groups(df: pd.DataFrame) -> list[tuple[str, list[str], Optional[str]]]:
    """[(quantity, channel columns, stated total or None)] for every power quantity with at least two channels."""
    numeric = [c for c in df.columns if pd.to_numeric(df[c], errors="coerce").notna().mean() >= CFG.INTAKE_NUMERIC_SHARE]
    by_qty: dict[str, list[str]] = {}
    for c in numeric:
        qt = _quantity_and_token(str(c))
        if qt and _is_power_quantity(qt[0]):
            by_qty.setdefault(qt[0], []).append(str(c))
    plain = {re.sub(r"[^0-9a-z]+", "_", _base(c).lower()).strip("_"): str(c) for c in numeric
             if _quantity_and_token(str(c)) is None}
    out = []
    for qty, cols in by_qty.items():
        if len(cols) < 2:
            continue
        out.append((qty, sorted(cols, key=str), plain.get(qty)))
    return out


def aggregate(df: pd.DataFrame) -> tuple[pd.DataFrame, ChannelRecord]:
    """Add a summed total for each channel group with no stated total; measure a stated total against its channels."""
    rec = ChannelRecord()
    out = df
    for qty, cols, total in find_groups(df):
        vals = out[cols].apply(pd.to_numeric, errors="coerce")
        complete = vals.notna().all(axis=1)
        s = vals.sum(axis=1, min_count=len(cols)).where(complete)
        g = ChannelGroup(quantity=qty, channels=cols, total=total, action="summed")
        if total is not None:
            t = pd.to_numeric(out[total], errors="coerce")
            both = complete & t.notna() & (s.abs() > 0)
            rel = ((t - s).abs() / s.abs())[both]
            g.total_agreement = float(rel.median()) if len(rel) else None
            agrees = g.total_agreement is not None and g.total_agreement <= CFG.CHANNEL_TOTAL_RTOL
            g.action = "total kept" if agrees else "total kept (disagrees)"
            g.detail = (f"'{total}' is the plant total; {len(cols)} channels ({', '.join(cols)}) "
                        + (f"agree with it (median relative difference {g.total_agreement:.3f} <= "
                           f"{CFG.CHANNEL_TOTAL_RTOL})" if agrees else
                           "could not be compared with it" if g.total_agreement is None else
                           f"DISAGREE with it (median relative difference {g.total_agreement:.3f} > "
                           f"{CFG.CHANNEL_TOTAL_RTOL}): the total is kept as stated and the disagreement reported"))
        else:
            name = f"{qty}_total"
            while name in out.columns:
                name += "_"
            out = out.copy() if out is df else out
            out[name] = s.to_numpy(float)
            g.new_column, g.rows_summed, g.rows_left_null = name, int(complete.sum()), int((~complete).sum())
            g.detail = (f"no plant total in the file: '{name}' = sum of {len(cols)} channels ({', '.join(cols)}); "
                        f"{g.rows_summed:,} rows summed, {g.rows_left_null:,} left null because a channel was missing "
                        "(never summed short)")
        rec.groups.append(g)
    return out, rec


def drop_channel_power_candidates(columns: list[str], rec: ChannelRecord) -> set[str]:
    """Channel columns of an aggregated (or totalled) quantity: never the plant target themselves."""
    return {c for g in rec.groups for c in g.channels if c in columns}


def summary_lines(rec: ChannelRecord) -> list[str]:
    return [g.detail for g in rec.groups]


def plant_power_columns(rec: ChannelRecord) -> list[str]:
    """The plant-level power columns the channel step produced or confirmed, newest first."""
    return [g.new_column or g.total for g in rec.groups if (g.new_column or g.total)]
