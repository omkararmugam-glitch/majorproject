"""Which table in an upload is the data: the right sheet of a workbook, and the header row of a sheet or CSV.

Position means nothing: real exports carry cover sheets, notes tabs and preamble rows. So:

1. Each sheet's header row is found BY CONTENT: the row (among the first ``HEADER_SEARCH_ROWS``) whose cells match the
   most canonical column aliases (``src.schema.alias_match``). Ties go to the earliest such row.
2. Each sheet is scored by how well its columns map to the canonical schema: one point per optional canonical field
   with a matching column, two per required field (timestamp, power, irradiance).
3. Ties are broken by usable row count (rows whose timestamp parses and whose mapped numeric columns hold a value).
4. A sheet named like documentation (readme, notes, legend, metadata, info, about, key, dictionary) is skipped unless
   no other sheet scores.
5. The best is picked and the reason stated. A workbook where no sheet maps is refused, naming every sheet tried and
   its score; detection never runs against a one-column readme.

Formats: CSV (any of , ; tab | as delimiter, UTF-8 or a Windows code page), XLSX / XLSM workbooks (every sheet scored),
Parquet. A legacy .xls needs ``xlrd``; without it the file is refused with that reason. Before scoring, a file that
cannot be a table is refused with a SPECIFIC reason (``UnreadableFile``): empty, not the format its name says, a
truncated archive, binary content in a text file, no delimiter, no rows.

After the table is chosen (``tidy``): a units row under the header becomes part of the column names (``Power [kW]``),
a long layout (time, variable, value) is pivoted wide, separate date and time columns are combined, day-first dates
(a first field above 12) are read day-first, epoch seconds / milliseconds become UTC times, and several inverters or
strings of one power quantity are aggregated (``src.ingestion.channels``). Each step is recorded in ``Choice.notes``.
A CSV over ``CFG.LARGE_FILE_BYTES`` is read in chunks of ``CFG.READ_CHUNK_ROWS``; only its first ``CFG.SNIFF_LINES``
lines are used to find the header and score the table.

Nothing here reads a value from another dataset; the only vocabulary is the alias table in ``src.schema``.
"""
from __future__ import annotations

import csv
import io
import re
import zipfile
from dataclasses import asdict, dataclass, field
from typing import Optional

import pandas as pd

from src.schema import CANONICAL, REQUIRED, TIMESTAMP, alias_match

DOC_WORDS = ("readme", "notes", "note", "legend", "metadata", "info", "about", "key", "dictionary")


class UnreadableFile(ValueError):
    """The upload cannot be read as a table at all; the message says exactly why (never a raw parser traceback)."""


class NoSheetMaps(ValueError):
    """No sheet of the workbook (or no row of the CSV) maps to the canonical schema."""

    def __init__(self, message: str, tried: list["SheetScore"]):
        super().__init__(message)
        self.tried = tried


@dataclass
class SheetScore:
    sheet: Optional[str]
    score: int
    header_row: int                      # 0-based row of the file holding the column names
    matched: dict = field(default_factory=dict)       # canonical -> [column names]
    usable_rows: int = 0
    rows: int = 0
    columns: int = 0
    documentation_name: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def is_documentation_name(name: Optional[str]) -> bool:
    if not name:
        return False
    low = str(name).lower()
    if "readme" in low or "read_me" in low or "read me" in low:
        return True
    return any(t in DOC_WORDS for t in re.split(r"[^a-z0-9]+", low) if t)


def find_header_row(grid: pd.DataFrame, search_rows: Optional[int] = None) -> tuple[int, int]:
    """(row index, alias hits) of the row that looks most like a header; (0, 0) when no row matches anything."""
    from src.config import CFG
    n = min(len(grid), search_rows or CFG.HEADER_SEARCH_ROWS)
    best, hits_best = 0, 0
    for r in range(n):
        hits = len({alias_match(v) for v in grid.iloc[r].tolist() if isinstance(v, str) and alias_match(v)})
        if hits > hits_best:
            best, hits_best = r, hits
    return best, hits_best


def _frame(grid: pd.DataFrame, header_row: int) -> pd.DataFrame:
    """The grid as a table whose columns are the cells of ``header_row``; empty columns and rows dropped."""
    names = [str(v).strip() if not (isinstance(v, float) and v != v) and v is not None else f"unnamed_{i}"
             for i, v in enumerate(grid.iloc[header_row].tolist())]
    seen: dict[str, int] = {}
    uniq = []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        uniq.append(n if seen[n] == 1 else f"{n}.{seen[n] - 1}")
    body = grid.iloc[header_row + 1:].copy()
    body.columns = uniq
    body = body.dropna(axis=0, how="all").reset_index(drop=True)
    # a NAMED empty column stays (intake reports it as a defect); only unnamed empty padding goes
    body = body.loc[:, [c for c in body.columns if not (c.startswith("unnamed_") and body[c].isna().all())]]
    return body.infer_objects()


def score_table(df: pd.DataFrame, sheet: Optional[str], header_row: int) -> SheetScore:
    matched: dict[str, list[str]] = {}
    for c in df.columns:
        canon = alias_match(c)
        if canon:
            matched.setdefault(canon, []).append(str(c))
    score = sum(2 if c in REQUIRED else 1 for c in matched)
    usable = 0
    if TIMESTAMP in matched and len(df):
        t = pd.to_datetime(df[matched[TIMESTAMP][0]], errors="coerce", format="mixed")
        numeric = [pd.to_numeric(df[cols[0]], errors="coerce") for canon, cols in matched.items() if canon != TIMESTAMP]
        ok = t.notna()
        if numeric:
            ok &= pd.concat(numeric, axis=1).notna().any(axis=1)
        usable = int(ok.sum())
    return SheetScore(sheet=sheet, score=score, header_row=header_row, matched=matched, usable_rows=usable,
                      rows=len(df), columns=len(df.columns), documentation_name=is_documentation_name(sheet))


def _choose(scores: list[SheetScore]) -> tuple[SheetScore, str]:
    def rank(s: SheetScore):
        return (s.score, s.usable_rows)
    data = [s for s in scores if not s.documentation_name and s.score > 0]
    pool = data or [s for s in scores if s.score > 0]
    if not pool:
        tried = "; ".join(f"'{s.sheet}' score {s.score}" for s in scores)
        raise NoSheetMaps(f"No sheet maps to the canonical schema ({', '.join(CANONICAL)}). Sheets tried: {tried}. "
                          "A sheet needs column names such as a timestamp, power and irradiance.", scores)
    best = max(pool, key=rank)
    ties = [s for s in pool if s.score == best.score and s is not best]
    fields = ", ".join(best.matched)
    why = f"score {best.score} ({fields})"
    if ties:
        why += (f"; tied on score with {', '.join(repr(s.sheet) for s in ties)}, chosen for more usable rows "
                f"({best.usable_rows:,} against {', '.join(f'{s.usable_rows:,}' for s in ties)})")
    skipped = [s for s in scores if s.documentation_name]
    if skipped and data:
        why += "; skipped as documentation: " + ", ".join(f"'{s.sheet}' (score {s.score})" for s in skipped)
    elif skipped and not data:
        why += "; only documentation-named sheets scored, so the best of those is used"
    if best.header_row:
        why += f"; header found on row {best.header_row + 1}, {best.header_row} preamble row(s) skipped"
    return best, why


@dataclass
class Choice:
    frame: pd.DataFrame
    chosen: SheetScore
    why: str
    tried: list[SheetScore]
    notes: list = field(default_factory=list)          # every reading step applied after the choice (``tidy``)
    format: str = ""
    channels: dict = field(default_factory=dict)       # src.ingestion.channels record
    site_sheet: Optional[dict] = None                   # another sheet's key / value site facts (src.ingestion.site_sheet)

    def summary(self) -> dict:
        return {"sheet": self.chosen.sheet, "header_row": self.chosen.header_row, "why": self.why,
                "tried": [s.to_dict() for s in self.tried], "notes": list(self.notes), "format": self.format,
                "channels": self.channels, "site_sheet": self.site_sheet}


# --------------------------------------------------------------------------- format and integrity
TEXT_EXT = (".csv", ".txt", ".tsv", ".dat")
EXCEL_EXT = (".xlsx", ".xlsm")
SUPPORTED_EXT = TEXT_EXT + EXCEL_EXT + (".xls", ".parquet", ".pq")


def file_format(filename: str) -> str:
    low = filename.lower()
    if low.endswith(EXCEL_EXT):
        return "xlsx"
    if low.endswith(".xls"):
        return "xls"
    if low.endswith((".parquet", ".pq")):
        return "parquet"
    if low.endswith(TEXT_EXT):
        return "csv"
    return "unknown"


def check_readable(data: bytes, filename: str) -> str:
    """The format, or ``UnreadableFile`` with the specific reason the bytes cannot be that format."""
    fmt = file_format(filename)
    if fmt == "unknown":
        ext = ("." + filename.rsplit(".", 1)[-1]) if "." in filename else "(no extension)"
        raise UnreadableFile(f"'{ext}' is not a supported format: upload CSV (.csv, .txt, .tsv), Excel (.xlsx, .xlsm) "
                             "or Parquet (.parquet)")
    if not data:
        raise UnreadableFile("the file is empty (0 bytes)")
    if not data.strip(b" \t\r\n\x00"):
        raise UnreadableFile(f"the file holds only whitespace ({len(data)} bytes) and no table")
    if fmt == "xlsx":
        if not data.startswith(b"PK"):
            hint = " It looks like text: was a CSV renamed to .xlsx?" if _looks_text(data) else ""
            raise UnreadableFile("not a valid .xlsx workbook: an .xlsx file is a ZIP archive and this one is not." + hint)
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                bad = z.testzip()
                names = set(z.namelist())
        except zipfile.BadZipFile as exc:
            raise UnreadableFile(f"the .xlsx archive is truncated or corrupt ({exc}): download or export it again") from None
        if bad is not None:
            raise UnreadableFile(f"the .xlsx archive is corrupt: its member '{bad}' fails its checksum")
        if "xl/workbook.xml" not in names:
            raise UnreadableFile("the ZIP archive holds no workbook (xl/workbook.xml is missing): it is not an Excel file")
    elif fmt == "xls":
        if not data.startswith(b"\xd0\xcf\x11\xe0"):
            raise UnreadableFile("not a valid legacy .xls workbook (no OLE2 signature)")
        try:
            import xlrd  # noqa: F401
        except ImportError:
            raise UnreadableFile("legacy .xls workbooks need the xlrd reader, which is not installed here: save the "
                                 "file as .xlsx or .csv and upload it again") from None
    elif fmt == "parquet":
        if not (data[:4] == b"PAR1" and data[-4:] == b"PAR1"):
            raise UnreadableFile("not a valid Parquet file: the PAR1 signature is missing at its "
                                 + ("start" if data[:4] != b"PAR1" else "end (the file is truncated)"))
    else:
        head = data[:65536]
        ctrl = sum(b < 9 or 13 < b < 32 or b == 127 for b in head)   # bytes no text table contains
        if data.count(b"\x00") > 0.01 * len(data) or ctrl > 0.05 * len(head):
            raise UnreadableFile("binary content in a text file (NUL or control bytes): this is not a CSV; if it is a workbook, "
                                 "upload it with its .xlsx extension")
        text, _ = decode(data[:200000])
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if len(lines) < 2:
            raise UnreadableFile(f"the file has {len(lines)} non-empty line(s): a table needs a header and at least "
                                 "one row")
        if all(len(r) <= 1 for r in csv.reader(lines[:500], delimiter=_delimiter(data))):
            raise UnreadableFile("no delimiter (, ; tab |) splits its lines into columns: it is not a delimited table")
    return fmt


def _looks_text(data: bytes) -> bool:
    head = data[:4096]
    return bool(head) and head.count(b"\x00") == 0 and sum(32 <= b < 127 or b in (9, 10, 13) for b in head) > 0.95 * len(head)


def decode(data: bytes) -> tuple[str, str]:
    """(text, encoding): UTF-8 (with or without BOM) when it decodes cleanly, else Windows-1252 (stated)."""
    try:
        return data.decode("utf-8-sig"), "utf-8"
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace"), "cp1252"


def _sniff_text(data: bytes) -> str:
    text, _ = decode(data[:4_000_000])
    return "\n".join(text.splitlines()[:CFG_SNIFF()])


def CFG_SNIFF() -> int:  # noqa: N802  (a function so a test can lower CFG.SNIFF_LINES)
    from src.config import CFG
    return CFG.SNIFF_LINES


# --------------------------------------------------------------------------- units row
UNIT_TOKENS = {"w", "kw", "mw", "wp", "kwp", "w/m2", "w/m²", "wm2", "w/m^2", "kw/m2", "kw/m²", "°c", "degc", "c", "deg c",
               "°f", "degf", "f", "k", "kelvin", "m/s", "ms", "km/h", "kmh", "mph", "%", "kwh", "wh", "mwh", "v", "a",
               "hz", "deg", "°", "pa", "hpa", "mbar", "-", "mm", "s"}


def _unit_text(v) -> Optional[str]:
    if v is None or (isinstance(v, float) and v != v):
        return None
    t = str(v).strip().strip("[]()").strip()
    return t if t.lower() in UNIT_TOKENS else None


def is_units_row(row: list) -> bool:
    """A row of unit labels under the header: at least half its filled cells are unit tokens and none is a number."""
    filled = [v for v in row if v is not None and not (isinstance(v, float) and v != v) and str(v).strip()]
    if len(filled) < 2:
        return False
    if any(_is_number(v) for v in filled):
        return False
    return sum(_unit_text(v) is not None for v in filled) >= 0.5 * len(filled)


def _is_number(v) -> bool:
    if isinstance(v, (int, float)):
        return True
    try:
        float(str(v).replace(",", "."))
        return True
    except ValueError:
        return False


def _with_units(names: list[str], units: list) -> list[str]:
    out = []
    for n, u in zip(names, units):
        ut = _unit_text(u)
        out.append(f"{n} [{ut}]" if ut and ut not in ("-",) and ut.lower() not in str(n).lower() else n)
    return out


# --------------------------------------------------------------------------- grids
def _table_from_grid(grid: pd.DataFrame, sheet: Optional[str]) -> tuple[pd.DataFrame, SheetScore]:
    if grid.empty:
        return pd.DataFrame(), SheetScore(sheet=sheet, score=0, header_row=0,
                                          documentation_name=is_documentation_name(sheet))
    r, _ = find_header_row(grid)
    g = grid
    if r + 1 < len(grid) and is_units_row(grid.iloc[r + 1].tolist()):
        g = grid.copy()
        g.iloc[r] = _with_units([str(v) for v in grid.iloc[r].tolist()], grid.iloc[r + 1].tolist())
        g = g.drop(index=grid.index[r + 1]).reset_index(drop=True)
    df = _frame(g, r)
    return df, score_table(df, sheet, r)


def _csv_grid(data: bytes) -> pd.DataFrame:
    text = _sniff_text(data)
    rows = list(csv.reader(io.StringIO(text), delimiter=_delimiter(data)))
    width = max((len(r) for r in rows), default=0)
    grid = pd.DataFrame([r + [None] * (width - len(r)) for r in rows])
    return grid.replace("", None)


def _delimiter(data: bytes) -> str:
    """The delimiter that splits the most lines into the same number (> 1) of fields. Preamble lines split into one
    field under every candidate, so they do not vote (a sniffer reading the first lines is fooled by them)."""
    from collections import Counter
    lines = [ln for ln in decode(data[:200000])[0].splitlines() if ln.strip()][:500]
    best, votes = ",", 0
    for d in (",", ";", "\t", "|"):
        counts = Counter(len(r) for r in csv.reader(lines, delimiter=d) if len(r) > 1)
        n = counts.most_common(1)[0][1] if counts else 0
        if n > votes:
            best, votes = d, n
    return best


def _is_excel(filename: str) -> bool:
    return file_format(filename) in ("xlsx", "xls")


def _read_csv(data: bytes, header_row: int, notes: list) -> pd.DataFrame:
    from src.config import CFG
    _, enc = decode(data[:4_000_000])
    if enc != "utf-8":
        notes.append(f"text is not UTF-8: read as {enc}")
    kw = dict(sep=_delimiter(data), skiprows=header_row, encoding="utf-8-sig" if enc == "utf-8" else enc,
              low_memory=False)
    if len(data) > CFG.LARGE_FILE_BYTES:
        parts = list(pd.read_csv(io.BytesIO(data), chunksize=CFG.READ_CHUNK_ROWS, **kw))
        notes.append(f"large file ({len(data) / 1e6:,.0f} MB): read in {len(parts)} chunks of up to "
                     f"{CFG.READ_CHUNK_ROWS:,} rows")
        return pd.concat(parts, ignore_index=True)
    return pd.read_csv(io.BytesIO(data), **kw)


def _native(data: bytes, filename: str, sheet: Optional[str], header_row: int, notes: Optional[list] = None
            ) -> pd.DataFrame:
    """The chosen table read by pandas itself at the found header row, so its typing is exactly a plain read's (the
    scoring grid is read untyped and is only used to choose). A units row under the header is folded into the names."""
    notes = notes if notes is not None else []
    fmt = file_format(filename)
    if fmt == "parquet":
        df = pd.read_parquet(io.BytesIO(data))
    elif fmt in ("xlsx", "xls"):
        df = pd.read_excel(io.BytesIO(data), sheet_name=sheet, header=header_row)
    else:
        df = _read_csv(data, header_row, notes)
    df.columns = [str(c) for c in df.columns]
    if len(df) and is_units_row(df.iloc[0].tolist()):
        units = df.iloc[0].tolist()
        df = df.iloc[1:].reset_index(drop=True)
        df.columns = _with_units(list(df.columns), units)
        for c in df.columns:
            num = pd.to_numeric(df[c], errors="coerce")
            if num.notna().sum() >= 0.9 * df[c].notna().sum() and df[c].notna().any():
                df[c] = num
        notes.append("a units row under the header was folded into the column names: "
                     + ", ".join(f"'{c}'" for c in df.columns if c.endswith("]")))
    return df


def sheet_scores(data: bytes, filename: str) -> list[SheetScore]:
    fmt = check_readable(data, filename)
    if fmt in ("xlsx", "xls"):
        grids = pd.read_excel(io.BytesIO(data), sheet_name=None, header=None, nrows=CFG_SNIFF())
    elif fmt == "parquet":
        head = pd.read_parquet(io.BytesIO(data)).head(CFG_SNIFF())
        grids = {None: pd.DataFrame([list(map(str, head.columns))] + head.astype(object).values.tolist())}
    else:
        grids = {None: _csv_grid(data)}
    return [_table_from_grid(grid, name)[1] for name, grid in grids.items()]


# --------------------------------------------------------------------------- tidy: after the table is chosen
_DATE_ONLY = re.compile(r"^\s*\d{1,4}[/.\-]\d{1,2}[/.\-]\d{1,4}\s*$")
_TIME_ONLY = re.compile(r"^\s*\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?\s*$")
_DMY = re.compile(r"^\s*(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2,4})\b")


def _combine_date_time(df: pd.DataFrame, notes: list) -> pd.DataFrame:
    """Separate date and time-of-day columns become one timestamp column."""
    obj = [c for c in df.columns if df[c].dtype == object or pd.api.types.is_datetime64_any_dtype(df[c])]
    def share(c, rx):
        v = df[c].dropna().astype(str).head(500)
        return float(v.map(lambda x: bool(rx.match(x.split(" ")[0] if rx is _DATE_ONLY else x))).mean()) if len(v) else 0.0
    dates = [c for c in obj if share(c, _DATE_ONLY) >= 0.95 or
             (pd.api.types.is_datetime64_any_dtype(df[c]) and (df[c].dropna().dt.floor("D") == df[c].dropna()).all())]
    times = [c for c in df.columns if c not in dates and share(c, _TIME_ONLY) >= 0.95]
    if len(dates) == 1 and len(times) == 1:
        d, t = dates[0], times[0]
        ds = pd.to_datetime(df[d], errors="coerce", dayfirst=_dayfirst(df[d])) if not \
            pd.api.types.is_datetime64_any_dtype(df[d]) else df[d]
        tt = df[t].astype(str).str.strip()
        tt = tt.where(~tt.str.fullmatch(r"\d{1,2}:\d{2}"), tt + ":00")      # "07:15" is hh:mm, not mm:ss
        ts = pd.to_timedelta(tt, errors="coerce")
        out = df.drop(columns=[d, t]).copy()
        out.insert(0, "timestamp", ds.dt.normalize() + ts)
        notes.append(f"date column '{d}' and time column '{t}' combined into 'timestamp'")
        return out
    return df


def _dayfirst(s: pd.Series) -> bool:
    """True when the dates are day-first: some first field exceeds 12 (it cannot be a month)."""
    v = s.dropna().astype(str)
    m = v.str.extract(_DMY)
    if m.empty or m[0].isna().all():
        return False
    first, second = pd.to_numeric(m[0], errors="coerce"), pd.to_numeric(m[1], errors="coerce")
    return bool((first > 12).any() and not (second > 12).any())


def _fix_timestamps(df: pd.DataFrame, notes: list) -> pd.DataFrame:
    """Day-first text dates are parsed day-first; epoch numbers in a time-named column become UTC times."""
    from src.schema import TIMESTAMP, alias_match, normalize_name
    out = df
    for c in df.columns:
        named_time = alias_match(c) == TIMESTAMP or any(w in normalize_name(c) for w in ("epoch", "unix", "time"))
        s = df[c]
        if s.dtype == object:
            v = s.dropna().astype(str).head(2000)
            if len(v) and v.str.match(_DMY).mean() >= 0.9:
                df1 = _dayfirst(s)
                m = v.str.extract(_DMY)
                ambiguous = not df1 and not (pd.to_numeric(m[1], errors="coerce") > 12).any()
                if df1:
                    out = out.copy() if out is df else out
                    out[c] = pd.to_datetime(s, errors="coerce", dayfirst=True, format="mixed")
                    notes.append(f"'{c}' holds day-first dates (a first field above 12): read day/month/year")
                elif ambiguous:
                    notes.append(f"'{c}': day and month cannot be told apart (no field above 12): read month first")
        elif named_time and pd.api.types.is_numeric_dtype(s) and s.notna().any():
            lo, hi = float(s.min()), float(s.max())
            unit = "s" if 1e9 <= lo and hi <= 2.2e9 else "ms" if 1e12 <= lo and hi <= 2.2e12 else None
            if unit:
                out = out.copy() if out is df else out
                out[c] = pd.to_datetime(s, unit=unit, utc=True)
                notes.append(f"'{c}' holds epoch {'seconds' if unit == 's' else 'milliseconds'}: read as UTC times")
    return out


def _long_to_wide(df: pd.DataFrame, notes: list) -> pd.DataFrame:
    """A long table (a time column, one or two label columns, one value column) pivoted to one column per label."""
    from src.config import CFG
    if df.shape[1] > 5 or len(df) < 4:
        return df
    tcols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c]) or
             (df[c].dtype == object and pd.to_datetime(df[c].dropna().astype(str).head(200), errors="coerce",
                                                       format="mixed").notna().mean() >= 0.9)]
    if len(tcols) != 1:
        return df
    rest = [c for c in df.columns if c != tcols[0]]
    num = [c for c in rest if pd.to_numeric(df[c], errors="coerce").notna().mean() >= 0.9]
    lab = [c for c in rest if c not in num and 2 <= df[c].nunique() <= CFG.LONG_LAYOUT_MAX_VARIABLES]
    if len(num) != 1 or not 1 <= len(lab) <= 2 or len(lab) + 1 != len(rest):
        return df
    t = df[tcols[0]]
    if not t.duplicated().any():
        return df
    key = df[lab].astype(str).agg("_".join, axis=1) if len(lab) > 1 else df[lab[0]].astype(str)
    wide = (pd.DataFrame({"t": t.to_numpy(), "k": key.to_numpy(), "v": pd.to_numeric(df[num[0]], errors="coerce")})
            .pivot_table(index="t", columns="k", values="v", aggfunc="first"))
    wide.columns = [str(c) for c in wide.columns]
    wide = wide.reset_index().rename(columns={"t": str(tcols[0])})
    notes.append(f"long layout ({tcols[0]}, {', '.join(map(str, lab))}, {num[0]}) pivoted wide: "
                 f"{len(df):,} rows -> {len(wide):,} rows x {wide.shape[1] - 1} variables")
    return wide


def tidy(df: pd.DataFrame) -> tuple[pd.DataFrame, list, dict]:
    """Layout and timestamp fixes, then channel aggregation. Returns (frame, notes, channel record)."""
    from src.ingestion.channels import aggregate
    notes: list = []
    df = _long_to_wide(df, notes)
    df = _combine_date_time(df, notes)
    df = _fix_timestamps(df, notes)
    df, rec = aggregate(df)
    notes += [g.detail for g in rec.groups]
    return df, notes, rec.to_dict()


def choose_table(data: bytes, filename: str, sheet: Optional[str] = None) -> Choice:
    """Read an upload and return the data table. ``sheet`` overrides the choice (the dropdown); its header row is still
    found by content. Raises ``UnreadableFile`` (the bytes are not a table, with the reason) or ``NoSheetMaps``
    (naming every sheet tried and its score)."""
    scores = sheet_scores(data, filename)
    if sheet is not None:
        s = next(x for x in scores if x.sheet == sheet)
        why = f"chosen by hand (score {s.score})"
        if s.header_row:
            why += f"; header found on row {s.header_row + 1}"
    else:
        s, why = _choose(scores)
    notes: list = []
    try:
        raw = _native(data, filename, s.sheet, s.header_row, notes)
    except (ValueError, OSError, UnicodeError) as exc:
        raise UnreadableFile(f"the table could not be parsed ({type(exc).__name__}: {exc})") from None
    if raw.empty:
        raise UnreadableFile("the chosen table has a header but no data rows")
    frame, more, channels = tidy(raw)
    from src.ingestion.site_sheet import read_site_sheet
    site = read_site_sheet(data, filename, s.sheet)               # the other sheets: a key / value site sheet
    if site:
        more = more + [f"site facts read from sheet '{site['sheet']}': {', '.join(site['fields'])}"]
    return Choice(frame, s, why, scores, notes + more, file_format(filename), channels, site)
