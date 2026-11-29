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

Nothing here reads a value from another dataset; the only vocabulary is the alias table in ``src.schema``.
"""
from __future__ import annotations

import csv
import io
import re
from dataclasses import asdict, dataclass, field
from typing import Optional

import pandas as pd

from src.schema import CANONICAL, REQUIRED, TIMESTAMP, alias_match

DOC_WORDS = ("readme", "notes", "note", "legend", "metadata", "info", "about", "key", "dictionary")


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

    def summary(self) -> dict:
        return {"sheet": self.chosen.sheet, "header_row": self.chosen.header_row, "why": self.why,
                "tried": [s.to_dict() for s in self.tried]}


def _table_from_grid(grid: pd.DataFrame, sheet: Optional[str]) -> tuple[pd.DataFrame, SheetScore]:
    if grid.empty:
        return pd.DataFrame(), SheetScore(sheet=sheet, score=0, header_row=0,
                                          documentation_name=is_documentation_name(sheet))
    r, _ = find_header_row(grid)
    df = _frame(grid, r)
    return df, score_table(df, sheet, r)


def _csv_grid(data: bytes) -> pd.DataFrame:
    text = data.decode("utf-8-sig", errors="replace")
    rows = list(csv.reader(io.StringIO(text), delimiter=_delimiter(data)))
    width = max((len(r) for r in rows), default=0)
    grid = pd.DataFrame([r + [None] * (width - len(r)) for r in rows])
    return grid.replace("", None)


def _delimiter(data: bytes) -> str:
    """The delimiter that splits the most lines into the same number (> 1) of fields. Preamble lines split into one
    field under every candidate, so they do not vote (a sniffer reading the first lines is fooled by them)."""
    from collections import Counter
    lines = [ln for ln in data[:200000].decode("utf-8-sig", errors="replace").splitlines() if ln.strip()][:500]
    best, votes = ",", 0
    for d in (",", ";", "\t", "|"):
        counts = Counter(len(r) for r in csv.reader(lines, delimiter=d) if len(r) > 1)
        n = counts.most_common(1)[0][1] if counts else 0
        if n > votes:
            best, votes = d, n
    return best


def _is_excel(filename: str) -> bool:
    return filename.lower().endswith((".xlsx", ".xlsm", ".xls"))


def _native(data: bytes, filename: str, sheet: Optional[str], header_row: int) -> pd.DataFrame:
    """The chosen table read by pandas itself at the found header row, so its typing is exactly a plain read's (the
    scoring grid is read untyped and is only used to choose)."""
    if _is_excel(filename):
        df = pd.read_excel(io.BytesIO(data), sheet_name=sheet, header=header_row)
    else:
        df = pd.read_csv(io.BytesIO(data), sep=_delimiter(data), skiprows=header_row, encoding="utf-8-sig")
    df.columns = [str(c) for c in df.columns]
    return df


def sheet_scores(data: bytes, filename: str) -> list[SheetScore]:
    if _is_excel(filename):
        grids = pd.read_excel(io.BytesIO(data), sheet_name=None, header=None)
    else:
        grids = {None: _csv_grid(data)}
    return [_table_from_grid(grid, name)[1] for name, grid in grids.items()]


def choose_table(data: bytes, filename: str, sheet: Optional[str] = None) -> Choice:
    """Read an upload and return the data table. ``sheet`` overrides the choice (the dropdown); its header row is still
    found by content. Raises ``NoSheetMaps`` naming every sheet tried and its score."""
    scores = sheet_scores(data, filename)
    if sheet is not None:
        s = next(x for x in scores if x.sheet == sheet)
        why = f"chosen by hand (score {s.score})"
        if s.header_row:
            why += f"; header found on row {s.header_row + 1}"
        return Choice(_native(data, filename, sheet, s.header_row), s, why, scores)
    best, why = _choose(scores)
    return Choice(_native(data, filename, best.sheet, best.header_row), best, why, scores)
