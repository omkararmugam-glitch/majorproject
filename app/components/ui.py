"""The component library's primitives: one function per element, one source of truth for each.

Pages compose these; they contain no markup and no colour. Every colour here is a CSS custom property from
``app.theme`` (``var(--prov-doc)`` etc.), every gap a step of its spacing scale. Icons are inline SVG.
All dynamic text is HTML-escaped before it reaches markup.
"""
from __future__ import annotations

import html
from contextlib import contextmanager
from itertools import count
from typing import Iterable, Optional

import streamlit as st

from app.components import fmt

_uid = count()

# 24x24 stroke icons (inline SVG), drawn with currentColor
_PATHS = {
    "refused": '<path d="M18 11V6a2 2 0 0 0-4 0v5M14 10V4a2 2 0 0 0-4 0v6M10 10.5V6a2 2 0 0 0-4 0v8"/>'
               '<path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15"/>',
    "ok": '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
    "caution": '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/>'
               '<path d="M12 9v4M12 17h.01"/>',
    "error": '<polygon points="7.86 2 16.14 2 22 7.86 22 16.14 16.14 22 7.86 22 2 16.14 2 7.86 7.86 2"/>'
             '<path d="M15 9l-6 6M9 9l6 6"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
    "lock": '<rect x="3" y="11" width="18" height="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>',
    "offline": '<path d="M2 2l20 20M17.5 17H9a5 5 0 0 1-3.7-8.4M8.9 4.4A7 7 0 0 1 18.5 9h.5a4 4 0 0 1 2.4 7.2"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
    "empty": '<path d="M22 12h-6l-2 3h-4l-2-3H2"/>'
             '<path d="M5.45 5.11 2 12v6a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-6l-3.45-6.89A2 2 0 0 0 16.76 4H7.24'
             'a2 2 0 0 0-1.79 1.11z"/>',
    "search": '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    "site": '<path d="M20 10c0 6-8 12-8 12S4 16 4 10a8 8 0 0 1 16 0z"/><circle cx="12" cy="10" r="3"/>',
}
TONES = ("ok", "caution", "refused", "error", "notice")


def icon(name: str) -> str:
    """An inline-SVG icon. st.html sanitises <svg> away, so the SVG is applied as a CSS mask (``icon_css``)."""
    return f'<span class="ui-ic ui-ic-{name}" aria-hidden="true"></span>'


def icon_css() -> str:
    from urllib.parse import quote
    rules = [".ui-ic { display: inline-block; width: 16px; height: 16px; flex: none; background-color: currentColor; "
             "-webkit-mask-size: contain; mask-size: contain; -webkit-mask-repeat: no-repeat; mask-repeat: no-repeat; }"]
    for name, paths in _PATHS.items():
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="black" stroke-width="2" '
               f'stroke-linecap="round" stroke-linejoin="round">{paths}</svg>')
        url = f'url("data:image/svg+xml,{quote(svg)}")'
        rules.append(f".ui-ic-{name} {{ -webkit-mask-image: {url}; mask-image: {url}; }}")
    return "\n".join(rules)


def e(text) -> str:
    return html.escape(str(text if text is not None else ""))


# --------------------------------------------------------------------------- provenance
PROV = {"doc": "DOC", "data": "DATA", "model": "MODEL", "tool": "TOOL"}


def provenance_badge(kind: Optional[str]) -> str:
    """HTML badge; for markdown contexts (expander labels) use ``provenance_md``."""
    k = kind if kind in PROV else "meta"
    return f'<span class="prov prov-{k}">{PROV.get(k, "META")}</span>'


def provenance_md(kind: Optional[str]) -> str:
    from app.theme import PROVENANCE_PALETTE
    return f":{PROVENANCE_PALETTE[kind]}-badge[{PROV[kind]}]" if kind in PROV else ":gray-badge[META]"


def legend() -> None:
    st.html('<div class="ui-row">' + "".join(provenance_badge(k) for k in (*PROV, None)) + "</div>")


# --------------------------------------------------------------------------- tiles
def metric_tile(label: str, value: str, sub: str = "", tone: str = "") -> str:
    """One tile as HTML. ``value`` is already formatted by ``fmt``; ``tone`` is '', ok, caution or refused."""
    cls = f"tile tile-{tone}" if tone else "tile"
    return (f'<div class="{cls}"><div class="label">{e(label)}</div><div class="value">{e(value)}</div>'
            + (f'<div class="sub">{e(sub)}</div>' if sub else "") + "</div>")


def tiles(items: Iterable[str]) -> None:
    st.html('<div class="ui-row">' + "".join(items) + "</div>")


# --------------------------------------------------------------------------- cards and states
@contextmanager
def card(tone: str = "notice"):
    """A bordered container whose left edge carries the state colour (CSS targets the key)."""
    with st.container(border=True, key=f"card_{tone}_{next(_uid)}") as c:
        yield c


def card_head(title: str, tone: str, glyph: Optional[str] = None, chips: Iterable[str] = ()) -> None:
    g = glyph or {"ok": "ok", "caution": "caution", "refused": "refused", "error": "error"}.get(tone, "info")
    st.html(f'<div class="card-head card-{tone}-head"><h4>{icon(g)}{e(title)}</h4>'
            + ('<div class="ui-row">' + "".join(f'<span class="chip">{e(c)}</span>' for c in chips) + "</div>"
               if chips else "") + "</div>")


def empty_state(title: str, cause: str, action: str, glyph: str = "empty") -> None:
    """Nothing to show yet: what is missing, and the one thing to do next."""
    st.html(f'<div class="card card-notice"><h4>{icon(glyph)}{e(title)}</h4><p>{e(cause)}</p>'
            f'<p class="meta">Next: {e(action)}</p></div>')


def error_state(title: str, cause: str, action: str, glyph: str = "error") -> None:
    """A genuine technical failure (not a refusal): the actual cause and the next action."""
    st.html(f'<div class="card card-error"><h4>{icon(glyph)}{e(title)}</h4><p>{e(cause)}</p>'
            f'<p class="meta">Next: {e(action)}</p></div>')


def notice(text: str, tone: str = "notice", glyph: str = "info", title: str = "") -> None:
    """A short statement in a state colour. ``tone`` refused = slate (a result), caution, ok, or notice."""
    st.html(f'<div class="card card-{tone}">' + (f"<h4>{icon(glyph)}{e(title)}</h4>" if title else "")
            + (f"<p>{e(text)}</p>" if text else "") + "</div>")


def outcome(title: str, lines: Iterable[str] = (), tone: str = "ok", glyph: Optional[str] = None) -> None:
    """The one outcome line of a run: what happened, then one or two short lines of what it produced."""
    g = glyph or {"ok": "ok", "refused": "refused", "caution": "caution", "error": "error"}.get(tone, "info")
    st.html(f'<div class="card card-{tone}"><h4>{icon(g)}{e(title)}</h4>'
            + "".join(f'<p class="meta">{e(x)}</p>' for x in lines if x) + "</div>")


SPINNER = "⣾"                          # braille spinner frame: a text glyph, not an emoji or icon font


def live_line(text: str) -> str:
    """The single live progress line while a run is in progress (markdown, written into one placeholder)."""
    return f"{SPINNER}&nbsp;&nbsp;{text}"


def system_notice(text: str, glyph: str = "info") -> None:
    """The app speaking, not the agent: a plain grey line, never styled as an answer or an abstention."""
    st.html(f'<div class="sysnote">{icon(glyph)} <b>System notice, not an answer.</b> {e(text)}</div>')


@contextmanager
def progress(label: str, estimate: str):
    """A long-running step: says what runs and an honest time estimate, then completes or reports failure."""
    with st.status(f"{label}. {estimate}", expanded=True) as s:
        yield s


# --------------------------------------------------------------------------- provenance lines
def provenance_footer(*, site: Optional[str] = None, model: Optional[str] = None, corpus: Optional[str] = None,
                      source: Optional[str] = None, computed: Optional[str] = None, run: Optional[str] = None) -> None:
    """Which site, model version, corpus version and source produced what is shown, and when."""
    parts = [("site", site), ("models", model), ("corpus", corpus), ("source", source), ("run", run),
             ("computed", computed)]
    st.html('<div class="foot">' + " · ".join(f"{k} <span class=\"num\">{e(v)}</span>" for k, v in parts if v)
            + "</div>")


def status_line(main: str, flags: Iterable[str] = ()) -> None:
    """The ONE status surface (sidebar), under the site selector: one line, plus a line per abnormal state."""
    st.html('<div class="strip">' + f'<div class="v">{e(main)}</div>'
            + "".join(f'<div class="flag">{e(f)}</div>' for f in flags) + "</div>")


def note(text: str) -> None:
    """A caveat attached to the figure just above it: one short muted line."""
    st.html(f'<div class="note">{e(text)}</div>')


# --------------------------------------------------------------------------- tables
_NUMERIC = __import__("re").compile(
    r"^[+\-−–]?\s*\d[\d,]*(\.\d+)?\s*(%|W|kWh|W/m²|°C|m/s|s|min|x|×)?"   # a number, its unit
    r"(\s*±\s*\d[\d,]*(\.\d+)?)?"                                        # an optional spread
    r"(\s*\([^)]{0,16}\))?$")                                               # an optional short qualifier


def _is_num_text(s: str) -> bool:
    s = s.strip().strip("*")
    return s in ("", fmt.MISSING, "-", "n/a") or bool(_NUMERIC.match(s))


def _cell_md(text: str) -> str:
    """Escape, then keep the two inline marks report tables use: **bold** and `code`."""
    import re
    s = e(text)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", s)


def data_table(df, formats: Optional[dict] = None, bars: Optional[dict] = None, wide: Iterable[str] = (),
               max_height: Optional[int] = None) -> None:
    """A read-only table: numbers in the mono face, right-aligned, formatted by ``fmt`` per quantity; a missing
    value is a dash. ``formats`` maps a column to a ``fmt.DP`` kind ('mae', 'power', ...), 'count', 'pct' or a
    callable. ``bars`` maps a column to its (low, high) range for an inline bar. Text cells keep **bold** and
    `code` from report markdown, escaped otherwise."""
    import pandas as pd
    formats, bars, wide = formats or {}, bars or {}, set(wide)

    def show(col, v):
        if v is None or (isinstance(v, float) and v != v):
            return fmt.MISSING
        f = formats.get(col)
        if callable(f):
            return f(v)
        if f in ("count", "pct"):
            return getattr(fmt, f)(v)
        if f:
            return fmt.num(v, f)
        if isinstance(v, bool):
            return "yes" if v else "no"
        if isinstance(v, int) or (hasattr(v, "dtype") and str(getattr(v, "dtype", "")).startswith("int")):
            return fmt.count(v)
        if isinstance(v, float):
            return f"{v:,.2f}"
        return str(v)

    numeric = {c for c in df.columns if (c in formats or c in bars or (pd.api.types.is_numeric_dtype(df[c])
                                                                        and not pd.api.types.is_bool_dtype(df[c])))}
    numeric |= {c for c in df.columns if df[c].dtype == object and len(df) and all(_is_num_text(str(x)) for x in df[c])
                and any(str(x).strip() not in ("", fmt.MISSING, "-") for x in df[c])}
    head = "".join(f'<th class="{"n" if c in numeric else ""}">{e(c)}</th>' for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            text = show(c, v) if not isinstance(v, str) else v
            if c in bars and fmt.ok(v):
                lo, hi = bars[c]
                pct = max(0.0, min(1.0, (float(v) - lo) / ((hi - lo) or 1))) * 100
                cells.append(f'<td class="n"><span class="bar"><span style="width:{pct:.0f}%"></span></span>'
                             f'{e(text)}</td>')
            else:
                cls = "n" if c in numeric else ("w" if c in wide else "")
                cells.append(f'<td class="{cls}">{_cell_md(text)}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    style = f' style="max-height:{max_height}px"' if max_height else ""
    st.html(f'<div class="dt"{style}><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def markdown_with_tables(md: str) -> None:
    """Markdown from an artifact, with each table rendered by ``data_table`` (numbers in the mono face)."""
    import pandas as pd
    lines, buf, table = md.splitlines(), [], []

    def flush_text():
        if any(x.strip() for x in buf):
            st.markdown("\n".join(buf))
        buf.clear()

    def flush_table():
        rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in table
                if not set(ln.replace("|", "").strip()) <= set("-: ")]
        if rows:
            width = len(rows[0])
            body = [r + [""] * (width - len(r)) if len(r) < width else r[:width] for r in rows[1:]]
            data_table(pd.DataFrame(body, columns=[c.replace("**", "") for c in rows[0]]))
        table.clear()

    for ln in lines:
        if ln.lstrip().startswith("|"):
            if not table:
                flush_text()
            table.append(ln)
        else:
            if table:
                flush_table()
            buf.append(ln)
    if table:
        flush_table()
    flush_text()


def fmt_or_missing(value, formatter) -> str:
    return formatter(value) if fmt.ok(value) else fmt.MISSING
