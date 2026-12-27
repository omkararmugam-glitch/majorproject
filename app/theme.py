"""The theme system: ONE token dictionary, keyed by semantic name, never by colour name.

* ``THEMES[name]`` holds every colour the app uses. A page file never contains a colour value; components read
  tokens through ``token()`` and the CSS custom properties that ``inject_css()`` puts on ``:root``.
* ``write_theme_files()`` writes ``app/themes/<name>.toml`` for each theme (Streamlit's own widgets read these).
* **Switching theme is one config value**: ``[theme] base`` in ``.streamlit/config.toml`` names the theme file.
  ``active_theme()`` reads the same value, so the native widgets and the custom CSS cannot disagree.

Provenance colours mean the same in every theme and differ in lightness as well as hue. A refusal is slate
(``state_refused``), never red: a refusal is a result. ``state_error`` is reserved for genuine technical failures.

Regenerate the theme files after editing a token:  python -m app.theme
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THEME_DIR = Path(__file__).resolve().parent / "themes"
CONFIG = ROOT / ".streamlit" / "config.toml"
DEFAULT = "daylight"

FONT_UI = "Inter"
FONT_MONO = "JetBrains Mono"
FONT_UI_URL = "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap"
FONT_MONO_URL = "https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&display=swap"

# one vertical rhythm: every margin and gap in the custom components comes from this scale (px)
SPACE = {"1": 4, "2": 8, "3": 12, "4": 16, "5": 24, "6": 32}
RADIUS = 8

# ``series_model`` / ``series_data``: the two chart series (expected = MODEL, measured = DATA), stepped from the
# provenance hues until they pass the dataviz validator (lightness band, chroma floor, CVD and normal-vision
# separation, contrast) on that theme's own surface. A provenance TEXT colour reads grey as a 2px line, so the chart
# series are their own tokens.
THEMES: dict[str, dict[str, str]] = {
    # the dark scheme (one config value away: [theme] base in .streamlit/config.toml)
    "emerald": {
        "kind": "dark",
        "ground": "#080C11", "surface": "#0F1821", "border": "#1B2C33",
        "text": "#EAF2F0", "text_muted": "#7E93A1", "accent": "#34D399",
        "prov_doc": "#5EA9E8", "prov_data": "#45C4AA", "prov_model": "#F0A03C", "prov_tool": "#A98FE0",
        "state_ok": "#34D399", "state_caution": "#E0A05A", "state_refused": "#7D8794", "state_error": "#E5736B",
        "series_model": "#C97A22", "series_data": "#2FAE94",
    },
    # the DEFAULT: light, because it projects and prints. Every text and state hue clears 4.5:1 on white and on the
    # canvas (the lowest: prov_model 4.76:1 on canvas)
    "daylight": {
        "kind": "light",
        "ground": "#F7F9FA", "surface": "#FFFFFF", "border": "#E3E9EC",
        "text": "#0E1A1F", "text_muted": "#5E7079", "accent": "#047857",
        "prov_doc": "#1D6FB8", "prov_data": "#117A68", "prov_model": "#B45309", "prov_tool": "#6D4AAE",
        "state_ok": "#047857", "state_caution": "#B45309", "state_refused": "#5B6B73", "state_error": "#B3261E",
        "series_model": "#B45309", "series_data": "#00826A",
    },
    # placeholder: a neutral dark variant with an indigo accent
    "graphite": {
        "kind": "dark",
        "ground": "#0B0C0E", "surface": "#15171A", "border": "#262A30",
        "text": "#ECEDEF", "text_muted": "#8B9199", "accent": "#7C8CFF",
        "prov_doc": "#5EA9E8", "prov_data": "#45C4AA", "prov_model": "#F0A03C", "prov_tool": "#A98FE0",
        "state_ok": "#34D399", "state_caution": "#E0A05A", "state_refused": "#7D8794", "state_error": "#E5736B",
        "series_model": "#C97A22", "series_data": "#2FAE94",
    },
}

# Streamlit's native palette names, mapped to semantic tokens: :blue-badge[DOC] etc. render in token colours.
PALETTE = {"blue": "prov_doc", "green": "prov_data", "orange": "prov_model", "violet": "prov_tool",
           "gray": "state_refused", "yellow": "state_caution", "red": "state_error"}
PROVENANCE_PALETTE = {"doc": "blue", "data": "green", "model": "orange", "tool": "violet"}


# --------------------------------------------------------------------------- the one switch
def active_theme() -> str:
    """The theme named by ``[theme] base`` in .streamlit/config.toml (the single switch)."""
    try:
        text = CONFIG.read_text(encoding="utf-8")
    except OSError:
        return DEFAULT
    m = re.search(r'^\s*base\s*=\s*"[^"]*?themes/([a-z_]+)\.toml"', text, re.M)
    return m.group(1) if m and m.group(1) in THEMES else DEFAULT


class MissingToken(KeyError):
    """A theme token was used that the active theme does not define. Names the token and the theme."""

    def __init__(self, key: str, theme: str):
        self.key, self.theme = key, theme
        super().__init__(key)

    def __str__(self) -> str:
        defined = ", ".join(sorted(k for k in THEMES.get(self.theme, {}) if k != "kind"))
        return (f"theme token {self.key!r} is not defined in the active theme {self.theme!r} "
                f"(app/theme.py THEMES[{self.theme!r}] defines: {defined})")


def tokens(name: str | None = None) -> dict[str, str]:
    return _tokens(name or active_theme())          # resolve the name first: the cache never pins "whatever was active"


@lru_cache(maxsize=None)
def _tokens(name: str) -> dict[str, str]:
    if name not in THEMES:
        raise KeyError(f"no theme named {name!r}: app/theme.py defines {', '.join(THEMES)}")
    return THEMES[name]


def token(key: str, theme: str | None = None) -> str:
    """One colour by semantic name, for the few places that cannot use CSS (chart encodings, graphviz).

    A token the theme lacks raises ``MissingToken`` naming the token and the theme, never a bare ``KeyError``."""
    name = theme or active_theme()
    t = tokens(name)
    if key not in t:
        raise MissingToken(key, name)
    return t[key]


# --------------------------------------------------------------------------- Streamlit theme files
def theme_toml(name: str) -> str:
    t = THEMES[name]
    chart = [t["accent"], t["prov_doc"], t["prov_model"], t["prov_tool"], t["prov_data"], t["state_refused"]]
    lines = [f"# generated by `python -m app.theme` from app/theme.py ({name}); edit the tokens there, not this file",
             "[theme]",
             f'base = "{t["kind"]}"',
             f'primaryColor = "{t["accent"]}"',
             f'backgroundColor = "{t["ground"]}"',
             f'secondaryBackgroundColor = "{t["surface"]}"',
             f'textColor = "{t["text"]}"',
             f'borderColor = "{t["border"]}"',
             f'linkColor = "{t["accent"]}"',
             f'codeBackgroundColor = "{t["surface"]}"',
             f'dataframeBorderColor = "{t["border"]}"',
             f'dataframeHeaderBackgroundColor = "{t["surface"]}"',
             "showWidgetBorder = true",
             "showSidebarBorder = true",
             f'baseRadius = "{RADIUS}px"',
             "baseFontSize = 15",
             f"font = \"{FONT_UI}:{FONT_UI_URL}\"",
             f"headingFont = \"{FONT_UI}:{FONT_UI_URL}\"",
             f"codeFont = \"'{FONT_MONO}':{FONT_MONO_URL}\"",
             'codeFontSize = "0.86rem"',
             "linkUnderline = false",
             "chartCategoricalColors = [" + ", ".join(f'"{c}"' for c in chart) + "]"]
    lines += [f'{palette}Color = "{t[key]}"' for palette, key in PALETTE.items()]
    return "\n".join(lines) + "\n"


def write_theme_files() -> list[Path]:
    THEME_DIR.mkdir(exist_ok=True)
    out = []
    for name in THEMES:
        p = THEME_DIR / f"{name}.toml"
        p.write_text(theme_toml(name), encoding="utf-8")
        out.append(p)
    return out


# --------------------------------------------------------------------------- custom properties
def css_variables(name: str | None = None) -> str:
    t = tokens(name)
    v = [f"--{k.replace('_', '-')}: {c};" for k, c in t.items() if k != "kind"]
    v += [f"--space-{k}: {px}px;" for k, px in SPACE.items()]
    v += [f"--radius: {RADIUS}px;", f"--font-ui: '{FONT_UI}', system-ui, sans-serif;",
          f"--font-mono: '{FONT_MONO}', ui-monospace, monospace;"]
    return ":root {" + " ".join(v) + "}"


STYLES = """
.num, [data-testid="stMetricValue"], [data-testid="stMetricDelta"] {
  font-family: var(--font-mono); font-variant-numeric: tabular-nums; }
.ui-row { display: flex; flex-wrap: wrap; gap: var(--space-2); align-items: center; }
.prov { display: inline-block; font-family: var(--font-mono); font-size: 0.72rem; font-weight: 600;
  letter-spacing: 0.04em; padding: 1px var(--space-2); border-radius: 4px; border: 1px solid currentColor;
  line-height: 1.5; vertical-align: middle; }
.prov-doc { color: var(--prov-doc); } .prov-data { color: var(--prov-data); }
.prov-model { color: var(--prov-model); } .prov-tool { color: var(--prov-tool); }
.prov-meta { color: var(--text-muted); }
.card { border: 1px solid var(--border); border-radius: var(--radius); background: var(--surface);
  padding: var(--space-4) var(--space-5); margin: 0 0 var(--space-3) 0; }
.card h4 { margin: 0 0 var(--space-2) 0; font-size: 1.02rem; font-weight: 600; display: flex;
  gap: var(--space-2); align-items: center; }
.card p { margin: 0 0 var(--space-2) 0; } .card p:last-child { margin-bottom: 0; }
.card .meta { color: var(--text-muted); font-size: 0.86rem; }
.card-refused { border-left: 4px solid var(--state-refused); }
.card-refused h4 { color: var(--text); } .card-refused .ui-ic { color: var(--state-refused); }
.card-ok { border-left: 4px solid var(--state-ok); } .card-ok .ui-ic { color: var(--state-ok); }
.card-caution { border-left: 4px solid var(--state-caution); } .card-caution .ui-ic { color: var(--state-caution); }
.card-error { border-left: 4px solid var(--state-error); background: transparent; }
.card-error .ui-ic { color: var(--state-error); }
.card-notice { border-style: dashed; background: transparent; }
.card-notice .ui-ic { color: var(--text-muted); }
.chip { display: inline-block; font-size: 0.74rem; color: var(--text-muted); border: 1px solid var(--border);
  border-radius: 999px; padding: 0 var(--space-2); line-height: 1.6; }
.tile { border: 1px solid var(--border); border-radius: var(--radius); background: var(--surface);
  padding: var(--space-3) var(--space-4); min-width: 150px; }
.tile .label { color: var(--text-muted); font-size: 0.8rem; }
.tile .value { font-family: var(--font-mono); font-variant-numeric: tabular-nums; font-size: 1.5rem;
  font-weight: 500; line-height: 1.3; }
.tile .sub { color: var(--text-muted); font-size: 0.78rem; }
.tile-ok .value { color: var(--state-ok); } .tile-caution .value { color: var(--state-caution); }
.tile-refused .value { color: var(--state-refused); font-family: var(--font-ui); font-size: 1.05rem; }
.strip { font-size: 0.8rem; line-height: 1.55; margin-top: calc(-1 * var(--space-2)); }
.strip .v { color: var(--text-muted); font-family: var(--font-mono); }
.strip .flag { color: var(--state-caution); }
.foot { color: var(--text-muted); font-size: 0.75rem; margin-top: var(--space-5); }
.note { color: var(--text-muted); font-size: 0.8rem; margin: calc(-1 * var(--space-2)) 0 var(--space-3) 0; }
.verdict-SUPPORTED { color: var(--state-ok); } .verdict-UNSUPPORTED, .verdict-CONTRADICTED { color: var(--state-caution); }
.verdict-EXEMPT { color: var(--text-muted); }
/* interval verifier: NOT_REFUTED is weaker than SUPPORTED (muted, italic, not bold) and never an error */
.verdict-NOT_REFUTED { color: var(--text-muted); font-style: italic; border-bottom: 1px dashed var(--border); }
.verdict-REFUTED { color: var(--state-caution); } .verdict-A7_NO_VALID_INTERVAL { color: var(--text-muted); }
[data-testid="stSidebarNav"] a span { font-family: var(--font-ui); }
.sysnote { color: var(--text-muted); font-size: 0.88rem; }
.dt { overflow: auto; border: 1px solid var(--border); border-radius: var(--radius); margin: 0 0 var(--space-3) 0; }
.dt table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
.dt th { position: sticky; top: 0; background: var(--surface); color: var(--text-muted); font-weight: 500;
  text-align: left; padding: var(--space-2) var(--space-3); border-bottom: 1px solid var(--border); white-space: nowrap; }
.dt td { padding: var(--space-2) var(--space-3); border-bottom: 1px solid var(--border); vertical-align: top; }
.dt tr:last-child td { border-bottom: none; }
.dt th.n, .dt td.n { text-align: right; white-space: nowrap; }
.dt td.n { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }
.dt td.w { min-width: 280px; }
.dt code { font-family: var(--font-mono); font-size: 0.84em; }
.dt .bar { display: inline-block; width: 64px; height: 6px; margin-right: var(--space-2); vertical-align: middle;
  background: var(--border); border-radius: 3px; overflow: hidden; }
.dt .bar > span { display: block; height: 100%; background: var(--accent); }
.card-head h4 { margin: 0 0 var(--space-2) 0; font-size: 1.02rem; font-weight: 600; display: flex;
  gap: var(--space-2); align-items: center; }
.card-refused-head .ui-ic { color: var(--state-refused); } .card-ok-head .ui-ic { color: var(--state-ok); }
.card-caution-head .ui-ic { color: var(--state-caution); } .card-error-head .ui-ic { color: var(--state-error); }
.card-notice-head .ui-ic { color: var(--text-muted); } .sysnote .ui-ic { vertical-align: -3px; }
[class*="st-key-card_refused"] { border-left: 4px solid var(--state-refused) !important; }
[class*="st-key-card_ok"] { border-left: 4px solid var(--state-ok) !important; }
[class*="st-key-card_caution"] { border-left: 4px solid var(--state-caution) !important; }
[class*="st-key-card_error"] { border-left: 4px solid var(--state-error) !important; }
[class*="st-key-card_notice"] { border-style: dashed !important; }
/* the site page: the site explains itself, one button, then the dashboard */
.story { font-size: 1.02rem; line-height: 1.6; max-width: 78ch; margin: 0 0 var(--space-2) 0; }
.num { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }
[class*="st-key-start_row"] { padding: var(--space-5) 0; }
[class*="st-key-kpi_strip"] .ui-row { flex-wrap: nowrap; gap: var(--space-3); }
[class*="st-key-kpi_strip"] .tile { flex: 1 1 0; min-width: 0; border: none; background: transparent;
  border-right: 1px solid var(--border); border-radius: 0; }
[class*="st-key-kpi_strip"] .tile:last-child { border-right: none; }
[class*="st-key-daystrip"] { overflow-x: auto; flex-wrap: nowrap !important; padding-bottom: var(--space-2); }
[class*="st-key-daycard"] { flex: 0 0 auto; }
[class*="st-key-daycard_below"] { border-left: 4px solid var(--state-caution) !important; }
.daycard { font-size: 0.85rem; line-height: 1.5; }
.daycard .d { font-weight: 600; } .daycard .c { color: var(--text-muted); }
.daycard .r { color: var(--text-muted); } .daycard .flag { color: var(--state-caution); font-weight: 600; }
"""


def inject_css() -> None:
    """Emit the active theme's tokens as CSS custom properties plus the component styles. Called once per run."""
    import streamlit as st
    from app.components.ui import icon_css
    st.html(f"<style>{css_variables()}{STYLES}{icon_css()}</style>")


if __name__ == "__main__":
    for p in write_theme_files():
        print("wrote", p.relative_to(ROOT))


SOLAR_CHART = {
    "fill": "#7ac798", "fade": "#f3faf2", "band": "#63bc8a", "line": "#007341",
    "dot": "#006337", "label": "#005c34", "axis": "#45564c", "grid": "#e4e9e2",
}
