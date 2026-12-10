"""Renderers of one report context: self-contained HTML (inline CSS, figures as base64 PNG), PDF (fpdf2, pure Python,
the same content) and JSON (the context itself, figures named but not embedded). All three carry the same header and
footer: title, site, generated time, commit and dataset hash."""
from __future__ import annotations

import html
import io
import json
from typing import Any

from reports import _util as U

CSS = """
body{font-family:Segoe UI,Helvetica,Arial,sans-serif;color:#1f2328;margin:0;background:#ffffff;font-size:14px}
.page{max-width:1100px;margin:0 auto;padding:24px 32px}
header.top,footer.bottom{border-bottom:2px solid #1f2328;padding-bottom:8px;margin-bottom:16px}
footer.bottom{border-top:1px solid #8c959f;border-bottom:0;margin-top:32px;padding-top:8px;font-size:12px;color:#57606a}
h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:28px 0 8px;border-bottom:1px solid #d0d7de;padding-bottom:4px}
.meta{font-size:12px;color:#57606a;line-height:1.6}.meta b{color:#1f2328}
.banner{background:#fff1e5;border:2px solid #bc4c00;color:#7d2e00;font-weight:700;padding:12px 16px;margin:12px 0;
font-size:16px}
.cover{border:1px solid #d0d7de;padding:12px 16px;margin:12px 0;background:#f6f8fa}
.cover ul{margin:6px 0 0 18px;padding:0}.cover li{margin:3px 0}
.notice{padding:8px 12px;margin:8px 0;border-left:4px solid #8c959f;background:#f6f8fa}
.notice.caution{border-color:#bf8700;background:#fff8c5}.notice.refused{border-color:#cf222e;background:#ffebe9}
table{border-collapse:collapse;width:100%;margin:8px 0;font-size:12px}
th,td{border:1px solid #d0d7de;padding:4px 6px;text-align:left;vertical-align:top}
th{background:#f6f8fa}td.num{text-align:right;font-variant-numeric:tabular-nums}
table.kv th{width:30%}.note{font-size:12px;color:#57606a;margin:2px 0 8px}
figure{margin:12px 0}figure img{max-width:100%;border:1px solid #d0d7de}figcaption{font-size:12px;color:#57606a}
"""


def _e(s: Any) -> str:
    return html.escape(U.scrub(str(s)))


def _num(s: str) -> bool:
    t = s.replace(",", "").replace(" %", "").replace("+", "").replace("-", "", 1).replace(".", "", 1)
    return t.isdigit()


def _block(b: dict) -> str:
    t = b["type"]
    if t == "text":
        return f"<p>{_e(b['text'])}</p>"
    if t == "notice":
        return f'<div class="notice {_e(b.get("tone", ""))}">{_e(b["text"])}</div>'
    if t == "kv":
        return '<table class="kv">' + "".join(f"<tr><th>{_e(k)}</th><td>{_e(v)}</td></tr>" for k, v in b["items"]) \
            + "</table>"
    if t == "table":
        head = "".join(f"<th>{_e(c)}</th>" for c in b["columns"])
        body = "".join("<tr>" + "".join(f'<td class="{"num" if _num(c) else ""}">{_e(c)}</td>' for c in r) + "</tr>"
                       for r in b["rows"])
        note = f'<p class="note">{_e(b["note"])}</p>' if b.get("note") else ""
        if not b["rows"]:
            body = f'<tr><td colspan="{len(b["columns"])}">no rows</td></tr>'
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>{note}"
    if t == "figure":
        return (f'<figure><img alt="{_e(b["title"])}" src="data:image/png;base64,{b["png_b64"]}">'
                f"<figcaption>{_e(b['title'])}</figcaption></figure>")
    raise ValueError(f"unknown block type {t!r}")


def header_lines(ctx: dict) -> list[tuple[str, str]]:
    h = ctx["header"]
    rows = [("Site", f"{h['site_name']} ({h['site']})"), ("Run (model version)", h["run"]),
            ("Generated", h["generated_at"]), ("App commit", h["commit"]), ("Dataset file", h["dataset_file"]),
            ("Dataset SHA-256", h["dataset_sha256"]), ("Dataset identity", h["dataset_identity"])]
    if h.get("data_label"):
        rows.append(("Data", h["data_label"]))
    return rows


def footer_text(ctx: dict) -> str:
    h = ctx["header"]
    return (f"{h['title']} · site {h['site']} · run {h['run']} · generated {h['generated_at']} · commit {h['commit']} · "
            f"dataset SHA-256 {h['dataset_sha256'][:64]}")


def to_html(ctx: dict) -> bytes:
    h, c = ctx["header"], ctx["cover"]
    parts = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{_e(h['title'])} · {_e(h['site'])}"
             f"</title><style>{CSS}</style></head><body><div class='page'>",
             f"<header class='top'><h1>{_e(h['title'])}</h1><div class='meta'>"
             + "<br>".join(f"<b>{_e(k)}:</b> {_e(v)}" for k, v in header_lines(ctx)) + "</div></header>"]
    if c.get("banner"):
        parts.append(f"<div class='banner'>{_e(c['banner'])}</div>")
    parts.append(f"<div class='cover'><b>Verdict:</b> {_e(c['verdict'])}<br><b>State:</b> {_e(c['state'])} · "
                 f"<b>Tier:</b> {_e(c['tier'])}<ul>" + "".join(f"<li>{_e(x)}</li>" for x in c["caveats"])
                 + "</ul></div>")
    for s in ctx["sections"]:
        parts.append(f"<section><h2>{_e(s['title'])}</h2>" + "".join(_block(b) for b in s["blocks"]) + "</section>")
    parts.append(f"<footer class='bottom'>{_e(footer_text(ctx))}</footer></div></body></html>")
    return "".join(parts).encode("utf-8")


def to_json(ctx: dict) -> bytes:
    """The context, JSON-safe; figures are named, not embedded; private (``_``) keys are dropped."""
    def strip(o):
        if isinstance(o, dict):
            if o.get("type") == "figure":
                return {"type": "figure", "title": o["title"], "embedded": "in the HTML and PDF reports"}
            return {k: strip(v) for k, v in o.items() if not str(k).startswith("_")}
        if isinstance(o, list):
            return [strip(v) for v in o]
        if isinstance(o, str):
            return U.scrub(o)
        return o
    return json.dumps(strip(U.clean_json({k: v for k, v in ctx.items() if not k.startswith("_")})),
                      ensure_ascii=False, indent=2).encode("utf-8")


# --------------------------------------------------------------------------- PDF
def _font_paths() -> tuple[str, str]:
    """DejaVu Sans (shipped with matplotlib): covers °, ², −, →, σ and × that the PDF core fonts cannot."""
    from pathlib import Path

    import matplotlib
    d = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    return str(d / "DejaVuSans.ttf"), str(d / "DejaVuSans-Bold.ttf")


def to_pdf(ctx: dict) -> bytes:
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos
    h, c = ctx["header"], ctx["cover"]
    foot = footer_text(ctx)

    class Doc(FPDF):
        def footer(self):
            self.set_y(-12)
            self.set_font("dv", size=6.5)
            self.set_text_color(90, 90, 90)
            self.multi_cell(0, 3, U.scrub(foot) + f" · page {self.page_no()}/{{nb}}", align="C")
            self.set_text_color(0, 0, 0)

    pdf = Doc(orientation="P", unit="mm", format="A4")
    reg, bold = _font_paths()
    pdf.add_font("dv", "", reg)
    pdf.add_font("dv", "B", bold)
    pdf.set_auto_page_break(True, margin=16)
    pdf.alias_nb_pages()
    pdf.set_margins(12, 12, 12)
    pdf.add_page()
    W = pdf.w - pdf.l_margin - pdf.r_margin

    def line(txt, size=9, style="", hgt=4.4, fill=None):
        pdf.set_font("dv", style, size)
        if fill:
            pdf.set_fill_color(*fill)
        pdf.multi_cell(W, hgt, U.scrub(str(txt)), fill=bool(fill), align="L", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    line(h["title"], 17, "B", 8)
    for k, v in header_lines(ctx):
        line(f"{k}: {v}", 8, hgt=3.8)
    pdf.ln(2)
    if c.get("banner"):
        line(c["banner"], 12, "B", 6, fill=(255, 241, 229))
        pdf.ln(1)
    pdf.set_draw_color(170, 170, 170)
    line(f"Verdict: {c['verdict']}", 10, "B", 5)
    line(f"State: {c['state']} · Tier: {c['tier']}", 9, "B")
    for x in c["caveats"]:
        line("• " + x, 8.5, hgt=4)

    def table(b):
        cols = b["columns"]
        rows = b["rows"] or [["no rows"] + [""] * (len(cols) - 1)]
        n = len(cols)
        size = 7 if n <= 5 else 6 if n <= 8 else 5.2
        pdf.set_font("dv", "", size)
        # widths proportional to content length, capped
        lens = [max([len(str(cols[i]))] + [len(str(r[i])) for r in rows[:60]]) for i in range(n)]
        lens = [min(max(x, 4), 60) for x in lens]
        widths = [W * x / sum(lens) for x in lens]
        with pdf.table(col_widths=widths, line_height=size * 0.5, text_align="LEFT", first_row_as_headings=True,
                       width=W) as t:
            pdf.set_font("dv", "B", size)
            r = t.row()
            for col in cols:
                r.cell(U.scrub(str(col)))
            pdf.set_font("dv", "", size)
            for row in rows:
                r = t.row()
                for cell in row:
                    r.cell(U.scrub(str(cell))[:400])
        if b.get("note"):
            line(b["note"], 7, hgt=3.4)

    import base64
    for s in ctx["sections"]:
        pdf.ln(3)
        line(s["title"], 12, "B", 6)
        for b in s["blocks"]:
            t = b["type"]
            if t == "text":
                line(b["text"], 8.5, hgt=4)
            elif t == "notice":
                fill = {"caution": (255, 248, 197), "refused": (255, 235, 233)}.get(b.get("tone"), (246, 248, 250))
                line(b["text"], 8.5, "B" if b.get("tone") in ("caution", "refused") else "", 4.2, fill=fill)
            elif t == "kv":
                table({"columns": ["item", "value"], "rows": b["items"]})
            elif t == "table":
                table(b)
            elif t == "figure":
                img = io.BytesIO(base64.b64decode(b["png_b64"]))
                if pdf.get_y() > pdf.h - 90:
                    pdf.add_page()
                pdf.image(img, w=min(W, 170))
                line(b["title"], 7, hgt=3.4)
    return bytes(pdf.output())
