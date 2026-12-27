"""PDF snapshot of the displayed rolling series, including zero-production hours."""
from src.site_outlook import WINDOWS, buckets, daily_rows, HOUR


def prediction_pdf(site, frame):
    from fpdf import FPDF
    from reports.render import _font_paths
    import pandas as pd

    pdf = FPDF()
    pdf.set_auto_page_break(False)
    for style, path in zip(("", "B"), _font_paths()):
        pdf.add_font("GM", style, str(path))

    def label(x, y, text, size=9, bold=False):
        pdf.set_text_color(17, 48, 65)
        pdf.set_font("GM", "B" if bold else "", size)
        pdf.text(x, y, str(text))

    def page(name):
        pdf.add_page()
        label(13, 15, "GRIDMIND    /    SITE PREDICTIONS", 10, True)
        label(185, 15, str(pdf.page_no()))
        label(13, 27, name, 15, True)
        label(13, 35, site[:100], 8)
        label(13, 42, f"{frame.index[0]:%d %b %Y %H:%M} to {frame.index[-1]+HOUR:%d %b %Y %H:%M}   /   "
                      f"{frame.index.tz}   /   {frame.attrs.get('climate', 'Site history')}", 8)
        label(13, 284, "Experimental scenarios. Low and high values are uncalibrated. A dash means unavailable.", 8)

    def number(value):
        return "-" if pd.isna(value) else f"{value:.2f}"

    page("Rolling generation outlook")
    label(13, 52, "Windows share a start time and overlap. Each bar shows predicted energy in kWh.", 9)
    for i, (key, (count, step)) in enumerate(WINDOWS.items()):
        data = buckets(frame, key)
        y = 65 + 52 * i
        total = data.kWh.sum()
        title = {24: "24 hours", 168: "7 days", 672: "4 weeks", 720: "30 days"}[count]
        label(13, y, f"{title}    /    {total:,.2f} kWh    /    peak {data['Peak kW'].max():.2f} kW", 10, True)
        label(13, y+6, f"Weather hours {int(data['Weather hours'].sum())} of {count}    /    "
              f"Low {number(data['Low kWh'].sum(min_count=len(data)))} kWh    /    "
              f"High {number(data['High kWh'].sum(min_count=len(data)))} kWh", 8)
        width = 182 / len(data)
        pdf.set_fill_color(21, 120, 91)
        for j, value in enumerate(data.kWh):
            height = 22 * value / max(.001, data.kWh.max())
            x = 13 + width*j
            if height:
                pdf.rect(x, y+32-height, width*.86, height, "F")
            label(x, y+37, j+1, 7)
        label(13, y+42, {1: "Hour number", 24: "Day number", 168: "Week number"}[step], 7)
    label(13, 272, "Source per hour and weather inputs appear in the following tables. Peak means hourly average.", 8)

    def row(y, positions, values, head=False):
        for x, value in zip(positions, values):
            label(x, y, value, 8, head)

    page("Daily and weekly totals")
    for y, group in [(50, daily_rows(frame)), (233, buckets(frame, "Weeks"))]:
        pos = [13, 30, 66, 88, 112, 135, 157, 178]
        row(y, pos, ["Day" if y == 50 else "Week", "Starts", "kWh", "Avg kW", "Peak kW",
                     "Low", "High", "Wx hrs"], True)
        for i, (t, r) in enumerate(group.iterrows()):
            row(y+5.7*(i+1), pos, [i+1, t.strftime("%d %b %H:%M"), *[number(r[k]) for k in
                ("kWh", "Average kW", "Peak kW", "Low kWh", "High kWh")], int(r["Weather hours"])])
    for day in range(0, 30, 2):
        page(f"Hourly generation   /   days {day+1} and {day+2}")
        pos = [13, 40, 54, 68, 82, 96, 113, 128, 143, 158]
        row(52, pos, ["Date / hour", "kW", "kWh", "Low", "High", "W/m2", "Air C", "m/s", "Cloud", "Source"], True)
        for j, (t, r) in enumerate(frame.iloc[day*24:day*24+48].iterrows()):
            row(58+j*4.45, pos, [t.strftime("%d/%m %H:%M"), *[number(r.get(k)) for k in
                ("kWh", "kWh", "low", "high", "irradiance", "air_C", "wind_ms", "cloud_pct")], r.source])
        label(13, 276, "One-hour rows. Average kW equals kWh over one hour. Cloud is percent. Low and high are kWh.", 8)
    return bytes(pdf.output())

