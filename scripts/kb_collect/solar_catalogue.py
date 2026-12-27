"""Export the published solar index as a filterable, source-linked Excel catalogue."""
from collections import Counter
from pathlib import Path
import csv
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from gridmind_rag.kb import KB_DIR


def export(destination):
    with (KB_DIR / "solar_library.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    book = Workbook()
    summary = book.active
    summary.title = "Coverage"
    docs = book.create_sheet("Sources")
    docs.append(["Topic", "Document title", "Year", "Publisher", "Original source", "ID", "Passages",
                 "Rights category", "Rights evidence", "DOI", "SHA-256"])
    counts = Counter(r["topic"] for r in rows)
    summary.append(["GridMind AI   /   Solar research", "Documents", "Passages"])
    for name, count in sorted(counts.items()):
        summary.append([name, count, sum(int(r["blocks"]) for r in rows if r["topic"] == name)])
    summary.append(["Total", len(rows), sum(int(r["blocks"]) for r in rows)])
    for note in ["Filter the Sources sheet by topic, year or publisher.",
                 "Topics are assigned from titles. Each document has one primary topic.",
                 "Open source links lead to original publications. Research is not an approved site procedure.",
                 "Search full text locally in AI Copilot > Solar Library."]:
        i = summary.max_row + 2
        summary.merge_cells(start_row=i, start_column=1, end_row=i, end_column=3)
        summary.cell(i, 1).value = note
    for r in sorted(rows, key=lambda r: (r["topic"], r["title"])):
        docs.append([r["topic"], r["title"], r["year"], r["publisher"], "Open source", r["id"],
                     int(r["blocks"]), r["licence"], r["licence_source"], r["doi"], r["sha256"]])
        cell = docs.cell(docs.max_row, 5)
        if r["source_url"].startswith(("http://", "https://")):
            cell.hyperlink = r["source_url"]
            cell.style = "Hyperlink"
    docs.auto_filter.ref = docs.dimensions
    for sh, widths in [(summary, [48, 21, 22]), (docs, [27, 85, 9, 35, 17, 28, 12, 25, 40, 30, 30])]:
        sh.freeze_panes = "B2"
        sh.sheet_view.showGridLines = False
        for col, width in enumerate(widths, 1):
            sh.column_dimensions[get_column_letter(col)].width = width
        for i, row in enumerate(sh.rows, 1):
            sh.row_dimensions[i].height = 34 if sh == summary or i == 1 else 49
            for cell in row:
                if cell.data_type == "f":
                    cell.data_type = "s"
                cell.alignment = Alignment(vertical="center", wrap_text=True)
                if i == 1:
                    cell.fill = PatternFill("solid", fgColor="125B57")
                    cell.font = Font(bold=True, color="FFFFFF")
                elif i % 2 == 0:
                    cell.fill = PatternFill("solid", fgColor="EAF5F3")
    book.save(destination)


if __name__ == "__main__":
    export(Path("GridMind_Solar_Library.xlsx"))

