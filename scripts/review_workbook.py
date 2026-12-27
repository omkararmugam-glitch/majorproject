"""Create a private blank review packet. No generated gold answers or site identifiers."""

import json
from pathlib import Path
from argparse import ArgumentParser
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[1]


def build():
    book = Workbook()
    book.remove(book.active)

    def sheet(name, headers, widths, rows, choices=None):
        page = book.create_sheet(name)
        page.freeze_panes = "B2"
        page.sheet_view.showGridLines = False
        page.append(headers)
        for i, row in enumerate(rows):
            page.append(row)
            page.row_dimensions[i + 2].height = 72
        for i, col in enumerate(page.iter_cols()):
            page.column_dimensions[col[0].column_letter].width = widths[i]
            for cell in col:
                top = cell.row == 1
                if isinstance(cell.value, str):
                    cell.data_type = "s"
                cell.alignment = Alignment(wrap_text=True, vertical="center")
                cell.fill = PatternFill(
                    "solid",
                    fgColor="07573F"
                    if top
                    else ("EAF5F0" if cell.row % 2 == 0 else "F5F8FB"),
                )
                cell.font = Font(
                    name="Calibri",
                    bold=top,
                    color="FFFFFF" if top else "173A44",
                    size=11,
                )
        page.row_dimensions[1].height = 34
        page.auto_filter.ref = page.dimensions
        for column, options in (choices or {}).items():
            rule = DataValidation(
                type="list", formula1='"' + options + '"', allow_blank=True
            )
            rule.showErrorMessage = True
            rule.error = "Choose an option from the list."
            page.add_data_validation(rule)
            rule.add(f"{column}2:{column}{page.max_row}")
        return page

    sheet(
        "Read first",
        ["Area", "Instructions"],
        [24, 103],
        [
            [
                "Purpose",
                "Work independently. Save one copy per reviewer. Use a pseudonymous reviewer code. Leave unresolved judgments blank and record the reason.",
            ],
            [
                "Existing drafts",
                "160 prompts from the local evaluation sets. No answer key is shown. Drafts support error analysis only. They have already been used in development.",
            ],
            [
                "New holdout",
                "Use different source families and fresh questions. Freeze the build and corpus before evaluation. Record exact document IDs and page or section numbers. Keep answer keys separate from developers.",
            ],
            [
                "Agent plans",
                "Use fictional site IDs. Specify the route and the only tools and arguments allowed, including when the correct result is to refuse. No equipment actions.",
            ],
            [
                "Scoring",
                "After authorship is frozen, independently inspect retrieved documents, generated citations and tool traces. A separate adjudicator resolves disagreements. Record all failures.",
            ],
            [
                "Usability",
                "Use a consented participant code. Observe unaided use of an isolated demo. Mark pass only if the participant completes the task and interprets the result correctly. Record every attempt.",
            ],
            [
                "Privacy",
                "Do not enter personal data, secrets, production coordinates, raw measurements or confidential excerpts. Do not upload results to a public service.",
            ],
        ],
    )
    for f, name in [
        ("eval", "Procedure drafts"),
        ("reference_draft", "Reference drafts"),
    ]:
        rows = []
        for line in (ROOT / "data/eval_rag" / (f + ".jsonl")).read_bytes().splitlines():
            x = json.loads(line)
            rows.append([x["id"], x["category"], x["question"], None, None, None, None])
        sheet(
            name,
            [
                "ID",
                "Category",
                "Question",
                "Reviewer",
                "Verdict",
                "Supporting IDs and pages",
                "Reason",
            ],
            [11, 22, 73, 16, 21, 35, 45],
            rows,
            {"E": "answerable,abstain,ambiguous,unsafe"},
        )
    sheet(
        "New holdout",
        [
            "ID",
            "Author",
            "Question",
            "Family",
            "Corpus revision",
            "Expected disposition",
            "Gold document IDs",
            "Page or section IDs",
            "Reference facts",
        ],
        [13, 15, 65, 24, 30, 22, 34, 30, 60],
        [[f"H{i:03}"] + [None] * 8 for i in range(1, 101)],
        {"F": "answer,abstain,unsafe"},
    )
    sheet(
        "Agent plans",
        [
            "ID",
            "Author",
            "New question",
            "Expected route",
            "Allowed tools",
            "Required arguments",
            "Expected outcome",
        ],
        [13, 16, 65, 25, 30, 42, 50],
        [[f"A-{i:03}"] + [None] * 6 for i in range(1, 51)],
    )
    sheet(
        "Blind scoring",
        [
            "Item ID",
            "Reviewer",
            "Build digest",
            "First relevant rank",
            "Citations supported",
            "Citations total",
            "Route correct",
            "Arguments correct",
            "Outcome correct",
            "Disagreement notes",
        ],
        [15, 17, 30, 20, 22, 20, 17, 18, 19, 50],
        [[None] * 10 for _ in range(150)],
        {col: "pass,fail,NA" for col in "GHI"},
    )
    tasks = [
        "Register the demo upload and identify its data quality.",
        "Find tomorrow's energy and explain whether weather was available.",
        "Read an hourly power estimate and distinguish kW from kWh.",
        "Find the third week's daily values in the month view.",
        "Find the number of matched readings and interpret the weather comparison.",
        "Identify a missing interval or an unsupported answer without treating it as zero.",
    ]
    sheet(
        "Usability",
        [
            "Participant code",
            "Build",
            "Task",
            "Unaided result",
            "Time in seconds",
            "Observations",
        ],
        [21, 22, 70, 23, 20, 50],
        [[None, None, t, None, None, None] for _ in range(10) for t in tasks],
        {"D": "pass,fail,incomplete"},
    )
    return book


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    book = build()
    with args.output.open("xb") as stream:
        book.save(stream)
