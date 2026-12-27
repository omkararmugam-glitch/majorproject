"""Run the OPSD hourly evaluation without importing plant data into the app."""

from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

from src.forward_study import LEADS, assess, opsd


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    for name, values in opsd(args.csv).items():
        for lead in LEADS:
            try:
                result = assess(values, lead)
            except ValueError as error:
                result = {"lead_h": lead, "excluded": str(error)}
            rows.append(
                dict(
                    channel=name,
                    valid_hours=int(values.count()),
                    peak_kwh=values.max(),
                    **result,
                )
            )
    frame = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, mode="x", index=False)
    print(
        frame.groupby("lead_h")[
            [
                "matched",
                "daily_mae_kwh",
                "fixed_mae_kwh",
                "adaptive_mae_kwh",
                "coverage90",
            ]
        ].mean()
    )


if __name__ == "__main__":
    main()
