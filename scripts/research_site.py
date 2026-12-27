"""Compare candidates against declared site physics in an isolated directory."""

from argparse import ArgumentParser
from pathlib import Path

from src.research_ml import conditional
from src.site_data import load_site_clean


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("site")
    p.add_argument("output", type=Path)
    p.add_argument("--capacity-w", type=float, required=True)
    p.add_argument("--gamma", type=float, required=True)
    p.add_argument(
        "--origin", choices=["synthetic", "measured", "unknown"], required=True
    )
    p.add_argument("--candidate", default="hist_gradient_boosting")
    p.add_argument("--night-zero", action="store_true")
    args = p.parse_args()
    data = load_site_clean(args.site).set_index("timestamp")
    result = conditional(
        data,
        args.capacity_w,
        args.gamma,
        args.candidate,
        args.output,
        args.origin,
        args.night_zero,
    )
    print(result["metrics"])


if __name__ == "__main__":
    main()
