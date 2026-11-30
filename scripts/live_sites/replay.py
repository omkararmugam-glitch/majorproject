"""Replay over the measured record (hit_2010): the scheduler with a ReplayClock walking 2010 in hourly steps.

Idempotent: re-running a range inserts nothing new. No LLM or agent call; nothing written to artifacts/evaluation/.

    python scripts/live_sites/replay.py [--start 2010-01-01] [--end 2010-12-31] [--step-min 60]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from app.components import scheduler as S  # noqa: E402
from app.components.demo_guard import install  # noqa: E402
from src.config import CFG  # noqa: E402

install()                                            # this process cannot write to artifacts/evaluation/


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--start", default="2010-01-01")
    a.add_argument("--end", default="2010-12-31 23:59")
    a.add_argument("--step-min", type=int, default=60)
    args = a.parse_args()
    from src.registry import site_geometry
    off = pd.Timedelta(hours=site_geometry(CFG.FROZEN_EVALUATION_SITE_ID)["utc_offset_hours"])
    clock = S.ReplayClock((pd.Timestamp(args.start) - off).tz_localize("UTC") + pd.Timedelta(minutes=30),
                          (pd.Timestamp(args.end) - off).tz_localize("UTC"), pd.Timedelta(minutes=args.step_min))
    t0 = time.time()
    out = S.run(clock, CFG.FROZEN_EVALUATION_SITE_ID, "replay")
    out["seconds"] = round(time.time() - t0, 1)
    out["range"] = [args.start, args.end]
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
