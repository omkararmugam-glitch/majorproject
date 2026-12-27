"""Headless, warm Streamlit page navigation with no remote weather or model calls."""

import json
import os
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import psutil
from streamlit.testing.v1 import AppTest

from app.components import activity, agent
from scripts.benchmark_local import stats


def main():
    root = Path(__file__).resolve().parents[1]
    quota = {"left": 0, "limit": 0, "day": "offline", "key": False, "enough": False}
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.dict(
            os.environ,
            {
                activity.DB_ENV: str(Path(tmp) / "bench.db"),
                "SOLAR_COORDINATE_SHARING": "never",
                "SOLAR_API_URL": "",
            },
        ),
        patch.object(agent, "quota", return_value=quota),
        patch("src.llm._client", side_effect=RuntimeError("Offline benchmark")),
        patch("urllib.request.urlopen", side_effect=RuntimeError("Offline benchmark")),
    ):
        app = AppTest.from_file(str(root / "app/main.py"), default_timeout=90)
        app.session_state["site_id"] = "hit_2010"
        app.run()
        timings = {name: [] for name in ("data", "sites", "forecast", "overview")}
        for lap in range(6):
            for page in timings:
                start = time.perf_counter()
                app.switch_page(f"app_pages/{page}.py").run()
                elapsed = 1000 * (time.perf_counter() - start)
                if (
                    app.exception
                    or app.session_state["_ui_failures"]
                    or app.session_state["site_id"] != "hit_2010"
                ):
                    raise RuntimeError(f"Navigation failed on {page}")
                if lap:
                    timings[page].append(elapsed)

        print(
            json.dumps(
                {
                    "scope": "Streamlit AppTest, hit_2010 selected, local only, excludes browser paint and first lap",
                    "pages": {k: stats(v) for k, v in timings.items()},
                    "all": stats([ms for values in timings.values() for ms in values]),
                    "peak_bytes": getattr(
                        psutil.Process().memory_info(), "peak_wset", None
                    ),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
