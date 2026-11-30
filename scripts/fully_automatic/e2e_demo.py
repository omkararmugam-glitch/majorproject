"""End-to-end demo run on the real Data page (AppTest, headless): upload the raw HIT workbook and let the chain run
to the findings with live summaries. Every step is timed; LLM calls are counted from the budget file. The registered
site and its cached summaries are LEFT in place (the demo needs them).

    python scripts/fully_automatic/e2e_demo.py OUT.json

The process asks Windows not to idle into standby while it runs: a laptop in Modern Standby stalls training, and
AppTest's per-run limit then expires (this happened on the first run: see artifacts/fully_automatic/e2e.json)."""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[1])
if sys.platform == "win32":                    # no idle standby while this process runs (no setting is changed)
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from streamlit.testing.v1 import AppTest  # noqa: E402

from app.components import findings as F  # noqa: E402
from app.components import upload_chain as U  # noqa: E402
from src.llm_budget import remaining  # noqa: E402

timings: dict = {}


def timed(name, fn):
    def wrap(*a, **k):
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            timings[name] = round(time.perf_counter() - t, 1)
            print(f"[{time.strftime('%H:%M:%S')}] {name}: {timings[name]} s", flush=True)
    return wrap


for step in ("detect", "clean", "check", "register"):
    U.RUNNERS[step] = timed(step, U.RUNNERS[step])
U._train = timed("train", U._train)
U._auto_confirm = timed("confirm", U._auto_confirm)
_run = F.run


def run_with_progress(site_id, **kw):
    marks = {}
    prog = kw.pop("progress", None)

    def p(step, info):
        marks[f"{step}{' ' + str(info.get('i')) if 'i' in info else ''}"] = time.perf_counter()
        print(f"[{time.strftime('%H:%M:%S')}] findings: {step} {info}", flush=True)
        if prog:
            prog(step, info)
    out = _run(site_id, progress=p, **kw)
    timings["findings"] = out.get("timings_s")
    return out


F.run = run_with_progress

before = remaining()
t0 = time.perf_counter()
data = (ROOT / "data" / "raw" / "Solar PV HIT-data.xlsx").read_bytes()
at = AppTest.from_file(str(ROOT / "app" / "main.py"), default_timeout=3600)
at.run()
at.switch_page("app_pages/data.py").run()
at.file_uploader[0].set_value(("Solar PV HIT-data.xlsx", data,
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")).run()
total = round(time.perf_counter() - t0, 1)
after = remaining()
exc = [e.value for e in at.exception]
sid = at.session_state["site_id"] if "site_id" in at.session_state else None
html = "\n".join(n.proto.body for n in at.get("html") if not n.proto.body.lstrip().startswith("<style>"))
i = html.find('<div class="card card-')
md = [str(m.value) for m in at.markdown]
res = {"site_id": sid, "exceptions": exc, "total_s": total, "timings_s": timings, "llm_calls": before - after,
       "llm_remaining_after": after, "outcome_card": html[i:i + 600],
       "expanders": [e.label for e in at.expander], "markdown_head": md[:12]}
OUT.write_text(json.dumps(res, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
print(json.dumps(res, indent=1, default=str, ensure_ascii=False)[:4000])
