"""Render every navigation page of the running app with Streamlit's AppTest and fail on any exception.
Run inside the app container (the image has no scripts/ folder, so pipe it in):
    docker compose exec -T app python - < scripts/deploy/smoke_pages.py
"""
import sys

from streamlit.testing.v1 import AppTest

PAGES = ["ask", "sites", "forecast", "data", "models", "knowledge", "copilot", "evaluation", "rag_evaluation"]
bad = []
for page in PAGES:
    at = AppTest.from_file("app/main.py", default_timeout=120)
    at.run()
    if page != "ask":
        at.switch_page(f"app_pages/{page}.py").run()
    errs = [str(e.value)[:200] for e in at.exception]
    print(f"{'FAIL' if errs else 'ok  '} {page}" + (f": {errs}" if errs else ""), flush=True)
    bad += [page] if errs else []
print(f"{len(PAGES) - len(bad)}/{len(PAGES)} pages rendered")
sys.exit(1 if bad else 0)
