"""Every page under every state, headless: the smoke test that stops the error class, not one error.

The errors this replaces surfaced one at a time, at runtime, in front of a person: a caller updated without its callee,
a theme token used without being defined, a feature list emptied without a guard. Here every page is rendered under
every combination of

  sites      none · one unvalidated · one validated · two sites
  artifacts  present · absent for the selected site
  model      trained · reduced · none (physics only)
  upload     nothing · mid-chain · refused · completed
  archive    empty · populated · populated across a version boundary
  theme      light · dark

(tests/smoke_world.py builds them). A page PASSES when it renders with no uncaught exception AND nothing was caught by
the interface's own failure net (app/components/failure.py): a failure turned into a tidy card is still a failure. It
does not check content.

Combinations that cannot occur (e.g. a completed upload with no site registered) are skipped with the reason.
Run before any demo:   python -m pytest tests/test_smoke_matrix.py -q
Quick subset:          SMOKE_SAMPLE=12 python -m pytest tests/test_smoke_matrix.py -q   (every 12th combination)
The totals (combinations run, failed, by page) print at the end of the session.
"""
from __future__ import annotations

import html
import os
import re
import shutil
from collections import Counter

import pytest
from streamlit.testing.v1 import AppTest

from tests import smoke_world as W
from tests.test_app import MAIN

PAGES = ("ask", "sites", "forecast", "data", "models", "knowledge", "evaluation", "states")
RESULTS: list[dict] = []          # read by the terminal summary in tests/conftest.py


def _combos() -> list[W.Combo]:
    combos = W.all_combos()
    step = int(os.environ.get("SMOKE_SAMPLE") or 1)
    return combos[::step] if step > 1 else combos


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return W.build(tmp_path_factory.mktemp("smoke_world"))


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def no_client():
        raise AssertionError("the smoke test tried to create an API client")
    import src.llm as L
    from app.components import agent as A
    from app.components import upload_chain as U
    monkeypatch.setattr(L, "_client", no_client)
    monkeypatch.setattr(A, "quota", lambda: {"left": 300, "limit": 450, "day": "2026-12-19", "key": False,
                                             "enough": True})
    (tmp_path / "evaluation").mkdir()
    monkeypatch.setattr(A, "EVALUATION", tmp_path / "evaluation")
    monkeypatch.setattr(U, "AUTO_STOP_BEFORE", "train")     # a page render never starts a training run


def _failures(at) -> list[str]:
    out = [f"uncaught: {e.value}" for e in at.exception]
    try:
        out += [f"caught by the failure net in {f['step']}: {f['error']}" for f in at.session_state["_ui_failures"]]
    except KeyError:
        pass
    return out


def _text(fragment: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", fragment)).split())


def _error_cards(at) -> list[str]:
    """Error-style cards the page chose to show (handled errors). Not a failure by itself, but a normal state should
    rarely need one: they are listed in the summary so a handled-but-wrong error is visible."""
    out = []
    for h in at.get("html"):
        body = h.proto.body
        if body.lstrip().startswith("<style>"):
            continue
        for chunk in body.split('class="card card-error"')[1:]:
            title = re.search(r"<h4>(.*?)</h4>", chunk, re.S)
            first = re.search(r"<p>(.*?)</p>", chunk, re.S)
            out.append(f"{_text(title.group(1)) if title else '?'} | {_text(first.group(1))[:140] if first else ''}")
    return out


def render_all(world: W.World, c: W.Combo, tmp_path, monkeypatch, cards: dict | None = None
               ) -> dict[str, list[str]]:
    """Open every page in one session under ``c``; {page: failures}. ``cards`` collects {page: error cards shown}."""
    from app import theme
    from app.components import sitekey as K
    reg, selected = world.registries[(c.sites, c.artifacts, c.model)]
    db = tmp_path / "activity.db"
    shutil.copyfile(world.archives[c.archive], db)
    monkeypatch.setenv("SOLAR_ACTIVITY_DB", str(db))
    monkeypatch.setattr(theme, "active_theme", lambda: W.THEME_NAME[c.theme])
    slot = selected or K.NO_SITE
    bundle = W.bundle_for(world.bundles, c.upload, slot, selected)
    out: dict[str, list[str]] = {}
    with W.models_dir(reg):
        at = AppTest.from_file(MAIN, default_timeout=300)
        if selected:
            at.session_state["site_id"] = selected
        if bundle is not None:
            at.session_state["datasets"] = {slot: bundle}
        for page in PAGES:
            try:
                if page == "ask":
                    at.run()
                else:
                    at.switch_page(f"app_pages/{page}.py").run()
                out[page] = _failures(at)
                if cards is not None:
                    cards[page] = _error_cards(at)
            except Exception as exc:  # noqa: BLE001  (a timeout or a harness failure is a failure of that page)
                out[page] = [f"harness: {type(exc).__name__}: {exc}"]
    return out


@pytest.mark.parametrize("combo", _combos(), ids=lambda c: c.id)
def test_every_page_renders_under(combo, world, tmp_path, monkeypatch):
    why = W.valid(combo)
    if why:
        RESULTS.append({"combo": combo.id, "skipped": why})
        pytest.skip(why)
    cards: dict = {}
    got = render_all(world, combo, tmp_path, monkeypatch, cards)
    bad = {p: f for p, f in got.items() if f}
    RESULTS.append({"combo": combo.id, "pages": len(got), "failed": bad, "error_cards": cards})
    assert not bad, "\n".join(f"{p}: {x}" for p, fs in bad.items() for x in fs)


def summary() -> list[str]:
    run = [r for r in RESULTS if "skipped" not in r]
    if not RESULTS:
        return []
    failed = [r for r in run if r["failed"]]
    by_page = Counter(p for r in failed for p in r["failed"])
    distinct = Counter(x.split("\n")[0][:160] for r in failed for fs in r["failed"].values() for x in fs)
    lines = [f"smoke matrix: {len(run)} combinations run x {len(PAGES)} pages = {sum(r['pages'] for r in run)} "
             f"renders; {len(failed)} combinations failed; "
             f"{sum(1 for r in RESULTS if 'skipped' in r)} impossible combinations skipped",
             "  failed renders by page: " + (", ".join(f"{p} {n}" for p, n in by_page.most_common()) or "none")]
    lines += [f"  {n:4d} x {msg}" for msg, n in distinct.most_common(25)]
    shown = Counter(f"{p}: {c}" for r in run for p, cs in (r.get("error_cards") or {}).items() for c in set(cs))
    lines.append(f"  handled error cards shown (not failures; review that each is right for its state): "
                 f"{sum(shown.values())} across {len(shown)} distinct")
    lines += [f"  {n:4d} x {msg}" for msg, n in shown.most_common(25)]
    return lines
