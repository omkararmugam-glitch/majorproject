"""Errors say what happened: never a raw traceback in the interface.

Every failure the interface shows carries four things, the pattern of the version-collision message ("Nothing was
changed: the previous model version is still live"):

* **what** failed, in plain words
* **step**: where it failed (a page, a chain step, a button)
* **message**: the underlying exception, type and text
* **intact**: what is still as it was, so the reader knows nothing else broke

``show()`` renders one in the error style (an ERROR, never a refusal: it is not counted with abstentions).
``guard()`` wraps a block (the sidebar, a page) and turns any uncaught exception into one, logging the full traceback
to the console. Streamlit's own control flow (``st.rerun``, ``st.stop``, ``st.switch_page``) is a ``BaseException`` and
passes through untouched.

Each caught failure is also appended to ``st.session_state[FAILURES]``, so the headless smoke test
(tests/test_smoke_matrix.py) still sees it as a failure rather than a page that rendered.
"""
from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Optional

import streamlit as st

log = logging.getLogger(__name__)

FAILURES = "_ui_failures"

# what a page failing leaves untouched: a page only READS artifacts; writes happen in steps that say so themselves
PAGE_INTACT = ("Nothing was changed: a page only reads the registry, the models and the archive, so every registered "
               "site, model version and archived row is exactly as it was.")


def message_of(exc: BaseException) -> str:
    text = str(exc).strip()
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def record(step: str, exc: BaseException) -> None:
    try:
        st.session_state.setdefault(FAILURES, []).append({"step": step, "error": message_of(exc)})
    except Exception:                                   # no session (a bare import): logging is enough
        pass


def show(what: str, step: str, exc: BaseException | str, intact: str, action: Optional[str] = None) -> None:
    """Render one failure: what failed, in which step, the underlying message, and what is still intact."""
    from app.components.ui import e, icon
    msg = exc if isinstance(exc, str) else message_of(exc)
    st.html(f'<div class="card card-error" data-failure="1"><h4>{icon("error")}{e(what)}</h4>'
            f'<p><b>Step:</b> {e(step)}</p><p><b>Error:</b> <code>{e(msg)}</code></p>'
            f'<p>{e(intact)}</p>' + (f'<p class="meta">Next: {e(action)}</p>' if action else "") + "</div>")


@contextmanager
def guard(step: str, what: Optional[str] = None, intact: str = PAGE_INTACT,
          action: str = "reload the page; if it fails again the error above names the cause."):
    """Run a block; an uncaught exception becomes a ``show()`` card (the traceback goes to the console only)."""
    try:
        yield
    except Exception as exc:                            # BaseException (st.rerun / st.stop) passes through
        log.exception("UI failure in %s", step)
        record(step, exc)
        show(what or f"{step} could not be shown", step, exc, intact, action)
