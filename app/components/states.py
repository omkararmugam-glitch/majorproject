"""The states nobody demos, each designed: it names the ACTUAL cause (never a list of possible ones) and the one
next action. A refusal or a gate decision is slate; a technical failure is the error style; a mode is a banner.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd
import streamlit as st

from app.components import fmt, ui

DATA_PAGE, SITES_PAGE, ASK_PAGE = "app_pages/data.py", "app_pages/sites.py", "app_pages/ask.py"


def no_site() -> None:
    ui.empty_state("No site is registered", "There is no site with trained models in artifacts/models/, so nothing "
                   "can be predicted for a measured plant.", "on Sites, train a model on uploaded data, or enter the "
                   "plant's specification to use the physics model.", glyph="site")
    st.page_link(SITES_PAGE, label="Go to Sites")


def no_dataset(what_needs_it: str) -> None:
    ui.empty_state("No dataset loaded", f"{what_needs_it} needs a dataset, and none is loaded in this session.",
                   "on Data, upload a .csv or .xlsx file, or use the bundled 2010 dataset.")
    st.page_link(DATA_PAGE, label="Go to Data")


def mapping_pending(name: str, open_items: list[str]) -> None:
    ui.notice("; ".join(open_items), "caution", "caution",
              f"{name}: one thing could not be detected, so it is asked rather than guessed")


def schema_rejected(name: str, failures: list[dict], clean_error: Optional[str] = None) -> None:
    with ui.card("refused"):
        ui.card_head(f"{name} was rejected at schema validation", "refused",
                     chips=[f"{len(failures)} problem{'s' if len(failures) != 1 else ''}"] if failures else [])
        st.markdown("Cleaning, EDA and prediction stay off for this file. Each problem below names the column.")
        if failures:
            st.dataframe(pd.DataFrame(failures), hide_index=True,
                         column_config={"problem": st.column_config.TextColumn(width="large")})
        if clean_error:
            st.markdown(f"The schema is valid but cleaning stopped: {clean_error}")
        st.html('<div class="meta">Next: fix those columns in the file and upload it again, or correct the detected '
                "mapping above if a column was matched wrongly.</div>")


def different_site(reasons: list[str]) -> None:
    with ui.card("caution"):
        ui.card_head("Different site: the 2010 models are not used for this data", "caution", glyph="site")
        st.markdown("Cleaning and EDA ran. The 2010 models were trained on one module at one location, so their "
                    "predictions would not be valid here.")
        for r in reasons:
            st.markdown(f"- {r}")
        st.html('<div class="meta">Next: on Sites, train a model on this file, or enter the plant\'s capacity, tilt and '
                "azimuth to use the physics model now.</div>")
    st.page_link(SITES_PAGE, label="Train a model or use the physics model")


def quota_exhausted(used: int, limit: int, resets: str) -> None:
    ui.notice(f"Daily call budget used ({used}/{limit}). New questions are not sent until {resets}. Questions asked "
              "before are still answered from the cache.", "refused", "clock", "Daily LLM budget reached")


def no_key() -> None:
    ui.notice("No API key is configured. Set GEMINI_API_KEY and restart the app. Questions asked before are still "
              "answered from the cache.", "refused", "lock", "New questions cannot be sent")


def api_unreachable(detail: str) -> None:
    """Not the budget and not cached-only: the request was sent and the service did not answer."""
    ui.error_state("The language model service could not be reached",
                   f"The request was sent but no answer came back ({detail}). This is a technical failure, not an "
                   "abstention: the system reached no decision. Today's budget and the cached-only setting are not the "
                   "cause.", "ask again in a minute; questions asked before still work from the cache.",
                   glyph="offline")


def provider_quota(detail: str) -> None:
    ui.error_state("The language model provider refused the call (quota)",
                   f"The provider answered with a quota error ({detail}) although this app's own counter had calls "
                   "left. Its limits and the app's counter disagree.", "wait for the reset; cached questions still work.",
                   glyph="clock")


def cached_only_banner(toggle) -> None:
    """Before a question is asked, not as a refusal after it: the mode, its effect, and the switch, inline."""
    with ui.card("caution"):
        ui.card_head("Cached answers only: new questions will not be sent", "caution", glyph="lock")
        st.markdown("Questions asked before are still answered, at no cost. Use this while grading blind.")
        toggle("cached_only_banner")


def retrieval_empty(best: Optional[float], threshold: float) -> None:
    ui.notice(f"The most relevant passage scored {fmt.prob(best)}, below the {fmt.prob(threshold)} needed to answer "
              "from it. The knowledge base does not cover this; the agent would abstain (A2) rather than guess. "
              "Next: rephrase with the terms a report would use, or check the known gaps below.",
              "refused", "search", "Nothing relevant enough was retrieved")


# Measured 2026-11-23 on this machine: train_site_models on the bundled 2010 file (18,581 rows, both conditional
# models, no forecast horizons) took 479 s. The estimate scales that measurement by row count.
MEASURED_TRAINING_S, MEASURED_TRAINING_ROWS = 479.0, 18_581


def training_progress(n_rows: int, n_days: int):
    """Training blocks for minutes: say so, with the estimate from a measured run, before it starts."""
    minutes = MEASURED_TRAINING_S * n_rows / MEASURED_TRAINING_ROWS / 60
    return ui.progress("Training models for this site",
                       f"Expect about {max(1, round(minutes))} min for {fmt.count(n_rows)} rows ({fmt.count(n_days)} "
                       f"days): the 2010 file's {fmt.count(MEASURED_TRAINING_ROWS)} rows took "
                       f"{MEASURED_TRAINING_S / 60:.0f} min on this machine. The page waits until it finishes")
