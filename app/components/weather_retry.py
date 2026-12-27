"""Short per-session cooldown for failed weather calls, with explicit retry."""
import math
import time

import streamlit as st

from src import privacy
from src.weather import WeatherUnavailable

STATE = "_weather_retry_failures"
COOLDOWN_SECONDS = 30


def identity(key):
    path = privacy.FILE
    try:
        stamp = path.stat().st_mtime_ns
    except OSError:
        stamp = None
    return (key, privacy.mode(), stamp)


def clear(key):
    st.session_state.setdefault(STATE, {}).pop(identity(key), None)


def call(key, function, *args):
    failures = st.session_state.setdefault(STATE, {})
    token = identity(key)
    failure = failures.get(token)
    if failure and time.monotonic() < failure["until"]:
        remaining = math.ceil(failure["until"] - time.monotonic())
        raise failure["type"](failure["message"] + f" Automatic retry in {remaining} seconds, or select Retry weather now.")
    try:
        result = function(*args)
    except privacy.CoordinatesNotSent:
        # Consent and sharing decisions must be evaluated on every interaction.
        raise
    except WeatherUnavailable as exc:
        failures[token] = dict(until=time.monotonic() + COOLDOWN_SECONDS,
                               type=type(exc), message=str(exc))
        while len(failures) > 32:
            failures.pop(next(iter(failures)))
        raise
    failures.pop(token, None)
    return result


def button(key, widget_key):
    st.button("Retry weather now", key=widget_key, on_click=clear, args=(key,))

