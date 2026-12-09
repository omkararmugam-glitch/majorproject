"""Refusal versus error: one classification used everywhere.

A **refusal** (an abstention, a "cannot train", a "nothing attached") is a RESULT: the data or the question cannot
support an answer, and saying so is the system working. It is counted with abstentions.

An **error** is the system failing: a path collision, an already-exists condition, a missing directory or file, a
permission problem, a database failure, a defect in the code (TypeError, AttributeError, KeyError, ...). It is never a
refusal and never counted with abstentions; it is shown in the error style with what is still intact.

Domain refusals in this codebase are ``ValueError`` subclasses (``NoSite``, ``NoGeometry``, ``InsufficientHistory``,
``Refused``, ``TargetRefused``, ``LeakageError``...), so the rule is: an ``OSError`` (``FileExistsError``,
``FileNotFoundError``, ``PermissionError``, ``NotADirectoryError``, ...) or any non-``ValueError`` exception is internal.
"""
from __future__ import annotations

import sqlite3

# exceptions that are always the system's fault, whatever the message says
INTERNAL = (OSError, sqlite3.Error, TypeError, AttributeError, NameError, ImportError, LookupError, AssertionError,
            RuntimeError, ArithmeticError, MemoryError, NotImplementedError)

TOOL_ERROR = "TOOL_ERROR"          # answer code: a routed tool failed internally (an error, not an abstention)
ERROR_CODES = ("LLM_UNAVAILABLE", TOOL_ERROR)


def is_internal(exc: BaseException) -> bool:
    """True for a technical failure (an error), False for a domain refusal (a ValueError subclass that is not also an
    OSError)."""
    if isinstance(exc, OSError):
        return True
    return not isinstance(exc, ValueError)          # anything that is not a domain refusal is the system failing


def is_domain_refusal(exc: BaseException) -> bool:
    """Stricter than ``not is_internal`` for the upload path: a refusal is a ValueError SUBCLASS defined in this
    codebase (``src.*``). A plain ValueError raised by a library ('cannot convert float NaN to integer', pvdaq_1416)
    is the system failing, never a refusal."""
    return (isinstance(exc, ValueError) and not isinstance(exc, OSError) and type(exc) is not ValueError
            and type(exc).__module__.startswith("src"))


def explain(exc: BaseException, stage: str) -> dict:
    """A specific, person-readable account of an exception raised while ``stage`` (e.g. "reading the file") ran.

    {"rule", "detail", "action", "error", "exception"}: ``error`` is True for an internal error (counted as a failure,
    never as a refusal) and False for a domain refusal. The traceback is NEVER part of what is shown; the caller logs it
    (and may keep it in a field that is not displayed)."""
    t = type(exc).__name__
    msg = str(exc)
    if is_domain_refusal(exc):
        return {"rule": f"Refused while {stage}", "detail": msg or t, "error": False, "exception": f"{t}: {msg}",
                "action": "correct that in the file (or the choices made on the earlier steps) and try again."}
    if isinstance(exc, KeyError):
        what = f"it needed the column or field {exc.args[0]!r}, which was not there at that point" if exc.args else \
            "it needed a column or field that was not there"
    elif isinstance(exc, MemoryError):
        what = "the record is too large to hold in memory at this step (split it by date and upload the parts)"
    elif isinstance(exc, (ZeroDivisionError, OverflowError, FloatingPointError)):
        what = f"a calculation had no valid value ({t}: {msg})"
    elif isinstance(exc, ValueError) and "nan" in msg.lower():
        what = f"a value was missing where a number was needed ({msg})"
    else:
        what = f"{t}: {msg}" if msg else t
    return {"rule": f"Internal error while {stage}",
            "detail": f"{what}. This is a fault in this software, not a problem found in your file; the full "
                      "traceback was written to the log, and nothing was registered or trained.",
            "action": "try again; if it repeats, choose the columns by hand on the mapping step, or report the file "
                      "name and the time shown.",
            "error": True, "exception": f"{t}: {msg}"}
