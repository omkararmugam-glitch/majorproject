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
