"""Demo safety: this process cannot write to ``artifacts/evaluation/``.

An audit hook refuses every write, create, rename, link or delete under that folder for the whole dashboard
process, whichever module attempts it. Reads are untouched. Audit hooks cannot be removed once installed, so
Streamlit reruns and reloads do not lift the guard. Scoring and analysis run as separate scripts.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

PROTECTED = os.path.normcase(os.path.abspath(Path(__file__).resolve().parents[2] / "artifacts" / "evaluation"))
_FLAG = "_solar_evaluation_write_guard"
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
_PATH_EVENTS = {"os.mkdir": (0,), "os.remove": (0,), "os.rmdir": (0,), "os.rename": (0, 1), "os.link": (1,),
                "os.symlink": (1,), "os.truncate": (0,), "shutil.rmtree": (0,), "shutil.copyfile": (1,),
                "shutil.move": (0, 1)}


class EvaluationWriteBlocked(PermissionError):
    pass


def is_protected(path) -> bool:
    if isinstance(path, int) or path is None:
        return False
    p = os.path.normcase(os.path.abspath(os.fsdecode(path)))
    return p == PROTECTED or p.startswith(PROTECTED + os.sep)


def check(event: str, args: tuple) -> None:
    if event == "open":
        path, mode, flags = args
        writing = any(c in mode for c in "wax+") if isinstance(mode, str) else bool((flags or 0) & _WRITE_FLAGS)
        targets = (path,) if writing else ()
    elif event in _PATH_EVENTS:
        targets = tuple(args[i] for i in _PATH_EVENTS[event] if i < len(args))
    else:
        return
    if any(is_protected(p) for p in targets):
        raise EvaluationWriteBlocked(f"the dashboard cannot write to artifacts/evaluation ({event})")


def install() -> None:
    if not getattr(sys, _FLAG, False):
        sys.addaudithook(check)
        setattr(sys, _FLAG, True)
