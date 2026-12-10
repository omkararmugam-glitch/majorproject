"""requirements.txt and requirements.lock are GENERATED from the working environment (scripts/build/gen_requirements.py).

This fails when either file no longer matches what the generator would write here: a package was added, removed or
upgraded in the environment, or a new import appeared in the code, without regenerating the files. It also fails,
by design, in an environment that is not the reference one, and the message names the lines that differ.
"""
from __future__ import annotations

import difflib
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _gen():
    spec = importlib.util.spec_from_file_location("gen_requirements", ROOT / "scripts/build/gen_requirements.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_requirement_files_match_the_environment_and_the_imports():
    req, lock = _gen().render()
    for name, want in (("requirements.txt", req), ("requirements.lock", lock)):
        got = (ROOT / name).read_text(encoding="utf-8")
        diff = list(difflib.unified_diff(got.splitlines(), want.splitlines(), name, "generated", lineterm="", n=0))
        assert not diff, (f"{name} is out of date with this environment / the code's imports; run "
                          f"python scripts/build/gen_requirements.py. Differences:\n" + "\n".join(diff[:40]))


def test_every_imported_distribution_is_pinned():
    pins, dists, _ = _gen().direct()
    text = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    for d in pins:
        assert f"\n{d}==" in text or f"\n{d}[" in text, f"{d} is imported but not pinned in requirements.txt"
