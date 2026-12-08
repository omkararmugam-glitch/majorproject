"""The gate run before every commit on this branch: ruff (pyflakes + syntax errors) on the staged Python files and the
secret scan (the patterns of scripts.gridmind.check) on every staged file. Tests are run separately and named in the
commit body.

    python scripts/gate.py            # staged files
    python scripts/gate.py FILE ...   # these files

Values found by the secret scan are never printed: file and line only.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.gridmind.check import scan_secrets, staged_files  # noqa: E402

RUFF = ["--isolated", "--line-length", "120", "--select", "F,E9"]


def main(argv: list[str]) -> int:
    files = argv or staged_files()
    py = [f for f in files if f.endswith(".py") and (ROOT / f).exists()]
    ok = True
    if py:
        r = subprocess.run([sys.executable, "-m", "ruff", "check", *RUFF, *py], cwd=ROOT, check=False)
        ok &= r.returncode == 0
    problems = scan_secrets(sorted(f for f in files if (ROOT / f).exists()))
    for p in problems:
        print("SECRET-SCAN", p)
    big = [f for f in files if (ROOT / f).is_file() and (ROOT / f).stat().st_size > 5_000_000]
    for f in big:
        print("LARGE-FILE", f, f"{(ROOT / f).stat().st_size / 1e6:.1f} MB: raw data is never committed")
    ok &= not problems and not big
    print(f"gate: ruff on {len(py)} file(s), secret scan on {len(files)} file(s): {len(problems)} finding(s); "
          f"{'PASSED' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
