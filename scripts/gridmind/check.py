"""Pre-commit checks for the GridMind RAG module: ruff, a secret scan, verify-claims (every decimal number in the
RAG docs traces to results/rag) and pytest.

    python -m scripts.gridmind.check               # ruff + secret scan + GridMind tests
    python -m scripts.gridmind.check --full        # ... + the whole test suite
    python -m scripts.gridmind.check --staged      # secret-scan the files staged for commit as well

The secret scan looks for API-key shapes and private keys. Matches are reported by file and line number with the
value masked; a value is never printed.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PATHS = ["gridmind_rag", "api/routes/rag.py", "api/rag_middleware.py", "app/app_pages/copilot.py",
         "app/app_pages/rag_evaluation.py", "app/components/rag_results.py", "tests/test_rag_results.py",
         "scripts/gridmind", "tests/test_gridmind_ingest.py", "tests/test_gridmind_retrieval.py",
         "tests/test_gridmind_graph.py", "tests/test_gridmind_api.py", "tests/test_gridmind_eval.py",
         "tests/test_gridmind_safety.py", "tests/test_gridmind_reference.py"]
# not Python: secret-scanned only (eval sets, results, docs, settings template)
SCAN_ONLY = ["data/eval_rag", "results/rag", "docs/RAG_ARCHITECTURE.md", "docs/RAG_EVALUATION.md",
             "docs/RAG_LIMITATIONS.md", ".env.example"]
SECRET_PATTERNS = {
    "openai_key": re.compile(r"sk-(?:proj-)?[A-Za-z0-9_-]{20,}"),
    "groq_key": re.compile(r"gsk_[A-Za-z0-9]{20,}"),
    "google_key": re.compile(r"AIza[0-9A-Za-z_-]{35}"),
    "aws_key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "github_token": re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "assigned_secret": re.compile(
        r"(?i)(?:api_key|apikey|secret|password|token)\s*[:=]\s*['\"][A-Za-z0-9_\-]{24,}['\"]"),
}
RUFF_RULES = "E,F,W,I,B,UP,SIM"          # pyflakes, pycodestyle, isort, bugbear, pyupgrade, simplify
# files that deliberately contain FAKE key shapes (tests of the output filter) or the patterns themselves
ALLOW = {"tests/test_gridmind_safety.py", "scripts/gridmind/check.py"}


def existing(paths):
    return [p for p in paths if (ROOT / p).exists()]


def staged_files() -> list[str]:
    out = subprocess.run(["git", "diff", "--cached", "--name-only", "--diff-filter=ACM"], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    return [line for line in out.splitlines() if line.strip()]


def scan_secrets(files: list[str]) -> list[str]:
    problems = []
    for rel in files:
        p = ROOT / rel
        if p.is_dir():
            problems += scan_secrets([q.relative_to(ROOT).as_posix() for q in p.rglob("*")
                                      if q.is_file() and "__pycache__" not in q.parts])
            continue
        if not p.is_file() or rel in ALLOW or p.suffix in (".npy", ".npz", ".db", ".png", ".parquet"):
            continue
        if p.name == ".env":
            problems.append(f"{rel}: a .env file must never be committed")
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for n, line in enumerate(text.splitlines(), start=1):
            for name, rx in SECRET_PATTERNS.items():
                if rx.search(line):
                    problems.append(f"{rel}:{n}: possible {name} (value masked)")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="run the whole test suite, not only GridMind tests")
    ap.add_argument("--staged", action="store_true", help="also scan files staged for commit")
    ap.add_argument("--no-tests", action="store_true")
    a = ap.parse_args(argv)
    ok = True
    paths = existing(PATHS)
    r = subprocess.run([sys.executable, "-m", "ruff", "check", "--line-length", "120", "--select", RUFF_RULES, *paths],
                       cwd=ROOT, check=False)
    ok &= r.returncode == 0
    files = paths + existing(SCAN_ONLY) + (staged_files() if a.staged else [])
    problems = scan_secrets(sorted(set(files)))
    for p in problems:
        print("SECRET-SCAN", p)
    print(f"secret scan: {len(problems)} finding(s) in {len(set(files))} path(s)")
    ok &= not problems
    r = subprocess.run([sys.executable, "-m", "scripts.gridmind.verify_claims"], cwd=ROOT, check=False)
    ok &= r.returncode == 0
    if not a.no_tests:
        tests = ["tests"] if a.full else [p for p in paths if p.startswith("tests/")]
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-W", "ignore", *tests],
                           cwd=ROOT)
        ok &= r.returncode == 0
    print("CHECKS", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
