"""Generate requirements.txt and requirements.lock FROM the working Python 3.12 environment.

    python scripts/build/gen_requirements.py            # write both files
    python scripts/build/gen_requirements.py --check    # exit 1 if either file differs from what would be written

requirements.txt: one pin per distribution the code IMPORTS (found by scanning every .py file in src/, app/, api/, reports/,
gridmind_rag/, scripts/ and tests/ with ast, including string-named dynamic imports such as _optional("xgboost")), plus the few the code needs without importing them (RUNTIME_ONLY,
each with its reason). The version is the one installed in this environment, except where a saved run record says
a different version produced the recorded results (RECORDED_OVERRIDES, each with its evidence).
requirements.lock: the same pins plus every transitive dependency (from each distribution's own metadata, with
environment markers evaluated here), pinned to the installed version. Nothing is resolved from the network.
"""
from __future__ import annotations

import ast
import importlib.metadata as md
import re
import sys
from pathlib import Path

from packaging.markers import default_environment
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[2]
SCAN = ("src", "app", "api", "gridmind_rag", "reports", "scripts", "tests")
# calls that import a module named by a string literal (src/models.py loads xgboost / lightgbm this way)
DYNAMIC_IMPORTS = {"import_module", "_optional", "__import__", "find_spec", "importorskip"}

# needed at run time but never imported by name
RUNTIME_ONLY = {
    "uvicorn[standard]": "serves api/ (python -m uvicorn api.main:app); the [standard] extras as before",
    "psycopg-binary": "the compiled backend psycopg loads at run time",
    "openpyxl": "pandas' .xlsx engine (pd.read_excel)",
    "ruptures": "pvanalytics' data-shift detection, used by src/qc.py (pvanalytics lists it as optional)",
    "ruff": "the lint step of scripts/gate.py (python -m ruff)",
}
# a saved run record names the version that produced the recorded results, and it differs from the installed one
RECORDED_OVERRIDES = {
    "sentence-transformers": ("5.7.0", "data/processed/kb_index_meta.json, artifacts/results/retrieval_eval.json, "
                                       "artifacts/results/retrieval_pool_current_index.json and "
                                       "data/benchmark/benchmark.json record sentence_transformers 5.7.0 (index "
                                       "built 2026-11-20). 6.3.0 was installed on 2026-11-30 and is what this "
                                       "environment has; see docs/REPRODUCIBILITY.md"),
}
COMMENTS = {
    "torch": "CPU build (+cpu wheel from the PyTorch index)",
    "pvanalytics": "QC routines: QCRad limits, consistency, clipping, stale values, daytime",
}


def _canon(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def imported_roots() -> dict[str, set[str]]:
    """{top-level module: the full dotted names imported under it}"""
    local = {p.stem for d in SCAN for p in (ROOT / d).rglob("*.py")} | set(SCAN)
    roots: dict[str, set[str]] = {}
    for d in SCAN:
        for p in (ROOT / d).rglob("*.py"):
            try:
                tree = ast.parse(p.read_text(encoding="utf-8"))
            except (SyntaxError, UnicodeDecodeError):
                continue
            for n in ast.walk(tree):
                if isinstance(n, ast.Import):
                    names = [a.name for a in n.names]
                elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
                    names = [n.module] + [f"{n.module}.{a.name}" for a in n.names]    # from google import genai
                elif (isinstance(n, ast.Call) and n.args and isinstance(n.args[0], ast.Constant)
                      and isinstance(n.args[0].value, str) and re.fullmatch(r"[A-Za-z_][\w.]*", n.args[0].value)
                      and (getattr(n.func, "attr", None) or getattr(n.func, "id", None)) in DYNAMIC_IMPORTS):
                    names = [n.args[0].value]                 # _optional("xgboost"), importlib.import_module("x")
                else:
                    continue
                for m in names:
                    r = m.split(".")[0]
                    if r not in local and r not in sys.stdlib_module_names:
                        roots.setdefault(r, set()).add(m)
    return roots


def _provides(dist: str, module: str) -> bool:
    """True when ``dist`` installs ``module`` (a dotted name): used to split a namespace package (google.*)."""
    parts = module.split(".")
    want = ["/".join(parts[:2]) + "/", "/".join(parts[:2]) + ".py"] if len(parts) > 1 else [parts[0] + "/"]
    return any(str(f).replace("\\", "/").startswith(tuple(want)) for f in (md.distribution(dist).files or []))


def direct() -> tuple[dict[str, str], dict[str, list[str]], list[str]]:
    """{distribution: pin}, {distribution: [modules imported]}, [imported modules no installed distribution provides]"""
    pkg = md.packages_distributions()
    dists: dict[str, list[str]] = {}
    missing = []
    for root, modules in sorted(imported_roots().items()):
        names = sorted(set(pkg.get(root) or []))
        if not names:
            missing.append(root)
            continue
        if len(names) > 1:                               # a namespace shared by several distributions
            deep = [m for m in modules if "." in m] or list(modules)
            names = [d for d in names if any(_provides(d, m) for m in deep)] or names
        for d in names:
            dists.setdefault(_canon(d), []).append(root)
    for spec in RUNTIME_ONLY:
        dists.setdefault(_canon(Requirement(spec).name), [])
    pins = {}
    for d in dists:
        pins[d] = RECORDED_OVERRIDES[d][0] if d in RECORDED_OVERRIDES else md.version(d)
    return pins, dists, missing


def closure(names) -> dict[str, str]:
    """Every installed distribution reachable from ``names`` through Requires-Dist (markers evaluated here)."""
    env = default_environment()
    seen: dict[str, str] = {}
    done: dict[str, set[str]] = {}                       # distribution -> extras already expanded
    todo = [(Requirement(s).name, set(Requirement(s).extras)) for s in names]
    while todo:
        name, extras = todo.pop()
        key = _canon(name)
        if key in done and extras <= done[key]:
            continue
        try:
            dist = md.distribution(name)
        except md.PackageNotFoundError:                  # an optional dependency that is not installed
            continue
        done[key] = done.get(key, set()) | extras
        seen[key] = dist.version
        for r in dist.requires or []:
            req = Requirement(r)
            if req.marker is None or any(req.marker.evaluate({**env, "extra": e}) for e in (extras or {""})):
                todo.append((req.name, set(req.extras)))
    return seen


def render() -> tuple[str, str]:
    pins, dists, missing = direct()
    specs = {_canon(Requirement(s).name): s for s in RUNTIME_ONLY}
    head = [f"# Python {sys.version.split()[0]} (the reference; see .python-version and docs/PYTHON_3_14_MIGRATION.md)",
            "# GENERATED by scripts/build/gen_requirements.py from the working environment; do not edit by hand.",
            "# One pin per distribution the code imports (or needs at run time); transitive pins: requirements.lock"]
    if missing:
        head.append(f"# imported but provided by no installed distribution (optional): {', '.join(missing)}")
    req = head + ["", "--extra-index-url https://download.pytorch.org/whl/cpu    # torch's +cpu build", ""]
    for d in sorted(pins):
        name = specs.get(d, d)
        why = []
        if d in RECORDED_OVERRIDES:
            why.append(f"RECORDED version, installed {md.version(d)}: {RECORDED_OVERRIDES[d][1]}")
        elif d in RUNTIME_ONLY or name in RUNTIME_ONLY:
            why.append(RUNTIME_ONLY.get(name) or RUNTIME_ONLY[d])
        if d in COMMENTS:
            why.append(COMMENTS[d])
        line = f"{name}=={pins[d]}"
        req.append(line + (f"    # {'; '.join(why)}" if why else ""))
    lock_pins = closure([specs.get(d, d) for d in pins])
    lock_pins.update({d: v for d, v in pins.items()})
    lock = head[:1] + ["# GENERATED by scripts/build/gen_requirements.py: requirements.txt plus every transitive "
                       "dependency, at the installed version (environment markers evaluated on this machine)",
                       f"# {len(lock_pins)} distributions", "",
                       "--extra-index-url https://download.pytorch.org/whl/cpu    # torch's +cpu build", ""]
    lock += [f"{d}=={v}" for d, v in sorted(lock_pins.items())]
    return "\n".join(req) + "\n", "\n".join(lock) + "\n"


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    req, lock = render()
    targets = {ROOT / "requirements.txt": req, ROOT / "requirements.lock": lock}
    if "--check" in argv:
        bad = [p.name for p, t in targets.items() if not p.exists() or p.read_text(encoding="utf-8") != t]
        print("up to date" if not bad else f"out of date: {bad}")
        return 1 if bad else 0
    for p, t in targets.items():
        p.write_text(t, encoding="utf-8")
    print(f"wrote requirements.txt ({req.count(chr(10)) - 4} lines) and requirements.lock")
    return 0


if __name__ == "__main__":
    sys.exit(main())
