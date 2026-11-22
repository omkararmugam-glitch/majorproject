"""Verifier specificity on hand-written negative controls (dev only, local, no API call).

Each control is a minimal false edit of a claim that the window fix or the joint fix newly verified, checked
against the same passages. SUPPORTED is a false accept. Earlier versions are read from git:

    original  8a8a7a3       3-sentence windows
    window    e70ce99       1-3 sentence windows
    joint     working tree  adds joint premises for multi-document claims

    python scripts/eval_verifier_specificity.py
"""
from __future__ import annotations

import collections
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import _bootstrap  # noqa: F401

from src.config import CFG, PROJECT_ROOT
from src.evidence import Evidence, EvidenceType
from src.verify import verify as joint
from src.verify.extract_claims import Claim, claim_numbers, classify

CONTROLS = PROJECT_ROOT / "data" / "benchmark" / "verifier_negative_controls.json"
OUT = PROJECT_ROOT / "artifacts" / "results" / "verifier_specificity.json"


def at_commit(name: str, sha: str, folder: str):
    src = subprocess.run(["git", "show", f"{sha}:src/verify/verify.py"], cwd=PROJECT_ROOT, capture_output=True,
                         check=True)
    path = Path(folder) / f"verify_{name}.py"
    path.write_bytes(src.stdout)
    spec = importlib.util.spec_from_file_location(f"verify_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    import pandas as pd
    items = json.loads(CONTROLS.read_text(encoding="utf-8"))["items"]
    bench = json.loads((PROJECT_ROOT / "data" / "benchmark" / "benchmark.json").read_text(encoding="utf-8"))
    questions = {q["id"]: q["question"] for q in bench["questions"] if q["split"] == "dev"}
    text = pd.read_parquet(CFG.KB_CHUNKS_PARQUET).set_index("chunk_id")["text"]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        versions = {"original": at_commit("original", "8a8a7a3", tmp), "window": at_commit("window", "e70ce99", tmp),
                    "joint": joint}
        for it in items:
            ev = [Evidence(i, EvidenceType.DOC, text[chunk], chunk, tier=1, raw={})
                  for i, chunk in it["passages"].items()]
            q = questions[it["qid"]]
            claim = Claim("C1", it["claim"], list(it["passages"]), classify(it["claim"], q)[0],
                          claim_numbers(it["claim"], q))
            rows.append({**it, "verdicts": {k: m.verify_claim(claim, ev).verdict for k, m in versions.items()}})
            print(it["id"], it["kind"], rows[-1]["verdicts"], flush=True)

    def scope_of(r: dict) -> tuple:
        return "all", r["kind"], "multi" if len(r["passages"]) > 1 else "single"

    summary = {}
    for scope in ("all", "single", "multi", *sorted({r["kind"] for r in rows})):
        sel = [r for r in rows if scope in scope_of(r)]
        fa = collections.Counter(k for r in sel for k, v in r["verdicts"].items() if v == "SUPPORTED")
        summary[scope] = {"n": len(sel), **{k: fa[k] for k in versions}}
        print("false accepts", scope, summary[scope])
    OUT.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
