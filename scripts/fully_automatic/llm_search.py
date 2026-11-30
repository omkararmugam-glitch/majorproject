"""Section 7: no LLM chooses a number. Search every module for the ways an LLM can be reached, and list each one.

An LLM is reachable only through ``src.llm`` (the one client: ``generate`` / ``_client``). This script parses every
.py file under src/, app/, api/ and scripts/ and records each module that imports ``src.llm``, ``src.synthesize``,
``src.agents`` or ``src.answer`` (which call it) or a vendor SDK. Each hit is classified by what the LLM produces
there. The chain from upload to the notable windows (mapping, cleaning, training, replay, aggregates, windows) must
have no hit at all.

    python scripts/fully_automatic/llm_search.py     -> artifacts/fully_automatic/llm_search.json
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

LLM = ("src.llm", "src.synthesize", "src.agents", "src.answer", "google.genai", "google.generativeai", "anthropic",
       "openai")
CHAIN = ["src/ingestion/mapping_check.py", "src/ingestion/graph.py", "src/ingestion/ladders.py",
         "src/ingestion/train.py", "src/ingestion/identity.py", "src/ingestion/sheets.py", "src/cleaning/intake.py",
         "src/cleaning/record.py", "src/qc.py", "src/physics.py", "src/fitted.py", "src/site_training.py",
         "src/models.py", "src/expectation.py", "src/notable.py", "src/ess_map.py",
         "app/components/expectation_evidence.py", "app/components/upload_chain.py"]
WHAT = {  # what the LLM produces at each reachable site (read from the code, stated here so the output is auditable)
    "src/llm.py": "the client itself",
    "src/synthesize.py": "answer sentences from given evidence (then verified claim by claim)",
    "src/answer.py": "calls synthesis; verification decides what is kept",
    "src/agents": "the question-answering graph: routing a question to a tool, then synthesis",
    "app/components/findings.py": "the written window summary (inside summarize(), after the windows are chosen)",
    "app/components/summary.py": "the archive's window summary (user-initiated)",
    "app/components/agent.py": "Ask: a person's question",
    "api/routes/ask.py": "Ask over the API: a person's question",
    "api/routes/predict.py": "imports src.answer.run_tool only: a deterministic model call, no LLM",
}


def imports(path: Path) -> dict[str, list[int]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: dict[str, list[int]] = {}
    for n in ast.walk(tree):
        names = [a.name for a in n.names] if isinstance(n, ast.Import) else \
            [n.module or ""] if isinstance(n, ast.ImportFrom) else []
        for m in names:
            if any(m == x or m.startswith(x + ".") for x in LLM):
                out.setdefault(m, []).append(n.lineno)
    return out


def main() -> dict:
    hits = []
    for top in ("src", "app", "api", "scripts"):
        for p in sorted((ROOT / top).rglob("*.py")):
            rel = p.relative_to(ROOT).as_posix()
            found = imports(p)
            if found:
                what = next((v for k, v in WHAT.items() if rel == k or rel.startswith(k + "/")), None)
                hits.append({"module": rel, "imports": found,
                             "produces": what or ("evaluation / benchmark script" if rel.startswith("scripts/")
                                                  else "see module")})
    chain = {c: imports(ROOT / c) for c in CHAIN}
    out = {"llm_reachable_modules": hits, "chain_modules": CHAIN,
           "chain_hits": {k: v for k, v in chain.items() if v},
           "verdict": "no module on the chain from upload to the notable windows imports an LLM"
           if not any(chain.values()) else "LLM reachable on the chain"}
    dest = ROOT / "artifacts" / "fully_automatic" / "llm_search.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    r = main()
    print(r["verdict"])
    for h in r["llm_reachable_modules"]:
        print(f"  {h['module']}: {sorted(h['imports'])} -> {h['produces']}")
