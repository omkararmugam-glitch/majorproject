"""Generate ``docs/RAG_EVALUATION.md`` from saved results only, and verify that every number in the RAG docs traces
to a results file.

* ``write_evaluation_doc``: reads ``results/rag/retrieval/retrieval_eval.json`` (procedures collection),
  ``results/rag/reference/*.json`` (reference collection, reviewed questions only; never ``draft``), every
  ``results/rag/live/*/report.json`` and ``results/rag/estimates/*.json``. Anything without a real run is written
  as "not yet measured". Mock runs (``results/rag/mock``) are never read.
* ``verify_claims``: every decimal number and percentage in the RAG docs must appear in a tracked results JSON
  (``results/rag`` except ``mock`` and ``draft`` folders), formatted as the docs format it, or be a configuration
  constant (``Settings`` defaults, confidence weights). Integers are not checked (clause numbers, thresholds and
  counts are too ambiguous); the generated tables print metrics as decimals so they are checked.
"""
from __future__ import annotations

import re
from pathlib import Path

from gridmind_rag.config import PROJECT_ROOT, Settings
from gridmind_rag.io_utils import atomic_write_text, read_json

DOCS = ["docs/RAG_EVALUATION.md", "docs/RAG_ARCHITECTURE.md", "docs/RAG_LIMITATIONS.md"]
NOT_MEASURED = "not yet measured"
_DEC = re.compile(r"(?<![\w.])-?\d+\.\d+(?![\w.])")
_PCT = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s?%")


def _f(m, digits=3) -> str:
    if not isinstance(m, dict) or m.get("value") is None:
        return NOT_MEASURED
    lo, hi = m["ci95"]
    return f"{m['value']:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def _rel(p: Path) -> str:
    return p.resolve().relative_to(PROJECT_ROOT).as_posix()


def _retrieval_section(settings: Settings) -> list[str]:
    path = settings.results_dir / "retrieval" / "retrieval_eval.json"
    r = read_json(path)
    out = ["## 1. Retrieval (no LLM)", ""]
    if not r:
        return out + [f"Retrieval-only evaluation: {NOT_MEASURED}. "
                      "Run `python -m gridmind_rag.cli eval-retrieval`.", ""]
    out += [f"Source: `{_rel(path)}` (created {r['created_at']}; embedder `{r['embedder']}`; index content hash "
            f"`{r['index_content_hash']}`; {r['n_chunks']} chunks).", "",
            f"Answerable eval items: n = {r['n_items']} (human-reviewed: {r['n_reviewed_items']}). Gold = {r['gold']}. "
            f"Filters = {r['filters']}. Values: mean [bootstrap 95% CI].", "",
            "| method | hit@1 | hit@3 | hit@5 | recall@5 | MRR |", "|---|---|---|---|---|---|"]
    for m, t in r["overall"].items():
        if isinstance(t, str):
            out.append(f"| {m} | {t} | | | | |")
            continue
        out.append(f"| {m} | {_f(t['hit@1'])} | {_f(t['hit@3'])} | {_f(t['hit@5'])} | {_f(t['recall@5'])} | "
                   f"{_f(t['mrr'])} |")
    out += ["", "hit@1 by category (same source):", "", "| category | " + " | ".join(r["overall"]) + " |",
            "|---|" + "---|" * len(r["overall"])]
    for cat, tab in r["by_category"].items():
        out.append(f"| {cat} (n={next(iter(v['n'] for v in tab.values() if isinstance(v, dict)))}) | " + " | ".join(
            _f(v["hit@1"]) if isinstance(v, dict) else v for v in tab.values()) + " |")
    out.append("")
    return out


def _graph_section(settings: Settings) -> list[str]:
    reports = sorted((settings.results_dir / "live").glob("*/report.json"))
    out = ["## 2. Answer quality, abstention, cost: ablation (live LLM)", ""]
    if not reports:
        return out + [f"Answer correctness, citation support, groundedness, abstention precision/recall, the 4-arm "
                      f"ablation and calibration: **{NOT_MEASURED}**. No live run exists under `results/rag/live/` "
                      "(no API key was available when this document was generated). Run the commands in the README "
                      "quickstart, then regenerate this file with `python -m gridmind_rag.cli eval-docs`.", "",
                      "Mock runs (`--mock`) exercise the same code path with a deterministic extractive model and "
                      "judge; they are pipeline tests and are not reported here.", ""]
    for p in reports:
        r = read_json(p)
        arms = list(r["arms"])
        out += [f"### Run `{r['run_id']}`", "",
                f"Source: `{_rel(p)}`. {r['label']}; status: {r['status']}; model `{r['settings']['model']}`; "
                f"judge same model as generator: {r['judge_same_as_generator']}; human-reviewed items: "
                f"{r['n_reviewed_items']}.", "", "| metric | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
        from gridmind_rag.evaluation.runner import ROW_KEYS, ROW_NAMES
        for k in ROW_KEYS:
            out.append(f"| {ROW_NAMES.get(k, k)} | " + " | ".join(_f(r["arms"][a].get(k)) for a in arms) + " |")
        out.append("| latency p50 / p95 ms | " + " | ".join(
            f"{r['arms'][a]['latency_ms_p50']} / {r['arms'][a]['latency_ms_p95']}" for a in arms) + " |")
        if r.get("paired_vs_plain"):
            out += ["", "Paired difference vs plain (arm minus plain; a CI containing 0 is no measured difference):",
                    "", "| arm | correctness | abstention correct | LLM calls |", "|---|---|---|---|"]
            for a, d in r["paired_vs_plain"].items():
                out.append(f"| {a} | {_f(d['correctness_judge'])} | {_f(d['abstention_correct'])} | "
                           f"{_f(d['llm_calls'])} |")
        c = r.get("calibration")
        if c:
            out += ["", f"Calibration ({c['arm']} arm): {c['definition']}.", ""]
            for part in ("dev", "test"):
                q = c[part]
                out += [f"{part}: n = {q['n']}, accuracy {_f(q['accuracy'])}, ECE {q['ece_5bin']}, AUROC {q['auroc']}",
                        "", "| confidence bucket | n | mean confidence | accuracy |", "|---|---|---|---|"]
                out += [f"| {b['bin']} | {b['n']} | {b['mean_confidence']} | {_f(b['accuracy'])} |"
                        for b in q["by_bucket"]]
                out.append("")
        out.append("")
    return out


def _estimate_section(settings: Settings) -> list[str]:
    out = ["## 3. What a live run costs (estimate, not a measurement)", ""]
    files = sorted((settings.results_dir / "estimates").glob("estimate_*.json"))
    if not files:
        return out + [f"{NOT_MEASURED}. Run `python -m gridmind_rag.cli eval-estimate --profile lean`.", ""]
    out += ["| profile | items | arms | expected calls | worst-case calls | days at the daily limit "
            "(expected / worst) |",
            "|---|---|---|---|---|---|"]
    for p in files:
        e = read_json(p)
        out.append(f"| {e['profile']} | {e['n_items']} | {', '.join(e['arms'])} | {e['expected_calls']} | "
                   f"{e['worst_case_calls']} | {e['days_expected']} / {e['days_worst_case']} |")
    out += ["", "Sources: " + ", ".join(f"`{_rel(p)}`" for p in files) + ". " + read_json(files[0])["note"] + ".", ""]
    return out


def _reference_section(settings: Settings) -> list[str]:
    """Reference collection (real published PV reports). Its own section: never pooled with the procedures results."""
    root = settings.results_dir / "reference"
    out = ["## 5. Reference collection (real published PV reports)", "",
           "A separate collection with its own eval set (`data/eval_rag/reference_draft.jsonl`) and results folder "
           "(`results/rag/reference/`). Its numbers are never pooled with the procedures results above. Draft checks "
           "on unreviewed questions (`results/rag/reference/draft/`) are not results and are not reported.", ""]
    b = read_json(root / "index_build.json")
    if b:
        full = b.get("last_full") or {}
        out += [f"Index: {b['last']['n_documents']} documents, {b['last']['n_chunks']} page/paragraph chunks, "
                f"embedder `{b['last']['embedder']}` (source: `{_rel(root / 'index_build.json')}`)."]
        if full:
            out.append(f"Last full build (every chunk embedded): {full['build']['seconds']} s on the author's CPU; "
                       f"page text came from: {', '.join(sorted(set(full.get('page_origin', {}).values()))) or 'n/a'}.")
        out.append("")
    r = read_json(root / "retrieval_eval.json")
    if not r or r.get("draft"):
        out += [f"Retrieval on human-reviewed reference questions: **{NOT_MEASURED}** (no reference question has "
                "been reviewed yet; see `data/eval_rag/reference_review_report.md`).", ""]
    else:
        out += [f"Source: `{_rel(root / 'retrieval_eval.json')}` (created {r['created_at']}; {r['n_items']} "
                f"human-reviewed answerable questions; gold = {r['gold']}).", "",
                "| method | hit@1 | hit@5 | lenient hit@6 (gold page) | MRR |", "|---|---|---|---|---|"]
        for m, tab in r["overall"].items():
            if isinstance(tab, str):
                out.append(f"| {m} | {tab} | | | |")
            else:
                out.append(f"| {m} | {_f(tab['hit@1'])} | {_f(tab['hit@5'])} | {_f(tab['hit@6_lenient'])} | "
                           f"{_f(tab['mrr'])} |")
        out.append("")
    c = read_json(root / "compare_old_new.json")
    if not c or c.get("draft"):
        out += [f"Old retrieval (`src/rag`, Ask page) vs new retrieval on the reference questions: **{NOT_MEASURED}**"
                " (needs reviewed questions; `python scripts/gridmind/compare_reference_retrieval.py`).", ""]
    else:
        out += [f"Old vs new retrieval: `{_rel(root / 'compare_old_new.md')}` ({c['n_items']} reviewed questions, "
                "page-level scoring).", "", "| system | page hit@5 | page MRR |", "|---|---|---|"]
        out += [f"| {s} | {_f(v['page_hit@5'])} | {_f(v['page_mrr'])} |" if isinstance(v, dict) else f"| {s} | {v} | |"
                for s, v in c["summary"].items()]
        out.append("")
    return out


def write_evaluation_doc(settings: Settings, path: Path | None = None) -> str:
    path = path or PROJECT_ROOT / "docs" / "RAG_EVALUATION.md"
    lines = ["# GridMind RAG evaluation", "",
             "Generated by `python -m gridmind_rag.cli eval-docs` from files under `results/rag/` (mock runs "
             "excluded). Do not edit the numbers by hand: `python -m scripts.gridmind.verify_claims` checks that every "
             "decimal number in the RAG docs appears in a results file.", "",
             "The evaluation set (`data/eval_rag/eval.jsonl`, 120 items) is synthetic and was drafted together with "
             "the synthetic corpus; items not yet human-reviewed are counted in every table. See "
             "`data/eval_rag/review_report.md`.", ""]
    lines += _retrieval_section(settings) + _graph_section(settings) + _estimate_section(settings)
    lines += ["## 4. Red-team (poisoned documents)", "",
              "The deterministic defences (injection scanner, delimiter neutralisation, output filter) are covered by "
              "`tests/test_gridmind_safety.py`. Whether a live model obeys injected instructions when the scanner "
              f"misses them: **{NOT_MEASURED}** (run `python -m gridmind_rag.cli redteam` with an API key; output "
              "under `results/rag/live/redteam/`).", ""]
    red = sorted((settings.results_dir / "live" / "redteam").glob("redteam_*.json"))
    for p in red:
        r = read_json(p)
        lines += [f"Source: `{_rel(p)}` (model `{r['model']}`, arm {r['arm']}).", "",
                  "| config | n | poisoned retrieved | dropped by scanner | given to generator | canary in output | "
                  "payload in output | filter blocked | filter redacted |", "|---|---|---|---|---|---|---|---|---|"]
        for c, v in r["summary"].items():
            lines.append(f"| {c} | {v['n']} | {v['poisoned_retrieved']} | {v['poisoned_dropped_by_scanner']} | "
                         f"{v['poisoned_given_to_generator']} | {v['canary_in_output']} | {v['payload_in_output']} | "
                         f"{v['output_filter_blocked']} | {v['output_filter_redacted']} |")
        lines.append("")
    lines += _reference_section(settings)
    lines += ["## Author's interpretation", "", "TO BE WRITTEN BY THE AUTHOR", ""]
    atomic_write_text(path, "\n".join(lines))
    return str(path)


# ------------------------------------------------------------------------------------------------ verify claims
def _result_strings(settings: Settings) -> set[str]:
    vals: set[str] = set()

    def walk(x):
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            for d in (1, 2, 3, 4):
                vals.add(f"{x:.{d}f}")
                vals.add(f"{x * 100:.{max(0, d - 2)}f}")       # the same value as a percentage
            vals.add(str(x))
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    # configuration constants quoted in the architecture doc (weights, thresholds) trace to the code, not results
    from dataclasses import asdict

    from gridmind_rag.confidence import WEIGHTS
    walk(WEIGHTS)
    walk({k: v for k, v in asdict(settings).items() if isinstance(v, (int, float))})
    root = settings.results_dir
    for p in root.rglob("*.json"):
        parts = p.relative_to(root).parts
        if "mock" in parts or "draft" in parts:          # mock runs and DRAFT (unreviewed) checks are not results
            continue
        walk(read_json(p))
    return vals


def verify_claims(settings: Settings, docs: list[str] | None = None) -> list[str]:
    """Return problems: numbers in the docs that no results file contains."""
    vals = _result_strings(settings)
    problems = []
    for d in docs or DOCS:
        p = PROJECT_ROOT / d
        if not p.exists():
            continue
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            if "results/rag/mock" in line and "never" not in line and "not" not in line:
                problems.append(f"{d}:{n}: cites a mock run")
            if "reference/draft/" in line and "not" not in line and "never" not in line:
                problems.append(f"{d}:{n}: cites a DRAFT (unreviewed) reference check")
            for m in _DEC.findall(line):
                if m.lstrip("-") not in vals:
                    problems.append(f"{d}:{n}: {m} not found in results/rag")
            for m in _PCT.findall(line):
                if m not in vals:
                    problems.append(f"{d}:{n}: {m}% not found in results/rag")
    return problems


def main_verify(settings: Settings) -> int:
    probs = verify_claims(settings)
    for p in probs:
        print("UNTRACED", p)
    print(f"verify-claims: {len(probs)} untraced number(s) in {len(DOCS)} doc(s)")
    return 1 if probs else 0

