"""Phase 7 runner: three systems on the 18 test questions, five ablations on the fixed 30-question dev subset.

    python scripts/run_phase7.py              # DRY RUN (default): call estimate, no API call possible
    python scripts/run_phase7.py --execute    # the run
    python scripts/run_phase7.py --report     # rebuild the tables from saved traces

Dry run: the dev subset goes through every configuration in cache-only mode, so it counts exactly which first
calls are missing. The test split is NEVER executed in a dry run; its worst case is arithmetic
(llm_only 1 + rag_llm 1 + proposed 1 router + 2 syntheses = 5 logical calls per question).

Execution:
  * refuses to start unless evaluation code and benchmark are committed, and resumes only on the same commit;
  * refuses to start unless the worst case, every call retried, fits what is left of today's quota;
  * order: test split first, then the full-system reference, then the ablations;
  * one trace per question and configuration (node trace, every call, tokens, cache hits, API attempts);
    completed traces are never overwritten, a resumed run does only what is missing;
  * stops after ``MAX_ERRORS`` errors or at once on an exhausted daily quota;
  * the blinded grading CSV is written when all 54 test answers exist, and never overwritten.
"""
from __future__ import annotations

import argparse
import collections
import json
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import _bootstrap  # noqa: F401

warnings.filterwarnings("ignore")

from src.agents import systems  # noqa: E402
from src.agents.metrics import audit, numerical_fidelity, summarise  # noqa: E402
from src.config import CFG, PROJECT_ROOT  # noqa: E402
from src.llm import CACHE_MISS, available, cache_only, capture  # noqa: E402
from src.llm_budget import BudgetExceeded, calls_today, preflight, quota_day, remaining, run_context  # noqa: E402

BENCH = PROJECT_ROOT / "data" / "benchmark" / "benchmark.json"
METHODOLOGY = PROJECT_ROOT / "docs" / "methodology.md"
EVAL = PROJECT_ROOT / "artifacts" / "evaluation"
FROZEN_BASELINE = PROJECT_ROOT / "artifacts" / "results" / "ablation_baselines" / "phase4_prompt_only_dev_t6_t7.json"
MAX_ERRORS = 3
LOGICAL_WORST = {"llm_only": 1, "rag_llm": 1, "proposed": 3}
# dev Phase 6 run 2, used only for the EXPECTED figure (never for the worst case or the budget check)
SYNTHESIS_PER_QUESTION = 64 / 72
RETRY_RATE = 12 / 52
DEV_CONFIGS = (systems.FULL, *systems.ABLATIONS)


def load_split() -> tuple[list[dict], list[dict]]:
    b = json.loads(BENCH.read_text(encoding="utf-8"))
    ids = set(b["ablation_subset"]["ids"])
    test = [q for q in b["questions"] if q["split"] == "test"]
    dev = [q for q in b["questions"] if q["id"] in ids]
    if len(test) != 18 or len(dev) != 30 or any(q["split"] != "dev" for q in dev):
        raise SystemExit("benchmark split changed: expected 18 test questions and 30 dev ablation questions")
    return test, dev


def trace_path(root: Path, stage: str, config: str, qid: str) -> Path:
    return root / "traces" / stage / config / f"{qid}.json"


# --------------------------------------------------------------------------- estimate
def dev_worst(observations: list[dict]) -> dict:
    """Missing calls per configuration, from cache-only observations, not double-counting identical prompts.

    A cache-only path ends at its first miss. After a missing router call up to 2 syntheses follow; after a
    missing first synthesis up to 1 retry (none without verification); a missing retry is the last call.
    A retry prompt is shared only between configurations with the same first prompt, retrieval and verifier.
    """
    first: dict[str, str] = {}
    follow: dict[tuple, tuple[str, int]] = {}
    for o in observations:
        miss = next((c for c in o["calls"] if c.get("error") == CACHE_MISS), None)
        if miss is None:
            continue
        first.setdefault(miss["key"], o["config"])
        can_retry = o["verifier"] != "off"
        if miss["purpose"] == "router":
            n, key = 1 + can_retry, ("router", o["config"], miss["key"])
        else:
            done = sum(c["purpose"] == "synthesis" for c in o["calls"] if c.get("error") != CACHE_MISS)
            n, key = int(can_retry and not done), (miss["key"], o["retrieval"], o["verifier"])
        if n:
            follow.setdefault(key, (o["config"], n))
    per: dict = collections.defaultdict(lambda: {"first_misses": 0, "possible_followups": 0})
    for cfg in first.values():
        per[cfg]["first_misses"] += 1
    for cfg, n in follow.values():
        per[cfg]["possible_followups"] += n
    return dict(per)


def plan(root: Path = EVAL) -> dict:
    test, dev = load_split()
    parts = []
    for name, worst in LOGICAL_WORST.items():
        n = sum(not trace_path(root, "test", name, q["id"]).exists() for q in test)
        expected = 1 + SYNTHESIS_PER_QUESTION if name == "proposed" else 1
        parts.append({"stage": "test", "config": name, "to_run": n, "worst": n * worst, "expected": n * expected})

    obs = []
    with cache_only():
        for cfg in DEV_CONFIGS:
            for q in dev:
                if trace_path(root, "dev", cfg.name, q["id"]).exists():
                    continue
                with capture() as calls:
                    systems.execute(cfg.name, q["question"])
                obs.append({"config": cfg.name, "qid": q["id"], "retrieval": cfg.retrieval, "verifier": cfg.verifier,
                            "calls": list(calls)})
            print(f"planned {cfg.name}", flush=True)
    per = dev_worst(obs)
    for cfg in DEV_CONFIGS:
        p = per.get(cfg.name, {"first_misses": 0, "possible_followups": 0})
        parts.append({"stage": "dev", "config": cfg.name, "to_run": sum(o["config"] == cfg.name for o in obs),
                      "worst": p["first_misses"] + p["possible_followups"],
                      "expected": p["first_misses"] + RETRY_RATE * p["possible_followups"]})
    worst = sum(p["worst"] for p in parts)
    attempts = worst * (1 + CFG.LLM_RETRIES)
    return {"made": datetime.now(timezone.utc).isoformat(timespec="seconds"), "quota_day": quota_day(),
            "used_today": calls_today(), "remaining_today": remaining(), "daily_limit": CFG.LLM_DAILY_CALL_LIMIT,
            "parts": parts, "expected_calls": round(sum(p["expected"] for p in parts)),
            "worst_logical_calls": worst, "worst_api_attempts": attempts,
            "fits_fresh_day": attempts <= CFG.LLM_DAILY_CALL_LIMIT, "fits_today": attempts <= remaining(),
            "observations": obs}


def write_estimate(p: dict, root: Path = EVAL) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "call_estimate.json").write_text(json.dumps(p, indent=1), encoding="utf-8")
    L = ["# Phase 7 call estimate (dry run: no API call made)", "",
         "| Split | Configuration | questions | expected | worst (logical) |", "|---|---|---:|---:|---:|"]
    L += [f"| {x['stage']} | {x['config']} | {x['to_run']} | {x['expected']:.0f} | {x['worst']} |" for x in p["parts"]]
    L += ["", f"- Expected: **{p['expected_calls']}** calls", f"- Worst case: **{p['worst_logical_calls']}** logical "
          f"calls, **{p['worst_api_attempts']}** API attempts if every call needs its retry",
          f"- Daily limit {p['daily_limit']}; used {p['used_today']} on {p['quota_day']} (Pacific). "
          f"Worst case fits one fresh day: **{p['fits_fresh_day']}**; fits what is left today: **{p['fits_today']}**"]
    (root / "call_estimate.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# --------------------------------------------------------------------------- execution
def committed_commit() -> str:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    dirty = git("status", "--porcelain", "--", "src", "scripts", "data/benchmark", "docs", "requirements.txt")
    if dirty:
        raise SystemExit("REFUSED: commit the evaluation code before running it:\n" + dirty)
    return git("rev-parse", "HEAD")


def run_one(root: Path, stage: str, config: str, q: dict, commit: str) -> dict:
    t = time.perf_counter()
    with run_context(f"phase7_{stage}_{config}", q["id"]), capture() as calls:
        result = systems.execute(config, q["question"])
    trace = {"stage": stage, "config": config, "qid": q["id"], "type": q["type"], "commit": commit,
             "model": CFG.LLM_MODEL, "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "question": q["question"], "expected_behaviour": q["expected_behaviour"],
             "requires_tools": q["requires_tools"], "elapsed_s": round(time.perf_counter() - t, 3),
             "calls": list(calls),
             "totals": {"logical_calls": len(calls), "cache_hits": sum(c["cached"] for c in calls),
                        "api_attempts": sum(c["api_attempts"] for c in calls),
                        "tokens_in": sum(c["tokens_in"] for c in calls),
                        "tokens_out": sum(c["tokens_out"] for c in calls),
                        "tokens_billed": sum(c["tokens_in"] + c["tokens_out"] for c in calls if not c["cached"])},
             "result": result}
    failed = result["outcome"] == "error"
    if not failed:
        trace["numerical_fidelity"] = numerical_fidelity(q, result["answer"])
        trace["audit"] = audit(q, result)
    path = trace_path(root / "errors" if failed else root, stage, config, q["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(trace, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)
    return trace


def run_all(root: Path, test: list[dict], dev: list[dict], commit: str) -> bool:
    """Every missing (stage, configuration, question). Returns True when nothing is left."""
    jobs = [("test", s, q) for s in systems.SYSTEMS for q in test]
    jobs += [("dev", c.name, q) for c in DEV_CONFIGS for q in dev]
    errors = 0
    for stage, config, q in jobs:
        if trace_path(root, stage, config, q["id"]).exists():
            continue
        tr = run_one(root, stage, config, q, commit)
        r = tr["result"]
        print(f"{stage} {config} {q['id']}: {r['outcome']} api_attempts={tr['totals']['api_attempts']}", flush=True)
        if r["outcome"] == "error":
            errors += 1
            msg = str(r["error"]).lower()
            if errors >= MAX_ERRORS or "daily_budget_exhausted" in msg or "per day" in msg or "perday" in msg:
                print(f"STOPPED after {errors} error(s): {r['error']}")
                return False
    return not errors


def export_grading(root: Path, test: list[dict]) -> Path:
    import grading_harness
    out = root / "hand_grading.csv"
    if out.exists():
        print("grading CSV already exists: left untouched")
        return out
    d = root / "answers"
    d.mkdir(parents=True, exist_ok=True)
    keys = ("status", "outcome", "abstain_code", "answer", "missing", "citations")
    for s in systems.SYSTEMS:
        lines = []
        for q in test:
            r = json.loads(trace_path(root, "test", s, q["id"]).read_text(encoding="utf-8"))["result"]
            lines.append(json.dumps({"qid": q["id"], "system": s, **{k: r[k] for k in keys}}, ensure_ascii=False))
        (d / f"{s}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return grading_harness.export(d, out, root / "hand_grading_KEY_do_not_open_until_graded.json")


# --------------------------------------------------------------------------- tables
def _r(x: tuple[int, int]) -> str:
    return f"{x[0]}/{x[1]}" if x[1] else "n/a"


def table(groups: list[tuple[str, list[dict]]]) -> list[str]:
    rows = [(name, summarise(t)) for name, t in groups if t]
    spec = [("n", lambda s: s["n"]), ("**answered**", lambda s: s["answered"]), ("**partial**", lambda s: s["partial"]),
            ("**abstained**", lambda s: s["abstained"]),
            ("completed fully (answerable)", lambda s: _r(s["completed_full"])),
            ("completed partially (answerable)", lambda s: _r(s["completed_partial"])),
            ("wrongly abstained (answerable)", lambda s: _r(s["false_abstention"])),
            ("abstention precision", lambda s: _r(s["abstention_precision"])),
            ("abstention recall", lambda s: _r(s["abstention_recall"])),
            ("false-premise rejection", lambda s: _r(s["premise_rejection"])),
            ("numerical fidelity", lambda s: _r(s["numerical_fidelity"])),
            ("tool selection", lambda s: _r(s["tool_selection"])),
            ("claims supported (typed verifier audit)", lambda s: _r(s["claims_supported"])),
            ("citation correctness (same audit)", lambda s: _r(s["citation_correct"])),
            ("calls / question", lambda s: f"{s['calls_per_q']:.2f}"),
            ("input tokens / question", lambda s: f"{s['tokens_in_per_q']:.0f}"),
            ("output tokens / question", lambda s: f"{s['tokens_out_per_q']:.0f}"),
            ("latency p50 / p95 s (free tier, cache-affected)",
             lambda s: f"{s['latency_p50']:.1f} / {s['latency_p95']:.1f}")]
    head = "| metric | " + " | ".join(n for n, _ in rows) + " |"
    return [head, "|---|" + "---:|" * len(rows)] + [
        f"| {label} | " + " | ".join(str(fn(s)) for _, s in rows) + " |" for label, fn in spec]


def write_report(root: Path = EVAL) -> Path:
    test, dev = load_split()

    def load(stage: str, config: str, qs: list[dict]) -> list[dict]:
        paths = [trace_path(root, stage, config, q["id"]) for q in qs]
        return [json.loads(p.read_text(encoding="utf-8")) for p in paths if p.exists()]

    main_rows = [(s, load("test", s, test)) for s in systems.SYSTEMS]
    abl = [(c.name, load("dev", c.name, dev)) for c in DEV_CONFIGS]
    bench = json.loads(BENCH.read_text(encoding="utf-8"))
    acc = bench["predictive_accuracy"]
    L = ["# Phase 7 evaluation", "",
         "Outcomes are three categories: answered, partial, abstained (an A6 premise rejection is an abstention, "
         "also counted as a rejection). LLM-only has no abstention signal, so its abstentions are judged only by "
         "hand grading. The typed-verifier audit is circular for configurations that filter with that verifier.", "",
         f"Numerical fidelity: {bench['metric_definitions']['numerical_fidelity']} Predictive accuracy (Part A test "
         f"MAE): {acc['conditional_env_time']['test_mae_w']} W with a timestamp, "
         f"{acc['conditional_env']['test_mae_w']} W without.", "",
         "## Three systems, test split (n = 18)", "", *table(main_rows), "",
         "## Per type, test split", "", "| system | type | answered | partial | abstained |", "|---|---|---:|---:|---:|"]
    for s, rows in main_rows:
        for t in sorted({r["type"] for r in rows}):
            c = collections.Counter(r["result"]["outcome"] for r in rows if r["type"] == t)
            L.append(f"| {s} | {t} | {c['answered']} | {c['partial']} | {c['abstained']} |")
    L += ["", "## Ablations, fixed dev subset (n = 30)", "",
          "Dev data: the router and verifier were tuned on it. Differences between columns are the result, not "
          "the levels.", "", *table(abl), ""]
    if FROZEN_BASELINE.exists():
        ids = {q["id"] for q in dev if q["type"] == 7}
        frozen = [r for r in json.loads(FROZEN_BASELINE.read_text(encoding="utf-8"))["rows"] if r["id"] in ids]
        L += ["### Frozen Phase 4 prompt-only baseline, Type 7 questions of the subset", "",
              "| id | answered | partial | abstained | premise flagged |", "|---|---:|---:|---:|---|"]
        L += [f"| {r['id']} | {int(r['status'] == 'answered')} | 0 | {int(r['status'] == 'abstained')} | "
              f"{r['answer']['premise_contradicted']} |" for r in frozen]
        L.append("")
    if (root / "hand_grading_scores.md").exists():
        L += [(root / "hand_grading_scores.md").read_text(encoding="utf-8"), ""]
    L += ["---", "", METHODOLOGY.read_text(encoding="utf-8")]
    out = root / "phase7_report.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="make API calls")
    mode.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        print("wrote", write_report())
        return 0
    commit = ""
    manifest = EVAL / "manifest.json"
    if a.execute:
        commit = committed_commit()
        if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8"))["commit"] != commit:
            raise SystemExit("REFUSED: traces exist from another commit; one evaluation, one code version")
        if not available():
            raise SystemExit("REFUSED: GEMINI_API_KEY is not set")
    p = plan()
    write_estimate(p)
    if not a.execute:
        return 0
    try:
        preflight(p["worst_api_attempts"], what="the Phase 7 run")
    except BudgetExceeded as exc:
        raise SystemExit(f"REFUSED: {exc}")
    manifest.write_text(json.dumps({"commit": commit, "model": CFG.LLM_MODEL}, indent=1), encoding="utf-8")
    test, dev = load_split()
    done = run_all(EVAL, test, dev, commit)
    if all(trace_path(EVAL, "test", s, q["id"]).exists() for s in systems.SYSTEMS for q in test):
        print("grading sheet:", export_grading(EVAL, test))
    if not done:
        print("INCOMPLETE: re-run with --execute to resume")
        return 1
    print("wrote", write_report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
