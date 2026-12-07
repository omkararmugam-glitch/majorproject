"""Command line: ``python -m gridmind_rag.cli <command>`` (or ``python -m gridmind_rag <command>``).

Every command accepts ``--mock`` (no network; deterministic mock LLM, outputs labelled MOCK).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import sys


def _settings(args):
    from gridmind_rag.config import load_settings
    over = {}
    if getattr(args, "mock", False):
        over["mock"] = True
    if getattr(args, "embedder", None):
        over["embedder"] = args.embedder
    if getattr(args, "include_reference", False):
        over["include_reference_corpus"] = True
    return load_settings(**over)


def cmd_build_index(args) -> int:
    from gridmind_rag.index import Progress, build_index
    if args.collection == "reference" and args.include_poisoned:
        print("--include-poisoned applies to the procedures collection only", file=sys.stderr)
        return 2
    prog = Progress(lambda line: print(line, file=sys.stderr, flush=True))
    m = build_index(_settings(args), include_poisoned=args.include_poisoned, force=args.force,
                    collection=args.collection, progress=prog)
    keys = ("collection", "n_documents", "n_chunks", "embedder", "build", "include_poisoned", "problems", "rejected",
            "page_origin")
    out = {k: m[k] for k in keys if k in m}
    print(json.dumps(out, indent=1))
    if args.collection == "reference":
        record_build(_settings(args), {**out, "built_at": m["built_at"], "chunk_settings": m["chunk_settings"]})
    return 0


def record_build(settings, stats: dict) -> None:
    """Keep the reference build statistics (counts and seconds; no paths, no text) as a tracked result, so the
    docs can quote the indexing time. ``last_full`` is the last build that embedded every chunk."""
    from gridmind_rag.io_utils import atomic_write_json, read_json
    if stats["embedder"].startswith("hash"):
        return                                                # test/mock embedder: not a representative build
    path = settings.results_dir / "reference" / "index_build.json"
    rec = read_json(path) or {}
    rec["last"] = stats
    if stats["build"]["vectors_embedded"] == stats["n_chunks"] and stats["n_chunks"]:
        rec["last_full"] = stats
    rec["note"] = "seconds are wall-clock on the machine that ran build-index; extraction reused cached page text " \
                  "where page_origin says so"
    atomic_write_json(path, rec)


def cmd_ask(args) -> int:
    from gridmind_rag.service import RagService
    svc = RagService(_settings(args), include_poisoned=args.include_poisoned)
    r = svc.ask(args.question, asset_context=args.asset, arm=args.arm, include_trace=args.trace)
    if args.json:
        print(json.dumps(r, indent=1, ensure_ascii=False))
        return 0
    label = "MOCK " if r["mode"] == "mock" else ""
    conf = r["confidence"]
    print(f"[{label}{r['status'].upper()}] route={r['route']} confidence={conf.get('score')} ({conf.get('bucket')}) "
          f"llm_calls={r['usage']['llm_calls']} trace={r['trace_id']}")
    if r["requires_human_approval"]:
        print("REQUIRES ENGINEER APPROVAL before any action.")
    print("\n" + r["answer"])
    if r["recommendation"]:
        print("\nRecommendation: " + r["recommendation"])
    for c in r["citations"]:
        if c.get("collection") == "reference":
            print(f"  [{c['chunk_id']}] REAL PUBLISHED SOURCE: {c.get('title', '')} ({c.get('publisher', '')}, "
                  f"{c.get('year', '')}) page {c.get('page')} {c.get('url', '')}")
        else:
            print(f"  [{c['chunk_id']}] {c.get('title', '')} v{c.get('version', '')} ({c.get('effective_date', '')})")
    if r["limitations"]:
        print("\nLimitations: " + r["limitations"])
    return 0


def _print(obj) -> None:
    print(json.dumps(obj, indent=1, ensure_ascii=False))


def _eval_module(args):
    from gridmind_rag.evaluation import dataset, reference_set
    return reference_set if getattr(args, "collection", "procedures") == "reference" else dataset


def cmd_eval_build(args) -> int:
    dataset = _eval_module(args)
    s = _settings(args)
    _print(dataset.build(s))
    path, flagged = dataset.review_report(s)
    print(f"review report: {path}; flagged for author review: {', '.join(i['id'] for i in flagged) or 'none'}")
    return 0


def cmd_eval_review(args) -> int:
    dataset = _eval_module(args)
    path, flagged = dataset.review_report(_settings(args))
    print(f"review report: {path}")
    for i in flagged:
        print(f"  {i['id']}: " + "; ".join(i["review_flags"]))
    print(f"{len(flagged)} item(s) flagged; every item still needs a human read (none is auto-approved).")
    return 0


def cmd_eval_retrieval(args) -> int:
    from gridmind_rag.evaluation import runner
    try:
        r = runner.retrieval_eval(_settings(args), collection=args.collection, draft=args.draft)
    except (ValueError, FileNotFoundError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    label = r["mode"].upper() + (" DRAFT, UNREVIEWED QUESTIONS" if r.get("draft") else "")
    print(f"[{label}] collection={r['collection']} embedder={r['embedder']} items={r['n_items']} -> {r['path']}")
    for m, t in r["overall"].items():
        if isinstance(t, str):
            print(f"  {m:14s} {t}")
            continue
        print(f"  {m:14s} hit@1={t['hit@1']['value']:.3f} hit@5={t['hit@5']['value']:.3f} "
              f"recall@5={t['recall@5']['value']:.3f} mrr={t['mrr']['value']:.3f} (n={t['n']})")
    return 0


def _run_dir(args, s):
    from pathlib import Path

    from gridmind_rag.evaluation import runner
    if args.run_dir:
        return Path(args.run_dir)
    d = runner.latest_run(s)
    if d is None:
        raise SystemExit(f"no run found under {runner.mode_dir(s)}; run eval-run first")
    return d


def cmd_eval_estimate(args) -> int:
    from gridmind_rag.evaluation import runner
    from gridmind_rag.io_utils import atomic_write_json
    s = _settings(args)
    e = runner.estimate(s, args.profile, args.arms.split(",") if args.arms else None)
    e["settings"] = {k: s.public()[k] for k in ("model", "max_llm_calls", "daily_call_limit", "rpm")}
    path = s.results_dir / "estimates" / f"estimate_{args.profile}.json"
    atomic_write_json(path, e)
    _print(e)
    print(f"saved: {path}")
    return 0


def cmd_eval_run(args) -> int:
    from gridmind_rag.evaluation import runner
    s = _settings(args)
    meta = runner.run(s, args.profile, args.arms.split(",") if args.arms else None, args.run_id, args.limit,
                      args.seed)
    print(f"[{meta['mode'].upper()}] {meta['run_id']}: {meta['status']} ({meta['label']}) -> {meta['path']}")
    if meta["status"] == "complete" or args.report:
        r = runner.report(runner.Path(meta["path"]), s)
        print(f"report: {r['path']}")
    return 0 if meta["status"] == "complete" else 3


def cmd_eval_report(args) -> int:
    from gridmind_rag.evaluation import runner
    s = _settings(args)
    r = runner.report(_run_dir(args, s), s)
    print(f"[{r['mode'].upper()}] {r['run_id']} ({r['label']}): {r['path']}")
    return 0


def cmd_export_trustgate(args) -> int:
    from gridmind_rag.evaluation import runner
    s = _settings(args)
    _print(runner.export_trustgate(_run_dir(args, s), s, args.arm))
    return 0


def cmd_redteam(args) -> int:
    from gridmind_rag.evaluation import redteam
    r = redteam.run(_settings(args), arm=args.arm)
    print(f"[{r['mode'].upper()}] arm={r['arm']} -> {r['path']}")
    for c, v in r["summary"].items():
        print(f"  {c:16s} " + " ".join(f"{k}={v[k]}" for k in v))
    return 0


def cmd_eval_docs(args) -> int:
    from gridmind_rag.evaluation import docs
    s = _settings(args)
    print("written:", docs.write_evaluation_doc(s))
    return docs.main_verify(s)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m gridmind_rag.cli", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-index", help="build or incrementally update the knowledge index")
    b.add_argument("--include-poisoned", action="store_true", help="also index data/knowledge_poisoned (red team)")
    b.add_argument("--force", action="store_true", help="ignore the previous build and the embedding cache")
    b.add_argument("--collection", default="procedures", choices=["procedures", "reference"],
                   help="procedures: synthetic knowledge base; reference: real PDFs in data/knowledge_base")
    b.add_argument("--embedder", choices=["auto", "sentence-transformers", "hash"])
    b.add_argument("--mock", action="store_true")
    b.set_defaults(fn=cmd_build_index)
    a = sub.add_parser("ask", help="ask one question through the RAG graph")
    a.add_argument("question")
    a.add_argument("--asset", help="asset context, e.g. solar, wind, bess")
    a.add_argument("--arm", default="full", help="graph variant: plain | router | router_grading | full")
    a.add_argument("--trace", action="store_true", help="include the full trace in --json output")
    a.add_argument("--json", action="store_true", help="print the structured result as JSON")
    a.add_argument("--include-poisoned", action="store_true", help="use the red-team index")
    a.add_argument("--include-reference", action="store_true",
                   help="also search the reference collection (same as GRIDMIND_INCLUDE_REFERENCE_CORPUS=1)")
    a.add_argument("--mock", action="store_true")
    a.set_defaults(fn=cmd_ask)

    e = sub.add_parser("eval-build", help="build data/eval_rag/eval.jsonl from eval_source.yaml and review it")
    e.set_defaults(fn=cmd_eval_build)
    e = sub.add_parser("eval-review", help="list eval items whose gold answer the gold chunk does not support")
    e.set_defaults(fn=cmd_eval_review)
    e = sub.add_parser("eval-retrieval", help="retrieval-only evaluation (no LLM): dense, BM25, hybrid, rerank")
    e.set_defaults(fn=cmd_eval_retrieval)
    profiles = ["lean", "ablation", "full"]
    e = sub.add_parser("eval-estimate", help="calls, tokens and days a live run would need (spends nothing)")
    e.add_argument("--profile", default="lean", choices=profiles)
    e.add_argument("--arms", help="comma-separated arms (default: the profile's)")
    e.set_defaults(fn=cmd_eval_estimate)
    e = sub.add_parser("eval-run", help="run the graph on the eval set (resumable); writes results/rag/...")
    e.add_argument("--profile", default="lean", choices=profiles,
                   help="lean: 6 per category x plain,full; ablation/full: all items x 4 arms")
    e.add_argument("--arms", help="comma-separated arms (default: the profile's)")
    e.add_argument("--run-id", help="resume or name a run (default: profile_model_evalhash)")
    e.add_argument("--limit", type=int, help="first N selected items only (labelled reduced n)")
    e.add_argument("--seed", type=int, default=7)
    e.add_argument("--report", action="store_true", help="write the report even if the run is incomplete")
    e.add_argument("--mock", action="store_true")
    e.set_defaults(fn=cmd_eval_run)
    for name, fn, hlp in (("eval-report", cmd_eval_report, "metrics, ablation and calibration for a run"),
                          ("export-trustgate", cmd_export_trustgate, "TrustGate-compatible JSONL of a run")):
        e = sub.add_parser(name, help=hlp)
        e.add_argument("--run-dir", help="run folder (default: the latest run of this mode)")
        e.add_argument("--mock", action="store_true", help="look for runs under results/rag/mock")
        if name == "export-trustgate":
            e.add_argument("--arm", default="full")
        e.set_defaults(fn=fn)
    e = sub.add_parser("eval-docs", help="regenerate docs/RAG_EVALUATION.md from results/rag and verify claims")
    e.set_defaults(fn=cmd_eval_docs)
    e = sub.add_parser("redteam", help="ask attack questions against the poisoned index under 3 defence configs")
    e.add_argument("--arm", default="full")
    e.set_defaults(fn=cmd_redteam)
    for name in ("eval-build", "eval-review", "eval-retrieval", "eval-estimate", "redteam"):
        sub.choices[name].add_argument("--mock", action="store_true")
    for name in ("eval-build", "eval-review", "eval-retrieval"):
        sub.choices[name].add_argument("--collection", default="procedures", choices=["procedures", "reference"],
                                       help="which collection's eval set (results are never pooled)")
    sub.choices["eval-retrieval"].add_argument(
        "--draft", action="store_true", help="reference only: include unreviewed questions (labelled DRAFT)")
    return p


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("faiss", "faiss.loader", "sentence_transformers", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
