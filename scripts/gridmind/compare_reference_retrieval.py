"""Old retrieval (src/rag, the Ask page) vs new retrieval (gridmind_rag reference collection), side by side.

Run AFTER reviewing the reference questions (ids in data/eval_rag/reference_reviewed_ids.txt, then
``python -m gridmind_rag.cli eval-build --collection reference``):

    python scripts/gridmind/compare_reference_retrieval.py            -> results/rag/reference/compare_old_new.md
    python scripts/gridmind/compare_reference_retrieval.py --draft    -> results/rag/reference/draft/... (DRAFT label)

Needs both indexes: the old one (data/processed/kb_index.npy, built by scripts/build_kb.py) and the new one
(``python -m gridmind_rag.cli build-index --collection reference``). No language model is called. Models load from
the local Hugging Face cache only (HF_HUB_OFFLINE=1 unless already set).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main(argv=None) -> int:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--draft", action="store_true", help="include unreviewed questions (report labelled DRAFT)")
    args = p.parse_args(argv)
    from gridmind_rag.config import load_settings
    from gridmind_rag.evaluation.compare_reference import compare
    try:
        res = compare(load_settings(), draft=args.draft)
    except (ValueError, FileNotFoundError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(f"{res['n_items']} questions ({res['question_status']}) -> {res['path']}")
    for s, t in res["summary"].items():
        if isinstance(t, str):
            print(f"  {s:18s} {t}")
        else:
            print(f"  {s:18s} page hit@5 {t['page_hit@5']['value']:.3f}  page MRR {t['page_mrr']['value']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
