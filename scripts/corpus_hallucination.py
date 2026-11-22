"""Supplementary blinded sheet for the Track C hallucination rate: claims false or unsupported BY THE CORPUS.

    python scripts/corpus_hallucination.py export    # fill this BEFORE scoring the main sheet (scoring unblinds)
    python scripts/corpus_hallucination.py score     # only after the main sheet is scored

The main sheet cannot supply this metric: its ``unsupported_claims`` is relative to CITED passages and is NA
for LLM-only. This sheet is additive: the main sheet, its rules and its key are untouched. Rows and codes are
those of the main sheet, so the blinding is the same.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import _bootstrap  # noqa: F401

import grading_harness

EVAL = grading_harness.EVAL
BLANK = EVAL / "hand_grading_BLANK_backup.csv"
SHEET = EVAL / "corpus_hallucination.csv"
COL = "claims_false_or_unsupported_by_corpus"
RULE = ("Count the factual claims that are false, or that nothing in the project's sources supports: the knowledge "
        "base, the trained model's output and the 2010 dataset. Whether the claim cites the source does not matter. "
        "A statement that the sources do not cover something is not a claim. No factual claim: 0.")
KEEP = ("row_id", "qid", "system_code", "question", "answer", "cited_passages", "gold_answer_points")


def export(blank: Path = BLANK, out: Path = SHEET) -> Path:
    if out.exists():
        raise SystemExit(f"{out} exists and may contain verdicts: not overwritten")
    with blank.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[*KEEP, "rule", COL, "notes"])
        w.writeheader()
        w.writerows({**{k: r[k] for k in KEEP}, "rule": RULE, COL: "", "notes": ""} for r in rows)
    return out


def score(sheet: Path = SHEET, key_path: Path = EVAL / "hand_grading_KEY_do_not_open_until_graded.json",
          scored: Path = EVAL / "hand_grading_scores.json") -> dict:
    if not scored.exists():
        raise SystemExit("REFUSED: score the main grading sheet first")
    key = json.loads(key_path.read_text(encoding="utf-8"))
    with sheet.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    bad = [r["row_id"] for r in rows if not r[COL].strip().isdigit() or r["rule"] != RULE]
    if bad or {r["row_id"] for r in rows} != set(key):
        raise SystemExit(f"sheet incomplete or altered: {bad}")
    out: dict = {"definition": RULE, "systems": {}}
    for s in grading_harness.SYSTEMS:
        sel = [int(r[COL]) for r in rows if key[r["row_id"]] == s]
        out["systems"][s] = {"n": len(sel), "answers_with_hallucination": sum(v > 0 for v in sel),
                             "hallucination_rate": sum(v > 0 for v in sel) / len(sel), "claims": sum(sel)}
    sheet.with_name("corpus_hallucination_scores.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["export", "score"])
    if ap.parse_args().command == "export":
        print("wrote", export())
    else:
        print(json.dumps(score(), indent=1))
