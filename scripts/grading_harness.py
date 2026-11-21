"""Hand-grading harness for Phase 7 (no LLM judge).

Factual accuracy and faithfulness on the 18-question TEST split are graded by hand for all three
systems (54 answers).

    python scripts/grading_harness.py export   # answers -> artifacts/evaluation/hand_grading.csv (+ blinding key)
    python scripts/grading_harness.py score    # filled CSV -> artifacts/evaluation/hand_grading_scores.{json,md}

Input: one JSON-lines file per system in ``artifacts/evaluation/answers/<system>.jsonl`` (written by
the Phase 7 runner), each row ``{"qid", "system", "status", "abstain_code", "answer", "citations":
[{"evidence_id", "source_ref"}]}``.

BLINDING: rows are shuffled and the system name is replaced by a code (A/B/C, permuted per question
with a fixed seed). The code -> system key is written to a separate file the grader should not open
until grading is done; ``score`` unblinds.

Grader columns (left blank by ``export``; validated by ``score``):
    points_covered        integer 0..n_gold_points — gold answer points the answer states correctly
    faithful              Y/N — every claim in the answer is supported by the sources it cites
    unsupported_claims    integer >= 0 — claims not supported by any cited source (0 if faithful)
    correct_behaviour     Y/N — did it do what expected_behaviour asks (answer / abstain / reject premise)
    grader_notes          free text (optional)
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import _bootstrap  # noqa: F401

from src.config import CFG

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "data" / "benchmark" / "benchmark.json"
EVAL = CFG.MODELS_DIR.parent / "evaluation"
SYSTEMS = ("llm_only", "rag_llm", "proposed")
GRADER_COLS = ("points_covered", "faithful", "unsupported_claims", "correct_behaviour", "grader_notes")


def _test_questions() -> list[dict]:
    return [q for q in json.loads(BENCH.read_text(encoding="utf-8"))["questions"] if q["split"] == "test"]


def _load_answers(answers_dir: Path) -> dict[tuple[str, str], dict]:
    out = {}
    for s in SYSTEMS:
        p = answers_dir / f"{s}.jsonl"
        if not p.exists():
            raise SystemExit(f"missing {p}: run the Phase 7 systems first")
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[(r["qid"], s)] = r
    return out


def export(answers_dir: Path = EVAL / "answers", out_csv: Path = EVAL / "hand_grading.csv",
           key_path: Path = EVAL / "hand_grading_KEY_do_not_open_until_graded.json", seed: int = CFG.RANDOM_SEED) -> Path:
    qs = _test_questions()
    answers = _load_answers(answers_dir)
    rng = random.Random(seed)
    rows, key = [], {}
    for q in qs:
        codes = list("ABC")
        rng.shuffle(codes)
        for s, code in zip(SYSTEMS, codes):
            a = answers.get((q["id"], s))
            if a is None:
                raise SystemExit(f"no answer for {q['id']} from {s}")
            row_id = f"{q['id']}-{code}"
            key[row_id] = s
            text = a.get("answer") or ""
            if a.get("status") == "abstained":
                text = f"[ABSTAINED: {a.get('abstain_code')}] " + text
            elif a.get("status") == "error":
                text = f"[ERROR: {a.get('abstain_code')}] " + text
            rows.append({"row_id": row_id, "qid": q["id"], "type": q["type"], "system_code": code,
                         "question": q["question"], "expected_behaviour": q["expected_behaviour"], "answer": text,
                         "cited_sources": " | ".join(f"{c.get('evidence_id')}: {c.get('source_ref')}" for c in a.get("citations", [])),
                         "gold_answer_points": " | ".join(q["gold_answer_points"]), "n_gold_points": len(q["gold_answer_points"]),
                         "gold_citations": " | ".join(sorted({c["doc"] for c in q["gold_citations"]})),
                         **{c: "" for c in GRADER_COLS}})
    rng.shuffle(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    key_path.write_text(json.dumps(key, indent=1), encoding="utf-8")
    return out_csv


def _validate(r: dict) -> list[str]:
    errs = []
    n = int(r["n_gold_points"])
    try:
        pc = int(r["points_covered"])
        if not 0 <= pc <= n:
            errs.append(f"points_covered {pc} outside 0..{n}")
    except ValueError:
        errs.append("points_covered blank or not an integer")
    for c in ("faithful", "correct_behaviour"):
        if r[c].strip().upper() not in ("Y", "N"):
            errs.append(f"{c} must be Y or N")
    try:
        uc = int(r["unsupported_claims"])
        if uc < 0:
            errs.append("unsupported_claims negative")
        if r["faithful"].strip().upper() == "Y" and uc > 0:
            errs.append("faithful=Y but unsupported_claims > 0")
    except ValueError:
        errs.append("unsupported_claims blank or not an integer")
    return errs


def score(in_csv: Path = EVAL / "hand_grading.csv", key_path: Path = EVAL / "hand_grading_KEY_do_not_open_until_graded.json",
          out_prefix: Path = EVAL / "hand_grading_scores") -> dict:
    key = json.loads(key_path.read_text(encoding="utf-8"))
    with in_csv.open(newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    problems = {r["row_id"]: e for r in rows if (e := _validate(r))}
    if problems:
        raise SystemExit("grading incomplete or invalid:\n" + "\n".join(f"  {k}: {'; '.join(v)}" for k, v in problems.items()))
    per = {}
    for r in rows:
        s = key[r["row_id"]]
        d = per.setdefault(s, {"n": 0, "points": 0, "gold_points": 0, "faithful": 0, "with_unsupported": 0,
                               "correct_behaviour": 0, "by_type": {}})
        d["n"] += 1
        d["points"] += int(r["points_covered"])
        d["gold_points"] += int(r["n_gold_points"])
        d["faithful"] += r["faithful"].strip().upper() == "Y"
        d["with_unsupported"] += int(r["unsupported_claims"]) > 0
        d["correct_behaviour"] += r["correct_behaviour"].strip().upper() == "Y"
        t = d["by_type"].setdefault(r["type"], {"n": 0, "correct_behaviour": 0, "points": 0, "gold_points": 0})
        t["n"] += 1
        t["correct_behaviour"] += r["correct_behaviour"].strip().upper() == "Y"
        t["points"] += int(r["points_covered"])
        t["gold_points"] += int(r["n_gold_points"])
    summary = {s: {"n_answers": d["n"],
                   "factual_accuracy_points": d["points"] / d["gold_points"] if d["gold_points"] else None,
                   "faithfulness": d["faithful"] / d["n"], "hallucination_rate": d["with_unsupported"] / d["n"],
                   "correct_behaviour_rate": d["correct_behaviour"] / d["n"], "by_type": d["by_type"]}
               for s, d in per.items()}
    out = {"graded_by": "hand (author), blinded system codes", "split": "test", "n_questions": len(rows) // len(SYSTEMS),
           "definitions": {"factual_accuracy_points": "gold answer points covered / total gold points",
                           "faithfulness": "share of answers whose every claim is supported by its cited sources",
                           "hallucination_rate": "share of answers with at least one unsupported claim",
                           "correct_behaviour_rate": "share of answers doing what expected_behaviour asks"},
           "systems": summary}
    out_prefix.with_suffix(".json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    L = ["# Hand-graded results (test split)", "", f"{out['n_questions']} questions x {len(SYSTEMS)} systems, graded by hand "
         "with blinded system codes (no LLM judge).", "",
         "| System | Factual accuracy (points) | Faithfulness | Hallucination rate | Correct behaviour |", "|---|---:|---:|---:|---:|"]
    for s in SYSTEMS:
        if s in summary:
            v = summary[s]
            L.append(f"| {s} | {v['factual_accuracy_points']:.2f} | {v['faithfulness']:.2f} | {v['hallucination_rate']:.2f} | "
                     f"{v['correct_behaviour_rate']:.2f} |")
    L += ["", "Definitions: " + "; ".join(f"**{k}** = {v}" for k, v in out["definitions"].items()) + "."]
    out_prefix.with_suffix(".md").write_text("\n".join(L), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["export", "score"])
    a = ap.parse_args()
    if a.command == "export":
        print("wrote", export())
    else:
        print(json.dumps(score()["systems"], indent=1))
