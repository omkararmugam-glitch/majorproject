"""Hand-grading harness for Phase 7 (no LLM judge).

Factual accuracy and faithfulness on the 18-question TEST split are graded by hand for all three
systems (54 answers).

    python scripts/grading_harness.py export   # answers -> artifacts/evaluation/hand_grading.csv (+ key, instructions)
    python scripts/grading_harness.py score    # filled CSV -> artifacts/evaluation/hand_grading_scores.{json,md}

Input: one JSON-lines file per system in ``artifacts/evaluation/answers/<system>.jsonl`` (written by
the Phase 7 runner), each row ``{"qid", "system", "status", "outcome", "answer", "missing", "citations":
[{"evidence_id", "source_ref", "text"}]}``.

OUTCOMES: every answer is answered, partial or abstained, and every table reports the three separately.
The rule of each outcome (``RULES``) is written into the CSV and into an instructions file at export;
``score`` refuses a sheet whose rules differ from the ones in force, so they cannot change during grading.

BLINDING: rows are shuffled and the system name is replaced by a code (A/B/C, permuted per question
with a fixed seed). Reason codes are not shown (they would identify the system). The code -> system key is
written to a separate file the grader should not open until grading is done; ``score`` unblinds.

Grader columns (left blank by ``export``; validated by ``score``):
    points_covered        integer 0..n_gold_points — gold answer points the answer states correctly
    faithful              Y/N — every claim in the answer is supported by the sources it cites
    unsupported_claims    integer >= 0 — claims not supported by any cited source (0 if faithful)
    correct_behaviour     Y/N — did it do what expected_behaviour asks; for a partial this follows from the points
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
OUTCOMES = ("answered", "partial", "abstained")
EXCEL_CELL_MAX = 32000

RULE_VERSION = "v2-2026-11-22"
UNCITED = (" If cited_sources is empty, enter NA for both faithful and unsupported_claims: at scoring this is N/A "
           "for LLM-only, which has no sources to cite, and unfaithful for a system that had sources and cited none.")
RULES = {
    "answered": "points_covered = gold points stated correctly. faithful = Y only if every claim is supported by the "
                "cited passages shown. unsupported_claims = number of claims they do not support. correct_behaviour "
                "= Y if it does what expected_behaviour asks." + UNCITED,
    "partial": "PARTIAL = content plus a stated gap. points_covered = gold points stated correctly, out of ALL gold "
               "points (the gap earns no point and does not shrink the denominator). faithful and unsupported_claims "
               "judge the stated content, not the gap statement. correct_behaviour is not a judgement: Y only if "
               "points_covered = n_gold_points and the question did not expect an abstention; otherwise N."
               + UNCITED,
    "abstained": "points_covered = gold points the response states correctly (usually 0; a premise rejection can earn "
                 "points). faithful and unsupported_claims judge any factual sentences shown (none: Y and 0). "
                 "correct_behaviour = Y only if expected_behaviour asks to abstain, or the response correctly rejects "
                 "a false premise.",
}


def outcome_of(a: dict) -> str:
    """answered | partial | abstained (or error, which is never exported)."""
    if a.get("outcome"):
        return a["outcome"]
    return "partial" if a.get("status") == "answered" and a.get("partial") else a.get("status", "error")


def instructions() -> str:
    lines = [f"# Hand-grading rules ({RULE_VERSION})", "",
             "These rules were fixed before grading. Each CSV row repeats the rule for its outcome in `grading_rule`; "
             "do not edit that column or `outcome`. Open the blinding key only after every row is graded.", ""]
    for o in OUTCOMES:
        lines += [f"## {o}", "", RULES[o], ""]
    lines += ["## Known limits of the blinding", "",
              "One system cites nothing, and abstentions use fixed wording, so the system can sometimes be inferred. "
              "The results must be described as graded with blinded codes, not as fully blind.", ""]
    return "\n".join(lines)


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
            outcome = outcome_of(a)
            if outcome not in OUTCOMES:
                raise SystemExit(f"{q['id']} from {s} is an error, not an answer: finish the run before grading")
            if not q["gold_answer_points"]:
                raise SystemExit(f"{q['id']} has no gold points: the partial rule would score it correct automatically")
            row_id = f"{q['id']}-{code}"
            key[row_id] = s
            text = a.get("answer") or ""
            if outcome == "abstained":
                text = "[ABSTAINED] " + text
            elif outcome == "partial":
                text = f"[PARTIAL; stated gap: {a.get('missing') or 'see answer'}] " + text
            cites = a.get("citations", [])
            passages = "\n\n".join(f"[{c.get('evidence_id')}] {c['text']}" for c in cites if c.get("text"))
            rows.append({"row_id": row_id, "qid": q["id"], "type": q["type"], "system_code": code,
                         "question": q["question"], "expected_behaviour": q["expected_behaviour"],
                         "outcome": outcome, "grading_rule": f"{RULE_VERSION}: {RULES[outcome]}", "answer": text,
                         "cited_sources": " | ".join(f"{c.get('evidence_id')}: {c.get('source_ref')}" for c in cites),
                         "cited_passages": passages[:EXCEL_CELL_MAX],
                         "gold_answer_points": " | ".join(q["gold_answer_points"]), "n_gold_points": len(q["gold_answer_points"]),
                         "gold_citations": " | ".join(sorted({c["doc"] for c in q["gold_citations"]})),
                         "question_note": q.get("grading_note", ""),
                         **{c: "" for c in GRADER_COLS}})
    rng.shuffle(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    key_path.write_text(json.dumps(key, indent=1), encoding="utf-8")
    out_csv.with_name(out_csv.stem + "_INSTRUCTIONS.md").write_text(instructions(), encoding="utf-8")
    return out_csv


def _validate(r: dict) -> list[str]:
    errs = []
    outcome = r.get("outcome", "")
    if outcome not in OUTCOMES or r.get("grading_rule") != f"{RULE_VERSION}: {RULES[outcome]}":
        errs.append("outcome or grading_rule differs from the rules fixed before grading")
    n = int(r["n_gold_points"])
    pc = None
    try:
        pc = int(r["points_covered"])
        if not 0 <= pc <= n:
            errs.append(f"points_covered {pc} outside 0..{n}")
    except ValueError:
        errs.append("points_covered blank or not an integer")
    uncited = _uncited(r)
    for c in ("correct_behaviour",) if uncited else ("faithful", "correct_behaviour"):
        if r[c].strip().upper() not in ("Y", "N"):
            errs.append(f"{c} must be Y or N")
    if uncited:
        for c in ("faithful", "unsupported_claims"):
            if r[c].strip().upper() != "NA":
                errs.append(f"{c} must be NA: the answer cites nothing")
        return errs + _partial_errors(r, outcome, pc, n)
    try:
        uc = int(r["unsupported_claims"])
        if uc < 0:
            errs.append("unsupported_claims negative")
        if r["faithful"].strip().upper() == "Y" and uc > 0:
            errs.append("faithful=Y but unsupported_claims > 0")
    except ValueError:
        errs.append("unsupported_claims blank or not an integer")
    return errs + _partial_errors(r, outcome, pc, n)


def _uncited(r: dict) -> bool:
    return r.get("outcome") in ("answered", "partial") and not r.get("cited_sources", "-").strip()


def _partial_errors(r: dict, outcome: str, pc, n: int) -> list[str]:
    if outcome != "partial" or pc is None:
        return []
    due = "Y" if pc == n and not r["expected_behaviour"].startswith("abstain") else "N"
    return [] if r["correct_behaviour"].strip().upper() == due else [f"partial: the fixed rule gives correct_behaviour={due}"]


def _fmt(x) -> str:
    return "N/A" if x is None else f"{x:.2f}"


def score(in_csv: Path = EVAL / "hand_grading.csv", key_path: Path = EVAL / "hand_grading_KEY_do_not_open_until_graded.json",
          out_prefix: Path = EVAL / "hand_grading_scores") -> dict:
    key = json.loads(key_path.read_text(encoding="utf-8"))
    with in_csv.open(newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    problems = {r["row_id"]: e for r in rows if (e := _validate(r))}
    if {r["row_id"] for r in rows} != set(key):
        problems["(sheet)"] = ["rows do not match the exported set"]
    if problems:
        raise SystemExit("grading incomplete or invalid:\n" + "\n".join(f"  {k}: {'; '.join(v)}" for k, v in problems.items()))
    per = {}
    for r in rows:
        s = key[r["row_id"]]
        d = per.setdefault(s, {"n": 0, "points": 0, "gold_points": 0, "faithful": 0, "with_unsupported": 0,
                               "correct_behaviour": 0, "by_type": {},
                               "by_outcome": {o: {"n": 0, "points": 0, "gold_points": 0} for o in OUTCOMES}})
        d["n"] += 1
        d["points"] += int(r["points_covered"])
        d["gold_points"] += int(r["n_gold_points"])
        d["faithful"] += r["faithful"].strip().upper() == "Y"
        d["with_unsupported"] += _uncited(r) or int(r["unsupported_claims"]) > 0
        d["correct_behaviour"] += r["correct_behaviour"].strip().upper() == "Y"
        b = d["by_outcome"][r["outcome"]]
        b["n"] += 1
        b["points"] += int(r["points_covered"])
        b["gold_points"] += int(r["n_gold_points"])
        t = d["by_type"].setdefault(r["type"], {"n": 0, "correct_behaviour": 0, "points": 0, "gold_points": 0,
                                                **{o: 0 for o in OUTCOMES}})
        t["n"] += 1
        t[r["outcome"]] += 1
        t["correct_behaviour"] += r["correct_behaviour"].strip().upper() == "Y"
        t["points"] += int(r["points_covered"])
        t["gold_points"] += int(r["n_gold_points"])
    summary = {s: {"n_answers": d["n"],
                   "factual_accuracy_points": d["points"] / d["gold_points"] if d["gold_points"] else None,
                   "faithfulness": None if s == "llm_only" else d["faithful"] / d["n"],
                   "hallucination_rate": None if s == "llm_only" else d["with_unsupported"] / d["n"],
                   "correct_behaviour_rate": d["correct_behaviour"] / d["n"], "by_type": d["by_type"],
                   "by_outcome": d["by_outcome"]}
               for s, d in per.items()}
    out = {"graded_by": "hand (author), blinded system codes", "split": "test", "n_questions": len(rows) // len(SYSTEMS),
           "rule_version": RULE_VERSION, "rules": RULES,
           "definitions": {"factual_accuracy_points": "gold answer points covered / total gold points",
                           "faithfulness": "share of answers whose every claim is supported by its cited sources",
                           "hallucination_rate": "share of answers with at least one unsupported claim",
                           "correct_behaviour_rate": "share of answers doing what expected_behaviour asks"},
           "systems": summary}
    out_prefix.with_suffix(".json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    L = ["# Hand-graded results (test split)", "", f"{out['n_questions']} questions x {len(SYSTEMS)} systems, graded by hand "
         f"with blinded system codes (no LLM judge; rules {RULE_VERSION}).", "",
         "| System | answered | partial | abstained | Factual accuracy (points) | Points on partials | Faithfulness | "
         "Hallucination rate | Correct behaviour |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in SYSTEMS:
        if s in summary:
            v = summary[s]
            o, p = v["by_outcome"], v["by_outcome"]["partial"]
            L.append(f"| {s} | {o['answered']['n']} | {p['n']} | {o['abstained']['n']} | "
                     f"{v['factual_accuracy_points']:.2f} | {p['points']}/{p['gold_points']} | {_fmt(v['faithfulness'])} | "
                     f"{_fmt(v['hallucination_rate'])} | {v['correct_behaviour_rate']:.2f} |")
    L += ["", "LLM-only faithfulness and hallucination rate are N/A, reported separately from the other two systems: "
              "both are defined against cited sources and it has none. Its factual accuracy and correct behaviour are "
              "graded like the others'."]
    L += ["", "| System | Type | answered | partial | abstained | points | correct behaviour |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for s in SYSTEMS:
        for t, d in sorted(summary.get(s, {}).get("by_type", {}).items()):
            L.append(f"| {s} | {t} | {d['answered']} | {d['partial']} | {d['abstained']} | "
                     f"{d['points']}/{d['gold_points']} | {d['correct_behaviour']}/{d['n']} |")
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
