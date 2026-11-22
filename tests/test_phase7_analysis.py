"""Phase 7 analysis machinery, on synthetic data only (the real results stay sealed)."""
import csv
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _trace(config, outcome, code=None, rejected=False, answer=""):
    return {"config": config, "elapsed_s": 1.0, "calls": [],
            "totals": {"logical_calls": 1, "api_attempts": 1, "tokens_in": 10, "tokens_out": 2, "cache_hits": 0},
            "result": {"outcome": outcome, "abstain_code": code, "premise_rejected": rejected, "answer": answer,
                       "route": None}}


def _q(qid, t, expected, code=None):
    return {"id": qid, "type": t, "question": "q", "expected_behaviour": expected, "requires_tools": ["RAG"],
            "answer_key": {"abstain_code": code} if code else {}}


def test_reason_code_is_scored_separately_from_the_decision():
    A = _load("analyse_phase7")
    q = _q("a", 6, "abstain_insufficient_evidence", "A2_INSUFFICIENT_EVIDENCE")
    rows = [A.question_row(q, _trace("proposed", "abstained", "A2_INSUFFICIENT_EVIDENCE")),
            A.question_row(q, _trace("proposed", "abstained", "A4_UNVERIFIABLE_CLAIM")),
            A.question_row(_q("b", 1, "answer_with_citations"), _trace("proposed", "abstained", "A2_INSUFFICIENT_EVIDENCE"))]
    m = A.metrics(rows)
    assert m["reason_code_accuracy"] == [1, 3] and m["right_decision_right_code"] == [1, 2]
    assert m["abstention_precision_types67"] == [2, 3] and m["abstention_recall_types67"] == [2, 2]


def test_llm_only_is_not_scored_on_signals_it_does_not_have():
    A = _load("analyse_phase7")
    m = A.metrics([A.question_row(_q("a", 7, "reject_false_premise"), _trace("llm_only", "answered"))])
    for k in ("abstention_recall_types67", "false_premise_rejection", "reason_code_accuracy", "completed_full"):
        assert m[k] is None


def test_sweep_uses_both_conditions_of_the_detector():
    A = _load("analyse_phase7")
    items = [{"positive": True, "checks": [{"contradiction": 0.7, "entailment": 0.1}]},
             {"positive": False, "checks": [{"contradiction": 0.9, "entailment": 0.95}]}]
    at = {p["threshold"]: p for p in A.sweep(items)}
    assert (at[0.6]["tp"], at[0.6]["fp"], at[0.6]["recall"]) == (1, 0, 1.0)
    assert at[0.8]["recall"] == 0.0 and at[0.8]["precision"] is None


def test_calibration_reports_compression_and_groups_ties():
    C = _load("phase7_calibration")
    assert C.spread([0.9, 0.91, 0.92, 0.9])["compressed"] and not C.spread([0.1, 0.3, 0.55, 0.8, 0.95])["compressed"]
    assert C.ece([(1.0, 1), (1.0, 1)]) == 0 and C.ece([(0.9, 0), (0.9, 0)]) == pytest.approx(0.9)
    rc = C.risk_coverage([(0.9, 1), (0.9, 0), (0.2, 0)])
    assert len(rc) == 2 and rc[0]["risk"] == 0.5 and rc[-1]["coverage"] == 1.0


def test_kappa():
    R = _load("repool_retrieval")
    assert R.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)
    assert R.cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(0.0)
    assert R.cohen_kappa([1, 1], [1, 1]) is None
    assert R.cohen_kappa([0, 1, 2], [0, 1, 1], "linear") > R.cohen_kappa([0, 1, 2], [0, 1, 1]) - 1e-9


def test_corpus_sheet_is_additive_and_cannot_be_scored_before_the_main_sheet(tmp_path):
    H = _load("corpus_hallucination")
    blank = tmp_path / "blank.csv"
    with blank.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=H.KEEP)
        w.writeheader()
        w.writerow({k: "x" for k in H.KEEP})
    before = blank.read_bytes()
    out = H.export(blank, tmp_path / "sheet.csv")
    assert blank.read_bytes() == before and list(csv.DictReader(out.open(encoding="utf-8-sig")))[0][H.COL] == ""
    with pytest.raises(SystemExit, match="score the main"):
        H.score(out, tmp_path / "key.json", tmp_path / "missing.json")
