"""Hand-grading harness round trip: export (blinded) -> fill -> score; incomplete sheets are refused."""
import csv
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def gh():
    spec = importlib.util.spec_from_file_location("grading_harness", ROOT / "scripts" / "grading_harness.py")
    m = importlib.util.module_from_spec(spec)
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    spec.loader.exec_module(m)
    return m


def _fake_answers(gh, d: Path):
    d.mkdir()
    for s in gh.SYSTEMS:
        with (d / f"{s}.jsonl").open("w", encoding="utf-8") as fh:
            for q in gh._test_questions():
                fh.write(json.dumps({"qid": q["id"], "system": s, "status": "answered", "abstain_code": None,
                                     "answer": f"{s} answer to {q['id']}",
                                     "citations": [] if s == "llm_only" else
                                     [{"evidence_id": "D1", "source_ref": "IRENA p. 3"}]}) + "\n")


def test_export_is_blinded_and_score_unblinds(gh, tmp_path):
    _fake_answers(gh, tmp_path / "answers")
    out = gh.export(tmp_path / "answers", tmp_path / "g.csv", tmp_path / "key.json")
    rows = list(csv.DictReader(out.open(encoding="utf-8-sig")))
    assert len(rows) == 54 and all(r["points_covered"] == "" for r in rows)
    assert set(r["system_code"] for r in rows) == {"A", "B", "C"}
    assert not any(c in r for r in rows for c in ("system", "system_name"))   # no column reveals the system
    key = json.loads((tmp_path / "key.json").read_text())
    with pytest.raises(SystemExit, match="incomplete"):
        gh.score(out, tmp_path / "key.json", tmp_path / "s")
    for r in rows:                                   # grade: 'proposed' gets everything right
        good = key[r["row_id"]] == "proposed"
        r.update(points_covered=r["n_gold_points"] if good else "0", faithful="Y" if good else "N",
                 unsupported_claims="0" if good else "1", correct_behaviour="Y" if good else "N")
    for r in rows:
        if key[r["row_id"]] == "llm_only":           # cites nothing: NA by the fixed rule
            r.update(faithful="NA", unsupported_claims="NA")
    with out.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    res = gh.score(out, tmp_path / "key.json", tmp_path / "s")["systems"]
    assert res["proposed"]["faithfulness"] == 1.0 and res["proposed"]["factual_accuracy_points"] == 1.0
    assert res["llm_only"]["hallucination_rate"] is None and res["llm_only"]["faithfulness"] is None
    assert res["rag_llm"]["hallucination_rate"] == 1.0 and "N/A" in (tmp_path / "s.md").read_text(encoding="utf-8")


def test_partial_is_its_own_outcome_with_a_rule_fixed_before_grading(gh, tmp_path):
    row = {"outcome": "partial", "grading_rule": f"{gh.RULE_VERSION}: {gh.RULES['partial']}", "n_gold_points": "3",
           "points_covered": "2", "faithful": "Y", "unsupported_claims": "0", "correct_behaviour": "N",
           "expected_behaviour": "model_number_plus_cited_mechanism"}
    assert gh._validate(row) == []
    assert gh._validate({**row, "correct_behaviour": "Y"})                       # not all points: never Y
    assert gh._validate({**row, "points_covered": "3", "correct_behaviour": "Y"}) == []
    assert gh._validate({**row, "points_covered": "3", "correct_behaviour": "Y",
                         "expected_behaviour": "abstain_insufficient_evidence"})
    assert gh._validate({**row, "grading_rule": "changed during grading"})
    assert gh.outcome_of({"status": "answered", "partial": True}) == "partial"
    _fake_answers(gh, tmp_path / "answers")
    gh.export(tmp_path / "answers", tmp_path / "g.csv", tmp_path / "key.json")
    assert gh.RULES["partial"] in (tmp_path / "g_INSTRUCTIONS.md").read_text(encoding="utf-8")
