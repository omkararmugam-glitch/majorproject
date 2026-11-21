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
                                     "citations": [{"evidence_id": "D1", "source_ref": "IRENA p. 3"}]}) + "\n")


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
    with out.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    res = gh.score(out, tmp_path / "key.json", tmp_path / "s")["systems"]
    assert res["proposed"]["faithfulness"] == 1.0 and res["proposed"]["factual_accuracy_points"] == 1.0
    assert res["llm_only"]["hallucination_rate"] == 1.0 and (tmp_path / "s.md").exists()
