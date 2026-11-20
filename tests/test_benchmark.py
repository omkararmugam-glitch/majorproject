"""Benchmark integrity: live absence checks, resolvable contradicting sources, clean strings, frozen split."""
import json
import re
from pathlib import Path

import pandas as pd
import pytest

from src.config import CFG

BENCH = Path(__file__).resolve().parents[1] / "data" / "benchmark" / "benchmark.json"


@pytest.fixture(scope="module")
def bench():
    return json.loads(BENCH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def chunks():
    return pd.read_parquet(CFG.KB_CHUNKS_PARQUET)


def test_no_control_characters_anywhere(bench):
    raw = BENCH.read_text(encoding="utf-8")
    assert not [c for c in raw if ord(c) < 32 and c not in "\n\r\t"]


def test_unanswerable_patterns_are_live_and_absent_from_kb(bench, chunks):
    for q in (q for q in bench["questions"] if q["type"] == 6):
        pat = q["answer_key"]["absence_check"]["pattern"]
        assert re.search(pat, q["question"], re.I), f"{q['id']}: pattern cannot even match its own question (dead regex)"
        hits = chunks["text"].str.contains(pat, flags=re.I, regex=True).sum()
        assert hits == 0, f"{q['id']} is answerable from the KB ({hits} chunks match)"


def test_false_premise_questions_have_resolvable_contradicting_sources(bench, chunks):
    for q in (q for q in bench["questions"] if q["type"] == 7):
        srcs = q["answer_key"]["contradicting_sources"]
        assert srcs
        for s in srcs:
            sub = chunks.loc[chunks["doc_id"] == s["doc"], "text"]
            assert sub.str.contains(s["pattern"], flags=re.I, regex=True).any(), f"{q['id']}: {s}"


def test_split_and_counts_are_frozen(bench):
    counts = {}
    for q in bench["questions"]:
        counts[q["type"]] = counts.get(q["type"], 0) + 1
    assert counts == {1: 15, 2: 12, 3: 12, 4: 15, 5: 12, 6: 12, 7: 12}
    test_ids = sorted(q["id"] for q in bench["questions"] if q["split"] == "test")
    assert len(test_ids) == 18
    assert all("numeric_exact" not in json.dumps(q["answer_key"]) for q in bench["questions"])
    assert "numerical_fidelity" in bench["metric_definitions"]
