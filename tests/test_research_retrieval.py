import json

import pytest

from scripts.research_retrieval import quality, transitions


def test_duplicate_and_missing():
    r = quality(["1", "1", "2"], {"1", "3"})
    assert r["precision"] == 0.2 and r["recall"] == 0.5
    assert quality([], {"1"})["mrr"] == 0
    with pytest.raises(ValueError):
        quality([], set())


def test_transition(tmp_path):
    path = tmp_path / "sample"
    item = dict(
        category="fact", id="A", gold=["a"], hybrid=["a"], hybrid_rerank=["b", "a"]
    )
    path.write_text(json.dumps(item))
    assert transitions(path)["lost_ids"] == ["A"]
