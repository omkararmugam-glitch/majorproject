import pytest

from scripts.verify_pvdaq import REFS, compare, fingerprint


def test_replay_requires_every_pair_exactly_once():
    expected = [
        {"site": s, "lead_h": h, "error": 0}
        for s in ("2107", "9068", "9069") for h in (1, 24, 168, 720)
    ]
    compare(expected, expected)
    compare([{**r, "quarters": {1: 0.92}} for r in expected],
            [{**r, "quarters": {"1": 0.92}} for r in expected])
    for wrong in (expected[:11], expected[:11] + [expected[0]]):
        with pytest.raises(ValueError):
            compare(wrong, wrong)
    with pytest.raises(ValueError):
        compare([{**expected[0], "error": 1}, *expected[1:]], expected)


def test_snapshot_includes_source_and_evidence_only(tmp_path):
    for folder in ("src", "scripts", "research/results"):
        (tmp_path / folder).mkdir(parents=True)
    for key in REFS:
        (tmp_path / "research/results" / key).write_text("{}")
    for key in ("research_pvdaq.py", "pvdaq_seasonal.py", "verify_pvdaq.py", "pvdaq_hashes.json"):
        (tmp_path / "scripts" / key).touch()
    (tmp_path / "research/replay-requirements.txt").touch()
    with pytest.raises(ValueError):
        fingerprint(tmp_path)
    code = tmp_path / "src/model.py"
    code.write_text("a")
    first = fingerprint(tmp_path)
    (tmp_path / "src/.env").write_text("ignored")
    assert first == fingerprint(tmp_path)
    code.write_text("b")
    assert first != fingerprint(tmp_path)
    code.write_text("a")
    (tmp_path / "research/results" / REFS[0]).write_text("[]")
    assert first != fingerprint(tmp_path)
