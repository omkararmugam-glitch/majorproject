from hashlib import sha256
import pytest

from scripts.replay_manifest import check_bundle


def test_digest_prevents_partial_or_damaged_replay(tmp_path):
    expected = {}
    for name in ("paired.csv", "candidate.joblib"):
        data = name.encode()
        (tmp_path / name).write_bytes(data)
        expected[name] = sha256(data).hexdigest()
    assert check_bundle(tmp_path, expected) == expected
    with pytest.raises(ValueError):
        check_bundle(tmp_path, {})
    (tmp_path / "candidate.joblib").write_bytes(b"damaged")
    with pytest.raises(ValueError):
        check_bundle(tmp_path, expected)
