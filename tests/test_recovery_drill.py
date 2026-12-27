import hashlib
import pytest

from scripts import recovery_drill as recovery


@pytest.fixture
def bundle(tmp_path):
    src = tmp_path / "backup"
    src.mkdir()
    expected = {}
    for name in ("paired.csv", "candidate.joblib"):
        (src / name).write_bytes(name.encode())
        expected[name] = hashlib.sha256(name.encode()).hexdigest()
    return src, tmp_path / "restore", expected


def test_recover_to_new_directory_only(bundle):
    src, target, expected = bundle
    (src / "unrelated").touch()
    recovery.restore(*bundle)
    assert set(f.name for f in target.iterdir()) == set(expected)
    assert recovery.check_bundle(target, expected) == expected
    with pytest.raises(FileExistsError):
        recovery.restore(*bundle)


def test_damage_during_copy_cannot_publish(bundle, monkeypatch):
    _, target, _ = bundle
    monkeypatch.setattr(recovery.shutil, "copyfile", lambda s, d: d.write_bytes(b"x"))
    with pytest.raises(ValueError, match="differ"):
        recovery.restore(*bundle)
    assert not target.exists()
    assert list(target.parent.iterdir()) == [bundle[0]]


def test_missing_model_cannot_publish(bundle):
    src, target, _ = bundle
    (src / "candidate.joblib").unlink()
    with pytest.raises(FileNotFoundError):
        recovery.restore(*bundle)
    assert not target.exists()
