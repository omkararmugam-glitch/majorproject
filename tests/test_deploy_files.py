"""Guards for the container/CI files: the junit verdict, and labels that must not drift from the lock."""
import re
from pathlib import Path

from scripts.ci.check_junit import verdict

ROOT = Path(__file__).resolve().parents[1]
KNOWN = {"_note": "x", "tests/test_api.py::test_known": "reason"}


def _xml(tmp_path, cases):
    body = "".join(f'<testcase classname="{c}" name="{n}">{inner}</testcase>' for c, n, inner in cases)
    p = tmp_path / "r.xml"
    p.write_text(f'<testsuites><testsuite>{body}</testsuite></testsuites>', encoding="utf-8")
    return p


def test_only_undocumented_failures_fail_ci(tmp_path):
    p = _xml(tmp_path, [("tests.test_api", "test_known", "<failure/>"), ("tests.test_api", "test_ok", ""),
                        ("tests.test_x", "test_skip", "<skipped/>")])
    assert verdict(p, KNOWN) == ([], [], {"passed": 1, "failed": 1, "skipped": 1})
    p = _xml(tmp_path, [("tests.test_api", "test_new[a]", "<error/>"), ("tests.test_api", "test_known", "")])
    unexpected, now_passing, _ = verdict(p, KNOWN)
    assert unexpected == ["tests/test_api.py::test_new[a]"] and now_passing == ["tests/test_api.py::test_known"]


def test_image_labels_match_the_lock():
    lock = dict(re.findall(r"^([a-z0-9-]+)==(\S+)", (ROOT / "requirements.lock").read_text(encoding="utf-8"), re.M))
    labels = dict(re.findall(r'solar\.([a-z0-9-]+)="([^"]+)"', (ROOT / "Dockerfile").read_text(encoding="utf-8")))
    python = (ROOT / ".python-version").read_text(encoding="utf-8").strip()
    assert labels.pop("python") == python and labels and all(lock[k] == v for k, v in labels.items()), labels


def test_dockerignore_is_an_allowlist_that_keeps_secrets_and_data_out():
    lines = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    allowed = {x[1:].split("/")[0] for x in lines if x.startswith("!")}
    assert lines[0] == "*" or "*" in lines
    assert not allowed & {"data", "artifacts", "tests", ".env", "docs", "scripts"}, allowed
