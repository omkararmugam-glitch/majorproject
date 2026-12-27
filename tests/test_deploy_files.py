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


def test_empty_or_skipped_report_cannot_pass(tmp_path):
    from scripts.ci.check_junit import main
    for cases in ([], [("tests.test_x", "test_skip", "<skipped/>")]):
        assert main([str(_xml(tmp_path, cases))]) == 1


def test_release_mode_rejects_even_a_known_failure(tmp_path):
    from scripts.ci.check_junit import main
    path = _xml(tmp_path, [
        ("tests.test_api", "test_ask_returns_the_whole_glass_box_from_one_response", "<failure/>"),
        ("tests.test_api", "test_ok", ""),
    ])
    assert main([str(path), "--strict"]) == 1
    assert main([str(_xml(tmp_path, [("tests.test_api", "test_ok", "")])), "--strict"]) == 0


def test_ci_artifact_retains_only_counts(tmp_path):
    import json
    from scripts.ci.check_junit import main
    report = _xml(tmp_path, [
        ("tests.test_private", "test_case[private-site]", "<failure>private payload</failure>"),
        ("tests.test_ok", "test_pass", ""),
    ])
    assert main([str(report), "--summary"]) == 1
    assert json.loads(report.with_suffix(".counts.json").read_text()) == {
        "passed": 1, "failed": 1, "skipped": 0, "unexpected": 1,
    }
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf8")
    assert "path: report.xml" not in workflow
    assert "path: report.counts.json" in workflow
    assert "check_junit.py report.xml --strict" in workflow
