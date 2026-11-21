"""Guard against invisible control characters in source (they silently broke regex word boundaries twice)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_no_control_characters_in_python_sources():
    bad = []
    for p in ROOT.rglob("*.py"):
        if ".git" in p.parts:
            continue
        text = p.read_text(encoding="utf-8")
        hits = sorted({hex(ord(c)) for c in text if ord(c) < 32 and c not in "\n\r\t"})
        if hits:
            bad.append(f"{p.relative_to(ROOT)}: {hits}")
    assert not bad, bad
