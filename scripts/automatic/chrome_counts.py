"""Chrome grep counts over app/, at a git revision and in the working tree (section 7 of the master prompt).

Usage:  python scripts/automatic/chrome_counts.py [BASE_REV]      (default BASE_REV = b95aaba, this branch's base)
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PATTERNS = {
    "st.caption(": r"st\.caption\(",
    "st.info(": r"st\.info\(",
    "st.warning(": r"st\.warning\(",
    "st.success(": r"st\.success\(",
    "st.expander(About|How this works|Notes|Details)": r"st\.expander\(\s*[\"'](About|How this works|Notes|Details)",
    "phrases": r"(?i)research prototype|for planning purposes|results may vary|please note|keep in mind|it is important|"
               r"this page shows|this section|note that|disclaimer|be aware",
    "a fixed site named in UI text (hit_2010 / DEFAULT_SITE_ID)": r"DEFAULT_SITE_ID|hit_2010",
}


def count(texts: dict[str, str]) -> dict[str, int]:
    return {k: sum(len(re.findall(p, t)) for t in texts.values()) for k, p in PATTERNS.items()}


def at_rev(rev: str) -> dict[str, str]:
    files = subprocess.run(["git", "ls-tree", "-r", "--name-only", rev, "app"], cwd=ROOT, capture_output=True,
                           text=True, check=True).stdout.split()
    return {f: subprocess.run(["git", "show", f"{rev}:{f}"], cwd=ROOT, capture_output=True, text=True,
                              encoding="utf-8", errors="replace").stdout for f in files if f.endswith(".py")}


def working() -> dict[str, str]:
    return {str(p.relative_to(ROOT)): p.read_text(encoding="utf-8") for p in (ROOT / "app").rglob("*.py")}


if __name__ == "__main__":
    base = sys.argv[1] if len(sys.argv) > 1 else "b95aaba"
    out = {"base_rev": base, "before": count(at_rev(base)), "after": count(working())}
    print(json.dumps(out, indent=2))
    (ROOT / "artifacts" / "automatic" / "chrome_counts.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
