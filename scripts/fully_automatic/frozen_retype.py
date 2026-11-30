"""The NO_EXPLANATION rule was widened (a modifier may sit between the article and "cause": "a specific cause").
Re-type every typed sentence in the frozen evaluation's traces (read-only) under the current rule and count changes.

    python scripts/fully_automatic/frozen_retype.py   -> artifacts/fully_automatic/frozen_retype.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _verdicts(obj):
    if isinstance(obj, dict):
        if "claim" in obj and "type" in obj and isinstance(obj["claim"], str):
            yield obj
        for v in obj.values():
            yield from _verdicts(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _verdicts(v)


def main() -> dict:
    from src.verify.extract_claims import is_causal_attribution, is_no_explanation
    files = sorted((ROOT / "artifacts" / "evaluation").rglob("*.json"))
    traces = typed = meta = 0
    changed, causal = [], []
    for p in files:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        vs = list(_verdicts(d))
        if not vs:
            continue
        traces += 1
        for v in vs:
            typed += 1
            meta += v["type"] == "META"
            now_ne = is_no_explanation(v["claim"])
            if now_ne != (v["type"] == "NO_EXPLANATION"):
                changed.append({"file": p.relative_to(ROOT).as_posix(), "claim": v["claim"], "was": v["type"]})
            if is_causal_attribution(v["claim"]):
                causal.append({"file": p.relative_to(ROOT).as_posix(), "claim": v["claim"], "type": v["type"]})
    out = {"rule": "evidence-subject, negated; why / cause / reason as object, up to two modifiers before 'cause'",
           "files_with_typed_sentences": traces, "typed_sentences_scanned": typed, "of_which_META": meta,
           "type_would_change": len(changed), "changes": changed[:50], "causal_attribution_sentences": len(causal),
           "causal_examples": causal[:20]}
    dest = ROOT / "artifacts" / "fully_automatic" / "frozen_retype.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    r = main()
    print({k: v for k, v in r.items() if k not in ("changes", "causal_examples")})
    for c in r["changes"]:
        print("  ", c)
