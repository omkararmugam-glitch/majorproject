"""Re-verify cached window summaries under the current claim rules WITHOUT a new LLM call: the written summary is
replayed from the LLM call cache (src.llm cache_only) and verified again. A summary whose sentence types would change
is rewritten; the others are left byte-identical.

    python scripts/fully_automatic/reverify_cached.py SITE [SITE ...]  -> artifacts/fully_automatic/reverify.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main(sites: list[str]) -> dict:
    from app.components import findings as F
    from src.llm_budget import remaining
    from src.verify.extract_claims import is_no_explanation
    before = remaining()
    out = {"sites": {}}
    for sid in sites:
        f = F.cached(sid)
        rows = []
        for w, s in zip(f["windows"], f["summaries"]):
            a = (s or {}).get("answer") or {}
            stale = [x["text"] for x in a.get("final_sentences", [])
                     if x["type"] == "META" and is_no_explanation(x["text"])]
            row = {"window": F._label(w), "stale_meta_sentences": stale}
            if stale:
                p = F.summary_path(sid, s["key"])
                keep = s.get("hypotheses")
                p.unlink()
                new = F.summarize(sid, w, live=False)          # LLM call cache only: nothing is sent
                if keep and new.get("hypotheses") != keep:
                    row["hypotheses_changed"] = True
                a2 = new.get("answer") or {}
                row["after"] = [{"type": x["type"], "verdict": x["verdict"], "text": x["text"]}
                                for x in a2.get("final_sentences", [])]
                row["answer_missing"] = new.get("answer_missing")
            rows.append(row)
        out["sites"][sid] = rows
    out["llm_calls"] = before - remaining()
    dest = ROOT / "artifacts" / "fully_automatic" / "reverify.json"
    dest.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1:]), indent=1, ensure_ascii=False))
