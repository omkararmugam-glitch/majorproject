"""ONE fully generated window summary, end to end (LLM synthesis -> claim extraction -> verification), on one window
of the replay over the measured record. Run once before the viva to show the path works; not a routine.

The API key is read from .env into this process only (never printed or written). The result is cached by window by
app.components.summary itself, so re-selecting the window in the app spends no quota.
Writes artifacts/build/generated_summary.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SITE, MODE = "hit_2010", "replay"
START, END = "2010-09-17 00:00:00+00:00", "2010-09-24 00:00:00+00:00"


def load_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main() -> int:
    import pandas as pd
    load_env()
    from app.components.summary import summarize
    # --reverify: drop the window's stored summary and verify again from the LLM call cache (no new LLM call)
    reverify = "--reverify" in sys.argv
    if reverify:
        for f in (ROOT / "artifacts" / "sites" / SITE / "summaries").glob("*.json"):
            if json.loads(f.read_text(encoding="utf-8")).get("window", {}).get("start") == START:
                f.unlink()
    out = summarize(SITE, MODE, pd.Timestamp(START), pd.Timestamp(END), live=not reverify)
    a = out.get("answer") or {}
    def ledger(verdicts):
        return [{k: v.get(k) for k in ("claim_id", "claim", "type", "verdict", "strength", "method", "evidence_id",
                                       "detail")} | ({"considered_causal_claims": (v.get("nli") or {}).get(
                                           "considered_causal_claims")} if v.get("type") == "NO_EXPLANATION" else {})
                for v in verdicts]
    attempts = [{"draft": [s.get("text") for s in (t.get("draft") or {}).get("sentences", [])],
                 "llm": {k: ((t.get("draft") or {}).get("llm") or {}).get(k) for k in ("model", "cached")},
                 "ledger": ledger(t.get("verdicts", [])), "passes": t.get("passes")}
                for t in a.get("attempts", [])]
    res = {"reverified_from_llm_cache": reverify, "window": out.get("window"), "from_cache": out.get("from_cache"), "status": a.get("status"),
           "abstain_code": a.get("abstain_code"), "abstain_reason": a.get("abstain_reason"),
           "final_text": a.get("text"), "final_sentences": a.get("final_sentences"), "attempts": attempts,
           "retried": a.get("retried"), "evidence_ids": [e.get("evidence_id") for e in a.get("evidence", [])]}
    (ROOT / "artifacts" / "build" / "generated_summary.json").write_text(json.dumps(res, indent=1, default=str),
                                                                         encoding="utf-8")
    print(json.dumps(res, indent=1, default=str)[:5000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
