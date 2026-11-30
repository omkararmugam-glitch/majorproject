"""C9 worked example on the REAL replay archive (hit_2010, replay over the measured record): pick the week whose
measured output fell furthest below the forecast, build its evidence exactly as the summary does, and pass candidate
summary sentences through the existing verifier (src.verify.verify.verify_all), with the window's DATA evidence and
the corpus passages the summary retrieves.

No LLM is called: the sentences are given, so the ledger is deterministic and spends no quota. The verdicts come from
the same verification layer an Ask answer goes through (number match + re-execution for DATA claims, NLI entailment
for mechanistic claims). Writes artifacts/build/worked_summary.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SITE, MODE = "hit_2010", "replay"


def worst_week() -> tuple[pd.Timestamp, pd.Timestamp, dict]:
    from app.components.window_evidence import window_residual
    from app.components import activity
    df = activity.forecasts(SITE, MODE)
    t = pd.to_datetime(df["target_time_utc"], utc=True)
    best = None
    for start in pd.date_range(t.min().normalize(), t.max().normalize(), freq="7D"):
        end = start + pd.Timedelta(days=7)
        r = window_residual(SITE, MODE, start, end)
        if r and (best is None or r[0]["value"] < best[2]["value"]):
            best = (start, end, r[0])
    return best


def main() -> int:
    from src.evidence import from_chunk
    from src.rag.rerank import search
    from src.verify.extract_claims import Claim, claim_numbers
    from src.verify.verify import verify_all
    from app.components.summary import DOC_QUERY
    from app.components.window_evidence import evidence as window_evidence
    start, end, res = worst_week()
    pct = res["value"]
    ev = window_evidence(SITE, MODE, start, end)
    n = len(ev)
    ev += [from_chunk(h, n + i + 1) for i, h in enumerate(search(DOC_QUERY))]
    below = abs(pct)
    sentences = [
        (f"Measured output was {below:g} % below the forecast across this window.", "NUMERICAL"),
        (f"Output was {below:g} % below expectation and the available evidence does not identify why.", "NUMERICAL"),
        ("Output fell because dust and soiling accumulated on the modules during this week.", "MECHANISTIC"),
        ("Output fell because the inverter was clipping at its rated power.", "MECHANISTIC"),
        ("Soiling reduces the light reaching the cells and so reduces photovoltaic output.", "MECHANISTIC"),
    ]
    cited = [e.evidence_id for e in ev]
    claims = [Claim(f"C{i + 1}", s, cited, k, claim_numbers(s)) for i, (s, k) in enumerate(sentences)]
    verdicts = verify_all(claims, ev)
    ledger = []
    for c, v in zip(claims, verdicts):
        d = v.to_dict()
        ledger.append({"claim": c.text, "type": c.type, "verdict": d.get("verdict"), "evidence_id": d.get("evidence_id"),
                       "method": d.get("method"), "detail": d.get("detail"), "score": d.get("score")})
    out = {"site_id": SITE, "mode": MODE, "window": [str(start), str(end)], "pct_vs_forecast": pct,
           "residual_statement": res["statement"], "query": res["query"],
           "evidence": [{"id": e.evidence_id, "kind": str(getattr(e, "kind", "")),
                         "text": (getattr(e, "text", "") or "")[:300]} for e in ev],
           "ledger": ledger, "llm_calls": 0}
    (ROOT / "artifacts" / "build" / "worked_summary.json").write_text(json.dumps(out, indent=1, default=str),
                                                                      encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("window", "pct_vs_forecast", "ledger")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
