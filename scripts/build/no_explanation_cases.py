"""NO_EXPLANATION, both ways, on the REAL replay archive window (hit_2010, 2010-09-17 to 09-24, measured output 6.3 %
below the forecast), through the real claim extraction (src.verify.extract_claims.extract) and the real verifier
(src.verify.verify.verify_all). No LLM is called: the summary sentences are given.

Case 1 (honest): the evidence is the window's DATA statement and the corpus passages the summary retrieves. The causal
           claims a summary might make (soiling, clipping) are not supported, so "the available evidence does not
           identify why" is SUPPORTED.
Case 1b:   the same window with no causal claim in the answer at all: SUPPORTED (the ledger holds no cause).
Case 2 (constructed deliberately): the same window plus ONE constructed DATA item that does establish a cause (an
           inverter outage that accounts for the shortfall). It is labelled CONSTRUCTED in its source_ref and never
           written to any store. The causal claim is SUPPORTED, so the same no-explanation sentence is REFUTED.

Writes artifacts/build/no_explanation_cases.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SITE, MODE = "hit_2010", "replay"
START, END = "2010-09-17 00:00:00+00:00", "2010-09-24 00:00:00+00:00"
CLAUSE = "Output was 6.3 % below expectation and the available evidence does not identify why."
CONSTRUCTED = ("Between 2010-09-17 and 2010-09-24 the site's inverter was offline for 14 daylight hours, during "
               "which measured output was 0 W. This outage accounts for the shortfall of measured output against the "
               "forecast in this window.")


def run_case(name: str, evidence: list, sentences: list) -> dict:
    """``sentences``: text, or (text, [cited evidence ids]); plain text cites every evidence item."""
    from src.verify.extract_claims import extract, is_causal_attribution
    from src.verify.verify import verify_all
    cited = [e.evidence_id for e in evidence]
    draft = SimpleNamespace(sentences=[{"text": s, "evidence_ids": cited} if isinstance(s, str) else
                                       {"text": s[0], "evidence_ids": list(s[1])} for s in sentences])
    claims = extract(draft, "")
    verdicts = verify_all(claims, evidence)
    ledger = [{"claim_id": c.claim_id, "claim": c.text, "type": c.type, "causal": is_causal_attribution(c.text),
               "verdict": v.verdict, "strength": v.strength, "method": v.method, "evidence_id": v.evidence_id,
               "detail": v.detail, **({"considered_causal_claims": v.nli.get("considered_causal_claims")}
                                       if c.type == "NO_EXPLANATION" else {})}
              for c, v in zip(claims, verdicts)]
    ne = next(x for x in ledger if x["type"] == "NO_EXPLANATION")
    return {"case": name, "no_explanation_verdict": ne["verdict"], "no_explanation_strength": ne["strength"],
            "ledger": ledger}


def main() -> int:
    import pandas as pd

    from src.evidence import Evidence, EvidenceType, from_chunk
    from src.rag.rerank import search
    from app.components.summary import DOC_QUERY
    from app.components.window_evidence import evidence as window_evidence
    ev = window_evidence(SITE, MODE, pd.Timestamp(START), pd.Timestamp(END))
    ev += [from_chunk(h, len(ev) + i + 1) for i, h in enumerate(search(DOC_QUERY))]
    honest = run_case("1: nothing explains the shortfall", ev, [
        "Measured output was 6.3 % below the forecast across this window.", CLAUSE,
        "Output fell because dust and soiling accumulated on the modules during this week.",
        "Output fell because the inverter was clipping at its rated power."])
    bare = run_case("1b: no causal claim at all", ev, [CLAUSE])
    made = Evidence("Q9", EvidenceType.DATA, CONSTRUCTED, "CONSTRUCTED for the NO_EXPLANATION refutation test "
                    "(not a record of this site)", raw={"constructed": True}, site_id=SITE)
    refuted = run_case("2: a cause IS supported (constructed deliberately)", ev + [made], [
        "Measured output was 6.3 % below the forecast across this window.",
        ("The shortfall in this window was caused by the inverter outage.", ["Q9"]), CLAUSE])
    out = {"window": {"site_id": SITE, "mode": MODE, "start": START, "end": END}, "constructed_evidence": CONSTRUCTED,
           "cases": [honest, bare, refuted], "llm_calls": 0}
    (ROOT / "artifacts" / "build" / "no_explanation_cases.json").write_text(json.dumps(out, indent=1, default=str),
                                                                            encoding="utf-8")
    for c in out["cases"]:
        print(f"\n== {c['case']}: NO_EXPLANATION -> {c['no_explanation_verdict']} {c['no_explanation_strength']}")
        for x in c["ledger"]:
            print(f"  {x['claim_id']} {x['type']:<15} causal={x['causal']!s:<5} {x['verdict']:<12} {x['strength']:<8} "
                  f"{x['claim'][:80]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
