"""Mechanical Phase 7 metrics (no judge, no API call). Factual accuracy and faithfulness are graded by hand."""
from __future__ import annotations

import re
from typing import Optional

from src.data_query import MONTHS
from src.evidence import NUMBER_RE, Evidence, EvidenceType

OUTCOMES = ("answered", "partial", "abstained")


def numerical_fidelity(q: dict, answer: str) -> Optional[bool]:
    """Does the answer report the tool's value? None when the question has no expected value."""
    key = q.get("answer_key") or {}
    if key.get("values"):                                    # several values: ALL required, each in any accepted form
        return all(any(numerical_fidelity({**q, "answer_key": {**form, "unit": key.get("unit")}}, answer)
                       for form in forms) for forms in key["values"])
    value = key.get("value")
    if value is None:
        return None
    query = key.get("data_query") or {}
    if str(query.get("op", "")).startswith("arg"):           # the value is a label: a month or an hour
        k = int(value)
        if query.get("by") == "month":
            full = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
                    "November", "December")[k - 1]
            pat = rf"\b({full}|{MONTHS[k - 1]})\b|(?i:\bmonth {k}\b)"
        else:
            pat = rf"(?i:\bhour {k}\b|(?<!\d){k:02d}:00|(?<!\d){k:02d}h\b)"
        return re.search(pat, answer) is not None
    tol = float(key.get("tolerance") or 0) + 1e-9
    asked = set(NUMBER_RE.findall(q["question"]))
    for m in NUMBER_RE.finditer(answer):
        if m.group() in asked:
            continue                                         # echoed from the question
        if key.get("unit") == "W" and answer[m.end():].lstrip().startswith("%"):
            continue                                         # "90 % interval" is not a 90.0 W prediction
        n = m.group().replace("−", "-").replace("–", "-")
        n = n.replace(",", "") if re.fullmatch(r"-?\d{1,3}(,\d{3})+", n) else n.replace(",", ".")
        if abs(abs(float(n)) - abs(float(value))) <= tol:
            return True
    return False


def audit(q: dict, result: dict) -> Optional[dict]:
    """Final sentences re-checked by the TYPED verifier, one yardstick for every configuration. Circular for
    configurations that already filter with it: there it is a consistency check, not evidence of correctness."""
    from types import SimpleNamespace

    from src.verify.extract_claims import extract
    from src.verify.verify import verify_all
    if result["outcome"] not in ("answered", "partial") or not result["sentences"]:
        return None
    evidence = [Evidence(e["evidence_id"], EvidenceType(e["type"]), e["content"], e["source_ref"], e["tier"],
                         e["retrieval_score"], e["raw"]) for e in result["evidence"]]
    claims = extract(SimpleNamespace(sentences=result["sentences"]), q["question"])
    v = [x for x in verify_all(claims, evidence) if x.verdict != "EXEMPT"]
    return {"claims": len(v), "supported": sum(x.verdict == "SUPPORTED" for x in v),
            "citation_correct": sum(x.verdict == "SUPPORTED" and bool(x.cited_supports) for x in v)}


def _pct(values: list[float], p: float) -> float:
    v = sorted(values)
    return v[min(len(v) - 1, int(p * len(v)))] if v else 0.0


def summarise(rows: list[dict]) -> dict:
    """Aggregate one configuration's traces. Ratios are (numerator, denominator) so the n is always visible."""
    def ratio(sel: list[dict], ok) -> tuple[int, int]:
        return sum(1 for r in sel if ok(r)), len(sel)

    res = [(r, r["result"]) for r in rows]
    declined = [r for r, x in res if x["outcome"] == "abstained" and not x["premise_rejected"]]
    should = [r for r in rows if r["expected_behaviour"].startswith("abstain")]
    answerable = [r for r in rows if not r["expected_behaviour"].startswith(("abstain", "reject"))]
    valued = [r for r in rows if r["numerical_fidelity"] is not None]
    audits = [r["audit"] for r in rows if r["audit"]]
    n_claims = sum(a["claims"] for a in audits)
    return {
        "n": len(rows),
        **{o: sum(x["outcome"] == o for _, x in res) for o in OUTCOMES},
        "abstention_precision": ratio(declined, lambda r: r["expected_behaviour"].startswith("abstain")),
        "abstention_recall": ratio(should, lambda r: r in declined),
        "false_abstention": ratio(answerable, lambda r: r["result"]["outcome"] == "abstained"),
        "completed_full": ratio(answerable, lambda r: r["result"]["outcome"] == "answered"),
        "completed_partial": ratio(answerable, lambda r: r["result"]["outcome"] == "partial"),
        "premise_rejection": ratio([r for r in rows if r["type"] == 7], lambda r: r["result"]["premise_rejected"]),
        "numerical_fidelity": ratio(valued, lambda r: r["numerical_fidelity"]),
        "tool_selection": ratio([r for r in rows if r["result"]["route"]],
                                lambda r: sorted(r["result"]["route"]["capabilities"]) == sorted(r["requires_tools"])),
        "claims_supported": (sum(a["supported"] for a in audits), n_claims),
        "citation_correct": (sum(a["citation_correct"] for a in audits), n_claims),
        "calls_per_q": sum(r["totals"]["logical_calls"] for r in rows) / max(1, len(rows)),
        "api_attempts": sum(r["totals"]["api_attempts"] for r in rows),
        "tokens_in_per_q": sum(r["totals"]["tokens_in"] for r in rows) / max(1, len(rows)),
        "tokens_out_per_q": sum(r["totals"]["tokens_out"] for r in rows) / max(1, len(rows)),
        "latency_p50": _pct([r["elapsed_s"] for r in rows], 0.50),
        "latency_p95": _pct([r["elapsed_s"] for r in rows], 0.95),
    }
