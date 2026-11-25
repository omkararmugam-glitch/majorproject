"""Interval-grounded numerical verification (prediction v2, branch only; pre-registration section 8).

Built ALONGSIDE ``src.verify.verify``; both stay runnable. Only WORLD claims (numbers about the physical quantity,
"the module will produce 170 W") are verified against the conformal interval. RESTATEMENTS of the model's output
("the model predicts 162.0 W") keep the existing exact-match path, so "quoted, never computed" still holds.
Non-model claims (documents, dataset statistics) never route here.

Verdicts at level 1 - alpha (recorded in every verdict):
  A7_NO_VALID_INTERVAL  ESS < (1 - alpha)/alpha, or the interval in force is infinite (deviation D1)
  VERIFIED              the claimed value lies inside the interval in force
  REFUTED               it lies outside
The interval is the model's own, never widened.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Optional

from src.config import CFG
from src.conformal_context import ess_threshold
from src.evidence import Evidence, EvidenceType
from src.verify.extract_claims import Claim

VERIFIED, REFUTED, A7 = "VERIFIED", "REFUTED", "A7_NO_VALID_INTERVAL"
# a claim citing MODEL evidence that names the model or its act is a restatement of the model's output
RESTATEMENT = re.compile(r"\b(model|predict\w*|estimat\w*|forecast\w*)\b", re.IGNORECASE)


@dataclass
class IntervalInfo:
    """What the verifier needs about one prediction: the point, the half-width in force and its provenance."""
    point: float
    half_width: float                       # may be math.inf (no finite interval at this level)
    level: float = 1 - CFG.CONFORMAL_ALPHA
    scheme: str = "split"                   # "split" (Mondrian by Gt) | "knn:<k>" | "rbf:<h>"
    ess: Optional[float] = None             # None = context unavailable (no timestamp)
    alpha: float = CFG.CONFORMAL_ALPHA


@dataclass
class IntervalVerdict:
    claim_id: str
    claim: str
    route: str                              # "world" | "restatement"
    verdict: str                            # VERIFIED | REFUTED | A7 | (restatement: the existing verdict)
    value: Optional[float] = None
    interval: Optional[tuple] = None
    level: Optional[float] = None
    scheme: Optional[str] = None
    ess: Optional[float] = None
    ess_threshold: Optional[float] = None
    a7_condition: Optional[str] = None      # ess_below_threshold | calibration_mass_below_threshold
    detail: str = ""
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def route(c: Claim, evidence: list[Evidence]) -> Optional[str]:
    """'world' | 'restatement' for a numerical claim citing MODEL evidence; None = not this verifier's claim."""
    cited = {e.evidence_id for e in evidence if e.evidence_id in c.cited}
    if c.type != "NUMERICAL" or not any(e.type is EvidenceType.MODEL for e in evidence if e.evidence_id in cited):
        return None
    return "restatement" if RESTATEMENT.search(c.text) else "world"


def _value(c: Claim) -> Optional[float]:
    for n in c.numbers:
        try:
            return float(n.replace("−", "-").replace("–", "-").replace(",", ""))
        except ValueError:
            continue
    return None


def verify_world(c: Claim, info: IntervalInfo) -> IntervalVerdict:
    v = _value(c)
    thr = ess_threshold(info.alpha)
    base = dict(claim_id=c.claim_id, claim=c.text, route="world", value=v, level=info.level, scheme=info.scheme,
                ess=info.ess, ess_threshold=thr)
    if v is None:
        return IntervalVerdict(**base, verdict=REFUTED, detail="no number to compare")
    if info.ess is not None and info.ess < thr:
        return IntervalVerdict(**base, verdict=A7, a7_condition="ess_below_threshold",
                               detail=f"ESS {info.ess:.1f} < {thr:g}: too few comparable calibration residuals")
    if not math.isfinite(info.half_width):
        return IntervalVerdict(**base, verdict=A7, a7_condition="calibration_mass_below_threshold",
                               detail="the weighted calibration mass cannot reach the stated level: no finite interval")
    lo, hi = info.point - info.half_width, info.point + info.half_width
    inside = lo <= v <= hi
    return IntervalVerdict(**base, verdict=VERIFIED if inside else REFUTED, interval=(lo, hi),
                           detail=f"{v:g} {'inside' if inside else 'outside'} the {info.level:.0%} interval "
                                  f"[{lo:.1f}, {hi:.1f}] ({info.scheme})"
                                  + ("" if info.ess is not None else "; context unavailable: split interval, A7 not evaluated"))


def info_from(evidence: Evidence) -> Optional[IntervalInfo]:
    """The IntervalInfo carried by MODEL evidence (``raw["_interval"]``, src.interval_runtime), or None."""
    iv = (evidence.raw or {}).get("_interval")
    if not iv:
        return None
    return IntervalInfo(point=iv["point"], half_width=iv["half_width"] if iv.get("finite", True) else math.inf,
                        level=iv["level"], scheme=iv["scheme"], ess=iv.get("ess"))


def verify_interval_all(claims: list[Claim], evidence: list[Evidence]) -> list:
    """The ``interval`` verifier for the agent: Verdict objects, so the graph's pass/retry logic is unchanged.
    VERIFIED -> SUPPORTED (method interval_conformal); REFUTED -> UNSUPPORTED; A7 -> UNSUPPORTED with method
    ``interval_a7`` (the decision node turns that into an A7 abstention). Full verdict in ``Verdict.nli``."""
    from src.verify.verify import SUPPORTED, UNSUPPORTED, Verdict, verify_claim
    out = []
    for c in claims:
        ev = next((e for e in evidence if e.evidence_id in c.cited and e.type is EvidenceType.MODEL), None)
        info = info_from(ev) if ev is not None else None
        if info is None or route(c, evidence) != "world":
            out.append(verify_claim(c, evidence))
            continue
        v = verify_world(c, info)
        method = {VERIFIED: "interval_conformal", REFUTED: "interval_conformal", A7: "interval_a7"}[v.verdict]
        out.append(Verdict(c.claim_id, c.text, c.type, SUPPORTED if v.verdict == VERIFIED else UNSUPPORTED,
                           ev.evidence_id, 1.0 if v.verdict == VERIFIED else 0.0, method, True, "", v.detail,
                           {k: (list(x) if isinstance(x, tuple) else x) for k, x in v.to_dict().items()}))
    return out


def verify_claim_interval(c: Claim, evidence: list[Evidence], info: Optional[IntervalInfo]) -> IntervalVerdict:
    """Route a claim: world claims to the interval, restatements (and everything else) to the existing verifier."""
    r = route(c, evidence)
    if r == "world" and info is not None:
        return verify_world(c, info)
    from src.verify.verify import verify_claim
    old = verify_claim(c, evidence)
    return IntervalVerdict(claim_id=c.claim_id, claim=c.text, route=r or "not_model", verdict=old.verdict,
                           detail=f"existing verifier ({old.method}): {old.detail}")
