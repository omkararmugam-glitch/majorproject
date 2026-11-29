"""Caveats are derived, not listed. One appears when, and only when, THIS dataset's own record makes a figure
misleading without it; it is generated from that record, never written into a page.

Four triggers, each a property of the dataset (or of the deployment), never of a remembered dataset:

* domain_filter    the validity domain excludes part of the day, so an energy total over it is not a day's energy
* extrapolated     an error estimate lies outside the validity domain (per prediction: ``expected_mae_extrapolated``)
* small_n          the figure rests on a sample small enough to change its reading: state n, whatever n is
* deployment       a measured quantity depends on a condition the reader cannot see (quota tier of the LLM)

A caveat that would be identical on every possible dataset is a page-level statement for the report, not a caveat.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

from src.config import CFG

SMALL_N = 30            # CONFIG: below this many units (days, questions) the reading can change with a few of them


@dataclass(frozen=True)
class Caveat:
    figure: str          # which figure it attaches to
    text: str            # one short line
    trigger: str         # domain_filter | extrapolated | small_n | deployment
    because: str         # the dataset property that made it necessary

    def to_dict(self) -> dict:
        return asdict(self)


def energy_exclusion(domain_min_w_m2: Optional[float]) -> Optional[Caveat]:
    """Only when the domain floor is above zero: below it, hours are not counted, so the total understates the day."""
    if not domain_min_w_m2 or domain_min_w_m2 <= 0:
        return None
    return Caveat("daily energy", f"excludes hours below {domain_min_w_m2:.0f} W/m² (outside this site's validity "
                                  "domain): the true daily energy is higher", "domain_filter",
                  f"validity domain starts at {domain_min_w_m2:.4g} W/m²")


def small_sample(figure: str, n: int, unit: str) -> Optional[Caveat]:
    if n >= SMALL_N:
        return None
    return Caveat(figure, f"n = {n} {unit}", "small_n", f"{n} < {SMALL_N} {unit}")


def quota_tier(figure: str = "latency") -> Optional[Caveat]:
    if not CFG.LLM_QUOTA_CONSTRAINED:
        return None
    return Caveat(figure, f"{CFG.LLM_MODEL}, free tier", "deployment", "the LLM runs on a quota-constrained tier")


def for_site(site_id: str) -> list[Caveat]:
    """Every caveat a site's own record calls for on its dataset surfaces (Models, Data)."""
    import json
    from src.registry import site_dir
    out: list[Caveat] = []
    d = site_dir(site_id)
    fp = d / "fitted_parameters.json"
    dom = {}
    if fp.exists():
        dom = (json.loads(fp.read_text(encoding="utf-8"))["parameters"].get("validity_domain") or {}).get("value") or {}
    floor = (dom.get("irradiance") or {}).get("min")
    out.append(energy_exclusion(floor))
    for side in ("conditional_env_time.json", "conditional_env.json"):
        p = d / side
        if p.exists():
            m = json.loads(p.read_text(encoding="utf-8"))
            n = m.get("n_test_days") or (m.get("test_metrics") or {}).get("n_days")
            if n:
                out.append(small_sample("performance-model test error", int(n), "held-out days"))
            break
    return [c for c in out if c is not None]
