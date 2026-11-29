"""ActiveContext: the one object that binds every node of both graphs (ingestion and question answering) to ONE site.

There is no default dataset. A tool that reads a site's data, model, calibration or parameters takes an
``ActiveContext``; called without one it raises ``NoActiveContext``. Every artifact path derives from ``site_id``
(``artifacts/sites/<site_id>/...``); every evidence item carries ``site_id``; every cache key includes
``cache_key()`` = (site_id, model_version, corpus_version, artifact_mtime), so a correctly keyed cache is never stale.

The corpus does NOT change per site: ``corpus_version`` is the shared knowledge base's index version, the same for every
site. What is site-scoped is what claims can be verified against (DATA: this site's record and decision trace; MODEL:
this site's model and calibration).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Optional


class NoActiveContext(RuntimeError):
    """A site-scoped tool was called without an ActiveContext. There is no default site to fall back to."""


@dataclass(frozen=True)
class ActiveContext:
    site_id: str
    dataset_version: str
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    fitted_parameters: dict = field(default_factory=dict, hash=False, compare=False)
    validity_domain: dict = field(default_factory=dict, hash=False, compare=False)
    calibration_id: Optional[str] = None
    cleaning_rule_version: Optional[str] = None
    corpus_version: Optional[str] = None
    capability_rungs: dict = field(default_factory=dict, hash=False, compare=False)
    degradations: tuple = ()
    decision_trace_id: Optional[str] = None

    def site_dir(self) -> Path:
        from src.registry import site_dir
        return site_dir(self.site_id)

    def artifact(self, name: str) -> Path:
        return self.site_dir() / name

    def artifact_mtime(self) -> float:
        d = self.site_dir()
        if not d.exists():
            return 0.0
        return max((p.stat().st_mtime for p in d.rglob("*") if p.is_file()), default=0.0)

    def cache_key(self) -> tuple:
        return (self.site_id, self.model_version, self.corpus_version, self.artifact_mtime())

    def with_(self, **kw) -> "ActiveContext":
        return replace(self, **kw)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["degradations"] = list(self.degradations)
        return d


def require(ctx: Optional[ActiveContext], where: str) -> ActiveContext:
    if not isinstance(ctx, ActiveContext):
        raise NoActiveContext(f"{where} needs an ActiveContext naming the site; there is no default site")
    return ctx


def corpus_version() -> Optional[str]:
    """The shared knowledge base's index version (identical for every site)."""
    from src.config import CFG
    p = CFG.KB_INDEX_META
    if not p.exists():
        return None
    meta = json.loads(p.read_text(encoding="utf-8"))
    return str(meta.get("built_at") or meta.get("version") or meta.get("n_chunks") or p.stat().st_mtime)


def for_site(site_id: str) -> ActiveContext:
    """Build the context of a registered site from ITS artifacts only. Missing pieces stay None, never borrowed."""
    from src.registry import site_dir, site_metadata
    if not site_id:
        raise NoActiveContext("for_site needs a site_id")
    d = site_dir(site_id)
    meta = site_metadata(site_id) if (d / "site.json").exists() else {}
    fitted, rungs, trace_id, rule = {}, {}, None, None
    fp = d / "fitted_parameters.json"
    if fp.exists():
        fitted = json.loads(fp.read_text(encoding="utf-8")).get("parameters", {})
        lim = fitted.get("cleaning_limits", {}).get("value") or {}
        rule = lim.get("rule_version")
    tp = d / "decision_trace.json"
    if tp.exists():
        tr = json.loads(tp.read_text(encoding="utf-8"))
        rungs = {r["ladder"]: r["rung"] for r in tr.get("ladders", [])}
        trace_id = tr.get("trace_id")
        rule = rule or tr.get("cleaning_rule_version")
    model_name, model_version, cal = None, None, None
    side = d / "conditional_env_time.json"
    if side.exists():
        sc = json.loads(side.read_text(encoding="utf-8"))
        model_name = sc.get("model_name") or "conditional_env_time"
        model_version = str(sc.get("model_version") or "")
        cal = f"{site_id}:conditional_env_time:{side.stat().st_mtime:.0f}"
    dom = meta.get("validity_domain") or (fitted.get("validity_domain", {}) or {}).get("value") or {}
    return ActiveContext(site_id=site_id, dataset_version=str(meta.get("source_file") or meta.get("name") or site_id),
                         model_name=model_name, model_version=model_version, fitted_parameters=fitted,
                         validity_domain=dom, calibration_id=cal, cleaning_rule_version=rule,
                         corpus_version=corpus_version(), capability_rungs=rungs,
                         degradations=tuple(meta.get("degradations", ())), decision_trace_id=trace_id)


def describe(ctx: ActiveContext) -> dict[str, Any]:
    """The self-description block's data: what was detected, derived, reached, absent, and of which number kind."""
    return {"site_id": ctx.site_id, "dataset_version": ctx.dataset_version, "rungs": dict(ctx.capability_rungs),
            "degradations": list(ctx.degradations), "cleaning_rule_version": ctx.cleaning_rule_version,
            "fitted": {k: {"value": v.get("value"), "method": v.get("method"), "ci": v.get("ci")}
                       for k, v in ctx.fitted_parameters.items()}}
