"""FITTED parameters: derived from ONE dataset, stored with it, never used on another.

``artifacts/sites/<site_id>/fitted_parameters.json`` holds one entry per parameter::

    {"value": ..., "derived_from": "<dataset version / file>", "method": "...", "n_rows": int,
     "ci": [lo, hi] | null, "derived_at": "<UTC ISO time>", "kind": "FITTED"}

There is no default store and no fallback: ``FittedStore.get`` on an absent parameter raises ``MissingFitted``. A
parameter that a ladder could not establish is recorded with ``value: null`` and the rung that was reached, so
"could not derive" is a recorded fact, never a silently substituted number.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

FILE = "fitted_parameters.json"


class MissingFitted(KeyError):
    """A fitted parameter was asked for that this dataset's store does not hold. Never substituted."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _clean(v: Any) -> Any:
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if hasattr(v, "item"):                      # numpy scalar
        return _clean(v.item())
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    return v


@dataclass
class FittedStore:
    site_id: str
    dataset_version: str
    params: dict[str, dict] = field(default_factory=dict)
    # earlier model versions' parameter sets, appended on every re-ingestion of the same dataset, never edited
    history: list = field(default_factory=list)

    def put(self, name: str, value: Any, *, method: str, n_rows: int, ci: Optional[list] = None,
            derived_from: Optional[str] = None, rung: Optional[str] = None, **extra) -> Any:
        self.params[name] = _clean({"value": value, "derived_from": derived_from or self.dataset_version,
                                    "method": method, "n_rows": int(n_rows), "ci": list(ci) if ci else None,
                                    "derived_at": _now(), "kind": "FITTED", **({"rung": rung} if rung else {}),
                                    **extra})
        return value

    def has(self, name: str) -> bool:
        return name in self.params and self.params[name].get("value") is not None

    def get(self, name: str) -> Any:
        if not self.has(name):
            raise MissingFitted(f"{self.site_id}: fitted parameter {name!r} was not derived for this dataset "
                                "(no other dataset's value is ever substituted)")
        return self.params[name]["value"]

    def maybe(self, name: str) -> Any:
        return self.params.get(name, {}).get("value")

    def to_dict(self) -> dict:
        d = {"site_id": self.site_id, "dataset_version": self.dataset_version, "parameters": self.params}
        if self.history:
            d["history"] = self.history
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "FittedStore":
        return cls(d["site_id"], d["dataset_version"], dict(d.get("parameters", {})), list(d.get("history", [])))

    def save(self, site_dir: Path) -> Path:
        site_dir.mkdir(parents=True, exist_ok=True)
        p = site_dir / FILE
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return p


def load(site_id: str) -> FittedStore:
    """The store of ``site_id``. Raises ``FileNotFoundError`` when that site has none: there is no default."""
    from src.registry import site_dir
    p = site_dir(site_id) / FILE
    if not p.exists():
        raise FileNotFoundError(f"{site_id} has no {FILE}: its parameters have not been derived")
    store = FittedStore.from_dict(json.loads(p.read_text(encoding="utf-8")))
    if store.site_id != site_id:
        raise ValueError(f"{p} belongs to {store.site_id!r}, not {site_id!r}")
    return store
