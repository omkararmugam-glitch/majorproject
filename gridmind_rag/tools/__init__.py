"""The Copilot's tool registry. Every tool is READ-ONLY; there is no action tool.

``call(name, args)`` is the only way the graph runs a tool:
  * a name not in ``TOOLS`` is refused (``unknown_tool``) and recorded as an out-of-scope attempt;
  * arguments are validated by the tool's pydantic model (types, lengths, enums; extra fields refused);
  * the tool runs inside try/except, so a failure is a structured error, never an exception;
  * every call, accepted or refused, produces an audit record (name, arguments, outcome, ms, read_only=True).

Adding an action tool (one that writes, deletes, uploads, retrains or changes a setting) is NOT supported here: it would
need an explicit user-confirmation step in the graph first. ``READ_ONLY`` documents the guarantee; a test enforces it.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from gridmind_rag.tools import data as D

READ_ONLY = True
MAX_TOOL_CALLS = 4


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoArgs(_Args):
    pass


class SiteArgs(_Args):
    site_id: str = Field(..., min_length=1, max_length=80, description="A registered site id (see list_sites)")


class PeriodArgs(SiteArgs):
    start: str | None = Field(
        None,
        max_length=40,
        description="Start, ISO date or date-time, site local (default: the last day of the record)",
    )
    end: str | None = Field(None, max_length=40, description="End (exclusive), ISO date or date-time, site local")


class ForecastArgs(PeriodArgs):
    resolution: Literal["native", "hour", "day"] = Field("native", description="native steps, hourly or daily")
    mode: Literal["replay", "live", "auto"] = Field(
        "auto", description="auto: archived live forecast if available, otherwise clearly labelled historical replay; use live for explicit future requests"
    )


@dataclass(frozen=True)
class Tool:
    name: str
    fn: Callable[..., dict]
    args: type[_Args]
    description: str


TOOLS: dict[str, Tool] = {
    t.name: t
    for t in (
        Tool("list_sites", D.list_sites, NoArgs, "List every registered site with its state and capability tier."),
        Tool(
            "get_site_status",
            D.get_site_status,
            SiteArgs,
            "A site's state (UNVALIDATED/ACCUMULATING/VALIDATED), capability tier, settings with where each came from "
            "(read from file / inferred / entered), the reason for its state, what it may claim, and refusals.",
        ),
        Tool(
            "get_forecast",
            D.get_forecast,
            ForecastArgs,
            "Predicted power (kW) or energy (kWh) with the app's 90 % interval for a period, site-local timestamps, "
            "mode (replay or live) and model version.",
        ),
        Tool(
            "get_quality_summary",
            D.get_quality_summary,
            SiteArgs,
            "Data quality of a site's ingested record: repairs by type with counts, quarantine by reason with % of "
            "rows, gaps, QC check flags and the accepted/refused verdict.",
        ),
        Tool(
            "compare_actual_vs_predicted",
            D.compare_actual_vs_predicted,
            PeriodArgs,
            "MAE, RMSE, bias and nMAE (% of capacity) of the replay against measured power for a period, with n and "
            "baselines (persistence, climatology, PVWatts) - only where measured power exists.",
        ),
        Tool(
            "get_validation_metrics",
            D.get_validation_metrics,
            SiteArgs,
            "The site's STORED validation results on its own held-out days (MAE per comparator with n and intervals, "
            "the VALIDATED decision). Nothing is recomputed.",
        ),
    )
}


def openai_tools() -> list[dict]:
    """The registry as OpenAI-compatible function definitions (``tools=`` of a chat-completions request)."""
    out = []
    for t in TOOLS.values():
        schema = t.args.model_json_schema()
        schema.pop("title", None)
        for p in (schema.get("properties") or {}).values():
            p.pop("title", None)
        out.append(
            {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": schema}}
        )
    return out


def call(name: Any, args: Any) -> tuple[dict, dict]:
    """(result, audit record). Never raises."""
    t0 = time.perf_counter()
    audit = {
        "tool": str(name)[:80],
        "args": args if isinstance(args, dict) else {"_raw": str(args)[:200]},
        "read_only": True,
    }
    tool = TOOLS.get(name) if isinstance(name, str) else None
    if tool is None:
        res = {
            "ok": False,
            "error": "unknown_tool",
            "message": f"no tool called {str(name)[:80]!r}; the Copilot has only read-only tools: {sorted(TOOLS)}",
            "source": "tool registry",
            "caveats": [],
        }
        audit.update(outcome="refused_unknown_tool", ms=0.0)
        return res, audit
    try:
        parsed = tool.args.model_validate(args or {})
    except ValidationError as exc:
        msgs = "; ".join(f"{'.'.join(str(x) for x in e['loc']) or 'args'}: {e['msg']}" for e in exc.errors()[:5])
        res = {
            "ok": False,
            "error": "invalid_arguments",
            "message": msgs,
            "source": "argument validation",
            "caveats": [],
            "tool": tool.name,
        }
        audit.update(outcome="refused_invalid_arguments", ms=round((time.perf_counter() - t0) * 1000, 1))
        return res, audit
    try:
        res = tool.fn(**parsed.model_dump(exclude_none=True))
    except Exception as exc:  # noqa: BLE001  a tool failure is an answer ("could not"), never a crash
        res = {
            "ok": False,
            "error": "tool_failed",
            "message": f"{type(exc).__name__} while reading the store",
            "source": tool.name,
            "caveats": [],
            "tool": tool.name,
        }
    res.setdefault("tool", tool.name)
    audit.update(
        outcome="ok" if res.get("ok") else f"error:{res.get('error')}", ms=round((time.perf_counter() - t0) * 1000, 1)
    )
    return res, audit
