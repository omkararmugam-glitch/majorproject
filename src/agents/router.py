"""ROUTER — one LLM call with a constrained output schema (temperature 0, cached).

The schema admits only VALID capability combinations (an enum, not free text), a rationale, and the
arguments each capability needs:

    route        RAG | PREDICTION | PREDICTION+RAG | DATA_QUERY+RAG | NONE
    prediction   mode (conditional | forecast | historical) and its inputs, copied from the question
    data_query   one of the bounded operations of src.data_query, with whitelisted columns

The LLM chooses WHICH tool and READS the arguments off the question; it never produces a number that
reaches the user. Every argument is then GROUNDED deterministically (``ground``): a numeric argument must
equal a number written in the question, a timestamp must match a date and time written in the question,
a month must be named or numbered in it. An ungrounded argument is a structured tool failure (no
evidence, tool_success = 0), never a silent guess. Columns and operations are whitelisted by the schema
enums and again by ``src.data_query.run``.

``requires_tools`` in the benchmark is the ground truth for tool-selection accuracy.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Optional

from src.data_query import COLUMNS, MONTHS, OPS
from src.evidence import NUMBER_RE
from src.llm import LLMResult, generate

# The valid capability combinations (spec 6.2 expected routing). DATA_QUERY without RAG is NOT offered: on the
# dev split (first Phase 6 run, 2026-11-22) the router chose it for 6/10 dataset questions although the prompt
# asked for DATA_QUERY+RAG; the spec pairs a statistic with retrieved context, so the enum now enforces it.
ROUTES = {"RAG": ("RAG",), "PREDICTION": ("PREDICTION",), "PREDICTION+RAG": ("PREDICTION", "RAG"),
          "DATA_QUERY+RAG": ("DATA_QUERY", "RAG"), "NONE": ()}

SYSTEM = """You are the router of a decision-support system about solar photovoltaic (PV) power. You do NOT answer the question. You choose which capabilities are needed and extract their arguments.

CAPABILITIES
- RAG: retrieve passages from a curated library of PV reports, handbooks and studies (physics, degradation, soiling, measurement, forecasting practice, costs, policy). Use it for facts, definitions, mechanisms, explanations and recommendations, and whenever the question asks WHY or to EXPLAIN.
- PREDICTION: the trained power model of one 205 W module measured in 2010. Modes:
    conditional: power for given irradiance (W/m²), module temperature (°C), air temperature (°C), wind speed (m/s), optionally at a timestamp.
    forecast: power a number of minutes ahead of an origin time in the 2010 data (horizon 10, 30 or 60 minutes).
    historical: the model's reconstruction for a timestamp in the 2010 data (compared with what was measured).
- DATA_QUERY: one bounded statistic computed on the measured 2010 dataset (columns: power, irradiance, module_temp, ambient_temp, wind_speed). Operations:
    correlation(x, y) | argmax_group_mean(value, by=month|hour) | argmin_group_mean(value, by) | group_means(value, by)
    | mean_in_band(value, band_col, lo, hi) | mean_in_month(value, month 1-12) | mean_difference(a, b, irradiance_above)
    | flag_count(flag: a cleaning flag name such as null_target, ratio_high, ratio_low, temp_inversion_midday)
    | distinct_days_where(where="power is null") | max_with_time(value) | summary(value)
    rows: "trainable" (unflagged, default) or "all".
- NONE: the question has nothing to do with energy (e.g. cooking, sport, geography). Never use NONE for an energy question, even one about wind, storage, nuclear, electric vehicles or policy: route those to RAG and let retrieval decide whether the library covers them.

ROUTES (choose exactly one): RAG, PREDICTION, PREDICTION+RAG, DATA_QUERY+RAG, NONE.
- A question asking for a predicted/forecast/reconstructed number uses PREDICTION; use PREDICTION+RAG if it also asks to explain, compare or judge it.
- A question about statistics OF THE MEASURED 2010 DATA uses DATA_QUERY+RAG (the passages put the statistic in context).
- Every other energy question uses RAG, including questions the library may not cover and questions resting on a doubtful premise.

ARGUMENTS
Copy every argument value EXACTLY as written in the question. Never estimate, convert or fill in a value the question does not state; leave it out instead. Timestamps as "YYYY-MM-DD HH:MM". Only fill the argument block of the capability you route to.
In conditional mode, copy EVERY input the question states — irradiance, module temperature, air temperature and wind speed — also when it gives a date and time; the timestamp is an extra argument, not a replacement for the inputs."""

_NUM = {"type": "number"}
_COL = {"type": "string", "enum": list(COLUMNS)}
SCHEMA = {
    "type": "object",
    "properties": {
        "route": {"type": "string", "enum": list(ROUTES)},
        "rationale": {"type": "string"},
        "prediction": {"type": "object", "properties": {
            "mode": {"type": "string", "enum": ["conditional", "forecast", "historical"]},
            "irradiance": _NUM, "module_temp": _NUM, "air_temp": _NUM, "wind_speed": _NUM,
            "timestamp": {"type": "string"}, "origin": {"type": "string"}, "horizon_minutes": {"type": "integer"}}},
        "data_query": {"type": "object", "properties": {
            "op": {"type": "string", "enum": list(OPS)}, "x": _COL, "y": _COL, "value": _COL,
            "by": {"type": "string", "enum": ["month", "hour"]}, "band_col": _COL, "lo": _NUM, "hi": _NUM,
            "month": {"type": "integer"}, "a": _COL, "b": _COL, "irradiance_above": _NUM,
            "flag": {"type": "string"}, "where": {"type": "string"},
            "rows": {"type": "string", "enum": ["trainable", "all"]}}},
    },
    "required": ["route", "rationale"],
}


@dataclass
class Routing:
    route: str = "NONE"
    capabilities: tuple = ()
    rationale: str = ""
    tool_call: Optional[dict] = None          # src.answer.run_tool spec, grounded
    data_query: Optional[dict] = None         # src.data_query.run spec, grounded
    grounding_errors: list[str] = field(default_factory=list)
    raw: dict = field(default_factory=dict)
    llm: Optional[dict] = None
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- grounding
def _question_numbers(q: str) -> list[float]:
    out = []
    for n in NUMBER_RE.findall(q):
        try:
            out.append(float(n.replace("−", "-").replace("–", "-").replace(",", ".")))
        except ValueError:
            pass
    return out


def number_in_question(v, q: str) -> bool:
    return any(abs(abs(float(v)) - abs(x)) < 1e-9 for x in _question_numbers(q))


def timestamp_in_question(ts: str, q: str) -> bool:
    """The parsed timestamp's date AND time must both be written in the question (any common format).

    A relative timestamp ("tomorrow 12:00") is grounded only if the relative word AND the time are written in the
    question; the date is then resolved by src.targets.resolve_target in the site's timezone, never by the LLM."""
    rel = re.match(r"\s*(tomorrow|today)\s+(\d{1,2}:\d{2})\s*$", ts.strip().lower())
    if rel:
        ql = q.lower()
        return rel.group(1) in ql and re.search(rf"(?<!\d){re.escape(rel.group(2))}(?!\d)", ql) is not None
    try:
        t = datetime.strptime(ts.strip()[:16], "%Y-%m-%d %H:%M")
    except ValueError:
        return False
    ql = q.lower()
    month = t.strftime("%B").lower()
    dates = {t.strftime("%Y-%m-%d"), f"{t.day} {month}", f"{month} {t.day}", f"{t.day:02d} {month}",
             t.strftime("%d/%m/%Y"), t.strftime("%m/%d/%Y")}
    times = {t.strftime("%H:%M"), f"{t.hour}:{t.minute:02d}"}
    return any(d in ql for d in dates) and any(re.search(rf"(?<!\d){re.escape(tm)}(?!\d)", ql) for tm in times)


def month_in_question(m: int, q: str) -> bool:
    if not 1 <= int(m) <= 12:
        return False
    name = datetime(2010, int(m), 1).strftime("%B").lower()
    return name in q.lower() or MONTHS[int(m) - 1].lower() + " " in q.lower() or number_in_question(m, q)


def ground(raw: dict, question: str) -> tuple[Optional[dict], Optional[dict], list[str]]:
    """Router arguments -> (tool_call, data_query, errors). Only arguments written in the question survive."""
    route = raw.get("route", "NONE")
    caps = ROUTES.get(route, ())
    errs: list[str] = []
    tool_call = data_query = None
    if "PREDICTION" in caps:
        p = raw.get("prediction") or {}
        mode = p.get("mode")
        if mode == "conditional":
            args = {}
            for src_key, dst in (("irradiance", "gt"), ("module_temp", "temp_mid_avg"), ("air_temp", "tamb"),
                                 ("wind_speed", "ws")):
                if p.get(src_key) is None:
                    continue
                if number_in_question(p[src_key], question):
                    args[dst] = p[src_key]
                else:
                    errs.append(f"{src_key}={p[src_key]} is not written in the question")
            if p.get("timestamp"):
                if timestamp_in_question(p["timestamp"], question):
                    args["timestamp"] = p["timestamp"].strip()[:16]
                else:
                    errs.append(f"timestamp={p['timestamp']!r} is not written in the question")
            if "gt" not in args:
                errs.append("conditional prediction without a grounded irradiance")
            tool_call = {"tool": "predict_conditional", "args": args}
        elif mode == "forecast":
            o, h = p.get("origin") or p.get("timestamp"), p.get("horizon_minutes")
            if not (o and timestamp_in_question(o, question)):
                errs.append(f"forecast origin={o!r} is not written in the question")
            if h is None or not number_in_question(h, question):
                errs.append(f"horizon_minutes={h} is not written in the question")
            tool_call = {"tool": "predict_forecast", "args": {"origin": (o or "").strip()[:16], "horizon": h}}
        elif mode == "historical":
            ts = p.get("timestamp") or p.get("origin")
            if not (ts and timestamp_in_question(ts, question)):
                errs.append(f"timestamp={ts!r} is not written in the question")
            tool_call = {"tool": "predict_historical", "args": {"timestamp": (ts or "").strip()[:16]}}
        else:
            errs.append(f"prediction mode missing or invalid: {mode!r}")
    n_pred = len(errs)
    if "DATA_QUERY" in caps:
        d = {k: v for k, v in (raw.get("data_query") or {}).items() if v not in (None, "")}
        for k in ("lo", "hi", "irradiance_above"):
            if k in d and not number_in_question(d[k], question):
                errs.append(f"{k}={d[k]} is not written in the question")
        if "month" in d and not month_in_question(d["month"], question):
            errs.append(f"month={d['month']} is not named in the question")
        if not d.get("op"):
            errs.append("data_query without an operation")
        data_query = d
    errs = [f"prediction: {e}" for e in errs[:n_pred]] + [f"data_query: {e}" for e in errs[n_pred:]]
    return tool_call, data_query, errs


# --------------------------------------------------------------------------- the call
def route(question: str) -> Routing:
    res: LLMResult = generate(f"QUESTION:\n{question}\n\nReturn JSON only.", system=SYSTEM, schema=SCHEMA,
                              purpose="router", max_output_tokens=512)
    llm = {"cached": res.cached, "tokens_in": res.tokens_in, "tokens_out": res.tokens_out}
    if not res.ok or not isinstance(res.data, dict):
        return Routing(error=res.error or "no JSON returned", llm=llm)
    raw = res.data
    r = raw.get("route") if raw.get("route") in ROUTES else "NONE"
    tool_call, data_query, errs = ground({**raw, "route": r}, question)
    return Routing(route=r, capabilities=ROUTES[r], rationale=str(raw.get("rationale", "")), tool_call=tool_call,
                   data_query=data_query, grounding_errors=errs, raw=raw, llm=llm)
