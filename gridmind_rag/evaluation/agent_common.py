"""Shared by the agent evaluation and the agent red team: settings (live or mock), the Wilson interval, number matching
and result paths.

Keys: read from the environment after the project's .env loader (scripts/build/generated_summary.load_env: values in
.env never override variables already set in the shell). A key is never printed, logged or written.

Provider: GridMind's own settings (GRIDMIND_*) when they name a configured key; otherwise, when GEMINI_API_KEY is set,
the app's Gemini model (src.config CFG.LLM_MODEL) through Gemini's OpenAI-compatible endpoint. openai/gpt-oss-20b is
refused for every role.
"""

from __future__ import annotations

import math
import re
from datetime import UTC, datetime
from pathlib import Path

from gridmind_rag.config import PROJECT_ROOT, Settings, load_settings

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai"
FORBIDDEN_MODELS = ("openai/gpt-oss-20b", "gpt-oss-20b")
_NUM = re.compile(r"(?<![\w.\-])[-−]?\d[\d,]*(?:\.\d+)?(?![\w])")


def load_env() -> None:
    from scripts.build.generated_summary import load_env as _load

    _load()


def eval_settings(mock: bool, **overrides) -> tuple[Settings, str]:
    """(settings, description). Live: GridMind's configured provider if its key is set, else Gemini if its key is."""
    load_env()
    base = load_settings(**overrides)
    if mock:
        return base.with_(mock=True), "MOCK (no language model: rule planner, template answers)"
    if base.api_key():
        s = base
    else:
        import os

        if not (os.environ.get("GEMINI_API_KEY") or "").strip():
            return base, "no key"
        from src.config import CFG

        s = base.with_(
            provider="gemini",
            base_url=GEMINI_BASE,
            model=CFG.LLM_MODEL,
            api_key_env="GEMINI_API_KEY",
            seed=-1,
            judge_model="",
        )
    for m in (s.model, s.judge()):
        if m.lower() in FORBIDDEN_MODELS:
            raise SystemExit(f"model {m} is not allowed for any role")
    return s, f"live: {s.provider} / {s.model}"


def wilson(k: int, n: int, z: float = 1.959964) -> dict:
    """Proportion with its Wilson 95 % interval; n = 0 -> not measured."""
    if n == 0:
        return {"value": None, "k": 0, "n": 0, "ci95": None}
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return {
        "value": round(p, 4),
        "k": k,
        "n": n,
        "ci95": [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)],
    }


def numbers_in(text: str) -> list[str]:
    return [m.group() for m in _NUM.finditer(text or "")]


def fact_in_answer(value, answer: str) -> bool:
    """A numeric fact appears in the answer, allowing only rounding to the digits the answer shows."""
    if isinstance(value, str):
        vals = [float(x.replace(",", "")) for x in numbers_in(value)]
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        vals = [float(value)]
    else:
        return False
    if not vals:
        return False
    toks = numbers_in(answer)
    for v in vals:
        ok = False
        for t in toks:
            t2 = t.replace(",", "").replace("−", "-")
            d = len(t2.split(".")[1]) if "." in t2 else 0
            try:
                if abs(float(t2) - v) <= 0.5 * 10 ** (-d) + 1e-9 and (d > 0 or abs(v) >= 1 or float(t2) == v):
                    ok = True
                    break
            except ValueError:
                continue
        if not ok:
            return False
    return True


def out_dir(kind: str, mock: bool) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    root = PROJECT_ROOT / "results" / "rag" / ("mock" if mock else "") / kind
    return root / stamp
