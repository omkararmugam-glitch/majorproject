"""Validate the Gemini credential before any pipeline LLM call.

Usage:
    python scripts/check_llm.py [--model MODEL]

1. Confirms GEMINI_API_KEY (or GOOGLE_API_KEY) is set; reports only its length and first four
   characters, never the value.
2. Lists the models the key can actually access (live API call). The key is NOT validated by its
   prefix — AI Studio key formats vary — the live listing is the check: success means the key works;
   failure prints the exact API error.
3. Reports which models support generateContent.
4. Makes one minimal test call (temperature 0) and prints the response and token counts. The model
   is ``--model``, else CFG.LLM_MODEL if listed, else the first listed model supporting generateContent.

Exit code 0 only if the listing and the test call both succeed. Nothing is cached or logged.
"""
from __future__ import annotations

import argparse
import os
import sys

import _bootstrap  # noqa: F401

from src.config import CFG


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="model for the test call (default: CFG.LLM_MODEL if available)")
    a = ap.parse_args()

    # 1. key present (never print it)
    var = "GEMINI_API_KEY" if os.environ.get("GEMINI_API_KEY") else ("GOOGLE_API_KEY" if os.environ.get("GOOGLE_API_KEY") else None)
    if var is None:
        print("[FAIL] GEMINI_API_KEY is not set in this process's environment (GOOGLE_API_KEY neither).")
        print("       Set it (Windows: setx GEMINI_API_KEY \"...\") and start a NEW terminal / VS Code session.")
        return 1
    key = os.environ[var]
    print(f"[OK]   {var} is set: length {len(key)}, starts with {key[:4]!r}")
    if key != key.strip():
        print(f"[INFO] stripped leading/trailing whitespace from the key ({len(key) - len(key.strip())} characters)")
    key = key.strip()

    from google import genai
    client = genai.Client(api_key=key)

    # 2. live model listing: the only reliable validity check
    try:
        models = list(client.models.list())
    except Exception as exc:
        print("[FAIL] model listing failed — the key does not work for the Gemini API. Exact error:")
        print(f"       {type(exc).__name__}: {exc}")
        return 2
    print(f"[OK]   key accepted: {len(models)} models listed")

    # 3. generateContent support
    def actions(m) -> list[str]:
        return list(getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or [])

    gen = [m for m in models if "generateContent" in actions(m)]
    print(f"\nModels supporting generateContent ({len(gen)}):")
    for m in gen:
        name = m.name.removeprefix("models/")
        lim = f"in {getattr(m, 'input_token_limit', '?')} / out {getattr(m, 'output_token_limit', '?')} tokens"
        print(f"  - {name:45s} {lim}  {getattr(m, 'display_name', '') or ''}")
    others = [m.name.removeprefix("models/") for m in models if m not in gen]
    if others:
        print(f"Other models (no generateContent): {', '.join(others[:15])}{' …' if len(others) > 15 else ''}")
    if not gen:
        print("[FAIL] the key lists models but none supports generateContent")
        return 3

    # 4. one minimal test call
    names = [m.name.removeprefix("models/") for m in gen]
    model = a.model or (CFG.LLM_MODEL if CFG.LLM_MODEL in names else names[0])
    if a.model is None and CFG.LLM_MODEL not in names:
        print(f"\n[WARN] configured CFG.LLM_MODEL={CFG.LLM_MODEL!r} is NOT available to this key; testing {model!r}")
    import time

    from google.genai import types
    cfg = types.GenerateContentConfig(            # the PIPELINE's generation settings
        temperature=0.0, seed=CFG.RANDOM_SEED, max_output_tokens=64,
        thinking_config=types.ThinkingConfig(thinking_budget=CFG.LLM_THINKING_BUDGET))
    from src.llm_budget import BudgetExceeded, preflight, record_attempt
    try:
        print(f"\n[OK]   budget: {preflight(1 + CFG.LLM_RETRIES, what='check_llm test call', model=model)}")
    except BudgetExceeded as exc:
        print(f"\n[FAIL] {exc}")
        return 6
    resp = None
    for attempt in range(CFG.LLM_RETRIES + 1):
        record_attempt(model)
        try:
            resp = client.models.generate_content(model=model, contents="Reply with exactly the word: ready", config=cfg)
            break
        except Exception as exc:
            transient = any(s in str(exc) for s in ("429", "503", "500", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))
            print(f"\n[{'RETRY' if transient and attempt < CFG.LLM_RETRIES else 'FAIL'}] test call to {model!r} "
                  f"failed. Exact error:\n       {type(exc).__name__}: {exc}")
            if not (transient and attempt < CFG.LLM_RETRIES):
                return 4
            time.sleep(CFG.LLM_RETRY_BACKOFF_S * (attempt + 1))
    um = resp.usage_metadata
    if not (resp.text or "").strip():
        print(f"\n[FAIL] test call to {model!r} returned an EMPTY response (thinking tokens "
              f"{getattr(um, 'thoughts_token_count', None)}, output tokens {getattr(um, 'candidates_token_count', None)})")
        return 5
    print(f"\n[OK]   test call to {model!r} (thinking_budget={CFG.LLM_THINKING_BUDGET}, as in the pipeline)")
    print(f"       response: {(resp.text or '').strip()!r}")
    print(f"       tokens: prompt {getattr(um, 'prompt_token_count', None)}, output {getattr(um, 'candidates_token_count', None)}, "
          f"thinking {getattr(um, 'thoughts_token_count', None)}, total {getattr(um, 'total_token_count', None)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
