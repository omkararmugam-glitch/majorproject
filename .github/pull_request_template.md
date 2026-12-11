## What changes

<!-- One or two sentences. Link the issue if there is one. -->

## Checklist

- [ ] The full test suite passes locally (`python -m pytest -q`), or every failure is listed in `tests/known_failures.json` with its reason
- [ ] `python scripts/gate.py` passes on my staged files (ruff + secret scan)
- [ ] No secrets: no keys, tokens, passwords or `.env` files; new settings are added to `.env.example` as names only
- [ ] No frozen or sealed content changed: `artifacts/` (incl. `artifacts/evaluation/`, `FROZEN_MODEL_VERSIONS.json`), `src/` pipeline logic, `data/`
- [ ] No large data or model files committed (they travel in the runtime bundle, see docs/DEPLOYMENT.md)
- [ ] New or upgraded package: `requirements.txt` and `requirements.lock` regenerated with `python scripts/build/gen_requirements.py`, not edited by hand
- [ ] New environment variable: added to `.env.example` and `deploy/*.env.example` (names only) and documented
