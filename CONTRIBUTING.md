# Contributing

## Flow

1. Branch from `main`: `git switch -c <short-topic>`.
2. Commit small steps. Before each commit:
   - `python scripts/gate.py`: ruff and the secret scan on the files you staged.
   - The tests your change touches. Run the full suite (`python -m pytest -q`, about 20 minutes) before opening the PR.
3. Open a pull request and fill in the checklist. CI must pass:

   | check | what it runs |
   |---|---|
   | `lint` | ruff (F, E9) on the Python files you changed; the secret scan on every tracked file |
   | `bundle` | downloads the runtime bundle (models and data) and verifies its sha256 |
   | `tests` | the full suite on Windows with Python 3.12.10; a failure not documented in `tests/known_failures.json` fails it |
   | `container` | Docker build, the full stack, `/health`, `/ready`, the websocket and the nine pages |

4. Changes under `api/`, `Dockerfile`, `docker-compose*`, `.github/` and `scripts/deploy/` need the code owner's review (`.github/CODEOWNERS`).
5. Merging deploys to the shared server automatically. If the new version does not become ready, the previous one comes back by itself. See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for status, logs and rollback.

## Adding things safely

- **A package:**
  1. Install it in the reference environment (Windows, Python 3.12.10).
  2. Run `python scripts/build/gen_requirements.py`.
  3. Commit both `requirements.txt` and `requirements.lock`. Never edit them by hand.
- **An environment variable:** add the name only to `.env.example` and `deploy/*.env.example`. The server owner puts the value in `deploy/production.env`.
- **A known failing test:** list it in `tests/known_failures.json` with the reason. Never weaken the test to make it pass.

## Do not

- Edit anything on the server by hand (code, compose files, containers). The next deploy overwrites it, and nobody can review it. Change the repo and merge.
- Commit secrets: keys, tokens, passwords, `.env`, `deploy/*.env`, `deploy/caddy/auth.d/*.caddy`. If one slips in, rotate the key right away. Deleting the commit does not unpublish it.
- Commit large data or model files, or change frozen and sealed content: `artifacts/` (including `artifacts/evaluation/` and `FROZEN_MODEL_VERSIONS.json`), `data/`, `src/` pipeline logic. Models and data travel in the runtime bundle.
- Re-fit or regenerate frozen models in the Dockerfile, CI or on the server.
- Merge with a red check, or push straight to `main`.
