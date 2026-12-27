# Deployment

One shared server runs the whole project behind one address. Every merge to `main` (or `master`) is built,
tested and deployed automatically. If a deploy breaks, the previous version is put back automatically.

```
browser ──► proxy (Caddy, :80/:443) ──► /api/*, /docs  ──► api  (FastAPI, uvicorn :8000)
                                     └► everything else ──► app  (Streamlit :8501, websocket /_stcore/stream)
                                                              │  SOLAR_API_URL=http://api:8000
volumes: artifacts (read-only) · site_artifacts · forecast_archive · app_data · db · cache · caddy_data
```

- **One image** (`Dockerfile`) serves both `api` and `app`; only the command differs.
  - It holds code only, plus a `BUILD_INFO.json` that records the Python version, key library versions and the git commit. `/ready` reports the same record, and the image labels carry it too.
  - It holds no models, data, keys or tests. The `.dockerignore` file is an allowlist, so anything not listed stays out.
- **Models and data** live in named volumes, seeded once from the *runtime bundle* (see [Runtime bundle](#runtime-bundle)).
  - Frozen models are never rebuilt or re-fitted.
  - `/ready` checks every frozen model's SHA-256 against `artifacts/sites/FROZEN_MODEL_VERSIONS.json`, and reports **not ready** if any model is missing or changed.
  - Both services see `artifacts/` read-only. Only the site registry (`site_artifacts`) and the forecast archive are writable.
- **Database: SQLite on the `db` volume, not Postgres.** The reasons:
  - Each store has a single writer path: the activity log and the RAG audit log.
  - Writes are infrequent: about one row per page action or question.
  - There is a single host.
  - The code already sets a 5-second busy timeout on SQLite's file lock.
  - Moving the activity store to Postgres would mean rewriting it.
  - The RAG audit log alone can move to Postgres through `GRIDMIND_AUDIT_DB_URL`.
- **Uploads have no volume of their own.** The app keeps an uploaded file in memory only. Once accepted, the upload becomes a site under `site_artifacts`, which is a volume and is backed up with the site registry.

## Local run

You need Docker Desktop (or Docker Engine with Compose v2.24 or later).

```bash
# first time only: get the runtime bundle (release asset) and unpack it into the volumes
gh release download "$RUNTIME_BUNDLE_TAG" --pattern runtime-bundle.tar.gz
sha256sum -c deploy/runtime-bundle.sha256
docker compose --profile seed run --rm seed

docker compose up --build            # http://localhost   (API docs: http://localhost/docs)
BASE=http://localhost scripts/deploy/smoke.sh   # /health, /ready, websocket, the nine pages
```

- If port 80 is already in use, run `HTTP_PORT=8088 docker compose up --build` instead.
- Keys for live LLM forecasts go in `.env`. Copy it from `.env.example`; it is git-ignored. The containers read it at run time, and it never enters the image.

## How a merge reaches the server

1. **Pull request.** CI (`.github/workflows/ci.yml`) runs these checks:
   - `lint`: ruff on the changed Python files, and the secret scan on every tracked file;
   - `bundle`: downloads the runtime bundle and verifies its sha256;
   - `tests`: the full suite on Windows with Python 3.12.10, the reference environment. Only failures not listed in `tests/known_failures.json` fail the check;
   - `container`: Docker build, stack start, then `scripts/deploy/smoke.sh`.
2. **Merge to `main`/`master`.** `.github/workflows/cd.yml` runs in two jobs:
   - `image`: builds once and pushes `ghcr.io/<owner>/<repo>:<commit sha>` and `:latest`. GHCR keeps the last 5 versions.
   - `deploy`: copies the compose files and `scripts/deploy/` to the server over SSH, then runs `scripts/deploy/deploy.sh <image:sha>`.
3. **deploy.sh** pulls the image, starts it and waits up to 240 s for `/ready`.
   - **Ready:** the image is recorded in `deploy/.deploy-history`, and images beyond the newest 5 are removed from the server.
   - **Not ready:** the reason is printed (for example `not ready: models`), the logs are shown, the previous image is started again, and the job fails. The server is back on the last good version.

## Deploy status and logs

- **Status and history:** in GitHub, open Actions → `cd`, or the repository's *Environments → production* page, which lists each deploy and its commit.
- **On the server**, from `/opt/solar`:

```bash
docker compose --env-file deploy/production.env -f docker-compose.yml -f docker-compose.prod.yml ps
docker compose --env-file deploy/production.env -f docker-compose.yml -f docker-compose.prod.yml logs -f --tail 100 api app
curl -s localhost/api/v1/ready | python3 -m json.tool      # models, database, writable, build (commit)
curl -s localhost/api/v1/metrics                         # Prometheus text: requests by route/status, latency, uptime
cat deploy/.deploy-history                               # images deployed, newest last
```

- **Logs** use Docker's json-file driver, which rotates them at 10 MB × 5 files per container (`x-logging` in `docker-compose.yml`).
- **Request ids:** every API log line carries one, and every error response returns it as `request_id`.

## Rollback

- **Automatic:** handled by `deploy.sh` (see above).
- **Manual, from GitHub:** go to Actions → `rollback` → *Run workflow*, and enter the tag (a commit sha from `deploy/.deploy-history` or GHCR).
- **Manual, on the server:** run `scripts/deploy/rollback.sh <sha>`. It waits for `/ready` like a deploy and rolls itself back if needed.

## One-time setup

### 1. The server

Any Linux VM works. The stack was measured at about 1.3 GB RAM when idle; plan for 2 vCPU, 4 to 8 GB RAM and 30 GB of disk. Ubuntu 24.04 example:

```bash
curl -fsSL https://get.docker.com | sh
sudo adduser --disabled-password deploy && sudo usermod -aG docker deploy
sudo mkdir -p /opt/solar && sudo chown deploy: /opt/solar
# as deploy: add the CI public key to ~deploy/.ssh/authorized_keys, then
cd /opt/solar   # cd.yml copies the compose files and scripts here on the first deploy; or copy them by hand now
cp deploy/production.env.example deploy/production.env && chmod 600 deploy/production.env   # fill in values
```

- **Network:** open ports 80 and 443. For HTTPS, point a DNS name at the server and set `SITE_ADDRESS=<that name>`; Caddy then obtains and renews the certificate itself.
- **Seed the volumes once:** copy the bundle into `/opt/solar`, then run `docker compose --env-file deploy/production.env -f docker-compose.yml -f docker-compose.prod.yml --profile seed run --rm seed`.
  - Seeding never overwrites an existing file, so running it again is safe.
- **Access control: the API has no authentication.** Before the address is shared, put a password on the whole site:
  1. Create `deploy/caddy/auth.d/basicauth.caddy` on the server (see the README in that folder; the `.caddy` file is git-ignored).
  2. Run `docker compose ... restart proxy`.
- **Backups:** add the cron line from [Backups](#backups-and-restore).

### 2. GitHub

- **Secrets** (Settings → Secrets and variables → Actions):
  - `DEPLOY_HOST`
  - `DEPLOY_USER`
  - `DEPLOY_SSH_KEY`: the private key matching the server's `authorized_keys`
  - `DEPLOY_KNOWN_HOSTS` (recommended): the output of `ssh-keyscan <host>`
- **Variables:**
  - `RUNTIME_BUNDLE_TAG`: the release that holds `runtime-bundle.tar.gz`
  - `DEPLOY_PATH`: optional, default `/opt/solar`
- **Environment:** create `production`. You can add required reviewers to gate deploys by hand.
- **GHCR:** after the first push, the package is private and the server logs in with each job's short-lived token. Nothing more is needed.
- **Branch protection** on `main`: require a pull request, require these status checks: `lint`, `bundle`, `tests`, `container`; require review from Code Owners; block force pushes.

## Runtime bundle

The bundle holds the models, site registry, artifacts and the data the app reads. Git does not track these files. To build and publish a bundle:

```bash
scripts/deploy/make_bundle.sh                  # writes runtime-bundle.tar.gz and deploy/runtime-bundle.sha256
gh release create runtime-bundle-$(date +%Y%m%d) runtime-bundle.tar.gz --notes "runtime bundle"
# commit deploy/runtime-bundle.sha256 and set the RUNTIME_BUNDLE_TAG variable to the new tag
```

It leaves out:
- `data/external`: 4 GB of conformance downloads, never read at run time;
- per-deployment state: the databases, LLM budget, ledgers and cache, the weather request ledger, privacy consent and RAG traces;
- build records.

## Staging (same server, no second machine)

Staging runs from the same compose files with a different env file. It gets its own project name, so its containers and volumes are separate, and it listens on port 8080:

```bash
cp deploy/staging.env.example deploy/staging.env     # fill in values; GRIDMIND_MOCK=true keeps it off the paid LLM
docker compose --env-file deploy/staging.env -f docker-compose.yml -f docker-compose.prod.yml --profile seed run --rm seed
SOLAR_IMAGE=ghcr.io/<owner>/<repo>:<sha> docker compose --env-file deploy/staging.env -f docker-compose.yml -f docker-compose.prod.yml up -d
ENV_FILE=deploy/staging.env scripts/deploy/deploy.sh ghcr.io/<owner>/<repo>:<sha>   # or with the ready/rollback logic
```

Staging keeps its own `.deploy-history` only if you run it from a separate checkout folder. Otherwise, use the `SOLAR_IMAGE` form above.

## Backups and restore

`scripts/deploy/backup.sh` writes `backups/<project>-<UTC time>.tar.gz`, containing:
- every SQLite database, copied with SQLite's online backup API, so the copy is consistent while the app is writing;
- the forecast archive.

It keeps the newest 14 backups. Schedule it in the deploy user's crontab:

```
30 2 * * *  cd /opt/solar && scripts/deploy/backup.sh >> backups/backup.log 2>&1
```

Copy `backups/` off the server too (object storage, `rsync`): a backup that lives on the same disk does not survive losing the disk.

**Restore:**

```bash
scripts/deploy/restore.sh backups/solar-20261211T023000Z.tar.gz
```

- It first saves the current state as a new backup, so a restore can be undone.
- It then stops `api` and `app`, replaces the databases and the forecast archive, and starts them again.
- If anything fails partway, the services are restarted anyway.
- Afterwards, check `/api/v1/ready`.
- The site registry and models come from the bundle and are not in these backups. Sites registered on the server are, though: back up the `site_artifacts` volume as well if teams register sites there (`docker run --rm -v solar_site_artifacts:/v -v "$PWD":/b alpine tar czf /b/sites.tgz -C /v .`).

## Adding an environment variable or a package

- **Variable:**
  1. Read it in code: `os.environ.get("NAME")`, or as a field on `api/settings.ApiSettings` (prefix `SOLAR_API_`).
  2. Add the name only to `.env.example` and `deploy/*.env.example`.
  3. Set the value in `deploy/production.env` on the server.
- **Package:**
  1. `pip install <pkg>==<version>` in the reference environment (Windows, Python 3.12.10).
  2. Run `python scripts/build/gen_requirements.py`, which regenerates `requirements.txt` and `requirements.lock`.
  3. Commit both files. Never edit them by hand: the `tests` check fails if they don't match the generator.
  4. The Docker build installs exactly the lock.

## Measured (local, Docker Desktop 29.7.2, Windows 11, 2026-12-11)

| what | value |
|---|---|
| image size | 2.56 GB on disk, 590 MB compressed (torch CPU is 670 MB of it) |
| cold build (no cache) | 255 s |
| `up` to `/ready` 200, first start (downloads embedding models into `cache`) | 70 s |
| `down` + `up` to `/ready` 200, warm | 28 s |
| smoke test (health, ready, websocket, 9 pages) | 11 s, all passed |
| memory after start | api 1.16 GB, app 117 MB, proxy 16 MB |
| runtime bundle | 243 MB compressed |

## Release checks

Manual CI dispatch requires zero failures, including documented historical discrepancies. Pull requests retain the documented baseline policy. An interrupted suite or a report with no passing cases fails both paths. CI uploads only aggregate test counts for seven days. Keep full JUnit reports and test logs local to the trusted runner. Treat skipped tests as unverified and review their prerequisites before release.

```powershell
python -m pytest -q -p no:cacheprovider --junitxml=report.xml
if ($LASTEXITCODE -gt 1) { throw 'Incomplete test run' }
python scripts/ci/check_junit.py report.xml --summary --strict
if ($LASTEXITCODE -ne 0) { throw 'Release blocked' }
```

Use a new report name for each run. The summary writer refuses to overwrite existing count files.
