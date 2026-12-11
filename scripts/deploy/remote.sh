#!/usr/bin/env bash
# Used by the cd and rollback workflows: copy the deploy files to the server, log the server in to GHCR with the
# job's short-lived token, and run deploy.sh there. Everything comes from the environment (GitHub secrets):
#   HOST USER KEY [KNOWN_HOSTS] DIR TOKEN      remote.sh deploy <image:tag>
set -euo pipefail
cd "$(dirname "$0")/../.."
IMAGE="${2:?usage: remote.sh deploy <image:tag>}"
for v in HOST USER KEY DIR; do [ -n "${!v:-}" ] || { echo "::error::$v is not set (GitHub secrets, docs/DEPLOYMENT.md)"; exit 1; }; done
mkdir -p ~/.ssh && chmod 700 ~/.ssh
printf '%s\n' "$KEY" > ~/.ssh/deploy_key && chmod 600 ~/.ssh/deploy_key
if [ -n "${KNOWN_HOSTS:-}" ]; then printf '%s\n' "$KNOWN_HOSTS" > ~/.ssh/known_hosts; else ssh-keyscan -H "$HOST" > ~/.ssh/known_hosts 2>/dev/null; fi
ssh_() { ssh -i ~/.ssh/deploy_key -o BatchMode=yes "$USER@$HOST" "$@"; }
# only deploy files travel: compose, Caddy config, env templates, these scripts (never .env or data)
tar -czf - docker-compose.yml docker-compose.prod.yml deploy/caddy/Caddyfile deploy/caddy/auth.d/README.md \
  deploy/*.example deploy/runtime-bundle.sha256 scripts/deploy | ssh_ "mkdir -p '$DIR' && tar -xzf - -C '$DIR'"
[ -z "${TOKEN:-}" ] || printf '%s' "$TOKEN" | ssh_ "docker login ghcr.io -u '${GITHUB_ACTOR:-deploy}' --password-stdin >/dev/null"
ssh_ "cd '$DIR' && scripts/deploy/deploy.sh '$IMAGE'"
