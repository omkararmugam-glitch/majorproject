#!/usr/bin/env bash
# Manual rollback to an earlier tag (a commit sha that CD pushed). Uses deploy.sh, so it waits for /ready too.
#   scripts/deploy/rollback.sh <tag>            e.g. rollback.sh 5fb966e7...   (deploy/.deploy-history lists recent ones)
set -euo pipefail
cd "$(dirname "$0")/../.."
TAG="${1:?usage: rollback.sh <tag>}"
LAST=$(tail -n 1 deploy/.deploy-history 2>/dev/null || true)
REPO="${IMAGE_REPO:-${LAST%:*}}"
[ -n "$REPO" ] || { echo "set IMAGE_REPO=ghcr.io/<owner>/solar-prediction (no deploy history)"; exit 1; }
exec scripts/deploy/deploy.sh "$REPO:$TAG"
