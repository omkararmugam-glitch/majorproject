#!/usr/bin/env bash
# Restore a backup made by backup.sh: stops api and app, replaces the databases and the forecast archive with the
# backup's contents, starts them again. The current state is first saved as a backup, so a restore can be undone.
#   scripts/deploy/restore.sh backups/solar-20261211T023000Z.tar.gz
set -euo pipefail
cd "$(dirname "$0")/../.."
FILE="${1:?usage: restore.sh <backup.tar.gz>}"
[ -f "$FILE" ] || { echo "no such file: $FILE"; exit 1; }
ENV_FILE="${ENV_FILE:-deploy/production.env}"
P=$(grep -E '^COMPOSE_PROJECT_NAME=' "$ENV_FILE" 2>/dev/null | cut -d= -f2); P="${P:-solar}"
dc() { docker compose --env-file "$ENV_FILE" -f docker-compose.yml "$@"; }
IMAGE=$(docker inspect --format '{{.Config.Image}}' "$(dc ps -a -q api)")
echo "saving current state first"; scripts/deploy/backup.sh
dc stop app api
trap 'dc start api app' EXIT   # services come back even if the restore fails
docker run --rm -i -u 10001:10001 --entrypoint sh -v "$P"_db:/data/db -v "$P"_forecast_archive:/live "$IMAGE" -c '
  set -e; mkdir -p /tmp/r; tar -xzf - -C /tmp/r
  rm -f /data/db/*.db /data/db/*.db-wal /data/db/*.db-shm; cp /tmp/r/db/*.db /data/db/ 2>/dev/null || true
  find /live -mindepth 1 -delete; cp -a /tmp/r/forecast_archive/. /live/' < "$FILE"
echo "restored $FILE; check: curl -s localhost/api/v1/ready"
