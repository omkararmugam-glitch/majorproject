#!/usr/bin/env bash
# Back up the db and forecast_archive volumes to backups/<project>-<UTC time>.tar.gz and keep the newest KEEP (14).
# Schedule (server crontab, daily 02:30):  30 2 * * *  cd /opt/solar && scripts/deploy/backup.sh >> backups/backup.log 2>&1
set -euo pipefail
cd "$(dirname "$0")/../.."
ENV_FILE="${ENV_FILE:-deploy/production.env}"
KEEP="${KEEP:-14}"
P=$(grep -E '^COMPOSE_PROJECT_NAME=' "$ENV_FILE" 2>/dev/null | cut -d= -f2); P="${P:-solar}"
mkdir -p backups
out="backups/$P-$(date -u +%Y%m%dT%H%M%SZ).tar.gz"
docker compose --env-file "$ENV_FILE" -f docker-compose.yml exec -T api python - < scripts/deploy/backup_volumes.py > "$out.part"
mv "$out.part" "$out"
echo "backup $out $(du -h "$out" | cut -f1), $(tar -tzf "$out" | wc -l) entries"
ls -1t backups/"$P"-*.tar.gz | tail -n +"$((KEEP + 1))" | xargs -r rm -f
